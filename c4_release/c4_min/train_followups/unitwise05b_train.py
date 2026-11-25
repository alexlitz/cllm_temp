#!/usr/bin/env python3
r"""unitwise05b_train.py — per-unit training of the 0.5B v4 FFN units from random weights.

*[draft — AI-written, pending review]*

For one layer L (all its units at once, vectorised; every unit is an independent problem
because its local data are the canonical MLP inputs, not the trained model's):

  A  continuous: w = sinh(u), u ~ N(0,1) on the unit's non-zero positions (gate row, up
     row, down column; the sparsity is given, the values are not).  Loss = per-unit
     relative squared error of the contribution d * silu(g.x) * (u.x) against the
     canonical unit's contribution on a sample of the unit's domain, then a log-residual
     polish (gradient d log L does not vanish as L -> 0).  Adam, fp64 latents.
  B  snap-and-refit to the CONSTRUCTION'S VALUE CODEBOOK (the distinct non-zero values of
     that layer's gate / up / down tensor): gate values are snapped after a gauge search
     (the scale that maps the largest |g| onto a codebook value), the (u, d) pair is refit
     by alternating least squares, u is snapped after its own gauge search, d is refit in
     closed form and snapped.  Candidates are ranked by the refit residual on the samples.
  C  exact check = every point of the unit's domain, fp32, contribution bit-equal to the
     canonical unit's on every lane it writes; failing points join the sample (CEGIS) and
     A-C repeat for the failing units (rounds), then fresh restarts for the rest.

Per unit the result records: exact?, which round/restart, and whether the snapped values
are bit-identical to the canonical ones, equal up to a power-of-two (u, d) gauge, or a
different exact solution.  Units whose contribution is identically zero on the whole
observed domain are reported as UNCONSTRAINED (any weights that give zero there pass the
local check; the composed gate decides).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import unitwise05b as U  # noqa: E402

DT = torch.float64
log = U.log


def silu64(x):
    return F.silu(x)


class LayerProblem:
    def __init__(self, L, m_train=256, seed=0):
        z, info = U.load_npz()
        assert info["state_dict_sha256"] == U.V4_SHA
        self.L = L
        units, W = U.layer_units(z, info, L)
        self.units, self.W = units, W
        groups = list(U.read_groups(W))
        dz = np.load(U.OUT / f"domain_L{L}.npz")
        self.gX, self.gcols = [], []
        for gi, cols in enumerate(groups):
            c = dz[f"c{gi}"]
            assert tuple(c.tolist()) == tuple(cols), (L, gi)
            self.gcols.append(np.asarray(cols))
            self.gX.append(dz[f"x{gi}"].astype(np.float32))
        H = len(units)
        self.H = H
        self.grp = np.zeros(H, dtype=np.int64)
        gmap = {cols: gi for gi, cols in enumerate(groups)}
        rg = max(len(W["g"][i][0]) for i in range(H))
        ru = max(len(W["u"][i][0]) for i in range(H))
        rw = max(len(W["d"][i][0]) for i in range(H))
        self.rg, self.ru, self.rw = rg, ru, rw
        self.gpos = np.zeros((H, rg), np.int64); self.gmask = np.zeros((H, rg), bool)
        self.upos = np.zeros((H, ru), np.int64); self.umask = np.zeros((H, ru), bool)
        self.dmask = np.zeros((H, rw), bool)
        self.gv = np.zeros((H, rg), np.float32); self.uv = np.zeros((H, ru), np.float32)
        self.dv = np.zeros((H, rw), np.float32)
        for i in range(H):
            gc, gv = W["g"][i]; uc, uv = W["u"][i]; dr, dv = W["d"][i]
            cols = tuple(sorted(set(gc.tolist()) | set(uc.tolist())))
            gi = gmap[cols]
            self.grp[i] = gi
            idx = {c: k for k, c in enumerate(cols)}
            self.gpos[i, :len(gc)] = [idx[c] for c in gc.tolist()]; self.gmask[i, :len(gc)] = True
            self.upos[i, :len(uc)] = [idx[c] for c in uc.tolist()]; self.umask[i, :len(uc)] = True
            self.gv[i, :len(gc)] = gv; self.uv[i, :len(uc)] = uv; self.dv[i, :len(dr)] = dv
            self.dmask[i, :len(dr)] = True
        # codebooks: the construction's distinct non-zero values per tensor of this layer
        self.cb = {k: np.unique(np.concatenate([W[k][i][1] for i in range(H)])) for k in "gud"}
        self.dom_n = np.array([self.gX[self.grp[i]].shape[0] for i in range(H)])
        self.rng = np.random.default_rng(1000 * L + seed)
        self.m = m_train
        self.samples = [self._init_samples(i) for i in range(H)]

    def _init_samples(self, i):
        n = self.dom_n[i]
        if n <= self.m:
            return np.arange(n)
        # sample: the rows where the canonical unit is most active + random rows
        X = self.gX[self.grp[i]]
        y = np.abs(self.teacher_unit(i, X)).max(-1)
        top = np.argsort(-y)[: self.m // 4]
        rest = self.rng.choice(n, self.m - len(top), replace=False)
        return np.unique(np.concatenate([top, rest]))[: self.m]

    # ------------------------------------------------------------------ fp32 unit eval
    def unit_out32(self, i, X, gv, uv, dv):
        """contribution (n, rw) of unit i on domain rows X (n, r_group), fp32, fixed order."""
        Xg = torch.from_numpy(X[:, self.gpos[i][self.gmask[i]]])
        Xu = torch.from_numpy(X[:, self.upos[i][self.umask[i]]])
        zg = Xg @ torch.from_numpy(np.asarray(gv[self.gmask[i]], np.float32))
        zu = Xu @ torch.from_numpy(np.asarray(uv[self.umask[i]], np.float32))
        h = F.silu(zg) * zu
        return (h[:, None] * torch.from_numpy(np.asarray(dv[self.dmask[i]], np.float32))[None]).numpy()

    def teacher_unit(self, i, X):
        return self.unit_out32(i, X, self.gv[i], self.uv[i], self.dv[i])

    def exact_unit(self, i, gv, uv, dv, chunk=1 << 16):
        X = self.gX[self.grp[i]]
        bad = []
        for a in range(0, X.shape[0], chunk):
            xs = X[a:a + chunk]
            t = self.teacher_unit(i, xs)
            o = self.unit_out32(i, xs, gv, uv, dv)
            ne = ~((t.view(np.uint32) == o.view(np.uint32)) | ((t == 0) & (o == 0)))
            rows = np.nonzero(ne.any(-1))[0]
            if len(rows):
                bad.extend((a + rows).tolist())
                if len(bad) > 64:
                    break
        return len(bad) == 0, bad

    # ------------------------------------------------------------------ batched tensors
    def batch(self, ids):
        M = max(len(self.samples[i]) for i in ids)
        n = len(ids)
        Xg = np.zeros((n, M, self.rg), np.float64); Xu = np.zeros((n, M, self.ru), np.float64)
        Y = np.zeros((n, M, self.rw), np.float64); sm = np.zeros((n, M), bool)
        for k, i in enumerate(ids):
            X = self.gX[self.grp[i]][self.samples[i]]
            m = X.shape[0]
            Xg[k, :m] = X[:, self.gpos[i]] * self.gmask[i]
            Xu[k, :m] = X[:, self.upos[i]] * self.umask[i]
            if m:
                Y[k, :m, :self.dmask[i].sum()] = self.teacher_unit(i, X)
            sm[k, :m] = True
        t = lambda a: torch.from_numpy(a)
        scale = np.abs(Y).max(1, keepdims=True) + 1e-300            # per (unit, write)
        return t(Xg), t(Xu), t(Y), t(sm), t(scale)


def fwd(ug, uu, ud, gm, um, dm, Xg, Xu):
    g = torch.sinh(ug.clamp(-80, 80)) * gm
    u = torch.sinh(uu.clamp(-80, 80)) * um
    d = torch.sinh(ud.clamp(-80, 80)) * dm
    zg = (Xg * g[:, None, :]).sum(-1)
    zu = (Xu * u[:, None, :]).sum(-1)
    h = silu64(zg) * zu
    return h[..., None] * d[:, None, :]


def unit_losses(P, ids, ug, uu, ud, data):
    Xg, Xu, Y, sm, sc = data
    gm = torch.from_numpy(P.gmask[ids]).to(DT); um = torch.from_numpy(P.umask[ids]).to(DT)
    dm = torch.from_numpy(P.dmask[ids]).to(DT)
    out = fwd(ug, uu, ud, gm, um, dm, Xg, Xu)
    e = ((out - Y) / sc) ** 2 * sm[..., None]
    nrm = sm.sum(1).clamp(min=1)[:, None] * dm.sum(1, keepdim=True).clamp(min=1)
    return (e.sum((1, 2)) / nrm[:, 0])


def train_continuous(P, ids, seed, steps=(2500, 1500, 1500)):
    g = torch.Generator().manual_seed(seed)
    n = len(ids)
    ug = torch.randn(n, P.rg, generator=g, dtype=DT).requires_grad_(True)
    uu = torch.randn(n, P.ru, generator=g, dtype=DT).requires_grad_(True)
    ud = torch.randn(n, P.rw, generator=g, dtype=DT).requires_grad_(True)
    init = (torch.sinh(ug.detach()).clone(), torch.sinh(uu.detach()).clone(), torch.sinh(ud.detach()).clone())
    data = P.batch(ids)
    for phase, (S, lr, uselog) in enumerate([(steps[0], 0.05, False), (steps[1], 0.005, False),
                                             (steps[2], 0.01, True)]):
        opt = torch.optim.Adam([ug, uu, ud], lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, S, eta_min=lr * 0.01)
        for it in range(S):
            opt.zero_grad()
            lu = unit_losses(P, ids, ug, uu, ud, data)
            lu = torch.nan_to_num(lu, nan=1e6, posinf=1e6)
            L = torch.log(lu + 1e-300).sum() if uselog else lu.sum()
            L.backward()
            for p in (ug, uu, ud):
                p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
            opt.step(); sch.step()
    with torch.no_grad():
        lu = unit_losses(P, ids, ug, uu, ud, data)
    w = (torch.sinh(ug.detach()) * torch.from_numpy(P.gmask[ids]),
         torch.sinh(uu.detach()) * torch.from_numpy(P.umask[ids]),
         torch.sinh(ud.detach()) * torch.from_numpy(P.dmask[ids]))
    return [x.numpy() for x in w], lu.numpy(), [x.numpy() for x in init]


# ---------------------------------------------------------------------- snapping
def nearest_cb(cb, x, k=1):
    """k nearest codebook values to x in (sign, log|.|) distance."""
    same = cb[np.sign(cb) == np.sign(x)] if x != 0 else cb
    if len(same) == 0:
        same = cb
    d = np.abs(np.log2(np.abs(same)) - math.log2(abs(x) + 1e-300))
    return same[np.argsort(d)[:k]]


def rank1_refit(h_g, Xu, Y, u0, d0, iters=30):
    """Y (m, rw) ~ (h_g * (Xu u)) d^T: alternating least squares for (u, d)."""
    u, d = u0.copy(), d0.copy()
    for _ in range(iters):
        s = h_g * (Xu @ u)                                   # (m,)
        den = s @ s
        if den <= 0:
            break
        d = (s @ Y) / den                                    # (rw,)
        # u: Y ~ diag(h_g) Xu u d^T  ->  vec: (d^T d) (A^T A) u = A^T Y d, A = diag(h_g) Xu
        A = h_g[:, None] * Xu
        dd = d @ d
        if dd <= 0:
            break
        lhs = dd * (A.T @ A); rhs = A.T @ (Y @ d)
        u = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return u, d


def resid(h_g, Xu, Y, u, d):
    p = (h_g * (Xu @ u))[:, None] * d[None]
    sc = np.abs(Y).max(0) + 1e-300
    return float((((p - Y) / sc) ** 2).mean())


def snap_unit(P, i, gw, uw, dw, budget=48):
    """B: gauge search + codebook snap for unit i, starting from continuous (gw, uw, dw).
    Returns (gv, uv, dv) fp32 arrays padded like P.gv[i] or None, and tries."""
    gm, um, dm = P.gmask[i], P.umask[i], P.dmask[i]
    X = P.gX[P.grp[i]][P.samples[i]].astype(np.float64)
    Xg = X[:, P.gpos[i][gm]]; Xu = X[:, P.upos[i][um]]
    Y = P.teacher_unit(i, P.gX[P.grp[i]][P.samples[i]]).astype(np.float64)
    g0 = gw[gm]; u0 = uw[um]; d0 = dw[dm]
    tries = 0
    # gate candidates: snap each gate weight to its nearest codebook values; gauge variants
    # scale the whole gate so its largest-|.| entry lands on one of its 3 nearest values
    gcand = []
    j = int(np.argmax(np.abs(g0)))
    for tgt in nearest_cb(P.cb["g"], g0[j], 3):
        alpha = tgt / g0[j]
        gs = np.array([nearest_cb(P.cb["g"], a * alpha, 1)[0] if a != 0 else 0.0 for a in g0])
        gcand.append(gs)
    gs = np.array([nearest_cb(P.cb["g"], a, 1)[0] for a in g0])
    gcand.append(gs)
    uniq = []
    for c in gcand:
        if not any(np.array_equal(c, x) for x in uniq):
            uniq.append(c)
    scored = []
    for gs in uniq:
        hg = F.silu(torch.from_numpy(Xg @ gs)).numpy()
        uu, dd = rank1_refit(hg, Xu, Y, u0, d0)
        scored.append((resid(hg, Xu, Y, uu, dd), gs, hg, uu, dd))
    scored.sort(key=lambda r: r[0])
    for _, gs, hg, uu, dd in scored[:3]:
        k = int(np.argmax(np.abs(uu)))
        if uu[k] == 0:
            continue
        for tgt in nearest_cb(P.cb["u"], uu[k], 6):
            alpha = tgt / uu[k]
            us = np.array([nearest_cb(P.cb["u"], a * alpha, 1)[0] if a != 0 else 0.0 for a in uu])
            s = hg * (Xu @ us)
            den = s @ s
            if den <= 0:
                continue
            dfit = (s @ Y) / den
            for dvar in range(3):
                if dvar == 0:
                    ds = np.array([nearest_cb(P.cb["d"], a, 1)[0] for a in dfit])
                else:
                    ds = np.array([(lambda r: r[min(dvar, len(r) - 1)])(nearest_cb(P.cb["d"], a, dvar + 1))
                                   for a in dfit])
                tries += 1
                gv = np.zeros_like(P.gv[i]); gv[gm] = gs
                uv = np.zeros_like(P.uv[i]); uv[um] = us
                dv = np.zeros_like(P.dv[i]); dv[dm] = ds
                # quick sample check first, then the full domain
                o = P.unit_out32(i, P.gX[P.grp[i]][P.samples[i]], gv, uv, dv)
                t = P.teacher_unit(i, P.gX[P.grp[i]][P.samples[i]])
                if not np.array_equal(o.view(np.uint32), t.view(np.uint32)) and \
                        not np.array_equal(o, t):
                    if tries >= budget:
                        return None, tries
                    continue
                ok, bad = P.exact_unit(i, gv, uv, dv)
                if ok:
                    return (gv, uv, dv), tries
                if tries >= budget:
                    return None, tries
    return None, tries


def snap_refit_unit(P, i, gw, uw, dw, budget_s=3.0):
    """fallback B': sequential snap-and-refit of the gate (most confident element first,
    2 nearest codebook values each); after each snap the still-free gate elements and (u, d)
    are refit by L-BFGS on the sample loss; then the (u, d) gauge search of snap_unit."""
    t0 = time.time()
    gm, um, dm = P.gmask[i], P.umask[i], P.dmask[i]
    X = P.gX[P.grp[i]][P.samples[i]].astype(np.float64)
    Xg = torch.from_numpy(X[:, P.gpos[i][gm]]); Xu = torch.from_numpy(X[:, P.upos[i][um]])
    Y = torch.from_numpy(P.teacher_unit(i, P.gX[P.grp[i]][P.samples[i]]).astype(np.float64))
    sc = Y.abs().max(0).values + 1e-300
    g = torch.tensor(gw[gm], dtype=DT); u = torch.tensor(uw[um], dtype=DT)
    d = torch.tensor(dw[dm], dtype=DT)
    fixed = torch.zeros(len(g), dtype=torch.bool)

    def refit(g, u, d, fixed, iters=40):
        gf = g.clone().requires_grad_(True); uf = u.clone().requires_grad_(True)
        df = d.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([gf, uf, df], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

        def clo():
            opt.zero_grad()
            gg = torch.where(fixed, g, gf)
            p = (F.silu(Xg @ gg) * (Xu @ uf))[:, None] * df[None]
            L = (((p - Y) / sc) ** 2).mean()
            L.backward()
            return L
        try:
            opt.step(clo)
        except Exception:
            pass
        with torch.no_grad():
            gg = torch.where(fixed, g, gf)
            p = (F.silu(Xg @ gg) * (Xu @ uf))[:, None] * df[None]
            return gg.detach(), uf.detach(), df.detach(), float((((p - Y) / sc) ** 2).mean())
    order = sorted(range(len(g)), key=lambda k: abs(math.log2(abs(float(g[k])) + 1e-300) - math.log2(
        abs(float(nearest_cb(P.cb["g"], float(g[k]), 1)[0])) + 1e-300)))
    for k in order:
        if time.time() - t0 > budget_s:
            return None
        best = None
        for c in nearest_cb(P.cb["g"], float(g[k]), 2):
            g2 = g.clone(); g2[k] = float(c); f2 = fixed.clone(); f2[k] = True
            r = refit(g2, u, d, f2)
            if best is None or r[3] < best[0][3]:
                best = (r, f2)
        (g, u, d, _), fixed = best
    gpad = np.zeros_like(gw); gpad[gm] = g.numpy(); upad = np.zeros_like(uw); upad[um] = u.numpy()
    dpad = np.zeros_like(dw); dpad[dm] = d.numpy()
    out, _ = snap_unit(P, i, gpad, upad, dpad, budget=24)
    return out


def relation(P, i, gv, uv, dv):
    if (np.array_equal(gv, P.gv[i]) and np.array_equal(uv, P.uv[i]) and np.array_equal(dv, P.dv[i])):
        return "identical"
    if np.array_equal(gv, P.gv[i]):
        m = P.umask[i]
        r = uv[m] / P.uv[i][m]
        if np.all(r == r[0]) and r[0] > 0 and math.log2(r[0]).is_integer():
            rd = dv[P.dmask[i]] / P.dv[i][P.dmask[i]]
            if np.all(rd * r[0] == 1.0):
                return "gauge_pow2"
    return "different"


REFIT_FALLBACK = [False]


def run_layer(L, rounds=3, restarts=2, seed=0, limit=None, chunk=1024):
    t0 = time.time()
    P = LayerProblem(L, seed=seed)
    H = P.H if limit is None else min(limit, P.H)
    log(f"L{L}: {P.H} units, read<= {P.rg}/{P.ru}, writes<= {P.rw}, codebook g/u/d "
        f"{len(P.cb['g'])}/{len(P.cb['u'])}/{len(P.cb['d'])}")
    res = {i: dict(unit=int(P.units[i]), exact=False, domain=int(P.dom_n[i])) for i in range(H)}
    # UNCONSTRAINED: canonical contribution identically zero on the whole observed domain
    zero = []
    for i in range(H):
        X = P.gX[P.grp[i]]
        if X.shape[0] == 0 or not np.any(P.teacher_unit(i, X)):
            zero.append(i)
    for i in zero:
        res[i]["unconstrained"] = True
    todo = [i for i in range(H) if i not in set(zero)]
    trained = {}
    for rs in range(restarts):
        for rnd in range(rounds):
            if not todo:
                break
            nxt = []
            for a in range(0, len(todo), chunk):
                ids = todo[a:a + chunk]
                (gw, uw, dw), lu, init = train_continuous(P, ids, seed=10_000 * rs + 100 * rnd + a + L)
                for k, i in enumerate(ids):
                    out, tries = snap_unit(P, i, gw[k], uw[k], dw[k])
                    if out is None and REFIT_FALLBACK[0] and lu[k] < 1e-3:
                        out = snap_refit_unit(P, i, gw[k], uw[k], dw[k])
                        tries += 1000
                    r = res[i]
                    r.setdefault("hist", []).append(dict(restart=rs, round=rnd, cont_loss=float(lu[k]),
                                                         snap_tries=tries, exact=out is not None))
                    if out is not None:
                        r.update(exact=True, restart=rs, round=rnd, relation=relation(P, i, *out))
                        trained[i] = out
                    else:
                        # CEGIS: failing domain points of the continuous solution join the sample
                        gv = gw[k].astype(np.float32); uv = uw[k].astype(np.float32)
                        dv = dw[k].astype(np.float32)
                        _, bad = P.exact_unit(i, gv, uv, dv)
                        if bad:
                            P.samples[i] = np.unique(np.concatenate([P.samples[i], np.asarray(bad[:32])]))
                        nxt.append(i)
            n_ok = sum(1 for i in range(H) if res[i]["exact"])
            log(f"L{L} restart {rs} round {rnd}: exact {n_ok}/{H - len(zero)} constrained "
                f"(+{len(zero)} unconstrained), {time.time()-t0:.0f}s")
            todo = nxt
    # unconstrained units: train them too (zero target), report separately
    rel = {}
    for i in range(H):
        if res[i]["exact"]:
            rel[res[i]["relation"]] = rel.get(res[i]["relation"], 0) + 1
    summary = dict(layer=L, units=H, unconstrained=len(zero), constrained=H - len(zero),
                   exact=sum(1 for i in range(H) if res[i]["exact"]), relation=rel,
                   codebook=dict(g=len(P.cb["g"]), u=len(P.cb["u"]), d=len(P.cb["d"])),
                   seconds=round(time.time() - t0, 1))
    log(f"L{L} SUMMARY {summary}")
    U.RES.mkdir(parents=True, exist_ok=True)
    json.dump(dict(summary=summary, units=[res[i] for i in range(H)]),
              open(U.RES / f"layer{L}.json", "w"), default=str)
    np.savez_compressed(U.OUT / f"trained_L{L}.npz",
                        ids=np.array(sorted(trained), dtype=np.int64),
                        units=np.array([P.units[i] for i in sorted(trained)], dtype=np.int64),
                        g=np.array([trained[i][0] for i in sorted(trained)]).reshape(len(trained), -1),
                        u=np.array([trained[i][1] for i in sorted(trained)]).reshape(len(trained), -1),
                        d=np.array([trained[i][2] for i in sorted(trained)]).reshape(len(trained), -1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--refit-fallback", action="store_true")
    a = ap.parse_args()
    REFIT_FALLBACK[0] = a.refit_fallback
    torch.set_num_threads(a.threads)
    for L in a.layers:
        run_layer(L, rounds=a.rounds, restarts=a.restarts, limit=a.limit)
