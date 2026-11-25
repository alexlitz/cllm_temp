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
    def __init__(self, L, m_train=192, seed=0):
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


def train_continuous(P, ids, seed, steps=(600, 400, 300)):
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
_CB_CACHE = {}


def _cb_sorted(cb):
    key = (id(cb), len(cb))
    ent = _CB_CACHE.get(key)
    if ent is None:
        out = {}
        for sg in (1.0, -1.0):
            same = cb[np.sign(cb) == sg]
            o = np.argsort(np.log2(np.abs(same))) if len(same) else np.zeros(0, int)
            out[sg] = (same[o], np.log2(np.abs(same[o])) if len(same) else np.zeros(0))
        ent = _CB_CACHE[key] = (cb, out)
    return ent[1]


def nearest_cb(cb, x, k=1):
    """k nearest codebook values to x in (sign, log|.|) distance (same results as a full
    scan; sorted-log search so that 20K-value codebooks stay cheap)."""
    if x == 0 or len(cb) <= 64:
        same = cb[np.sign(cb) == np.sign(x)] if x != 0 else cb
        if len(same) == 0:
            same = cb
        d = np.abs(np.log2(np.abs(same)) - math.log2(abs(x) + 1e-300))
        return same[np.argsort(d, kind="stable")[:k]]
    tab = _cb_sorted(cb)
    vals, lg = tab[1.0 if x > 0 else -1.0]
    if len(vals) == 0:
        vals, lg = tab[-1.0 if x > 0 else 1.0]
    lx = math.log2(abs(x))
    j = int(np.searchsorted(lg, lx))
    lo, hi = max(0, j - k - 1), min(len(vals), j + k + 1)
    d = np.abs(lg[lo:hi] - lx)
    return vals[lo:hi][np.argsort(d, kind="stable")[:k]]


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


def snap_unit(P, i, gw, uw, dw, budget=16):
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


def _gauge_candidates(cb, w, top=3, tol=1e-6):
    """scales a such that a*w lands on the codebook for as many entries as possible: a
    ranges over cb_v / w_j for the largest-|.| entry j; scored by the number of entries of
    a*w within relative `tol` of a codebook value (vectorised via sorted log|cb|)."""
    nz = np.nonzero(w)[0]
    if len(nz) == 0:
        return [1.0]
    j = nz[np.argmax(np.abs(w[nz]))]
    same = cb[np.sign(cb) == np.sign(w[j])]
    if len(same) == 0:
        return [1.0]
    alphas = same / w[j]
    pos = np.sort(np.abs(cb)); lp = np.log(pos)
    lw = np.log(np.abs(w[nz]))[None, :] + np.log(np.abs(alphas))[:, None]   # (A, n)
    k = np.clip(np.searchsorted(lp, lw), 1, len(lp) - 1)
    dist = np.minimum(np.abs(lw - lp[k]), np.abs(lw - lp[k - 1]))
    score = (dist < tol).sum(1) - 1e-3 * dist.mean(1)
    best = np.argsort(-score)[:top]
    return [float(alphas[b]) for b in best]


def _snap_vec(cb, w):
    return np.array([nearest_cb(cb, a, 1)[0] if a != 0 else 0.0 for a in w])


def _rank1(W):
    Uu, S, Vt = np.linalg.svd(W, full_matrices=False)
    return Uu[:, 0] * S[0], Vt[0]


def lsq_snap(P, i, gw, uw, dw, iters=6):
    """B (main path): closed-form refit + codebook gauge snap.  Refit on the unit's FULL
    domain: the gate step uses the saturated (ReLU) limit on the rows where the canonical
    contribution is non-zero (on those rows y_c = d_c (u.x)(g.x)), the up step uses the exact
    silu(g.x); each is a least-squares problem whose (w, d) solution is factored rank-1.
    Then g, u are snapped after a codebook gauge search and d is refit and snapped."""
    gm, um, dm = P.gmask[i], P.umask[i], P.dmask[i]
    X32 = P.gX[P.grp[i]]
    X = X32.astype(np.float64)
    Xg = X[:, P.gpos[i][gm]]; Xu = X[:, P.upos[i][um]]
    Y = P.teacher_unit(i, X32).astype(np.float64)
    ymax = np.abs(Y).max()
    if ymax == 0:
        return None, 0
    on = np.abs(Y).max(1) > 1e-6 * ymax
    g, u, d = gw[gm].astype(np.float64), uw[um].astype(np.float64), dw[dm].astype(np.float64)
    for _ in range(iters):
        zu = Xu[on] @ u
        A = Xg[on] * zu[:, None]
        Wg = np.linalg.lstsq(A, Y[on], rcond=None)[0]               # (rg, nw) = g d^T
        g, d = _rank1(Wg)
        if (Xg[on] @ g).mean() < 0:
            g, d = -g, -d
        h = F.silu(torch.from_numpy(Xg @ g)).numpy()
        A2 = Xu * h[:, None]
        Wu = np.linalg.lstsq(A2, Y, rcond=None)[0]                  # (ru, nw) = u d^T
        u, d = _rank1(Wu)
    tries = 0
    for ag in _gauge_candidates(P.cb["g"], g):
        gs = _snap_vec(P.cb["g"], g * ag)
        h = F.silu(torch.from_numpy(Xg @ gs)).numpy()
        A2 = Xu * h[:, None]
        Wu = np.linalg.lstsq(A2, Y, rcond=None)[0]
        u2, d2 = _rank1(Wu)
        for au in _gauge_candidates(P.cb["u"], u2):
            us = _snap_vec(P.cb["u"], u2 * au)
            s = h * (Xu @ us)
            den = s @ s
            if den <= 0:
                continue
            dfit = (s @ Y) / den
            ds = _snap_vec(P.cb["d"], dfit)
            tries += 1
            gv = np.zeros_like(P.gv[i]); gv[gm] = gs
            uv = np.zeros_like(P.uv[i]); uv[um] = us
            dv = np.zeros_like(P.dv[i]); dv[dm] = ds
            ok, _ = P.exact_unit(i, gv, uv, dv)
            if ok:
                return (gv, uv, dv), tries
    return None, tries


def _null(A, tol=1e-9):
    if A.shape[0] == 0:
        return np.eye(A.shape[1])
    _, S, Vt = np.linalg.svd(A, full_matrices=True)
    r = int((S > tol * max(S.max(), 1e-300)).sum())
    return Vt[r:].T                                            # (n, k)


def _cb_hits(cb_sorted_log, w, tol=1e-6):
    nz = w != 0
    lw = np.log(np.abs(w[nz]))
    k = np.clip(np.searchsorted(cb_sorted_log, lw), 1, len(cb_sorted_log) - 1)
    dist = np.minimum(np.abs(lw - cb_sorted_log[k]), np.abs(lw - cb_sorted_log[k - 1]))
    return int((dist < tol).sum()) + int((~nz).sum() * 0), int(nz.sum())


def _solution_set_candidates(cb, base, N, max_c=4000):
    """vectors base + N t (t over a 0/1-dim null space) whose entries all lie on the
    codebook (within 1e-6 relative); dim 1: the entry with the largest |N| is pinned to each
    codebook value in turn."""
    lcb = np.log(np.sort(np.abs(cb)))
    out = []
    if N.shape[1] == 0:
        return [base]
    if N.shape[1] > 1:
        return []
    n = N[:, 0]
    e = int(np.argmax(np.abs(n)))
    vals = cb[:max_c]
    T = (vals - base[e]) / n[e]                                  # (C,)
    W = base[None, :] + T[:, None] * n[None, :]                  # (C, n)
    with np.errstate(divide="ignore"):
        lw = np.log(np.abs(W))
    k = np.clip(np.searchsorted(lcb, lw), 1, len(lcb) - 1)
    dist = np.minimum(np.abs(lw - lcb[k]), np.abs(lw - lcb[k - 1]))
    good = np.all(dist < 1e-6, axis=1)
    for c in np.nonzero(good)[0]:
        out.append(W[c])
    return out


def _hits_matrix(cb, W, tol=1e-6):
    """W (A, n) -> number of entries of each row on the codebook (zeros count as hits)."""
    lcb = np.log(np.sort(np.abs(cb)))
    with np.errstate(divide="ignore"):
        lw = np.log(np.abs(W))
    k = np.clip(np.searchsorted(lcb, lw), 1, len(lcb) - 1)
    dist = np.minimum(np.abs(lw - lcb[k]), np.abs(lw - lcb[k - 1]))
    return ((dist < tol) | (W == 0)).sum(-1)


def _joint_gauge(P, g, u, d, top=8):
    """gate scale a scored jointly with the (u, d) factors it implies: y = (a g)(b u)(d/(a b)),
    a over cb_g / g_max, b over cb_u / u_max; score = codebook hits of a g, b u and d/(a b)."""
    j = int(np.argmax(np.abs(g)))
    ju = int(np.argmax(np.abs(u)))
    if g[j] == 0 or u[ju] == 0:
        return [1.0]
    cg = P.cb["g"]; cu = P.cb["u"]
    A = cg[np.sign(cg) == np.sign(g[j])] / g[j]
    Bv = cu / u[ju]
    hg = _hits_matrix(cg, A[:, None] * g[None])                       # (A,)
    hu = _hits_matrix(cu, Bv[:, None] * u[None])                      # (B,)
    AB = (A[:, None] * Bv[None, :])                                   # (A, B)
    Dm = d[None, None, :] / AB[..., None]
    hd = _hits_matrix(P.cb["d"], Dm.reshape(-1, len(d))).reshape(AB.shape)
    score = hg[:, None] + hu[None, :] + hd
    flat = np.argsort(-score.reshape(-1), kind="stable")[: top * 4]
    out = []
    for f in flat:
        a = float(A[f // len(Bv)])
        if a not in out:
            out.append(a)
        if len(out) >= top:
            break
    return out


def nullspace_snap(P, i, gw, uw, dw, iters=6, max_checks=24):
    """B'' : the exact-on-ON solution set of the gate (relu limit) is base + null(X_on);
    enumerate its codebook points (gauge x null-space), refit (u, d), snap, check."""
    gm, um, dm = P.gmask[i], P.umask[i], P.dmask[i]
    X32 = P.gX[P.grp[i]]
    X = X32.astype(np.float64)
    Xg = X[:, P.gpos[i][gm]]; Xu = X[:, P.upos[i][um]]
    Y = P.teacher_unit(i, X32).astype(np.float64)
    ymax = np.abs(Y).max()
    if ymax == 0:
        return None, 0
    on = np.abs(Y).max(1) > 1e-6 * ymax
    g, u, d = gw[gm].astype(np.float64), uw[um].astype(np.float64), dw[dm].astype(np.float64)
    for _ in range(iters):
        zu = Xu[on] @ u
        A = Xg[on] * zu[:, None]
        Wg = np.linalg.lstsq(A, Y[on], rcond=None)[0]
        g, d = _rank1(Wg)
        if (Xg[on] @ g).mean() < 0:
            g, d = -g, -d
        h = F.silu(torch.from_numpy(Xg @ g)).numpy()
        Wu = np.linalg.lstsq(Xu * h[:, None], Y, rcond=None)[0]
        u, d = _rank1(Wu)
    Ng = _null(Xg[on])
    # project g onto the row space (min-norm representative)
    if Ng.shape[1]:
        g = g - Ng @ (Ng.T @ g)
    checks = 0
    cbg = P.cb["g"]
    # gauge: entries of g OUTSIDE the null-space support are determined up to the scale
    det = np.ones(len(g), bool)
    if Ng.shape[1]:
        det = np.abs(Ng).max(1) < 1e-9
    gd = g * det
    alphas = _joint_gauge(P, gd if gd.any() else g, u, d, top=8)
    for ag in alphas:
        for gs in _solution_set_candidates(cbg, g * ag, Ng)[:16]:
            gs = _snap_vec(cbg, gs)
            h = F.silu(torch.from_numpy(Xg @ gs)).numpy()
            Wu = np.linalg.lstsq(Xu * h[:, None], Y, rcond=None)[0]
            u2, d2 = _rank1(Wu)
            Nu = _null(Xu * h[:, None])
            for au in _gauge_candidates(P.cb["u"], u2, top=4):
                for us in _solution_set_candidates(P.cb["u"], u2 * au, Nu)[:8]:
                    us = _snap_vec(P.cb["u"], us)
                    s_ = h * (Xu @ us)
                    den = s_ @ s_
                    if den <= 0:
                        continue
                    ds = _snap_vec(P.cb["d"], (s_ @ Y) / den)
                    checks += 1
                    gv = np.zeros_like(P.gv[i]); gv[gm] = gs
                    uv = np.zeros_like(P.uv[i]); uv[um] = us
                    dv = np.zeros_like(P.dv[i]); dv[dm] = ds
                    if P.exact_unit(i, gv, uv, dv)[0]:
                        return (gv, uv, dv), checks
                    if checks >= max_checks:
                        return None, checks
    return None, checks


def invert_silu(s, z0, iters=60):
    """z with silu(z) = s, Newton from z0 (keeps the branch of z0: the deep negative branch
    z < -1.2785 or the right branch), fp64."""
    z = z0.copy()
    for _ in range(iters):
        sg = 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))
        f = z * sg - s
        fp = sg * (1.0 + z * (1.0 - sg))
        fp = np.where(np.abs(fp) < 1e-300, 1e-300, fp)
        zn = z - f / fp
        zn = np.where((z0 < -1.2785) & (zn > -1.2785), (z - 1.2785) / 2 - 1.0, zn)
        zn = np.where((z0 >= -1.2785) & (zn < -1.2785), (z - 1.2785) / 2, zn)
        z = zn
    return z


def invert_snap(P, i, gw, uw, dw, iters=6, max_checks=16):
    """B3: (u, d) from the gauge search; then the gate pre-activation of EVERY row with a
    non-zero canonical output is recovered by inverting silu (the OFF-row leaks of
    silu(z < 0) determine z), g = least squares over all those rows, snapped to the
    codebook (null-space enumeration for what is still free)."""
    gm, um, dm = P.gmask[i], P.umask[i], P.dmask[i]
    X32 = P.gX[P.grp[i]]
    X = X32.astype(np.float64)
    Xg = X[:, P.gpos[i][gm]]; Xu = X[:, P.upos[i][um]]
    Y = P.teacher_unit(i, X32).astype(np.float64)
    ymax = np.abs(Y).max()
    if ymax == 0:
        return None, 0
    on = np.abs(Y).max(1) > 1e-6 * ymax
    g, u, d = gw[gm].astype(np.float64), uw[um].astype(np.float64), dw[dm].astype(np.float64)
    for _ in range(iters):
        zu = Xu[on] @ u
        A = Xg[on] * zu[:, None]
        Wg = np.linalg.lstsq(A, Y[on], rcond=None)[0]
        g, d = _rank1(Wg)
        if (Xg[on] @ g).mean() < 0:
            g, d = -g, -d
        h = F.silu(torch.from_numpy(Xg @ g)).numpy()
        Wu = np.linalg.lstsq(Xu * h[:, None], Y, rcond=None)[0]
        u, d = _rank1(Wu)
    c = int(np.argmax(np.abs(d)))
    ju = int(np.argmax(np.abs(u)))
    if u[ju] == 0 or d[c] == 0:
        return None, 0
    checks = 0
    cu, cd = P.cb["u"], P.cb["d"]
    # the (u, d) gauge is fixed by the codebooks alone: u_j -> each codebook value, d_c -> each
    # codebook value; the gate is then re-solved from the data (no gate gauge needed)
    cu_s = cu[np.sign(cu) == np.sign(u[ju])]
    cd_s = cd[np.sign(cd) == np.sign(d[c])]
    cu_s = cu_s[np.argsort(np.abs(np.log(np.abs(cu_s / u[ju]))))]
    for vu in cu_s:
        us_c = u * (vu / u[ju])
        us = _snap_vec(cu, us_c)
        if not np.allclose(us, us_c, rtol=1e-4, atol=0):
            continue
        zu = Xu @ us
        for vd in cd_s:
            dd = d * (vd / d[c])
            ds = _snap_vec(cd, dd)
            if not np.allclose(ds, dd, rtol=1e-4, atol=0):
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                sv = Y[:, c] / (ds[c] * zu)
            rows = np.isfinite(sv) & (Y[:, c] != 0) & (zu != 0)
            if rows.sum() == 0:
                continue
            # branch of each row: ON rows (|y| large) on the right branch, others deep negative
            z0 = np.where(on[rows], 1.0, -30.0)
            z = invert_silu(sv[rows], z0)
            ok_rows = np.isfinite(z)
            gl = np.linalg.lstsq(Xg[rows][ok_rows], z[ok_rows], rcond=None)[0]
            N = _null(Xg[rows][ok_rows])
            cands = _solution_set_candidates(P.cb["g"], gl, N)[:8] if N.shape[1] else [gl]
            for gs in cands:
                gs = _snap_vec(P.cb["g"], gs)
                checks += 1
                gv = np.zeros_like(P.gv[i]); gv[gm] = gs
                uv = np.zeros_like(P.uv[i]); uv[um] = us
                dv = np.zeros_like(P.dv[i]); dv[dm] = ds
                if P.exact_unit(i, gv, uv, dv)[0]:
                    return (gv, uv, dv), checks
                if checks >= max_checks:
                    return None, checks
    return None, checks


def milp_snap(P, i, gw, uw, dw, iters=6, max_combos=6, z_off=110.0, k_near=48, cuts=4):
    """B4: codebook assignment as a small MILP.  (u, d) gauge from the codebooks as in
    invert_snap; then every gate weight picks ONE codebook value (binary choice) such that
    rows with a non-zero canonical output reproduce their gate pre-activation (recovered by
    inverting silu) within a tolerance, and rows whose canonical output is exactly 0 (with
    a non-zero up value) have gate <= -z_off.  Solved with HiGHS (scipy.optimize.milp);
    a candidate that is tolerance-feasible but not bit-exact is excluded by a no-good cut."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    gm, um, dm = P.gmask[i], P.umask[i], P.dmask[i]
    X32 = P.gX[P.grp[i]]
    X = X32.astype(np.float64)
    Xg = X[:, P.gpos[i][gm]]; Xu = X[:, P.upos[i][um]]
    Y = P.teacher_unit(i, X32).astype(np.float64)
    ymax = np.abs(Y).max()
    if ymax == 0:
        return None, 0
    on = np.abs(Y).max(1) > 1e-6 * ymax
    g, u, d = gw[gm].astype(np.float64), uw[um].astype(np.float64), dw[dm].astype(np.float64)
    for _ in range(iters):
        zu_ = Xu[on] @ u
        A = Xg[on] * zu_[:, None]
        Wg = np.linalg.lstsq(A, Y[on], rcond=None)[0]
        g, d = _rank1(Wg)
        if (Xg[on] @ g).mean() < 0:
            g, d = -g, -d
        h = F.silu(torch.from_numpy(Xg @ g)).numpy()
        Wu = np.linalg.lstsq(Xu * h[:, None], Y, rcond=None)[0]
        u, d = _rank1(Wu)
    c = int(np.argmax(np.abs(d))); ju = int(np.argmax(np.abs(u)))
    if u[ju] == 0 or d[c] == 0:
        return None, 0
    cu, cd, cg = P.cb["u"], P.cb["d"], P.cb["g"]
    n = Xg.shape[1]
    # candidate values per gate weight
    if len(cg) <= k_near:
        cand = [cg for _ in range(n)]
    else:
        lcg = np.log(np.abs(cg))
        cand = []
        for k in range(n):
            ref = np.log(abs(g[k]) + 1e-30)
            cand.append(cg[np.argsort(np.abs(lcg - ref))[:k_near]])
    combos = 0
    checks = 0
    cu_s = cu[np.sign(cu) == np.sign(u[ju])]
    cu_s = cu_s[np.argsort(np.abs(np.log(np.abs(cu_s / u[ju]))))]
    cd_s = cd[np.sign(cd) == np.sign(d[c])]
    for vu in cu_s:
        us_c = u * (vu / u[ju]); us = _snap_vec(cu, us_c)
        if not np.allclose(us, us_c, rtol=1e-4, atol=0):
            continue
        zu = Xu @ us
        for vd in cd_s:
            dd = d * (vd / d[c]); ds = _snap_vec(cd, dd)
            if not np.allclose(ds, dd, rtol=1e-4, atol=0):
                continue
            combos += 1
            if combos > max_combos:
                return None, checks
            with np.errstate(divide="ignore", invalid="ignore"):
                sv = Y[:, c] / (ds[c] * zu)
            nzr = np.isfinite(sv) & (Y[:, c] != 0) & (zu != 0)
            offr = (np.abs(Y).max(1) == 0) & (zu != 0)
            z = invert_silu(sv[nzr], np.where(on[nzr], 1.0, -30.0)) if nzr.any() else np.zeros(0)
            okz = np.isfinite(z)
            Aeq = Xg[nzr][okz]; zeq = z[okz]
            Aoff = np.unique(Xg[offr], axis=0) if offr.any() else np.zeros((0, n))
            if Aeq.shape[0]:
                Aeq, ui = np.unique(np.round(Aeq, 12), axis=0, return_index=True)
                zeq = zeq[ui]
            # binaries x[k, v]
            sizes = [len(cv) for cv in cand]
            off = np.cumsum([0] + sizes)
            nv = off[-1]
            rows, lo, hi = [], [], []
            for k in range(n):                                 # one value per weight
                r = np.zeros(nv); r[off[k]:off[k + 1]] = 1; rows.append(r); lo.append(1); hi.append(1)
            def lin(a):                                        # a . g as a row over x
                r = np.zeros(nv)
                for k in range(n):
                    r[off[k]:off[k + 1]] = a[k] * cand[k]
                return r
            for a_, z_ in zip(Aeq, zeq):
                tol = 1e-4 * max(1.0, abs(z_))
                rows.append(lin(a_)); lo.append(z_ - tol); hi.append(z_ + tol)
            for a_ in Aoff:
                rows.append(lin(a_)); lo.append(-np.inf); hi.append(0.0)
            A_ = np.array(rows)
            cons = [LinearConstraint(A_, np.array(lo), np.array(hi))]
            # objective: stay near the continuous estimate (log distance)
            cost = np.concatenate([np.abs(np.log(np.abs(cand[k]) + 1e-30) - np.log(abs(g[k]) + 1e-30)) * 1e-3
                                   for k in range(n)])
            for _cut in range(cuts):
                res = milp(cost, constraints=cons, integrality=np.ones(nv), bounds=Bounds(0, 1),
                           options=dict(time_limit=5.0))
                if res.x is None:
                    break
                xb = np.round(res.x).astype(bool)
                gs = np.array([cand[k][np.argmax(xb[off[k]:off[k + 1]])] for k in range(n)])
                checks += 1
                gv = np.zeros_like(P.gv[i]); gv[gm] = gs
                uv = np.zeros_like(P.uv[i]); uv[um] = us
                dv = np.zeros_like(P.dv[i]); dv[dm] = ds
                if P.exact_unit(i, gv, uv, dv)[0]:
                    return (gv, uv, dv), checks
                cut = xb.astype(float)
                cons.append(LinearConstraint(cut[None], -np.inf, n - 1))
    return None, checks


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
REPAIR = [False]
MILP = [False]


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
    # reporting category only (never used by training): EXERCISED = the canonical gate is
    # >= 0 with a non-zero up value on some domain row (the unit fires in the observed data);
    # constrained units that never fire are only visible through their silu(z < 0) leaks
    for i in range(H):
        X = P.gX[P.grp[i]]
        if X.shape[0] == 0:
            res[i]["exercised"] = False
            continue
        zg = X[:, P.gpos[i][P.gmask[i]]].astype(np.float64) @ P.gv[i][P.gmask[i]]
        zu = X[:, P.upos[i][P.umask[i]]].astype(np.float64) @ P.uv[i][P.umask[i]]
        res[i]["exercised"] = bool(np.any((zg >= 0) & (zu != 0)))
    todo = [i for i in range(H) if i not in set(zero)]
    trained = {}
    if REPAIR[0] and (U.RES / f"layer{L}.json").exists():
        # repair pass: keep the units a previous run made exact, retrain the rest
        old = json.load(open(U.RES / f"layer{L}.json"))["units"]
        tz = np.load(U.OUT / f"trained_L{L}.npz")
        for k, i in enumerate(tz["ids"].tolist()):
            trained[i] = (tz["g"][k], tz["u"][k], tz["d"][k])
        dropped = 0
        for i in range(H):
            if old[i]["exact"] and i in trained and P.exact_unit(i, *trained[i])[0]:
                res[i] = old[i]
                res[i]["from_previous_pass"] = True
            else:
                if old[i]["exact"]:
                    dropped += 1          # exact before, fails on the augmented domain
                    res[i]["cegis_dropped"] = True
                trained.pop(i, None)
                res[i]["hist"] = old[i].get("hist", [])
        log(f"L{L} repair: {dropped} previously exact units fail on the augmented domain")
        todo = [i for i in todo if i not in trained]
        log(f"L{L} repair: {len(trained)} kept, {len(todo)} to retrain")
    for rs in range(restarts):
        for rnd in range(rounds):
            if not todo:
                break
            nxt = []
            for a in range(0, len(todo), chunk):
                ids = todo[a:a + chunk]
                (gw, uw, dw), lu, init = train_continuous(P, ids, seed=10_000 * rs + 100 * rnd + a + L + (500_000 if REPAIR[0] else 0))
                for k, i in enumerate(ids):
                    cont_ok = P.exact_unit(i, gw[k].astype(np.float32), uw[k].astype(np.float32),
                                           dw[k].astype(np.float32))[0]
                    out, tries = nullspace_snap(P, i, gw[k], uw[k], dw[k])
                    if out is None:
                        out, t0_ = invert_snap(P, i, gw[k], uw[k], dw[k])
                        tries += t0_
                    if out is None and MILP[0]:
                        out, t0_ = milp_snap(P, i, gw[k], uw[k], dw[k])
                        tries += t0_
                    if out is None:
                        out, t1 = lsq_snap(P, i, gw[k], uw[k], dw[k])
                        tries += t1
                    if out is None:
                        out, t2 = snap_unit(P, i, gw[k], uw[k], dw[k])
                        tries += t2
                    if out is None and REFIT_FALLBACK[0] and lu[k] < 1e-3:
                        out = snap_refit_unit(P, i, gw[k], uw[k], dw[k])
                        tries += 1000
                    r = res[i]
                    r.setdefault("hist", []).append(dict(restart=rs, round=rnd, cont_loss=float(lu[k]),
                                                         exact_without_snap=bool(cont_ok),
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
    ex = [i for i in range(H) if res[i].get("exercised")]
    summary = dict(layer=L, units=H, unconstrained=len(zero), constrained=H - len(zero),
                   exact=sum(1 for i in range(H) if res[i]["exact"]), relation=rel,
                   exercised=len(ex), exercised_exact=sum(1 for i in ex if res[i]["exact"]),
                   exercised_identical=sum(1 for i in ex if res[i].get("relation") == "identical"),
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
    ap.add_argument("--repair", action="store_true")
    ap.add_argument("--milp", action="store_true")
    a = ap.parse_args()
    REFIT_FALLBACK[0] = a.refit_fallback
    REPAIR[0] = a.repair
    MILP[0] = a.milp
    torch.set_num_threads(a.threads)
    for L in a.layers:
        run_layer(L, rounds=a.rounds, restarts=a.restarts, limit=a.limit)
