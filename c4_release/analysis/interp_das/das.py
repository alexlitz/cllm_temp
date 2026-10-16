#!/usr/bin/env python3
"""das.py — Distributed Alignment Search (Geiger, Wu et al. 2023) on the residual
min-flop replicas, plus the exact mechanism attribution and the Makelov, Lange &
Nanda (2023) illusion checks.

Intervention (site coords c = natural * g):   c' = c_b + U^T U (c_s - c_b),
U (k x d) orthonormal rows, learned.  IIA = fraction of held-out (base, source)
pairs whose intervened output equals the high-level counterfactual BITWISE.

Training: Adam on an unconstrained W (d x k), U = QR(W)^T.  The forward pass is
the EXACT hard machine; gradients use straight-through surrogates only where the
true gradient is identically zero (quantizer round = identity, threshold reads =
sigmoid).  Loss = mean log(1 + Δ²), Δ = (out_real − cf) centred mod 2^32
(flags: out_real − cf).  The rotation is evaluated with the exact hard forward.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from machines import M32, DT, to_i64
from hlm import make_pairs, designed

TWO32 = 2.0 ** 32


# =========================================================================== #
# data
# =========================================================================== #
class SiteData:
    """traces for (base, source) pairs at one site.  Natural units."""

    def __init__(self, m, site, var, dist, n, seed):
        self.m, self.site, self.var = m, site, var
        ab, bb, as_, bs = make_pairs(dist, n, seed)
        self.ab, self.bb, self.as_, self.bs = ab, bb, as_, bs
        xb, hb = m.trace(ab, bb)
        xs, hs = m.trace(as_, bs)
        kind, s = site
        if kind == "r":
            self.Xb, self.Xs = xb[s], xs[s]
            self.xbefore = None
        else:
            self.Xb, self.Xs = hb[s], hs[s]
            self.xbefore = xb[s]
        self.base_out = m.readout(xb[-1])[1]
        self.cf = var.cf(ab, bb, as_, bs)
        self.vb = var.value(ab, bb)
        self.vs = var.value(as_, bs)
        self.n = n
        from hlm import unwrap_target
        uw = unwrap_target(m.name, var.name)
        self.cfu = None if uw is None else uw[1](ab, bb, as_, bs)

    def subset(self, idx):
        o = object.__new__(SiteData)
        o.__dict__.update(self.__dict__)
        for k in ("ab", "bb", "as_", "bs", "Xb", "Xs", "base_out", "cf", "vb", "vs"):
            o.__dict__[k] = self.__dict__[k][idx]
        if self.xbefore is not None:
            o.xbefore = self.xbefore[idx]
        o.n = len(idx)
        return o


def site_g(m, site, geometry):
    kind, s = site
    return m.g(geometry) if kind == "r" else m.gh(s, geometry)


def site_names(m, site):
    kind, s = site
    return m.coord_names() if kind == "r" else list(m.layers[s].unit_names)


def continue_from(m, site, Xpatched, xbefore):
    kind, s = site
    if kind == "r":
        x = m.run_from(Xpatched, s)
    else:
        x = m.run_from_hidden(xbefore, s, Xpatched)
    return m.readout(x)


def train_residual(m, site, Xp, xbefore, cf, unwrap=None):
    """training residual.  Default: readout vs counterfactual, centred mod 2^32.
    unwrap=(value_fn, _): compare a PRE-MASK machine value to the unmasked
    counterfactual instead (removes the mod-2^32 sawtooth; used only as the
    MUL diagnostic — IIA is always scored on the true masked output)."""
    if unwrap is None:
        out_real, _ = continue_from(m, site, Xp, xbefore)
        return residual(m, out_real, cf)
    kind, s = site
    x = m.run_from(Xp, s) if kind == "r" else m.run_from_hidden(xbefore, s, Xp)
    return unwrap[0](m, x) - cf.to(DT)


def intervene(m, site, data, U, g, write_mask=None, read_mask=None):
    """U: (k,d) orthonormal rows in coordinate space.  Optional masks restrict the
    READ (which coordinates of Δc feed U Δc) / the WRITE (which coordinates of the
    resulting change are applied) — the exact mechanism-attribution sub-patches."""
    Cb, Cs = data.Xb * g, data.Xs * g
    dC = Cs - Cb
    if read_mask is not None:
        dC = dC * read_mask
    delta = (dC @ U.T) @ U
    if write_mask is not None:
        delta = delta * write_mask
    Xp = (Cb + delta) / g
    return continue_from(m, site, Xp, data.xbefore)


def iia(m, site, data, U, g, **kw):
    with torch.no_grad():
        _, out = intervene(m, site, data, U, g, **kw)
    return float((out == data.cf).double().mean())


def residual(m, out_real, cf):
    if m.out_kind == "flag":
        return out_real - cf.to(DT)
    d = out_real - cf.to(DT)
    return d - TWO32 * torch.round(d / TWO32).detach()


# =========================================================================== #
# designed subspace (ground truth) -> coordinate-space orthonormal basis
# =========================================================================== #
def designed_basis(m, site, var_name, k):
    D = designed(m.name, var_name, k)
    if site not in D:
        return None
    names = site_names(m, site)
    vecs = []
    for bv in D[site]:
        v = torch.zeros(len(names), dtype=DT)
        for nm, w in bv:
            v[names.index(nm)] = w
        vecs.append(v / v.norm())
    Q, _ = torch.linalg.qr(torch.stack(vecs, 1))
    return Q                                     # (d, m)


def principal_angles(U, Q):
    """U (k,d) rows orthonormal, Q (d,m) cols orthonormal -> angles in degrees
    (min(k,m) of them, ascending)."""
    s = torch.linalg.svdvals(U @ Q).clamp(-1, 1)
    return [math.degrees(math.acos(float(x))) for x in s]


# =========================================================================== #
# exact structure of a site: coordinate roles, downstream rowspace
# =========================================================================== #
def site_roles(m, site, data_b=None):
    """residual: 'live'|'spent'|'future'|'unused' (exact read/write structure);
    hidden: 'active'|'dormant' by in-distribution variance (exact zeros)."""
    kind, s = site
    if kind == "r":
        return m.site_structure(s)
    var = data_b.var(0) if data_b is not None else None
    return ["dormant" if float(v) == 0.0 else "active" for v in var]


def downstream_row_basis(m, site, g):
    """orthonormal basis (d, r) of the downstream-read rowspace in coordinate space."""
    kind, s = site
    if kind == "r":
        rd = m.read_coords_after(s)
        B = torch.zeros(m.D, len(rd), dtype=DT)
        for c, i in enumerate(rd):
            B[i, c] = 1.0
        return B
    R = m.hidden_downstream_rows(s)               # rows in natural hidden coords
    Rc = R / g.unsqueeze(0)                      # x_nat = c/g  ->  R x = (R/g) c
    U_, S_, Vh = torch.linalg.svd(Rc, full_matrices=False)
    r = int((S_ > S_.max() * 1e-12).sum())
    return Vh[:r].T                               # (d, r)


# =========================================================================== #
# DAS training
# =========================================================================== #
LOSSES = {
    "mse": lambda r: (r ** 2).mean(),
    "l1": lambda r: r.abs().mean(),
    "cauchy": lambda r: torch.log1p(r ** 2).mean(),
}


def orth_rows(W):
    Q, R = torch.linalg.qr(W)
    # sign-fix for a continuous parametrization
    Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)
    return Q.T


def train_das(m, site, train, k, seed, geometry="norm", steps=1500, lr=0.02,
              lr_end=1e-10, batch=512, restrict=None, init=None, log_every=0,
              loss_kind="mse", unwrap=None):
    """restrict: optional (d, r) orthonormal basis; U lives in its span.
    init: optional (k, d) initial U (seeded DAS).
    LR schedule: log-linear decay lr -> lr_end.  Byte-exact IIA on a 32-bit
    datapath needs stray components on high-gain readout coordinates < ~1e-10,
    and Adam's limit-cycle amplitude is ~lr, so the decay must reach ~1e-10
    (cosine-to-1e-2·lr leaves ~1e-4 contamination -> IIA 0; measured)."""
    torch.manual_seed(seed)
    g = site_g(m, site, geometry)
    d = g.shape[0]
    r = d if restrict is None else restrict.shape[1]
    if init is not None:
        W0 = init.T if restrict is None else (restrict.T @ init.T)
        W = W0.clone().detach().requires_grad_(True)
    else:
        W = torch.randn(r, k, dtype=DT, requires_grad=True)
    opt = torch.optim.Adam([W], lr=lr)
    gamma = (lr_end / lr) ** (1.0 / max(1, steps))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    Cb_all, Cs_all = train.Xb * g, train.Xs * g
    n = train.n
    gen = torch.Generator().manual_seed(seed + 1000)
    hist = []
    for it in range(steps):
        idx = torch.randint(0, n, (min(batch, n),), generator=gen)
        Ub = orth_rows(W)
        U = Ub if restrict is None else Ub @ restrict.T
        Cb, Cs = Cb_all[idx], Cs_all[idx]
        Xp = (Cb + ((Cs - Cb) @ U.T) @ U) / g
        xbefore = None if train.xbefore is None else train.xbefore[idx]
        cft = train.cf if unwrap is None else train.cfu
        res = train_residual(m, site, Xp, xbefore, cft[idx], unwrap)
        res = torch.nan_to_num(res, nan=1e12, posinf=1e12, neginf=-1e12)
        loss = LOSSES[loss_kind](res)
        opt.zero_grad()
        loss.backward()
        if W.grad is not None:
            W.grad = torch.nan_to_num(W.grad, nan=0.0, posinf=0.0, neginf=0.0)
        opt.step()
        sched.step()
        if log_every and it % log_every == 0:
            hist.append((it, float(loss)))
    with torch.no_grad():
        Ub = orth_rows(W)
        U = Ub if restrict is None else Ub @ restrict.T
    return U.detach(), hist


def train_das_lm(m, site, train, k, seed, geometry="norm", iters=150, n_fit=1024,
                 restrict=None, init=None, lam0=1e-2, log=False, resid_scale=None,
                 unwrap=None):
    """DAS objective (least squares on the intervened output vs the counterfactual)
    optimised with LEVENBERG-MARQUARDT (Marquardt diag scaling) instead of Adam.
    GN/LM is invariant to linear reparametrisation of W, so the ~1e18 condition
    number of byte-exact interventions on a multi-scale value datapath (per-coord
    output sensitivities span 1..2^64) does not stall it; Adam's sign-like early
    steps inject ~lr contamination on every coordinate and collapse to the null
    subspace (measured, see INTERP_DAS.md).  Same objective, same parametrisation
    U = QR(W)^T, random init per seed — only the optimiser differs."""
    torch.manual_seed(seed)
    g = site_g(m, site, geometry)
    d = g.shape[0]
    r = d if restrict is None else restrict.shape[1]
    if init is not None:
        W0 = init.T if restrict is None else (restrict.T @ init.T)
        theta = W0.clone().detach().reshape(-1)
    else:
        theta = torch.randn(r * k, dtype=DT)
    gen = torch.Generator().manual_seed(seed + 77)
    idx = torch.randperm(train.n, generator=gen)[:min(n_fit, train.n)]
    Cb, Cs = train.Xb[idx] * g, train.Xs[idx] * g
    cf = (train.cf if unwrap is None else train.cfu)[idx]
    xbefore = None if train.xbefore is None else train.xbefore[idx]

    def resid(th):
        Ub = orth_rows(th.reshape(r, k))
        U = Ub if restrict is None else Ub @ restrict.T
        Xp = (Cb + ((Cs - Cb) @ U.T) @ U) / g
        res = train_residual(m, site, Xp, xbefore, cf, unwrap)
        res = torch.nan_to_num(res, nan=1e15, posinf=1e15, neginf=-1e15).clamp(-1e15, 1e15)
        if resid_scale is not None:
            res = res / resid_scale
        return res

    def cost(th):
        with torch.no_grad():
            return float((resid(th) ** 2).sum())

    dC = Cs - Cb

    def Ufn(th):
        Ub = orth_rows(th.reshape(r, k))
        return Ub if restrict is None else Ub @ restrict.T

    def jac(th):
        """machine rows are independent -> ONE backward gives every per-pair
        gradient dr_i/dc_i; the U-dependence is a cheap bilinear form."""
        U = Ufn(th).detach()
        Xp = ((Cb + (dC @ U.T) @ U) / g).detach().requires_grad_(True)
        res = train_residual(m, site, Xp, xbefore, cf, unwrap)
        if resid_scale is not None:
            res = res / resid_scale
        res.sum().backward()
        A = torch.nan_to_num(Xp.grad / g, nan=0.0, posinf=0.0, neginf=0.0)
        r_ = torch.nan_to_num(res.detach(), nan=1e15, posinf=1e15, neginf=-1e15).clamp(-1e15, 1e15)

        def s(th_):
            U_ = Ufn(th_)
            return ((A @ U_.T) * (dC @ U_.T)).sum(1)
        J = torch.autograd.functional.jacobian(s, th, vectorize=True, strategy="forward-mode")
        return torch.nan_to_num(J, nan=0.0, posinf=0.0, neginf=0.0), r_

    lam = lam0
    c = cost(theta)
    hist = [c]
    for it in range(iters):
        J, r0 = jac(theta)
        A = J.T @ J
        gv = J.T @ r0
        Dg = torch.diagonal(A).clamp(min=1e-30 * float(torch.diagonal(A).max().clamp(min=1e-300)))
        improved = False
        for _ in range(12):
            try:
                step = torch.linalg.solve(A + lam * torch.diag(Dg), -gv)
            except Exception:
                lam *= 10; continue
            cand = theta + step
            cn = cost(cand)
            if cn < c:
                theta, c = cand, cn
                lam = max(lam / 3.0, 1e-12)
                improved = True
                break
            lam *= 4.0
        hist.append(c)
        if log:
            print(it, f"cost={c:.4g} lam={lam:.2g}")
        if not improved or c == 0.0:
            break
        # renormalise (U depends only on the span of W) to keep LM well scaled
        Wm = theta.reshape(r, k)
        Qw, Rw = torch.linalg.qr(Wm)
        theta = (Qw * torch.sign(torch.diagonal(Rw)).unsqueeze(0)).reshape(-1)
    with torch.no_grad():
        Ub = orth_rows(theta.reshape(r, k))
        U = Ub if restrict is None else Ub @ restrict.T
    return U.detach(), hist


# =========================================================================== #
# evaluation of a subspace: IIA, angles, roles, mechanism attribution, Makelov checks
# =========================================================================== #
def excess(i, floor):
    return (i - floor) / max(1e-12, 1.0 - floor)


def evaluate_subspace(m, site, test, U, geometry, var_name, k_for_design=None,
                      light=False):
    """IIA + angles + EXACT mechanism attribution (ground truth) + the
    practitioner-computable Makelov checks.

    Ground-truth roles (exact, by construction).  Residual site: each coordinate is
    'designed' (support of the variable's designed slot/combination here), else
    live / spent (written, never read again: exact nullspace) / future (unwritten,
    read later: dormant-but-reachable) / unused (unwritten, never read).  Hidden
    site: designed units, other active units, dormant units (exactly 0 in-dist).
    Sub-patches restrict the READ (which coords of Δc feed UΔc) or the WRITE
    (which coords of the change are applied) to one role class; a channel
    'carries' the effect if its sub-patch keeps >= 90% of the excess IIA.

    Makelov checks (no ground truth needed):
      C1 (needs downstream weights): patch only the rowspace component of the
          subspace; flag if excess IIA drops by > 0.2.
      C2 (data only): dormant subspace = zero-variance directions of the site's
          in-distribution activations; remove the patch's component in it; flag
          if excess IIA drops by > 0.2.  (Also reported: the fraction of the
          patch's movement energy lying in the dormant subspace.)"""
    g = site_g(m, site, geometry)
    d = g.shape[0]
    k = U.shape[0]
    floor = float((test.base_out == test.cf).double().mean())
    out = {"iia": iia(m, site, test, U, g), "floor": floor, "k": k}
    E = out["excess"] = excess(out["iia"], floor)
    Q = designed_basis(m, site, var_name, k_for_design or k)
    out["designed"] = Q is not None
    if Q is not None:
        out["angles_deg"] = principal_angles(U, Q)
        out["max_angle_deg"] = max(out["angles_deg"])
        out["min_angle_deg"] = min(out["angles_deg"])
    if light:
        return out
    kind, s = site
    dsupp = set() if Q is None else set(torch.nonzero(Q.abs().sum(1) > 0).flatten().tolist())
    if kind == "r":
        struct = m.site_structure(s)
    else:
        vb = test.Xb.var(0)
        struct = ["dormant" if float(v) == 0.0 else "active" for v in vb]
    roles = ["designed" if i in dsupp else struct[i] for i in range(d)]
    Ecoord = (U ** 2).sum(0)
    out["energy_by_role"] = {r_: float(Ecoord[[i for i in range(d) if roles[i] == r_]].sum()) / k
                             for r_ in sorted(set(roles))}

    def mask(rs):
        return torch.tensor([1.0 if roles[i] in rs else 0.0 for i in range(d)], dtype=DT)
    if kind == "r":
        wset, rset = ("designed", "live", "future"), ("designed", "live", "spent")
    else:
        wset, rset = ("designed", "active", "dormant"), ("designed", "active")
    out["E_write"] = {w: excess(iia(m, site, test, U, g, write_mask=mask({w})), floor) for w in wset}
    out["E_read"] = {r_: excess(iia(m, site, test, U, g, read_mask=mask({r_})), floor) for r_ in rset}
    out["gt_label"] = gt_label(out, Q is not None)
    # ---- C1: rowspace / nullspace (Makelov) ----
    Brow = downstream_row_basis(m, site, g)
    Urow = U @ (Brow @ Brow.T)
    Unull = U - Urow
    out["null_frac"] = float((Unull ** 2).sum()) / k

    def orthk(M):
        _, Ss, Vh = torch.linalg.svd(M, full_matrices=False)
        keep = Ss > 1e-9
        return Vh[keep] if keep.any() else None
    Ur, Un = orthk(Urow), orthk(Unull)
    out["E_rowspace_only"] = excess(iia(m, site, test, Ur, g), floor) if Ur is not None else 0.0
    out["E_nullspace_only"] = excess(iia(m, site, test, Un, g), floor) if Un is not None else 0.0
    out["C1_flag"] = bool(E > 0.5 and out["E_rowspace_only"] < E - 0.2)
    # ---- C2: data-only dormancy ----
    Cb = test.Xb * g
    Fz = dormant_functionals(Cb)                     # (n_f, d) constant-on-data functionals
    out["n_dormant_dirs"] = int(Fz.shape[0])
    dC = (test.Xs - test.Xb) * g
    mv = (dC @ U.T) @ U
    if Fz.shape[0] > 0:
        Pkeep = torch.eye(d, dtype=DT) - Fz.T @ torch.linalg.pinv(Fz @ Fz.T) @ Fz
        mv_k = mv @ Pkeep
        out["dormant_move_frac"] = float(((mv - mv_k) ** 2).sum() / (mv ** 2).sum().clamp(min=1e-300))
        with torch.no_grad():
            Xp = (Cb + mv_k) / g
            _, o2 = continue_from(m, site, Xp, test.xbefore)
        out["E_no_dormant"] = excess(float((o2 == test.cf).double().mean()), floor)
    else:
        out["dormant_move_frac"] = 0.0
        out["E_no_dormant"] = E
    out["C2_flag"] = bool(E > 0.5 and out["E_no_dormant"] < E - 0.2)
    # C2c: coordinate-only variant (remove movement on zero-variance COORDINATES
    # only — the "dead neuron / empty dim" version of the dormancy check)
    zc = (Cb.std(0) <= 1e-300).to(DT)
    with torch.no_grad():
        Xp = (Cb + mv * (1.0 - zc)) / g
        _, o3 = continue_from(m, site, Xp, test.xbefore)
    out["E_no_dormant_coord"] = excess(float((o3 == test.cf).double().mean()), floor)
    out["C2c_flag"] = bool(E > 0.5 and out["E_no_dormant_coord"] < E - 0.2)
    out["flagged"] = out["C1_flag"] or out["C2_flag"]
    return out


def dormant_functionals(C, tol=1e-10):
    """Linear functionals f (rows) with f·c constant on the data (what a
    practitioner gets from PCA of site activations): zero-variance coordinates,
    plus zero-eigenvalue directions of the standardized covariance (exact linear
    dependencies, e.g. redundant copies).  Returned in coordinate space."""
    sd = C.std(0)
    zero = sd <= 1e-300
    F = [torch.nn.functional.one_hot(torch.tensor(i), C.shape[1]).to(DT)
         for i in torch.nonzero(zero).flatten().tolist()]
    nz = torch.nonzero(~zero).flatten()
    if len(nz) > 1:
        Z = (C[:, nz] - C[:, nz].mean(0)) / sd[nz]
        ev_, evec = torch.linalg.eigh(torch.cov(Z.T))
        for j in torch.nonzero(ev_ <= tol * max(float(ev_.max()), 1e-300)).flatten().tolist():
            f = torch.zeros(C.shape[1], dtype=DT)
            f[nz] = evec[:, j] / sd[nz]
            F.append(f / f.norm())
    return torch.stack(F) if F else torch.zeros(0, C.shape[1], dtype=DT)


def gt_label(o, has_design):
    E = o["excess"]
    if E < 0.9:
        return "fail"
    W, R = o["E_write"], o["E_read"]
    if has_design and W["designed"] >= 0.9 * E and R["designed"] >= 0.9 * E:
        return "faithful"
    w = [k for k, v in W.items() if v >= 0.9 * E]
    r_ = [k for k, v in R.items() if v >= 0.9 * E]
    wl = w[0] if len(w) == 1 else ("mix" if not w else "+".join(w))
    rl = r_[0] if len(r_) == 1 else ("mix" if not r_ else "+".join(r_))
    return f"illusion[read:{rl},write:{wl}]"


def subspace_from_coords(m, site, coords_weights_list):
    names = site_names(m, site)
    vecs = []
    for cw in coords_weights_list:
        v = torch.zeros(len(names), dtype=DT)
        for nm, w in cw:
            v[names.index(nm)] = w
        vecs.append(v)
    Q, _ = torch.linalg.qr(torch.stack(vecs, 1))
    return Q.T
