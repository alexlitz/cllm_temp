#!/usr/bin/env python3
r"""train_rung1.py — train the fp64 min-param twin FROM RANDOM WEIGHTS to byte-exact.

*[draft — AI-written, pending review]*

Every position of twin.SPEC is initialised  w = sinh(u),  u ~ N(0, 1)  (seeded).
The sinh map is applied UNIFORMLY to every weight (it does not know which weights
are scales); it lets Adam reach magnitudes like 2^32 in a few hundred steps.

Curriculum
  stage 1  per-unit, on each unit's local domain (exhaustive where it is small:
           dec 40, add 131,072, bit 12, cam 256, cmp-combo 3; sampled + CEGIS where
           it is not: mul 2^32, cmp 2^33 deltas, fold 2^32, shift 2^32x33, div 2^32)
  stage 2  composed step: routing R (+ framing scalars) on single-step teacher
           transitions of the SHIPPED machine, units frozen
  stage 3  programs: autoregressive runs of gate programs, CEGIS on failing steps
Per unit:  (A) continuous Adam on a margin / hinge / relative-error loss,
           (B) straight-through (STE) training with every weight forward-snapped to
               an 8-bit-mantissa dyadic grid,
           (C) greedy coarsening: each weight is moved to the coarsest dyadic
               candidate (0, +-2^k, small integer, then 2..8 mantissa bits) that
               keeps the unit exact on its check set,
           (D) exact check on the unit's check domain; counterexamples join the
               training set and (B)-(D) repeat (CEGIS) until the check passes.
The div log seeds (div.L16, div.Ld) are left continuous fp64 (their exact values
are logarithms; the shipped runtime computes them with torch.log) and are polished
with L-BFGS after the rest of the unit is snapped.

Usage:
  python train_rung1.py --arm masked --seed 0
  python train_rung1.py --arm unmasked --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin as T  # noqa: E402
import teacher as TE  # noqa: E402
from c4vm_minflop import isa  # noqa: E402

DT = torch.float64
F = torch.nn.functional
LOG = []


def log(msg, **kw):
    line = f"[{time.time() - T0:7.1f}s] {msg}" + (" " + json.dumps(kw, default=str) if kw else "")
    print(line, flush=True)
    LOG.append(dict(t=round(time.time() - T0, 1), msg=msg, **kw))


# --------------------------------------------------------------------------- #
# parameters
# --------------------------------------------------------------------------- #
class Params:
    def __init__(self, seed, names):
        g = torch.Generator().manual_seed(seed)
        self.seed = seed
        self.u = {k: torch.randn(T.SPEC[k] or (), generator=g, dtype=DT) for k in names}
        for v in self.u.values():
            v.requires_grad_(True)
        self.fixed = {}          # name -> float tensor (snapped, frozen)
        self.cont = set()        # names exempt from snapping
        self.efix = {}           # name -> (bool mask, values): element-level fixes
        self.init = {k: torch.sinh(v.detach()).clone() for k, v in self.u.items()}

    def w(self, k):
        return torch.sinh(self.u[k].clamp(-60, 60))

    def theta(self, names, ste_bits=None):
        out = {}
        for k in names:
            if k in self.fixed:
                out[k] = self.fixed[k]
                continue
            w = self.w(k)
            if k in self.efix:
                m, v = self.efix[k]
                w = torch.where(m, v, w)
            if ste_bits is not None and k not in self.cont:
                q = snap_bits(w.detach(), ste_bits)
                w = w + (q - w).detach()
            out[k] = w
        return out

    def values(self, names):
        out = {}
        for k in names:
            if k in self.fixed:
                out[k] = self.fixed[k].clone()
            else:
                w = self.w(k).detach().clone()
                if k in self.efix:
                    m, v = self.efix[k]
                    w = torch.where(m, v, w)
                out[k] = w
        return out


def snap_bits(w, bits):
    """nearest value with a `bits`-bit mantissa (0 stays 0)."""
    a = w.abs()
    e = torch.floor(torch.log2(a.clamp(min=1e-300)))
    q = 2.0 ** (e - bits + 1)
    s = torch.round(a / q) * q
    return torch.where(a < 2.0 ** -60, torch.zeros_like(w), torch.sign(w) * s)


def candidates(x):
    """coarse -> fine dyadic candidates for a scalar x."""
    c = [0.0]
    if x != 0:
        a, s = abs(x), math.copysign(1.0, x)
        k = math.log2(a)
        c += [s * 2.0 ** math.floor(k), s * 2.0 ** math.ceil(k)]
        if a <= 64:
            c += [float(round(x))]
        for b in range(2, 9):
            c.append(float(snap_bits(torch.tensor(x, dtype=DT), b)))
    out = []
    for v in c:
        if v not in out:
            out.append(v)
    # within a complexity level prefer the closer value
    return out


def ext_candidates(x, max_n=40):
    """candidates for snap-and-refit: 0, every power of two 2^k (k in [-24, 40]) by
    log-distance, integers |n| <= 64 by distance, then 2..8-bit mantissas."""
    c = [0.0]
    s = math.copysign(1.0, x) if x != 0 else 1.0
    l2 = math.log2(abs(x)) if x != 0 else 0.0
    ks = sorted(range(-24, 41), key=lambda k: abs(k - l2))
    c += [s * 2.0 ** k for k in ks[:14]]
    c += sorted({float(n) for n in range(-64, 65) if n != 0}, key=lambda v: abs(v - x))[:6]
    for b in range(2, 9):
        c.append(float(snap_bits(torch.tensor(x, dtype=DT), b)))
    # sign-flipped powers of two last (a weight may need to cross zero, e.g. a
    # gate that trained into silu's negative side)
    c += [-s * 2.0 ** k for k in sorted(range(-8, 11), key=lambda k: abs(k - l2))[:12]]
    out = []
    for v in c:
        if v not in out:
            out.append(v)
    return out[:max_n]


def _lbfgs_free(P, names, loss, iters=100):
    params = [P.u[k] for k in names if k not in P.fixed]
    if not params:
        return float(loss(P.theta(names)))
    opt = torch.optim.LBFGS(params, lr=1, max_iter=iters, tolerance_grad=1e-40,
                            tolerance_change=1e-40, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        L = loss(P.theta(names))
        if L.requires_grad:
            L.backward()
        return L
    try:
        opt.step(closure)
    except Exception:
        pass
    return float(loss(P.theta(names)).detach())


def snap_refit(P, names, loss, exact, tag, budget_s=900, tol=1e-24):
    """sequential snapping with refit: elements are snapped most-confident first
    (smallest relative distance to their coarsest candidate); for each, the
    coarse->fine candidates are tried and the first one after which an L-BFGS
    refit of the still-free elements brings the loss back under `tol` is kept.
    No backtracking: if an element has no feasible candidate the attempt fails."""
    free = [k for k in names if k not in P.fixed and k not in P.cont]
    t0 = time.time()
    elems = []
    for k in free:
        flat = P.values([k])[k].reshape(-1)
        for i in range(flat.numel()):
            x = float(flat[i])
            c0 = ext_candidates(x)
            dist = min(abs(c - x) / (abs(x) + 1e-12) for c in c0[:8]) if c0 else 1.0
            elems.append((dist, k, i, x))
    elems.sort()
    # TIED GROUPS: elements whose trained values agree to 1e-3 (relative) are
    # snapped together (a coupled scale direction, e.g. the three up-weights of a
    # gate, cannot be moved one element at a time by a local refit)
    groups, used = [], set()
    for d, k, i, x in elems:
        if (k, i) in used:
            continue
        mem = [(k, i)]
        used.add((k, i))
        for d2, k2, i2, x2 in elems:
            if (k2, i2) not in used and x != 0 and abs(x2 - x) <= 1e-3 * abs(x):
                mem.append((k2, i2)); used.add((k2, i2))
        groups.append((d, mem, x))
    elems = groups
    fixedvals = {k: P.values([k])[k].clone() for k in free}
    fixmask = {k: torch.zeros_like(fixedvals[k], dtype=torch.bool) for k in free}
    tries = [0]
    deadline = t0 + budget_s
    deadline_box = [deadline]

    def set_fix():
        for kk in free:
            if fixmask[kk].any():
                P.efix[kk] = (fixmask[kk].clone(), fixedvals[kk].clone())
            else:
                P.efix.pop(kk, None)

    def dfs(done):
        """depth-first with backtracking and DYNAMIC element order: at each node
        any not-yet-snapped element may be snapped next (most-confident first);
        a (element, candidate) pair is feasible if an L-BFGS refit of the still
        free elements brings the loss under tol (or, at the last element, the
        unit is exact)."""
        if len(done) == len(elems):
            return exact(P.values(names))
        saved_u = {kk: P.u[kk].detach().clone() for kk in free}
        for gi, (_d, mem, _x0) in enumerate(elems):
            if gi in done:
                continue
            k0, i0 = mem[0]
            x = float(P.values([k0])[k0].reshape(-1)[i0])
            for cnd in ext_candidates(x):
                if time.time() > deadline_box[0]:
                    return False
                tries[0] += 1
                for kk in free:
                    P.u[kk].data.copy_(saved_u[kk])
                for k, i in mem:
                    fixmask[k].reshape(-1)[i] = True
                    fixedvals[k].reshape(-1)[i] = cnd
                set_fix()
                L = _lbfgs_free(P, names, loss)
                last = len(done) == len(elems) - 1
                if L <= tol or (last and exact(P.values(names))):
                    if dfs(done | {gi}):
                        return True
                for k, i in mem:
                    fixmask[k].reshape(-1)[i] = False
                set_fix()
        for kk in free:
            P.u[kk].data.copy_(saved_u[kk])
        return False

    # pass 1 (rooted): every group may be the FIRST one snapped; for each feasible
    # (group, candidate) root a depth-first completion runs with a 4 s budget
    saved0 = {kk: P.u[kk].detach().clone() for kk in free}
    ok = False
    # roots: least-confident group first (the weight furthest from any coarse value
    # is the one the continuous basin got "wrong")
    for gi in sorted(range(len(elems)), key=lambda g: -elems[g][0]):
        _d, mem, x = elems[gi]
        for cnd in ext_candidates(x):
            if time.time() > deadline:
                break
            tries[0] += 1
            for kk in free:
                P.u[kk].data.copy_(saved0[kk])
            for k, i in mem:
                fixmask[k].reshape(-1)[i] = True
                fixedvals[k].reshape(-1)[i] = cnd
            set_fix()
            L = _lbfgs_free(P, names, loss)
            if L <= tol:
                # bounded depth-first completion from this root choice
                sub = [time.time() + 4.0]
                outer = deadline
                deadline_box[0] = min(outer, sub[0])
                if dfs(frozenset({gi})):
                    ok = True
                    break
                deadline_box[0] = outer
            for k, i in mem:
                fixmask[k].reshape(-1)[i] = False
            set_fix()
        if ok:
            break
    if ok:
        log(f"{tag}: snap-refit (rooted DFS) found", tries=tries[0])
    else:
        for kk in free:
            P.u[kk].data.copy_(saved0[kk])
        deadline_box[0] = deadline
        ok = dfs(frozenset())
    th = P.values(names)
    for kk in free:
        P.efix.pop(kk, None)
    if ok and exact(th):
        for kk in free:
            P.fixed[kk] = th[kk].clone()
        log(f"{tag}: snap-refit (DFS) exact", tries=tries[0])
        return True, tries[0]
    return False, tries[0]


def adam_fit(P, names, loss_fn, steps, lr, ste_bits=None, tol=float("-inf"), every=200, tag=""):
    params = [P.u[k] for k in names if k not in P.fixed]
    if not params:
        return float(loss_fn(P.theta(names, ste_bits)))
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.01)
    L = None
    for it in range(steps):
        opt.zero_grad()
        L = loss_fn(P.theta(names, ste_bits))
        if not torch.isfinite(L):
            raise FloatingPointError(f"{tag}: non-finite loss at {it}")
        if float(L.detach()) <= tol:
            break
        L.backward()
        opt.step()
        sched.step()
    return float(L)


def greedy_snap(P, names, exact_fn, tag, coarse_init=False):
    """move every free (non-continuous) weight to its coarsest exact candidate."""
    order = []
    for k in names:
        if k in P.fixed or k in P.cont:
            continue
        order.append(k)
    th = P.values(names)
    # STE grid as fallback
    for k in order:
        if coarse_init:
            # start from the coarsest candidate within 2% (routing / offsets)
            flat = th[k].reshape(-1).clone()
            for i in range(flat.numel()):
                x = float(flat[i])
                c = next((c for c in candidates(x) if abs(c - x) <= 0.02 * max(1.0, abs(x))), None)
                flat[i] = c if c is not None else float(snap_bits(torch.tensor(x, dtype=DT), 8))
            th[k] = flat.reshape(th[k].shape)
        else:
            th[k] = snap_bits(th[k], 8)
    if not exact_fn(th):
        return False
    for k in order:
        flat = th[k].reshape(-1)
        for i in range(flat.numel()):
            x = float(flat[i])
            for cnd in candidates(x):
                if cnd == x:
                    break
                old = float(flat[i])
                flat[i] = cnd
                th[k] = flat.reshape(th[k].shape)
                if exact_fn(th):
                    break
                flat[i] = old
                th[k] = flat.reshape(th[k].shape)
    for k in order:
        P.fixed[k] = th[k].clone()
    return True


# --------------------------------------------------------------------------- #
# units: data, loss, exact check (check = local CEGIS checker; full-domain proofs
# are check_units_trained.py on the queue)
# --------------------------------------------------------------------------- #
def u_dec():
    names = ["dec.c"]
    op = torch.arange(40, dtype=DT)

    def loss(th):
        lg = T.dec_logits(th, op) / 40.0
        y = lg.gather(1, torch.arange(40).unsqueeze(1))
        return F.relu(1.0 / 40.0 + lg - y).sum(-1).mean() - 1.0 / 40.0

    def exact(th):
        return bool((T.dec_logits(th, op).argmax(-1) == torch.arange(40)).all())

    def phase_a(P):
        # temperature-annealed cross-entropy (a fixed temperature collapses the
        # centres from random init: measured 0/6 seeds at tau 1 and 0.1, and the
        # plain multi-class hinge collapses too); then the margin hinge
        y = torch.arange(40)
        for tau in (40, 20, 10, 5, 2, 1, 0.5):
            adam_fit(P, names, lambda th: F.cross_entropy(T.dec_logits(th, op) / tau, y),
                     1000, 0.05, tag="dec")
        return adam_fit(P, names, loss, 1000, 0.005, tag="dec")
    return names, loss, exact, phase_a


def u_add():
    names = ["add.wa", "add.wb", "add.wc", "add.wd", "add.mb", "add.rad"]
    a, b, c = torch.meshgrid(torch.arange(256.), torch.arange(256.), torch.arange(2.),
                             indexing="ij")
    a, b, c = a.reshape(-1).to(DT), b.reshape(-1).to(DT), c.reshape(-1).to(DT)
    t = a + b + c
    k = (t >= 256).to(DT)
    r = t - 256 * k
    rng = np.random.default_rng(11)
    W = torch.tensor(rng.integers(0, 1 << 32, (4096, 2)), dtype=DT)

    # class-balanced weights: every (sum t, carry-in c) class weighs the same, so the
    # rare small sums (where a non-saturated silu is wrong) are not drowned out
    cls = (t * 2 + c).to(torch.int64)
    cnt = torch.bincount(cls).to(DT)
    wbal = (1.0 / cnt[cls]); wbal = wbal / wbal.sum()

    def loss(th):
        raw = th["add.wd"] * T.silu(th["add.wa"] * a + th["add.wb"] * b + th["add.wc"] * c)
        l1 = ((((raw - t) / (1 + t)) ** 2) * wbal).sum() + (((raw - t) / (1 + t)) ** 2).max()
        # the modulus sees the exact sum (teacher forcing), so its error does not
        # leak into the gate weights through raw
        l2 = (((t - th["add.mb"] * k - r) / 256) ** 2).mean()
        # radix: recombine of exact columns
        cols = [((W[:, 0].to(torch.int64) >> (8 * j)) & 0xFF).to(DT) for j in range(4)]
        rec = sum(cols[j] * th["add.rad"] ** j for j in range(4))
        l3 = (((rec - W[:, 0]) / 2 ** 32) ** 2).mean()
        return l1 + l2 + l3

    def exact(th):
        raw, cout, res = T.add_column(th, a, b, c)
        ok = bool(((res == r) & (cout == k)).all())
        if not ok:
            return False
        s = T.add32(th, W[:, 0], W[:, 1])
        d = T.add32(th, W[:, 0], W[:, 1], sub=True)
        wi = W.to(torch.int64)
        return bool((s.to(torch.int64) == ((wi[:, 0] + wi[:, 1]) & 0xFFFFFFFF)).all()
                    and (d.to(torch.int64) == ((wi[:, 0] - wi[:, 1]) & 0xFFFFFFFF)).all())

    def phase_a(P):
        # curriculum on operand magnitude (a, b < M, M = 2..256): from random init the
        # full domain lands in silu's flat negative side (measured: 4/4 restarts at
        # loss 0.228); small operands keep the gate in its active region first
        full = (a, b, c, t, k, r, wbal)
        for M in (2, 4, 16, 64, 256):
            m = (full[0] < M) & (full[1] < M)
            sub = [x[m] for x in full]
            sub[6] = sub[6] / sub[6].sum()
            set_data(*sub)
            adam_fit(P, names, loss, 800, 0.05, tag="add")
        set_data(*full)
        return adam_fit(P, names, loss, 2000, 0.005, tag="add")

    def set_data(*xs):
        nonlocal a, b, c, t, k, r, wbal
        a, b, c, t, k, r, wbal = xs
    return names, loss, exact, phase_a


def u_mul():
    names = ["mul.wu", "mul.wg", "mul.wd", "mul.wH"]
    rng = np.random.default_rng(12)
    A = list(rng.integers(0, 65536, 4000)) + list(range(0, 300)) + [65535, 65534, 32768]
    B = list(rng.integers(0, 65536, len(A)))
    data = {"a": torch.tensor(A, dtype=DT), "b": torch.tensor(B, dtype=DT)}
    W = torch.tensor(rng.integers(0, 1 << 32, (4096, 2)), dtype=DT)
    allA = torch.arange(65536, dtype=DT)

    def loss(th):
        a, b = data["a"], data["b"]
        p = T.mul_gate(th, a, b)
        l1 = (((p - a * b) / (a * b + 1)) ** 2).mean()
        ai, bi = W[:, 0].to(torch.int64), W[:, 1].to(torch.int64)
        al, ah = (ai & 0xFFFF).to(DT), (ai >> 16).to(DT)
        bl, bh = (bi & 0xFFFF).to(DT), (bi >> 16).to(DT)
        low = al * bl + (al * bh + ah * bl) * th["mul.wH"]
        lw = al * bl + (al * bh + ah * bl) * 65536.0
        return l1 + (((low - lw) / (lw + 1)) ** 2).mean()

    def exact(th):
        # local checker: every 16-bit a against 64 b values incl. extremes,
        # and the sampled pairs; full domain in check_units_trained.py
        bs = torch.tensor([0, 1, 2, 3, 255, 256, 32767, 32768, 65534, 65535] +
                          list(rng.integers(0, 65536, 54)), dtype=DT)
        for bv in bs:
            p = T.mul_gate(th, allA, bv.expand(65536))
            bad = (p != allA * bv).nonzero()
            if bad.numel():
                i = int(bad[0])
                data["a"] = torch.cat([data["a"], allA[i:i + 1]])
                data["b"] = torch.cat([data["b"], bv.reshape(1)])
                return False
        p = T.mul_gate(th, data["a"], data["b"])
        if not bool((p == data["a"] * data["b"]).all()):
            return False
        r = T.mul32(th, W[:, 0], W[:, 1])
        wi = W.to(torch.int64)
        return bool((r.to(torch.int64) == ((wi[:, 0] * wi[:, 1]) & 0xFFFFFFFF)).all())
    return names, loss, exact, None


def u_bit():
    names = ["bit.wu", "bit.wd", "bit.comb", "bit.w2"]
    a = torch.tensor([0., 0., 1., 1.], dtype=DT)
    b = torch.tensor([0., 1., 0., 1.], dtype=DT)
    tg = [a + b - a * b, a * b, a + b - 2 * a * b]
    rng = np.random.default_rng(13)
    W = torch.tensor(rng.integers(0, 1 << 32, (4096, 2)), dtype=DT)
    W[0] = 0xFFFFFFFF
    wi = W.to(torch.int64)
    ref = [wi[:, 0] | wi[:, 1], wi[:, 0] & wi[:, 1], wi[:, 0] ^ wi[:, 1]]
    Wl = W[:256]                       # loss uses 256 words; the exact check all 4096

    def loss(th):
        rs = T.bit_lane(th, a, b)
        l1 = sum(((r - t) ** 2).mean() for r, t in zip(rs, tg))
        sh = torch.arange(32)
        bits = ((Wl[:, 0].to(torch.int64).unsqueeze(-1) >> sh) & 1).to(DT)
        rec = (bits * th["bit.w2"] ** sh.to(DT)).sum(-1)
        return l1 + (((rec - Wl[:, 0]) / 2 ** 32) ** 2).mean()

    def exact(th):
        rs = T.bit_lane(th, a, b)
        if not all(bool((r == t).all()) for r, t in zip(rs, tg)):
            return False
        out = T.bitwise32(th, W[:, 0], W[:, 1])
        return all(bool((o.to(torch.int64) == r).all()) for o, r in zip(out, ref))
    return names, loss, exact, None


def _deltas(rng):
    d = [0] * 64 + list(range(-300, 301))
    mag = np.exp(rng.uniform(0, math.log(2 ** 32 - 1), 4000)).astype(np.int64)
    d += list(mag) + list(-mag) + [2 ** 32 - 1, -(2 ** 32 - 1), 2 ** 31, -(2 ** 31)]
    return torch.tensor(d, dtype=DT)


def u_cmp():
    names = ["cmp.s", "cmp.b", "cmp.d", "cmp.teq", "cmp.lt", "cmp.gt", "cmp.combo",
             "fold.sign", "fold.fold"]
    rng = np.random.default_rng(14)
    data = {"d": _deltas(rng)}
    V = torch.tensor(list(rng.integers(0, 1 << 32, 4000)) +
                     [2 ** 31 - 1, 2 ** 31, 2 ** 31 + 1, 0, 2 ** 32 - 1, 2 ** 31 - 2], dtype=DT)
    feats_t = torch.tensor([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]], dtype=DT)
    combo_t = torch.tensor([[1, 0, 0], [0, 1, 1], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]],
                           dtype=DT)          # EQ NE LT GT LE GE  x  (eq-pattern, lt-, gt-)
    m = 0.25

    def loss(th):
        d = data["d"]
        z = T.zd(th, d)
        y0 = d == 0
        l_eq = torch.where(y0, F.relu(th["cmp.teq"] + m - z), F.relu(z - th["cmp.teq"] + m))
        ds = d / (1 + d.abs())
        L, G = th["cmp.lt"], th["cmp.gt"]
        lt_y = torch.where(d < 0, 1.0, -1.0)
        gt_y = torch.where(d > 0, 1.0, -1.0)
        l_lt = F.relu(m - lt_y * (L[0] * d + L[1]) / (1 + d.abs()))
        l_gt = F.relu(m - gt_y * (G[0] * d + G[1]) / (1 + d.abs()))
        # fold: threshold v >= sign <=> v >= 2^31, and v - fold for those
        y = V >= 2 ** 31
        g = V - th["fold.sign"]
        l_f = torch.where(y, F.relu(-g), F.relu(g + 0.5))
        vs = torch.where(y, V - th["fold.fold"], V)
        vt = torch.where(y, V - 2.0 ** 32, V)
        l_v = ((vs - vt) / 2 ** 31) ** 2
        C = th["cmp.combo"]
        out = feats_t @ C.T                              # (3 patterns, 6 ops)
        l_c = ((out - combo_t.T) ** 2).mean()
        return (l_eq.mean() + l_lt.mean() + l_gt.mean() + l_f.mean() + l_v.mean() + l_c)
    _ = None

    def exact(th):
        # local window: all |d| <= 2^18, the sampled deltas, fold boundary
        d = torch.cat([torch.arange(-(1 << 18), (1 << 18) + 1, dtype=DT), _deltas(rng)])
        eq, lt, gt = T.cmp_feats(th, d)
        bad = (eq != (d == 0).to(DT)) | (lt != (d < 0).to(DT)) | (gt != (d > 0).to(DT))
        if bad.any():
            data["d"] = torch.cat([data["d"], d[bad][:256]])
            return False
        vs = T.fold_signed(th, V)
        if not bool((vs == torch.where(V >= 2 ** 31, V - 2.0 ** 32, V)).all()):
            return False
        out = feats_t @ torch.as_tensor(th["cmp.combo"]).T
        return bool((out == combo_t.T).all())
    return names, loss, exact, None


def u_shift():
    names = ["shift.w2"]
    rng = np.random.default_rng(15)
    n = torch.tensor(rng.integers(0, 33, 4000), dtype=DT)
    v = torch.tensor(rng.integers(0, 1 << 32, 4000), dtype=DT)

    def loss(th):
        # targets: the unmasked SHL scale and SHR quotient (relative error)
        p = v * th["shift.w2"] ** n
        q = v / th["shift.w2"] ** n
        return ((((p - v * 2.0 ** n) / (v * 2.0 ** n + 1)) ** 2).mean()
                + (((q - v / 2.0 ** n) / (v / 2.0 ** n + 1)) ** 2).mean())

    def exact(th):
        full = {**FOLD_EXACT, **th}
        nn = torch.arange(0, 41, dtype=DT).repeat_interleave(64)
        vv = torch.tensor(rng.integers(0, 1 << 32, nn.numel()), dtype=DT)
        vv[:41] = 2 ** 32 - 1
        shl, shr = T.shift2(full, vv, nn)
        vi, ni = vv.to(torch.int64), nn.to(torch.int64)
        want_shl = torch.where(ni < 32, (vi << ni.clamp(max=31)) & 0xFFFFFFFF, 0)
        want_shl = torch.where(ni < 32, (vi * (2 ** ni.clamp(max=31))) & 0xFFFFFFFF, 0)
        vs = torch.where(vi >= 2 ** 31, vi - 2 ** 32, vi)
        want_shr = torch.where(ni < 32, (vs >> ni.clamp(max=31)) & 0xFFFFFFFF,
                               torch.where(vs < 0, 0xFFFFFFFF, 0))
        return bool((shl.to(torch.int64) == want_shl).all() and
                    (shr.to(torch.int64) == want_shr).all())
    return names, loss, exact, None


FOLD_EXACT = {}


def div_bound_ok(th, bs):
    """the DIV64 proof criterion on divisors bs: 1/2 + 2^32*D < 1 with
    D = E + 2^-53 + E*2^-53, E = max|fl(r*d) - 1| + 2^-53."""
    r = T.recip(th, bs)
    E = float((r * bs - 1).abs().max()) + 2.0 ** -53
    D = E + 2.0 ** -53 + E * 2.0 ** -53
    return 0.5 + 2.0 ** 32 * D < 1.0, E


def u_div():
    names = ["div.L16", "div.Ld", "div.wq", "div.route", "div.sinkv"]
    rng = np.random.default_rng(16)
    single = [d * 16 ** j + 1 for j in range(8) for d in range(1, 16) if d * 16 ** j + 1 < 2 ** 32]
    data = {"b": torch.tensor(list(range(1, 4097)) + single +
                              list(rng.integers(1, 1 << 32, 8000)), dtype=DT)}

    def loss(th):
        # residual of y = 1/(r b) = denominator/(route b), target 1, with a
        # Huber-like damping (the denominator crosses zero for bad signs;
        # (r b - 1)^2 and (log r b)^2 both measured to stall from random init)
        b = data["b"]
        e = 1.0 / (T.recip(th, b) * b) - 1.0
        return torch.nan_to_num(e * e / (1 + e.abs()), nan=1e6, posinf=1e6).mean()

    def phase_a(P):
        # curriculum by nibble POSITION: divisors whose (b-1) is one non-zero nibble
        # at positions <= J, J = 0..7; then all training divisors; then L-BFGS
        full = data["b"]
        for J in range(8):
            data["b"] = torch.tensor([1.0] + [d * 16 ** j + 1 for j in range(J + 1)
                                             for d in range(1, 16) if d * 16 ** j + 1 < 2 ** 32],
                                     dtype=DT)
            adam_fit(P, names, loss, 1500, 0.01, tag="div")
        data["b"] = full
        adam_fit(P, names, loss, 2000, 0.001, tag="div")
        lbfgs_polish(P, names, loss)
        return float(loss(P.theta(names)).detach())

    def exact(th):
        bs = torch.cat([torch.arange(1, 1 << 17, dtype=DT),
                        torch.tensor(rng.integers(1, 1 << 32, 1 << 18), dtype=DT),
                        torch.tensor([2.0 ** k for k in range(32)] + [2 ** 32 - 1.0])])
        ok, E = div_bound_ok(th, bs)
        if not ok:
            r = T.recip(th, bs)
            err = (r * bs - 1).abs()
            worst = bs[err.argsort(descending=True)[:256]]
            data["b"] = torch.cat([data["b"], worst])
            return False
        a = torch.tensor(rng.integers(0, 1 << 32, 1 << 16), dtype=DT)
        b = torch.tensor(rng.integers(1, 1 << 32, 1 << 16), dtype=DT)
        b[:4096] = torch.arange(1, 4097, dtype=DT)
        q, rr = T.divmod32(th, a, b)
        ai, bi = a.to(torch.int64), b.to(torch.int64)
        return bool((q.to(torch.int64) == ai // bi).all() and (rr.to(torch.int64) == ai % bi).all())
    return names, loss, exact, phase_a


def u_cam():
    names = ["cam.wm", "cam.tc", "cam.wv"]
    pats = torch.tensor([[(p >> j) & 1 for j in range(8)] for p in range(256)], dtype=DT)
    y = torch.where(pats.sum(-1) == 8, 1.0, -1.0)
    rng = np.random.default_rng(17)
    vals = torch.tensor(rng.integers(0, 1 << 32, 4096), dtype=DT)

    def loss(th):
        s = (pats * th["cam.wm"]).sum(-1) - th["cam.tc"]
        return (F.relu(0.5 - y * s).mean() + (((th["cam.wv"] * vals - vals) / 2 ** 32) ** 2).mean())

    def exact(th):
        return bool((T.cam_match(th, pats) == (y > 0)).all() and
                    (th["cam.wv"] * vals == vals).all())
    return names, loss, exact, None


# random restarts of a unit's weights in phase A (best continuous loss kept);
# every restart is a fresh N(0,1) draw, counted in the report
SKIP_SNAP = {"add": 1e-3, "div": 1e-3, "mul": 1e-3, "bit": 1e-3}
RESTARTS = {"add": 12, "div": 12, "mul": 4, "bit": 4, "cmp": 4}

def u_byte():
    """the LC / SC byte fold: x mod b256 and the signed-char threshold b128."""
    names = ["frame.b256", "frame.b128"]
    rng = np.random.default_rng(18)
    x = torch.tensor(list(rng.integers(0, 1 << 32, 20000)) + list(range(0, 1024)) +
                     [2 ** 32 - 1, 2 ** 31, 2 ** 31 - 1], dtype=DT)
    q = torch.floor(x / 256)
    r = x - 256 * q
    y = torch.where(r >= 128, 1.0, -1.0)

    def loss(th):
        # teacher-forced quotient: the modulus is a linear regression; the sign
        # threshold a hinge on the exact low byte
        l1 = (((x - th["frame.b256"] * q) - r) / 256) ** 2
        l2 = F.relu(0.25 - y * (r - th["frame.b128"] + 0.5))
        return l1.mean() + l2.mean()

    def exact(th):
        xs = torch.cat([x, torch.arange(0, 1 << 20, dtype=DT)])
        b = xs - th["frame.b256"] * torch.floor(xs / th["frame.b256"])
        s_ = torch.where(b >= th["frame.b128"], b - th["frame.b256"], b)
        xi = xs.to(torch.int64)
        want_b = (xi & 0xFF).to(DT)
        want_s = torch.where(want_b >= 128, want_b - 256, want_b)
        return bool((b == want_b).all() and (s_ == want_s).all())
    return names, loss, exact, None


UNITS = {"byte": u_byte, "dec": u_dec, "add": u_add, "mul": u_mul, "bit": u_bit, "cmp": u_cmp,
         "shift": u_shift, "div": u_div, "cam": u_cam}


def train_unit(P, uname, max_rounds=3):
    """random restarts (fresh N(0,1) draws of this unit's weights) around the
    whole A -> STE -> snap -> exact-check/CEGIS pipeline; the first restart whose
    snapped weights pass the unit's exact check is kept."""
    names, loss, exact, phase_a = UNITS[uname]()
    if uname == "div":
        P.cont |= {"div.L16", "div.Ld"}
    hist = []
    t0 = time.time()
    ok = False
    cont_exact = None
    fixed0 = dict(P.fixed)
    for rs in range(RESTARTS.get(uname, 1)):
        P.fixed = dict(fixed0)
        if rs > 0:
            g = torch.Generator().manual_seed(P.seed * 1000 + 17 * rs + len(uname))
            for k in names:
                P.u[k].data.copy_(torch.randn(P.u[k].shape, generator=g, dtype=DT))
        try:
            if phase_a is not None:
                L1 = phase_a(P)
            else:
                adam_fit(P, names, loss, 3000, 0.05, tag=uname)
                L1 = adam_fit(P, names, loss, 3000, 0.005, tag=uname)
            # log-residual polish: d log(L) = dL / L does not vanish as the residual
            # shrinks, so saturating units (silu gates) keep moving to fp-exactness
            if uname not in ("dec", "cam", "div"):
                adam_fit(P, names, lambda th: torch.log(loss(th) + 1e-300), 2000, 0.01, tag=uname)
        except FloatingPointError:
            L1 = float("inf")
        cont_exact = exact(P.values(names)) if math.isfinite(L1) else False
        hist.append(dict(phase=f"A-restart{rs}", loss=L1, exact_without_snap=cont_exact))
        log(f"{uname}: restart {rs} continuous done", loss=L1, exact_without_snap=cont_exact)
        if not math.isfinite(L1) or L1 > SKIP_SNAP.get(uname, float("inf")):
            continue                 # not converged: next restart, no snapping attempt
        for rnd in range(max_rounds):
            saved_fixed = dict(P.fixed)
            try:
                Ls = adam_fit(P, names, loss, 2000, 0.002, ste_bits=8, tag=uname)
            except FloatingPointError:
                Ls = float("inf")
            if uname == "div":
                for k in ("div.wq", "div.route", "div.sinkv"):
                    P.fixed[k] = snap_bits(P.w(k).detach(), 8)
                lbfgs_polish(P, names, loss)
            snapped = greedy_snap(P, names, exact, uname) and exact(P.values(names))
            if not snapped and uname != "div":
                P.fixed = dict(saved_fixed)
                snapped, tries = snap_refit(P, names, loss, exact, uname, budget_s=1200)
                hist.append(dict(phase=f"r{rs}-snap_refit{rnd}", ok=snapped, tries=tries))
            if uname == "div" and snapped:
                for k in ("div.L16", "div.Ld"):
                    P.fixed.pop(k, None)
                lbfgs_polish(P, names, loss)
            ok = snapped and exact(P.values(names))
            hist.append(dict(phase=f"r{rs}-cegis{rnd}", ste_loss=Ls, snapped=snapped, exact=ok))
            log(f"{uname}: restart {rs} CEGIS round {rnd}", ste_loss=Ls, exact=ok)
            if ok:
                break
            P.fixed = {k: v for k, v in saved_fixed.items()}
        if ok:
            break
    if uname == "div":
        for k in ("div.L16", "div.Ld"):
            P.fixed[k] = P.w(k).detach().clone()
    return dict(unit=uname, exact=ok, restarts_used=rs + 1, rounds=len(hist),
                wall_s=round(time.time() - t0, 1), cont_exact=cont_exact, hist=hist)


def lbfgs_polish(P, names, loss):
    params = [P.u[k] for k in names if k not in P.fixed]
    if not params:
        return
    opt = torch.optim.LBFGS(params, lr=1, max_iter=500, tolerance_grad=1e-30,
                            tolerance_change=1e-30, history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        L = loss(P.theta(names))
        L.backward()
        return L
    for _ in range(4):
        opt.step(closure)


# --------------------------------------------------------------------------- #
# stage 2: composed step (routing + framing), units frozen
# --------------------------------------------------------------------------- #
FRAME = ["frame.pc_inc", "frame.stride", "frame.lev", "frame.jsr_inc"]
ROUTE = [f"route.{c}" for c in T.CHANNELS]


def coarse_near(x):
    """0 if |x| < 0.02; else the nearest power of two or integer within 5%."""
    if abs(x) < 0.02:
        return 0.0
    sg = math.copysign(1.0, x)
    l2 = math.log2(abs(x))
    for c in (sg * 2.0 ** math.floor(l2), sg * 2.0 ** math.ceil(l2), float(round(x))):
        if c != 0 and abs(c - x) <= 0.05 * abs(x):
            return c
    return None


def stage2(P, mask, n_train=6000, seed=0, max_rounds=8):
    rng = np.random.default_rng(1000 + seed)
    S = TE.random_states(n_train, rng)
    ref = TE.teacher(S)
    names = FRAME + ROUTE
    t0 = time.time()

    def build(S, ref):
        tgt = {"pc": ref["pc"], "sp": ref["sp"], "bp": ref["bp"], "ax": ref["ax"],
               "wa": ref["wa"], "wv": ref["wv"], "wact": ref["wact"].astype(float)}
        oh = F.one_hot(torch.tensor(S["op"]), T.NUM_OPS).to(DT)
        return oh, {c: torch.tensor(np.asarray(v, dtype=np.float64)) for c, v in tgt.items()}
    data = {"S": S, "oh": None, "tgt": None}
    data["oh"], data["tgt"] = build(S, ref)
    frozen = P.values([k for k in P.fixed])

    def lanes(th):
        full = {**{k: v for k, v in frozen.items()}, **th}
        return TE.lanes_for(full, data["S"])

    mode = {"abs": False}
    lam = {"l1": 1e-3}

    def loss(th):
        # phase 1: squared error normalised per sample by (1 + |target| + max |lane|)
        # (learns the routing coefficients; a plain relative loss is dominated by
        # the huge-lane rows, measured to diverge);
        # phase 2: log(1 + |error|) with the routing frozen — sensitive to the small
        # offsets (stride 4 next to SP ~ 2^22 is invisible to a relative loss)
        L = lanes(th)
        out = T.route(th, data["oh"], L, mask)
        tot = 0.0
        for c in T.CHANNELS:
            t = data["tgt"][c]
            if mode["abs"]:
                tot = tot + torch.log1p((out[c] - t).abs()).mean()
            else:
                # symmetric relative error with a bounded normaliser (an unbounded
                # |out| term lets a runaway offset escape to a flat loss; a
                # max-|lane| term drowns the 0/1 compare lanes)
                sc = 1 + t.abs() + torch.minimum(out[c].detach().abs(), 4 * t.abs() + 256)
                tot = tot + (((out[c] - t) / sc) ** 2).mean()
        if mask is None and lam["l1"]:
            # unmasked: L1 sparsity prior on the routing (the lane bank is
            # collinear, e.g. bz_t + bnz_t == pc_next + imm, so the exact
            # solutions form an affine set; L1 prefers the sparse member)
            tot = tot + lam["l1"] * sum(th[k].abs().sum() for k in ROUTE) / T.NUM_OPS
        return tot

    def exact_on(th, S, ref):
        full = {**frozen, **th}
        L = TE.lanes_for(full, S)
        oh = F.one_hot(torch.tensor(S["op"]), T.NUM_OPS).to(DT)
        out = T.route(full, oh, L, mask)
        o = {c: out[c].detach().numpy() for c in T.CHANNELS}
        res = dict(pc=o["pc"], sp=o["sp"], bp=o["bp"], ax=o["ax"], wact=o["wact"] > 0.5,
                   wa=np.where(o["wact"] > 0.5, np.mod(o["wa"], 2 ** 32), 0),
                   wv=np.where(o["wact"] > 0.5, o["wv"], 0))
        exact_vals = (o["wact"] == np.round(o["wact"])).all()
        return TE.compare(res, ref) & exact_vals

    # held-out check set (fresh states) for CEGIS
    Sc = TE.random_states(4000, np.random.default_rng(2000 + seed))
    refc = TE.teacher(Sc)

    def exact(th):
        return bool(exact_on(th, data["S"], ref).all())

    hist = []
    L1 = adam_fit(P, names, loss, 1500, 0.05, tag="stage2")
    lam["l1"] *= 0.1
    L1 = adam_fit(P, names, loss, 1000, 0.005, tag="stage2")
    # progressive snapping: routing coefficients first (coarsest dyadic within 5%),
    # frozen; then the framing offsets are trained against the absolute loss
    def snap_routes():
        for k in ROUTE:
            w = P.w(k).detach().reshape(-1).clone()
            m = torch.zeros(w.numel(), dtype=torch.bool)
            for i in range(w.numel()):
                x = float(w[i])
                c = coarse_near(x)
                if c is not None:
                    w[i] = c
                    m[i] = True
            if mask is not None:
                w = w * mask[k].reshape(-1)          # outside the mask: structurally 0
                m = m | (mask[k].reshape(-1) == 0)
            P.efix[k] = (m.reshape(P.u[k].shape), w.reshape(P.u[k].shape))
    snap_routes()
    mode["abs"] = True
    L2 = adam_fit(P, names, loss, 1500, 0.03, tag="stage2")
    L2 = adam_fit(P, names, loss, 800, 0.003, tag="stage2")
    log("stage2: routing entries snapped before the offset phase",
        snapped={k: int(P.efix[k][0].sum()) for k in ROUTE})
    log("stage2: continuous Adam done", loss=L2,
        exact_without_snap=float(exact_on(P.values(names), Sc, refc).mean()))
    ok = False
    for rnd in range(max_rounds):
        saved = dict(P.fixed)
        Ls = adam_fit(P, names, loss, 1000, 0.002, ste_bits=8, tag="stage2")
        snapped = greedy_snap(P, names, exact, "stage2", coarse_init=True)
        ok_c = exact_on(P.values(names), Sc, refc) if snapped else np.zeros(1, bool)
        ok = snapped and bool(ok_c.all())
        hist.append(dict(round=rnd, ste_loss=Ls, snapped=snapped,
                         heldout_exact=float(ok_c.mean())))
        vv = P.values(names)
        diag = {k: float(vv[k]) for k in FRAME}
        if not snapped:
            th8 = {k: (torch.tensor([coarse_near(float(x)) if coarse_near(float(x)) is not None
                                     else float(x) for x in vv[k].reshape(-1)],
                                    dtype=DT).reshape(vv[k].shape)) for k in names}
            okv = exact_on(th8, data["S"], ref)
            diag["coarse_train_exact"] = float(okv.mean())
            diag["failing_ops"] = sorted({isa.NAMES.get(int(o), int(o))
                                          for o in data["S"]["op"][~okv]})[:12]
            diag["coarse_frame"] = {k: float(th8[k]) for k in FRAME}
        log(f"stage2: CEGIS round {rnd}", ste_loss=Ls, snapped=snapped,
            heldout=float(ok_c.mean()), **diag)
        if ok:
            break
        P.fixed = saved
        if not snapped:
            # block-coordinate alternation: freeze the framing offsets at their
            # coarse values (e.g. stride exactly 4, so LEV's memory reads hit), then
            # re-learn the routing with the relative loss and re-snap it
            for k in FRAME:
                c = coarse_near(float(P.values([k])[k]))
                if c is not None:
                    P.fixed[k] = torch.tensor(c, dtype=DT)
            for k in ROUTE:
                P.efix.pop(k, None)
            mode["abs"] = False
            adam_fit(P, names, loss, 1000, 0.01, tag="stage2")
            snap_routes()
            mode["abs"] = True
            continue
        # counterexamples: failing held-out states join the training set
        if snapped:
            bad = np.where(~ok_c)[0]
            add = {k: (v[bad] if k != "mem" else [v[i] for i in bad]) for k, v in Sc.items()}
            for k in data["S"]:
                if k == "mem":
                    data["S"][k] = data["S"][k] + add[k]
                else:
                    data["S"][k] = np.concatenate([data["S"][k], add[k]])
            ref = TE.teacher(data["S"])
            data["oh"], data["tgt"] = build(data["S"], ref)
    return dict(exact=ok, rounds=len(hist), wall_s=round(time.time() - t0, 1), hist=hist)


# --------------------------------------------------------------------------- #
def main():
    global T0
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["masked", "unmasked"], default="masked")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--units", default=",".join(UNITS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--stage", choices=["1", "2", "all"], default="all")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    T0 = time.time()
    mask = None
    if args.arm == "masked":
        mask = {k: torch.tensor(v, dtype=DT) for k, v in
                json.load(open(os.path.join(HERE, "results", "route_mask.json"))).items()}
    P = Params(args.seed, list(T.SPEC))
    rep = dict(arm=args.arm, seed=args.seed, init="w = sinh(u), u ~ N(0,1)", units={})
    udir = os.path.join(HERE, "results", "units")
    os.makedirs(udir, exist_ok=True)
    if args.stage == "2":
        # load every unit result of this seed (stage 1 run per unit group, in parallel)
        for fn in sorted(os.listdir(udir)):
            if fn.startswith(f"seed{args.seed}_"):
                d = json.load(open(os.path.join(udir, fn)))
                for k, v in d["fixed"].items():
                    P.fixed[k] = torch.tensor(v, dtype=DT)
                rep["units"].update(d["units"])
        args.units = ""
    # stage 1 (fold is trained inside cmp; shift's exact check needs fold)
    order = ["dec", "add", "mul", "bit", "cmp", "shift", "div", "cam", "byte"]
    for u in order:
        if u not in args.units.split(","):
            continue
        if u == "shift":
            FOLD_EXACT.update({k: P.fixed[k] for k in ("fold.sign", "fold.fold") if k in P.fixed})
        r = train_unit(P, u)
        rep["units"][u] = r
        log(f"UNIT {u}: exact={r['exact']} rounds={r['rounds']}")
    if args.stage == "1":
        us = [u for u in order if u in args.units.split(",")]
        keys = sorted({n for u in us for n in UNITS[u]()[0]} | (
            {"fold.sign", "fold.fold"} if "cmp" in us else set()))
        keys = [k for k in keys if k in P.fixed]
        json.dump(dict(units=rep["units"], fixed={k: P.fixed[k].numpy().tolist() for k in keys},
                       init={k: P.init[k].numpy().tolist() for k in P.init if T.UNIT_OF(k) in us},
                       log=LOG),
                  open(os.path.join(udir, f"seed{args.seed}_{'-'.join(us)}.json"), "w"),
                  indent=1, default=str)
        log("STAGE1 DONE", units={u: rep["units"][u]["exact"] for u in us})
        return
    # stage 2
    rep["stage2"] = stage2(P, mask, seed=args.seed)
    theta = {k: P.values([k])[k].numpy().tolist() for k in T.SPEC}
    rep["theta"] = theta
    rep["init_theta"] = {k: v.numpy().tolist() for k, v in P.init.items()}
    rep["positions_nonzero"] = T.n_positions(
        {k: np.asarray(v) for k, v in theta.items()},
        None if mask is None else {k: v.numpy() for k, v in mask.items()})
    rep["log"] = LOG
    out = args.out or os.path.join(HERE, "results", f"rung1_{args.arm}_seed{args.seed}.json")
    json.dump(rep, open(out, "w"), indent=1, default=str)
    log("DONE", out=out, stage2_exact=rep["stage2"]["exact"],
        units_exact={u: r["exact"] for u, r in rep["units"].items()})


if __name__ == "__main__":
    main()
