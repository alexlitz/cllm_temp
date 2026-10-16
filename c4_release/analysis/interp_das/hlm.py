#!/usr/bin/env python3
"""hlm.py — HIGH-LEVEL causal models (the hypotheses DAS aligns), pair
distributions, and the DESIGNED subspaces (ground truth) per (machine, var, site).

Every counterfactual is computed in pure int64 / exact arithmetic from the
high-level model, NOT from the machine — DAS must make the machine's intervened
output equal it bitwise (IIA = fraction of pairs with exact equality).
"""
from __future__ import annotations

import numpy as np
import torch

from machines import (M32, DT, MG, POW16, NEG, build_add_ripple, build_add_whole,
                      build_mul_half, build_mul_school, build_div, build_xor,
                      build_cmp_eq)

I64 = torch.int64


# =========================================================================== #
# pair distributions
# =========================================================================== #
def dist_uniform(n, rng, bmin=0):
    a = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64))
    b = torch.from_numpy(rng.integers(bmin, 1 << 32, n, dtype=np.int64))
    return a, b


def dist_div_targeted(n, rng):
    """the scrub/deployed adversarial battery: small divisors, a = k·b + {-1,0,+1}
    (near-integer quotients, where the ±1 correction fires)."""
    b = torch.from_numpy(rng.integers(1, 4097, n, dtype=np.int64))
    k = torch.from_numpy(rng.integers(0, (1 << 32) // 4097, n, dtype=np.int64))
    d = torch.from_numpy(rng.integers(-1, 2, n, dtype=np.int64))
    a = (k * b + d).clamp(0, M32)
    return a, b


def dist_cmp(n, rng):
    """50% equal pairs, 25% near (|a-b|<=3, incl. sign-crossing), 25% uniform."""
    a = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64))
    u = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64))
    near = (a + torch.from_numpy(rng.integers(-3, 4, n, dtype=np.int64))) & M32
    sel = torch.from_numpy(rng.random(n))
    b = torch.where(sel < 0.5, a, torch.where(sel < 0.75, near, u))
    return a, b


DISTS = {
    "uniform": lambda n, rng: dist_uniform(n, rng),
    "uniform_b1": lambda n, rng: dist_uniform(n, rng, bmin=1),
    "div_targeted": dist_div_targeted,
    "cmp": dist_cmp,
}


def make_pairs(dist, n, seed):
    rng = np.random.default_rng(seed)
    if dist == "div_same_a":
        # the scrub's wrong-story distribution: source shares a, b differs (uniform)
        ab, bb = DISTS["uniform_b1"](n, rng)
        _, bs = DISTS["uniform_b1"](n, rng)
        return ab, bb, ab.clone(), bs
    if dist.startswith("div_corr_balanced"):
        # targeted-adversarial for the ±1 correction: half the pairs differ in the
        # correction flag (fold/magic chosen by the suffix)
        fold = dist.endswith("fold")
        A, B = dist_div_targeted(8 * n, rng)
        q0 = div_q0(A, B, fold)
        dec, inc = _correct(q0, A, B)
        c = (inc - dec)
        fire = torch.nonzero(c != 0).flatten(); quiet = torch.nonzero(c == 0).flatten()
        pick = lambda pool, k: pool[torch.from_numpy(rng.integers(0, len(pool), k))]
        bi = torch.cat([pick(fire, n // 2), pick(quiet, n - n // 2)])
        si = torch.cat([pick(fire, n // 2), pick(quiet, n - n // 2)])
        bi = bi[torch.from_numpy(rng.permutation(n))]
        si = si[torch.from_numpy(rng.permutation(n))]          # 50% of pairs differ in corr
        return A[bi], B[bi], A[si], B[si]
    ab, bb = DISTS[dist](n, rng)
    as_, bs = DISTS[dist](n, rng)
    return ab, bb, as_, bs


# =========================================================================== #
# high-level model pieces (exact)
# =========================================================================== #
def _recip(b):
    m = (b - 1) & M32
    d = torch.stack([((m >> (4 * j)) & 0xF).to(DT) for j in range(8)], dim=-1)
    logv = torch.where(d > 0, torch.log(POW16 * d.clamp(min=1e-300)), torch.full_like(d, NEG))
    mx = torch.clamp(logv.max(dim=-1).values, min=0.0)
    denom = torch.exp(-mx) + torch.exp(logv - mx.unsqueeze(-1)).sum(-1)
    return torch.exp(-mx) / denom


def _quant(qf, fold):
    if fold:
        return qf.round()
    return (((qf - 0.5) + MG) - MG).round()


def _correct(q0, a, b):
    qi = q0.round().to(I64)
    hi = qi * b
    dec = (hi > a).to(I64)
    inc = ((hi + b) <= a).to(I64)
    return dec, inc


def div_q0(a, b, fold):
    return _quant(a.to(DT) * _recip(b), fold)


def bit(x, i):
    return (x >> i) & 1


# =========================================================================== #
# variables: value(a,b) and cf(ab, bb, as, bs) -> int64 counterfactual output
# =========================================================================== #
class Var:
    def __init__(self, name, value, cf, kind="cat", note=""):
        self.name, self.value, self.cf, self.kind, self.note = name, value, cf, kind, note


def _c1(a, b):
    return (((a & 0xFF) + (b & 0xFF)) >= 256).to(I64)


def _c2(a, b):
    return (((a & 0xFFFF) + (b & 0xFFFF)) >= 65536).to(I64)


def _halves(x):
    return x & 0xFFFF, (x >> 16) & 0xFFFF


def _byte(x, k):
    return (x >> (8 * k)) & 0xFF


def make_vars(fold=False, xor_bits=(0, 13)):
    V = {}
    V["c1"] = Var("c1", _c1, lambda ab, bb, as_, bs: (ab + bb + 256 * (_c1(as_, bs) - _c1(ab, bb))) & M32,
                  note="carry out of byte column 0")
    V["c2"] = Var("c2", _c2, lambda ab, bb, as_, bs: (ab + bb + 65536 * (_c2(as_, bs) - _c2(ab, bb))) & M32,
                  note="carry out of byte column 1")

    def plh(a, b):
        al, _ = _halves(a); _, bh = _halves(b); return al * bh

    def cf_plh(ab, bb, as_, bs):
        al, ah = _halves(ab); bl, bh = _halves(bb)
        return (al * bl + 65536 * (plh(as_, bs) + ah * bl)) & M32
    V["p_lh"] = Var("p_lh", plh, cf_plh, kind="cont", note="§593 cross chunk-product al·bh")

    def cross(a, b):
        al, ah = _halves(a); bl, bh = _halves(b); return al * bh + ah * bl

    def cf_cross(ab, bb, as_, bs):
        al, ah = _halves(ab); bl, bh = _halves(bb)
        return (al * bl + 65536 * cross(as_, bs)) & M32
    V["cross"] = Var("cross", cross, cf_cross, kind="cont", note="p_lh + p_hl")

    def pp01(a, b):
        return _byte(a, 0) * _byte(b, 1)
    V["pp01"] = Var("pp01", pp01,
                    lambda ab, bb, as_, bs: (ab * bb + 256 * (pp01(as_, bs) - pp01(ab, bb))) & M32,
                    kind="cont", note="schoolbook byte partial a0·b1 (V2-only variable)")

    # ---- DIV (the variant's own quantizer rule) ----
    V["recip"] = Var("recip", lambda a, b: _recip(b),
                     lambda ab, bb, as_, bs: _div_cf_from_q0(_quant(ab.to(DT) * _recip(bs), fold), ab, bb),
                     kind="cont", note="§653 softmax1 sink 1/b")
    V["q0"] = Var("q0", lambda a, b: div_q0(a, b, fold),
                  lambda ab, bb, as_, bs: _div_cf_from_q0(div_q0(as_, bs, fold), ab, bb),
                  kind="cont", note="pre-correction quotient (floor if magic, round if fold)")

    def corr(a, b):
        q0 = div_q0(a, b, fold); dec, inc = _correct(q0, a, b); return inc - dec

    V["corr"] = Var("corr", corr,
                    lambda ab, bb, as_, bs: (div_q0(ab, bb, fold).round().to(I64) + corr(as_, bs)) & M32,
                    note="±1 correction direction (inc − dec)")

    # ---- XOR ----
    for i in xor_bits:
        def p_i(a, b, i=i):
            return bit(a, i) * bit(b, i)

        def cf_p(ab, bb, as_, bs, i=i, p_i=p_i):   # bind p_i NOW (late-binding bug fixed)
            x = ab ^ bb
            r_new = bit(ab, i) + bit(bb, i) - 2 * p_i(as_, bs)
            return (x - (bit(x, i) << i) + r_new * (1 << i)) & M32
        V[f"p{i}"] = Var(f"p{i}", p_i, cf_p, note=f"§593 per-bit product a_{i}·b_{i}")

        def r_i(a, b, i=i):
            return bit(a ^ b, i)

        def cf_r(ab, bb, as_, bs, i=i, r_i=r_i):
            x = ab ^ bb
            return (x - (bit(x, i) << i) + (r_i(as_, bs) << i)) & M32
        V[f"r{i}"] = Var(f"r{i}", r_i, cf_r, note=f"XOR result bit {i}")
    V["b_nib0"] = Var("b_nib0", lambda a, b: b & 0xF,
                      lambda ab, bb, as_, bs: (ab ^ ((bb & ~0xF) | (bs & 0xF))) & M32,
                      note="operand-b low nibble (the probing doc's 0.71 target)")
    # ---- CMP ----
    V["eq"] = Var("eq", lambda a, b: (a == b).to(I64), lambda ab, bb, as_, bs: (as_ == bs).to(I64),
                  note="§574 equality flag")
    return V


def _div_cf_from_q0(q0, a, b):
    dec, inc = _correct(q0, a, b)
    return (q0.round().to(I64) - dec + inc) & M32


# =========================================================================== #
# DESIGNED subspaces (ground truth): (machine, var) -> {site: [basis vectors]}
# basis vector = list of (coord_name, weight) in the machine's coordinate names
# (all designed combos use equal-scale coords, so they are geometry-independent).
# site = ("r", s) residual after s layers, ("h", j) hidden of MLP layer j.
# =========================================================================== #
def designed(mname, var, k=1):
    D = {}
    if mname == "ADD_ripple":
        if var == "c1":
            D[("r", 1)] = [[("c1", 1)]]
        if var == "c2":
            D[("r", 2)] = [[("c2", 1)]]
    if mname.startswith("MUL_half"):
        if var == "p_lh":
            D[("h", 1)] = [[("lh_pos", 1)]]
            D[("r", 2)] = [[("p_lh", 1)]]
        if var == "cross":
            D[("h", 1)] = [[("lh_pos", 1), ("hl_pos", 1)]]
            D[("r", 2)] = [[("p_lh", 1), ("p_hl", 1)]]
            D[("r", 3)] = [[("cross", 1)]]
    if mname.startswith("MUL_school"):
        idx = {(i, j): i * 4 + j for i in range(4) for j in range(4)}
        if var == "pp01":
            D[("h", 1)] = [[("pp01_pos", 1)]]
            D[("r", 2)] = [[(f"pp[{idx[(0, 1)]}]", 1)]]
        if var == "p_lh":
            D[("h", 1)] = [[("pp02_pos", 1), ("pp03_pos", 256), ("pp12_pos", 256)]]
            D[("r", 2)] = [[(f"pp[{idx[(0, 2)]}]", 1), (f"pp[{idx[(0, 3)]}]", 256), (f"pp[{idx[(1, 2)]}]", 256)]]
        if var == "cross":
            D[("h", 1)] = [[("pp02_pos", 1), ("pp03_pos", 256), ("pp12_pos", 256),
                            ("pp20_pos", 1), ("pp30_pos", 256), ("pp21_pos", 256)]]
            D[("r", 2)] = [[(f"pp[{idx[p]}]", w) for p, w in
                            (((0, 2), 1), ((0, 3), 256), ((1, 2), 256), ((2, 0), 1), ((3, 0), 256), ((2, 1), 256))]]
    if mname.startswith("DIV"):
        fold = mname.endswith("fold")
        if var == "recip":
            D[("r", 2)] = [[("recip", 1)]]
        if var == "q0":
            D[("r", 4)] = [[("q0", 1)]]
        if var == "corr":
            # k=2: both flags; k=1: the flag that actually fires in this variant
            D[("r", 6)] = [[("dec", 1)], [("inc", 1)]] if k >= 2 else \
                [[("dec", 1)]] if fold else [[("inc", 1)]]
    if mname.startswith("XOR"):
        for i in range(32):
            if var == f"p{i}":
                D[("h", 1)] = [[(f"bit{i}_pos", 1)]]
                D[("r", 2)] = [[(f"prod[{i}]", 1)]]
            if var == f"r{i}":
                if k >= 2:
                    D[("r", 1)] = [[(f"abits[{i}]", 1)], [(f"bbits[{i}]", 1)]]
                D[("r", 2)] = [[(f"abits[{i}]", 1), (f"bbits[{i}]", 1), (f"prod[{i}]", -2)]]
                D[("r", 3)] = [[(f"rbits[{i}]", 1)]]
        if var == "b_nib0":
            D[("r", 1)] = [[(f"bbits[{i}]", 1)] for i in range(4)]
    if mname == "CMP_EQ" and var == "eq":
        D[("h", 2)] = [[("zd1", 1), ("zd2", -2), ("zd3", 1)]]
        D[("r", 3)] = [[("eqz", 1)]]
        D[("r", 4)] = [[("out", 1)]]       # the committed flag IS a copy of eq
    return D


# =========================================================================== #
# UNWRAPPED training targets (MUL diagnostic): pre-mask machine value vs the
# unmasked counterfactual.  value_fn(m, x_final) natural; cfu(ab,bb,as,bs).
# =========================================================================== #
def _bytes_i(x):
    return [(x >> (8 * k)) & 0xFF for k in range(4)]


def _tot_school(a, b):
    A, B = _bytes_i(a), _bytes_i(b)
    return sum(A[i] * B[j] * (256 ** (i + j)) for i in range(4) for j in range(4) if i + j <= 3)


def _low_half(a, b):
    al, ah = _halves(a); bl, bh = _halves(b)
    return al * bl + 65536 * (al * bh + ah * bl)


def unwrap_target(mname, var):
    V = make_vars()

    def dv(ab, bb, as_, bs):
        return V[var].value(as_, bs) - V[var].value(ab, bb)
    # value = final output + 2^32 · (wrap count of the pre-mask total), so a patch
    # on ANY slot (incl. the output slot itself) is seen, without the mod sawtooth.
    if mname.startswith("MUL_half"):
        def val(m, x):
            low = x[:, m.slots["low"]][:, 0]
            return x[:, m.slots["out"]][:, 0] + 2.0 ** 32 * torch.floor(low / 2.0 ** 32).detach()
        mult = {"p_lh": 65536, "cross": 65536, "pp01": 256}.get(var)
        if mult is None:
            return None
        return (val, lambda ab, bb, as_, bs: (_low_half(ab, bb) + mult * dv(ab, bb, as_, bs)).to(DT))
    if mname.startswith("MUL_school"):
        def val(m, x):
            col = x[:, m.slots["col"]]
            T = sum(col[:, k] * 256.0 ** k for k in range(4))
            return x[:, m.slots["out"]][:, 0] + 2.0 ** 32 * torch.floor(T / 2.0 ** 32).detach()
        if var == "pp01":
            return (val, lambda ab, bb, as_, bs: (_tot_school(ab, bb) + 256 * dv(ab, bb, as_, bs)).to(DT))
        if var == "p_lh":
            def cfu(ab, bb, as_, bs):
                A, B = _bytes_i(ab), _bytes_i(bb); As, Bs = _bytes_i(as_), _bytes_i(bs)
                d = 65536 * (As[0] * Bs[2] - A[0] * B[2]) + (1 << 24) * (As[0] * Bs[3] - A[0] * B[3]
                                                                         + As[1] * Bs[2] - A[1] * B[2])
                return (_tot_school(ab, bb) + d).to(DT)
            return (val, cfu)
    return None


MACHINES = {
    "ADD_ripple": build_add_ripple, "ADD_whole": build_add_whole,
    "MUL_half_orig": lambda: build_mul_half(False), "MUL_half_lean": lambda: build_mul_half(True),
    "MUL_school_orig": lambda: build_mul_school(False), "MUL_school_lean": lambda: build_mul_school(True),
    "DIV_magic": lambda: build_div(False), "DIV_fold": lambda: build_div(True),
    "XOR_orig": lambda: build_xor(False), "XOR_lean": lambda: build_xor(True),
    "CMP_EQ": build_cmp_eq,
}
