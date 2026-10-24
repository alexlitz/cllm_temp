#!/usr/bin/env python3
"""corpus.py — train/val/test corpora for the ALU distillation experiment.

Tokenization (base-16 nibble digits, matching the §653 nibble machinery; the
§591 adder runs on byte columns in the machine — our radix is one notch finer,
same place-value family):
    [BOS] [OP] a_{W-1}..a_0 [SEP] b_{W-1}..b_0 [SEP] i1 i0 [=] r_0 r_1 .. r_{W-1}
  * operand digits MSB-first (standard notation), result digits LSB-FIRST
    (standard carry-friendly order for causal next-token prediction),
  * imm always 2 hex digits (value < 2^W <= 64), zero-padded,
  * vocabulary: 0..15 digits | 16 SEP | 17 '=' | 18 BOS | 19..30 the 12 op ids.
  L = 3W + 7.  Loss/eval positions: the W positions whose NEXT token is a result
  digit.  Byte-exact = all W result digits argmax-correct.

Strata per op (the task's spec: uniform + dense small operands + carry/borrow/
overflow edges):
    45% uniform         a,b ~ U{0..2^W-1}, imm ~ U{0..W-1}
    10% small           a,b ~ U{0..255}
     5% equal           b = a
     5% pow2            values in {2^i - 1, 2^i, 2^i + 1}
    10% boundary        nibble/byte/power boundary values
    10% wrap (arith ops: b = M - a + d, d ~ U{-256..256}; else uniform)
    15% div-edge (DIV/MOD only; else uniform): small divisors b in [1,63],
        exact multiples a = q*b, near-multiples +/-1, power-of-two divisors.
imm: uniform on [0,W); for SHL/SHR mixed with edge values {0,1,W-2,W-1}.

DISTRIBUTION-SHIFT BANDS (held out of train AND val AND the uniform test):
    band_a: rows with a's TOP nibble in {5, 10} are rejected from all train
            strata; the shift test is exactly those a values (b, imm free).
    band_b: rows with b's LOW nibble == 7 are rejected from training; the shift
            test is exactly those b values.
A memorizer / regional interpolator fails the bands; a digit-level algorithm
does not care.
"""
from __future__ import annotations

import numpy as np

from .alu import OPS, OP_IDX, alu_result, mask, nib

DIGITS = 16
SEP, EQ, BOS = 16, 17, 18
OP_TOK0 = 19
VOCAB = 32
BAND_A = (5, 10)          # a's top nibble held out
BAND_B_LOW = 7            # b's low nibble held out


def L(W):
    """sequence length; D = W//4 nibble digits per operand."""
    return 3 * (W // 4) + 7


def tokenize(op_idx, a, b, imm, r, W):
    """int16 (N, L) token matrix; operands MSB-first, result LSB-first."""
    D = W // 4
    N = len(a)
    toks = np.zeros((N, L(W)), dtype=np.int16)
    toks[:, 0] = BOS
    toks[:, 1] = OP_TOK0 + op_idx
    for k in range(D):                        # operand digits
        toks[:, 2 + (D - 1 - k)] = nib(a, k)
        toks[:, 2 + D + (D - 1 - k)] = nib(b, k)
    toks[:, 2 + 2 * D] = SEP
    toks[:, 3 + 2 * D] = SEP
    toks[:, 4 + 2 * D] = (imm >> 4) & 0xF
    toks[:, 5 + 2 * D] = imm & 0xF
    toks[:, 6 + 2 * D] = EQ
    for k in range(D):                        # result digits LSB-first
        toks[:, 7 + 2 * D + k] = nib(r, k)
    return toks


def _pow2_set(W):
    s = set()
    for i in range(0, 2 * W):
        for d in (-1, 0, 1):
            v = (1 << i) + d
            if 0 <= v <= mask(W):
                s.add(v)
    return np.array(sorted(s), dtype=np.int64)


def _boundary_set(W):
    s = {0, 1, mask(W), mask(W) - 1, 1 << (W - 1), (1 << (W - 1)) - 1,
         (1 << (W - 1)) + 1}
    for k in range(1, W // 4 + 1):
        for d in (-1, 0, 1):
            for v in ((1 << (4 * k)) + d, (1 << (8 * k)) + d):
                if 0 <= v <= mask(W):
                    s.add(v)
    return np.array(sorted(s), dtype=np.int64)


def top_nibble(a, W):
    """the most-significant nibble of a (nibble index W//4 - 1)."""
    return (a >> (4 * (W // 4 - 1))) & 0xF


def _band_reject(a, b, W):
    """True where a row is INSIDE a held-out band (to be rejected)."""
    in_a = np.isin(top_nibble(a, W), BAND_A)
    in_b = (nib(b, 0) == BAND_B_LOW)
    return in_a | in_b


def gen_op_rows(rng, n, op, W, exclude_bands=True, strata=True):
    """n rows for one op; mixed strata (or pure uniform if strata=False)."""
    M = mask(W)
    a = np.empty(0, dtype=np.int64)
    b = np.empty(0, dtype=np.int64)
    while len(a) < n:
        need = n - len(a)
        if not strata:
            ua = rng.integers(0, M + 1, need)
            ub = rng.integers(0, M + 1, need)
        else:
            u = rng.random(need)
            ua = np.empty(need, dtype=np.int64)
            ub = np.empty(need, dtype=np.int64)
            # 45% uniform
            m = u < 0.45
            ua[m] = rng.integers(0, M + 1, m.sum())
            ub[m] = rng.integers(0, M + 1, m.sum())
            # 10% small
            m = (u >= 0.45) & (u < 0.55)
            ua[m] = rng.integers(0, min(256, M + 1), m.sum())
            ub[m] = rng.integers(0, min(256, M + 1), m.sum())
            # 5% equal
            m = (u >= 0.55) & (u < 0.60)
            ua[m] = rng.integers(0, M + 1, m.sum())
            ub[m] = ua[m]
            # 5% pow2
            m = (u >= 0.60) & (u < 0.65)
            ua[m] = rng.choice(_pow2_set(W), m.sum())
            ub[m] = rng.choice(_pow2_set(W), m.sum())
            # 10% boundary
            m = (u >= 0.65) & (u < 0.75)
            bd = _boundary_set(W)
            ua[m] = rng.choice(bd, m.sum())
            ub[m] = rng.choice(bd, m.sum())
            # 10% wrap / near-overflow (arith ops)
            m = (u >= 0.75) & (u < 0.85)
            if op in ("ADD", "SUB", "MUL"):
                aa = rng.integers(0, M + 1, m.sum())
                d = rng.integers(-256, 257, m.sum())
                ua[m] = aa
                ub[m] = (M - aa + d) & M
            else:
                ua[m] = rng.integers(0, M + 1, m.sum())
                ub[m] = rng.integers(0, M + 1, m.sum())
            # 15% div-edge (DIV/MOD) else uniform
            m = u >= 0.85
            if op in ("DIV", "MOD"):
                kind = rng.integers(0, 4, m.sum())
                k = m.sum()
                va = np.zeros(k, dtype=np.int64)
                vb = np.zeros(k, dtype=np.int64)
                sm = kind == 0                       # small divisor
                vb[sm] = rng.integers(1, 64, sm.sum())
                va[sm] = rng.integers(0, M + 1, sm.sum())
                ex = kind == 1                       # exact multiple
                vb[ex] = rng.integers(1, M + 1, ex.sum())
                va[ex] = (rng.integers(0, M + 1, ex.sum())
                          * vb[ex]) & M
                nm = kind == 2                       # near-multiple +/-1
                vb[nm] = rng.integers(1, M + 1, nm.sum())
                va[nm] = ((rng.integers(0, M + 1, nm.sum()) * vb[nm])
                          + rng.integers(-1, 2, nm.sum())) & M
                pw = kind == 3                       # pow2 divisor
                vb[pw] = (1 << rng.integers(0, W, pw.sum()))
                va[pw] = rng.integers(0, M + 1, pw.sum())
                ua[m] = va
                ub[m] = vb
            else:
                ua[m] = rng.integers(0, M + 1, m.sum())
                ub[m] = rng.integers(0, M + 1, m.sum())
        if op in ("DIV", "MOD"):
            bad = ub == 0
            ub[bad] = 1
        keep = ~_band_reject(ua, ub, W) if exclude_bands else np.ones(len(ua), bool)
        a = np.concatenate([a, ua[keep]])
        b = np.concatenate([b, ub[keep]])
    a, b = a[:n].copy(), b[:n].copy()
    if op in ("SHL", "SHR"):
        imm = rng.integers(0, W, n)
        edge = rng.random(n) < 0.25
        half = rng.random(n) < 0.5
        imm[edge & half] = 0
        imm[edge & ~half] = W - 1
    else:
        imm = rng.integers(0, W, n)
    return a, b, imm


def make_split(rng, n_per_op, W, strata=True, exclude_bands=True):
    ops, A, B, I = [], [], [], []
    for i, op in enumerate(OPS):
        a, b, imm = gen_op_rows(rng, n_per_op, op, W, exclude_bands, strata)
        ops.append(np.full(n_per_op, i, dtype=np.int64))
        A.append(a)
        B.append(b)
        I.append(imm)
    op = np.concatenate(ops)
    a = np.concatenate(A)
    b = np.concatenate(B)
    imm = np.concatenate(I)
    r = np.stack([alu_result(o, a, b, imm, W) for o in OPS], 0)[op, np.arange(len(a))]
    toks = tokenize(op, a, b, imm, r, W)
    return dict(op=op, a=a, b=b, imm=imm, r=r, tokens=toks)


def make_band_tests(rng, n_total, W):
    """the two held-out band test sets (pure uniform apart from the band)."""
    out = {}
    M = mask(W)
    # band_a: a's top nibble in BAND_A
    k = n_total // 2
    j = W // 4 - 1                     # top nibble index
    top = rng.choice(np.array(BAND_A), k)
    low = rng.integers(0, 1 << (4 * j), k)
    a = ((top << (4 * j)) | low) & M
    b = rng.integers(0, M + 1, k)
    imm = rng.integers(0, W, k)
    op = rng.integers(0, len(OPS), k)
    r = np.stack([alu_result(o, a, b, imm, W) for o in OPS], 0)[op, np.arange(k)]
    out["band_a"] = dict(op=op, a=a, b=b, imm=imm, r=r,
                         tokens=tokenize(op, a, b, imm, r, W))
    # band_b: b's low nibble == 7
    a2 = rng.integers(0, M + 1, k)
    b2 = ((rng.integers(0, M + 1, k) & ~0xF) | BAND_B_LOW)
    imm2 = rng.integers(0, W, k)
    op2 = rng.integers(0, len(OPS), k)
    r2 = np.stack([alu_result(o, a2, b2, imm2, W) for o in OPS], 0)[op2, np.arange(k)]
    out["band_b"] = dict(op=op2, a=a2, b=b2, imm=imm2, r=r2,
                         tokens=tokenize(op2, a2, b2, imm2, r2, W))
    return out


def build(W, seed=1000, train_per_op=50_000, eval_per_op=2_000, band_n=6000):
    rng = np.random.default_rng(seed)
    train = make_split(rng, train_per_op, W)
    val = make_split(rng, eval_per_op, W)                 # mixed strata, fresh
    test_u = make_split(rng, eval_per_op, W, strata=False)  # pure uniform
    test_e = make_split(rng, eval_per_op, W, strata=True)   # edge strata, fresh
    bands = make_band_tests(rng, band_n, W)
    return dict(W=W, train=train, val=val, test_uniform=test_u,
                test_edges=test_e, bands=bands)


def result_pred_positions(W):
    """INPUT positions of the result-digit TOKENS r_0..r_{D-1}; the logits that
    predict them sit one position earlier (pp - 1)."""
    D = W // 4
    return np.arange(7 + 2 * D, 7 + 3 * D)


if __name__ == "__main__":
    import json
    import sys
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    per_op = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    d = build(W, train_per_op=per_op, eval_per_op=500)
    sizes = {k: len(v["op"]) for k, v in d.items()
             if isinstance(v, dict) and "op" in v}
    print(json.dumps(sizes, default=str))
    print("tokens shape", d["train"]["tokens"].shape,
          "max tok", d["train"]["tokens"].max(), "L =", L(W))
    assert d["train"]["tokens"].max() < VOCAB
    print("first row:", d["train"]["tokens"][0].tolist())
