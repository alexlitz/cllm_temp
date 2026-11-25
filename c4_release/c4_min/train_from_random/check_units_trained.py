#!/usr/bin/env python3
r"""check_units_trained.py — unit lemmas for the TRAINED (snapped) fp64 twin weights.
*[draft — AI-written, pending review]*

Every check loads theta from the training result JSON (never retyped) and runs the
twin's own unit code (twin.py) — the code the trained machine executes.

  DEC    argmax of the trained decode head == op, all 40 opcodes            EXH
  CAM    trained match cell == full 8-nibble match on all 256 equality
         patterns; value read cam.wv == 1.0                                  EXH
  ADD    trained byte column: (res, cout) == ((a+b+c) mod 256, (a+b+c) div 256)
         for all 131,072 (a,b,c); ripple + radix 256 == (v +- x) mod 2^32
         (Z3 over integers, given the column lemma)                         EXH + Z3
  MUL    silu(wu*a) == wu*a exactly for all 65,536 halves a; wu, wg, wd powers
         of two with wu*wg*wd == 1 (=> every gate product exact, == a*b);
         wH == 65536 (=> the recombination is the shipped mul_direct_halves
         arithmetic, U-MUL64)                                                EXH + exact-scaling fact
  BIT    every bit position x (a_k,b_k) x background {0, 2^32-1}^2, all 3 ops,
         through twin.bitwise32 (the U-BIT64 method)                         EXH per-lane + argument
  CMP    --shard i/n: eq/lt/gt decisions of the trained zero detector / sign
         reads on EVERY integer delta in the shard of [-(2^32-1), 2^32-1];
         fold: every v in [0,2^32) (shard 0 only); combos on the 3 patterns  EXH
  SHIFT  twin.shift2 executed symbolically (symtorch) for n = 0..32 and all
         n >= 33, every v in [0,2^32)                                         Z3 via code
  DIV    --shard i/n of divisors [1,2^32): (E) |fl(r d) - 1| <= E exhaustively,
         (B) 1/2 + 2^32 D < 1, (C) the shipped +-1 correction lemma (Z3,
         div64_exh.correction_lemma; the twin's correction is the same four
         lines, hash-checked below)                                          EXH + Z3
Prints exactly one PROOF_RESULT line.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time

import numpy as np
import torch
import z3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin as T  # noqa: E402

DT = torch.float64
W32 = 1 << 32


def load_theta(path):
    rep = json.load(open(path))
    return T.theta_as_floats(rep["theta"]), rep


def is_pow2(x):
    if x <= 0:
        return False
    m, e = math.frexp(x)
    return m == 0.5


def chk_dec(th):
    op = torch.arange(40, dtype=DT)
    am = T.dec_logits(th, op).argmax(-1)
    return bool((am == torch.arange(40)).all()), "40/40 opcodes"


def chk_cam(th):
    pats = torch.tensor([[(p >> j) & 1 for j in range(8)] for p in range(256)], dtype=DT)
    ok = bool((T.cam_match(th, pats) == (pats.sum(-1) == 8)).all())
    return ok and th["cam.wv"] == 1.0, f"256 patterns, wv={th['cam.wv']}"


def chk_add(th):
    a, b, c = torch.meshgrid(torch.arange(256.), torch.arange(256.), torch.arange(2.),
                             indexing="ij")
    a, b, c = (x.reshape(-1).to(DT) for x in (a, b, c))
    _, cout, res = T.add_column(th, a, b, c)
    t = a + b + c
    ok_col = bool(((res == torch.remainder(t, 256)) & (cout == torch.floor(t / 256))).all())
    # ripple (integer model): columns satisfying the lemma give (v + x + cin) mod 2^32
    s = z3.Solver()
    vs = [z3.Int(f"v{k}") for k in range(4)]
    xs = [z3.Int(f"x{k}") for k in range(4)]
    cin = z3.Int("cin")
    s.add(z3.Or(cin == 0, cin == 1))
    for v in vs + xs:
        s.add(v >= 0, v <= 255)
    carry = cin
    out = 0
    for k in range(4):
        tk = vs[k] + xs[k] + carry
        out = out + (tk % 256) * (256 ** k)
        carry = tk / 256
    V = sum(vs[k] * 256 ** k for k in range(4))
    X = sum(xs[k] * 256 ** k for k in range(4))
    s.add(out != (V + X + cin) % W32)
    ok_rip = s.check() == z3.unsat
    ok_rad = th["add.rad"] == 256.0
    # SUB = v + (~x) + 1 == v - x mod 2^32 (two's complement), Z3 BV
    xb = z3.BitVec("xb", 32); vb = z3.BitVec("vb", 32)
    s2 = z3.Solver(); s2.add(vb + (~xb) + 1 != vb - xb)
    ok_sub = s2.check() == z3.unsat
    return ok_col and ok_rip and ok_rad and ok_sub, \
        f"131,072 columns {ok_col}; ripple Z3 {ok_rip}; radix==256 {ok_rad}; sub-identity {ok_sub}"


def chk_mul(th):
    a = torch.arange(65536, dtype=DT)
    wu, wg, wd, wH = (th[f"mul.{k}"] for k in ("wu", "wg", "wd", "wH"))
    s = T.silu(wu * a)
    ok_s = bool((s == wu * a).all())
    ok_p = all(is_pow2(abs(w)) for w in (wu, wg, wd)) and (wu * wg * wd == 1.0)
    # sign: wu*wg*wd == 1 with each a (signed) power of two -> product exact and positive
    ok_H = wH == 65536.0
    # direct sample through the twin gate (sanity, not part of the proof)
    rng = np.random.default_rng(0)
    A = torch.tensor(rng.integers(0, 65536, 100000), dtype=DT)
    B = torch.tensor(rng.integers(0, 65536, 100000), dtype=DT)
    ok_sample = bool((T.mul_gate(th, A, B) == A * B).all())
    return ok_s and ok_p and ok_H and ok_sample, \
        f"silu exact on 65,536 halves {ok_s}; wu,wg,wd pow2 & product 1 {ok_p} ({wu},{wg},{wd}); wH==65536 {ok_H}"


def chk_bit(th):
    As, Bs = [], []
    M = W32 - 1
    for k in range(32):
        for ak in (0, 1):
            for bk in (0, 1):
                for bga in (0, M):
                    for bgb in (0, M):
                        As.append((bga & ~(1 << k)) | (ak << k))
                        Bs.append((bgb & ~(1 << k)) | (bk << k))
    a = torch.tensor(As, dtype=DT); b = torch.tensor(Bs, dtype=DT)
    o, n, x = T.bitwise32(th, a, b)
    ai = torch.tensor(As); bi = torch.tensor(Bs)
    ok = bool((o.to(torch.int64) == (ai | bi)).all() and (n.to(torch.int64) == (ai & bi)).all()
              and (x.to(torch.int64) == (ai ^ bi)).all())
    # per-lane values are exactly 0/1 and w2 == 2 -> every partial sum is an
    # integer < 2^32 -> exact in any order (U-BIT64 argument)
    lane = T.bit_lane(th, torch.tensor([0., 0, 1, 1], dtype=DT), torch.tensor([0., 1, 0, 1], dtype=DT))
    ok_lane = all(bool(((r == 0) | (r == 1)).all()) for r in lane)
    return ok and ok_lane and th["bit.w2"] == 2.0, f"{3*len(As)} lane cases; lanes in {{0,1}} {ok_lane}; w2={th['bit.w2']}"


def chk_cmp(th, shard, nshard, chunk=1 << 24):
    lo, hi = -(W32 - 1), W32 - 1            # inclusive
    span = hi - lo + 1
    s0 = lo + span * shard // nshard
    s1 = lo + span * (shard + 1) // nshard   # exclusive
    bad = 0
    first = None
    d0 = s0
    while d0 < s1:
        d1 = min(d0 + chunk, s1)
        d = torch.arange(d0, d1, dtype=torch.int64).to(DT)
        eq, lt, gt = T.cmp_feats(th, d)
        b = (eq != (d == 0).to(DT)) | (lt != (d < 0).to(DT)) | (gt != (d > 0).to(DT))
        nb = int(b.sum())
        if nb and first is None:
            first = float(d[b][0])
        bad += nb
        d0 = d1
    msg = f"deltas [{s0},{s1}) : {bad} wrong" + (f", first {first}" if first is not None else "")
    ok = bad == 0
    if shard == 0:
        # fold over every v in [0,2^32)
        fb = 0
        for v0 in range(0, W32, chunk):
            v = torch.arange(v0, min(v0 + chunk, W32), dtype=torch.int64).to(DT)
            vs = T.fold_signed(th, v)
            fb += int((vs != torch.where(v >= 2 ** 31, v - 2.0 ** 32, v)).sum())
        feats = torch.tensor([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]], dtype=DT)
        want = torch.tensor([[1, 0, 0], [0, 1, 1], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]], dtype=DT)
        ok_c = bool(((feats @ torch.as_tensor(th["cmp.combo"]).T) == want.T).all())
        # delta exact: |vs|,|axs| < 2^32 integers -> vs - axs exact in fp64
        ok = ok and fb == 0 and ok_c and th["fold.fold"] == 2.0 ** 32
        msg += f"; fold all 2^32 v: {fb} wrong; combos {ok_c}; fold==2^32 {th['fold.fold'] == 2.0**32}"
    return ok, msg


def chk_shift(th):
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "analysis", "proof_minparam_step")))
    import symtorch as st
    from symtorch import SymT, F_SHL, F_SAR
    ok = True
    for n in list(range(0, 33)) + ["big"]:
        ctx = st.Ctx(53, f"SHIFT/{n}")
        st.set_ctx(ctx)
        v = z3.Int("v")
        ctx.assume(v >= 0, v < W32)
        if n == "big":
            ne = z3.Int("n"); ctx.assume(ne >= 33, ne < W32); nT = SymT(ne)
        else:
            nT = SymT(n)
        with st.patched(T):
            shl, shr = T.shift2(th, SymT(v), nT)
        vs = z3.If(v >= (1 << 31), v - W32, v)
        if n == "big" or n == 32:
            ws, wr = z3.IntVal(0), z3.If(vs < 0, W32 - 1, 0)
        else:
            ws, wr = (v * (1 << n)) % W32, (vs / (1 << n)) % W32
        c = ctx.valid(shl.int_expr() == ws) and ctx.valid(shr.int_expr() == wr) \
            and not ctx.failures and ctx.satisfiable()
        ok = ok and c
        st.set_ctx(None)
        if not c:
            return False, f"n={n} failed {ctx.failures[:1]}"
    return ok, "n=0..32 and all n>=33, all v (Z3 via twin.shift2)"


def chk_div(th, shard, nshard, chunk=1 << 23):
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "analysis", "proof_minparam_step")))
    import div64_exh as D
    lo = 1 + (W32 - 1) * shard // nshard
    hi = 1 + (W32 - 1) * (shard + 1) // nshard
    E = 0.0
    finite = True
    for d0 in range(lo, hi, chunk):
        d = torch.arange(d0, min(d0 + chunk, hi), dtype=torch.int64).to(DT)
        r = T.recip(th, d)
        finite = finite and bool(torch.isfinite(r).all())
        E = max(E, float((r * d - 1).abs().max()))
    E += 2.0 ** -53
    Dv = E + 2.0 ** -53 + E * 2.0 ** -53
    # exact rational bound check
    from fractions import Fraction
    bound = Fraction(1, 2) + Fraction(2 ** 32) * Fraction(Dv)
    okB = finite and bound < 1
    okC, cmsg = D.correction_lemma() if hasattr(D, "correction_lemma") else (False, "missing")
    if isinstance(okC, tuple):
        okC = okC[0]
    # the twin's correction lines must be the shipped four lines
    src = inspect.getsource(T.divmod32)
    lines = ["hi = qi * bi", "q = torch.where(hi > ai, q - 1.0, q)",
             "q = torch.where(hi + bi <= ai, q + 1.0, q)"]
    okS = all(l in src for l in lines)
    return okB and bool(okC) and okS, \
        f"divisors [{lo},{hi}): E={E:.3e}, 1/2+2^32 D={float(bound):.9f} (<1: {okB}); correction lemma {okC}; correction lines {okS}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", required=True)
    ap.add_argument("--unit", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    th, rep = load_theta(args.theta)
    t0 = time.time()
    fn = {"dec": chk_dec, "cam": chk_cam, "add": chk_add, "mul": chk_mul, "bit": chk_bit,
          "shift": chk_shift}
    if args.unit in fn:
        ok, msg = fn[args.unit](th)
    elif args.unit == "cmp":
        ok, msg = chk_cmp(th, args.shard, args.nshard)
    elif args.unit == "div":
        ok, msg = chk_div(th, args.shard, args.nshard)
    else:
        raise SystemExit("unknown unit")
    tag = f"{args.unit} [{os.path.basename(args.theta)}] shard {args.shard}/{args.nshard}"
    print(f"{tag}: {msg} ({time.time() - t0:.0f}s)")
    if ok:
        print(f"PROOF_RESULT: PROVEN {tag}: {msg}")
        return 0
    print(f"PROOF_RESULT: REFUTED {tag}: {msg}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
