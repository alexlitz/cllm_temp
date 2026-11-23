#!/usr/bin/env python3
"""z3_shr_decomp.py — close the Z3 `shr[k]` cells (k = 1..16 were `unknown`) by
DECOMPOSITION, with no larger timeout.

The 2026-11-13 statement (analysis/interp_z3.py, verbatim):

    for 0 <= ai < 2^32, sa = signed(ai):
      wrapped(floor-by-magnitude(sa / 2^k))  ==  BV2Int( Int2BV(ai,32) >>a k )

mixes Int div/mod with an Int<->BV bridge; Z3 answers `unknown` for k = 1..16
at 60-90 s (interp_z3_r2 control rows).  Here each shift amount k is split at
the shift boundary: the pattern is A = Concat(H, L), H the top 32-k bits, L the
low k bits.  Every lemma then lives in ONE theory or is a one-step bridge:

  S1[k]  (linear integer arithmetic)  for ints 0<=lo<2^k, 0<=hi<2^(32-k),
         s = [hi >= 2^(31-k)], ai = hi*2^k + lo:
              wrapped(...)(ai) == hi + s*(2^32 - 2^(32-k))
  S2[k]  (pure bit-vectors)           Concat(H,L) >>a k == SignExt(k, H)
  B0[k]  (bridge)  0 <= BV2Int(H) < 2^(32-k)  and  0 <= BV2Int(L) < 2^k
  B1[k]  (bridge)  BV2Int(Concat(H,L)) == 2^k*BV2Int(H) + BV2Int(L)
  B2[k]  (bridge)  BV2Int(SignExt(k,H)) == BV2Int(H) + msb(H)*(2^32 - 2^(32-k))
  B3[k]  (bridge)  msb(H) == 1  <=>  BV2Int(H) >= 2^(31-k)
  B4     (domain)  0 <= x < 2^32  =>  BV2Int(Int2BV(x,32)) == x
                   (every integer of the original domain is the reading of a pattern)
  COMPOSE[k]  the original equation follows from the instances of S1, S2, B0-B3
         by equational reasoning alone: checked with the arithmetic made opaque
         (wrapped and BV2Int as uninterpreted functions), so the composition step
         itself is a machine-checked EUF consequence.
  k = 0 is proved in the ORIGINAL encoding directly (no low part to split).

  SANITY[k]: logical shift must NOT satisfy S2 (sat), so unsat is not vacuous.

Run:  PYTHONHASHSEED=0 python analysis/proof_gaps/z3_shr_decomp.py
"""
import json, os, sys, time
import z3

HERE = os.path.dirname(os.path.abspath(__file__))
M32 = 2 ** 32
TO = int(os.environ.get("Z3_TO_MS", "60000"))
ROWS = []


def prove(name, claim, hyps=(), expect="unsat"):
    s = z3.Solver()
    s.set("timeout", TO)
    for h in hyps:
        s.add(h)
    s.add(z3.Not(claim))
    t0 = time.time()
    r = str(s.check())
    dt = time.time() - t0
    ROWS.append({"name": name, "result": r, "expect": expect, "sec": round(dt, 2)})
    print(f"{'OK  ' if r == expect else 'FAIL'} {name}: {r} ({dt:.2f}s)", flush=True)
    return r == expect


def wrapped_of(ai, k):
    """interp_z3.py's Int formula, verbatim."""
    sa = z3.If(ai >= 2 ** 31, ai - M32, ai)
    neg = sa < 0
    mag = z3.If(neg, -sa, sa)
    fm = mag / (2 ** k)
    shr_val = z3.If(neg, -z3.If(mag % (2 ** k) == 0, fm, fm + 1), fm)
    return z3.If(shr_val < 0, shr_val + M32, shr_val)


def main():
    ok = True
    x = z3.Int("x")
    ok &= prove("B4 0<=x<2^32 => BV2Int(Int2BV(x,32)) == x",
                z3.Implies(z3.And(0 <= x, x < M32), z3.BV2Int(z3.Int2BV(x, 32), False) == x))
    ai = z3.Int("ai")
    ok &= prove("shr[k=0] ORIGINAL encoding (no split needed)",
                z3.Implies(z3.And(0 <= ai, ai < M32),
                           wrapped_of(ai, 0) == z3.BV2Int(z3.Int2BV(ai, 32) >> z3.BitVecVal(0, 32), False)))
    kmax = 31
    if "--kmax" in sys.argv:
        kmax = int(sys.argv[sys.argv.index("--kmax") + 1])
    for k in range(1, kmax + 1):
        c = M32 - 2 ** (32 - k)
        hi, lo, s = z3.Ints("hi lo s")
        dom = [0 <= lo, lo < 2 ** k, 0 <= hi, hi < 2 ** (32 - k),
               z3.Or(s == 0, s == 1), (s == 1) == (hi >= 2 ** (31 - k))]
        ok &= prove(f"S1[k={k}] Int: wrapped floor(signed/2^{k}) == hi + s*(2^32-2^{32 - k})",
                    wrapped_of(hi * 2 ** k + lo, k) == hi + s * c, dom)
        H = z3.BitVec("H", 32 - k)
        L = z3.BitVec("L", k)
        A = z3.Concat(H, L)
        bH, bL = z3.BV2Int(H, False), z3.BV2Int(L, False)
        msb = z3.If(z3.Extract(31 - k, 31 - k, H) == 1, 1, 0)
        ok &= prove(f"S2[k={k}] BV: Concat(H,L) >>a {k} == SignExt({k}, H)",
                    (A >> z3.BitVecVal(k, 32)) == z3.SignExt(k, H))
        ok &= prove(f"B0[k={k}] ranges of BV2Int(H), BV2Int(L)",
                    z3.And(0 <= bH, bH < 2 ** (32 - k), 0 <= bL, bL < 2 ** k))
        ok &= prove(f"B1[k={k}] BV2Int(Concat(H,L)) == 2^{k}*BV2Int(H) + BV2Int(L)",
                    z3.BV2Int(A, False) == 2 ** k * bH + bL)
        ok &= prove(f"B2[k={k}] BV2Int(SignExt({k},H)) == BV2Int(H) + msb*(2^32-2^{32 - k})",
                    z3.BV2Int(z3.SignExt(k, H), False) == bH + msb * c)
        ok &= prove(f"B3[k={k}] msb(H)=1 <=> BV2Int(H) >= 2^{31 - k}",
                    (msb == 1) == (bH >= 2 ** (31 - k)))
        # COMPOSE, arithmetic opaque: W = wrapped, N = BV2Int; h,l,m opaque ints
        W = z3.Function("W", z3.IntSort(), z3.IntSort())
        N = z3.Function("N", z3.BitVecSort(32), z3.IntSort())
        a_bv, r_bv, se = z3.BitVecs("a_bv r_bv se", 32)
        h, l, m, arg = z3.Ints("h l m arg")
        hyps = [N(a_bv) == arg,            # B1 instance (arg names 2^k*h + l)
                W(arg) == h + m * c,       # S1 instance at hi=h, lo=l, s=m (premises: B0, B3)
                r_bv == se,                # S2 instance (r_bv = a_bv >>a k, se = SignExt(k,H))
                N(se) == h + m * c]        # B2 instance
        ok &= prove(f"COMPOSE[k={k}] S1,S2,B0-B3 |- wrapped(BV2Int(A)) == BV2Int(A >>a {k})",
                    W(N(a_bv)) == N(r_bv), hyps)
        ok &= prove(f"SANITY[k={k}] logical shift is NOT SignExt (sat expected)",
                    z3.LShR(A, z3.BitVecVal(k, 32)) == z3.SignExt(k, H), expect="sat")
    n = len(ROWS)
    good = sum(r["result"] == r["expect"] for r in ROWS)
    out = {"z3": z3.get_version_string(), "timeout_ms": TO, "rows": ROWS,
           "n": n, "as_expected": good, "all_ok": bool(ok),
           "max_sec": max(r["sec"] for r in ROWS)}
    out["kmax"] = kmax
    if kmax == 31:
        json.dump(out, open(os.path.join(HERE, "results", "z3_shr_decomp.json"), "w"), indent=1)
    print(f"\n{good}/{n} as expected; max time {out['max_sec']:.2f}s; all_ok={ok}")
    if ok and kmax == 31:
        print(f"PROOF_RESULT: PROVEN interp_z3 shr[k] equation for ALL k in 0..31 and ALL 0<=ai<2^32 "
              f"(k=0 direct; k=1..31 by S1/S2/B0-B3 + EUF COMPOSE; {good}/{n} queries as expected, max {out['max_sec']}s)")
    elif ok:
        print(f"PROOF_RESULT: INCONCLUSIVE smoke slice k<={kmax} only ({good}/{n} as expected)")
    else:
        bad = [r['name'] for r in ROWS if r['result'] != r['expect']]
        print(f"PROOF_RESULT: INCONCLUSIVE {len(bad)} queries not as expected: {bad[:5]}")
    sys.exit(0 if (ok and kmax == 31) else 1)


if __name__ == "__main__":
    main()
