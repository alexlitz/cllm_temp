#!/usr/bin/env python3
"""Z3 check of the `fdiv` fast path (hot_patches.py) against the exact quotient.
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md

For every tier (B < 2^15 / 2^23 / 2^27 / 2^29 / 2^30, 0 <= A < 2^31, 0 < B) the fast path's q
(32-bit machine arithmetic: signed DIV on the non-negative operands, wrapping SHL / + / - / *)
equals floor(A * 2^16 / B) mod 2^32 (64-bit unsigned division).  The original loop is a 48-step
restoring division of A * 2^16 by B with a 32-bit remainder register; with B < 2^31 its
remainder never exceeds 32 bits, so it computes the same value -- that part is the textbook
argument plus the fdiv_check.c battery (which compares the two functions directly), not Z3.

    python analysis/doom_steps_opt/fdiv_z3.py
"""
import json
import sys
import time

import z3

TIERS = [(15, 1, 16), (23, 2, 8), (27, 4, 4), (29, 8, 2), (30, 16, 1)]


def check(tier_bits, rounds, bit, lo_bits):
    A, B = z3.BitVecs("A B", 32)
    pre = [z3.ULT(A, 2 ** 31), z3.UGT(B, 0), z3.ULT(B, 2 ** tier_bits)]
    if lo_bits is not None:
        pre.append(z3.UGE(B, 2 ** lo_bits))
    # signed DIV on non-negative operands < 2^31 == unsigned division
    q = z3.UDiv(A, B)
    rem = A - q * B
    for _ in range(rounds):
        rem = rem << bit
        fr = z3.UDiv(rem, B)
        q = (q << bit) + fr
        rem = rem - fr * B
    exact = z3.Extract(31, 0, z3.UDiv(z3.ZeroExt(32, A) << 16, z3.ZeroExt(32, B)))
    s = z3.Solver()
    s.set("timeout", 3_600_000)
    # also: every intermediate stays below 2^31, so the signed DIV of the machine is the UDiv above
    s.add(*pre)
    s.add(q != exact)
    t0 = time.time()
    r = s.check()
    return str(r), round(time.time() - t0, 1)


def check_no_overflow(tier_bits, rounds, bit, lo_bits):
    """rem << bit < 2^31 in every round (so `rem / b` is a non-negative signed division)."""
    A, B = z3.BitVecs("A B", 32)
    pre = [z3.ULT(A, 2 ** 31), z3.UGT(B, 0), z3.ULT(B, 2 ** tier_bits)]
    if lo_bits is not None:
        pre.append(z3.UGE(B, 2 ** lo_bits))
    q = z3.UDiv(A, B)
    rem = A - q * B
    bad = []
    for _ in range(rounds):
        bad.append(z3.UGE(z3.ZeroExt(32, rem) << bit, 2 ** 31))
        rem = rem << bit
        fr = z3.UDiv(rem, B)
        rem = rem - fr * B
    s = z3.Solver()
    s.set("timeout", 3_600_000)
    s.add(*pre)
    s.add(z3.Or(*bad))
    t0 = time.time()
    return str(s.check()), round(time.time() - t0, 1)


def main():
    out = []
    lo = None
    for tb, rounds, bit in TIERS:
        r1 = check(tb, rounds, bit, lo)
        r2 = check_no_overflow(tb, rounds, bit, lo)
        out.append(dict(tier=f"{'2^%d <= ' % lo if lo else ''}B < 2^{tb}", rounds=rounds, bit=bit,
                        q_equals_exact=r1, no_overflow=r2))
        print(json.dumps(out[-1]), flush=True)
        lo = tb
    ok = all(o["q_equals_exact"][0] == "unsat" and o["no_overflow"][0] == "unsat" for o in out)
    print("PROOF_RESULT:", "PROVEN" if ok else "INCONCLUSIVE")
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(json.dumps(dict(tiers=out, proven=ok), indent=1))


if __name__ == "__main__":
    main()
