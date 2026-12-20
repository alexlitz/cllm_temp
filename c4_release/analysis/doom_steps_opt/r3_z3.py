#!/usr/bin/env python3
"""Z3 attempts for the round-3 arithmetic rewrites (32-bit bit-vectors, c4vm32 semantics).
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md §9

  frot_x     for all x, d:  ((x + d) >> 16) & 63 == (((x << 10) + (d << 10)) >> 26) & 63
  frot_rng   for all x, d:  s = ((x << 10) + (d << 10)) >> 26 satisfies -32 <= s <= 31
  frot_read  for all x, d:  ((s + 32 + 32) & 63) == ((x + d) >> 16) & 63   (the rotated-row read)
  frot_step  for all sx:    k * (sx << 10) == (k * sx) << 10, k = 1..8  (the precomputed offsets)
  fmseg      seg3's inlined FixedMul with b's halves hoisted == round 2's fmul expression (all a, b)
  planes2_x  for all base p (multiple of 8, < 2^28) and 0 <= x < 2^20: ((p + 8 * (5 + x) - p) >> 3) - 5 == x
  udiv       for all b >= 0: the inlined dc_iscale == __udiv32(0xffffffff, b)  (32-bit SDIV; may time out)
Each prints PROVEN / REFUTED / INCONCLUSIVE (timeout).  `--negctl` adds deliberately wrong variants
that must be REFUTED.

    python analysis/doom_steps_opt/r3_z3.py [timeout_s] [--negctl]
"""
import json
import sys
import time

import z3

T = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 600
NEG = "--negctl" in sys.argv
BV = lambda n: z3.BitVec(n, 32)
C = lambda v: z3.BitVecVal(v & 0xFFFFFFFF, 32)


def prove(name, claim, timeout=T):
    s = z3.Solver()
    s.set("timeout", timeout * 1000)
    s.add(z3.Not(claim))
    t0 = time.time()
    r = s.check()
    res = "PROVEN" if r == z3.unsat else "REFUTED" if r == z3.sat else "INCONCLUSIVE"
    out = dict(claim=name, result=res, seconds=round(time.time() - t0, 1))
    if r == z3.sat:
        out["counterexample"] = str(s.model())[:300]
    print(json.dumps(out), flush=True)
    return out


def sdiv(a, b):
    """c4vm32 DIV: truncating, x / 0 == 0 (z3's bvsdiv truncates; it defines x / 0 differently)."""
    return z3.If(b == 0, C(0), a / b)


def udiv32(a, b):
    neg = z3.If(z3.UGE(a, b), C(1), C(0))          # b < 0 branch: unsigned a >= b
    q = sdiv((a >> 1) & C(0x7fffffff), b) << 1
    r = a - q * b
    q2 = z3.If((r ^ C(0x80000000)) >= (b ^ C(0x80000000)), q + 1, q)
    return z3.If(b < 0, neg, z3.If(a >= 0, sdiv(a, b), q2))


def main():
    res = []
    x, d, sx, a, b, p, xx = BV("x"), BV("d"), BV("sx"), BV("a"), BV("b"), BV("p"), BV("xx")
    u = ((x + d) >> 16) & C(63)
    sh = 25 if NEG else 26
    s = ((x << 10) + (d << 10)) >> sh
    res.append(prove("frot_x" + ("_NEG" if NEG else ""), u == (s & C(63))))
    res.append(prove("frot_rng" + ("_NEG" if NEG else ""), z3.And(s >= C(-32), s <= C(31))))
    res.append(prove("frot_read" + ("_NEG" if NEG else ""), ((s + C(64)) & C(63)) == u))
    res.append(prove("frot_step", z3.And(*[C(k) * (sx << 10) == (C(k) * sx) << 10 for k in range(1, 9)])))
    al = a & C(65535)
    fmul_r2 = (a >> 16) * b + (b >> 16) * al + (((al * (b & C(65535))) >> 16) & C(65535))
    bh, bl = b >> 16, b & C(65535)
    fm_seg = (a >> 16) * b + bh * (a & C(65535)) + ((((a & C(65535)) * bl) >> 16) & C(65535))
    if NEG:
        fm_seg = (a >> 16) * b + bh * (a & C(65535))
    res.append(prove("fmseg" + ("_NEG" if NEG else ""), fm_seg == fmul_r2))
    pre = z3.And(p & C(7) == C(0), z3.ULT(p, C(1 << 28)), xx >= 0, xx < C(1 << 20))
    q = p + C(8) * (C(5) + xx)
    xr = (((q - p) >> 3) - C(6 if NEG else 5))
    res.append(prove("planes2_x" + ("_NEG" if NEG else ""), z3.Implies(pre, xr == xx)))
    qq = sdiv(C(0x7fffffff), b) << 1
    inl = z3.If(((C(-1) - qq * b) ^ C(0x80000000)) >= (b ^ C(0x80000000)), qq + (C(0) if NEG else C(1)), qq)
    res.append(prove("udiv" + ("_NEG" if NEG else ""), z3.Implies(b >= 0, inl == udiv32(C(-1), b))))
    return res


if __name__ == "__main__":
    main()
