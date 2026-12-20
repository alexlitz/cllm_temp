#!/usr/bin/env python3
"""Z3: the `fmul` rewrite of FixedMul (hot_patches.py) == the port's FixedMul for all 2^64 (a, b),
in 32-bit wrap-around arithmetic, for BOTH an arithmetic and a logical >> (so the result does not
depend on which shift the machine has).  *[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md

Two routes:
  direct   one query old(a, b) != new(a, b) over 32-bit bit-vectors (multiplier equivalence; SAT on
           bit-blasted multipliers may not finish -- reported as is);
  lemmas   L1: b == ((b >> 16) << 16) + (b & 65535) for every b (no multiplication; Z3);
           L3: (x << 16) == x * 65536 for every x (no variable product; Z3);
           L2: with ah, al, bh, bl, t FREE 32-bit variables (so it holds a fortiori for the actual
               ones), (ah*bh)*65536 + ah*bl + bh*al + t == ah*(bh*65536 + bl) + bh*al + t
               (a ring identity mod 2^32: Z3's sum-of-monomials simplification reduces the negated
               goal to False);
           then new(a, b) = ah*b + bh*al + t =[L1] ah*((bh << 16) + bl) + bh*al + t
                =[L3] ah*(bh*65536 + bl) + bh*al + t =[L2] (ah*bh)*65536 + ah*bl + bh*al + t
                =[L3] ((ah*bh) << 16) + ah*bl + bh*al + t = old(a, b),
           with t = ((al*bl) >> 16) & 65535 the same term on both sides.

    python analysis/doom_steps_opt/fmul_z3.py [timeout_s] [--direct]
"""
import json
import sys
import time

import z3


def _shr(kind):
    return (lambda x, k: x >> k) if kind == "arith" else (lambda x, k: z3.LShR(x, k))


def _check(claim, timeout_s):
    # sum-of-monomials normalisation first (ring identities mod 2^32 become syntactic), then SMT
    s = z3.Then(z3.With("simplify", som=True, mul2concat=False), "solve-eqs", "smt").solver()
    s.set("timeout", timeout_s * 1000)
    s.add(z3.Not(claim))
    t = time.time()
    r = s.check()
    return dict(result=str(r), proven=(r == z3.unsat), seconds=round(time.time() - t, 2))


def direct(kind, timeout_s):
    shr = _shr(kind)
    a, b = z3.BitVecs("a b", 32)
    M = z3.BitVecVal(65535, 32)
    ah, al, bh, bl = shr(a, 16), a & M, shr(b, 16), b & M
    r = (ah * bh) << 16
    r = r + ah * bl + bh * al
    old = r + (shr(al * bl, 16) & M)
    new = shr(a, 16) * b + shr(b, 16) * (a & M) + (shr((a & M) * (b & M), 16) & M)
    return dict(route="direct", shr=kind, **_check(old == new, timeout_s))


def ring_l2(wrong=False):
    """L2 (no shift of a or b in it, so one proof serves both >> kinds): the goal Not(claim) is
    reduced by sum-of-monomials simplification + solve-eqs; PROVEN iff the tactic closes it to False."""
    ah, al, bh, bl, t = z3.BitVecs("ah al bh bl t", 32)
    claim = ((ah * bh) * 65536) + ah * bl + bh * al + t == ah * ((bh * 65536) + bl) + bh * al + t
    if wrong:                      # negative control: the ah*bl partial product dropped on the left
        claim = ((ah * bh) * 65536) + bh * al + t == ah * ((bh * 65536) + bl) + bh * al + t
    g = z3.Goal()
    g.add(z3.Not(claim))
    t0 = time.time()
    r = z3.Then(z3.With("simplify", som=True, mul2concat=False), "solve-eqs")(g)
    closed = len(r) == 1 and len(r[0]) == 1 and z3.is_false(r[0][0])
    return dict(result=str(r), proven=closed, seconds=round(time.time() - t0, 3))


def lemmas(kind, timeout_s, l2):
    shr = _shr(kind)
    b = z3.BitVec("b", 32)
    l1 = _check(b == (shr(b, 16) << 16) + (b & 65535), timeout_s)
    x = z3.BitVec("x", 32)
    l3 = _check((x << 16) == x * 65536, timeout_s)
    return dict(route="lemmas", shr=kind, L1=l1, L2=l2, L3=l3, proven=l1["proven"] and l2["proven"] and l3["proven"])


if __name__ == "__main__":
    to = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 1800
    l2 = ring_l2()
    out = [lemmas("arith", to, l2), lemmas("logical", to, l2)]
    if "--direct" in sys.argv:
        out += [direct("arith", to), direct("logical", to)]
    neg = ring_l2(wrong=True)
    out.append(dict(route="negative control (wrong L2)", proven=neg["proven"], result=neg["result"]))
    print(json.dumps(out))
    ok = out[0]["proven"] and out[1]["proven"] and not neg["proven"]
    print("PROOF_RESULT:", "PROVEN" if ok else "INCONCLUSIVE")
