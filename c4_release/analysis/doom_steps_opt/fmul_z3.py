#!/usr/bin/env python3
"""Z3: the `fmul` rewrite of FixedMul (hot_patches.py) == the port's FixedMul for all 2^64 (a, b),
in 32-bit wrap-around arithmetic, for BOTH an arithmetic and a logical >> (so the result does not
depend on which shift the machine has).  *[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md

    python analysis/doom_steps_opt/fmul_z3.py [timeout_s]
"""
import json
import sys
import time

import z3


def run(shr_name, timeout_s):
    shr = (lambda x, k: x >> k) if shr_name == "arith" else (lambda x, k: z3.LShR(x, k))
    a, b = z3.BitVecs("a b", 32)
    M = z3.BitVecVal(65535, 32)
    ah, al, bh, bl = shr(a, 16), a & M, shr(b, 16), b & M
    r = (ah * bh) << 16
    r = r + ah * bl + bh * al
    old = r + (shr(al * bl, 16) & M)
    new = shr(a, 16) * b + shr(b, 16) * (a & M) + (shr((a & M) * (b & M), 16) & M)
    s = z3.Solver()
    s.set("timeout", timeout_s * 1000)
    s.add(old != new)
    t = time.time()
    res = s.check()
    return dict(shr=shr_name, result=str(res), proven=(res == z3.unsat), seconds=round(time.time() - t, 1))


if __name__ == "__main__":
    to = int(sys.argv[1]) if len(sys.argv) > 1 else 1800
    out = [run("arith", to), run("logical", to)]
    print(json.dumps(out))
    ok = all(o["proven"] for o in out)
    print("PROOF_RESULT:", "PROVEN" if ok else ("REFUTED" if any(o["result"] == "sat" for o in out) else "INCONCLUSIVE"))
