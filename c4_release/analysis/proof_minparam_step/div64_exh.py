#!/usr/bin/env python3
r"""div64_exh.py — lemma DIV64 for the SHIPPED fp64 package (c4vm_minflop.fp64_whole),
re-proven on the current code (the Nov-13 W2d artifact predates later edits).

CLAIM (per shard of divisors d in [lo, hi) subset of [1, 2^32)):
  for every v in [0, 2^32) and every d in the shard,
  Fp64WholeFullISAVM._divmod_candidates(v, d) == (v // d, v % d)
  with the shipped default flags (C4_OPT_MAGIC_FOLD=1).

PROOF (three machine-checked parts; nothing sampled):
  (E) EXHAUSTION: for EVERY d in the shard, the shipped reciprocal_logsink_batched(d)
      is finite and |r*d - 1| <= E_shard, where E_shard = max over the shard of the
      fp64-evaluated |fl(r*d) - 1| plus 2^-53 (the rounding slack of that one product,
      since r*d lies in [1/2, 2)).
  (B) BOUND (exact rationals): qf = fl(v*r) = (v/d)(1+eps)(1+eta), |eps| <= E_shard,
      |eta| <= 2^-53, v/d < 2^32, so |qf - v/d| <= 2^32 * D, D = E+2^-53+E*2^-53;
      q = round(qf) gives |q - v/d| <= 1/2 + 2^32 D.  Checked: 1/2 + 2^32 D < 1,
      hence |q*d - v| < d.
  (C) CORRECTION (Z3, integers): for all ints v in [0,2^32), d in [1,2^32), q with
      |q*d - v| < d, the shipped one-round +/-1 correction returns q' with
      q'*d <= v < q'*d + d, i.e. q' = v // d and v - q'*d = v % d; the int64
      products are < 2^63.  The correction is transcribed from the shipped source;
      the script refuses (INCONCLUSIVE) if that source's hash differs from the one
      the transcription was written against.
  Division by zero: d == 0 -> (0, 0) by the explicit torch.where (shipped code,
  checked by running it on d == 0 for v in a boundary set AND symbolically trivial).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from fractions import Fraction

import torch
import z3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import proof_step as PS                                  # noqa: E402

# sha256[:16] of inspect.getsource(divmod_logsink_batched) the (C) transcription matches
EXPECTED_SRC = {"divmod_logsink_batched": None, "_divmod_candidates": None}
EXPECTED_FILE = os.path.join(HERE, "results", "div64_src_hash.json")


def src_hashes(FW):
    return {"divmod_logsink_batched": hashlib.sha256(
                inspect.getsource(FW.divmod_logsink_batched).encode()).hexdigest()[:16],
            "_divmod_candidates": hashlib.sha256(
                inspect.getsource(FW.Fp64WholeFullISAVM._divmod_candidates).encode()).hexdigest()[:16]}


def correction_lemma():
    """(C): the shipped correction loop body, transcribed:
        hi = qi*bi; q = where(hi > ai, q-1, q); q = where(hi + bi <= ai, q+1, q)
    NOTE: both wheres test the SAME hi (computed once from the pre-correction q)."""
    v, d, q = z3.Ints("v d q")
    hi = q * d
    q1 = z3.If(hi > v, q - 1, q)
    q2 = z3.If(hi + d <= v, q1 + 1, q1)
    hyp = z3.And(v >= 0, v < 2 ** 32, d >= 1, d < 2 ** 32, q * d - v < d, v - q * d < d)
    concl = z3.And(q2 * d <= v, v < q2 * d + d, q >= 0, q <= 2 ** 32,
                   hi < 2 ** 63, hi > -(2 ** 63), hi + d < 2 ** 63)
    s = z3.Solver()
    s.set("timeout", 600000)
    s.add(hyp, z3.Not(concl))
    r = s.check()
    return r == z3.unsat, str(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1", help="i/n: divisors d in [1,2^32) split into n equal ranges")
    ap.add_argument("--limit", type=int, default=0, help="smoke only: stop after this many divisors")
    ap.add_argument("--chunk", type=int, default=1 << 21)
    ap.add_argument("--write-src-hash", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    p64, _ = PS.load_packages()
    FW = p64["fp64_whole"]
    hs = src_hashes(FW)
    if args.write_src_hash:
        json.dump(hs, open(EXPECTED_FILE, "w"), indent=1)
        print("wrote", hs)
        return 0
    exp = json.load(open(EXPECTED_FILE))
    if exp != hs:
        print(f"PROOF_RESULT: INCONCLUSIVE shipped divmod source changed {hs} != {exp}; re-audit (C)")
        return 2
    if os.environ.get("C4_OPT_MAGIC_FOLD", "1") == "0":
        print("PROOF_RESULT: INCONCLUSIVE C4_OPT_MAGIC_FOLD=0 is not the shipped default path")
        return 2
    i, n = (int(x) for x in args.shard.split("/"))
    N = (1 << 32) - 1                               # divisors 1 .. 2^32-1
    lo = 1 + (N * i) // n
    hi = 1 + (N * (i + 1)) // n
    if args.limit:
        hi = min(hi, lo + args.limit)
    t0 = time.time()
    maxe = 0.0
    argmax = None
    bad = 0
    d0 = lo
    while d0 < hi:
        d1 = min(hi, d0 + args.chunk)
        b = torch.arange(d0, d1, dtype=torch.float64)
        r = FW.reciprocal_logsink_batched(b)
        if not bool(torch.isfinite(r).all()) or not bool((r > 0).all()):
            bad += int((~torch.isfinite(r) | (r <= 0)).sum())
        e = (r * b - 1.0).abs()
        m, k = e.max(dim=0)
        if float(m) > maxe:
            maxe, argmax = float(m), d0 + int(k)
        d0 = d1
    E = Fraction(maxe) + Fraction(1, 2 ** 53)
    eta = Fraction(1, 2 ** 53)
    D = E + eta + E * eta
    slack = Fraction(1, 2) + (2 ** 32) * D
    bound_ok = slack < 1 and maxe < 0.25
    c_ok, c_res = correction_lemma()
    # d == 0 branch + boundary run of the shipped code (real torch)
    VM = FW.Fp64WholeFullISAVM.__new__(FW.Fp64WholeFullISAVM)
    VM.mask = PS.M32
    vs = [0, 1, 2, 3, 65535, 65536, 2 ** 31 - 1, 2 ** 31, PS.M32 - 1, PS.M32]
    edge_bad = []
    for v in vs:
        for dd in [0] + ([lo, hi - 1] if hi > lo else []):
            out = VM._divmod_candidates(torch.tensor([float(v)], dtype=torch.float64),
                                        torch.tensor([float(dd)], dtype=torch.float64))
            want = (0, 0) if dd == 0 else (v // dd, v % dd)
            got = (int(out[p64["isa"].DIV].item()), int(out[p64["isa"].MOD].item()))
            if got != want:
                edge_bad.append((v, dd, got, want))
    res = {"shard": args.shard, "d_range": [lo, hi], "n_divisors": hi - lo, "smoke_limit": args.limit,
           "max_fp_err": maxe, "argmax_d": argmax, "E_shard": float(E), "slack": float(slack),
           "nonfinite_or_nonpos": bad, "bound_ok": bound_ok, "correction_lemma": c_res,
           "edge_bad": edge_bad, "src_hash": hs, "wall_s": round(time.time() - t0, 1)}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    tag = args.shard.replace("/", "of")
    with open(os.path.join(HERE, "results", f"div64_exh_{tag}{'_smoke' if args.limit else ''}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))
    ok = bad == 0 and bound_ok and c_ok and not edge_bad
    dom = f"v in [0,2^32), d in [{lo},{hi}) (shard {args.shard} of [1,2^32))"
    if not ok:
        print(f"PROOF_RESULT: REFUTED DIV64 shard {args.shard}: {res}")
        return 1
    if args.limit:
        print(f"PROOF_RESULT: INCONCLUSIVE smoke slice only ({hi-lo} divisors)")
        return 2
    print(f"PROOF_RESULT: PROVEN shipped fp64 _divmod_candidates == (v//d, v%d) for {dom}; "
          f"max|r*d-1|={maxe:.3e}, 1/2+2^32*D={float(slack):.6f}<1, correction Z3 unsat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
