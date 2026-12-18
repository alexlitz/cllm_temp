"""Rigorous bound: the fp64 frame machine's log-sink reciprocal cell gives
Q0 = R(fl(a * RECIP) - 0.5) in {floor(a/b) - 1, floor(a/b), floor(a/b) + 1} for EVERY
a in [0, 2^32) and EVERY divisor b in [1, 2^32), and Q0 = 0 for b = 0, for ANY
summation order of the cell's dot products (check_alu.py then proves the +/-1
corrector exact).

Reads the real constants from the built spec (PWL slopes s_k, f0, the sink key
biases, the nibble extraction).  Exact reference values with mpmath (80 digits).

Cell (step row, B = AX):  nib_j = j-th nibble of (b - 1) mod 2^32 (exact integer round
units, proven by check_alu), LOGK_j = sum_k s_k relu(nib_j - k), key_j = LOGK_j + kb_j,
RECIP = exp(-m) / (exp(-m) + sum_j exp(key_j - m)), m = max(0, max_j key_j).

Mathematically key_j = ln(16^j nib_j) up to the stored-constant error eps_c (measured
exhaustively over all 16 nibble values x 8 positions in exact arithmetic of the
stored float64 constants), and key_j = f0 + j ln 16 for nib_j = 0, so the exact
RECIP = 1/(b + z) with 0 <= z <= sum_j 16^j e^{f0}.  Float evaluation adds at most
  - dot products: gamma_n * sum|terms| (any order, n terms)          [per key]
  - key bias add, exp of (key - m) and of -m: 1 ulp each + |d key|  [relative]
  - the 9-term denominator sum: gamma_9                              [relative]
  - the final division: 1 ulp                                        [relative]
The total relative error E of RECIP vs 1/b gives |a*RECIP - a/b| <= 2^32 E / b, plus
the product rounding 2^-53 * 2^32 and the "- 0.5" rounding; all together < 1/2
guarantees R(x - 0.5) lands in floor(a/b) + {-1, 0, 1} (R rounds to nearest).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

mp.mp.dps = 80
U = 2.0 ** -53


def gamma(n):
    return n * U / (1 - n * U)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--io", default=None, choices=[None, "neural", "tool"])
    ap.add_argument("--unbounded", action="store_true",
                    help="the unbounded build (periodic position lane, capped memory distance)")
    ap.add_argument("--doom", action="store_true", help="the Doom variant (FRAMES_DOOM.md)")
    ap.add_argument("--in-wrap", action="store_true",
                    help="with --io --unbounded: the opt-in input-row index wrap (in_wrap=True)")
    ap.add_argument("--kind", default="fp64", choices=["fp64", "mixed"],
                    help="mixed: the llmvm-mixed frame build's own reciprocal cells (fp64 islands; "
                         "docs/LLMVM_MIXED.md); default fp64")
    args = ap.parse_args()
    if args.kind == "mixed":
        from c4_min.minparam_frames import mixed as M
    else:
        from c4_min.minparam_frames import fp64 as M
    if args.doom:
        spec = M.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)
        print("build", spec.fingerprint()[:8], flush=True)
    else:
        spec = M.build(io=args.io, unbounded=args.unbounded, in_wrap=True if args.in_wrap else None)
        print("build", spec.fingerprint()[:8], flush=True)
    units = [u for L in spec.sub[1::2] for u in L]
    pwl = [u for u in units if u.role == "ln_pwl"]
    sink = [u for u in units if u.role == "recip_sink"]
    assert len(sink) == 1 and len(pwl) == 8 * 15
    sink = sink[0]
    kb = [mp.mpf(b) for _, b in sink.keys]
    assert all(kw == [(f"LOGK_{j}", 1.0)] for j, (kw, _) in enumerate(sink.keys))
    # slopes per lane (read from the real units)
    worst_const, worst_dot = mp.mpf(0), mp.mpf(0)
    exp_keys = {}
    for j in range(8):
        us = [u for u in pwl if u.out[0][0] == f"LOGK_{j}"]
        assert len(us) == 15
        for d in range(16):
            terms = []
            for u in us:
                (lane, w_in), = u.w
                assert lane == f"NIB_{j}" and w_in == 1.0
                r = max(0.0, d + u.b)                        # exact (small integers)
                terms.append(mp.mpf(u.out[0][1]) * r)        # stored slope * relu
            exact_val = mp.fsum(terms) + kb[j]               # exact arithmetic of the stored constants
            target = (mp.log(d) + j * mp.log(16)) if d else exact_val
            worst_const = max(worst_const, abs(exact_val - target))
            sabs = mp.fsum(abs(t) for t in terms) + abs(kb[j])
            worst_dot = max(worst_dot, gamma(len(terms) + 1) * sabs)   # products + sum + bias
            exp_keys[(j, d)] = exact_val
    f0_terms = [exp_keys[(j, 0)] for j in range(8)]
    z_max = mp.fsum(mp.e ** t for t in f0_terms)        # zero-nibble keys' total weight
    # relative error of each exp(key - m) term: |d key| (abs error of key) + 2 ulp (exp)
    # + |d m| (m is one of the keys or 0, same bound) ; the -m subtraction: 1 ulp of |key - m|
    max_key = max(exp_keys.values())
    dkey = worst_dot + 2 * U * (abs(max_key) + 60)      # dot + subtraction of m
    rel_term = 2 * dkey + 2 * U
    rel_den = rel_term + gamma(9)
    rel_recip = rel_term + rel_den + U + worst_const * 2
    # b = 0: RECIP ~ 1/(1 + (2^32 - 1)) ; a*RECIP < 1 - margin  ->  Q0 = R(< 0.5) = 0
    b0 = (1 + mp.mpf(2) ** 32 - 1)
    a_max = mp.mpf(2) ** 32 - 1
    # x = fl(a*RECIP) < 1 for every a  =>  x - 0.5 (exact, Sterbenz) < 0.5  =>  R(.) == 0
    b0_ok = a_max / b0 * (1 + rel_recip) * (1 + U) < 1
    # b >= 1: |a RECIP - a/b| <= (a/b)(rel_recip + z/b) <= 2^32 (rel_recip + z_max)
    err = (mp.mpf(2) ** 32) * (rel_recip + z_max) + (mp.mpf(2) ** 32) * U + mp.mpf(2) ** -20
    ok = err < mp.mpf("0.5") and b0_ok
    msg = (f"stored-constant error {float(worst_const):.3e}, dot error {float(worst_dot):.3e}, "
           f"zero-nibble weight {float(z_max):.3e}, RECIP relative error <= {float(rel_recip):.3e}, "
           f"|a*RECIP - a/b| <= {float(err):.3e} < 0.5 for all a, b < 2^32; b = 0 -> Q0 = 0: {b0_ok}")
    if args.kind == "mixed":
        # the reciprocal cells must be fp64 cells under the mixed dtype plan (U above is 2^-53)
        cp = M.cell_plan(spec)
        bad = [u.name for u in pwl + [sink] if cp.get(u.name) != "fp64"]
        assert not bad, ("reciprocal cells not fp64 in the plan", bad[:5])
        msg = f"{args.kind} build {spec.fingerprint()[:8]} (reciprocal cells fp64 in mixed.cell_plan): " + msg
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
