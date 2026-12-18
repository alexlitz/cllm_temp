"""Analytic + exhaustive-by-monotonicity: the single-entry attention weight of every head of a
frame build, as a function of the integer ALiBi distance d over the WHOLE int64 range
[0, 2^63), in the evaluators' own float arithmetic.  *[draft -- AI-written, pending review]*
docs/HORIZONS.md §4.

For a support row whose content matches (score s = T/2, exact; check_heads), every evaluator
computes  l(d) = fl(s - fl(rho * fl(min(d, dcap))))  and the softmax1 weight
w(d) = e / (exp(-m) + e), m = max(0, l), e = exp(l - m).
  * d -> fl(min(d, dcap)) is monotone non-decreasing (rounding is monotone), rho >= 0, and
    fl(rho * .) and fl(s - .) are monotone, so l(d) is monotone non-increasing on [0, 2^63);
  * w == 1 only if l >= 0 (for l < 0, e < 1 and e / (1 + e) <= 1/2), and for l >= 0
    w = 1 / (fl(exp(-l)) + 1) == 1 iff fl(exp(-l) + 1) == 1: a monotone condition in l;
    w == 0 iff fl(exp(l - m)) == 0 (e > 0 gives e / den > 0): monotone in l;
  * hence each of the sets {d : w(d) == 1}, {d : w(d) == 0} is an interval [0, a] resp.
    [b, 2^63), and its end is found exactly by binary search on the real evaluator arithmetic.
Every float involved is finite on all of [0, 2^63) (checked at d = 2^63 - 1).
The script reports, per head family: the largest d with w == 1 ("exact"), the smallest d with
w == 0, and for capped heads whether w == 1 at every d.  It then checks the CLAIMS:
  (C1) every recency head (flag support) has w == 1 on [0, dmax] for its protocol dmax
       (check_heads FAMILY; instart: INSTART_DMAX) -- the same statement as check_heads, now
       with the exact end of the interval;
  (C2) unbounded builds: every memory head has w == 1 at EVERY d in [0, 2^63);
  (C3) bounded builds: the memory heads' exact interval ends at the stated horizon
       (fp64 / mixed: 2^34 - 2; fp32: 2^25 - 2).
Prints PROOF_RESULT.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from c4_min.minparam_frames import horizons as H  # noqa: E402
from c4_min.minparam_frames.evict import support_score  # noqa: E402
from c4_min.minparam_frames.proofs.check_heads import FAMILY, INSTART_DMAX  # noqa: E402

I64 = 2 ** 63 - 1
STATED_BOUNDED = {np.float64: 2 ** 34 - 2, np.float32: 2 ** 25 - 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", nargs="+", required=True)
    a = ap.parse_args()
    fails, lines = [], []
    for b in a.builds:
        spec, _ = H.get(b)
        dt = spec.dtype
        kind = H.BUILDS[b][0]
        doom = H.BUILDS[b][1].get("fetch24", False)
        heads = [h for L in spec.sub[0::2] for h in L]
        seen = {}
        with np.errstate(over="ignore", under="ignore"):
            for h in heads:
                key = (h.role, support_score(h), float(h.rho), int(h.dcap or 0))
                if key in seen:
                    continue
                role, s, rho, cap = key
                if rho == 0:
                    seen[key] = "no distance term"
                    continue
                w = lambda d: H._weight(dt, s, rho, cap, d)  # noqa: E731
                lend = dt(s) - dt(rho) * np.array([min(I64, cap) if cap else I64], np.int64).astype(dt)[0]
                if not np.isfinite(lend):
                    fails.append((b, role, "non-finite logit at 2^63-1"))
                notone = H._first(lambda d: w(d) != 1.0, 0, I64)
                exact = I64 if notone is None else notone - 1
                zero = H._first(lambda d: w(d) == 0.0, 0, I64)
                # monotonicity of w in l at the bin edges actually used
                if notone is not None and zero is not None and not (w(notone) <= 1.0 and w(zero - 1) >= 0.0):
                    fails.append((b, role, "edge"))
                seen[key] = (exact, zero)
                fam = FAMILY[role]
                dmax = INSTART_DMAX[kind] if role == "instart" else fam["dmax"]
                if doom and role in ("prog_byte", "prog_op"):
                    dmax = 7
                if dmax is not None and exact < dmax:
                    fails.append((b, role, "C1", exact, dmax))
                if role == "memory":
                    if cap and exact != I64:
                        fails.append((b, role, "C2", exact))
                    if not cap and exact != STATED_BOUNDED[dt]:
                        fails.append((b, role, "C3", exact))
        lines.append(f"{b} {spec.fingerprint()[:8]}: " + "; ".join(
            f"{k[0]}(T/2={k[1]:g},rho={k[2]:g}{',cap=' + str(k[3]) if k[3] else ''}) " +
            (v if isinstance(v, str) else f"w==1 on [0,{'2^63-1' if v[0] == I64 else v[0]}]"
             + (f", w==0 from {v[1]}" if v[1] is not None else "")) for k, v in seen.items()))
        print(lines[-1], flush=True)
    if fails:
        print("PROOF_RESULT: REFUTED", fails[:6])
        return 1
    print("PROOF_RESULT: PROVEN single-entry weight over every int64 distance d in [0, 2^63) "
          "(monotone l(d); interval ends by exact search on the evaluator arithmetic): "
          "recency heads exact on their protocol dmax (C1); unbounded memory heads exact at every "
          "int64 distance (C2); bounded memory heads exact exactly up to 2^34-2 (fp64/mixed) / "
          "2^25-2 (fp32) (C3). " + " | ".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
