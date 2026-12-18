"""EXH/analytic: every attention head of the framed machine selects EXACTLY one row
(weight exactly 1.0, all other weights exactly 0.0) on its stated domain, so each
head's output is exactly the target row's value (or exactly 0 when nothing matches).

Reads every head's real constants from the built spec (T from the Q biases, rho).
For dtype float64/float32 let U = the smallest x with exp(-x) == 0.0 (measured).
softmax1 with max-subtraction: the target wins with weight 1/(exp(-m) + 1 + sum of
others); this is exactly 1.0 when exp(-m) == 0 and every other exp(l - m) == 0.

Per family (gap = minimum row distance between two rows that can both match):
  marker  latest marker; target distance <= 8; competing markers gap >= 1
  frame   previous-frame role rows; target <= 34; same role recurs every 35 rows
  prog    instruction-entry rows; target <= 6; recurs every 8 rows
  emit    latest step row; target <= 34; recurs every 35 rows
  halt    (MEM,8) row; target 1; recurs every 35 rows (frame family constants)
  fetch   exact match on the instruction index (unique keys; no ALiBi)
  cam     exact match on a 32-bit address; duplicates >= 35 rows apart; target
          distance up to the stated HORIZON
For content heads (fetch, cam) the logit of a non-matching row is <= -T/2: the score
-T*sum_j (q_j - a_j)^2 is computed exactly (all terms are integer multiples of T/2
with total magnitude < 2^22 * T/2, so every partial sum in any order is exact in
float32 and float64) and is <= -T for any mismatching byte.  This is checked
EXHAUSTIVELY per byte term over all 256 x 256 (q, a) pairs on the real weights.
Prints PROOF_RESULT.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from c4_min.minparam_frames.core import Head  # noqa: E402

FAMILY = dict(marker=dict(dmax=8, gap=1), gather_byte=dict(dmax=34, gap=35),
              gather_flag=dict(dmax=34, gap=35), prog_byte=dict(dmax=6, gap=8),
              prog_op=dict(dmax=6, gap=8), emit=dict(dmax=34, gap=35),
              fetch=dict(dmax=None, gap=None), memory=dict(dmax=None, gap=35),
              # I/O builds: input row -> last program-entry row (role (MIN,7)); entries recur
              # every 8 rows; dmax = the stated input-section limit
              instart=dict(dmax=None, gap=8))
INSTART_DMAX = dict(fp64=2 ** 23, fp32=2 ** 21, mixed=2 ** 23)  # mixed uses the fp64 head constants (HEADS64)


def underflow(dt):
    x = dt(1.0)
    while np.exp(-x) != 0:
        x = dt(x * 1.01)
    return float(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--io", default=None, choices=[None, "neural", "tool"])
    ap.add_argument("--unbounded", action="store_true",
                    help="the unbounded build (periodic position lane, capped memory distance)")
    ap.add_argument("--doom", action="store_true",
                    help="the Doom variant (FRAMES_DOOM.md): io=tool, signed, unbounded, fetch24 "
                         "(9-token entries: prog targets <= 7 rows, entries recur every 9 rows; "
                         "fetch matches 3 index bytes), ext_io")
    ap.add_argument("--in-wrap", action="store_true",
                    help="with --io --unbounded: the opt-in input-row index wrap (in_wrap=True)")
    args = ap.parse_args()
    if args.kind == "fp64":
        from c4_min.minparam_frames import fp64 as M
    elif args.kind == "mixed":
        from c4_min.minparam_frames import mixed as M
    else:
        from c4_min.minparam_frames import fp32 as M
    if args.doom:
        args.io = "tool"
        spec = M.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)
        for k in ("prog_byte", "prog_op"):
            FAMILY[k] = dict(dmax=7, gap=9)
        FAMILY["instart"] = dict(dmax=None, gap=9)
    else:
        spec = M.build(io=args.io, unbounded=args.unbounded, in_wrap=True if args.in_wrap else None)
        print("build", spec.fingerprint()[:8], "in_wrap" if args.in_wrap else "", flush=True)
    dt = spec.dtype
    U = underflow(dt)
    fails, rep = [], {}
    heads = [h for L in spec.sub[0::2] for h in L]
    for h in heads:
        fam = dict(FAMILY[h.role])
        if h.role == "instart":
            fam["dmax"] = INSTART_DMAX[args.kind]
        rho = dt(h.rho)
        if h.support == "flag":
            T = dt(h.q[0][1])
            assert dt(h.q[1][1]) == -T / 2 and h.k[1] == ([], 1.0) and h.k[0][1] == 0.0
        else:
            T = dt(h.q[-1][1])
        # (1) target vs sink: exp(-(T/2 - rho*d)) == 0 for all target distances
        if fam["dmax"] is not None:
            d = np.arange(fam["dmax"] + 1, dtype=np.float64)
            lt = (np.float64(T) / 2 - np.float64(rho) * d)
            if dt == np.float32:     # the hit logit is rounded to float32: worst case below
                lt = lt - 2 * np.spacing(np.float32(T / 2)).astype(np.float64)
            lt = lt.astype(dt)
            if not np.all(np.exp(-lt) == 0):
                fails.append((h.name, "sink", float(lt.min())))
            # (2) older matching rows trail by >= gap rows
            older = np.exp(-(rho * dt(fam["gap"])))
            if older != 0:
                fails.append((h.name, "older", float(rho * fam["gap"])))
        # (3) non-matching rows: logit <= -T/2 - rho*d  and m >= 0
        if np.exp(-T / 2) != 0:
            fails.append((h.name, "nonmatch", float(T / 2)))
        rep.setdefault(h.role, []).append((float(T), float(rho)))
    # content heads: per-term exactness + mismatch margin, exhaustively over byte pairs
    q = np.arange(256, dtype=np.int64)
    QQ, AA = np.meshgrid(q, q, indexing="ij")
    for h in heads:
        if h.support != "cam":
            continue
        T = dt(h.q[-1][1])
        n = len(h.cam_dims)
        # weights per byte term from the real Q/K reads
        for j in range(n):
            wq = dt(h.q[2 * j][0][0][1])           # 2T on q_j
            wsq = dt(h.q[2 * j + 1][1])            # -T on a_j^2 (bias)
            assert wq == 2 * T and wsq == -T, (h.name, wq, wsq)
        wqq = {l: dt(w) for l, w in h.q[2 * n][0]}
        bq = dt(h.q[2 * n][1])
        assert all(w == -T for w in wqq.values()) and bq == -T / 2, h.name
        # term(q,a) = 2T q a - T a^2 - T q^2 = -T (q - a)^2 : exact for all pairs
        term = (dt(2) * T) * QQ.astype(dt) * AA.astype(dt) + (-T) * (AA * AA).astype(dt) + \
               (-T) * (QQ * QQ).astype(dt)
        exact = -(T) * ((QQ - AA) ** 2).astype(dt)
        if not np.array_equal(term, exact):
            fails.append((h.name, "term inexact"))
        if np.max(np.abs((QQ - AA) ** 2)) * n * 2 >= 2 ** 22:
            fails.append((h.name, "partial-sum bound"))
        # mismatch on any byte -> score <= -T -> logit <= -T + T - T/2
        mism = (QQ != AA)
        if not np.all(exact[mism] <= -T):
            fails.append((h.name, "mismatch margin"))
    # memory horizon: largest target distance with exp(-(T/2 - rho d)) == 0
    cam = [h for h in heads if h.role == "memory"]
    T, rho = dt(cam[0].q[-1][1]), float(cam[0].rho)
    horizon = int((float(T) / 2 - U) / rho)
    if np.exp(-(T / 2 - dt(rho) * dt(horizon))) != 0:
        fails.append(("memory", "horizon"))
    # fp32: the hit logit T/2 - rho*d is rounded; the latest-wins margin must survive it
    ulp = float(np.spacing(T / 2))
    margin = rho * 35 - 2 * ulp
    if np.exp(dt(-margin)) != 0:
        fails.append(("memory", "rounded latest-wins margin", margin))
    if fails:
        print("PROOF_RESULT: REFUTED", fails[:5])
        return 1
    fams = {k: sorted(set(v)) for k, v in rep.items()}
    fetch = [h for h in heads if h.role == "fetch"]
    print(f"PROOF_RESULT: PROVEN {args.kind}{' io-' + args.io if args.io else ''}{' in_wrap build ' + spec.fingerprint()[:8] if args.in_wrap else ''}"
          f"{' Doom variant ' + spec.fingerprint()[:8] + ' (fetch head matches ' + str(len(fetch[0].cam_dims)) + ' index bytes)' if args.doom else ''}: all {len(heads)} heads select exactly one row "
          f"(weights exactly 1/0; underflow U={U:.1f}); families {fams}; content heads exact on all "
          f"256x256 byte-term pairs, mismatch logit <= -T/2; memory latest-wins horizon "
          f"{horizon} rows (~{horizon // 35} frames), rounded hit margin {margin:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
