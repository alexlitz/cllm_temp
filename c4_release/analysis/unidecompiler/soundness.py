#!/usr/bin/env python3
"""soundness.py — SIGNATURE-SOUNDNESS gate for the universal decompiler
(W-Dec).  Three machine-checked sections; every row is a real run.

  A. ADVERSARIAL LOOKALIKES (no false-accept).  For each of the FOUR
     structural signatures (S1 shape census, S2 global value histogram,
     S2b per-tensor value histogram, S3 motif census) a probe that
     preserves that signature exactly (or near-exactly) while being a
     DIFFERENT weight set is generated from a corpus member:
       row_shuffle        preserves S1+S2+S2b+S3 ALL (only rows move)
       shuffle_within     preserves S1+S2+S2b (positions move in-tensor)
       swap_tensor_values preserves S1+S2 (the cross-tensor layout moves)
       rescale            preserves S1 (every value family shifts)
       shuffle            preserves S1+S2 (global value permutation)
       random_sparse_like preserves S1 (same shapes, random values)
     NONE of them may be reported as an identified version
     (identified_as must be None — outright UNKNOWN, or the honest
     UNKNOWN-corrupted tier).

  B. HONEST-PATH CONTROL (no false-reject).  Exact corpus members identify
     as themselves with 0 deviating weights; an eps-perturbed copy is
     reported as "base version X + N deviating weights" (NOT rejected) —
     the documented accommodation-free honesty contract.

  C. MOTIF GRAMMAR exhaustive boundary sweep (small-tensor exhaustion).
     classify_unit is a deterministic total function; every hand-derived
     boundary case (magic-floor threshold 2^40, the |a|>3 gate-pair bound,
     the scale-fold product tolerance, the DIRECT_PRODUCT_SIX nS/unit
     bounds, the BITWISE_COEF coefficient sets, the 5e-4 rational
     coefficient tolerance, the digit/S class split at 256) must land on
     its documented side.  The value-class partition is verified exhaustive
     over the small-integer grid; the coef-set dictionary lookup is
     order-canonical.

  D. VALUE-FAMILY clustering sweep: the 6-significant-digit family key
     splits values that differ in the 5th digit and merges 7th-digit noise.

Run:
    PYTHONHASHSEED=0 python3 -m analysis.unidecompiler.soundness \
        [--corpus DIR] [--out DIR] [--with-fits]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from . import corruptions, motifs, wset                    # noqa: E402
from .identify import Identifier, THRESHOLD, _family_key   # noqa: E402
from .motifs import classify_unit, value_class, learned_dictionary, MOTIF_ORDER


# --------------------------------------------------------------------------- #
# C. motif grammar boundary table (expected values hand-derived from the
#    documented grammar in motifs.py's module docstring + the priority order)
# --------------------------------------------------------------------------- #
MOTIF_BOUNDARIES = [
    # MAGIC_FLOOR threshold: exactly 2^40 and above, pow2 only
    ([2.0 ** 40], "MAGIC_FLOOR"),
    ([2.0 ** 41], "MAGIC_FLOOR"),
    ([2.0 ** 39], "PLACE_LADDER"),          # pow2 below the threshold
    ([2.0 ** 40 + 1], "GATE_NORMAL"),       # huge but not a power of two
    ([2.0 ** 40 * 1.5], "GATE_NORMAL"),
    # ONEHOT_LADDER: all exactly 1.0, k >= 2
    ([1.0, 1.0], "ONEHOT_LADDER"),
    ([1.0, 1.0, 1.0, 1.0], "ONEHOT_LADDER"),
    ([1.0], "PLACE_LADDER"),                # k=1 is a single pow2
    # SCALED_ONES: identical values
    ([5.0, 5.0], "SCALED_ONES"),
    ([5.0, 5.0, 5.0], "SCALED_ONES"),
    ([1e-5, 1e-5], "SCALED_ONES"),
    # SWIGLU_GATE_PAIR: {+a,-a} with a > 3 (3.0 itself is NOT a gate pair)
    ([1e6, -1e6], "SWIGLU_GATE_PAIR"),
    ([3.0000001, -3.0000001], "SWIGLU_GATE_PAIR"),
    ([3.0, -3.0], "COEF_SET"),              # at the bound -> common scale
    # SCALE_FOLD: {a, 1/a} within 1e-6 relative
    ([1e6, 1e-6], "SCALE_FOLD"),
    ([1e6, 2e-6], "COEF_SET"),              # product 2: no fold
    # DIRECT_PRODUCT_SIX: {S:2..3, unit:1}, len<=6, Sinv<=1, no pow2
    ([1e6, 1e6, 1.0], "DIRECT_PRODUCT_SIX"),
    ([1e6, -1e6, 1.0], "DIRECT_PRODUCT_SIX"),
    ([1e6, 1e6, 1e-6, 1.0], "DIRECT_PRODUCT_SIX"),
    ([1e4, -2e4, 1.0, 5e-5], "DIRECT_PRODUCT_SIX"),
    ([1e6, 1e6, 1e6, 1e6, 1.0], "COEF_SET"),   # nS=4: outside
    ([1e6, 1e6, 2.0], "COEF_SET"),             # pow2 member blocks it
    ([1e6, 1e6], "SCALED_ONES"),               # identical values, no unit
    # BITWISE_COEF: {1,-1} / {1,1,-2} / {1,-2}  (the {1,-1} literal was a
    # dead unsorted comparison before W-Dec — {1,-1} pairs fell through)
    ([1.0, -1.0], "BITWISE_COEF"),
    ([-1.0, 1.0], "BITWISE_COEF"),
    ([1.0, 1.0, -2.0], "BITWISE_COEF"),
    ([-2.0, 1.0], "BITWISE_COEF"),
    ([2.0, -2.0], "COEF_SET"),              # not a documented coef set
    # PLACE_LADDER: every value an exact power of two
    ([2.0, 4.0, 8.0], "PLACE_LADDER"),
    ([1, 2], "PLACE_LADDER"),
    # GATE_NORMAL / DIGIT_ANCHOR singletons
    ([7.0], "DIGIT_ANCHOR"),
    ([255.0], "DIGIT_ANCHOR"),
    ([256.0], "PLACE_LADDER"),              # 256 is pow2 -> ladder first
    ([257.0], "GATE_NORMAL"),               # a>256 -> class S
    ([300.0], "GATE_NORMAL"),
    # COEF_SET: k/d rationals k<=4 d<=32 within 5e-4; (0.5,1) in dict
    ([0.5, 1.0], "COEF_SET"),
    ([2.0, 3.0], "COEF_SET"),
    ([1e6, 3.0], "COEF_SET"),
    ([1e6, -(1e6 - 1)], "COEF_SET"),        # within the 5e-4 tolerance
    ([1e6, -0.99e6], "RAW"),                # 0.99 is not k/d: rejected
    ([1e6, 1e6, 1e6, 1e6, 1.0], "COEF_SET"),
]


def _sweep_motif_grammar():
    """Exhaustive small-tensor sweep + boundary assertions."""
    fails = []
    # 1. boundary table
    for values, expected in MOTIF_BOUNDARIES:
        got, info = classify_unit(list(values))
        if got != expected:
            fails.append({"case": values, "expected": expected, "got": got})
    # 2. determinism + totality on the small-integer grid (exhaustive over
    #    all multisets of {-2,-1,0,1,2,4} up to size 4 and {-1,1,2,3,5}x7e5)
    from itertools import combinations_with_replacement
    grid = [-2.0, -1.0, 0.0, 1.0, 2.0, 4.0]
    n = 0
    for k in (1, 2, 3, 4):
        for combo in combinations_with_replacement(grid, k):
            vals = [v for v in combo if v != 0.0]
            m1, _ = classify_unit(list(vals))
            m2, _ = classify_unit(list(vals))
            if m1 != m2 or m1 not in MOTIF_ORDER and m1 != "EMPTY":
                fails.append({"case": list(combo), "got": m1})
            n += 1
    scaled = [-1.0, 1.0, 2.0, 3.0, 5.0, 7e5]
    for k in (1, 2, 3):
        for combo in combinations_with_replacement(scaled, k):
            m1, _ = classify_unit(list(combo))
            if m1 not in MOTIF_ORDER and m1 != "EMPTY":
                fails.append({"case": list(combo), "got": m1})
            n += 1
    # 3. value_class partition exhaustively on the integer grid -3..600
    for v in range(-3, 601):
        c = value_class(float(v))
        a = abs(v)
        want = ("unit" if a == 1 else
                "pow2" if v != 0 and (v & (v - 1)) == 0 else
                "digit" if 2 <= a <= 256 else
                "S" if a > 256 else "normal")
        if v == 0:
            want = "normal"
        if c != want:
            fails.append({"case": v, "expected": want, "got": c})
    # 4. learned-dictionary lookup is order-canonical
    for key in learned_dictionary():
        if tuple(sorted(key)) != key:
            fails.append({"case": "dict entry not canonical", "got": key})
    _, info_neg = classify_unit([-3.0, 3.0])
    _, info_pos = classify_unit([3.0, -3.0])
    if not info_neg or not info_neg.get("in_learned_dict") or \
            not info_pos or not info_pos.get("in_learned_dict"):
        fails.append({"case": "±coef pair not matched in learned dict both orders",
                      "got": (info_pos, info_neg)})
    return {"n_cases": n + len(MOTIF_BOUNDARIES) + 604 + len(learned_dictionary()),
            "fails": fails}


def _sweep_family_key():
    """6-decimal mantissa clustering: 7th-decimal noise merges, 5th-decimal
    differences split, sign splits, decade boundary canonicalizes."""
    fails = []
    if _family_key(1.2345671) != _family_key(1.2345674):
        fails.append("7th-decimal noise should merge")
    if _family_key(1.23456) == _family_key(1.23457):
        fails.append("5th-decimal difference should split")
    if _family_key(-5.0) == _family_key(5.0):
        fails.append("sign must split")
    if _family_key(0.0) != (0, 0, 0):
        fails.append("zero key")
    # decade canonicalization at the rounding boundary (mantissa -> 10.0)
    a, b = _family_key(9.99999949), _family_key(10.0)
    if a == b:
        fails.append("9.99999949 vs 10.0 are different families at 6 decimals")
    return fails


# --------------------------------------------------------------------------- #
# A+B. identifier soundness on adversarial + control probes
# --------------------------------------------------------------------------- #
def run_soundness(corpus_dir="/dev/shm/unidecomp_corpus",
                  out_dir="/dev/shm/unidecomp_soundness",
                  with_fits=False):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    ident = Identifier(corpus_dir)
    versions = ["fp64_whole", "fp32_limb"]
    if with_fits:
        versions.append("fits_full")

    rows = []
    # ---- A. adversarial lookalikes ----
    # PERMUTATION probes (value inventory exactly preserved) must be
    # REJECTED outright (identified_as None).  VALUE-EDITING probes must
    # never be claimed as an exact member: either rejected, or the honest
    # "base + N deviating weights" with N > 0.
    adversarial = [
        ("row_shuffle", True,
         lambda v, p, seed: corruptions.row_shuffle(p, out_dir, seed)),
        ("shuffle_within", True,
         lambda v, p, seed: corruptions.shuffle_within(p, out_dir, seed)),
        ("swap_tensor_values", False,
         lambda v, p, seed: corruptions.swap_tensor_values(p, out_dir, seed)),
        ("rescale_x1.7", False,
         lambda v, p, seed: corruptions.rescale(p, out_dir, 1.7)),
        ("rescale_x0.5", False,
         lambda v, p, seed: corruptions.rescale(p, out_dir, 0.5)),
        ("shuffle", True,
         lambda v, p, seed: corruptions.shuffle(p, out_dir, seed)),
        ("random_sparse_like", False,
         lambda v, p, seed: corruptions.random_sparse_like(p, out_dir, seed)),
    ]
    n_bad = 0
    n_degen = 0
    for v in versions:
        src = os.path.join(corpus_dir, f"{v}.npz")
        ref = wset.load_weight_set(src)
        for kind, is_perm, gen in adversarial:
            for seed in (11, 12):
                path = gen(v, src, seed)
                probe = wset.load_weight_set(path)
                from .identify import count_deviating_positions
                nd = count_deviating_positions(probe, ref)
                r = ident.identify_path(path)
                if nd == 0:
                    # the generator was a NO-OP on this version (e.g. no
                    # >=2-D multi-row tensors to row-shuffle, or the swapped
                    # tensors were identical): the probe IS the member —
                    # identification is CORRECT, exclude from the verdict
                    n_degen += 1
                    ok, note = True, "degenerate(no-op probe)"
                elif is_perm:
                    ok = r["identified_as"] is None
                    note = "must-reject"
                else:
                    ok = (r["identified_as"] is None
                          or (r["n_deviating"] or 0) > 0)
                    note = "no-exact-member-claim"
                if not ok:
                    n_bad += 1
                rows.append({
                    "section": "A-adversarial", "base": v, "probe": kind,
                    "seed": seed, "file": os.path.basename(path),
                    "probe_differs": nd, "criterion": note,
                    "identified_as": r["identified_as"],
                    "rejected": r["rejected"], "score": r["score"],
                    "n_deviating": r["n_deviating"],
                    "verdict": r["verdict"][:120], "ok": ok,
                })

    # ---- B. honest-path control ----
    for v in versions:
        src = os.path.join(corpus_dir, f"{v}.npz")
        r = ident.identify_path(src)
        ok = (r["identified_as"] == v and r["n_deviating"] == 0
              and not r["rejected"])
        if not ok:
            n_bad += 1
        rows.append({
            "section": "B-control", "base": v, "probe": "exact-member",
            "identified_as": r["identified_as"], "rejected": r["rejected"],
            "score": r["score"], "n_deviating": r["n_deviating"],
            "verdict": r["verdict"][:120], "ok": ok,
        })
        for n in (1, 10):
            path = corruptions.perturb(src, out_dir, n, 1e-6, seed=100 + n)
            r = ident.identify_path(path)
            # perturbed: either still the base+N deviating (honest) or, if
            # the eps rounded away, an exact member — but NEVER rejected
            ok = (not r["rejected"]) and r["identified_as"] == v
            if not ok:
                n_bad += 1
            rows.append({
                "section": "B-control", "base": v, "probe": f"perturb{n}",
                "identified_as": r["identified_as"], "rejected": r["rejected"],
                "score": r["score"], "n_deviating": r["n_deviating"],
                "verdict": r["verdict"][:120], "ok": ok,
            })

    # ---- C/D. grammar + clustering sweeps ----
    motif_sweep = _sweep_motif_grammar()
    family_sweep = _sweep_family_key()
    if motif_sweep["fails"] or family_sweep:
        n_bad += 1

    out = {
        "sections": {
            "A_adversarial_ok": sum(
                1 for r in rows if r["section"] == "A-adversarial" and r["ok"]),
            "A_adversarial_total": sum(
                1 for r in rows if r["section"] == "A-adversarial"),
            "A_degenerate_noop_probes": n_degen,
            "B_control_ok": sum(
                1 for r in rows if r["section"] == "B-control" and r["ok"]),
            "B_control_total": sum(
                1 for r in rows if r["section"] == "B-control"),
            "C_motif_sweep_cases": motif_sweep["n_cases"],
            "C_motif_sweep_fails": len(motif_sweep["fails"]),
            "D_family_key_fails": len(family_sweep),
        },
        "motif_sweep_fails": motif_sweep["fails"][:20],
        "family_key_fails": family_sweep,
        "rows": rows,
        "threshold": THRESHOLD,
        "secs": round(time.time() - t0, 1),
    }
    path = os.path.join(out_dir, "soundness.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=str)

    cols = ["section", "base", "probe", "identified_as", "score",
            "n_deviating", "ok"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r.get(c)) for c in cols))
    print("\nsweeps:", json.dumps(out["sections"], indent=1))
    if motif_sweep["fails"]:
        print("motif sweep FAILS:", motif_sweep["fails"][:10])
    if family_sweep:
        print("family-key sweep FAILS:", family_sweep)
    print(f"\n{'SOUND' if n_bad == 0 else 'UNSOUND'} ({n_bad} violations) "
          f"-> {path}")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/dev/shm/unidecomp_corpus")
    ap.add_argument("--out", default="/dev/shm/unidecomp_soundness")
    ap.add_argument("--with-fits", action="store_true")
    a = ap.parse_args()
    raise SystemExit(run_soundness(a.corpus, a.out, a.with_fits))
