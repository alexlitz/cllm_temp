#!/usr/bin/env python3
"""motifs.py — the MOTIF GRAMMAR, learned from ONE exemplar (fp64-whole) and
applied UNCHANGED to every other version.  This is the accommodation-free test.

How the grammar was learned (docs/UNIVERSAL_DECOMPILER.md §grammar):
the fp64-whole exemplar's tensors decompose into a handful of tiny value
multisets — {+S,-S}, {S,1/S}, {+S,+S,-S,1,1/S}, {1×k}, powers-of-two ladders,
{1,-1}/{1,1,-2} coefficient pairs, {2^52}.  These were canonicalized into
CLASS-multiset patterns (value classes, not literal values) so the SAME
patterns match the other machines' own scale families (fits' S≈2e11, its
{60,-30} gate rows, its 1/30 sloped reals, the LUT digits).

Value classes (per-blob context, no symbols):
  S        |v| >= 1e4                       (the machine's SCALE family)
  Sinv     0 < |v| <= 1e-4                  (the inverse-scale family)
  unit     |v| == 1
  pow2     an exact power of two (integer)
  digit    a small integer 2..256
  normal   any other real                   (k-normal / sloped construction)

A UNIT is one addressable motif site: a ROW of a >=2-D tensor, or the whole
tensor otherwise.  Grammar (priority order):

  DIRECT_PRODUCT_SIX   {S:2..3, Sinv:0..1, unit:1}      the §593 six-weight unit
  SWIGLU_GATE_PAIR     {+a:1, -a:1} same magnitude a, |a|>3   §593 gate pair
  SCALE_FOLD           {+a:1, ±1/a:1}                   §593 scale fold
  ONEHOT_LADDER        {unit:k}, k>=2                   §591 one-hot / place
  BITWISE_COEF         {unit:1, digit(-1|-2):1} or {unit:2, -2:1}
  PLACE_LADDER         all pow2, >=1 entries            §591/§597 place value
  MAGIC_FLOOR          {pow2 >= 2^40}                   §555 magic floor
  GATE_NORMAL          single |normal|>3                the gate/bias scale
  DIGIT_ANCHOR         single digit                     decode anchors
  RAW                  anything else (unrecovered; still listed verbatim)
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

MOTIF_ORDER = ["DIRECT_PRODUCT_SIX", "SWIGLU_GATE_PAIR", "SCALE_FOLD",
               "ONEHOT_LADDER", "SCALED_ONES", "BITWISE_COEF", "PLACE_LADDER",
               "MAGIC_FLOOR", "GATE_NORMAL", "DIGIT_ANCHOR", "COEF_SET",
               "RAW"]

# --------------------------------------------------------------------------- #
# COEF_SET: a unit whose values share ONE common scale and whose normalized
# coefficients are all small rationals k/d (k<=4, d<=32) or 0/+-1/+-2.
# This is the ONE grammar generalization made after seeing only the fp64
# exemplar: its own units ({1,-1}, {1,1,-2}, {+S,-S}, {+S,+S,-S}) are all
# common-scale rational coefficient sets; the generalization just widens the
# denominator range from the exemplar's {1,2} to {1..32}.  The exemplar's
# observed coefficient signatures form the LEARNED DICTIONARY; COEF_SET hits
# outside it are reported separately (transfer honesty).
# --------------------------------------------------------------------------- #
def _coef_key(values):
    a = np.abs(np.asarray(values, dtype=np.float64))
    mx = a.max()
    if mx == 0:
        return None
    coeffs = np.asarray(values, dtype=np.float64) / mx
    # canonical (sorted) key: the coefficient MULTISET is the observed
    # signature — an order-dependent key would misreport a permuted-but-
    # identical set (e.g. (1,-1) vs (-1,1)) as outside the learned dict
    return tuple(sorted(np.round(coeffs, 4).tolist()))


def _coef_set_ok(values):
    key = _coef_key(values)
    if key is None:
        return False, None
    for c in key:
        ok = False
        for d in range(1, 33):
            for k in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
                if abs(c - k / d) < 5e-4:
                    ok = True
                    break
            if ok:
                break
        if not ok:
            return False, None
    return True, key


def learned_dictionary():
    """Coefficient signatures observed in the fp64-whole exemplar (hardcoded
    from the exemplar run; NOT recomputed from the blob under test)."""
    return {(-1.0, 1.0), (-2.0, 1.0, 1.0), (-2.0, 1.0), (-1.0, 1.0, 1.0),
            (1.0,), (-1.0,), (0.5, 1.0)}


def value_class(v: float) -> str:
    a = abs(v)
    if a == 1.0:
        return "unit"
    if a >= 1e4:
        # exact power of two and huge -> MAGIC/PLACE class handled by motif
        return "S"
    if a <= 1e-4 and a > 0:
        return "Sinv"
    if float(v).is_integer():
        iv = int(v)
        if iv != 0 and (iv & (iv - 1)) == 0:
            return "pow2"
        if 2 <= a <= 256:
            return "digit"
        if a > 256:
            return "S"
        return "normal"
    return "normal"


def _is_pow2_int(v: float) -> bool:
    return float(v).is_integer() and int(v) != 0 and (int(v) & (int(v) - 1)) == 0


def classify_unit(values: List[float]) -> Tuple[str, Optional[dict]]:
    """Match a unit's nonzero values against the grammar.  Returns
    (motif, info-dict) with info=None for RAW."""
    if not values:
        return "EMPTY", {}
    vs = sorted(values, key=abs)
    classes = Counter(value_class(v) for v in values)

    # MAGIC_FLOOR: one huge power of two
    if len(values) == 1 and _is_pow2_int(values[0]) and abs(values[0]) >= 2 ** 40:
        return "MAGIC_FLOOR", {"const": values[0]}

    # ONEHOT_LADDER: all +1
    if classes["unit"] == len(values) and all(v == 1.0 for v in values) and len(values) >= 2:
        return "ONEHOT_LADDER", {"k": len(values)}

    # SCALED_ONES: all values identical (a scaled one-hot/identity row)
    if len(values) >= 2 and max(values) == min(values):
        return "SCALED_ONES", {"v": values[0], "k": len(values)}

    # SWIGLU_GATE_PAIR: {+a, -a}, a > 3
    if len(values) == 2 and abs(abs(values[0]) - abs(values[1])) < 1e-9 * max(abs(values[0]), 1) \
            and values[0] == -values[1] and abs(values[0]) > 3.0:
        return "SWIGLU_GATE_PAIR", {"S": abs(values[0])}

    # SCALE_FOLD: {a, 1/a}
    if len(values) == 2:
        a, b = abs(values[0]), abs(values[1])
        hi, lo = max(a, b), min(a, b)
        if hi > 3.0 and lo > 0 and abs(hi * lo - 1.0) < 1e-6 * hi:
            return "SCALE_FOLD", {"S": hi}

    # DIRECT_PRODUCT_SIX (§593): {+S,+S(,-S), 1, (1/S)}
    nS = classes["S"]
    if 2 <= nS <= 3 and classes.get("unit", 0) == 1 and len(values) <= 6 \
            and classes.get("Sinv", 0) <= 1 and classes.get("pow2", 0) == 0:
        return "DIRECT_PRODUCT_SIX", {"S": max(abs(v) for v in values)}

    # BITWISE_COEF: {1,-1} / {1,1,-2} / {1,-2}
    svals = sorted(values)
    if svals in ([-1.0, 1.0], [-2.0, 1.0], [-2.0, 1.0, 1.0]):
        return "BITWISE_COEF", {"coeffs": svals}

    # PLACE_LADDER: every value an exact power of two
    if all(_is_pow2_int(v) for v in values):
        return "PLACE_LADDER", {"pows": sorted(values)}

    # GATE_NORMAL: single large-magnitude normal
    if len(values) == 1 and value_class(values[0]) in ("S", "normal") \
            and abs(values[0]) > 3.0:
        return "GATE_NORMAL", {"v": values[0]}

    # DIGIT_ANCHOR: single digit
    if len(values) == 1 and value_class(values[0]) == "digit":
        return "DIGIT_ANCHOR", {"v": values[0]}

    # COEF_SET: common-scale rational coefficient set (the generalization)
    ok, key = _coef_set_ok(values)
    if ok:
        in_dict = key in learned_dictionary()
        return "COEF_SET", {"coefs": list(key), "S": float(np.abs(values).max()),
                            "in_learned_dict": in_dict}

    return "RAW", None


# --------------------------------------------------------------------------- #
# units: rows of >=2-D tensors, whole tensors otherwise
# --------------------------------------------------------------------------- #
def iter_units(tensors: Dict[str, np.ndarray]):
    for name in sorted(tensors.keys()):
        t = tensors[name]
        if t.ndim >= 2 and t.shape[0] > 1:
            for r in range(t.shape[0]):
                row = t[r]
                yield (name, r, row)
        else:
            yield (name, None, t)


def motif_counts(tensors: Dict[str, np.ndarray]) -> Counter:
    c: Counter = Counter()
    for _, _, unit in iter_units(tensors):
        vals = unit.reshape(-1)
        vals = [float(x) for x in vals[vals != 0.0].tolist()]
        m, _ = classify_unit(vals)
        c[m] += 1
    return c


def coverage(tensors: Dict[str, np.ndarray]) -> dict:
    """nnz coverage of the grammar: what fraction of nonzero weights sit in
    units the one-exemplar grammar recognized."""
    tot = 0
    cov = 0
    per = Counter()
    for _, _, unit in iter_units(tensors):
        vals = unit.reshape(-1)
        vals = [float(x) for x in vals[vals != 0.0].tolist()]
        tot += len(vals)
        m, _ = classify_unit(vals)
        per[m] += len(vals)
        if m not in ("RAW",):
            cov += len(vals)
    return {"nnz": tot, "covered": cov,
            "pct": (100.0 * cov / tot if tot else 100.0),
            "per_motif_nnz": dict(per)}
