#!/usr/bin/env python3
"""identify.py — IDENTIFY(weights) -> version fingerprint, accommodation-free.

Mechanism (NO hash matching): three structural signatures computed from the
neutral-named tensors alone:

  S1 SHAPE CENSUS     multiset of tensor shapes (sorted tuples).
  S2 VALUE FAMILIES  global histogram of weight values clustered at 6
                     significant digits (the constructions' discrete value
                     families — ±SCALE=1e6, ±1, ±1e-6, k-normals, powers of
                     two, LUT result digits — cluster trivially and are highly
                     discriminative).
  S3 MOTIF COUNTS    counts of the recovered motif grammar (motifs.py) —
                     shared learned-structure fingerprint.

Score = 0.35*shape_jaccard + 0.45*value_cosine + 0.20*motif_cosine.
Identified if score >= 0.80 (and report the runner-up margin).  Otherwise
REJECT with nearest-match reporting.  SHA-256 of the blob is printed as a
sanity check only — never used for matching.

Diff mode: once a version is identified, the reference corpus blob is loaded
and every deviating tensor position listed (the identifier doubles as a DIFF
tool: 'base version X + N deviating weights').
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import wset

THRESHOLD = 0.80


# --------------------------------------------------------------------------- #
# signatures
# --------------------------------------------------------------------------- #
def sig_shapes(tensors: Dict[str, np.ndarray]) -> Counter:
    return Counter(tuple(int(x) for x in t.shape) for t in tensors.values())


def _family_key(v: float) -> Tuple:
    """Cluster a scalar at 6 significant digits: (sign, decade, mantissa-6)."""
    if v == 0.0:
        return (0, 0, 0)
    a = abs(v)
    e = int(np.floor(np.log10(a)))
    m = a / (10.0 ** e)
    m = round(m, 6)
    if m >= 10.0:            # rounding pushed to next decade
        m = 1.0
        e += 1
    return (1 if v > 0 else -1, e, m)


def sig_values(tensors: Dict[str, np.ndarray]) -> Counter:
    c: Counter = Counter()
    for t in tensors.values():
        v = t.reshape(-1)
        v = v[v != 0.0]
        for k in (_family_key(float(x)) for x in v.tolist()):
            c[k] += 1
    return c


def sig_motifs(tensors: Dict[str, np.ndarray]) -> Counter:
    from .motifs import motif_counts
    return motif_counts(tensors)


def sig_tensor_values(tensors: Dict[str, np.ndarray]) -> Counter:
    """Per-tensor value-family histogram (catches cross-tensor shuffling)."""
    c: Counter = Counter()
    for name in sorted(tensors.keys()):
        v = tensors[name].reshape(-1)
        v = v[v != 0.0]
        for k in (_family_key(float(x)) for x in v.tolist()):
            c[(name, k)] += 1
    return c


def fingerprint(tensors: Dict[str, np.ndarray]) -> dict:
    return {"shapes": sig_shapes(tensors),
            "values": sig_values(tensors),
            "tensor_values": sig_tensor_values(tensors),
            "motifs": sig_motifs(tensors)}


# --------------------------------------------------------------------------- #
# distances
# --------------------------------------------------------------------------- #
def _jaccard(a: Counter, b: Counter) -> float:
    if not a and not b:
        return 1.0
    inter = sum((a & b).values())
    union = sum((a | b).values())
    return inter / union if union else 1.0


def _cosine(a: Counter, b: Counter) -> float:
    if not a and not b:
        return 1.0
    keys = set(a) | set(b)
    na = np.sqrt(sum(x * x for x in a.values()))
    nb = np.sqrt(sum(x * x for x in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in keys)
    return dot / (na * nb)


def blob_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# the identifier
# --------------------------------------------------------------------------- #
class Identifier:
    def __init__(self, corpus_dir: str):
        self.corpus_dir = corpus_dir
        self.db: Dict[str, dict] = {}
        for fn in sorted(os.listdir(corpus_dir)):
            if not fn.endswith(".npz"):
                continue
            name = fn[:-4]
            tensors = wset.load_weight_set(os.path.join(corpus_dir, fn))
            self.db[name] = {"fp": fingerprint(tensors), "tensors": tensors}

    def score(self, fp: dict) -> List[Tuple[str, float]]:
        out = []
        for name, ref in self.db.items():
            s = (0.25 * _jaccard(fp["shapes"], ref["fp"]["shapes"])
                 + 0.30 * _cosine(fp["values"], ref["fp"]["values"])
                 + 0.25 * _cosine(fp["tensor_values"], ref["fp"]["tensor_values"])
                 + 0.20 * _cosine(fp["motifs"], ref["fp"]["motifs"]))
            out.append((name, s))
        return sorted(out, key=lambda x: -x[1])

    @staticmethod
    def _per_tensor_multiset_equal(a: Dict[str, np.ndarray],
                                   b: Dict[str, np.ndarray]) -> bool:
        """True iff every shared tensor holds the same multiset of values
        (position-independent).  Used by the shuffle corruption tier."""
        for k in sorted(set(a) & set(b)):
            ta = np.sort(a[k].reshape(-1))
            tb = np.sort(b[k].reshape(-1))
            if ta.shape != tb.shape or not np.array_equal(ta, tb):
                return False
        return True

    @staticmethod
    def _global_multiset_equal(a: Dict[str, np.ndarray],
                               b: Dict[str, np.ndarray]) -> bool:
        """True iff the UNION of all values is the same multiset (catches the
        cross-tensor shuffle, which moves values between tensors)."""
        va = np.sort(np.concatenate([t.reshape(-1) for t in a.values()])
                     ) if a else np.array([])
        vb = np.sort(np.concatenate([t.reshape(-1) for t in b.values()])
                     ) if b else np.array([])
        return va.shape == vb.shape and np.array_equal(va, vb)

    def identify_path(self, path: str, max_dev=20) -> dict:
        tensors = wset.load_weight_set(path)
        fp = fingerprint(tensors)
        ranked = self.score(fp)
        best, best_score = ranked[0]
        margin = best_score - (ranked[1][1] if len(ranked) > 1 else 0.0)
        result = {
            "file": path, "sha256": blob_hash(path),
            "n_tensors": len(tensors),
            "n_nnz": int(sum(np.count_nonzero(t) for t in tensors.values())),
            "identified_as": best if best_score >= THRESHOLD else None,
            "rejected": best_score < THRESHOLD,
            "score": round(best_score, 4), "margin": round(margin, 4),
            "ranking": [(n, round(s, 4)) for n, s in ranked[:5]],
        }
        # diff / corruption report against the identified reference
        if result["identified_as"]:
            devs = diff_tensor_sets(tensors, self.db[best]["tensors"])
            npos = count_deviating_positions(tensors, self.db[best]["tensors"])
            result["n_deviating"] = npos
            result["deviations"] = devs[:max_dev]
            # corruption tier: structurally the base version but too many
            # positions displaced (a shuffled / heavily-edited copy) -> report
            # as UNKNOWN-corrupted with the nearest match, not as the version.
            corrupt_limit = max(100, int(0.01 * result["n_nnz"]))
            # SHUFFLE tier (W-Dec soundness fix): a probe whose value
            # inventory (per-tensor multiset, or at least the GLOBAL
            # multiset) equals the reference's exactly, with ANY deviating
            # positions, is a position permutation of the reference — a
            # within-tensor shuffle, or the cross-tensor shuffle whose
            # displaced count slips under corrupt_limit when the inventory
            # is small and many values are equal.  A legitimate edit cannot
            # preserve the multiset exactly (a perturb changes values; an
            # edit adds/removes) — an unambiguous corrupted-copy signal at
            # ANY deviation count.
            multiset_equal = npos > 0 and (
                self._per_tensor_multiset_equal(tensors, self.db[best]["tensors"])
                or self._global_multiset_equal(tensors, self.db[best]["tensors"]))
            if npos > corrupt_limit or multiset_equal:
                result["identified_as"] = None
                result["rejected"] = True
                result["verdict"] = (
                    f"UNKNOWN (corrupted) — nearest match {best} (score "
                    f"{best_score:.3f}): same shape/value inventory but "
                    f"{npos} positions deviate"
                    + (" (value multiset preserved — shuffled?)" if multiset_equal
                       else " (shuffled or heavily edited?)"))
            else:
                result["verdict"] = (
                    f"base version {best}"
                    + (f" + {npos} deviating weights" if npos else
                       " (exact member of the corpus)"))
        else:
            result["n_deviating"] = None
            result["verdict"] = f"UNKNOWN — nearest match {best} (score {best_score:.3f} < {THRESHOLD})"
        return result


# --------------------------------------------------------------------------- #
# tensor-set diff (canonical: by tensor ORDER and flat position)
# --------------------------------------------------------------------------- #
def count_deviating_positions(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> int:
    """Exact count of differing nonzero positions between two aligned sets."""
    n = 0
    for k in sorted(set(a) & set(b)):
        ta, tb = a[k], b[k]
        if ta.shape != tb.shape:
            n += int(np.count_nonzero(ta)) + int(np.count_nonzero(tb))
            continue
        n += int((ta != tb).sum())
    return n


def diff_tensor_sets(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> List[dict]:
    """Position-wise diff of two neutral-named tensor sets.  Tensor names are
    the canonical t000.. order, so identical machines align exactly."""
    devs = []
    keys_a, keys_b = sorted(a.keys()), sorted(b.keys())
    if keys_a != keys_b:
        devs.append({"kind": "tensor-set",
                     "detail": f"tensor name sets differ: only-in-a="
                               f"{sorted(set(keys_a)-set(keys_b))[:5]} only-in-b="
                               f"{sorted(set(keys_b)-set(keys_a))[:5]}"})
    for k in sorted(set(keys_a) & set(keys_b)):
        ta, tb = a[k], b[k]
        if ta.shape != tb.shape:
            devs.append({"kind": "shape", "tensor": k,
                         "detail": f"{ta.shape} vs {tb.shape}"})
            continue
        d = ta != tb
        if not d.any():
            continue
        idx = np.argwhere(d)
        for row in idx[:10]:
            devs.append({"kind": "value", "tensor": k,
                         "index": [int(x) for x in row],
                         "got": float(ta[tuple(row)]),
                         "ref": float(tb[tuple(row)])})
        if len(idx) > 10:
            devs.append({"kind": "value", "tensor": k,
                         "detail": f"... {len(idx) - 10} more differing positions"})
    return devs
