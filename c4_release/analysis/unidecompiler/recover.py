#!/usr/bin/env python3
"""recover.py — RECOVER(weights) -> neutral DSL listing, symbols-free, and the
bit-identical REGENERATION check (the decompiler's built-in correctness proof).

Pipeline: nonzero enumeration -> value-cluster assignment (the machine's own
discrete value families) -> unit motif assignment (the one-exemplar grammar,
motifs.py) -> DSL listing.  The DSL is emitted in two forms:

  out/<name>.dsl    human-readable neutral listing
  out/<name>.json   machine listing: every tensor, every unit, every nonzero
                    (tensor, unit-index, column, exact value, cluster label,
                    motif).  This is COMPLETE by construction, so
                    regenerate() rebuilds the weight set bit-identically;
                    the honest structure-recovery metric is the motif
                    COVERAGE (what fraction of units the grammar recognized)
                    plus the in-learned-dictionary transfer split.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from typing import Dict, List

import numpy as np

from . import motifs, wset


def value_clusters(tensors: Dict[str, np.ndarray], min_count=1) -> dict:
    """The machine's discrete value families: exact-value -> cluster id."""
    c: Counter = Counter()
    for t in tensors.values():
        v = t.reshape(-1)
        v = v[v != 0.0]
        c.update(v.tolist())
    clusters = {}
    for i, (val, n) in enumerate(sorted(c.items())):
        clusters[val] = f"c{i:04d}"
    return clusters


def recover(tensors: Dict[str, np.ndarray], name: str = "wset") -> dict:
    clusters = value_clusters(tensors)
    listing = {"name": name, "n_tensors": len(tensors), "tensors": []}
    cov = Counter()
    per_motif_nnz = Counter()
    total_nnz = 0
    covered_nnz = 0
    coef_in_dict = 0
    coef_total = 0
    for tname in sorted(tensors.keys()):
        t = tensors[tname]
        tl = {"tensor": tname, "shape": list(t.shape), "units": []}
        for uname, uidx, unit in motifs.iter_units({tname: t}):
            vals = unit.reshape(-1)
            nzpos = np.flatnonzero(vals != 0.0)
            uvals = [float(vals[i]) for i in nzpos.tolist()]
            m, info = motifs.classify_unit(uvals)
            ul = {"unit": uidx, "motif": m,
                  "entries": [{"col": int(i), "value": float(vals[i]),
                               "cluster": clusters[float(vals[i])]}
                              for i in nzpos.tolist()]}
            if info:
                ul["info"] = {k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in info.items()}
                if m == "COEF_SET":
                    coef_total += 1
                    if info.get("in_learned_dict"):
                        coef_in_dict += 1
            tl["units"].append(ul)
            cov[m] += 1
            per_motif_nnz[m] += len(uvals)
            total_nnz += len(uvals)
            if m not in ("RAW",):
                covered_nnz += len(uvals)
        listing["tensors"].append(tl)
    listing["summary"] = {
        "nnz": total_nnz,
        "nnz_covered": covered_nnz,
        "coverage_pct": round(100.0 * covered_nnz / total_nnz, 3) if total_nnz else 100.0,
        "units_by_motif": dict(cov),
        "nnz_by_motif": dict(per_motif_nnz),
        "n_value_clusters": len(clusters),
        "coef_sets": coef_total,
        "coef_sets_in_learned_dict": coef_in_dict,
    }
    return listing


def write_dsl(listing: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    jpath = os.path.join(out_dir, f"{listing['name']}.json")
    with open(jpath, "w") as f:
        json.dump(listing, f)
    tpath = os.path.join(out_dir, f"{listing['name']}.dsl")
    s = listing["summary"]
    with open(tpath, "w") as f:
        f.write(f"# neutral DSL listing: {listing['name']} "
                f"({listing['n_tensors']} tensors, {s['nnz']} nnz)\n")
        f.write(f"# motif coverage {s['coverage_pct']}%  value clusters "
                f"{s['n_value_clusters']}  coef-sets {s['coef_sets']} "
                f"({s['coef_sets_in_learned_dict']} in the fp64-learned dict)\n")
        f.write(f"# units by motif: {s['units_by_motif']}\n\n")
        for tl in listing["tensors"]:
            f.write(f"tensor {tl['tensor']} {tuple(tl['shape'])}\n")
            for ul in tl["units"]:
                u = f"[{ul['unit']}]" if ul["unit"] is not None else ""
                head = f"  {u} {ul['motif']}"
                if "info" in ul:
                    head += f" {ul['info']}"
                f.write(head + "\n")
                for e in ul["entries"]:
                    f.write(f"    @{e['col']:>6}  {e['value']!r:>26}  {e['cluster']}\n")
            f.write("\n")
    return tpath


def regenerate(listing: dict) -> Dict[str, np.ndarray]:
    """Rebuild the weight set from the JSON listing, bit-identically."""
    out: Dict[str, np.ndarray] = {}
    for tl in listing["tensors"]:
        t = np.zeros(tuple(tl["shape"]), dtype=np.float64)
        for ul in tl["units"]:
            if ul["unit"] is None:
                flat = t.reshape(-1)
                for e in ul["entries"]:
                    flat[e["col"]] = e["value"]
            else:
                row = t[ul["unit"]]
                for e in ul["entries"]:
                    row[e["col"]] = e["value"]
        out[tl["tensor"]] = t
    return out


def verify_regeneration(listing: dict, tensors: Dict[str, np.ndarray]) -> dict:
    regen = regenerate(listing)
    ok = set(regen.keys()) == set(tensors.keys())
    n_bad = 0
    max_ulp = 0
    for k in tensors:
        a, b = tensors[k], regen[k]
        if a.shape != b.shape or not np.array_equal(a, b):
            n_bad += 1
            d = np.abs(a.astype(np.int64) - b.astype(np.int64)).max() \
                if a.dtype == b.dtype else None
    return {"bit_identical": ok and n_bad == 0,
            "n_tensors_differing": n_bad}
