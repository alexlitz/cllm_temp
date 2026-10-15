#!/usr/bin/env python3
"""verdict.py — the VERDICT TABLE runner: version/corruption x
{identified-as, structure-recovered %, bit-identical-regeneration, program-decompile}.
Every row is a real run.  Writes verdict.json + prints the table.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict

import numpy as np

from . import corruptions, motifs, recover, wset
from .identify import Identifier

VERSIONS = ["fp64_whole", "fp32_limb", "fp32_limb_lut",
            "fits_full", "fits_mul_direct", "fits_escape"]


def _row(ident: Identifier, path: str, kind: str) -> dict:
    t0 = time.time()
    tensors = wset.load_weight_set(path)
    r = ident.identify_path(path)
    listing = recover.recover(tensors, name=os.path.basename(path)[:-4])
    regen = recover.verify_regeneration(listing, tensors)
    s = listing["summary"]
    return {
        "probe": kind,
        "file": os.path.basename(path),
        "identified_as": r["identified_as"],
        "score": r["score"],
        "margin": r["margin"],
        "verdict": r["verdict"],
        "n_deviating": r["n_deviating"],
        "structure_recovered_pct": s["coverage_pct"],
        "raw_residue_nnz": s["nnz_by_motif"].get("RAW", 0),
        "coef_sets_in_learned_dict":
            f"{s['coef_sets_in_learned_dict']}/{s['coef_sets']}",
        "regen_bit_identical": regen["bit_identical"],
        "secs": round(time.time() - t0, 1),
    }


def run_verdict(corpus_dir: str = "/dev/shm/unidecomp_corpus",
                out_dir: str = "/dev/shm/unidecomp_probes",
                with_program_demos: bool = True) -> list:
    os.makedirs(out_dir, exist_ok=True)
    ident = Identifier(corpus_dir)
    rows = []

    # 1. the six base versions (exact members)
    for v in VERSIONS:
        p = os.path.join(corpus_dir, f"{v}.npz")
        if os.path.exists(p):
            rows.append(_row(ident, p, "base"))

    # 2. perturbed copies (1 and 10 weights, +-eps)
    for v in ["fp64_whole", "fits_full"]:
        src = os.path.join(corpus_dir, f"{v}.npz")
        for n in (1, 10):
            p = corruptions.perturb(src, out_dir, n, 1e-6, seed=100 + n)
            rows.append(_row(ident, p, f"perturb{n}"))

    # 3. structural corruption: delete a block (zero a whole tensor)
    for v in ["fp64_whole", "fits_full"]:
        src = os.path.join(corpus_dir, f"{v}.npz")
        p = corruptions.delete_block(src, out_dir, seed=7)
        rows.append(_row(ident, p, "delblock"))

    # 4. unknowns: random sparse + shuffled
    for v in ["fits_full", "fp64_whole"]:
        src = os.path.join(corpus_dir, f"{v}.npz")
        rows.append(_row(ident, corruptions.random_sparse_like(src, out_dir, 5),
                         "random"))
        rows.append(_row(ident, corruptions.shuffle(src, out_dir, 6), "shuffled"))

    # 5. motif-mining robustness sweep: how big an eps breaks nothing / how
    #    many perturbed weights stay graceful (already rows above); plus a
    #    coverage-vs-perturbation probe on the grammar itself:
    sweep = []
    src = os.path.join(corpus_dir, "fp64_whole.npz")
    for n in (1, 5, 10, 20, 50):
        p = corruptions.perturb(src, out_dir, n, 1e-6, seed=200 + n)
        t = wset.load_weight_set(p)
        cov = motifs.coverage(t)
        sweep.append({"n_perturbed": n, "coverage_pct": round(cov["pct"], 2),
                      "raw_units": cov["per_motif_nnz"].get("RAW", 0)})

    out = {"rows": rows, "perturbation_sweep": sweep}
    if with_program_demos:
        from . import program
        demos = {}
        try:
            r = program.demo_fp64()
            demos["fp64_whole"] = {k: v for k, v in r.items()
                                   if k != "decompiled_c"}
            with open(os.path.join(out_dir, "fp64_whole_decompiled.c"), "w") as f:
                f.write(r["decompiled_c"])
        except Exception as e:  # noqa: BLE001
            demos["fp64_whole"] = {"error": repr(e)}
        try:
            r = program.demo_fits()
            demos["fits_0p5b"] = {k: v for k, v in r.items()
                                  if k != "decompiled_c"}
            with open(os.path.join(out_dir, "fits_decompiled.c"), "w") as f:
                f.write(r["decompiled_c"])
        except Exception as e:  # noqa: BLE001
            demos["fits_0p5b"] = {"error": repr(e)}
        out["program_demos"] = demos

    path = os.path.join(out_dir, "verdict.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=str)

    # print the table
    cols = ["probe", "file", "identified_as", "score", "structure_recovered_pct",
            "regen_bit_identical", "n_deviating"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r[c]) for c in cols))
    print("\nperturbation sweep (grammar robustness, fp64_whole):")
    for s in sweep:
        print(" ", s)
    if with_program_demos:
        print("\nprogram demos:", json.dumps(out.get("program_demos", {}),
                                            default=str)[:800])
    print(f"\nfull verdict -> {path}")
    return rows


if __name__ == "__main__":
    run_verdict()
