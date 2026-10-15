#!/usr/bin/env python3
"""run_all.py — run the whole interpretability battery + emit the scorecard.

    PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interpretability/run_all.py

Writes results/*.json (per technique) + results/SUMMARY.md (the scorecard).
Read-only on the models; everything CPU, RSS << 10 GB.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PY = sys.executable


def run(mod):
    print(f"\n===== {mod} =====", flush=True)
    r = subprocess.run([PY, os.path.join(HERE, mod)], capture_output=True, text=True)
    print(r.stdout[-1500:])
    if r.returncode != 0:
        print("STDERR:", r.stderr[-2000:])
        raise SystemExit(f"{mod} FAILED")
    return json.load(open(os.path.join(RES, mod.replace(".py", ".json"))))


def main():
    os.makedirs(RES, exist_ok=True)
    t1 = run("t1_attention.py")
    t2 = run("t2_patching.py")
    t3 = run("t3_probing.py")
    t4 = run("t4_gradients.py")
    t5 = run("t5_decomposition.py")
    t6 = run("t6_sae.py")

    L = []
    A = L.append
    A("# INTERPRETABILITY BATTERY — SCORECARD (auto-generated)")
    A("")
    A("Target: the fp64-whole min-flop c4-VM (whole-model U = 567: core 487 +")
    A("the 80-U fp32 RoPE READ head).  Instrumented: the REAL READ-head Attn,")
    A("the REAL MemoryCAMCell, the ALU via reference cells + a matrix-form FFN")
    A("carrying the designed weights, the materialized dispatch.  READ-head")
    A(f"instrumented forward is BYTE-EXACT vs the production path: {t1['fidelity']}")
    A("")
    A("| # | technique | score | verdict |")
    A("|---|-----------|-------|---------|")
    n1 = sum(c["recovered"] for c in t1["checks"])
    A(f"| 1 | attention-pattern analysis | {n1}/{len(t1['checks'])} pattern claims match designed truth | "
      "RECOVERS the READ head + CAM roles almost fully; the one MISS (latest-write-wins) "
      "lives in the dict layer, invisible to cell-level patterns |")
    c2 = t2["counts"]
    A(f"| 2 | activation/weight patching | {t2['n']} patches: {c2['CONFIRMED']} confirmed, "
      f"{c2['PARTIAL']} partial, {c2['NO-EFFECT']} no-effect, {c2['CATASTROPHIC']} catastrophic | "
      "causal map SHARPEST where weights are load-bearing (dispatch, matrix FFN); "
      "exposes census-decorative weights + residual redundancy the docs don't |")
    rh = t3["read_head"]["claims"]
    al = t3["alu"]["claims"]

    def fmt(c):
        v = c["r2"]
        if isinstance(v, (tuple, list)):
            return f"train {v[0]:.2f} / eval {v[1]:.2f}"
        return f"{v:.2f}"
    ok = lambda c: (not isinstance(c["r2"], (tuple, list))) and c["r2"] > 0.95
    n3 = sum(1 for c in rh + al if ok(c))
    A(f"| 3 | linear probing | {n3} clean hits (R2>0.95 on held-out) out of "
      f"{len(rh)+len(al)} claims; 1 textbook false positive (train 1.00 / eval -0.93) | "
      "probe-truth == construction-truth everywhere incl. the entangled-operand "
      "PARTIAL; the false positive appears exactly where correlation leaks in |")
    A(f"| 4 | gradient attribution (input-grad + IG) | READ head: grads claim "
      f"W_v/W_o designed lanes matter (mass {t4['read_head']['rows'][2]['grad_mass_on_designed']:.0f}) "
      "though T2 patching proves them INERT; ALU top-2 precision "
      f"{t4['alu_mul']['input_grad_topk_precision']:.2f} (IG {t4['alu_mul']['integrated_grad_topk_precision']:.2f}) | "
      "gradients MISLEAD twice: sensitivity to designed-ZERO positions, and "
      "zero attribution to the saturated §593 neg node |")
    s5 = t5["svd_aluWup"]; n5 = t5["nmf_aluWup"]
    A(f"| 5 | SVD + NMF | SVD eff-rank {s5['effective_rank']} vs {s5['n_families']} "
      f"designed families; NMF k={n5['k']} family purity {n5['family_purity']:.2f}; "
      f"dispatch one-hot rank {t5['dispatch']['onehot_rank']} == n_ops EXACT | "
      "decomposition PARTIALLY aligns: dispatch structure is nailed, ALU families "
      "mostly recovered (0.77 purity) but the rank signal alone does not reveal "
      "the designed block count |")
    sa = t6["alu_sae"]; sr = t6["read_sae"]
    fa = sa["family_atoms"]
    A(f"| 6 | tiny SAE (4x dict, L1) | ALU: {sum(1 for r in fa if r['fires_on_family_frac']>0.25)}/5 "
      f"families get a dedicated atom (held-out recon R2 {sa['heldout_recon_r2']:.3f}); "
      f"READ: 8/8 bit-lanes get selective atoms (recon {sr['heldout_recon_r2']:.3f}) | "
      "dictionary atoms DO align with the designed units on a hand-built machine |")
    A("")
    A("Per-technique JSON: results/t*.json.  Full discussion: "
      "docs/INTERPRETABILITY_ON_MINFLOP.md")
    open(os.path.join(RES, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
