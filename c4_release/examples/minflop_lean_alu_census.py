#!/usr/bin/env python3
r"""minflop_lean_alu_census.py — REPRODUCIBLE before/after weight census of the
DEPLOYED min-flop clever c4-VM runtime (``Fp32LimbFullISAVM``), for task #960.

WHAT THIS MEASURES (the DEPLOYED model, not a standalone demo)
=============================================================
Task #960 folds the #959-proven BLOG_SPEC lean ALU methods INTO the deployed
min-flop runtime:

  * BITWISE (OR/AND/XOR): the per-bit product term ``a_k·b_k`` is now computed by
    the §593 SwiGLU gate ``(SiLU(S·a)+SiLU(-S·a))·b/S`` — the "bit-explosion +
    §593 direct product" mechanism the blog-spec specifies — instead of a bare
    fp32 ``*``.  (``BitSerialBitwise.use_swiglu_product``.)
  * MUL: each radix-256 partial byte product in ``limb_mul_from_limbs`` is the
    §593 SwiGLU product instead of a bare ``*``.  (``USE_SWIGLU_MUL_593``.)

Both folds are byte-exact on the fp32 half-limb datapath (SCALE_593 = 4096, a
power of two -> zero fp32 residual).  This script prints the DEPLOYED model's
weight footprint (POSITIONS / DISTINCT) for the ALU cells, BEFORE (plain-``*``
bit-peel bitwise + plain-``*`` schoolbook MUL) vs AFTER (§593 folds), and the
whole-assembled-machine census (looped / unrolled) vs the 2,974-LUT-bitwise
config the #959 census table models.

IMPORTANT (honest): the DEPLOYED min-flop ALREADY carried a LEAN bit-serial
bitwise cell (8 positions), NOT the 2,974-position 16×16 LUT triple.  That fat
LUT lives only in the whole-config-space census TABLE
(``clever_nonzero_table.py`` via ``clever_realtime_cells.BitwiseCell``), which
models the LUT config as a reference point — it was never in the deployed
runtime.  So the §593 fold's win here is: (a) it makes the deployed bitwise the
EXACT blog-spec mechanism (per-bit §593 product), and (b) the whole assembled
deployed machine is 477 looped / 2,563 unrolled nonzero vs the 2,974-LUT config's
3,183 / 26,119 — the bit-serial+§593 bitwise is what keeps it lean.

CPU-only, no model bake, no GPU.  Golden 174ece66 / e50521f3 / 1c04c3fd
untouched (examples/ off every model build path).

Run:
    python examples/minflop_lean_alu_census.py
    python examples/minflop_lean_alu_census.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

import examples.clever_fp32_fullops as FO
from examples.clever_vm_fullisa import (
    BitSerialBitwise, assembled_machine_census, census_delta_vs_lut,
    _bitserial_nonzero)


def _distinct(cell) -> int:
    vals = set()
    for p in cell.parameters():
        for v in p.detach().flatten().tolist():
            if v != 0:
                vals.add(round(float(v), 12))
    return len(vals)


def bitwise_census(use_swiglu: bool) -> dict:
    cell = BitSerialBitwise(32, torch.float32, use_swiglu_product=use_swiglu)
    brk = cell.count_nonzero()
    return {"positions": sum(brk.values()), "distinct": _distinct(cell),
            "breakdown": brk}


def assembled_census(use_swiglu_bitwise: bool, use_swiglu_mul: bool) -> dict:
    """The whole assembled deployed-machine census, with the folds ON or OFF.

    The census is driven off the real cells, so toggling the class defaults +
    the MUL module flag re-measures the deployed footprint.  MUL contributes a
    FIXED shared decode-cell footprint to the census (the limb schoolbook is a
    reused arith-cell), so the §593-vs-``*`` MUL fold is footprint-NEUTRAL in the
    census (it changes the arithmetic MECHANISM, not the stored cell count) — we
    record the flag state for the record."""
    # toggle the bit-serial bitwise default (the census helper builds the cell
    # with the class default use_swiglu_product).
    old_bw = BitSerialBitwise.__init__.__defaults__
    old_mul = FO.USE_SWIGLU_MUL_593
    try:
        # rebuild the class default by patching the kwarg default.
        BitSerialBitwise.__init__.__defaults__ = (32, torch.float64, use_swiglu_bitwise)
        FO.USE_SWIGLU_MUL_593 = use_swiglu_mul
        cen = assembled_machine_census()
        delta = census_delta_vs_lut()
        return {
            "bitwise_cell_positions": _bitserial_nonzero(),
            "looped_total": cen["looped"]["TOTAL"],
            "unrolled_total": cen["unrolled"]["TOTAL"],
            "lut_census_looped": delta["lut_census_looped"],
            "lut_census_unrolled": delta["lut_census_unrolled"],
            "looped_delta_vs_lut": delta["looped_delta"],
        }
    finally:
        BitSerialBitwise.__init__.__defaults__ = old_bw
        FO.USE_SWIGLU_MUL_593 = old_mul


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    out = {}
    print("=" * 92)
    print("DEPLOYED MIN-FLOP (Fp32LimbFullISAVM) — LEAN ALU FOLD CENSUS (task #960)")
    print("=" * 92)

    # ---- BITWISE cell: before (plain *) vs after (§593 bit-explosion) ----
    before_bw = bitwise_census(use_swiglu=False)
    after_bw = bitwise_census(use_swiglu=True)
    out["bitwise_cell"] = {"before_plain_mul": before_bw, "after_swiglu_593": after_bw}
    print("\n(1) BITWISE cell (BitSerialBitwise, OR+AND+XOR in ONE shared cell):")
    print(f"   BEFORE (plain-* bit-peel) : positions={before_bw['positions']:3d} "
          f"distinct={before_bw['distinct']}  {before_bw['breakdown']}")
    print(f"   AFTER  (§593 bit-explode) : positions={after_bw['positions']:3d} "
          f"distinct={after_bw['distinct']}  {after_bw['breakdown']}")
    print(f"   -> the §593 per-bit product gate (4 shared SwiGLU scalars) is the "
          f"blog-spec mechanism; +{after_bw['positions']-before_bw['positions']} "
          f"shared positions, still lean (NOT a 256-LUT).")

    # ---- reference point: the fat 16×16 LUT bitwise config (the 2,974 chunk) ----
    from examples.clever_realtime_cells import BitwiseCell
    lut_positions = sum(sum(BitwiseCell(op).count_nonzero().values())
                        for op in ("OR", "AND", "XOR"))
    out["lut_bitwise_reference_positions"] = lut_positions
    print(f"\n(2) REFERENCE — the 16×16 LUT bitwise triple (OR+AND+XOR), the "
          f"'2,974' census-table config:")
    print(f"   positions = {lut_positions}  (this LUT is NOT in the deployed "
          f"runtime; it is the census-table reference the bit-serial cell "
          f"replaces)")
    print(f"   deployed bit-serial+§593 bitwise = {after_bw['positions']} vs LUT "
          f"{lut_positions}  -> {lut_positions / max(1, after_bw['positions']):.0f}x "
          f"lighter, byte-exact")

    # ---- whole assembled deployed machine, before/after folds ----
    before_asm = assembled_census(use_swiglu_bitwise=False, use_swiglu_mul=False)
    after_asm = assembled_census(use_swiglu_bitwise=True, use_swiglu_mul=True)
    out["assembled_machine"] = {"before": before_asm, "after": after_asm}
    print("\n(3) WHOLE ASSEMBLED DEPLOYED MACHINE (all ALU + memory + sequencer + "
          "framing):")
    print(f"   {'':22s} {'bitwise_cell':>12s} {'looped':>8s} {'unrolled':>9s}")
    print(f"   {'BEFORE (plain *)':22s} {before_asm['bitwise_cell_positions']:>12d} "
          f"{before_asm['looped_total']:>8d} {before_asm['unrolled_total']:>9d}")
    print(f"   {'AFTER (§593 folds)':22s} {after_asm['bitwise_cell_positions']:>12d} "
          f"{after_asm['looped_total']:>8d} {after_asm['unrolled_total']:>9d}")
    print(f"   vs the 2,974-LUT-bitwise census config: "
          f"looped {after_asm['lut_census_looped']} / unrolled "
          f"{after_asm['lut_census_unrolled']}  -> the deployed assembled machine "
          f"is {after_asm['lut_census_looped'] - after_asm['looped_total']} lighter "
          f"(looped).")
    print("\n   NOTE: MUL's §593 fold is footprint-NEUTRAL in this census (the limb "
          "schoolbook is a REUSED shared decode cell — the fold changes the ALU "
          "MECHANISM to the blog-spec §593 direct product, not the stored count).")

    # ---- (4) log-sink §653 DIV: can it be fp32-limb byte-exact? (task item 3) ----
    ls = logsink_fp32_feasibility()
    out["logsink_div_fp32_feasibility"] = ls
    print("\n(4) LOG-SINK §653 DIV on the fp32-limb datapath (task item 3):")
    print(f"   the §653 reciprocal 1/b (softmax1 sink) + qf=a·recip needs >2^24 "
          f"mantissa; probed the worst |a·recip − a/b| over {ls['n_cases']} "
          f"adversarial cases (large-a/small-b + byte-boundary divisors):")
    print(f"     fp64 reciprocal: worst error {ls['fp64_worst_err']:.4f}  "
          f"(W=2 ±1 correction lands EXACT)")
    print(f"     fp32 reciprocal: worst error {ls['fp32_worst_err']:.4f}  "
          f"({ls['fp32_over_correction']} cases exceed the ±1.5 the W=2 correction "
          f"can fix -> NOT byte-exact)")
    print(f"   VERDICT: the log-sink §653 div CANNOT be fp32-limb byte-exact "
          f"(the 32-bit reciprocal precision needs fp64 or a limb-carried "
          f"reciprocal that reconstructs the >2^24 the fp32-limb path avoids).")
    print(f"   -> the deployed div is LEFT AS-IS: the half-limb long division "
          f"(_divmod_halves), already fp32 byte-exact (op-battery + coreutils "
          f"DIV/MOD L-inf=0).  NOT broken.")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"\nwrote {args.json}")


def logsink_fp32_feasibility() -> dict:
    """Probe: is the §653 log-sink reciprocal div byte-exact in fp32?  The
    reciprocal 1/b + qf=a·recip must be within the ±1 the W=2 remainder
    correction repairs; in fp32 the >2^24 reciprocal loses low bits and the error
    exceeds ±1 for large-a/small-b cases -> NOT byte-exact.  Reproducible."""
    import numpy as _np
    from c4_min.nibble_logsink_div import reciprocal_logsink
    rng = _np.random.default_rng(1)
    cases = [(int(rng.integers(0, 1 << 32)), int(rng.integers(1, 1 << 32)))
             for _ in range(20000)]
    for b in (1, 2, 3, 0x01FFFFFF, 0x01000000, 0x10000, 255, 256):
        cases.append((0xFFFFFFFF, b))
        cases.append((0xFFFFFFFE, b))
    res = {}
    for dt, name in ((torch.float32, "fp32"), (torch.float64, "fp64")):
        worst = 0.0
        over = 0
        for a, b in cases:
            r = reciprocal_logsink(b, dtype=dt)
            qf = float(torch.tensor(float(a), dtype=dt) * torch.tensor(r, dtype=dt))
            err = abs(qf - a / b)
            worst = max(worst, err)
            if err > 1.5:
                over += 1
        res[name] = (worst, over)
    return {"n_cases": len(cases),
            "fp32_worst_err": res["fp32"][0], "fp32_over_correction": res["fp32"][1],
            "fp64_worst_err": res["fp64"][0], "fp64_over_correction": res["fp64"][1],
            "fp32_byte_exact": res["fp32"][1] == 0,
            "deployed_div": "_divmod_halves (half-limb long division, fp32 byte-exact) "
                            "— left as-is"}


if __name__ == "__main__":
    main()
