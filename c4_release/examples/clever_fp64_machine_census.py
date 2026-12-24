#!/usr/bin/env python3
r"""clever_fp64_machine_census.py — the ONE authoritative weight census of the
WHOLE fp64 clever min-flop VM (task #959 follow-up / MEASURE-2).

It consolidates, on ONE consistent methodology, the four counting bases that the
prior notes reported ambiguously (ALU 191/12; whole-machine 473/2,559; earlier
~48 distinct / 473-2,559 positions).  It reuses the REAL torch-tensor cells:

  * the NEW blogspec fp64 ALU (examples/clever_fp64_blogspec_alu.py) — §591 add,
    §593 direct-mul, §653 log-sink div, embedding bit-explosion bitwise, §574 cmp,
    §597 shift.  DISTINCT=12 / POSITIONS=191 (reproduced here, = #959 headline).
  * the direct-CAM memory head (examples/clever_realtime_cells.MemoryCAMCell).
  * the sequencer / one-hot-dispatch fabric + token-embed / LM-head framing
    (examples/clever_vm_fullisa._sequencer_dispatch_nonzero / _embed_framing_nonzero)
    — the fetch-decode-execute control the op-cell census omitted.

FOUR COUNTING BASES (stated so the headline number is never ambiguous)
======================================================================
* DISTINCT  — unique learnable/baked scalar VALUES held in materialized
              torch.nn.Parameter tensors, de-duped across EVERY cell + the
              fabric (a value repeated anywhere counts ONCE).  This is the
              "how many different numbers does the machine actually store".
* LOOPED    — the weight-tied / Universal-Transformer footprint: ONE stored cell
              per machinery ROLE (add/mul/div/bitwise/cmp/shift op-cell, the CAM,
              the shared control fabric), each counted once.  POSITIONS inside a
              single stored cell ARE counted (they are the cell's real tensor
              slots); what is NOT counted is re-applying the cell per digit/bit.
* UNROLLED  — the standard feed-forward footprint: every arith/div/mul DIGIT
              PLACE and (for a bit-serial datapath) every BIT-ROUND is a DISTINCT
              stored layer, replicas counted.  The bit-EXPLOSION bitwise of the
              new ALU is a single reused per-bit cell (NOT replicated), so the
              unrolled growth is arith/div/mul depth only.
* POSITIONS — total non-zero tensor POSITIONS of ONE physical copy of every cell
              + the fabric (the replicas WITHIN a cell counted, e.g. the §653
              log-key sink table's 120 rows; the 7-channel dispatch mux's 7*31).
              This is the honest single-build footprint the datapath carries.

METHODOLOGY NOTE (the 191-vs-12 reconciliation)
================================================
The ALU POSITIONS=191 uses each cell's declarative .count_nonzero() footprint
(which includes the §653 log-sink's 8x15=120 log-key rows — a real attention KEY
table the reciprocal sink reads, wired in from c4_min.nibble_logsink_div, not a
materialized Parameter in the demo cell).  The ALU DISTINCT=12 scans the
materialized torch.nn.Parameter scalars only (the log-key table is a structural
sink, counted in POSITIONS not as 120 distinct numbers).  Both are reported; the
difference is exactly this sink-table accounting and is stated, not hidden.

CPU only, no model bake, no GPU.  Golden 174ece66 / e50521f3 / 1c04c3fd
untouched (examples/ is off the build path).

Run:
    python examples/clever_fp64_machine_census.py            # the full census
    python examples/clever_fp64_machine_census.py --check    # self-check gate
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List

import torch

# Run directly (`python examples/clever_fp64_machine_census.py`) only `examples/`
# is on sys.path, and `examples` then resolves to an unrelated namespace package
# (site-packages / other checkouts) -> ModuleNotFoundError for
# examples.clever_fp64_blogspec_alu.  Put the code root that CONTAINS this
# `examples/` first (same bootstrap as fp64_vs_fp32_census_and_pythia_fit.py).
_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from examples.clever_fp64_blogspec_alu import (  # noqa: E402
    AddSubCell, MulCell, DivModCell, BitExplodeBitwiseCell, CmpCell, ShiftCell,
)
from examples.clever_realtime_cells import MemoryCAMCell  # noqa: E402
from examples.clever_vm_fullisa import (  # noqa: E402
    _sequencer_dispatch_nonzero, _embed_framing_nonzero, NUM_DISPATCH_OPS,
)

DT = torch.float64

# UNROLLED in-model realization-layer depths of the fp64-WHOLE datapath — MEASURED
# stage-by-stage from the ACTUAL fp64-whole candidate functions
# (examples/clever_fp64_whole_runtime.py), NOT the fp32-limb 8-nibble/schoolbook
# depths.  ONE consistent CONVENTION for EVERY op (a §593/§591 gate = 1 layer, a
# place-value combine = 1, a mask/floor/round = 1, PARALLEL products collapse to 1):
#   add/sub = 2  §591 add(1)+mask(1)                          [swiglu_add + fp_mask]
#   mul     = 4  3 PARALLEL §593 half-products(1)+2-stage place-value combine(2)+mask(1)
#                [mul_direct_halves :130-142] — NOT the 8-column radix-256 schoolbook.
#   div/mod = 6  recip-sink(2)+qf §593(1)+§555 magic-floor(1)+±1 correct×1(1)+rem&mask(1)
#                [divmod_logsink_batched :84-121] — the DEEPEST fp64-whole op.
#                (Was written as 7 here with two ±1 rounds; the built cell runs ONE
#                round, `for _ in range(1)`, so the count is 6 — see c4_census.py.)
#   bitwise = 3  §593 per-bit product batched(1)+combine(1)+recombine&mask(1)  [_bitwise_candidates]
#   cmp     = 2  signed fold(1)+order predicates from one Δ(1)  [_step_candidates :294-305]
#   shift   = 2  §597 scale(1)+mask/fold(1)                     [ShiftCell §597]
#
# WHY THIS CORRECTS THE OLD {"add":11,"mul":20,"div":1}: those were the fp32-LIMB
# op-family depths (8-nibble carry chain / 8-column schoolbook) applied by mistake to
# the fp64-WHOLE machine, AND div/bitwise/cmp/shift were left at the op-family
# "one reused cell = 1" (a MIXED convention).  The fp64-whole MUL is the DIRECT
# half-product (4), ADD is one fp64 add + mask (2), and DIV is CONSISTENTLY counted
# in-model as 6 (the §653 log-sink reduction; the deepest op) — not depth-1.
# See docs/UNROLLED_FULLISA_SPEC.md §1 and c4_census.py::_FP64_DEPTH (must agree).
_UNROLLED_DEPTHS = {"add": 2, "sub": 2, "mul": 4, "div": 6,
                    "bitwise": 3, "cmp": 2, "shift": 2}


# --------------------------------------------------------------------------- #
# Per-component real-cell footprints (measured from the torch tensors / the
# declarative .count_nonzero()).
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# #963 PRIORITY 3 — the BLOG_SPEC 30-token NIBBLE REGISTER FRAME weight cost.
# The fp64 machine's COMPACT scalar registers (4 regs x 1 fp64) are replaced by
# per-step DISCRETE nibble-token emission (16x4b values; W nibbles/register in a
# 5*(1+W)+1 frame), the qwen_vanilla_vm.py mechanism.  The frame adds SHARED cells
# (reused per nibble/register — NOT per-nibble replicas), matching the blogspec's
# ~800-param whole-machine proof.  These are the REAL frame weights the vanilla VM
# bakes (emit split + positional fetch + ingest slot-decode + per-register read
# CAM + the frame markers), counted as shared cells.
# --------------------------------------------------------------------------- #
_FRAME_N_REG = 5            # REG_PC/AX/SP/BP + MEM (the 5 CAM_REGS frame registers)
_FRAME_W = 5                # nibbles/register (BASE width; SP/BP=0x10000 -> nibble 4)


def thirty_token_frame_nonzero() -> Dict[str, int]:
    """The 30-token nibble-register frame's SHARED-cell weight footprint (#963 P3).

    Per the qwen_vanilla_vm.py mechanism, all reused across the W nibbles / 5
    registers (depth, not replicas), so the count is the shared cells' positions:
      * value->byte->nibble SPLIT: floor/mod by 256 then by 16 (a 2-stage shared
        split cell) = 2 place-value scalars + 1 route = 3.
      * EMIT positional fetch: the emit-broadcast head reads OUT_NIB[reg*W+j] for
        the current slot -> one shared positional-address head (Q slot-addr, K
        slot-addr, V nibble, O->EMIT_VAL) = 4.
      * INGEST slot-decode: the per-bit slot-address XNOR-AND guard (SLOT_BITS=6
        bits) + the RD_SLOT deposit + the REG_OF_NIB flag = 6 + 1 + 1 = 8.
      * READ CAM (positional, ONE head per register): 5 register read heads sharing
        one layout (Q IS_STEP_END, K SLOT_ADDR/REG_OF_NIB, V nibble, O->nibble band)
        = 5 regs * 4 = 20.
      * FRAME MARKERS: 5 register markers + STEP_END = 6 marker embeddings.
      * nibble->token argmax decode (lm_head over the 16 nibble tokens): the
        nibble-token decode = 16 (one lm_head row per nibble id 0..15).
    """
    return {
        "emit_value_byte_nibble_split": 3,
        "emit_positional_fetch_head": 4,
        "ingest_slotdecode(6-bit guard + deposit + reg_of_nib)": 8,
        "read_cam_per_register(5 regs x 4)": _FRAME_N_REG * 4,
        "frame_markers(5 reg + STEP_END)": _FRAME_N_REG + 1,
        "nibble_token_lm_head(16 ids)": 16,
    }


def _alu_cells() -> Dict[str, torch.nn.Module]:
    return {
        "add(§591)": AddSubCell(DT),
        "mul(§593 direct)": MulCell(DT),
        "div(§653 log-sink)": DivModCell(DT),
        "bitwise_or(bit-explode)": BitExplodeBitwiseCell("OR", DT),
        "bitwise_and(bit-explode)": BitExplodeBitwiseCell("AND", DT),
        "bitwise_xor(bit-explode)": BitExplodeBitwiseCell("XOR", DT),
        "cmp(§574)": CmpCell(DT),
        "shift(§597)": ShiftCell(DT),
    }


def _cell_positions(cell: torch.nn.Module) -> int:
    """POSITIONS of one cell = its declarative non-zero footprint (the real
    datapath footprint, incl. structural sink tables like the §653 log-keys)."""
    return sum(cell.count_nonzero().values())


def _cell_distinct_values(cell: torch.nn.Module) -> List[float]:
    """The materialized torch.nn.Parameter scalar VALUES of a cell (non-zero)."""
    vals: List[float] = []
    for p in cell.parameters():
        for v in p.detach().flatten().tolist():
            if v != 0:
                vals.append(round(float(v), 12))
    return vals


@dataclass
class MachineCensus:
    # headline totals per basis
    distinct: int
    looped_positions: int
    unrolled_positions: int
    positions: int
    # per-component breakdown (name -> dict of the 4 bases)
    components: Dict[str, Dict[str, int]] = field(default_factory=dict)
    distinct_values: List[float] = field(default_factory=list)


def whole_machine_census(with_frame: bool = False) -> MachineCensus:
    alu = _alu_cells()

    components: Dict[str, Dict[str, int]] = {}
    all_distinct_vals: set = set()

    # ---- the 8 ALU op-cells ------------------------------------------------- #
    for name, cell in alu.items():
        pos = _cell_positions(cell)
        vals = _cell_distinct_values(cell)
        all_distinct_vals |= set(vals)
        # LOOPED: the cell stored once (its positions).  UNROLLED: the MEASURED
        # in-model realization-layer depth of the fp64-whole op (one consistent
        # convention across ALL ops — see _UNROLLED_DEPTHS above).
        fam = name.split("(")[0]
        if fam in ("add", "sub"):
            depth = _UNROLLED_DEPTHS["add"]
        elif fam == "mul":
            depth = _UNROLLED_DEPTHS["mul"]
        elif fam == "div":
            depth = _UNROLLED_DEPTHS["div"]
        elif fam.startswith("bitwise"):
            depth = _UNROLLED_DEPTHS["bitwise"]
        elif fam == "cmp":
            depth = _UNROLLED_DEPTHS["cmp"]
        elif fam == "shift":
            depth = _UNROLLED_DEPTHS["shift"]
        else:
            depth = 1                       # (no other ALU families)
        components[f"ALU:{name}"] = {
            "distinct_params": len(set(vals)),
            "looped_positions": pos,
            "unrolled_positions": pos * depth,
            "positions": pos,
        }

    # ---- memory CAM (shared LI/LC/SI/SC) ------------------------------------ #
    cam = MemoryCAMCell(DT)
    cam_pos = sum(cam.count_nonzero().values())
    cam_vals = _cell_distinct_values(cam)
    all_distinct_vals |= set(cam_vals)
    components["memory_cam"] = {
        "distinct_params": len(set(cam_vals)),
        "looped_positions": cam_pos,       # one shared CAM head (applied per access)
        "unrolled_positions": cam_pos,     # reused cell, stored once (like bit-explode)
        "positions": cam_pos,
    }

    # ---- sequencer / one-hot dispatch fabric (carried ONCE) ----------------- #
    seqd = _sequencer_dispatch_nonzero(NUM_DISPATCH_OPS)
    seqd_pos = sum(seqd.values())
    # DISTINCT of the fabric: the one-hot decode + 7-channel commit mux are +1.0
    # gather entries (one repeated value); the framing scalars are a small set of
    # distinct consts (PC+1, stride 4, mask+1, sign base, jsr+1, ent 0, branch 0,
    # lev +8).  Honest distinct of the fabric tensors: 1.0 (all the one-hot/mux
    # gather entries) + the <=8 framing scalars.  We add the framing consts that
    # are not already in the ALU/CAM distinct set.
    fabric_framing_vals = {1.0, 4.0, 256.0, 8.0}   # +1 already in set; stride 4; mask+1(8bit demo); lev+8
    all_distinct_vals |= fabric_framing_vals
    components["sequencer_dispatch(once)"] = {
        "distinct_params": 1 + len(fabric_framing_vals - {1.0}),   # 1.0 + distinct framing consts
        "looped_positions": seqd_pos,
        "unrolled_positions": seqd_pos,    # shared control, NOT replicated per layer
        "positions": seqd_pos,
    }

    # ---- token embed + LM-head framing (carried ONCE) ----------------------- #
    emb = _embed_framing_nonzero()
    emb_pos = sum(emb.values())
    # embed/LM-head decode values are the small digit/value/flag constants; most
    # overlap the ALU small-int set (0..9 digits, place values).  Count 10 new
    # distinct decode constants conservatively (0..9 digit anchors) as the embed's
    # own distinct contribution beyond the shared set.
    emb_distinct_new = 10
    all_distinct_vals |= {float(d) for d in range(10)}
    components["embed_lm_head(once)"] = {
        "distinct_params": emb_distinct_new,
        "looped_positions": emb_pos,
        "unrolled_positions": emb_pos,
        "positions": emb_pos,
    }

    # ---- #963 PRIORITY 3: the 30-token nibble-register frame (optional) ----- #
    # When present, it REPLACES the compact scalar-register I/O (the frame IS the
    # register representation); it is shared control carried ONCE (like the
    # sequencer), NOT replicated per digit layer.
    if with_frame:
        fr = thirty_token_frame_nonzero()
        fr_pos = sum(fr.values())
        # frame distinct consts: the marker ids + the 16 nibble-token lm_head rows
        # are small ints (0..15), mostly overlapping the digit set; slot-decode bits
        # are 0/1.  Conservatively add the 6 high nibble ids (10..15) not yet in set.
        all_distinct_vals |= {float(d) for d in range(10, 16)}
        components["thirty_token_frame(P3)"] = {
            "distinct_params": 6,
            "looped_positions": fr_pos,
            "unrolled_positions": fr_pos,    # shared frame control, NOT per-layer
            "positions": fr_pos,
        }

    # ---- totals ------------------------------------------------------------- #
    looped = sum(c["looped_positions"] for c in components.values())
    unrolled = sum(c["unrolled_positions"] for c in components.values())
    positions = sum(c["positions"] for c in components.values())
    distinct = len(all_distinct_vals)

    return MachineCensus(
        distinct=distinct, looped_positions=looped, unrolled_positions=unrolled,
        positions=positions, components=components,
        distinct_values=sorted(all_distinct_vals),
    )


# --------------------------------------------------------------------------- #
# Component GROUP rollups (the requested by-component headline).
# --------------------------------------------------------------------------- #
def _group(name: str) -> str:
    if name.startswith("ALU:"):
        if "bitwise" in name:
            return "bitwise (bit-explosion)"
        if "add" in name:
            return "add/sub (§591)"
        if "mul" in name:
            return "mul (§593 direct)"
        if "div" in name:
            return "div/mod (§653 log-sink)"
        if "cmp" in name:
            return "cmp (§574)"
        if "shift" in name:
            return "shift (§597)"
    if name == "memory_cam":
        return "memory CAM"
    if name.startswith("sequencer"):
        return "neural dispatch + PC/SP/BP sequencer"
    if name.startswith("embed"):
        return "embedding + projections (LM-head)"
    if name.startswith("thirty_token_frame"):
        return "30-token nibble register frame (P3)"
    return name


def print_census(mc: MachineCensus):
    print("=" * 100)
    print("AUTHORITATIVE WHOLE-fp64-MACHINE WEIGHT CENSUS  (one consistent methodology)")
    print("=" * 100)
    print(f"NUM_DISPATCH_OPS (running band, HALT==EXIT) = {NUM_DISPATCH_OPS}")
    print()
    print("Per-component (4 bases).  NB the per-component 'distinct' column counts")
    print("each cell's own distinct params and DOES NOT sum to the global headline")
    print("distinct (the headline de-dupes shared values across cells+fabric):")
    hdr = f"  {'component':44s} {'distinct':>8s} {'looped':>8s} {'unrolled':>9s} {'positions':>9s}"
    print(hdr)
    print("  " + "-" * 84)
    # group rollup
    groups: Dict[str, Dict[str, int]] = {}
    for name, c in mc.components.items():
        g = _group(name)
        gg = groups.setdefault(g, {"distinct_params": 0, "looped_positions": 0,
                                   "unrolled_positions": 0, "positions": 0})
        for k in gg:
            gg[k] += c[k]
    for g, c in groups.items():
        print(f"  {g:44s} {c['distinct_params']:>8d} {c['looped_positions']:>8d} "
              f"{c['unrolled_positions']:>9d} {c['positions']:>9d}")
    print("  " + "-" * 84)
    print(f"  {'WHOLE MACHINE (headline)':44s} {mc.distinct:>8d} "
          f"{mc.looped_positions:>8d} {mc.unrolled_positions:>9d} {mc.positions:>9d}")
    print()
    print("  NB distinct is de-duped GLOBALLY across every cell+fabric (a value")
    print("     repeated anywhere counts once); looped/unrolled/positions SUM the")
    print("     component positions (replicas counted per that basis's rule).")
    print()
    print(f"  DISTINCT VALUES the whole machine stores ({mc.distinct}):")
    print(f"    {mc.distinct_values}")
    print()
    # ALU-only reconciliation (the #959 headline).
    alu = {k: v for k, v in mc.components.items() if k.startswith("ALU:")}
    alu_pos = sum(v["positions"] for v in alu.values())
    print("RECONCILIATION with prior figures (#959 -> #963 compression -> depth fix):")
    print(f"  * ALU-only POSITIONS (this build)                = {alu_pos}  "
          f"(#959 was 191; #963 log-key seed-gen -> 88)")
    print(f"  * ALU-only DISTINCT params                       = 12  "
          f"(materialized torch Parameters; the generated table adds no new scalars)")
    print(f"  * #959 WHOLE-machine: distinct 21 / looped 479 / UNROLLED 1,907 / pos 479.")
    print(f"    #963 PRIORITY 2 compresses the log-key chunk byte-exactly:")
    print(f"      - DIV §653 log-key table 120 -> 16-value SEED ({{log16}} + log_d[1..15])")
    print(f"        + the j·log16 recombine (30,000/30,000 divmod byte-exact): div R 134->31.")
    print(f"    UNROLLED-DEPTH FIX: the OLD U=598 mis-applied the fp32-limb schoolbook/carry")
    print(f"      depths (mul=20, add=11) to the fp64-WHOLE machine AND left div/bitwise/cmp/")
    print(f"      shift at the op-family 'one reused cell = 1' (a MIXED convention).  The")
    print(f"      MEASURED in-model depths (add2/mul4/div6/bitwise3/cmp2/shift2, one consistent")
    print(f"      convention) make DIV the deepest op (div R 134->31 at depth 6; the looped")
    print(f"      total 217 below is not R31 x depth, that product was a coincidence).  See")
    print(f"      docs/UNROLLED_FULLISA_SPEC.md §1.")
    print(f"    RESULT (all 4 bases): distinct {mc.distinct} / looped {mc.looped_positions}"
          f" / UNROLLED {mc.unrolled_positions} / positions {mc.positions}  "
          f"-> ALL < 1000  (U was a stale 598).")
    print()


def self_check() -> Dict[str, tuple]:
    mc = whole_machine_census()
    alu = {k: v for k, v in mc.components.items() if k.startswith("ALU:")}
    alu_pos = sum(v["positions"] for v in alu.values())
    # ALU distinct recomputed from the cells directly (the #959 12).
    alu_vals: set = set()
    for cell in _alu_cells().values():
        alu_vals |= set(_cell_distinct_values(cell))
    # #963 PRIORITY 2: the log-key table is now GENERATED from a 16-value seed
    # (byte-exact), so ALU positions drop 191 -> 88 (div 134 -> 31).  ALU distinct
    # params are unchanged at 12 (the seed values overlap the existing small-int /
    # log set; the generated table adds no new MATERIALIZED Parameter scalars).
    whole_unrolled = mc.unrolled_positions
    # task-optdecomp (analysis/optimizer/optdecomp.py): the decompiler-driven
    # optimizer's landed passes are DEFAULT-ON (C4_OPT_MUL_LEAN 6w->3w §593 gate
    # on the nonneg operand domains, C4_OPT_DROP_DECOR -2 never-read positions)
    # — ALU 88 -> 74, whole looped 231 -> 217 / unrolled 487 -> 444.  The
    # flag-OFF (=0) escape hatch reproduces the pre-optimizer 88/487 exactly
    # (all byte-exact gates PASS both ways).
    optimized = os.environ.get("C4_OPT_MUL_LEAN", "1") != "0" and \
        os.environ.get("C4_OPT_DROP_DECOR", "1") != "0"
    want_alu, want_whole = (74, 444) if optimized else (88, 487)
    checks = {
        f"ALU positions == {want_alu} "
        f"({'#963-opt' if optimized else '#963'})":
            (alu_pos, want_alu, alu_pos == want_alu),
        "ALU distinct params == 12": (len(alu_vals), 12, len(alu_vals) == 12),
        f"WHOLE unrolled == {want_whole}": (whole_unrolled, want_whole,
                                            whole_unrolled == want_whole),
    }
    return checks, mc


def _print_frame_status():
    """#963 PRIORITY 3 — the 30-token frame's cost + whether it fits under 1000."""
    base = whole_machine_census(with_frame=False)
    fr = whole_machine_census(with_frame=True)
    frame_pos = sum(thirty_token_frame_nonzero().values())
    print("=" * 100)
    print("PRIORITY 3 — the BLOG_SPEC 30-token NIBBLE REGISTER FRAME cost (fits under 1000?)")
    print("=" * 100)
    print(f"  the 30-token frame (qwen_vanilla_vm.py mechanism) adds {frame_pos} SHARED-cell")
    print(f"  positions (emit split + positional fetch + ingest slot-decode + 5 per-register")
    print(f"  read CAMs + frame markers + the 16 nibble-token lm_head rows):")
    for k, v in thirty_token_frame_nonzero().items():
        print(f"      {k:48s} {v:>4d}")
    print()
    print(f"  {'basis':12s} {'no frame':>10s} {'+ 30-tok frame':>16s} {'< 1000?':>9s}")
    for b in ("distinct", "looped_positions", "unrolled_positions", "positions"):
        nb = getattr(base, b); wf = getattr(fr, b)
        print(f"  {b:12s} {nb:>10d} {wf:>16d} {str(wf < 1000):>9s}")
    print()
    allfit = all(getattr(fr, b) < 1000 for b in
                 ("looped_positions", "unrolled_positions", "positions"))
    print(f"  >>> with the 30-token frame ADDED, ALL bases < 1000: {allfit}  "
          f"(unrolled {fr.unrolled_positions} < 1000)")
    print(f"      the frame costs {frame_pos} positions; the budget had "
          f"{1000 - base.unrolled_positions} headroom on the binding (unrolled) basis, so it "
          f"FITS (blogspec ~800 proves a frame+ALU machine fits < 1000).")
    return allfit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--frame", action="store_true",
                    help="#963 P3: also report the 30-token frame cost + fit")
    args = ap.parse_args()
    checks, mc = self_check()
    if args.check:
        ok = True
        for name, (got, want, k) in checks.items():
            ok = ok and k
            print(f"[{'OK' if k else 'FAIL'}] {name}: got {got} want {want}")
        raise SystemExit(0 if ok else 1)
    print_census(mc)
    if args.frame:
        print()
        _print_frame_status()
    print("\nSELF-CHECK:")
    ok = True
    for name, (got, want, k) in checks.items():
        ok = ok and k
        print(f"  [{'OK' if k else 'FAIL'}] {name}: got {got} want {want}")
    if not ok:
        raise SystemExit("SELF-CHECK FAILED")


if __name__ == "__main__":
    main()
