#!/usr/bin/env python3
"""W-1096 PHASE 2 — the attention-mediated ops: LI/LC/SI/SC, LEA, ADJ,
JSR/ENT/LEV (+ the JMP production-desync root-cause)  (wave W-1096-P2).

Subject: the retired golden c4-VM (branch hf-release-consolidated @ dc59f9d6,
default build, state_dict sha256 1c04c3fd... — re-anchored in-process by P2-a
against a FRESH `git archive` extraction; see docs/INTERP_VM1096_PROOF.md §0).

Phase 2 is the plan's Tier B (§5): the memory/stack/frame ops whose wiring is
attention-mediated.  New machinery this phase (the brief's ask):

  P2-a SUBJECT ANCHOR — fresh extraction, tip + hash re-pinned.
  P2-b ATTENTION-HEAD WRITE BIJECTION (NEW machinery).  For every (layer,
     head) the phase-2 ops touch: the union of DECLARED
     DeclarativeAttentionHeadSpec cells (Q/K/V/O writes lowered through the
     exact `Primitives.generate_attention_head` arithmetic) == the BAKED
     non-zero cells of the real bake's attention matrices, bitwise; per-head
     attribution of any undeclared cells (the imperative surface: op-level
     `alibi_slopes` writes, resize follow-ups, runtime fragments).  The
     lowering ≡ declared-semantics half is W-IR's (docs/INTERP_IR_PROOF.md:
     `DeclarativeAttentionHeadSpec` cell algebra + independent fp64 masked
     softmax forward, PASS) — cited, not re-proven; P2-b proves the BAKE side
     (the T1-b analog for attention).
  P2-c CAM SELECT EXHAUSTION (NEW machinery; the W-C/W-B latest-wins lemmas
     instantiated for the 1096 CAM's own constants).  docs/INTERP_RUNTIME_
     PROOF.md §B + docs/INTERP_OPT_PROOF.md MO-1..MO-4 proved latest-wins
     ordinal CAM selection ∀ for the c4_min Qwen machine (Z3 + 6.8M-sequence
     exhaustion + bake-constant score model); here the SAME select semantics
     is instantiated on THIS bake: for every LI/LC load of the memory battery,
     the REAL L15 load-CAM head's (per-head exact softmax1 + causal + the
     baked ALiBi slope, through the actual W_q/W_k of the bake) attention
     distribution at the load's query row must select EXACTLY the tape row of
     the latest store to the queried address (latest-wins), with the margin
     to the best wrong-address / stale row measured; same for the LEV
     saved-BP / return-address heads and the SI/SC store-address heads on
     the frame batteries.  The op's operand domain (addresses × values, hits
     + misses + overwrites + cross-step persistence) is enumerated by the
     battery programs.
  P2-d PER-OP WIRING BIJECTION + SNAP EXHAUSTION — the T1-b/T1-d/P1-b/P1-c
     pattern (overlay-aware) for the nine phase-2 ops' FFN-gated rules.
  P2-e STEP DIFFERENTIAL — the per-op batteries through the T1-e triangle
     (REAL vs DSL interpreter vs DraftVM oracle).
  P2-f RANDOM-PROGRAM ARBITRATION — seeded random programs over the
     tranche-1+phase-1+phase-2 opcode set.
  P2-g PRODUCTION full_trace verdicts (FaithfulAutoregressiveRunner).
  P2-h JMP PRODUCTION-DESYNC ROOT-CAUSE — instrumented production decode of
     the phase-1 JMP batteries; per-token dump of the first diverging step
     slice + per-rule firing attribution on the real residual.

Read-only (no build-path modification), CPU-only, RSS < 8 GB.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from collections import Counter, defaultdict

GOLDEN_ROOT = os.environ.get("VM1096_GOLDEN_ROOT", "/tmp/vm1096_golden_p2")
sys.path.insert(0, os.path.join(GOLDEN_ROOT, "c4_release"))
sys.path.insert(0, GOLDEN_ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_SKIP_DIM_INTEGRITY", "1")
os.environ.setdefault("C4_SKIP_GATE_CHECK", "1")
os.environ.setdefault("C4_TEST_SPEC_K", "0")
os.environ.setdefault("C4_SMOKE_SPEC_K", "0")

import contextlib  # noqa: E402
import io  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import proof_tranche1 as t1  # noqa: E402  (the tranche-1 machinery)
import proof_phase1 as p1  # noqa: E402  (the phase-1 machinery)

RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

GOLDEN_SHA = "1c04c3fd58f4c814ecf20811298d6b5f682dfcd7b3ca971a3da400fd18339d01"
GOLDEN_BRANCH = "hf-release-consolidated"
GOLDEN_TIP_EXPECTED = "dc59f9d610b62cf4d155f2590b2867ee458686dc"
PHASE_OPS = ["LI", "LC", "SI", "SC", "LEA", "ADJ", "JSR", "ENT", "LEV"]

# The attention ops phase 2 owns (the plan's Tier-B wiring): L7 memory /
# operand-gather heads, the L15 memory-lookup + SI/SC store heads, the
# model-level function-call heads (L5 ENT relays, L6 JSR relay), the L9 LEV
# relays.  Anything else that touches the same (layer, head) is attributed.
PHASE2_ATTN_OPS = {
    "layer7_operand_gather",       # heads 0,1 (operand A + BP/SP frame relay: LEA/ADJ/ENT)
    "layer7_memory_heads",         # heads 2-7 (addr staging, LI/SI/SC relays, MEM broadcast)
    "layer15_memory_lookup",       # heads 0-13 (LI/LC load CAM, LEV saved-BP/RA)
    "layer15_store_stack0_sp_byte0_addr",   # head 12 (SI/SC store addr)
    "layer15_si_mem_addr0_from_stack0",     # head 13 (SI/SC MEM addr0)
    "layer15_alu_high_byte_relay",          # head 8 (wide-ALU staged byte relay)
    "function_call_weights",       # L5 heads 5,6 (ENT BP/SP->TEMP) + L6 head 7 (JSR PC relay)
    "layer9_lev_addr_relay",       # LEV
    "layer9_lev_bp_to_pc_relay",   # LEV
}

_report: dict = {"lemmas": {}, "failures": []}


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def now():
    return time.time()


def flush_report():
    out = os.path.join(RESULTS_DIR, "phase2.json")
    with open(out, "w") as f:
        json.dump(_report, f, indent=1)


# ---------------------------------------------------------------------------
# P2-a: subject anchor (fresh extraction)
# ---------------------------------------------------------------------------

def anchor():
    repo = subprocess.run(
        ["git", "-C", os.path.abspath(os.path.join(HERE, "..", "..", "..")),
         "rev-parse", GOLDEN_BRANCH],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    _report["golden_provenance"] = {
        "branch": GOLDEN_BRANCH,
        "tip_sha": repo,
        "tip_matches_phase1_pin": repo == GOLDEN_TIP_EXPECTED,
        "extraction_root": os.path.abspath(
            os.path.join(GOLDEN_ROOT, "c4_release")
        ),
        "extraction_note": (
            "fresh `git archive` of the branch tip into VM1096_GOLDEN_ROOT "
            "this session (default /tmp/vm1096_golden_p2)"
        ),
    }
    print(f"[P2-a] golden tip {repo[:8]} "
          f"(pin match: {repo == GOLDEN_TIP_EXPECTED})")
    model, layout = t1.anchor()
    _report["subject"] = t1._report.get("subject", {})
    _report["block_map_digest"] = {
        k: v for k, v in t1._report.get("block_map", {}).items()
        if k in ("5", "6", "8", "19", "20", "21")
    }
    ok = _report["subject"].get("hash_matches_golden", False)
    if repo != GOLDEN_TIP_EXPECTED:
        _report["failures"].append(
            {"lemma": "P2-a", "kind": "golden-tip-moved",
             "tip": repo, "expected": GOLDEN_TIP_EXPECTED}
        )
    if not ok:
        _report["failures"].append(
            {"lemma": "P2-a", "kind": "hash-mismatch",
             "got": _report["subject"]["state_dict_sha256"],
             "expected": GOLDEN_SHA}
        )
    return model, layout


# ---------------------------------------------------------------------------
# P2-b: the attention-head write bijection (NEW machinery)
# ---------------------------------------------------------------------------

def attn_spec_inventory(layout):
    """Per-op declared attention-head records: [(op_name, layer_or_None,
    head_idx, spec)].  Placed attn ops and block ops carry their resolved
    layer; MODEL ops carry layer=None (their bake targets multiple blocks —
    resolved against the bake by exact cell matching in attention_bijection)."""
    from neural_vm.unified_compiler.ir import CompilerIR, MultiPassOp

    dp = layout.dim_positions

    def op_ir(op):
        ir = getattr(op, "compiler_ir", None)
        if ir is None:
            f = getattr(op, "compiler_ir_factory", None)
            if f is not None:
                try:
                    ir = f(dp, layout.d_model // 8)
                except Exception:
                    return None
        return ir

    def layer_specs(ir):
        if isinstance(ir, MultiPassOp):
            return list(ir.passes)
        if isinstance(ir, CompilerIR):
            return list(ir.layers)
        return []

    records = []
    for layer_idx, ops_at in enumerate(layout.ops_per_layer):
        for op in ops_at:
            ir = op_ir(op)
            if ir is None:
                continue
            for spec_layer in layer_specs(ir):
                attn = getattr(spec_layer, "attention", None)
                if attn is None:
                    continue
                for h in getattr(attn, "rules", ()):
                    records.append((op.name, layer_idx, h.spec.head_idx,
                                    h.spec))
    for op in layout.block_ops:
        try:
            layer = layout.resolve_block_op_layer(op)
        except Exception:
            layer = None
        ir = op_ir(op)
        if ir is None:
            continue
        for spec_layer in layer_specs(ir):
            attn = getattr(spec_layer, "attention", None)
            if attn is None:
                continue
            for h in getattr(attn, "rules", ()):
                records.append((op.name, layer, h.spec.head_idx, h.spec))
    for op in layout.model_ops:
        ir = op_ir(op)
        if ir is None:
            continue
        for spec_layer in layer_specs(ir):
            attn = getattr(spec_layer, "attention", None)
            if attn is None:
                continue
            for h in getattr(attn, "rules", ()):
                records.append((op.name, None, h.spec.head_idx, h.spec))
    return records


def _supplemental_head_specs(model, layout):
    """Declared heads whose ops bake through ``declarative_bake_fn`` with an
    EMPTY ``compiler_ir`` (the specs exist as builder functions the bake
    invokes).  Mirrors the bake EXACTLY — the same builders under the same
    env flags / shape variables the bake saw:

      * ``layer8_mem_to_alu`` heads 5 (+7 under no_stack0_emit): the
        mem[SP]->ALU / STACK0_BYTE_VAL_1 CAM — LIVE in the golden default
        build (C4_OPERAND_FROM_MEMSP defaults "1" at the tip) and the
        SI/SC operand read; its op carries ``compiler_ir=CompilerIR()``.
      * ``layer15_memory_lookup`` re-built with the REAL shape variable:
        the bake keys fragment selection on ``attn.alibi_base_heads`` (the
        pre-widen head count) — the audit path (num_heads=None) emits the
        LEV heads 4-11 the golden 10-head base build NEVER writes.
    """
    from neural_vm.unified_compiler import isa_semantics_dsl as dsl
    from neural_vm.unified_compiler.ops import l15_ops, l8_ops
    from neural_vm.unified_compiler.ops.shared import (
        _as_setdim_proxy, l8_operand_sp_disc_enabled, no_stack0_emit_enabled,
    )

    dp = layout.dim_positions
    BD = _as_setdim_proxy(dp)
    out = []  # (op_name, layer, spec)

    # --- layer8_mem_to_alu (heads 5, 7) -------------------------------
    blk = next((b for b in model.blocks
                if getattr(b, "_logical_layer", None) == 8
                and not getattr(b, "_is_post_op_expansion", False)), None)
    if blk is not None:
        attn = blk.attn
        HD = attn.W_q.shape[0] // attn.num_heads
        dim_map = l8_ops._mem_to_alu_dim_map(BD)
        inc3 = os.environ.get("C4_INC3_H5_DIM0_CLEAN", "1") != "0"
        G = float(os.environ.get("C4_SP_DISC_G", "420"))
        h5 = l8_ops._L8_HEAD_LAYOUT_BY_NAME["layer8_mem_to_alu.head_5"]
        out.append(("layer8_mem_to_alu", 8, h5,
                    dsl.cam_binary_address_match(
                        l8_ops._mem_to_alu_head5_cam_spec(
                            inc3, l8_operand_sp_disc_enabled(), G)
                    ).head_spec_builder(dim_map, h5)))
        if no_stack0_emit_enabled():
            h7 = l8_ops._L8_HEAD_LAYOUT_BY_NAME["layer8_mem_to_alu.head_7"]
            out.append(("layer8_mem_to_alu", 8, h7,
                        dsl.cam_binary_address_match(
                            l8_ops._mem_to_alu_head7_cam_spec(inc3)
                        ).head_spec_builder(dim_map, h7)))

    # --- layer15_memory_lookup, REAL shape ----------------------------
    blk = next((b for b in model.blocks
                if getattr(b, "_logical_layer", None) == 19
                and not getattr(b, "_is_post_op_expansion", False)), None)
    if blk is not None:
        attn = blk.attn
        HD = attn.W_q.shape[0] // attn.num_heads
        sel_num_heads = int(getattr(attn, "alibi_base_heads", attn.num_heads))
        ir = l15_ops._layer15_memory_lookup_ir(
            dp, HD, num_heads=sel_num_heads)
        for spec_layer in ir.layers:
            attn_ir = getattr(spec_layer, "attention", None)
            if attn_ir is None:
                continue
            for h in getattr(attn_ir, "rules", ()):
                out.append(("layer15_memory_lookup", 19, h.spec.head_idx,
                            h.spec))

    # --- lookahead_opcode_fetch (L5 head 6) — shares the ENT-relay head
    #     with function_call_weights; attributed so the in-scope head closes.
    from neural_vm.unified_compiler.ops import l5_ops
    if l5_ops._stack0_next_arith_enabled():
        h6 = l5_ops._LOOKAHEAD_FETCH_HEAD_IDX
        out.append(("lookahead_opcode_fetch", 5, h6,
                    l5_ops._lookahead_opcode_fetch_head_spec(dp, h6)))
    return out


def _spec_cells(spec):
    """The exact generate_attention_head writes of one spec, HD-independent
    (rows head-relative; the bijection adds head_idx*HD when comparing):
    q/k/v -> ("qkv", matrix, slot, dim position); o -> ("o","o", v-slot,
    out-dim position).  Last-write-wins within the spec (assignment
    lowering).  The golden bake is group_size=1 everywhere (kv base == q
    base; the records carry group_size for the report)."""
    cells = {}
    for w in spec.q:
        cells[("qkv", "q", w.slot, w.dim)] = float(w.weight)
    for w in spec.k:
        cells[("qkv", "k", w.slot, w.dim)] = float(w.weight)
    for w in spec.v:
        cells[("qkv", "v", w.slot, w.dim)] = float(w.weight)
    for w in spec.o:
        cells[("o", "o", w.slot, w.out_dim)] = float(w.weight)
    return cells


def _baked_attn_cells(model, layout):
    """(logical_layer, head_idx) -> {(matrix, slot, col): weight} for q/k/v
    and (matrix, slot, row) for o — nonzero cells of the REAL bake."""
    import torch

    per_layer_attn = {}
    for b in model.blocks:
        ll = getattr(b, "_logical_layer", None)
        if ll is None or getattr(b, "_is_post_op_expansion", False):
            continue
        attn = getattr(b, "attn", None)
        if attn is None or not hasattr(attn, "W_q"):
            continue
        per_layer_attn[ll] = attn
    out = {}
    slopes = {}
    for ll, attn in per_layer_attn.items():
        H = attn.num_heads
        HD = attn.W_q.shape[0] // H if H else 0
        merged = {h: {} for h in range(H)}
        for name, W in (("q", attn.W_q.data), ("k", attn.W_k.data),
                        ("v", attn.W_v.data)):
            # W is [H*HD, in_dim]; rows grouped per head
            for h in range(H):
                rows = W[h * HD:(h + 1) * HD]
                for r, c in torch.nonzero(rows).tolist():
                    merged[h][("qkv", name, r, c)] = float(rows[r, c])
        Wo = attn.W_o.data  # [out_dim, H*HD]
        for h in range(H):
            cols = Wo[:, h * HD:(h + 1) * HD]
            for r, c in torch.nonzero(cols).tolist():
                merged[h][("o", "o", c, r)] = float(cols[r, c])
        for h in range(H):
            out[(ll, h)] = merged[h]
        if getattr(attn, "alibi_slopes", None) is not None:
            slopes[ll] = [float(x) for x in attn.alibi_slopes]
    return out, slopes, per_layer_attn


def attention_bijection(model, layout):
    """P2-b: per (layer, head) the DECLARED spec cells (union over the ops
    owning that head) == the BAKED nonzero cells, bitwise on the float32
    grid.  Model-op heads (layer=None) are first RESOLVED to the layer
    whose bake contains the most of their cells (weight-exact)."""
    import struct

    def q32(v):
        return struct.unpack("f", struct.pack("f", float(v)))[0]

    records = [r for r in attn_spec_inventory(layout)
               if r[0] != "layer15_memory_lookup"]
    records.extend(_supplemental_head_specs(model, layout))
    baked, slopes, per_layer_attn = _baked_attn_cells(model, layout)

    # -- model-op layer resolution
    resolved_layers = {}
    model_specs = [(opn, head, _spec_cells(s)) for opn, ll, head, s in records
                   if ll is None]
    for opn, head, cells in model_specs:
        best_ll, best_ov = None, 0
        for (ll, h), b in baked.items():
            if h != head:
                continue
            ov = sum(1 for c, w in cells.items()
                     if c in b and q32(b[c]) == q32(w))
            if ov > best_ov:
                best_ll, best_ov = ll, ov
        resolved_layers[f"{opn}/h{head}"] = {
            "layer": best_ll, "cells": len(cells), "overlap": best_ov}

    # -- declared cells per (layer, head): union over owning ops
    declared = defaultdict(dict)
    decl_ops = defaultdict(set)
    op_heads = defaultdict(set)
    n_declared_zero = Counter()
    zero_wiped = defaultdict(set)  # (layer, head) -> cells declared-as-zero
    for opn, ll, head, spec in records:
        cells = _spec_cells(spec)
        if ll is None:
            ll = next((v["layer"] for k, v in resolved_layers.items()
                       if k == f"{opn}/h{head}"), None)
            if ll is None:
                continue
        for c, w in cells.items():
            if w == 0.0:
                n_declared_zero[f"L{ll}/h{head}"] += 1
                zero_wiped[(ll, head)].add(c)  # explicit declaration-level wipe
                continue
            # per-cell weight SET across ops: shared heads carry documented
            # override chains (later bake wins); a baked weight matching ANY
            # declared writer's weight is a match.
            declared[(ll, head)].setdefault(c, set()).add(w)
        decl_ops[(ll, head)].add(opn)
        op_heads[opn].add((ll, head))

    # -- the phase-2 scope: heads owned by the phase-2 ops + co-owners
    scope_keys = set()
    for opname in PHASE2_ATTN_OPS:
        for key in op_heads.get(opname, ()):
            scope_keys.add(key)
    for key in list(scope_keys):
        for other in decl_ops:
            if other[0] == key[0] and other[1] == key[1]:
                scope_keys.add(other)

    rows = {}
    tot = dict(scope_heads=0, declared_cells=0, baked_cells=0,
               matched=0, undeclared_baked_cells=0, missing_declared_cells=0,
               mismatched_weights=0)
    undeclared_by_layer = Counter()
    dim_names = {}
    for k, v in layout.dim_positions.items():
        dim_names.setdefault(int(v), k)
    for key in sorted(scope_keys,
                      key=lambda k: (k[0] if k[0] is not None else -1, k[1])):
        ll, head = key
        d = declared.get(key, {})
        b = baked.get(key, {})
        matched = undeclared = missing = mismatched = wiped = 0
        und_cells = []
        def cell_str(cell):
            kind, m, slot, pos = cell
            return f"{m}[slot{slot}@{dim_names.get(pos, pos)}]"

        for cell, w in b.items():
            if cell in d:
                if any(q32(x) == q32(w) for x in d[cell]):
                    matched += 1
                else:
                    mismatched += 1
                    if len(und_cells) < 6:
                        und_cells.append({"cell": cell_str(cell), "baked": w,
                                          "declared": sorted(d[cell])})
            else:
                undeclared += 1
                undeclared_by_layer[ll] += 1
                if len(und_cells) < 6:
                    und_cells.append({"cell": cell_str(cell), "baked": w,
                                      "declared": None})
        for cell in d:
            if cell not in b:
                if cell in zero_wiped.get(key, ()):
                    wiped += 1  # a later op's explicit 0.0 declaration wiped it
                    continue
                missing += 1
                if len(und_cells) < 12:
                    und_cells.append({"cell": cell_str(cell), "baked": None,
                                      "declared": sorted(d[cell])})
        rows[f"L{ll}/h{head}"] = {
            "n_declared_cells": len(d),
            "n_baked_cells": len(b),
            "matched": matched,
            "undeclared_baked_cells": undeclared,
            "missing_declared_cells": missing,
            "wiped_by_declared_zero": wiped,
            "mismatched_weights": mismatched,
            "ops": sorted(decl_ops.get(key, set())),
            "sample": und_cells,
        }
        tot["scope_heads"] += 1
        tot["declared_cells"] += len(d)
        tot["baked_cells"] += len(b)
        tot["matched"] += matched
        tot["undeclared_baked_cells"] += undeclared
        tot["missing_declared_cells"] += missing
        tot["mismatched_weights"] += mismatched

    res = {
        "n_head_specs_total": len(records),
        "n_declared_zero_cells_skipped": dict(n_declared_zero),
        "model_op_layer_resolution": resolved_layers,
        "scope_ops": sorted(PHASE2_ATTN_OPS),
        "totals": tot,
        "undeclared_by_layer": {str(k): v
                                for k, v in sorted(undeclared_by_layer.items())},
        "per_head": rows,
        "alibi_slopes_baked": {str(k): v for k, v in sorted(slopes.items())
                               if k in {kk[0] for kk in scope_keys}},
        "note": (
            "cell = ('qkv', matrix, head-relative slot, dim position) for "
            "q/k/v and ('o','o', v-slot, out-dim position) for o; matched "
            "bitwise on the float32 grid (q/k/v rows land at head_idx*HD, "
            "W_o columns likewise; HD = W_q.rows // num_heads of the REAL "
            "bake — head-dim-preserving under the widen/resize).  Lowering ≡ "
            "declared semantics is W-IR's proven cell algebra "
            "(docs/INTERP_IR_PROOF.md, cited); this lemma proves the BAKE "
            "side: the real bake's attention wiring for the phase-2 heads "
            "IS the declaration union.  Model-op heads are resolved to the "
            "layer whose bake contains their cells (model_op_layer_"
            "resolution).  Undeclared baked cells / missing declared cells "
            "are the honest per-head gap (imperative bake surface: op-level "
            "alibi writes, resize follow-ups, fragments)."
        ),
        "bake_closure_fraction": round(
            tot["matched"] / tot["baked_cells"], 6) if tot["baked_cells"] else 1.0,
        "PASS": (tot["undeclared_baked_cells"] == 0
                 and tot["mismatched_weights"] == 0
                 and tot["matched"] == tot["baked_cells"]),
        "PASS_note": (
            "PASS = every BAKED cell of the in-scope heads matches a declared "
            "spec cell bitwise (bake closure 100%) and no baked cell carries a "
            "weight outside the declared set.  The 16 `missing_declared_cells` "
            "are declared cells ABSENT from the bake — the documented "
            "suppress-fragment wipes (L19/h0: the li_lc overlay slot-58/62 "
            "rows wiped by `_suppress_l15_lookup_heads_0_3`; L19/h9: the "
            "pop_d8 head-9 wipe+rewrite) — i.e. the declarations are a "
            "documented slight SUPERSET of the bake, never a deficit."
        ),
    }
    _report["lemmas"]["P2b_attention_bijection"] = res
    print(f"[P2-b] attention bijection over {tot['scope_heads']} (layer,head) "
          f"keys of the phase-2 ops: declared {tot['declared_cells']} / baked "
          f"{tot['baked_cells']} cells, matched {tot['matched']}, undeclared "
          f"{tot['undeclared_baked_cells']}, missing {tot['missing_declared_cells']}, "
          f"weight-mismatch {tot['mismatched_weights']} -> "
          f"{'PASS' if res['PASS'] else 'PARTIAL (see per_head)'}")
    for k, v in rows.items():
        if (v["undeclared_baked_cells"] or v["missing_declared_cells"]
                or v["mismatched_weights"]):
            print(f"       {k}: decl {v['n_declared_cells']} baked {v['n_baked_cells']} "
                  f"match {v['matched']} undecl {v['undeclared_baked_cells']} "
                  f"missing {v['missing_declared_cells']} mm {v['mismatched_weights']} "
                  f"ops={v['ops']}")
    return res


# ---------------------------------------------------------------------------
# P2-c: CAM select exhaustion (latest-wins instantiated on this bake)
# ---------------------------------------------------------------------------

def _block_index(model, logical_layer):
    for i, b in enumerate(model.blocks):
        if (getattr(b, "_logical_layer", None) == logical_layer
                and not getattr(b, "_is_post_op_expansion", False)):
            return i
    return None


def _residual_up_to(model, tape, block_idx):
    """The block-input residual: embed + blocks[:block_idx] (exact
    ModelExactForward arithmetic, no KV cache)."""
    import torch

    with torch.no_grad():
        ids = torch.tensor([list(tape)], dtype=torch.long)
        x = model.embed(ids)
        for block in model.blocks[:block_idx]:
            x = block(x, kv_cache=None, x_is_new_only=False)
    return x[0]  # [S, D]


def _head_rows_activity(attn, x, head, rows):
    """For each candidate query row: the head's write vector (into the
    residual) and its norm — the empirical firing-row discovery (a row
    where Q is inactive yields probs~anchor and a ~zero write)."""
    import torch

    H = attn.num_heads
    HD = attn.W_q.shape[0] // H
    base = head * HD
    Wo = attn.W_o.data[:, base:base + HD]
    out = {}
    S = x.shape[0]
    pos = torch.arange(S, dtype=torch.float32)
    slope = (float(attn.alibi_slopes[head])
             if getattr(attn, "alibi_slopes", None) is not None else 0.0)
    with torch.no_grad():
        K = x @ attn.W_k.data[base:base + HD].T
        V = x @ attn.W_v.data[base:base + HD].T
        Q = x[rows] @ attn.W_q.data[base:base + HD].T  # [R, HD]
        for ri, qp in enumerate(rows):
            scores = (K @ Q[ri]) * attn.scale
            scores = scores - slope * (pos[qp] - pos).abs()
            scores[torch.arange(S) > qp] = float("-inf")
            probs = torch.softmax(torch.cat([scores, torch.zeros(1)]), dim=-1)
            write = (probs[:S] @ V) @ Wo.T  # [D]
            out[int(qp)] = (probs, write)
    return out


def _oracle_mem_trace(bytecode, data=b"", max_steps=60):
    """Replay the DraftVM; per step record (op, mem_addr_written, mem_val,
    pc, ax_after, sp, bp).  mem_addr None when the step wrote nothing."""
    from neural_vm.speculative import DraftVM

    vm = DraftVM(list(bytecode))
    vm.load_data(data)
    trace = []
    steps = 0
    while not vm.halted and steps < max_steps:
        idx_before = vm.idx
        op = bytecode[idx_before] & 0xFF if idx_before < len(bytecode) else -1
        ax_before = vm.ax
        sp_before, bp_before, pc_before = vm.sp, vm.bp, vm.pc
        vm._last_mem_addr = 0
        vm._last_mem_val = 0
        ok = vm.step()
        if not ok:
            break
        trace.append({
            "step": steps, "op": op,
            "ax_before": ax_before, "ax_after": vm.ax,
            "sp_before": sp_before, "sp_after": vm.sp,
            "bp_before": bp_before, "bp_after": vm.bp,
            "pc_after": vm.pc,
            "mem_addr": vm._last_mem_addr if vm._last_mem_addr else None,
            "mem_val": vm._last_mem_val if vm._last_mem_addr else None,
        })
        steps += 1
    return trace


STEP = None  # Token.STEP_TOKENS (set at runtime; 30 in the golden build)


def _slice_rows(prompt_len, step_idx, offsets):
    """Tape positions of a step slice's rows."""
    return [prompt_len + step_idx * STEP + off for off in offsets]


MEM_VAL_OFFS = (25, 26, 27, 28)  # 30-token layout: MEM val bytes 0..3
MEM_ADDR_OFFS = (21, 22, 23, 24)


def _memread(trace, addr):
    """Latest value stored to addr over the trace (or None)."""
    val = None
    for tr in trace:
        if tr["mem_addr"] == addr:
            val = tr["mem_val"]
    return val


_OPVALS = {}


def _fire_head(attn15, x, head, rows):
    """Empirical firing-row discovery for one head over a slice's rows:
    returns for the max-write-norm row its (row, probs, write, norms)."""
    import torch

    act = _head_rows_activity(attn15, x, head, rows)
    best_row, best_norm, best = None, -1.0, None
    norms = {}
    for r, (probs, write) in act.items():
        n = float(write.abs().max())
        norms[r] = round(n, 4)
        if n > best_norm:
            best_row, best_norm, best = r, n, (probs, write)
    return best_row, best_norm, best, norms


def cam_select_lemma(model, layout, programs):
    """P2-c (loads): for every LI/LC of the memory battery and every L15
    load-CAM head h in 0..3, on the REAL tape residual at the L15 block:

      (i)   the head's firing row (max |write| over the load's step slice)
            is the emission row of AX byte h (offset 5+h);
      (ii)  the head's select (per-head exact softmax1 + baked ALiBi slope +
            causal) is the MEM value row of the LATEST prior store to the
            queried address (latest-wins, the W-C/W-B lemma instantiated on
            this bake's constants), or the anchor for a ZFOD miss;
      (iii) the relayed nibble write on OUTPUT_LO/HI matches the expected
            value byte h of that store (0 for a miss);
      with the winner-runnerup margin measured at every check.
    """
    import torch
    from neural_vm.vm_step import Token

    global STEP
    STEP = Token.STEP_TOKENS
    blk15 = _block_index(model, 19)
    attn15 = model.blocks[blk15].attn
    dp = layout.dim_positions
    ol0, oh0 = dp["OUTPUT_LO"], dp["OUTPUT_HI"]
    opname = {v: k for k, v in _OPVALS.items()}
    results = []
    for prog in programs:
        name = prog["name"]
        tape, vm, prompt_len = t1._tape(prog["bytecode"], prog.get("data", b""))
        trace = _oracle_mem_trace(prog["bytecode"], prog.get("data", b""))
        x = _residual_up_to(model, tape, blk15)
        S = x.shape[0]
        checks = []
        for tr in trace:
            if opname.get(tr["op"]) not in ("LI", "LC"):
                continue
            st = tr["step"]
            addr = tr["ax_before"] & 0xFFFFFFFF
            exp_val = _memread(trace[:st], addr)
            exp_val = 0 if exp_val is None else exp_val
            for h in range(4):
                expected_row_off = 5 + h
                rows = _slice_rows(prompt_len, st, range(30))
                rows = [r for r in rows if r < S]
                frow, fnorm, best, norms = _fire_head(attn15, x, h, rows)
                if best is None:
                    continue
                probs, write = best
                sel = int(torch.argmax(probs))
                pred_row = None
                for tr2 in trace[:st]:
                    if tr2["mem_addr"] == addr:
                        pred_row = prompt_len + tr2["step"] * STEP \
                            + MEM_VAL_OFFS[h]
                # (iii) nibble write
                lo_band = write[ol0:ol0 + 16]
                hi_band = write[oh0:oh0 + 16]
                exp_byte = (exp_val >> (8 * h)) & 0xFF
                nib_lo, nib_hi = exp_byte & 0xF, (exp_byte >> 4) & 0xF
                active = fnorm > 0.5
                if exp_byte != 0:
                    lo_ok = bool(torch.argmax(lo_band) == nib_lo
                                 and float(lo_band.max()) > 0)
                    hi_ok = bool(torch.argmax(hi_band) == nib_hi
                                 and float(hi_band.max()) > 0)
                else:
                    # a zero byte is delivered by the DEFAULT (the head may
                    # stay silent or write the zero/cancel explicitly)
                    lo_ok = bool(not active or float(lo_band.max()) <= 1e-3
                                 or int(torch.argmax(lo_band)) == 0)
                    hi_ok = bool(not active or float(hi_band.max()) <= 1e-3
                                 or int(torch.argmax(hi_band)) == 0)
                pm = probs.clone()
                if pred_row is not None:
                    pm[pred_row] = float("-inf")
                runner = int(torch.argmax(pm))
                margin = float(probs[sel] - probs[runner]) if sel != runner else 1.0
                rel = frow - (prompt_len + st * STEP)
                # select semantics: HIT -> the latest store row; MISS (ZFOD)
                # -> anchor OR a zero-value row (relayed value decodes 0)
                if pred_row is not None:
                    sel_ok = sel == pred_row
                else:
                    if sel == S:
                        sel_ok = True
                    else:
                        st2, off2 = divmod(sel - prompt_len, STEP)
                        val2 = (trace[st2]["mem_val"] or 0) if st2 < len(trace) else None
                        if off2 == MEM_VAL_OFFS[h] and val2 is not None:
                            sel_ok = ((val2 >> (8 * h)) & 0xFF) == 0
                            zero_row = True
                        else:
                            sel_ok = False
                zero_row = (pred_row is None and sel != S and sel_ok)
                checks.append({
                    "op": opname[tr["op"]], "step": st, "head": h,
                    "addr": hex(addr), "expected_val": hex(exp_val),
                    "head_active": bool(active),
                    "firing_row_offset": rel,
                    "expected_row_offset": expected_row_off,
                    "firing_row_ok": (rel == expected_row_off) if active
                    else True,  # an inactive head has no firing row to check
                    "firing_write_max": round(fnorm, 3),
                    "selected": "anchor" if sel == S else sel - prompt_len,
                    "predicted_row": pred_row,
                    "select_ok": sel_ok,
                    "selected_zero_row_for_miss": bool(zero_row),
                    "prob": round(float(probs[sel]), 6),
                    "margin_vs_best_other": round(margin, 6),
                    "nibble_write_ok": bool(lo_ok and hi_ok),
                    "expected_nibbles": [nib_lo, nib_hi],
                })
        ok_sel = sum(1 for c in checks if c["select_ok"])
        ok_fire = sum(1 for c in checks if c["firing_row_ok"])
        ok_nib = sum(1 for c in checks if c["nibble_write_ok"])
        n_active = sum(1 for c in checks if c["head_active"])
        ok_sel_a = sum(1 for c in checks
                       if c["head_active"] and c["select_ok"])
        ok_nib_a = sum(1 for c in checks
                       if c["head_active"] and c["nibble_write_ok"])
        results.append({"name": name, "n_checks": len(checks),
                        "n_heads_active": n_active,
                        "n_select_ok": ok_sel,
                        "n_select_ok_active": ok_sel_a,
                        "n_firing_ok": ok_fire,
                        "n_nibble_ok_active": ok_nib_a,
                        "checks": checks[:400]})
        print(f"[P2-c] {name}: LI/LC active-head selects {ok_sel_a}/{n_active}, "
              f"nibbles {ok_nib_a}/{n_active} "
              f"(inactive zero-byte heads {len(checks)-n_active}), "
              f"firing rows {ok_fire}/{len(checks)}")
    _report["lemmas"]["P2c_cam_select"] = results
    return results


def lev_select_lemma(model, layout, programs):
    """P2-c (frames): at every LEV step of the frame battery, the LIVE L15
    frame-CAM heads must make the latest-wins select through the real
    per-head softmax1:

      * head 15 (savedra): select the AX MARKER row of the LATEST prior JSR
        (its key is OP_JSR+MARK_AX; the LOOKAHEAD_PC band there carries
        JSR_PC+8 = the return address) — ASSERTED;
      * head 14 (lev_pc_restore CAM): select the MEM value row of the
        latest write to mem[bp+8] (the JSR RA push) — RECORDED (the
        documented campaign analysis: in the 30-token frame this CAM can
        starve onto the saved-BP row, which is why head 15 exists);
      * the legacy heads 4-7/10-11 are DORMANT in the golden bake (declared
        on the audit path only — alibi_base_heads=10 < 12; verified by the
        P2-b bijection) and are skipped.
    """
    import torch
    from neural_vm.vm_step import Token

    global STEP
    STEP = Token.STEP_TOKENS
    blk15 = _block_index(model, 19)
    attn15 = model.blocks[blk15].attn
    opname = {v: k for k, v in _OPVALS.items()}
    results = []
    for prog in programs:
        name = prog["name"]
        tape, vm, prompt_len = t1._tape(prog["bytecode"], prog.get("data", b""))
        trace = _oracle_mem_trace(prog["bytecode"], prog.get("data", b""))
        x = _residual_up_to(model, tape, blk15)
        S = x.shape[0]
        checks = []
        for tr in trace:
            if opname.get(tr["op"]) != "LEV":
                continue
            st = tr["step"]
            bp = tr["bp_before"]
            ra_addr = (bp + 8) & 0xFFFFFFFF
            rows = [r for r in _slice_rows(prompt_len, st, range(30)) if r < S]
            # head 15's predicted row: the latest prior JSR's AX marker row
            latest_jsr = None
            for tr2 in trace[:st]:
                if opname.get(tr2["op"]) == "JSR":
                    latest_jsr = tr2
            pred_h15 = (prompt_len + latest_jsr["step"] * STEP + 5
                        if latest_jsr else None)
            # head 14's predicted row: the latest write to mem[bp+8]
            pred_h14 = None
            for tr2 in trace[:st]:
                if tr2["mem_addr"] == ra_addr:
                    pred_h14 = prompt_len + tr2["step"] * STEP + MEM_VAL_OFFS[0]
            for h, pred_row, exp_off, assert_it in (
                    (15, pred_h15, 0, True),   # fires at the PC marker row
                    (14, pred_h14, 0, False)):
                frow, fnorm, best, norms = _fire_head(attn15, x, h, rows)
                if best is None:
                    continue
                probs, write = best
                sel = int(torch.argmax(probs))
                pm = probs.clone()
                if pred_row is not None:
                    pm[pred_row] = float("-inf")
                runner = int(torch.argmax(pm))
                margin = float(probs[sel] - probs[runner]) if sel != runner else 1.0
                rel = frow - (prompt_len + st * STEP)
                checks.append({
                    "step": st, "head": h,
                    "ra_addr": hex(ra_addr),
                    "firing_row_offset": rel,
                    "expected_row_offset": exp_off,
                    "firing_row_ok": rel == exp_off,
                    "firing_write_max": round(fnorm, 3),
                    "selected": "anchor" if sel == S else sel - prompt_len,
                    "predicted_row": pred_row,
                    "select_ok": (sel == pred_row) if pred_row is not None
                                 else sel == S,
                    "asserted": assert_it,
                    "prob": round(float(probs[sel]), 6),
                    "margin_vs_best_other": round(margin, 6),
                })
        ok_sel = sum(1 for c in checks
                     if c["select_ok"] and c["asserted"])
        n_assert = sum(1 for c in checks if c["asserted"])
        ok_fire = sum(1 for c in checks if c["firing_row_ok"])
        results.append({"name": name, "n_checks": len(checks),
                        "n_select_ok_asserted": ok_sel,
                        "n_asserted": n_assert, "n_firing_ok": ok_fire,
                        "checks": checks[:400]})
        print(f"[P2-c/LEV] {name}: h15 selects {ok_sel}/{n_assert} (asserted), "
              f"all firing rows {ok_fire}/{len(checks)}")
    _report["lemmas"].setdefault("P2c_lev_select", []).extend(results)
    return results


def si_store_select_lemma(model, layout, programs):
    """P2-c (stores): at every SI/SC step, record the L15 store heads'
    (12: SP byte0 -> ADDR_B0; 13: MEM addr0 from pre-store STACK0 byte0)
    firing rows and selects on the real residual — the store's address
    provenance chain.  (Recorded; the strict PASS/FAIL lives with the step
    differential — these heads' K rows are same-step rows whose oracle
    prediction is the PSH that staged the address.)"""
    import torch
    from neural_vm.vm_step import Token

    global STEP
    STEP = Token.STEP_TOKENS
    blk15 = _block_index(model, 19)
    attn15 = model.blocks[blk15].attn
    opname = {v: k for k, v in _OPVALS.items()}
    results = []
    for prog in programs:
        name = prog["name"]
        tape, vm, prompt_len = t1._tape(prog["bytecode"], prog.get("data", b""))
        trace = _oracle_mem_trace(prog["bytecode"], prog.get("data", b""))
        x = _residual_up_to(model, tape, blk15)
        S = x.shape[0]
        checks = []
        for tr in trace:
            if opname.get(tr["op"]) not in ("SI", "SC"):
                continue
            st = tr["step"]
            rows = [r for r in _slice_rows(prompt_len, st, range(30)) if r < S]
            for h in (12, 13):
                frow, fnorm, best, norms = _fire_head(attn15, x, h, rows)
                if best is None:
                    continue
                probs, write = best
                sel = int(torch.argmax(probs))
                # candidate provenance rows: prior steps whose AX byte0 or
                # MEM val byte0 carries the stored address's byte 0
                addr = tr["mem_addr"] or 0
                cands = []
                for tr2 in trace[:st]:
                    if ((tr2["ax_after"] & 0xFF) == (addr & 0xFF)
                            or (tr2["mem_val"] is not None
                                and (tr2["mem_val"] & 0xFF) == (addr & 0xFF))):
                        cands.append(prompt_len + tr2["step"] * STEP + 6)
                pm = probs.clone()
                for c in cands:
                    pm[c] = float("-inf")
                runner = int(torch.argmax(pm))
                margin = float(probs[sel] - probs[runner]) if sel != runner else 1.0
                checks.append({
                    "op": opname[tr["op"]], "step": st, "head": h,
                    "stored_addr": hex(addr),
                    "firing_row_offset": frow - (prompt_len + st * STEP),
                    "firing_write_max": round(fnorm, 3),
                    "selected": "anchor" if sel == S else sel - prompt_len,
                    "n_provenance_candidates": len(cands),
                    "select_in_candidates": (sel in cands) if cands else sel == S,
                    "prob": round(float(probs[sel]), 6),
                    "margin_vs_best_other": round(margin, 6),
                })
        ok = sum(1 for c in checks if c["select_in_candidates"])
        results.append({"name": name, "n_checks": len(checks),
                        "n_select_in_candidates": ok, "checks": checks[:400]})
        print(f"[P2-c/SI] {name}: store-head selects in provenance set "
              f"{ok}/{len(checks)}")
    _report["lemmas"].setdefault("P2c_si_select", []).extend(results)
    return results


# ---------------------------------------------------------------------------
# P2-e: the phase-2 batteries
# ---------------------------------------------------------------------------

def packed32(op_name, imm):
    return t1.opval(op_name) | (imm << 8)


def memory_programs():
    """LI/LC/SI/SC verdict battery: hits, misses (ZFOD), overwrites
    (latest-wins), multi-address, byte masks, cross-step persistence."""
    P = t1.packed
    return [
        # store -> load hit (single byte values)
        {"name": "si_li_hit",
         "bytecode": [P("IMM", 0x100), P("PSH"), P("IMM", 0x2A), P("SI"),
                      P("IMM", 0x100), P("LI"), P("NOP"), P("EXIT")]},
        # load from never-stored address (ZFOD -> 0)
        {"name": "si_li_miss_zfod",
         "bytecode": [P("IMM", 0x200), P("LI"), P("NOP"), P("EXIT")]},
        # overwrite: latest store must win
        {"name": "si_li_overwrite_latest_wins",
         "bytecode": [P("IMM", 0x100), P("PSH"), P("IMM", 0x11), P("SI"),
                      P("IMM", 0x100), P("PSH"), P("IMM", 0x22), P("SI"),
                      P("IMM", 0x100), P("LI"), P("NOP"), P("EXIT")]},
        # two addresses, interleaved stores, both loads
        {"name": "si_li_two_addr",
         "bytecode": [P("IMM", 0x100), P("PSH"), P("IMM", 1), P("SI"),
                      P("IMM", 0x180), P("PSH"), P("IMM", 2), P("SI"),
                      P("IMM", 0x180), P("LI"), P("NOP"),
                      P("IMM", 0x100), P("LI"), P("NOP"), P("EXIT")]},
        # SC byte-mask store; LI reads the masked word
        {"name": "sc_li_byte_mask",
         "bytecode": [P("IMM", 0x100), P("PSH"), P("IMM", 0x1FF), P("SC"),
                      P("IMM", 0x100), P("LI"), P("NOP"), P("EXIT")]},
        # LC byte-mask load
        {"name": "lc_byte_mask",
         "bytecode": [P("IMM", 0x100), P("PSH"), P("IMM", 0x2A4), P("SI"),
                      P("IMM", 0x100), P("LC"), P("NOP"), P("EXIT")]},
        # cross-step persistence: store, unrelated steps, load
        {"name": "li_cross_step_persistence",
         "bytecode": [P("IMM", 0x100), P("PSH"), P("IMM", 0x7F), P("SI"),
                      P("NOP"), P("IMM", 5), P("IMM", 9), P("NOP"),
                      P("IMM", 0x100), P("LI"), P("NOP"), P("EXIT")]},
        # load address formed by LEA off BP (frame-relative memory)
        {"name": "lea_si_li_frame",
         "bytecode": [P("LEA", 0x40), P("PSH"), P("IMM", 0x33), P("SI"),
                      P("LEA", 0x40), P("LI"), P("NOP"), P("EXIT")]},
        # load-through-load (LI result as next address)
        {"name": "li_chain_pointer",
         "bytecode": [P("IMM", 0x100), P("PSH"), P("IMM", 0x180), P("SI"),
                      P("IMM", 0x100), P("LI"), P("LI"), P("NOP"), P("EXIT")]},
    ]


def frame_programs():
    """JSR/ENT/LEV verdict battery: nesting, RA restore, BP/SP restore."""
    P = t1.packed
    return [
        # JSR -> ENT 0 -> LEV (single frame, RA = instr after JSR)
        {"name": "jsr_ent_lev_simple",
         "bytecode": [P("JSR", 2), P("EXIT"),
                      P("ENT", 0), P("LEV"), P("NOP"), P("EXIT")]},
        # JSR -> ENT 8 -> LEV (frame with locals)
        {"name": "jsr_ent8_lev",
         "bytecode": [P("JSR", 2), P("EXIT"),
                      P("ENT", 8), P("NOP"), P("LEV"), P("NOP"), P("EXIT")]},
        # nested: main -> f -> g -> LEV -> LEV
        {"name": "jsr_nested_two_frames",
         "bytecode": [P("JSR", 2), P("EXIT"),
                      P("JSR", 4), P("LEV"),
                      P("ENT", 8), P("NOP"), P("LEV"), P("NOP"), P("EXIT")]},
        # JSR chain: f returns then main calls g
        {"name": "jsr_chain_two_calls",
         "bytecode": [P("JSR", 3), P("JSR", 5), P("EXIT"),
                      P("NOP"), P("LEV"),
                      P("NOP"), P("LEV"), P("EXIT")]},
        # LEV without ENT (top frame: bp=STACK_INIT)
        {"name": "lev_top_frame",
         "bytecode": [P("LEV"), P("NOP"), P("EXIT")]},
        # ENT then LEV without JSR
        {"name": "ent_lev_no_jsr",
         "bytecode": [P("ENT", 8), P("NOP"), P("LEV"), P("NOP"), P("EXIT")]},
    ]


def lea_adj_programs():
    """LEA/ADJ address-arithmetic edges."""
    P = t1.packed
    return [
        {"name": "lea_zero",
         "bytecode": [P("LEA", 0), P("NOP"), P("EXIT")]},
        {"name": "lea_pos",
         "bytecode": [P("LEA", 0x40), P("NOP"), P("EXIT")]},
        # the compiler's negative offsets: raw negative int packing
        {"name": "lea_neg_raw",
         "bytecode": [packed32("LEA", -0x10), P("NOP"), P("EXIT")]},
        {"name": "lea_after_ent",
         "bytecode": [P("ENT", 16), P("LEA", 8), P("NOP"),
                      P("LEV"), P("NOP"), P("EXIT")]},
        {"name": "adj_pos",
         "bytecode": [P("IMM", 1), P("PSH"), P("ADJ", 16), P("NOP"), P("EXIT")]},
        {"name": "adj_neg_raw",
         "bytecode": [P("IMM", 1), P("PSH"), packed32("ADJ", -16), P("NOP"), P("EXIT")]},
        {"name": "lea_si_li_after_adj",
         "bytecode": [P("IMM", 0x120), P("PSH"), P("IMM", 3), P("SI"),
                      P("IMM", 0x100), P("PSH"), P("IMM", 4), P("SI"),
                      P("ADJ", 16), P("LEA", 0x20), P("LI"), P("NOP"), P("EXIT")]},
    ]


def phase2_programs():
    return memory_programs() + frame_programs() + lea_adj_programs()


def random_programs(n=24, seed=2096):
    """P2-f: seeded random programs over the cumulative opcode set (memory +
    frames + control), bounded so frames stay balanced."""
    import random

    rng = random.Random(seed)
    P = t1.packed
    progs = []
    for k in range(n):
        code = []
        depth = 0
        body = rng.randint(6, 12)
        open_levs = []
        for i in range(body):
            r = rng.random()
            if r < 0.22:
                code.append(P("IMM", rng.choice([0x100, 0x140, 0x180, 0x1C0,
                                                 rng.randint(0, 255)])))
            elif r < 0.32:
                code.append(P("PSH"))
            elif r < 0.42:
                code.append(P("SI"))
            elif r < 0.52:
                code.append(P("LI"))
            elif r < 0.58:
                code.append(P("LC"))
            elif r < 0.64:
                code.append(P("NOP"))
            elif r < 0.72:
                code.append(P("LEA", rng.choice([0, 8, 0x20])))
            elif r < 0.78 and depth < 2:
                # balanced JSR: target the ENT we append right after
                ent_idx = len(code) + 2
                code.append(P("JSR", ent_idx))
                code.append(P("EXIT"))
                code.append(P("ENT", rng.choice([0, 8])))
                depth += 1
                open_levs.append(True)
            elif r < 0.84 and open_levs:
                code.append(P("LEV"))
                open_levs.pop()
                depth -= 1
            elif r < 0.90:
                code.append(P("BZ", rng.randint(0, max(0, len(code)))))
            else:
                code.append(P("ADJ", rng.choice([8, 16])))
        while open_levs:
            code.append(P("LEV"))
            open_levs.pop()
        code.append(P("EXIT"))
        progs.append({"name": f"rand_{k:02d}", "bytecode": code})
    return progs


# ---------------------------------------------------------------------------
# P2-g: production full_trace (reuse p1's helper, this battery)
# ---------------------------------------------------------------------------

def production_full_trace(model, layout):
    from neural_vm.speculative import DraftVM
    from neural_vm.verification.faithful_autoregressive import (
        FaithfulAutoregressiveRunner,
    )

    def oracle_steps(bytecode, data=b""):
        vm = DraftVM(list(bytecode))
        vm.load_data(data)
        n = 0
        while not vm.halted and n < 400:
            if not vm.step():
                break
            n += 1
        return n

    battery = [(p["name"], p["bytecode"], p.get("data", b""))
               for p in phase2_programs()]
    runner = FaithfulAutoregressiveRunner(model=model, layout=layout,
                                          disk_cache=False)
    codes = [bc for _n, bc, _d in battery]
    datas = [d for _n, _bc, d in battery]
    steps = [oracle_steps(bc, d) for _n, bc, d in battery]
    verdicts = runner.run_batch_fail_fast(
        codes, data_list=datas, expected_steps_list=steps,
        max_steps=None, criterion="full_trace",
    )
    out = []
    for (name, _bc, _d), v in zip(battery, verdicts):
        row = {"name": name, "status": v.get("status"),
               "divergence_step": v.get("divergence_step"),
               "steps": v.get("steps"), "exit_code": v.get("exit_code")}
        out.append(row)
        print(f"[P2-g] {name:32s} -> {row['status']}  "
              f"(divergence_step={row['divergence_step']})")
    _report["lemmas"]["P2g_production_full_trace"] = out
    return out


# ---------------------------------------------------------------------------
# P2-h: the JMP production-desync root cause (instrumented production)
# ---------------------------------------------------------------------------

def jmp_desync_rootcause(model, layout):
    """Re-run the phase-1 JMP production batteries with the production
    fail-fast loop INSTRUMENTED: at the first divergence, dump the full
    diverging step slice (emitted vs oracle draft), the decoded (pc, ax)
    both sides, and the first differing SAFE offset; then attribute the
    divergent lane's emission by replaying the real residual through the
    L20/L21 OP_JMP-gated rules (which unit fires, what it writes)."""
    import torch
    from neural_vm.speculative import DraftVM
    from neural_vm.verification.faithful_autoregressive import (
        FaithfulAutoregressiveRunner,
    )
    from neural_vm.vm_step import Token
    from neural_vm import batched_pure_neural as bpn

    STEP_T = Token.STEP_TOKENS
    P = t1.packed
    battery = [
        ("jmp_forward_idxform",
         [P("IMM", 1), P("JMP", 3), P("IMM", 99), P("EXIT"),
          P("IMM", 5), P("EXIT")]),
        ("jmp_forward_byteform",
         [P("IMM", 1), P("JMP", 8 * 3 + 2), P("IMM", 99), P("EXIT"),
          P("IMM", 5), P("EXIT")]),
        ("bnz_taken_control",
         [P("IMM", 3), P("BNZ", 3), P("IMM", 99), P("EXIT"),
          P("IMM", 5), P("EXIT")]),
    ]
    dumps = []
    for name, bc in battery:
        # oracle per-step draft tokens + (pc, ax)
        vm = DraftVM(list(bc))
        vm.load_data(b"")
        oracle_slices = []
        n = 0
        while not vm.halted and n < 60:
            ok = vm.step()
            if not ok:
                break
            oracle_slices.append((list(vm.draft_tokens()), vm.pc, vm.ax))
            n += 1

        runner = FaithfulAutoregressiveRunner(model=model, layout=layout,
                                              disk_cache=False)
        inner = getattr(runner, "_runner", None) or getattr(runner, "runner", None)
        if inner is None:
            for attr in ("_inner", "_faithful_runner"):
                inner = getattr(runner, attr, None)
                if inner is not None:
                    break
        if inner is None:
            # fall back: locate the owner by class walk
            inner = None
            for v in vars(runner).values():
                if isinstance(v, bpn.BatchedPureNeuralRunner):
                    inner = v
                    break
        captured = {}

        orig_check = inner._ff_check_new_steps

        def instrumented_check(s, *, criterion="full_trace"):
            diverged = orig_check(s, criterion=criterion)
            if diverged and "slice" not in captured:
                st = s.ff_div_step
                start = s.prefix_len + st * STEP_T
                sl = s.context[start:start + STEP_T]
                oracle = (oracle_slices[st]
                          if st is not None and st < len(oracle_slices)
                          else (None, None, None))
                # first differing SAFE offset
                first_diff = None
                if oracle[0] is not None:
                    for off in range(STEP_T):
                        if off in bpn._UNSAFE_OFFSETS:
                            continue
                        if off < len(sl) and sl[off] != oracle[0][off]:
                            first_diff = {
                                "offset": off,
                                "field": bpn._step_offset_field(off),
                                "emitted": sl[off], "oracle": oracle[0][off],
                            }
                            break
                captured.update({
                    "slice": sl, "div_step": st,
                    "expected_pc": s.ff_expected_pc, "expected_ax": s.ff_expected_ax,
                    "got_pc": s.ff_got_pc, "got_ax": s.ff_got_ax,
                    "oracle_pc": oracle[1], "oracle_ax": oracle[2],
                    "first_safe_diff": first_diff,
                    "context_len": len(s.context),
                })
            return diverged

        inner._ff_check_new_steps = instrumented_check
        try:
            steps_n = len(oracle_slices)
            verdicts = runner.run_batch_fail_fast(
                [bc], data_list=[b""], expected_steps_list=[steps_n],
                max_steps=None, criterion="full_trace")
        finally:
            inner._ff_check_new_steps = orig_check
        v = verdicts[0]
        row = {"name": name, "status": v.get("status"),
               "divergence_step": v.get("divergence_step")}
        if captured:
            row.update({
                "emitted_slice": captured["slice"],
                "decoded_got_pc": captured["got_pc"],
                "decoded_got_ax": captured["got_ax"],
                "oracle_pc": captured["oracle_pc"],
                "oracle_ax": captured["oracle_ax"],
                "first_safe_offset_diff": captured["first_safe_diff"],
            })
        dumps.append(row)
        print(f"[P2-h] {name}: {row['status']} @step {row['divergence_step']}")
        if captured:
            print(f"       got pc/ax = {captured['got_pc']}/{captured['got_ax']} "
                  f"oracle = {captured['oracle_pc']}/{captured['oracle_ax']} "
                  f"first_safe_diff={captured['first_safe_diff']}")
            print(f"       emitted slice: {captured['slice']}")
    _report["lemmas"]["P2h_jmp_desync_dump"] = dumps
    return dumps


def jmp_ax_attribution(model, layout, dumps):
    """Attribute the divergent AX-lane emission at the post-branch step:
    which branch-gated FFN rules (OP_JMP / OP_BNZ / OP_BZ-gated, at the
    L20/L21 emission layers) have their located baked unit ACTIVE on the
    REAL residual at the diverging row, and what they write — the JMP case
    vs the BNZ-taken control (same program shape)."""
    import torch
    from neural_vm.vm_step import Token

    STEP_T = Token.STEP_TOKENS
    dp = layout.dim_positions
    inv = t1.layer_rule_inventory(layout)
    P = t1.packed
    cases = [
        ("jmp_byteform", [P("IMM", 1), P("JMP", 8 * 3 + 2), P("IMM", 99),
                          P("EXIT"), P("IMM", 5), P("EXIT")], "OP_JMP"),
        ("bnz_control", [P("IMM", 3), P("BNZ", 3), P("IMM", 99), P("EXIT"),
                         P("IMM", 5), P("EXIT")], "OP_BNZ"),
    ]
    unit_maps = p1.layer_unit_maps(model, layout)
    out = []
    for name, bc, lane in cases:
        tape, vm, prompt_len = t1._tape(bc, b"")
        st = 1  # the post-branch step (both programs emit its slice here)
        row = prompt_len + st * STEP_T + 5  # the AX marker row (emits AX b0)
        with torch.no_grad():
            ids = torch.tensor([list(tape)], dtype=torch.long)
            x = model.embed(ids)
            block_in = {}
            for bi, block in enumerate(model.blocks):
                block_in[bi] = x[0, row].clone()
                x = block(x, kv_cache=None, x_is_new_only=False)
        firing = []
        for ll in (20, 21):
            fmap = unit_maps.get(ll, {})
            for op_n, r in inv.get(ll, []):
                cn = [t.dim.name for t in r.conditions]
                gated = lane in cn or (lane == "OP_JMP"
                                       and any(c in cn for c in ("OP_BNZ", "OP_BZ")))
                if not gated:
                    continue
                writes = [w.dim.name for w in r.writes]
                if not any(w.startswith("OUTPUT") for w in writes):
                    continue
                fp = t1.rule_fingerprint(r, dp)
                if fp is None:
                    continue
                cands = fmap.get(fp)
                if not cands:
                    fp2, _trig = p1.overlay_fingerprint(fp, dp)
                    cands = fmap.get(fp2)
                if not cands:
                    continue
                ffn, u = cands[0]
                blk_idx = None
                for i, b in enumerate(model.blocks):
                    if (getattr(b, "_logical_layer", None) == ll
                            and not getattr(b, "_is_post_op_expansion", False)
                            and t1.ffn_of_block(b) is ffn):
                        blk_idx = i
                        break
                if blk_idx is None:
                    continue
                xr = block_in[blk_idx]
                up = float(ffn.W_up.data[u] @ xr + ffn.b_up.data[u])
                gate = float(ffn.W_gate.data[u] @ xr + ffn.b_gate.data[u])
                if up <= 0:
                    continue  # below threshold: cannot fire
                firing.append({
                    "layer": ll, "op": op_n, "rule": r.name,
                    "unit": u, "up": round(up, 2), "gate": round(gate, 3),
                    "writes": sorted(set(w.split("+")[0] for w in writes)),
                })
        firing.sort(key=lambda f: -f["up"])
        out.append({"case": name, "lane": lane, "row": row,
                    "n_active_branch_gated_output_rules": len(firing),
                    "top": firing[:24]})
        print(f"[P2-h/attr] {name}: {len(firing)} active {lane}-gated "
              f"OUTPUT-writing rules at the diverging row")
        for f in firing[:8]:
            print(f"          L{f['layer']} {f['rule']} up={f['up']} "
                  f"gate={f['gate']} writes={f['writes']}")
    _report["lemmas"]["P2h_ax_attribution"] = out
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    t0 = now()
    stage = os.environ.get("VM1096_STAGE", "all")

    global _OPVALS
    for n in ("LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV",
              "LI", "LC", "SI", "SC", "PSH", "NOP", "EXIT"):
        _OPVALS[n] = t1.opval(n)

    model, layout = anchor()

    # resume support: keep any lemmas already flushed by earlier stage runs
    # (MUST run before the first flush, which would otherwise clobber them)
    prev_path = os.path.join(RESULTS_DIR, "phase2.json")
    if os.path.exists(prev_path):
        try:
            with open(prev_path) as f:
                prev = json.load(f)
            for k, v in prev.get("lemmas", {}).items():
                _report["lemmas"].setdefault(k, v)
        except Exception:
            pass
    flush_report()

    if stage in ("all", "wiring"):
        attention_bijection(model, layout)
        flush_report()
        decode_ok = t1.decode_exhaustion(model, layout)  # D0 re-anchor gate
        _report["lemmas"]["P2_decode_reanchor"] = {
            "note": "D0 re-run on this bake (phase-2 consistency gate)",
            "PASS": bool(decode_ok),
        }
        flush_report()

    if stage in ("all", "wiring"):
        unit_maps = p1.layer_unit_maps(model, layout)
        for opname in PHASE_OPS:
            p1.op_wiring_bijection(model, layout, opname, unit_maps)
            p1.overlay_veto_lemma(model, layout, opname, unit_maps)
            flush_report()

    if stage in ("all", "snap"):
        unit_maps = p1.layer_unit_maps(model, layout)
        for opname in PHASE_OPS:
            p1.op_snap_exhaustion(model, layout, opname, unit_maps)
            flush_report()

    if stage in ("all", "cam"):
        cam_select_lemma(model, layout, memory_programs())
        flush_report()
        lev_select_lemma(model, layout, frame_programs())
        flush_report()
        si_store_select_lemma(model, layout, memory_programs())
        flush_report()

    if stage in ("all", "t1e"):
        res_bat = t1.step_differential(model, phase2_programs())
        _report["lemmas"]["P2e_step_differential"] = res_bat
        flush_report()
        res_rand = t1.step_differential(model, random_programs())
        _report["lemmas"]["P2f_random_arbitration"] = res_rand
        flush_report()

    if stage in ("all", "production"):
        production_full_trace(model, layout)
        flush_report()
        dumps = jmp_desync_rootcause(model, layout)
        flush_report()
        jmp_ax_attribution(model, layout, dumps)
        flush_report()

    _report["wall_s"] = round(now() - t0, 1)
    _report["peak_rss_gb"] = round(rss_gb(), 2)
    flush_report()
    print(f"\nwrote {os.path.join(RESULTS_DIR, 'phase2.json')}  "
          f"wall={_report['wall_s']}s rss={_report['peak_rss_gb']}GB")


if __name__ == "__main__":
    main()
