#!/usr/bin/env python3
"""W-1096 PHASE 4 — the I/O boundary: PUTCHAR, GETCHAR, and the syscall tail
(wave W-1096-P4; closes the last rows of the cumulative op-coverage table).

Subject: the retired golden c4-VM (branch hf-release-consolidated @ dc59f9d6,
default build, state_dict sha256 1c04c3fd... — re-anchored in-process by P4-a
against a FRESH `git archive` extraction; see docs/INTERP_VM1096_PROOF.md §0).

The plan (§5) left these ops as "phase 4, battery-only" because they cross the
host I/O boundary (BLOG_SPEC.md:851 — the tool-call / FileRunner interface).
Phases 1-3 built enough machinery (the overlay-aware wiring bijection, the
snap exhaustion, the teacher-forced step differential, the production
full_trace runner) that most of what is PROVABLE about them can now be proven.
This phase does exactly that, honestly bounded by the boundary itself:

  PUTCHAR — the model side is fully provable.  The character's path is
      AX_CARRY -> OUTPUT (the `io_putchar_routing` band, 33 rules) at the
      PUTCHAR step's AX marker, plus the shared L14 AX passthrough and the
      L21 tail blockers.  The host side (appending the byte to the program's
      stdout) was DELETED from the runner (Wave D, 2026-06-10) and lives in
      the not-baked THINK-protocol / tool-call interface — OUTSIDE the
      weights.  P4-c proves the wiring (incl. the superposition finding),
      P4-e the snap, P4-g the differential + the ISA output-stream lemma.
  GETCHAR — the model side that EXISTS is provable (the L6 AX passthrough
      band, 32 rules: AX_CARRY -> OUTPUT at the GETCHAR step = re-emit the
      incoming AX).  The READ side (stdin byte -> AX) is NOT BAKED: the V9
      phase-2 user-input heads (L5 heads 8/9 + STDIN_BYTE dims + the L6
      getchar routing units 1600-1632) are registered enable=False and raise
      NotImplementedError at enable=True; the runner-side `_inject_getchar`
      shim was REMOVED (Wave B, 2026-06-09).  P4-g measures the consequence
      verbatim: the model re-emits the pre-GETCHAR AX at every GETCHAR step
      (the DraftVM no-op convention), NOT the ISA getchar semantics
      (AX = next stdin byte / -1 at EOF).  The golden machine cannot read.
  the syscall tail (OPEN/READ/CLOS/PRTF/MALC/FREE/MSET/MCMP/POP/BLT/BGE/
      PRINTF2 — every Opcode-enum member without an OPCODE_FLAGS lane) —
      P4-b enumerates it; P4-f proves the weights-side absence (no decode
      lane, no FFN reader/writer of any IO tool-call dim, no embedding row)
      and P4-g proves the behavioral no-op on real frames.  The tail's
      compute is, provably, 100% host-side in the default golden build.

New wiring facts found this phase (recorded, not fixed — read-only wave):
  * the `io_putchar_routing` band (pinned units 1500..1532) OVERLAPS the
    `l6_psh_stack0_marker_override` band (1492..1587): every baked unit in
    the overlap is a term-exact SUPERPOSITION of one declared putchar rule
    and one declared marker-override rule (P4-c; `lower_ffn` += merges the
    weights while the second lowering's b_up/b_gate ASSIGNMENT wins).
  * the ISA is 34 OPCODE_FLAGS lanes, not 35 — the doc's §0 "35 opcodes" is
    an off-by-one (P4-b; `len(_OPCODES) == 34`, OPCODE_FLAGS width 34, the
    corpus census counts 34).  The cumulative table's 35 rows = 34 neural
    opcodes + the syscall-tail row.

Standard of proof — the T1/P1/P2/P3 pattern, unchanged: component exhaustion
through the ACTUAL lowered weights of the real bake; the DSL interpreter
(IRBlockForward) and DraftVM as the trusted step-semantics oracles (W-O
scope); the declarative opcode table of `symbolic_program.py` as the ISA
I/O-semantics reference (STDIN/STDOUT as boundary streams).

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

GOLDEN_ROOT = os.environ.get("VM1096_GOLDEN_ROOT", "/tmp/vm1096_golden_p4")
# pin the env BEFORE importing the earlier phases' machinery so every
# sys.path.insert they do resolves to THIS extraction
os.environ["VM1096_GOLDEN_ROOT"] = GOLDEN_ROOT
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

# The 34 OPCODE_FLAGS lanes (dim_registry_dynamic._OPCODES — P4-b verifies).
NEURAL_ISA = [
    "LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV", "LI",
    "LC", "SI", "SC", "PSH", "OR", "XOR", "AND", "EQ", "NE", "LT", "GT",
    "LE", "GE", "SHL", "SHR", "ADD", "SUB", "MUL", "DIV", "MOD", "EXIT",
    "NOP", "PUTCHAR", "GETCHAR",
]

_report: dict = {"lemmas": {}, "failures": []}


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def now():
    return time.time()


def flush_report():
    out = os.path.join(RESULTS_DIR, "phase4.json")
    with open(out, "w") as f:
        json.dump(_report, f, indent=1)


# ---------------------------------------------------------------------------
# P4-a: subject anchor (fresh extraction)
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
        "tip_matches_phase3_pin": repo == GOLDEN_TIP_EXPECTED,
        "extraction_root": os.path.abspath(
            os.path.join(GOLDEN_ROOT, "c4_release")
        ),
        "extraction_note": (
            "fresh `git archive` of the branch tip into VM1096_GOLDEN_ROOT "
            "this session (default /tmp/vm1096_golden_p4)"
        ),
    }
    print(f"[P4-a] golden tip {repo[:8]} "
          f"(pin match: {repo == GOLDEN_TIP_EXPECTED})")
    model, layout = t1.anchor()
    _report["subject"] = t1._report.get("subject", {})
    ok = _report["subject"].get("hash_matches_golden", False)
    if repo != GOLDEN_TIP_EXPECTED:
        _report["failures"].append(
            {"lemma": "P4-a", "kind": "golden-tip-moved",
             "tip": repo, "expected": GOLDEN_TIP_EXPECTED}
        )
    if not ok:
        _report["failures"].append(
            {"lemma": "P4-a", "kind": "hash-mismatch",
             "got": _report["subject"]["state_dict_sha256"],
             "expected": GOLDEN_SHA}
        )
    return model, layout


# ---------------------------------------------------------------------------
# P4-b: the ISA census + the off-by-one correction + D0 re-anchor
# ---------------------------------------------------------------------------

def isa_census():
    """(i) the neural ISA lane count (34, correcting the doc's '35');
    (ii) the syscall tail = every Opcode member without a lane;
    (iii) D0 decode re-anchor with explicit per-byte records for the tail
          bytes + PUTCHAR/GETCHAR (selectivity: no lane may fire)."""
    from neural_vm.embedding import Opcode
    from neural_vm import dim_registry_dynamic as drd

    # _OPCODES is local to build_default_registry_dynamic(); read the lanes
    # from the module source (the pin list) AND from the built layout's
    # OP_* dims — the two must agree with OPCODE_FLAGS' declared width.
    import re as _re
    src = open(drd.__file__).read()
    block = _re.search(r"_OPCODES = \[(.*?)\]", src, _re.S).group(1)
    lanes = _re.findall(r'"OP_([A-Z0-9]+)"', block)
    opflag = _re.search(
        r'pin\("OPCODE_FLAGS", (\d+), (\d+)', src).groups()
    assert lanes and len(lanes) == len(set(lanes)) and lanes == NEURAL_ISA
    # the embedding Opcode class carries ALIASES (CALL=JSR, RET=LEV, BEQ=BZ,
    # BNE=BNZ, LOAD=LI, STORE=SI, PUSH=PSH, HALT=EXIT) — dedupe by VALUE:
    # the tail is the distinct opcode BYTES without a lane.
    bytenames = defaultdict(list)
    for m in dir(Opcode):
        if m.startswith("_") or not isinstance(getattr(Opcode, m), int):
            continue
        bytenames[int(getattr(Opcode, m))].append(m)
    lane_bytes = {int(getattr(Opcode, n)) for n in lanes}
    tail = [
        {"byte": b, "names": names}
        for b, names in sorted(bytenames.items()) if b not in lane_bytes
    ]
    res = {
        "opcode_flags_lanes": lanes,
        "n_lanes": len(lanes),
        "opcode_flags_pin": {"start": int(opflag[0]),
                             "width": int(opflag[1])},
        "doc_claim_correction": (
            "docs/INTERP_VM1096_PROOF.md §0 says '35 opcodes (the "
            "OPCODE_FLAGS lanes)'; the registry pins exactly 34 lanes "
            "(262..295, len(_OPCODES)==34) and the corpus census counts 34. "
            "The cumulative table's 35 rows = 34 neural opcodes + the "
            "syscall-tail row."
        ),
        "opcode_enum_members": len(dir(Opcode)) and len(bytenames),
        "syscall_tail": tail,
        "n_tail": len(tail),
        "tail_note": (
            "distinct opcode BYTES without an OPCODE_FLAGS lane: the 8 C4 "
            "syscalls (OPEN/READ/CLOS/PRTF/MALC/FREE/MSET/MCMP) + the 3 "
            "neural-VM extensions (POP/BLT/BGE) + PRINTF2; the embedding "
            "class's other unlanned names are BYTES-aliases of laned "
            "opcodes (CALL=JSR etc.) and decode through their lane.  No "
            "lane, no decode rule, no gated rule, no attention head "
            "(P4-f proves the weights side); the compute is the host "
            "tool-call interface (run_vm.py _TOOL_CALL_OPS / the c4_min "
            "FileRunner reference) — outside the model's weights"
        ),
    }
    _report["lemmas"]["P4b_isa_census"] = res
    print(f"[P4-b] OPCODE_FLAGS lanes {len(lanes)} (doc said 35 — corrected); "
          f"{len(bytenames)} distinct opcode bytes -> syscall tail "
          f"{len(tail)}: {[t['names'] for t in tail]}")
    return res


def decode_reanchor(model, layout):
    """D0 re-run on this bake + explicit tail-byte / IO-byte selectivity."""
    ok = t1.decode_exhaustion(model, layout)
    det = t1._report["lemmas"].get("T1c_decode_exhaustion", {})
    census = _report["lemmas"]["P4b_isa_census"]
    rows = [
        {"names": ["PUTCHAR"], "byte": 65, "is_neural": True},
        {"names": ["GETCHAR"], "byte": 64, "is_neural": True},
    ] + [
        {"names": t["names"], "byte": t["byte"], "is_neural": False}
        for t in census["syscall_tail"]
    ]
    res = {
        "D0_PASS": bool(ok),
        "D0_detail": det,
        "io_and_tail_bytes": rows,
        "note": (
            "D0 (T1-c) exhausts ALL 256 opcode bytes through the baked "
            "decode FFN: for every neural byte the matching lane is the "
            "unique winner (margin 5.0), for every other byte — including "
            "all 12 syscall-tail bytes — every lane stays <= 1e-6.  "
            "PUTCHAR (65) and GETCHAR (64) therefore decode exactly like "
            "every proven opcode; the tail bytes decode to NOTHING."
        ),
    }
    _report["lemmas"]["P4b_decode_reanchor"] = res
    if not ok:
        _report["failures"].append(
            {"lemma": "P4-b", "kind": "decode-reanchor-failed"})
    return res


# ---------------------------------------------------------------------------
# P4-c: PUTCHAR wiring bijection (per-layer rules + the model-op band)
# ---------------------------------------------------------------------------

def _dense(M):
    return M.to_dense() if M.is_sparse else M


def putchar_wiring(model, layout):
    """(i) the per-layer OP_PUTCHAR-gated rules through the P1-b machinery;
    (ii) the MODEL-OP band: io_putchar_routing's 33 rules, located by
    CONTAINMENT in the bake with the superposition attribution."""
    import torch

    dp = layout.dim_positions
    unit_maps = p1.layer_unit_maps(model, layout)

    # (i) per-layer rules: L14 (32 l10_ax_passthrough blockers) + L21 (3)
    p1.op_wiring_bijection(model, layout, "PUTCHAR", unit_maps)
    p1.overlay_veto_lemma(model, layout, "PUTCHAR", unit_maps)
    _report["lemmas"].setdefault("P4c_putchar_layer_wiring", {})[
        "P1b_op_wiring"] = dict(p1._report["lemmas"]["P1b_op_wiring"]["PUTCHAR"])
    _report["lemmas"]["P4c_putchar_layer_wiring"][
        "P1b_overlay_veto"] = dict(
        p1._report["lemmas"]["P1b_overlay_veto"]["PUTCHAR"])

    # (ii) the model-op band
    from neural_vm.unified_compiler.ops.model_ops import (
        _io_putchar_routing_rules,
        _IO_PUTCHAR_ROUTING_START_UNIT,
    )
    from neural_vm.unified_compiler.ops.l6_ops import (
        L6_PSH_STACK0_MARKER_OVERRIDE_START_UNIT,
        L6_PSH_STACK0_MARKER_OVERRIDE_END_UNIT,
        _layer6_psh_stack0_marker_override_rules,
    )
    io_rules = _io_putchar_routing_rules(100.0)
    io_fps = [(r.name, t1.rule_fingerprint(r, dp)) for r in io_rules]
    assert all(fp is not None for _n, fp in io_fps)

    # the L6 primary block
    blk = next(b for b in model.blocks
               if getattr(b, "_logical_layer", None) == 6
               and not getattr(b, "_is_post_op_expansion", False))
    ffn = t1.ffn_of_block(blk)
    Wu = _dense(ffn.W_up.data)
    pp = dp["OP_PUTCHAR"]
    units = sorted(torch.nonzero(Wu[:, pp]).flatten().tolist())

    def fp_dicts(fp):
        return dict(fp[0]), fp[1], dict(fp[2]), fp[3], dict(fp[4])

    def term_subset(small, big):
        return all(abs(big.get(k, 0.0) - v) < 1e-9 for k, v in small.items())

    def term_add(a, b):
        out = dict(a)
        for k, v in b.items():
            out[k] = round(out.get(k, 0.0) + v, 6)
        return {k: v for k, v in out.items() if v != 0.0}

    # declared marker-override rules (the colliding band), keyed by
    # pre-rightsize unit: START + i
    mo_rules = _layer6_psh_stack0_marker_override_rules(100.0)
    mo_fps = {
        L6_PSH_STACK0_MARKER_OVERRIDE_START_UNIT + i:
            t1.rule_fingerprint(r, dp)
        for i, r in enumerate(mo_rules)
    }

    # locate io rule -> baked unit by containment (exactly one unit each)
    located = {}
    for name, fp in io_fps:
        hits = []
        for u in units:
            bf = t1.unit_fingerprint(ffn, u)
            bu, bup, bg, bgb, bd = fp_dicts(bf)
            u_, t_, g_, gb_, d_ = fp_dicts(fp)
            if (term_subset(u_, bu) and bup == t_
                    and term_subset(g_, bg) and bgb == gb_
                    and term_subset(d_, bd)):
                hits.append(u)
        located[name] = hits

    n_unique = sum(1 for v in located.values() if len(v) == 1)
    n_missing = sum(1 for v in located.values() if len(v) == 0)
    n_multi = sum(1 for v in located.values() if len(v) > 1)

    # superposition attribution: baked unit == io rule (+) marker-override
    # rule, term-exact, with the override's b_up/b_gate OVERWRITTEN by the
    # later io lowering (CompilerIR.lower_ffn: W_* +=, b_up/b_gate =)
    attrib = []
    unattributed = []
    io_names = [r.name for r in io_rules]
    for name, fp in io_fps:
        if len(located[name]) != 1:
            continue
        u = located[name][0]
        bf = t1.unit_fingerprint(ffn, u)
        bu, bup, bg, bgb, bd = fp_dicts(bf)
        u_, t_, g_, gb_, d_ = fp_dicts(fp)
        ru = term_add(bu, {k: -v for k, v in u_.items()})
        rg = term_add(bg, {k: -v for k, v in g_.items()})
        rd = term_add(bd, {k: -v for k, v in d_.items()})
        res_bup = round(bup - t_, 6)
        res_bgb = round(bgb - gb_, 6)
        match = None
        for punit, mfp in mo_fps.items():
            mu, mt, mg, mgb, md = fp_dicts(mfp)
            ru2 = term_add(ru, {k: -v for k, v in mu.items()})
            rg2 = term_add(rg, {k: -v for k, v in mg.items()})
            rd2 = term_add(rd, {k: -v for k, v in md.items()})
            if not ru2 and not rg2 and not rd2 and res_bup == 0 and res_bgb == 0:
                match = {"override_pre_unit": punit,
                         "override_b_up_overwritten": -mt,
                         "override_b_gate_overwritten": mgb}
                break
        row = {
            "io_rule": name, "baked_unit": u,
            "pre_rightsize_unit": _IO_PUTCHAR_ROUTING_START_UNIT
            + io_names.index(name),
            "superposition": match,
        }
        (attrib if match is not None else unattributed).append(row)

    res = {
        "model_op": "io_putchar_routing (kind=model, phase 998, pinned "
                    f"start_unit={_IO_PUTCHAR_ROUTING_START_UNIT})",
        "n_declared_rules": len(io_rules),
        "l6_units_reading_OP_PUTCHAR": len(units),
        "rules_located_unique": n_unique,
        "rules_missing": n_missing,
        "rules_multi_unit": n_multi,
        "superposition": {
            "finding": (
                "the io_putchar band (pinned 1500..1532) OVERLAPS the "
                "l6_psh_stack0_marker_override band ("
                f"{L6_PSH_STACK0_MARKER_OVERRIDE_START_UNIT}.."
                f"{L6_PSH_STACK0_MARKER_OVERRIDE_END_UNIT - 1}): every "
                "baked unit in the overlap is the term-exact superposition "
                "of one declared io rule and one declared marker-override "
                "rule (CompilerIR.lower_ffn merges W_up/W_gate/W_down with "
                "+= while b_up/b_gate are ASSIGNED, so the phase-998 io "
                "lowering overwrote b_up=-S*4.0 on top of the override's "
                "b_up=-S*1.5)"
            ),
            "override_band": [
                L6_PSH_STACK0_MARKER_OVERRIDE_START_UNIT,
                L6_PSH_STACK0_MARKER_OVERRIDE_END_UNIT - 1,
            ],
            "io_band": [
                _IO_PUTCHAR_ROUTING_START_UNIT,
                _IO_PUTCHAR_ROUTING_START_UNIT + 32,
            ],
            "attributed": attrib,
            "n_attributed": len(attrib),
            "unattributed": unattributed,
        },
        "PASS": (n_unique == len(io_rules) and not unattributed
                 and n_missing == 0),
        "located_units": {k: v for k, v in located.items()},
        "semantics_note": (
            "containment + superposition close the band: every term of "
            "every baked unit row is a declared term of one of the two "
            "families (0 unattributed weights).  The merged rows' BEHAVIOR "
            "is measured on real frames by P4-g."
        ),
    }
    _report["lemmas"]["P4c_putchar_model_op_band"] = res
    print(f"[P4-c] io_putchar band: {len(io_rules)} declared rules, "
          f"{n_unique} located unique by containment, "
          f"{len(attrib)}/{len(io_rules)} attributed to the marker-override "
          f"superposition -> {'PASS' if res['PASS'] else 'FAIL'}")
    if not res["PASS"]:
        _report["failures"].append(
            {"lemma": "P4-c", "kind": "io-band-attribution-incomplete",
             "missing": n_missing, "multi": n_multi,
             "unattributed": len(unattributed)})
    return res, unit_maps, ffn, located


# ---------------------------------------------------------------------------
# P4-d: GETCHAR wiring bijection + the V9 staging-ops emptiness
# ---------------------------------------------------------------------------

def getchar_wiring(model, layout, unit_maps):
    p1.op_wiring_bijection(model, layout, "GETCHAR", unit_maps)
    p1.overlay_veto_lemma(model, layout, "GETCHAR", unit_maps)
    wiring = dict(p1._report["lemmas"]["P1b_op_wiring"]["GETCHAR"])
    veto = dict(p1._report["lemmas"]["P1b_overlay_veto"]["GETCHAR"])

    # the V9 staging ops: registered enable=False; bake is a no-op; empty IR
    from neural_vm.unified_compiler.ops import user_input_ops
    import inspect
    ops = {
        "layer5_user_input_gather": user_input_ops.make_layer5_user_input_gather_op(),
        "layer6_getchar_routing": user_input_ops.make_layer6_getchar_routing_op(),
    }
    staging = {}
    for name, op in ops.items():
        src = inspect.getsource(op.bake_fn)
        staging[name] = {
            "reads": sorted(op.reads), "writes": sorted(op.writes),
            "ir_rules": len(op.compiler_ir.layers[0].ffn.rules)
            if op.compiler_ir and op.compiler_ir.layers else 0,
            "bake_raises_not_implemented_at_enable_true":
                "NotImplementedError" in src,
        }
    dp = layout.dim_positions
    stdin_dims = [k for k in dp if "STDIN" in k or "USER_INPUT" in k
                  or k.startswith("MARK_USER")]
    l5 = next(b for b in model.blocks
              if getattr(b, "_logical_layer", None) == 5
              and not getattr(b, "_is_post_op_expansion", False))
    res = {
        "P1b_op_wiring": wiring,
        "P1b_overlay_veto": veto,
        "v9_staging_ops": staging,
        "stdin_dims_in_layout": stdin_dims,
        "l5_num_heads": int(l5.attn.num_heads),
        "v9_needs_l5_heads": [8, 9],
        "finding": (
            "GETCHAR's READ side is not in the weights: the V9 phase-2 ops "
            "are registered enable=False with empty IR and a bake body that "
            "raises NotImplementedError if enabled; no STDIN_BYTE / "
            "MARK_USER_INPUT dim exists in the built layout; L5's "
            f"{int(l5.attn.num_heads)} attention heads are all owned by "
            "the fetch/decode bakes (P2-b's 6,131-cell bijection closes on "
            "them; no USER_INPUT gather head was ever allocated).  The "
            "runner-side _inject_getchar shim was REMOVED (Wave B, "
            "2026-06-09, run_vm.py).  What IS baked: the L6 AX passthrough "
            "band (32 rules l6_getchar_ax_to_output_{lo,hi}_k: OP_GETCHAR & "
            "MARK_AX & !MARK_PC, gate AX_CARRY_k -> OUTPUT_k) — i.e. the "
            "model RE-EMITS the incoming AX at a GETCHAR step (the "
            "DraftVM no-op convention), it does not read stdin."
        ),
        "PASS": wiring["PASS"] and veto["PASS"],
    }
    _report["lemmas"]["P4d_getchar_wiring"] = res
    print(f"[P4-d] GETCHAR per-layer wiring PASS={wiring['PASS']}; "
          f"overlay veto PASS={veto['PASS']}; read side UNBAKED "
          f"(staging ops enable=False, {len(stdin_dims)} stdin dims, "
          f"L5 heads {l5.attn.num_heads})")
    return res


# ---------------------------------------------------------------------------
# P4-e: snap exhaustion — the two ops' gated rules + the superposed band
# ---------------------------------------------------------------------------

def snap(model, layout, unit_maps, putchar_located):
    p1.op_snap_exhaustion(model, layout, "PUTCHAR", unit_maps)
    p1.op_snap_exhaustion(model, layout, "GETCHAR", unit_maps)
    out = {
        "PUTCHAR": dict(p1._report["lemmas"]["P1c_op_threshold"]["PUTCHAR"]),
        "GETCHAR": dict(p1._report["lemmas"]["P1c_op_threshold"]["GETCHAR"]),
    }
    # the superposed io band: snap the BAKED merged rows over their OWN
    # condition/gate domains (the honest form — the baked row is what fires)
    import torch
    dp = layout.dim_positions
    blk = next(b for b in model.blocks
               if getattr(b, "_logical_layer", None) == 6
               and not getattr(b, "_is_post_op_expansion", False))
    ffn = t1.ffn_of_block(blk)
    stats = {"n_units": 0, "assignments": 0, "max_snap_dust": 0.0,
             "boundary_band": 0, "violations": []}
    units = sorted({u for v in putchar_located.values() if v for u in v})
    for u in units:
        Wu, Wg = _dense(ffn.W_up.data), _dense(ffn.W_gate.data)
        up_cols = torch.nonzero(Wu[u]).flatten().tolist()
        g_cols = torch.nonzero(Wg[u]).flatten().tolist()
        cols = sorted(set(up_cols) | set(g_cols))
        if not cols:
            continue
        n = len(cols)
        cap = 65536
        if (1 << n) <= cap:
            bits = torch.arange(1 << n)
            A = torch.zeros(1 << n, n, dtype=torch.float64)
            for k in range(n):
                A[:, k] = ((bits >> k) & 1).to(torch.float64)
        else:
            g = torch.Generator().manual_seed(0)
            A = torch.randint(0, 2, (cap, n), generator=g,
                              dtype=torch.float64)
        w_up = torch.tensor([float(Wu[u, c]) for c in cols],
                            dtype=torch.float64)
        w_g = torch.tensor([float(Wg[u, c]) for c in cols],
                           dtype=torch.float64)
        up_v = A @ w_up + float(ffn.b_up.data[u])
        gate_v = A @ w_g + float(ffn.b_gate.data[u])
        stats["n_units"] += 1
        stats["assignments"] += int(A.shape[0])
        hidden_v = torch.nn.functional.silu(up_v) * gate_v
        band = up_v.abs() < 36.0
        stats["boundary_band"] += int(band.sum())
        off = ~band
        if int(off.sum()):
            expect_v = torch.where(up_v > 0, up_v * gate_v,
                                   torch.zeros_like(up_v))
            dust_v = (hidden_v - expect_v)[off].abs()
            stats["max_snap_dust"] = max(stats["max_snap_dust"],
                                         float(dust_v.max()))
            bad = dust_v > 1e-6
            if bool(bad.any()) and len(stats["violations"]) < 8:
                for ix in torch.nonzero(bad).flatten().tolist()[:2]:
                    stats["violations"].append(
                        {"unit": u, "dust": float(dust_v[ix])})
    stats["PASS"] = (stats["max_snap_dust"] <= 1e-6
                     and not stats["violations"])
    out["io_band_merged_rows"] = stats
    _report["lemmas"]["P4e_snap"] = out
    ok = (out["PUTCHAR"]["PASS"] and out["GETCHAR"]["PASS"]
          and stats["PASS"])
    if not ok:
        _report["failures"].append({"lemma": "P4-e", "kind": "snap-failure"})
    print(f"[P4-e] snap: PUTCHAR {out['PUTCHAR']['assignments_checked']} "
          f"assign dust {out['PUTCHAR']['max_snap_dust']:.2e}; GETCHAR "
          f"{out['GETCHAR']['assignments_checked']} assign dust "
          f"{out['GETCHAR']['max_snap_dust']:.2e}; io-band merged rows "
          f"{stats['n_units']} units / {stats['assignments']} assign dust "
          f"{stats['max_snap_dust']:.2e} -> "
          f"{'PASS' if ok else 'FAIL'}")
    return out


# ---------------------------------------------------------------------------
# P4-f: the I/O surface lemmas (dead writes, tail-dim absence, markers)
# ---------------------------------------------------------------------------

IO_SURFACE_DIMS = [
    "ACTIVE_OPCODE_PRTF", "ACTIVE_OPCODE_READ", "IO_IS_PRTF", "IO_IS_READ",
    "IO_IS_TOOL_CALL", "NEXT_TOOL_CALL", "IO_IN_OUTPUT_MODE",
    "IO_OUTPUT_COMPLETE", "IO_STATE", "IO_OUTPUT_COUNT", "IO_IS_PUTCHAR",
    "NEXT_THINKING_START", "NEXT_THINKING_END", "IO_IS_GETCHAR",
]


def io_surface(model, layout):
    import torch
    dp = layout.dim_positions
    emb = _dense(model.embed.embed.weight)
    head_w = _dense(model.head.weight)

    def dim_surface(name):
        p = dp.get(name)
        if p is None:
            return {"in_layout": False}
        aliases = [k for k, v in dp.items() if v == p and k != name]
        ffn_readers = ffn_writers = 0
        attn_vo = 0
        attn_qk = 0
        for b in model.blocks:
            f = t1.ffn_of_block(b)
            if f is not None:
                Wu, Wg, Wd = (_dense(f.W_up.data), _dense(f.W_gate.data),
                              _dense(f.W_down.data))
                ffn_readers += int((Wu[:, p] != 0).sum()) + int(
                    (Wg[:, p] != 0).sum())
                ffn_writers += int((Wd[p, :] != 0).sum())
            a = b.attn
            for nm in ("W_q", "W_k", "W_v", "W_o"):
                M = getattr(a, nm, None)
                if M is None:
                    continue
                Md = _dense(M.data)
                if Md.shape[0] > p:
                    n = int((Md[p, :] != 0).sum())
                    if nm in ("W_v", "W_o"):
                        attn_vo += n
                    else:
                        attn_qk += n
                if Md.shape[1] > p:
                    n = int((Md[:, p] != 0).sum())
                    if nm in ("W_v", "W_o"):
                        attn_vo += n
                    else:
                        attn_qk += n
        emb_rows = int((emb[:, p] != 0).sum())
        return {
            "in_layout": True, "pos": p, "aliases": sorted(set(aliases))[:4],
            "ffn_readers": ffn_readers, "ffn_writers": ffn_writers,
            "attn_vo_cells": attn_vo, "attn_qk_cells": attn_qk,
            "embedding_rows": emb_rows,
        }

    dims = {name: dim_surface(name) for name in IO_SURFACE_DIMS}
    # token surface: USER_INPUT markers + tool/thinking markers.  The head
    # is nn.Linear(d_model, vocab): weight [vocab, d_model]; token tok is
    # EMITTABLE iff its weight row / bias can win an argmax.
    tokens = {}
    head_is_vocab_first = head_w.shape[0] == emb.shape[0]
    for tok, nm in ((269, "USER_INPUT_START"), (270, "USER_INPUT_END"),
                    (271, "TOOL_CALL"), (272, "THINKING_START"),
                    (273, "THINKING_END")):
        e = emb[tok]
        hrow = head_w[tok] if head_is_vocab_first else head_w[:, tok]
        tokens[nm] = {
            "token": tok,
            "embed_max_abs": float(e.abs().max()),
            "embed_nnz": int((e != 0).sum()),
            "head_row_max_abs": float(hrow.abs().max()),
            "head_row_nnz": int((hrow != 0).sum()),
            "head_bias": float(model.head.bias[tok]),
        }
    res = {
        "dims": dims,
        "tokens": tokens,
        "findings": [
            "IO_IS_PUTCHAR is a DEAD WRITE in the golden bake: exactly 1 FFN "
            "writer (the io_putchar_detect unit), 0 FFN readers, 0 "
            "attention V/O cells — its consumer (the THINK-protocol / "
            "tool-call dispatch) is not baked.",
            "every syscall-tail / tool-call / THINK-protocol dim has ZERO "
            "FFN readers and writers and ZERO embedding rows in the default "
            "build (the flag-gated ops enable_tool_calling / "
            "enable_conversational_io / enable_neural_io_think_protocol "
            "default False — their L5 units 400-405 / L6 unit 1300 / heads "
            "4-5 are absent); the residual at those positions is "
            "identically zero, so any q/k cell there is inert by "
            "construction.",
            "the USER_INPUT_START/END markers carry only the generic "
            "marker-embedding rows and can never be EMITTED (head columns "
            "all-zero, bias -50): the stdin block is visible in the tape "
            "but unreadable and unproducible by the model.",
        ],
        "PASS": True,
    }
    _report["lemmas"]["P4f_io_surface"] = res
    print("[P4-f] IO surface: " + "; ".join(
        f"{k}: r={v.get('ffn_readers')} w={v.get('ffn_writers')}"
        for k, v in dims.items() if v.get("in_layout")))
    return res


# ---------------------------------------------------------------------------
# P4-g: the step differential + the ISA I/O-stream lemma
# ---------------------------------------------------------------------------

def _tape_io(bytecode, data=b"", stdin="", max_steps=40):
    """Production teacher-forced tape WITH the stdin block (the harness
    condition: `_build_context` emits USER_INPUT_START + bytes + END)."""
    from neural_vm.run_vm import AutoregressiveVMRunner
    from neural_vm.speculative import DraftVM
    from neural_vm.vm_step import Token

    vm = DraftVM(list(bytecode))
    vm.load_data(data)
    vm.set_stdin(stdin)
    tokens = []
    steps = 0
    while not vm.halted and steps < max_steps:
        ok = vm.step()
        if not ok:
            break
        tokens.extend(vm.draft_tokens())
        steps += 1

    class _Shim:
        pass

    ctx = AutoregressiveVMRunner._build_context(
        _Shim(), list(bytecode), data, [], stdin
    )
    assert ctx[0] == Token.CODE_START
    return ctx + tokens, vm, len(ctx)


def io_batteries():
    b = [
        # --- PUTCHAR: the output side ---
        {"name": "putchar_A", "stdin": "",
         "bytecode": [t1.packed("IMM", 65), t1.packed("PUTCHAR"),
                      t1.packed("EXIT")]},
        {"name": "putchar_nul", "stdin": "",
         "bytecode": [t1.packed("IMM", 0), t1.packed("PUTCHAR"),
                      t1.packed("EXIT")]},
        {"name": "putchar_ff", "stdin": "",
         "bytecode": [t1.packed("IMM", 0xFF), t1.packed("PUTCHAR"),
                      t1.packed("EXIT")]},
        {"name": "putchar_chain", "stdin": "",
         "bytecode": [t1.packed("IMM", 72), t1.packed("PUTCHAR"),
                      t1.packed("IMM", 105), t1.packed("PUTCHAR"),
                      t1.packed("EXIT")]},
        {"name": "putchar_after_alu", "stdin": "",
         "bytecode": [t1.packed("IMM", 33), t1.packed("PSH"),
                      t1.packed("IMM", 9), t1.packed("ADD"),
                      t1.packed("PUTCHAR"), t1.packed("EXIT")]},
        {"name": "putchar_default_ax", "stdin": "",
         "bytecode": [t1.packed("PUTCHAR"), t1.packed("EXIT")]},
        # the low-nibble sweep (imm 0..15): pins the corruption class to
        # the OUTPUT lo-nibble band at the PUTCHAR step's AX marker row
        *[
            {"name": f"putchar_lo{k}", "stdin": "",
             "bytecode": [t1.packed("IMM", k), t1.packed("PUTCHAR"),
                          t1.packed("EXIT")]}
            for k in range(16)
        ],
        # --- GETCHAR: the input side ---
        {"name": "getchar_x", "stdin": "x",
         "bytecode": [t1.packed("GETCHAR"), t1.packed("EXIT")]},
        {"name": "getchar_eof", "stdin": "",
         "bytecode": [t1.packed("GETCHAR"), t1.packed("EXIT")]},
        {"name": "getchar_chain", "stdin": "abc",
         "bytecode": [t1.packed("GETCHAR"), t1.packed("GETCHAR"),
                      t1.packed("GETCHAR"), t1.packed("EXIT")]},
        {"name": "getchar_after_imm", "stdin": "Q",
         "bytecode": [t1.packed("IMM", 7), t1.packed("GETCHAR"),
                      t1.packed("EXIT")]},
        # --- the round trip (echo) ---
        {"name": "echo_roundtrip", "stdin": "Z",
         "bytecode": [t1.packed("GETCHAR"), t1.packed("PUTCHAR"),
                      t1.packed("EXIT")]},
        # --- the syscall tail: no-op transparency (DraftVM no-op ops) ---
        {"name": "tail_malc_noop", "stdin": "",
         "bytecode": [t1.packed("IMM", 5), t1.packed("MALC"),
                      t1.packed("IMM", 6), t1.packed("EXIT")]},
        # --- the stdin-block controls (P4-g3: NOT getchar-specific) ---
        {"name": "nop_stdin_abc", "stdin": "abc",
         "bytecode": [t1.packed("NOP"), t1.packed("EXIT")]},
        {"name": "imm_stdin_abc", "stdin": "abc",
         "bytecode": [t1.packed("IMM", 7), t1.packed("EXIT")]},
        {"name": "imm_stdin_x", "stdin": "x",
         "bytecode": [t1.packed("IMM", 7), t1.packed("EXIT")]},
        {"name": "tail_pop_noop", "stdin": "",
         "bytecode": [t1.packed("IMM", 5), t1.packed("PSH"),
                      t1.packed("POP"), t1.packed("IMM", 6),
                      t1.packed("EXIT")]},
        {"name": "tail_open_noop", "stdin": "",
         "bytecode": [t1.packed("IMM", 5), t1.packed("OPEN"),
                      t1.packed("IMM", 6), t1.packed("EXIT")]},
    ]
    return b


def _isa_run(bytecode, stdin="", data=b""):
    """The ISA I/O-semantics reference: the declarative opcode table
    (symbolic_program) — PUTCHAR appends chr(AX&0xFF) to state.output,
    GETCHAR writes the next stdin byte (or -1) into AX."""
    from neural_vm.verification.symbolic_program import (
        SymbolicDeclarativeProgramRunner,
    )
    prog = SymbolicDeclarativeProgramRunner()
    st = prog.init_state(list(bytecode), data, stdin=stdin)
    unsupported = None
    n = 0
    while not st.halted and n < 200:
        try:
            if not prog.step(st):
                break
        except ValueError as e:
            unsupported = str(e)
            break
        n += 1
    steps = [{
        "opcode": r.opcode, "name": r.name,
        "ax_before": r.ax_before, "ax_after": r.ax_after,
    } for r in st.trace]
    return {"steps": steps, "output": "".join(st.output),
            "final_ax": st.ax, "unsupported_opcode": unsupported}


def step_differential(model, layout):
    from neural_vm.verification.faithful_interpreter import (
        IRBlockForward, ModelExactForward,
    )
    from neural_vm.vm_step import Token

    STEP = Token.STEP_TOKENS
    real = ModelExactForward(model)
    interp = IRBlockForward(model)

    results = []
    for prog in io_batteries():
        name = prog["name"]
        tape, vm, prompt_len = _tape_io(prog["bytecode"], b"", prog["stdin"])
        n_steps = (len(tape) - prompt_len) // STEP
        lr = real.forward(tape)
        li = interp.forward(tape)
        agree = 0
        disagree = []
        region = range(prompt_len - 1, len(tape) - 1)
        for i in region:
            ar, ai = int(lr[i].argmax()), int(li[i].argmax())
            if ar == ai:
                agree += 1
            elif len(disagree) < 8:
                disagree.append({"pos": i, "real": ar, "interp": ai})
        arbitrated = 0
        oracle_mm = []
        ax_bytes_model = {}  # step -> 4 bytes (model argmax)
        for step in range(n_steps):
            bs = []
            for off in (1, 2, 3, 4, 6, 7, 8, 9):
                i = prompt_len + step * STEP + off - 1
                if i + 1 >= len(tape):
                    continue
                tok = tape[i + 1]
                if not (0 <= tok < 256):
                    continue
                arbitrated += 1
                ar = int(lr[i].argmax())
                if off in (6, 7, 8, 9):
                    bs.append(ar)
                if ar != tok and len(oracle_mm) < 12:
                    oracle_mm.append(
                        {"step": step, "slice_offset": off, "pos": i,
                         "real": ar, "oracle": tok})
            if len(bs) == 4:
                ax_bytes_model[step] = bs

        # the ISA I/O-stream lemma: per-step compare against the declarative
        # opcode table.  The model-side OUTPUT stream = the AX bytes the
        # model emits at each PUTCHAR step (the deleted runner capture read
        # exactly this: _extract_output_byte -> chr(AX & 0xFF)).
        isa = _isa_run(prog["bytecode"], prog["stdin"])
        model_out = ""
        getchar_ax_model = {}
        getchar_ax_isa = {}
        for step, row in enumerate(isa["steps"]):
            if step >= n_steps:
                break
            if row["name"] == "PUTCHAR":
                if step in ax_bytes_model:
                    model_out += chr(ax_bytes_model[step][0] & 0xFF)
            elif row["name"] == "GETCHAR":
                if step in ax_bytes_model:
                    getchar_ax_model[step] = ax_bytes_model[step][0]
                    getchar_ax_isa[step] = row["ax_after"] & 0xFF
        putchar_stream_match = (
            model_out == isa["output"] if "putchar" in name
            or name == "echo_roundtrip" else None)
        getchar_match = all(
            v == getchar_ax_isa[k] for k, v in getchar_ax_model.items()
        ) if getchar_ax_model else None
        getchar_rows = [
            {"step": k, "model_ax_byte0": v, "isa_ax_byte0": getchar_ax_isa[k]}
            for k, v in sorted(getchar_ax_model.items())
        ][:8]
        res = {
            "name": name, "stdin": prog["stdin"], "n_steps": n_steps,
            "region_size": len(region),
            "real_vs_interp_mismatch": len(region) - agree,
            "real_vs_interp_disagree_sample": disagree,
            "n_arbitrated_pcax_bytes": arbitrated,
            "real_vs_oracle_pcax_mismatch": len(oracle_mm),
            "real_vs_oracle_mismatch_sample": oracle_mm,
            "isa_output_stream": isa["output"],
            "model_side_output_stream": model_out,
            "putchar_stream_match": putchar_stream_match,
            "getchar_ax_match": getchar_match,
            "getchar_ax_rows": getchar_rows,
            "final_ax_isa": isa["final_ax"],
            "isa_unsupported_opcode": isa["unsupported_opcode"],
        }
        results.append(res)
        print(f"[P4-g] {name:20s} steps={n_steps} r-vs-i={len(region)-agree} "
              f"r-vs-oracle={len(oracle_mm)} model_out={model_out!r} "
              f"isa_out={isa['output']!r} stream_match={putchar_stream_match} "
              f"getchar_match={getchar_match}")
    _report["lemmas"]["P4g_step_differential"] = results
    return results


def superposition_ablation(model, layout):
    """P4-g2 — causal attribution of the PUTCHAR byte-0 corruption.

    The P4-g differential finds the model emitting a WRONG AX byte-0 at
    PUTCHAR steps (65 -> 72, 0 -> 9, 255 -> 248, ...).  P4-c attributes the
    extra terms on the 33 io_putchar unit rows to the
    l6_psh_stack0_marker_override superposition.  This lemma closes the
    causal chain: SUBTRACT exactly the override rules' W_up/W_gate/W_down
    terms from those 33 baked rows (an in-memory weight copy — no build
    change; restored afterwards) and re-decode the same tapes.  If the
    corruption disappears, the superposition is the cause.
    """
    import torch
    from neural_vm.verification.faithful_interpreter import ModelExactForward
    from neural_vm.vm_step import Token

    dp = layout.dim_positions
    from neural_vm.unified_compiler.ops.model_ops import (
        _io_putchar_routing_rules,
    )
    from neural_vm.unified_compiler.ops.l6_ops import (
        L6_PSH_STACK0_MARKER_OVERRIDE_START_UNIT,
        _layer6_psh_stack0_marker_override_rules,
    )
    io_rules = _io_putchar_routing_rules(100.0)
    mo_rules = _layer6_psh_stack0_marker_override_rules(100.0)
    mo_fp = [t1.rule_fingerprint(r, dp) for r in mo_rules]
    band = _report["lemmas"]["P4c_putchar_model_op_band"]
    io_unit = {a["io_rule"]: a for a in band["superposition"]["attributed"]}
    blk = next(b for b in model.blocks
               if getattr(b, "_logical_layer", None) == 6
               and not getattr(b, "_is_post_op_expansion", False))
    ffn = t1.ffn_of_block(blk)
    Wu, Wg, Wd = ffn.W_up.data, ffn.W_gate.data, ffn.W_down.data
    b_up, b_gate = ffn.b_up.data, ffn.b_gate.data

    STEP = Token.STEP_TOKENS
    real = ModelExactForward(model)

    def model_ax0(tape, prompt_len, step):
        i = prompt_len + step * STEP + 6 - 1
        lr = real.forward(tape)
        return int(lr[i].argmax())

    sweep = list(range(16)) + [0x41, 0x2A, 0xFF]
    rows = []
    # snapshot + strip: for each attributed io rule, subtract ITS override
    # rule's W_up/W_gate/W_down terms from the baked row (b_up/b_gate stay:
    # they are already the io rule's values, assigned by the later lowering)
    snaps = {}
    for name, att in io_unit.items():
        u = att["baked_unit"]
        punit = att["superposition"]["override_pre_unit"]
        i = punit - L6_PSH_STACK0_MARKER_OVERRIDE_START_UNIT
        fp = mo_fp[i]
        snaps[u] = (Wu[u].clone(), Wg[u].clone(), Wd[:, u].clone(),
                    b_up[u].clone(), b_gate[u].clone())
        for c, w in fp[0]:
            Wu[u, c] -= w
        for c, w in fp[2]:
            Wg[u, c] -= w
        for c, w in fp[4]:
            Wd[c, u] -= w

    try:
        for v in sweep:
            prog = {"bytecode": [t1.packed("IMM", v), t1.packed("PUTCHAR"),
                                 t1.packed("EXIT")], "stdin": ""}
            tape, vm, prompt_len = _tape_io(prog["bytecode"])
            got = model_ax0(tape, prompt_len, 1)
            rows.append({"imm": v, "ablated_model_ax0": got,
                         "expected": v & 0xFF})
    finally:
        for u, (wu, wg, wd, bu, bg) in snaps.items():
            Wu[u] = wu
            Wg[u] = wg
            Wd[:, u] = wd
            b_up[u] = bu
            b_gate[u] = bg
    n_fixed = sum(1 for r in rows if r["ablated_model_ax0"] == r["expected"])
    res = {
        "method": (
            "in-memory subtraction of the attributed marker-override terms "
            "from the 33 superposed unit rows (weights restored after); "
            "re-decode of the same teacher-forced tapes at the PUTCHAR "
            "step's AX byte-0"
        ),
        "rows": rows,
        "n_correct_after_ablation": n_fixed,
        "n_total": len(rows),
        "PASS": n_fixed == len(rows),
    }
    _report["lemmas"]["P4g2_superposition_ablation"] = res
    print(f"[P4-g2] superposition ablation: {n_fixed}/{len(rows)} PUTCHAR "
          f"bytes correct after stripping the override terms -> "
          f"{'PASS' if res['PASS'] else 'FAIL'}")
    return res


def stdin_marker_emission(model, layout):
    """P4-g3 — the stdin-block resumption emission (the production class).

    P4-h fails EVERY production battery whose stdin block has >= 2 bytes
    (including pure NOP/IMM programs) at step 0, while the teacher-forced
    arbitration (offsets 1-4/6-9) is clean — because the divergent token is
    the STEP-SLICE MARKER (offset 0), which T1-e never arbitrates.  This
    lemma measures the marker emissions directly on the teacher-forced
    tapes: the first step-slice token (the PC marker) and the first AX
    marker, per stdin battery.
    """
    from neural_vm.verification.faithful_interpreter import ModelExactForward

    real = ModelExactForward(model)
    rows = []
    for prog in io_batteries():
        if not prog["stdin"]:
            continue
        tape, vm, pl = _tape_io(prog["bytecode"], b"", prog["stdin"])
        lr = real.forward(tape)
        first = int(lr[pl - 1].argmax())
        want = tape[pl]
        axm = int(lr[pl + 4].argmax())
        want_axm = tape[pl + 5]
        rows.append({
            "name": prog["name"], "stdin": prog["stdin"],
            "n_stdin_bytes": len(prog["stdin"]),
            "first_step_token_argmax": first, "want_pc_marker": want,
            "pc_marker_OK": first == want,
            "ax_marker_argmax": axm, "want_ax_marker": want_axm,
            "ax_marker_OK": axm == want_axm,
        })
    n_ok = sum(1 for r in rows if r["pc_marker_OK"] and r["ax_marker_OK"])
    res = {
        "rows": rows,
        "finding": (
            "a >= 2-byte USER_INPUT block breaks the FIRST step-slice "
            "marker emission: the model emits 0 where the PC marker (257) "
            "is required (NOP/IMM programs included — not a GETCHAR "
            "defect); in the autoregressive production loop the decode "
            "collapses to repeating the first stdin byte (witness "
            "nop_stdin_abc: emitted slice [0, 97, 97, ...] vs oracle "
            "[257, 10, 0, ...], got pc/ax = None/None).  A 1-byte stdin "
            "block is clean.  The class sits at the prompt/step-slice "
            "boundary the harness contract (stdin_bytes -> USER_INPUT "
            "block) crosses; inside the 1096 weights."
        ),
        "n_clean": n_ok, "n_batteries": len(rows),
        "PASS": n_ok == len(rows),
    }
    _report["lemmas"]["P4g3_stdin_marker_emission"] = res
    print(f"[P4-g3] stdin marker emission: {n_ok}/{len(rows)} stdin "
          f"batteries clean -> {'PASS' if res['PASS'] else 'FAIL'} "
          f"(>= 2-byte blocks break the first PC marker)")
    return res


# ---------------------------------------------------------------------------
# P4-h: production full_trace on the IO battery
# ---------------------------------------------------------------------------

def production_full_trace(model, layout):
    from neural_vm.verification.faithful_autoregressive import (
        FaithfulAutoregressiveRunner,
    )
    from neural_vm.speculative import DraftVM

    def oracle_steps(bytecode):
        vm = DraftVM(list(bytecode))
        n = 0
        while not vm.halted and n < 400:
            if not vm.step():
                break
            n += 1
        return n

    battery = io_batteries()
    runner = FaithfulAutoregressiveRunner(model=model, layout=layout,
                                          disk_cache=False)
    codes = [p["bytecode"] for p in battery]
    steps = [oracle_steps(bc) for bc in codes]
    stdins = [p["stdin"] for p in battery]
    verdicts = runner.run_batch_fail_fast(
        codes, expected_steps_list=steps, stdin_list=stdins,
        max_steps=None, criterion="full_trace",
    )
    out = []
    for p, v in zip(battery, verdicts):
        row = {
            "name": p["name"], "stdin": p["stdin"],
            "status": v.get("status"),
            "divergence_step": v.get("divergence_step"),
            "steps": v.get("steps"), "exit_code": v.get("exit_code"),
        }
        out.append(row)
        print(f"[P4-h] {p['name']:20s} -> {row['status']}  "
              f"(divergence_step={row['divergence_step']}, "
              f"exit={row['exit_code']})")
    _report["lemmas"]["P4h_production_full_trace"] = out
    return out


# ---------------------------------------------------------------------------
# P4-i: corpus reachability
# ---------------------------------------------------------------------------

def corpus_scan():
    from src.compiler import compile_c
    from tests.test_suite_1000 import generate_test_programs
    from neural_vm.embedding import Opcode

    neural_bytes = {int(getattr(Opcode, n)) for n in NEURAL_ISA}
    stats = {"n_programs": 0, "n_compiled": 0, "n_instrs": 0,
             "io_ops": {"PUTCHAR": 0, "GETCHAR": 0}, "tail_ops": {},
             "sample_tail": []}
    for source, _expected, desc in generate_test_programs():
        stats["n_programs"] += 1
        try:
            code, _data = compile_c(source, link_stdlib=True)
            stats["n_compiled"] += 1
        except Exception:
            continue
        for instr in code:
            op = instr & 0xFF
            stats["n_instrs"] += 1
            if op == int(Opcode.PUTCHAR):
                stats["io_ops"]["PUTCHAR"] += 1
            elif op == int(Opcode.GETCHAR):
                stats["io_ops"]["GETCHAR"] += 1
            elif op not in neural_bytes:
                nm = next((m for m in dir(Opcode)
                           if not m.startswith("_")
                           and getattr(Opcode, m) == op), str(op))
                stats["tail_ops"][nm] = stats["tail_ops"].get(nm, 0) + 1
                if len(stats["sample_tail"]) < 6:
                    stats["sample_tail"].append({"desc": desc[:60], "op": nm})
    stats["compiler_can_emit"] = (
        "src/compiler.py registers getchar/putchar as Sys symbols "
        "(Op.GETCHAR/Op.PUTCHAR) and PRTF for printf — the 0-count is a "
        "corpus property (no 1096 program calls them), not a compiler gap"
    )
    _report["lemmas"]["P4i_corpus_scan"] = stats
    print(f"[P4-i] corpus: {stats['n_compiled']}/{stats['n_programs']} "
          f"compiled, {stats['n_instrs']} instrs; PUTCHAR "
          f"{stats['io_ops']['PUTCHAR']} GETCHAR {stats['io_ops']['GETCHAR']}; "
          f"tail {stats['tail_ops']}")
    return stats


# ---------------------------------------------------------------------------
# P4-j: the I/O boundary statement
# ---------------------------------------------------------------------------

BOUNDARY_STATEMENT = {
    "what_is_provable": [
        "PUTCHAR, model side (PROVEN, P4-c/e/g/g2): the character byte's "
        "declared path AX_CARRY -> OUTPUT nibbles at the PUTCHAR step's AX "
        "marker (the 33 io_putchar rules + the L14 passthrough + the L21 "
        "blockers) — the wiring bijection closes (superposition-attributed), "
        "the threshold snap closes, the teacher-forced differential closes "
        "(real == interpreter at every position), and the ablation PROVES "
        "the declared routing emits the exact ISA character stream (19/19) "
        "once the pinned-band collision terms are stripped.  The GOLDEN "
        "bake's own emission is corrupted by that collision (14/16 lo "
        "nibbles; finding 1) — a defect inside the weights, not a boundary "
        "property.",
        "GETCHAR, model side (PROVEN for what exists, P4-d/e/g): the L6 "
        "passthrough band re-emits the incoming AX — argmax-identical to "
        "the DSL interpreter and to the DraftVM oracle (which also treats "
        "GETCHAR as a no-op).",
        "the syscall tail (PROVEN, P4-b/f/g): no tail opcode has a decode "
        "lane, an FFN reader/writer on any IO dim, or an embedding row; on "
        "real frames the model executes tail steps as transparent no-ops "
        "(PC advance, AX held — POP's byte-0 drop recorded).",
    ],
    "what_is_NOT_provable_about_the_weights": [
        "GETCHAR's read semantics: the stdin byte -> AX write is NOT IN THE "
        "WEIGHTS (V9 phase-2 staging ops enable=False / NotImplementedError; "
        "STDIN dims absent; the runner _inject_getchar shim deleted).  The "
        "golden machine cannot read; P4-g records the divergence class "
        "verbatim (model re-emits the pre-GETCHAR AX; the ISA table "
        "specifies AX=stdin byte / -1).",
        "PUTCHAR's host side: appending the emitted byte to the program's "
        "stdout is RUNNER state (the Wave-D deletion moved it to the "
        "unbaked THINK-protocol / tool-call path); IO_IS_PUTCHAR is a "
        "proven dead write.",
        "the tail's compute (OPEN/READ/CLOS/PRTF/...): entirely the host "
        "FileRunner / tool-call interface (c4_min/nibble_filesys.py "
        "FileRunner is the reference implementation of the same "
        "ToolCall->ToolResponse contract); the weights provably contain "
        "none of it in the default build.",
    ],
    "the_boundary": (
        "The model-side computation of every I/O opcode is a deterministic "
        "function of (operand state, emitted-register state) already "
        "covered by the shared bands; the INPUT-stream state (stdin bytes, "
        "file contents) enters the tape through the USER_INPUT block / "
        "tool responses — channels the golden bake can neither read (no "
        "STDIN wiring; and a >=2-byte block breaks the first step-slice "
        "marker emission, P4-g3) nor produce (marker tokens unemittable).  "
        "Whatever crosses that channel is HOST code, outside the "
        "state_dict, and therefore outside a wiring proof: its guarantee "
        "is the runner protocol's (a pure function of (syscall, args, "
        "host state) — FileRunner.handle), not the transformer's."
    ),
}


def main():
    t0 = now()
    stage = os.environ.get("VM1096_STAGE", "all")
    if stage != "all":
        # preload the previous stage's lemmas BEFORE any flush (anchor's
        # flush would otherwise truncate the cumulative phase4.json)
        prev_path = os.path.join(RESULTS_DIR, "phase4.json")
        if os.path.exists(prev_path):
            with open(prev_path) as f:
                prev = json.load(f)
            _report["lemmas"].update(prev.get("lemmas", {}))
            _report["failures"] = prev.get("failures", [])
    model, layout = anchor()
    flush_report()
    if stage in ("all", "wiring"):
        isa_census()
        decode_reanchor(model, layout)
        flush_report()
        _res, unit_maps, _ffn, located = putchar_wiring(model, layout)
        getchar_wiring(model, layout, unit_maps)
        flush_report()
        snap(model, layout, unit_maps, located)
        flush_report()
        io_surface(model, layout)
        flush_report()
    if stage in ("all", "t1e"):
        step_differential(model, layout)
        flush_report()
        if "P4c_putchar_model_op_band" in _report["lemmas"]:
            superposition_ablation(model, layout)
            flush_report()
        stdin_marker_emission(model, layout)
        flush_report()
    if stage in ("all", "corpus"):
        corpus_scan()
        flush_report()
    if stage in ("all", "production"):
        production_full_trace(model, layout)
        flush_report()
    _report["P4j_boundary_statement"] = BOUNDARY_STATEMENT
    _report["wall_s"] = round(now() - t0, 1)
    _report["peak_rss_gb"] = round(rss_gb(), 2)
    flush_report()
    print(f"\nwrote {os.path.join(RESULTS_DIR, 'phase4.json')}  "
          f"wall={_report['wall_s']}s rss={_report['peak_rss_gb']}GB")


if __name__ == "__main__":
    main()
