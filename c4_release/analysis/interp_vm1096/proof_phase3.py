#!/usr/bin/env python3
"""W-1096 PHASE 3 — the ALU rule families: cmp (EQ/NE/LT/GT/LE/GE), ADD/SUB,
bitwise (AND/OR/XOR), SHL/SHR, MUL, DIV/MOD  (wave W-1096-P3).

Subject: the retired golden c4-VM (branch hf-release-consolidated @ dc59f9d6,
default build, state_dict sha256 1c04c3fd... — re-anchored in-process by P3-a
against a FRESH `git archive` extraction; see docs/INTERP_VM1096_PROOF.md §0).

Phase 3 is the plan's Tier C (§5).  The ALU ops' wiring splits into three
surfaces, each with its own lemma family:

  (1) the DECLARED FFNRule surface — the OP_X-gated rules (the shared L9/L10
      comparator+carry bands, the L14/L20 emission relays, the L21 tail
      correctors) and the NON-OP-gated table families (layer9_alu 3,405,
      layer11_mul_partial 4,096, layer12_mul_combine 4,096, layer13_shifts
      4,096, l10_alu_postop_attach 1,536 bitwise lookup).
        P3-b  per-op wiring bijection (overlay-aware; the T1-b/T1-d/P1-b
              pattern, all 16 ops) + D0 decode re-anchor.
        P3-c  table-owner wiring closure (the declared non-OP-gated tables).
        P3-e1 per-op snap exhaustion (OP_X-gated rules).
        P3-e2 owner snap exhaustion (the table families + the regenerated
              L10 carry-propagation rule lists).
  (2) the IMPERATIVE COMPOSITE surface — T1-b's 8,515 undeclared rows' ALU
      slice: the six L10 post-op wrapper PureFFNs (4,616 rows at L14), the
      whole-module composites (AddSub5StageBlock x2, FlattenedDivMod,
      FlattenedALUMul, ALUShiftComposite), and the cmp_h4_qveto post-bake
      attention patch.
        P3-d1 post-op fragment provenance: regenerate the l10_post_op_attach
              construction verbatim (including the strengthen/suppress
              weight mutations) and fingerprint-match EVERY undeclared ALU
              wrapper row — the CompositeFFNFragment exhaustion the plan
              called for, at the module level.
        P3-d2 whole-module composite provenance (param-exact regeneration).
        P3-d3 the cmp_h4_qveto overlay: signature + measured effect.
        P3-d4 LOAD-BEARINGNESS ablation: per composite module and per L10
              post-op wrapper, identity-swap on a real battery frame; the
              arbitrated-byte delta says whether the imperative blocks are
              load-bearing for each op (the brief's explicit finding ask).
  (3) the SEMANTICS — component exhaustion over the operand domain through
      REAL frames (the W-A5 pattern instantiated for this bake):
        P3-f  full 16x16 nibble-pair operand matrices per op (256 operand
              pairs as step-chunked programs) + boundary batteries (carry
              chains, borrows, sign-crossing cmp pairs, shift-amount edges,
              MUL overflow, DIV/MOD incl. b=0) — REAL vs DSL interpreter vs
              DraftVM oracle at every tape position.
        P3-g  random-program arbitration over the cumulative opcode set.
        P3-i  shared-class disposition: which ALU ops inherit the P2 classes
              (byte-0/byte-1 high-nibble truncation, tail AX residue) and
              which are clean; new ALU-specific classes recorded verbatim.
        P3-h  production full_trace verdicts (FaithfulAutoregressiveRunner).

Cell-construction citations (shared with the proven machines — cited, not
re-proven): interp_proof L1 (silu exact linearity), L2/L3/L11 (§591/§600 byte
columns + carry chain = ADD/SUB), L6 (§593 bit products = AND/OR/XOR), L7
(§593 half-product = MUL), L8 (§574 zero detector = EQ), L9/L10 (§653/§555 =
DIV/MOD); the W-A5 deployed signed-CMP proof (docs/INTERP_DEPLOYED_PROOF.md:
the §574 width-aware signed fold + T1g Z3 fold-order lemma, all 6 relations);
the W-B optimizer proofs (INTERP_OPT_PROOF MO-1..4).  THIS phase proves the
1096 bake's own wiring (surfaces 1+2) and semantics (surface 3).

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

GOLDEN_ROOT = os.environ.get("VM1096_GOLDEN_ROOT", "/tmp/vm1096_golden_p3")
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

PHASE_OPS = ["EQ", "NE", "LT", "GT", "LE", "GE", "ADD", "SUB", "AND", "OR",
             "XOR", "SHL", "SHR", "MUL", "DIV", "MOD"]
TABLE_OWNER_OPS = ["layer9_alu", "layer11_mul_partial", "layer12_mul_combine",
                   "layer13_shifts", "l10_alu_postop_attach"]

_report: dict = {"lemmas": {}, "failures": []}


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def now():
    return time.time()


def flush_report():
    out = os.path.join(RESULTS_DIR, "phase3.json")
    with open(out, "w") as f:
        json.dump(_report, f, indent=1)


# ---------------------------------------------------------------------------
# P3-a: subject anchor (fresh extraction)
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
        "tip_matches_phase2_pin": repo == GOLDEN_TIP_EXPECTED,
        "extraction_root": os.path.abspath(
            os.path.join(GOLDEN_ROOT, "c4_release")
        ),
        "extraction_note": (
            "fresh `git archive` of the branch tip into VM1096_GOLDEN_ROOT "
            "this session (default /tmp/vm1096_golden_p3)"
        ),
    }
    print(f"[P3-a] golden tip {repo[:8]} "
          f"(pin match: {repo == GOLDEN_TIP_EXPECTED})")
    model, layout = t1.anchor()
    _report["subject"] = t1._report.get("subject", {})
    ok = _report["subject"].get("hash_matches_golden", False)
    if repo != GOLDEN_TIP_EXPECTED:
        _report["failures"].append(
            {"lemma": "P3-a", "kind": "golden-tip-moved",
             "tip": repo, "expected": GOLDEN_TIP_EXPECTED}
        )
    if not ok:
        _report["failures"].append(
            {"lemma": "P3-a", "kind": "hash-mismatch",
             "got": _report["subject"]["state_dict_sha256"],
             "expected": GOLDEN_SHA}
        )
    return model, layout


# ---------------------------------------------------------------------------
# P3-b/P3-c: wiring bijection — the 16 ops' OP-gated rules + the table owners
# ---------------------------------------------------------------------------

def op_wiring_all(model, layout):
    unit_maps = p1.layer_unit_maps(model, layout)
    for opname in PHASE_OPS:
        p1.op_wiring_bijection(model, layout, opname, unit_maps)
        p1.overlay_veto_lemma(model, layout, opname, unit_maps)
        mine = dict(p1._report["lemmas"]["P1b_op_wiring"][opname])
        mine_veto = dict(p1._report["lemmas"]["P1b_overlay_veto"][opname])
        _report["lemmas"].setdefault("P3b_op_wiring", {})[opname] = mine
        _report["lemmas"].setdefault("P3b_overlay_veto", {})[opname] = mine_veto
        flush_report()
    decode_ok = t1.decode_exhaustion(model, layout)
    _report["lemmas"]["P3_decode_reanchor"] = {
        "note": "D0 re-run on this bake (phase-3 consistency gate)",
        "PASS": bool(decode_ok),
    }
    if "T1c_decode_exhaustion" in t1._report.get("lemmas", {}):
        _report["lemmas"]["P3_decode_reanchor_detail"] = \
            t1._report["lemmas"]["T1c_decode_exhaustion"]
    return unit_maps


def table_owner_bijection(model, layout, unit_maps):
    """P3-c: every rule of the ALU TABLE families (declared, not OP-gated)
    matches a baked row at its own layer (raw or overlay), or is provably
    inert; 0 found-elsewhere."""
    dp = layout.dim_positions
    inv = t1.layer_rule_inventory(layout)
    all_fps = Counter()
    for ll, m in unit_maps.items():
        for fp, rows in m.items():
            all_fps[fp] += len(rows)
    for owner in TABLE_OWNER_OPS:
        per_layer = {}
        totals = dict(declared=0, matched_raw=0, matched_overlay=0,
                      inert_everywhere=0, found_elsewhere=0,
                      unresolvable=0)
        for ll in sorted(inv):
            fmap = unit_maps.get(ll, {})
            rows = []
            for op_n, r in inv[ll]:
                if op_n != owner:
                    continue
                fp = t1.rule_fingerprint(r, dp)
                if fp is None:
                    totals["unresolvable"] += 1
                    continue
                totals["declared"] += 1
                fp2, _trig = p1.overlay_fingerprint(fp, dp)
                if fp in fmap:
                    totals["matched_raw"] += 1
                elif fp2 in fmap:
                    totals["matched_overlay"] += 1
                elif all_fps[fp] or all_fps[fp2]:
                    totals["found_elsewhere"] += 1
                    rows.append({"rule": r.name, "status": "found-at-other-layer"})
                else:
                    totals["inert_everywhere"] += 1
                    rows.append({"rule": r.name,
                                 "status": "inert (not lowered in this build)"})
            if rows:
                per_layer[ll] = rows[:20]
        res = {"owner": owner, "totals": totals,
               "nonmatched_sample": per_layer,
               "PASS": totals["found_elsewhere"] == 0
                       and totals["inert_everywhere"] == 0}
        _report["lemmas"].setdefault("P3c_table_owner_wiring", {})[owner] = res
        print(f"[P3-c] {owner}: declared {totals['declared']} -> raw "
              f"{totals['matched_raw']} + overlay {totals['matched_overlay']}, "
              f"inert {totals['inert_everywhere']}, elsewhere "
              f"{totals['found_elsewhere']} -> "
              f"{'PASS' if res['PASS'] else 'PARTIAL'}")
        flush_report()
    return _report["lemmas"]["P3c_table_owner_wiring"]


# ---------------------------------------------------------------------------
# P3-d1: the L10 post-op fragment provenance (the undeclared PureFFN wrappers)
# ---------------------------------------------------------------------------

def _unit_fps(ffn):
    import torch
    out = Counter()
    active_mask = ((ffn.W_up.data.abs().sum(dim=1) > 0)
                   | (ffn.b_up.data.abs() > 0)
                   | (ffn.W_gate.data.abs().sum(dim=1) > 0)
                   | (ffn.b_gate.data.abs() > 0)
                   | (ffn.W_down.data.abs().sum(dim=0) > 0))
    for u in torch.nonzero(active_mask).flatten().tolist():
        out[t1.unit_fingerprint(ffn, u)] += 1
    return out


def regenerate_l10_post_ops(model, layout):
    """Re-run the l10_post_op_attach construction VERBATIM (the same classes,
    the same post-construction strengthen/suppress weight mutations, the same
    dim_positions) — the declared-by-code generation of the imperative
    wrapper FFNs."""
    from neural_vm.unified_compiler.ops import l10_ops as L10
    from neural_vm.unified_compiler.ops.shared import _as_setdim_proxy
    from neural_vm.vm_step import (
        BinaryOpByteZeroingPostOp, AddSubBytePropagationPostOp,
        BitwiseBytePropagationPostOp,
    )
    dp = layout.dim_positions
    d_model = int(model.d_model)
    S = 100.0
    BD = _as_setdim_proxy(dp)
    built = []
    zeroing = BinaryOpByteZeroingPostOp(d_model=d_model, S=S, dim_positions=dp)
    L10._suppress_ffn_on_step_boundary(zeroing, dp, S)
    built.append(("zeroing (BinaryOpByteZeroingPostOp)", zeroing))
    addsub = AddSubBytePropagationPostOp(d_model=d_model, S=S,
                                         dim_positions=dp)
    L10._strengthen_l10_addsub_wrong_byte_blockers(addsub, BD, S)
    L10._suppress_l10_addsub_on_wide_alu(addsub, BD, S)
    L10._suppress_ffn_on_step_boundary(addsub, dp, S)
    built.append(("addsub_prop (AddSubBytePropagationPostOp)", addsub))
    for byte_idx, cascade in ((0, False), (1, True), (2, True)):
        c = L10._build_l10_carry_post_op(
            d_model=d_model, S=S, byte_idx=byte_idx, cascade=cascade,
            dim_positions=dp)
        L10._strengthen_l10_carry_wrong_byte_blockers(c, BD, byte_idx=byte_idx,
                                                      S=S)
        if byte_idx == 0:
            L10._strengthen_l10_first_carry_delta(c, BD)
        L10._suppress_ffn_on_step_boundary(c, dp, S)
        built.append((f"carry{byte_idx} (cascade={cascade})", c))
    bitwise = BitwiseBytePropagationPostOp(d_model=d_model, S=S,
                                           dim_positions=dp)
    L10._suppress_ffn_on_step_boundary(bitwise, dp, S)
    built.append(("bitwise_prop (BitwiseBytePropagationPostOp)", bitwise))
    return built


def _inner_pureffn(mod):
    inner = mod
    for _ in range(4):
        if hasattr(inner, "W_up"):
            return inner
        nxt = (getattr(inner, "inner", None) or getattr(inner, "ffn", None)
               or getattr(inner, "module", None))
        if nxt is None or nxt is inner:
            return None
        inner = nxt
    return None


def l10_postop_provenance(model, layout, unit_maps):
    """P3-d1: every UNDECLARED wrapper PureFFN row at the ALU layers of this
    bake matches, fingerprint-exact, the regenerated l10_post_op_attach
    construction — T1-b's 4,616 L14 undeclared rows close at the module
    level; nothing unattributed remains on the ALU PureFFN surface.  (The
    undeclared wrapper rows at OTHER layers — L4/L6/L7/L21 — are the
    non-ALU wrapper surface T1-b already enumerated; recorded here as the
    out-of-scope residual, not attributed.)"""
    dp = layout.dim_positions
    inv = t1.layer_rule_inventory(layout)
    ALU_LAYERS = {14}
    # declared fingerprints per layer (raw + overlay)
    declared_by_layer = defaultdict(Counter)
    for ll, rules in inv.items():
        for _op_n, r in rules:
            fp = t1.rule_fingerprint(r, dp)
            if fp is None:
                continue
            declared_by_layer[ll][fp] += 1
            fp2, _trig = p1.overlay_fingerprint(fp, dp)
            if fp2 != fp:
                declared_by_layer[ll][fp2] += 1
    # baked wrapper PureFFN rows per layer
    rows = []
    out_of_scope = Counter()
    total_undeclared = 0
    total_attributed = 0
    regen = [(nm, _unit_fps(_inner_pureffn(m)))
             for nm, m in regenerate_l10_post_ops(model, layout)]
    for bi, b in enumerate(model.blocks):
        if not getattr(b, "_is_post_op_expansion", False):
            continue
        ll = getattr(b, "_logical_layer", None)
        f = t1.ffn_of_block(b)
        if f is None:
            continue
        baked = _unit_fps(f)
        decl = declared_by_layer.get(ll, Counter())
        undeclared = baked - decl
        n_und = sum(undeclared.values())
        if n_und == 0:
            continue
        if ll not in ALU_LAYERS:
            out_of_scope[f"L{ll}"] += n_und
            continue
        # match against the regenerated post-op families (multiplicity-aware)
        remaining = Counter(undeclared)
        attributed = {}
        for nm, regen_fps in regen:
            inter = remaining & regen_fps
            n = sum(inter.values())
            if n:
                attributed[nm] = n
                remaining -= inter
        n_attr = sum(attributed.values())
        total_undeclared += n_und
        total_attributed += n_attr
        rows.append({
            "block": bi, "layer": ll, "ffn_units": sum(baked.values()),
            "undeclared_rows": n_und,
            "attributed_to_regen": attributed,
            "unattributed_rows": sum(remaining.values()),
        })
        print(f"[P3-d1] block#{bi} L{ll}: {n_und} undeclared rows -> "
              f"{attributed} ({'CLOSED' if not sum(remaining.values()) else 'GAP'})")
    res = {
        "regenerated_families": {nm: sum(mfps.values()) for nm, mfps in regen},
        "per_wrapper": rows,
        "out_of_scope_undeclared_by_layer": dict(out_of_scope),
        "total_undeclared_rows": total_undeclared,
        "total_attributed": total_attributed,
        "PASS": total_undeclared > 0 and total_attributed == total_undeclared,
        "note": (
            "PASS = every undeclared wrapper PureFFN row on the ALU layer "
            "(L14) matches the regenerated l10_post_op_attach construction "
            "fingerprint-exact (the strengthen/suppress mutations included) "
            "— exactly T1-b's 4,616 L14 undeclared rows, closed at the "
            "module level.  The 'undeclared' rows are not "
            "undeclared-by-mystery: they are the documented post-op classes "
            "(zeroing / addsub byte propagation / carry x3 / bitwise "
            "propagation) whose weights those classes bake themselves — "
            "outside the FFNRule IR by design, inside the l10_ops.py "
            "authoring by construction.  The out-of-scope residual "
            "(L4/L6/L7/L21 wrapper rows) is the non-ALU tail surface T1-b "
            "already enumerated (L21 = the l10 tail wrappers; L6 routing; "
            "L7 operand-gather wrappers) — phase-1/2 attributed their "
            "per-op slices."
        ),
    }
    _report["lemmas"]["P3d1_l10_postop_provenance"] = res
    print(f"[P3-d1] L10 post-op provenance: {total_attributed}/"
          f"{total_undeclared} undeclared ALU wrapper rows attributed "
          f"(out-of-scope residual {dict(out_of_scope)}) -> "
          f"{'PASS' if res['PASS'] else 'FAIL'}")
    return res


# ---------------------------------------------------------------------------
# P3-d2: whole-module composite provenance (param-exact regeneration)
# ---------------------------------------------------------------------------

class _DummyBlock:
    def __init__(self):
        self.post_ops = []
        self.ffn = None


def regenerate_composites(model, layout):
    """Regenerate the whole-module ALU composites exactly as the attach ops
    construct them in this (lookup-mode) build."""
    from neural_vm.unified_compiler.ops.shared import _as_setdim_proxy
    from neural_vm.unified_compiler.ops import alu_ops
    from neural_vm.efficient_alu_addsub_split import AddSub5StageBlock
    from neural_vm import efficient_alu_neural as eau

    dp = layout.dim_positions
    BD = _as_setdim_proxy(dp)
    S = 100.0
    out = []

    # AddSub5StageBlock: attached at BOTH the L8-anchor and L9-anchor blocks
    out.append(("AddSub5StageBlock@l8_anchor", AddSub5StageBlock(S, BD)))
    out.append(("AddSub5StageBlock@l9_anchor", AddSub5StageBlock(S, BD)))
    # FlattenedALUMul: L12 attach
    out.append(("FlattenedALUMul@l12_attach",
                eau.FlattenedALUMul.build_fully_baked(S, BD)))
    # ALUShiftComposite: assembled by the 5 stage ops through the shared
    # builder; the install op REPLACES block.ffn with builder.composite.
    blk = _DummyBlock()
    for op in alu_ops.make_alu_shift_composite_ops():
        op.declarative_bake_fn(blk, dp, S)
    if blk.ffn is not None:
        out.append(("ALUShiftComposite@l13_attach", blk.ffn))
    elif blk.post_ops:
        out.append(("ALUShiftComposite@l13_attach", blk.post_ops[-1]))
    # FlattenedDivMod: assembled by the 4 divmod stage ops
    blk = _DummyBlock()
    for op in alu_ops.make_alu_divmod_composite_ops("lookup"):
        op.declarative_bake_fn(blk, dp, S)
    if blk.post_ops:
        out.append(("FlattenedDivMod@l10_install", blk.post_ops[-1]))
    return out


def composite_module_provenance(model, layout):
    """P3-d2: the whole-module composite wrapper blocks == regenerated
    modules, param-exact (bitwise; where the bake's right_size_ffns pass
    pruned dead hidden units AFTER the attach, verified as row-subset +
    pruned-count instead of shape-equality)."""
    import torch

    def tensors_of(mod):
        return {k: (t.detach().to(torch.float64) if isinstance(t, torch.Tensor)
                    else None)
                for k, t in mod.state_dict().items()}

    def compare(rten, bten):
        """(ok, n_pruned, details): bitwise-exact, or every differing tensor
        a hidden-unit right-size subset (rows of the regen containing all
        baked rows bitwise)."""
        pruned_total = 0
        details = []
        for k in sorted(set(rten) | set(bten)):
            if k not in rten or k not in bten:
                return (False, 0, [f"key set mismatch at {k}"])
            a, b = rten[k], bten[k]
            if a is None or b is None:
                continue
            if a.shape == b.shape:
                if not torch.equal(a, b):
                    return (False, 0, [f"tensor {k} differs"])
                continue
            # hidden-unit prune: regen dim > baked dim along ONE axis
            if a.dim() == 2 and b.dim() == 2:
                if a.shape[1] == b.shape[1] and a.shape[0] > b.shape[0]:
                    rows_a = {a[i].numpy().tobytes()
                              for i in range(a.shape[0])}
                    if all(b[i].numpy().tobytes() in rows_a
                           for i in range(b.shape[0])):
                        pruned_total += a.shape[0] - b.shape[0]
                        details.append(f"{k}: {a.shape[0]}->{b.shape[0]} "
                                       f"right-size subset-exact")
                        continue
                if a.shape[0] == b.shape[0] and a.shape[1] > b.shape[1]:
                    cols_a = {a[:, j].numpy().tobytes()
                              for j in range(a.shape[1])}
                    if all(b[:, j].numpy().tobytes() in cols_a
                           for j in range(b.shape[1])):
                        pruned_total += a.shape[1] - b.shape[1]
                        details.append(f"{k}: {a.shape[1]}->{b.shape[1]} "
                                       f"right-size subset-exact")
                        continue
            if a.dim() == 1 and b.dim() == 1 and a.shape[0] > b.shape[0]:
                from collections import Counter as _C
                ca, cb = _C(a.tolist()), _C(b.tolist())
                if all(cb[v] <= ca[v] for v in cb):
                    pruned_total += a.shape[0] - b.shape[0]
                    details.append(f"{k}: {a.shape[0]}->{b.shape[0]} "
                                   f"right-size subset-exact")
                    continue
            return (False, 0, [f"shape mismatch {k}: {tuple(a.shape)} vs "
                               f"{tuple(b.shape)}"])
        return (True, pruned_total, details)

    regen = regenerate_composites(model, layout)
    baked = defaultdict(list)
    for bi, b in enumerate(model.blocks):
        if not getattr(b, "_is_post_op_expansion", False):
            continue
        name = type(b.ffn).__name__
        if name in ("AddSub5StageBlock", "FlattenedALUMul", "ALUShiftComposite",
                    "FlattenedDivMod"):
            baked[name].append((bi, b.ffn))
    rows = []
    matched_all = True
    used = set()
    for nm, mod in regen:
        mtype = type(mod).__name__
        rten = tensors_of(mod)
        best = None
        note = None
        for bi, bmod in baked.get(mtype, []):
            if bi in used:
                continue
            ok, pruned, details = compare(rten, tensors_of(bmod))
            if ok:
                best = bi
                note = ("param-exact" if not pruned else
                        f"param-exact modulo right_size_ffns "
                        f"({pruned} dead units pruned; "
                        f"{details[:3]})")
                used.add(bi)
                break
            if details and best is None:
                note = f"no match: {details[:2]}"
        row = {"module": nm, "type": mtype,
               "matched_baked_block": best, "verdict": note}
        rows.append(row)
        matched_all &= best is not None
        print(f"[P3-d2] {nm}: -> "
              f"{f'block#' + str(best) if best is not None else 'NO MATCH'} "
              f"({note})")
    unbaked = {k: [bi for bi, _ in v] for k, v in baked.items()}
    res = {
        "baked_composite_blocks": unbaked,
        "regenerated": rows,
        "PASS": matched_all,
        "note": (
            "The composites are whole-module wrapper blocks (no W_up of "
            "their own — invisible to the T1-b unit bijection by "
            "construction).  Provenance = param-exact regeneration: the "
            "attach ops' own constructors, run under this build's "
            "dim_positions, reproduce every tensor bitwise — except where "
            "right_size_ffns (phase 1200) pruned dead hidden units AFTER "
            "the attach (phase 1180+), verified as bitwise row-subset + "
            "pruned count.  Their SEMANTICS are proven by the "
            "operand-domain exhaustion (P3-f) through real frames + the "
            "load-bearingness ablation (P3-d4)."
        ),
    }
    _report["lemmas"]["P3d2_composite_provenance"] = res
    print(f"[P3-d2] composite provenance -> {'PASS' if res['PASS'] else 'FAIL'}")
    return res


# ---------------------------------------------------------------------------
# P3-d3: the cmp_h4_qveto overlay (signature + measured effect)
# ---------------------------------------------------------------------------

def cmp_h4_qveto_overlay(model, layout):
    """P3-d3: the cmp family's declared post-bake attention patch
    (model_ops.make_cmp_h4_qveto_op — unconditional at the tip) is verified
    DORMANT in this bake: (i) the patch's declared target (blocks[17] head
    4) has NO CONST-reading K slots in this build (the trigger surface is
    empty, so the bake loop writes nothing); (ii) no block anywhere in the
    model carries the -1e5-at-CMP-lane signature.  The cmp proof therefore
    does NOT depend on this overlay — recorded as the P2-b
    dormant-declaration pattern (a declared patch whose authoring-shape
    trigger does not exist in the retired golden bake)."""
    import torch

    dp = layout.dim_positions
    CMP_OPS = ("OP_EQ", "OP_NE", "OP_LT", "OP_GT", "OP_LE", "OP_GE")
    # (i) the declared target's trigger surface
    attn17 = getattr(model.blocks[17], "attn", None)
    target = None
    if attn17 is not None and hasattr(attn17, "W_q"):
        H = attn17.num_heads
        hd = attn17.W_q.shape[0] // H
        wk = attn17.W_k.data
        wk = wk.to_dense() if wk.layout != torch.strided else wk
        kc = wk[4 * hd:4 * hd + hd, dp["CONST"]]
        target = {
            "block": 17, "num_heads": H, "head_dim": hd,
            "veto_slots_K_CONST_gt1": [s for s in range(hd)
                                       if float(kc[s]) > 1.0],
            "note": "the patch's bake writes only when this list is "
                    "non-empty; the docstring's authoring shape (13 heads, "
                    "slots {0, 33}) does not exist in this bake (11 heads, "
                    "head-4 K@CONST all-zero)",
        }
    # (ii) global signature absence
    global_hits = []
    for bi, blk in enumerate(model.blocks):
        attn = getattr(blk, "attn", None)
        if attn is None or not hasattr(attn, "W_q"):
            continue
        wq = attn.W_q.data
        wq = wq.to_dense() if wq.layout != torch.strided else wq
        for lane in CMP_OPS:
            col = wq[:, dp[lane]]
            hits = torch.nonzero(col == -1e5).flatten().tolist()
            if hits:
                global_hits.append({"block": bi, "lane": lane,
                                    "rows": hits[:8]})
    dormant = (target is not None
               and not target["veto_slots_K_CONST_gt1"]
               and not global_hits)
    res = {
        "patch": "model_ops.make_cmp_h4_qveto_op (phase 1450, unconditional)",
        "declared_target": target,
        "global_signature_scan": global_hits,
        "DORMANT": dormant,
        "PASS": dormant,
        "note": (
            "PASS (= DORMANT verified): the cmp_h4_qveto overlay is declared "
            "and unconditional, but in the 1c04c3fd bake its trigger "
            "surface does not exist — blocks[17] head 4's K reads nothing at "
            "CONST (the authoring shape was the 13-head pre-retirement "
            "model; this bake has 11 heads there), so the bake loop is a "
            "no-op, and no -1e5-at-CMP-lane cell exists anywhere in the "
            "model.  The cmp family's operand-clean story in THIS bake "
            "therefore rests entirely on the declared wiring (P3-b/P3-e) — "
            "the overlay is a documented dormant declaration, the same "
            "pattern as P2-b's LEV heads 4-11."
        ),
    }
    _report["lemmas"]["P3d3_cmp_h4_qveto"] = res
    print(f"[P3-d3] cmp_h4_qveto: trigger surface "
          f"{target['veto_slots_K_CONST_gt1'] if target else '?'} at "
          f"blocks[17] (H={target['num_heads'] if target else '?'}), "
          f"global -1e5@CMP-lane hits={len(global_hits)} -> "
            f"{'DORMANT (verified)' if dormant else 'ACTIVE?!'}")
    return res


# ---------------------------------------------------------------------------
# P3-d4: load-bearingness ablation
# ---------------------------------------------------------------------------

def _arbitrated_bytes(model, prog):
    """REAL forward vs DraftVM oracle on the arbitrated PC/AX bytes —
    the T1-e part-(2) construction, full list (not capped)."""
    import torch
    from neural_vm.vm_step import Token

    STEP = Token.STEP_TOKENS
    tape, vm, prompt_len = t1._tape(prog["bytecode"], prog.get("data", b""))
    n_steps = (len(tape) - prompt_len) // STEP
    from neural_vm.verification.faithful_interpreter import ModelExactForward
    lr = ModelExactForward(model).forward(tape)
    mm = []
    for step in range(n_steps):
        for off in (1, 2, 3, 4, 6, 7, 8, 9):
            i = prompt_len + step * STEP + off - 1
            if i + 1 >= len(tape):
                continue
            tok = tape[i + 1]
            if not (0 <= tok < 256):
                continue
            ar = int(lr[i].argmax())
            if ar != tok:
                mm.append({"step": step, "off": off, "real": ar, "oracle": tok})
    return mm


def loadbearing_ablation(model, layout):
    """P3-d4: for each composite module / L10 post-op wrapper, swap the
    block's FFN for the identity on the op's real battery frame and measure
    the arbitrated-byte delta.  Load-bearing = the op's verdict bytes change
    (the brief's explicit finding: are the imperative blocks load-bearing?)."""
    import torch.nn as nn

    class IdentityFFN(nn.Module):
        def forward(self, x):
            return x

    batteries = {
        # byte-crossing operand values so the byte-propagation / carry
        # wrappers are actually exercised (byte-0-only values would make
        # them vacuously non-load-bearing)
        "ADD": {"name": "add_battery",
                "bytecode": [t1.packed("IMM", 0xFF), t1.packed("PSH"),
                             t1.packed("IMM", 0x01), t1.packed("ADD"),
                             t1.packed("NOP"), t1.packed("EXIT")]},
        "SUB": {"name": "sub_battery",
                "bytecode": [t1.packed("IMM", 0x100), t1.packed("PSH"),
                             t1.packed("IMM", 1), t1.packed("SUB"),
                             t1.packed("NOP"), t1.packed("EXIT")]},
        "AND": {"name": "and_battery",
                "bytecode": [t1.packed("IMM", 0xF0F0), t1.packed("PSH"),
                             t1.packed("IMM", 0x1F1F), t1.packed("AND"),
                             t1.packed("NOP"), t1.packed("EXIT")]},
        "OR": {"name": "or_battery",
               "bytecode": [t1.packed("IMM", 0xF0F0), t1.packed("PSH"),
                            t1.packed("IMM", 0x0F0F), t1.packed("OR"),
                            t1.packed("NOP"), t1.packed("EXIT")]},
        "XOR": {"name": "xor_battery",
                "bytecode": [t1.packed("IMM", 0xF0F0), t1.packed("PSH"),
                             t1.packed("IMM", 0x3C3C), t1.packed("XOR"),
                             t1.packed("NOP"), t1.packed("EXIT")]},
        "SHL": {"name": "shl_battery",
                "bytecode": [t1.packed("IMM", 0x0F0), t1.packed("PSH"),
                             t1.packed("IMM", 4), t1.packed("SHL"),
                             t1.packed("NOP"), t1.packed("EXIT")]},
        "SHR": {"name": "shr_battery",
                "bytecode": [t1.packed("IMM", 0xF00), t1.packed("PSH"),
                             t1.packed("IMM", 4), t1.packed("SHR"),
                             t1.packed("NOP"), t1.packed("EXIT")]},
        "MUL": {"name": "mul_battery",
                "bytecode": [t1.packed("IMM", 0xFF), t1.packed("PSH"),
                             t1.packed("IMM", 0xFF), t1.packed("MUL"),
                             t1.packed("NOP"), t1.packed("EXIT")]},
        "DIV": {"name": "div_battery",
                "bytecode": [t1.packed("IMM", 0x1234), t1.packed("PSH"),
                             t1.packed("IMM", 3), t1.packed("DIV"),
                             t1.packed("NOP"), t1.packed("EXIT")]},
        "MOD": {"name": "mod_battery",
                "bytecode": [t1.packed("IMM", 0x1234), t1.packed("PSH"),
                             t1.packed("IMM", 3), t1.packed("MOD"),
                             t1.packed("NOP"), t1.packed("EXIT")]},
        "EQ": {"name": "eq_battery",
               "bytecode": [t1.packed("IMM", 0x35), t1.packed("PSH"),
                            t1.packed("IMM", 0x17), t1.packed("EQ"),
                            t1.packed("NOP"), t1.packed("EXIT")]},
        "LT": {"name": "lt_battery",
               "bytecode": [t1.packed("IMM", 0x17), t1.packed("PSH"),
                            t1.packed("IMM", 0x35), t1.packed("LT"),
                            t1.packed("NOP"), t1.packed("EXIT")]},
    }
    # which blocks serve which ops: whole-module composites + the L10
    # post-op wrappers, each labeled by its P3-d1 provenance family
    from neural_vm.unified_compiler.ops import alu_ops as _ao
    dp = layout.dim_positions
    bitwise_fps = Counter()
    for r in _ao._l10_bitwise_lookup_rules(100.0):
        fp = t1.rule_fingerprint(r, dp)
        if fp is not None:
            bitwise_fps[fp] += 1
    declared_bitwise_bi = None
    regen_label = {}
    for nm, mod in regenerate_l10_post_ops(model, layout):
        uf = _unit_fps(_inner_pureffn(mod))
        for bi, b in enumerate(model.blocks):
            if (getattr(b, "_is_post_op_expansion", False)
                    and getattr(b, "_logical_layer", None) == 14
                    and bi not in regen_label):
                f = t1.ffn_of_block(b)
                if f is None:
                    continue
                buf = _unit_fps(f)
                if sum((buf & uf).values()) == sum(buf.values()) \
                        and sum(buf.values()) == sum(uf.values()):
                    regen_label[bi] = nm.split(" ")[0]
    for bi, b in enumerate(model.blocks):
        if (getattr(b, "_is_post_op_expansion", False)
                and getattr(b, "_logical_layer", None) == 14):
            f = t1.ffn_of_block(b)
            if f is None:
                continue
            uf = _unit_fps(f)
            if sum((uf & bitwise_fps).values()) == sum(uf.values()) \
                    and sum(uf.values()) == 1536:
                declared_bitwise_bi = bi
    targets = []
    for bi, b in enumerate(model.blocks):
        if not getattr(b, "_is_post_op_expansion", False):
            continue
        if bi == declared_bitwise_bi:
            continue
        ll = getattr(b, "_logical_layer", None)
        tname = type(b.ffn).__name__
        if tname == "AddSub5StageBlock":
            targets.append((bi, f"#{bi} L{ll} AddSub5StageBlock",
                            ("ADD", "SUB")))
        elif tname == "FlattenedDivMod":
            targets.append((bi, f"#{bi} L{ll} FlattenedDivMod", ("DIV", "MOD")))
        elif tname == "FlattenedALUMul":
            targets.append((bi, f"#{bi} L{ll} FlattenedALUMul", ("MUL",)))
        elif tname == "ALUShiftComposite":
            targets.append((bi, f"#{bi} L{ll} ALUShiftComposite",
                            ("SHL", "SHR")))
        elif tname == "PureFFN" and ll == 14 and bi in regen_label:
            fam = regen_label[bi]
            f = t1.ffn_of_block(b)
            H = f.W_up.data.shape[0]
            ops = {8: ("ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "MUL",
                       "DIV", "MOD"),
                   1536: ("ADD", "SUB", "AND", "OR", "XOR", "MUL", "DIV",
                          "MOD"),
                   512: ("ADD", "SUB")}.get(H, ())
            targets.append((bi, f"#{bi} L{ll} PureFFN H={H} ({fam})", ops))
    if declared_bitwise_bi is not None:
        targets.append((declared_bitwise_bi,
                        f"#{declared_bitwise_bi} L14 PureFFN H=1536 (bitwise "
                        "lookup, DECLARED family l10_alu_postop_attach)",
                        ("AND", "OR", "XOR")))

    rows = []
    for bi, label, ops in targets:
        row = {"block": label, "ops": list(ops), "deltas": {}}
        orig = model.blocks[bi].ffn
        for op in ops:
            prog = batteries.get(op)
            if prog is None:
                continue
            base_mm = _arbitrated_bytes(model, prog)
            model.blocks[bi].ffn = IdentityFFN()
            try:
                abl_mm = _arbitrated_bytes(model, prog)
            finally:
                model.blocks[bi].ffn = orig
            base_set = {(m["step"], m["off"]) for m in base_mm}
            abl_set = {(m["step"], m["off"]) for m in abl_mm}
            abl_by = {(m["step"], m["off"]): m for m in abl_mm}
            changed = [{"step": k[0], "off": k[1],
                        "base": m["real"], "ablated": abl_by[k]["real"],
                        "oracle": abl_by[k]["oracle"]}
                       for k in base_set & abl_set
                       for m in base_mm
                       if (m["step"], m["off"]) == k
                       and m["real"] != abl_by[k]["real"]][:6]
            new = [abl_by[k] for k in abl_set - base_set][:6]
            row["deltas"][op] = {
                "baseline_mismatches": len(base_mm),
                "ablated_mismatches": len(abl_mm),
                "n_changed_bytes": len(changed),
                "n_new_mismatches": len(abl_set - base_set),
                "changed_sample": changed,
                "new_sample": new,
                "load_bearing": bool(abl_mm != base_mm),
            }
        rows.append(row)
        deltas = {k: v["load_bearing"] for k, v in row["deltas"].items()}
        print(f"[P3-d4] {label}: load_bearing={deltas}")
    res = {"battery_note": "identity-swap of the block's FFN on the op's "
                           "6-instr battery; load_bearing = the arbitrated "
                           "PC/AX bytes change vs the unablated forward.  "
                           "CAVEAT (measured this phase): every MUL battery "
                           "baseline is NaN-poisoned (P3-f: the L21 tail "
                           "wrapper's 1e14-blocker units overflow to "
                           "silu(-inf)=NaN on MUL-context tapes, argmax 0 "
                           "everywhere) — the MUL column's load_bearing=False "
                           "rows are measured against a collapsed baseline "
                           "and are NOT sound verdicts; see the doc's P3-d4 "
                           "disposition.",
           "ablations": rows}
    _report["lemmas"]["P3d4_loadbearing"] = res
    return res


# ---------------------------------------------------------------------------
# P3-e: snap exhaustion (OP-gated + table owners + regenerated carry rules)
# ---------------------------------------------------------------------------

def snap_all(model, layout, unit_maps):
    for opname in PHASE_OPS:
        p1.op_snap_exhaustion(model, layout, opname, unit_maps)
        _report["lemmas"].setdefault("P3e1_op_threshold", {})[opname] = \
            dict(p1._report["lemmas"]["P1c_op_threshold"][opname])
        flush_report()
    return _report["lemmas"]["P3e1_op_threshold"]


def owner_snap(model, layout, unit_maps, cap=65536):
    """P3-e2: the snap exhaustion for the TABLE families (by owning op) and
    the regenerated L10 carry-propagation rule lists (against their wrapper
    FFN rows)."""
    import torch

    dp = layout.dim_positions
    inv = t1.layer_rule_inventory(layout)

    def snap_rules(rules_iter, label):
        stats = {"label": label, "n_rules": 0, "n_exhausted_full": 0,
                 "n_capped": 0, "n_no_unit_row": 0, "n_located_via_overlay": 0,
                 "assignments_checked": 0, "n_boundary_band": 0,
                 "max_snap_dust": 0.0, "violations": []}
        for ll, op_n, r in rules_iter:
            stats["n_rules"] += 1
            fp = t1.rule_fingerprint(r, dp)
            if fp is None:
                stats["n_no_unit_row"] += 1
                continue
            fmap = unit_maps.get(ll, {})
            cands = fmap.get(fp)
            via_overlay = False
            if not cands:
                fp2, _trig = p1.overlay_fingerprint(fp, dp)
                cands = fmap.get(fp2)
                if cands:
                    via_overlay = True
                    stats["n_located_via_overlay"] += 1
            if not cands:
                stats["n_no_unit_row"] += 1
                if len(stats["violations"]) < 12:
                    stats["violations"].append(
                        {"layer": ll, "op": op_n, "rule": r.name,
                         "kind": "no-bake-row"})
                continue
            ffn, u = cands[0]
            dims = t1._rule_cond_dims(r)
            dim_cols = [d.resolve(dp) for d in dims]
            n = len(dim_cols)
            if n == 0:
                continue
            if (1 << n) <= cap:
                stats["n_exhausted_full"] += 1
                bits = torch.arange(1 << n)
                A = torch.zeros(1 << n, n, dtype=torch.float64)
                for k in range(n):
                    A[:, k] = ((bits >> k) & 1).to(torch.float64)
            else:
                stats["n_capped"] += 1
                g = torch.Generator().manual_seed(0)
                A = torch.randint(0, 2, (cap, n), generator=g,
                                  dtype=torch.float64)
            w_up = torch.tensor(
                [float(ffn.W_up.data[u, c]) for c in dim_cols],
                dtype=torch.float64)
            w_g = torch.tensor(
                [float(ffn.W_gate.data[u, c]) for c in dim_cols],
                dtype=torch.float64)
            up_v = A @ w_up + float(ffn.b_up.data[u])
            gate_v = A @ w_g + float(ffn.b_gate.data[u])
            stats["assignments_checked"] += int(A.shape[0])
            hidden_v = torch.nn.functional.silu(up_v) * gate_v
            band = up_v.abs() < 36.0
            stats["n_boundary_band"] += int(band.sum())
            off = ~band
            if int(off.sum()):
                expect_v = torch.where(up_v > 0, up_v * gate_v,
                                       torch.zeros_like(up_v))
                dust_v = (hidden_v - expect_v)[off].abs()
                stats["max_snap_dust"] = max(stats["max_snap_dust"],
                                             float(dust_v.max()))
                bad = dust_v > 1e-6
                if bool(bad.any()) and len(stats["violations"]) < 12:
                    for ix in torch.nonzero(bad).flatten().tolist()[:4]:
                        stats["violations"].append(
                            {"layer": ll, "op": op_n, "rule": r.name,
                             "kind": "dust", "dust": float(dust_v[ix])})
        stats["PASS"] = (stats["max_snap_dust"] <= 1e-6 and not
                         [v for v in stats["violations"]
                          if v["kind"] == "dust"])
        return stats

    out = {}
    for owner in TABLE_OWNER_OPS:
        rules_iter = ((ll, op_n, r) for ll in sorted(inv)
                      for op_n, r in inv[ll] if op_n == owner)
        stats = snap_rules(rules_iter, owner)
        out[owner] = stats
        print(f"[P3-e2] {owner}: {stats['n_rules']} rules "
              f"({stats['n_exhausted_full']} full / {stats['n_capped']} "
              f"capped; {stats['n_located_via_overlay']} overlay), "
              f"{stats['assignments_checked']} assignments, snap dust "
              f"{stats['max_snap_dust']:.2e}, no-row {stats['n_no_unit_row']} "
              f"-> {'PASS' if stats['PASS'] else 'FAIL'}")
        flush_report()
    # The L10 post-op wrapper FFNs (the mutated imperative surface): their
    # rows are NOT raw rule lowerings — the strengthen/suppress helpers
    # mutate W_up/b_up AFTER _build_l10_carry_post_op lowers the declared
    # rule list (so a raw-fingerprint snap would be dishonest).  What IS
    # meaningful and honest: the threshold-snap property of every MUTATED
    # row over its OWN condition domain (each row is still a silu threshold
    # gate; the snap says the boolean semantics is exact off the boundary
    # band).  Provenance of the rows themselves is P3-d1 (regeneration
    # verbatim, mutations included); their semantics ride P3-f.
    regen_by_size = defaultdict(list)
    for nm, mod in regenerate_l10_post_ops(model, layout):
        f = _inner_pureffn(mod)
        if f is not None:
            regen_by_size[f.W_up.data.shape[0]].append((nm, f))
    for bi, b in enumerate(model.blocks):
        if (getattr(b, "_is_post_op_expansion", False)
                and getattr(b, "_logical_layer", None) != 14):
            continue
        if not getattr(b, "_is_post_op_expansion", False):
            continue
        f = t1.ffn_of_block(b)
        if f is None:
            continue
        H = f.W_up.data.shape[0]
        if H not in regen_by_size:
            continue
        # attribute the wrapper to its regenerated family (P3-d1 closure)
        uf = _unit_fps(f)
        fam = None
        for nm, rf in regen_by_size[H]:
            ruf = _unit_fps(rf)
            if sum((uf & ruf).values()) == sum(uf.values()) \
                    and sum(uf.values()) == sum(ruf.values()):
                fam = nm.split(" ")[0]
                break
        if fam is None:
            continue
        # per-row threshold snap over the row's own nonzero W_up columns
        dust = 0.0
        assign = 0
        band_n = 0
        viol = []
        cap_rows = 65536
        for u in range(H):
            nz = torch.nonzero(f.W_up.data[u]).flatten().tolist()
            n = len(nz)
            if n == 0:
                continue
            if (1 << n) <= cap_rows:
                bits = torch.arange(1 << n)
                A = torch.zeros(1 << n, n, dtype=torch.float64)
                for k in range(n):
                    A[:, k] = ((bits >> k) & 1).to(torch.float64)
            else:
                g = torch.Generator().manual_seed(0)
                A = torch.randint(0, 2, (cap_rows, n), generator=g,
                                  dtype=torch.float64)
            w_up = f.W_up.data[u][nz].to(torch.float64)
            w_g = f.W_gate.data[u][nz].to(torch.float64)
            up_v = A @ w_up + float(f.b_up.data[u])
            gate_v = A @ w_g + float(f.b_gate.data[u])
            assign += int(A.shape[0])
            hidden_v = torch.nn.functional.silu(up_v) * gate_v
            off = up_v.abs() >= 36.0
            band_n += int((~off).sum())
            if int(off.sum()):
                expect_v = torch.where(up_v > 0, up_v * gate_v,
                                       torch.zeros_like(up_v))
                dv = (hidden_v - expect_v)[off].abs()
                dust = max(dust, float(dv.max()))
                if float(dv.max()) > 1e-6 and len(viol) < 8:
                    viol.append({"unit": u, "dust": float(dv.max())})
        stats = {"label": f"wrapper_row_snap block#{bi} ({fam})", "H": H,
                 "assignments_checked": assign, "boundary_band": band_n,
                 "max_snap_dust": dust, "violations": viol,
                 "PASS": dust <= 1e-6,
                 "note": "threshold-snap of the MUTATED rows over their own "
                         "condition domain (raw rule fingerprints do not "
                         "apply — the strengthen/suppress helpers mutate "
                         "the lowered rows; provenance is P3-d1)"}
        out[f"wrapper_rows_block{bi}"] = stats
        print(f"[P3-e2] wrapper rows block#{bi} ({fam}, H={H}): "
              f"{assign} assignments, dust {dust:.2e} -> "
              f"{'PASS' if stats['PASS'] else 'FAIL'}")
    _report["lemmas"]["P3e2_owner_threshold"] = out
    flush_report()
    return out


# ---------------------------------------------------------------------------
# P3-f: operand-domain batteries (matrices + boundaries), full differential
# ---------------------------------------------------------------------------

def packed32(op_name, imm):
    return t1.opval(op_name) | (imm << 8)


def matrix_programs(opname, pairs, per_prog=9, tag=None, triangle_first=False):
    P = t1.packed
    progs = []
    tag = tag or opname.lower()
    for k in range(0, len(pairs), per_prog):
        chunk = pairs[k:k + per_prog]
        code = []
        for pair in chunk:
            a, b = pair
            code += [P("IMM", a), P("PSH"), P("IMM", b), P(opname)]
        code += [P("NOP"), P("EXIT")]
        progs.append({"name": f"{tag}_m{k // per_prog:02d}",
                      "bytecode": code,
                      "triangle": triangle_first and k == 0})
    return progs


def _neg32(x):
    """A clean 32-bit two's-complement constant program prefix: IMM with a
    raw NEGATIVE int (the native packing the model relays byte-faithfully —
    P1-f imm_native_neg1)."""
    return packed32("IMM", -((x ^ 0xFFFFFFFF) + 1)) if x > 0x7FFFFF else \
        t1.packed("IMM", x)


def value_prefix(v):
    """Best encoding of a 32-bit constant into AX, dodging the IMM-A fork:
    small positives via IMM; large values via the raw-negative native
    packing (two's complement)."""
    if v <= 0x7FFFFF:
        return [t1.packed("IMM", v)]
    return [packed32("IMM", v - (1 << 32))]


def sign_cross_pairs():
    """cmp operand pairs whose signed and unsigned orders DISAGREE (the
    sign-crossing battery).  Constants built with the raw-negative packing."""
    return [
        (0xFFFFFFFF, 0), (0, 0xFFFFFFFF), (0xFFFFFFFF, 1), (1, 0xFFFFFFFF),
        (0x80000000, 1), (1, 0x80000000), (0x80000000, 0xFFFFFFFF),
        (0xFFFFFFFF, 0x80000000), (0xFFFFFFFF, 0x7FFFFF),
        (0x7FFFFF, 0xFFFFFFFF),
    ]


def pair_programs(opname, pairs, tag, per_prog=9, triangle_first=True):
    """Sign-crossing / bespoke-constant pairs, packed 9 per program."""
    P = t1.packed
    progs = []
    for k in range(0, len(pairs), per_prog):
        chunk = pairs[k:k + per_prog]
        code = []
        for a, b in chunk:
            code += value_prefix(a) + [P("PSH")] + value_prefix(b) + [P(opname)]
        code += [P("NOP"), P("EXIT")]
        progs.append({"name": f"{tag}_{k // per_prog:02d}", "bytecode": code,
                      "triangle": triangle_first and k == 0})
    return progs


def boundary_programs():
    """Packed boundary batteries: carry chains, borrows, byte patterns,
    shift edges, MUL overflow, DIV/MOD edges, cmp equal-operand edges."""
    P = t1.packed
    B = []

    def packed_boundary(name, opname, pairs, triangle=0):
        progs = []
        for k in range(0, len(pairs), 9):
            chunk = pairs[k:k + 9]
            code = []
            for a, b in chunk:
                code += value_prefix(a) + [P("PSH")] + value_prefix(b) \
                    + [P(opname)]
            code += [P("NOP"), P("EXIT")]
            progs.append({"name": f"{name}_{k // 9:02d}", "bytecode": code,
                          "triangle": k == 0 and triangle == 0})
        return progs

    B += packed_boundary("add_boundary", "ADD", [
        (0xFF, 1), (0xFE, 2), (0xFFF, 1), (0xFFFF, 1), (0x7FFFFF, 1),
        (0x7F, 0x7F), (0, 0), (0x7FFFFF, 0x7FFFFF),
        # 32-bit wrap: 0xFFFFFFFF (native -1) + 1
    ])
    B.append({"name": "add_wrap32",
              "bytecode": [packed32("IMM", -1), P("PSH"), P("IMM", 1),
                           P("ADD"), P("NOP"), P("EXIT")], "triangle": True})
    B += packed_boundary("sub_boundary", "SUB", [
        (0, 1), (0x100, 1), (0x10000, 1), (0x100, 0x100), (0x80, 0x80),
        (1, 0xFFFF), (0x7FFFFF, 0x7FFFFF), (0, 0), (0xFFFF, 0xFFFF),
    ])
    B.append({"name": "sub_wrap32",
              "bytecode": [packed32("IMM", -1), P("PSH"), P("IMM", 1),
                           P("SUB"), P("NOP"), P("EXIT")], "triangle": True})
    for op in ("AND", "OR", "XOR"):
        B += packed_boundary(f"{op.lower()}_boundary", op, [
            (0xF0, 0x0F), (0xFF, 0xFF), (0xAA, 0x55), (0, 0xFF), (0xFF, 0),
            (0xF0F0, 0x0F0F), (0xF0F0, 0x1F1F), (0xF0F0, 0x3C3C),
            (0x1234, 0x1234),
        ])
    B += packed_boundary("shl_edge", "SHL", [
        (0xFF, 4), (0xF0, 4), (0x0F, 4), (0xFF, 8), (0xFF, 15), (0x8000, 1),
        (0xFFFF, 1), (0xFF, 0), (0x0F0, 4),
    ])
    B += packed_boundary("shr_edge", "SHR", [
        (0xFF, 4), (0xF0, 4), (0x0F, 4), (0xFF, 8), (0xFF, 15), (0x8000, 1),
        (0xFF, 0), (0xF00, 4), (0x1234, 4),
    ])
    B += packed_boundary("mul_boundary", "MUL", [
        (0xFF, 0xFF), (0xFFF, 0xFFF), (0xFFFF, 0xFF), (251, 251),
        (0, 0xFFFF), (1, 0xFFFF), (0x1234, 0x1234), (0xFF, 1), (1, 1),
    ])
    for op in ("DIV", "MOD"):
        B += packed_boundary(f"{op.lower()}_boundary", op, [
            (255, 7), (252, 12), (0, 5), (5, 0), (0, 0), (0xFFFF, 3),
            (0x1234, 1), (3, 0xFFFF), (0x1234, 3),
        ])
    for op in ("EQ", "NE", "LT", "GT", "LE", "GE"):
        B += packed_boundary(f"{op.lower()}_eq", op, [
            (0x35, 0x35), (0, 0), (0, 1), (1, 0), (0xFF, 0xFF),
            (0xF0F0, 0xF0F0), (1, 0xFF), (0xFF, 1), (0x1234, 0x1234),
        ])
    return B


def alu_batteries():
    """The phase-3 battery set.  FULL 16x16 nibble-pair matrices for the
    seven family cores (ADD/SUB/AND/LT/MUL/DIV/SHL — the families the other
    nine ops share wiring with); STRATIFIED 64-pair matrices for the rest;
    packed boundary batteries; sign-crossing pairs (native negative packing);
    cmp consumption; the shared-class re-emission probes."""
    from itertools import product
    P = t1.packed
    nibbles = list(range(16))
    bats = []
    # --- the 16x16 nibble-pair matrices (byte-0 operand core) ---
    for opname in ("ADD", "SUB", "AND", "LT", "MUL", "DIV", "SHL"):
        bats += matrix_programs(opname, list(product(nibbles, nibbles)),
                                triangle_first=True)
    # --- stratified 64-pair matrices (b-boundaries across all a) ---
    strat = [(a, b) for a in nibbles for b in (0, 7, 8, 15)]
    for opname in ("NE", "GT", "LE", "GE", "OR", "XOR", "MOD", "SHR"):
        bats += matrix_programs(opname, strat, triangle_first=True)
    # shifts' second axis: values x amounts for the SHR core (SHL full above)
    bats += matrix_programs(
        "SHR", [(v, k) for v in (1, 3, 7, 15, 31, 63, 127, 255)
                for k in range(16)], tag="shr_amt")
    # --- boundary batteries (packed) ---
    bats += boundary_programs()
    # --- sign-crossing pairs (bespoke negative encodings) ---
    for op in ("EQ", "NE", "LT", "GT", "LE", "GE"):
        bats += pair_programs(op, sign_cross_pairs(), f"{op.lower()}_signx")
    # --- cmp result consumption (BZ on the cmp output) ---
    bats.append({"name": "cmp_consume_bz",
                 "bytecode": [P("IMM", 3), P("PSH"), P("IMM", 5), P("LT"),
                              P("BZ", 6), P("IMM", 99), P("EXIT"),
                              P("IMM", 42), P("EXIT")], "triangle": True})
    bats.append({"name": "cmp_consume_bnz",
                 "bytecode": [P("IMM", 3), P("PSH"), P("IMM", 5), P("GT"),
                              P("BZ", 8), P("IMM", 99), P("EXIT"),
                              P("IMM", 42), P("EXIT")], "triangle": True})
    # --- shared-class probes: re-emission of results with byte-1 high nibble
    for build, name in [
            ([P("IMM", 0x1234), P("PSH"), P("IMM", 1), P("ADD")],
             "add_reemit_0x1235"),
            ([P("IMM", 0x2000), P("PSH"), P("IMM", 1), P("SUB")],
             "sub_reemit_0x1fff"),
            ([P("IMM", 0x100), P("PSH"), P("IMM", 0x11), P("MUL")],
             "mul_reemit_0x1100"),
            ([P("IMM", 0x1234), P("PSH"), P("IMM", 1), P("DIV")],
             "div_reemit_0x1234"),
            ([P("IMM", 0x123), P("PSH"), P("IMM", 4), P("SHL")],
             "shl_reemit_0x1230"),
            ([P("IMM", 0xF0F0), P("PSH"), P("IMM", 0x0F0F), P("OR")],
             "or_reemit_0xffff"),
            ([P("IMM", 0xF0F0), P("PSH"), P("IMM", 0x1F1F), P("AND")],
             "and_reemit_0x1010"),
            ([P("IMM", 0x1234), P("PSH"), P("IMM", 3), P("MOD")],
             "mod_reemit_0x1")]:
        bats.append({"name": name,
                     "bytecode": build + [P("NOP"), P("NOP"), P("NOP"),
                                          P("EXIT")], "triangle": True})
    return bats


# ---------------------------------------------------------------------------
# the full-record step differential + classification (P3-f / P3-i)
# ---------------------------------------------------------------------------

AX_OFFS = (6, 7, 8, 9)
PC_OFFS = (1, 2, 3, 4)


def _replay_ops(bytecode, data=b""):
    """DraftVM replay: per step the executing opcode byte."""
    from neural_vm.speculative import DraftVM

    vm = DraftVM(list(bytecode))
    vm.load_data(data)
    ops = []
    steps = 0
    while not vm.halted and steps < 80:
        idx = vm.idx
        op = bytecode[idx] & 0xFF if idx < len(bytecode) else -1
        if not vm.step():
            break
        ops.append(op)
        steps += 1
    return ops


_OPNAME_BY_VAL = None


def _opname(opv):
    global _OPNAME_BY_VAL
    if _OPNAME_BY_VAL is None:
        from neural_vm.embedding import Opcode
        _OPNAME_BY_VAL = {
            int(getattr(Opcode, n)): n
            for n in ("LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ",
                      "LEV", "LI", "LC", "SI", "SC", "PSH", "OR", "XOR",
                      "AND", "EQ", "NE", "LT", "GT", "LE", "GE", "SHL", "SHR",
                      "ADD", "SUB", "MUL", "DIV", "MOD", "EXIT", "NOP")}
    return _OPNAME_BY_VAL.get(opv)


ALU_OPNAMES = ("ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "MUL", "DIV",
               "MOD", "EQ", "NE", "LT", "GT", "LE", "GE")


def classify_mismatch(m, ops_exec, prog_name):
    """Tag one arbitrated mismatch with its semantics class (the P2 taxonomy
    + the ALU-specific classes this phase found)."""
    opv = ops_exec[m["step"]] if m["step"] < len(ops_exec) else None
    name = _opname(opv)
    off, real, oracle = m["off"], m["real"], m["oracle"]
    tag = "other"
    if off in (6, 7) and real != oracle:
        if (real & 0x0F) == (oracle & 0x0F) and (real >> 4) == 0 \
                and (oracle >> 4) != 0:
            tag = "nibble_truncation (byte high-nibble dropped)"
        elif (real & 0x0F) == (oracle & 0x0F) and (oracle >> 4) == 0 \
                and (real >> 4) != 0:
            tag = "nibble_inflation (extra high nibble)"
    if off in (7, 8, 9) and name in ("NOP", "EXIT") and real != 0 \
            and oracle == 0:
        tag = "tail_ax_residue (P2 class 1)"
    if off == 6 and name in ("NOP", "EXIT") and real != 0 and oracle == 0:
        tag = "tail_ax_residue (P2 class 1)"
    if off in PC_OFFS and name in ("BZ", "BNZ", "JMP"):
        tag = "branch_target (P1 class)"
    if off == 6 and name in ALU_OPNAMES and real == 1 and oracle != 1:
        tag = "alu_producing_step_byte0_lag (emits 1 at the op step)"
    if off == 6 and name in ALU_OPNAMES and real != oracle:
        tag = tag if tag != "other" else \
            f"alu_step_byte0 (real={real} vs oracle={oracle})"
    if off in (7, 8, 9) and name in ALU_OPNAMES and real != oracle:
        tag = f"alu_result_byte{off - 6}_class (real={real} vs oracle={oracle})"
    return {"prog": prog_name, "step": m["step"], "off": off, "op": name,
            "real": real, "oracle": oracle, "class": tag}


def step_differential_full(model, programs):
    """T1-e with UNLIMITED mismatch records + per-op attribution.  Programs
    flagged triangle=True run the FULL three-way differential (REAL vs DSL
    interpreter vs oracle); the rest run REAL vs oracle only (the
    interpreter invariant is established on the covering triangle subset +
    every random program — the same invariant held at every position in
    phases 1-2)."""
    from neural_vm.verification.faithful_interpreter import (
        IRBlockForward, ModelExactForward,
    )
    from neural_vm.vm_step import Token

    STEP = Token.STEP_TOKENS
    real = ModelExactForward(model)
    interp = None
    results = []
    for prog in programs:
        name = prog["name"]
        tape, vm, prompt_len = t1._tape(prog["bytecode"], prog.get("data", b""))
        n_steps = (len(tape) - prompt_len) // STEP
        lr = real.forward(tape)
        disagree = None
        if prog.get("triangle"):
            if interp is None:
                interp = IRBlockForward(model)
            li = interp.forward(tape)
            region = range(prompt_len - 1, len(tape) - 1)
            disagree = []
            for i in region:
                ar = int(lr[i].argmax())
                ai = int(li[i].argmax())
                if ar != ai:
                    disagree.append({"pos": i, "real": ar, "interp": ai})
        ops_exec = _replay_ops(prog["bytecode"], prog.get("data", b""))
        mm = []
        for step in range(n_steps):
            for off in (1, 2, 3, 4, 6, 7, 8, 9):
                i = prompt_len + step * STEP + off - 1
                if i + 1 >= len(tape):
                    continue
                tok = tape[i + 1]
                if not (0 <= tok < 256):
                    continue
                ar = int(lr[i].argmax())
                if ar != tok:
                    mm.append({"step": step, "off": off, "real": ar,
                               "oracle": tok})
        classified = [classify_mismatch(m, ops_exec, name) for m in mm]
        results.append({
            "name": name,
            "triangle": bool(prog.get("triangle")),
            "n_steps": n_steps,
            "real_vs_interp_mismatch": (len(disagree)
                                        if disagree is not None else None),
            "real_vs_interp_sample": (disagree[:6]
                                      if disagree is not None else None),
            "n_arbitrated_mismatches": len(mm),
            "classified": classified[:200],
            "mismatch_classes": dict(Counter(c["class"]
                                             for c in classified)),
        })
    return results


# ---------------------------------------------------------------------------
# P3-g: random programs over the cumulative opcode set
# ---------------------------------------------------------------------------

def random_programs(n=24, seed=31096):
    import random

    rng = random.Random(seed)
    P = t1.packed
    ALU = [("ADD",), ("SUB",), ("AND",), ("OR",), ("XOR",), ("MUL",),
           ("DIV",), ("MOD",), ("EQ",), ("NE",), ("LT",), ("GT",),
           ("LE",), ("GE",), ("SHL",), ("SHR",)]
    progs = []
    for k in range(n):
        code = []
        body = rng.randint(6, 12)
        stack = 0
        for i in range(body):
            r = rng.random()
            if r < 0.26 or stack == 0:
                v = rng.choice([0, 1, 2, 3, 7, 15, 0xFF, 0xF0, 0x35, 0x17,
                                100, 251, 0xFFF])
                code.append(P("IMM", v))
                stack += 1
            elif r < 0.40:
                code.append(P("PSH"))
                stack += 1
            elif r < 0.78:
                op = rng.choice(ALU)[0]
                code.append(P(op))
                stack -= 1  # binary op pops one
                if stack < 0:
                    stack = 0
            elif r < 0.86:
                code.append(P("NOP"))
            else:
                code.append(P("BZ", rng.randint(0, max(0, len(code)))))
        code.append(P("EXIT"))
        progs.append({"name": f"rand_{k:02d}", "bytecode": code,
                      "triangle": True})
    return progs


# ---------------------------------------------------------------------------
# P3-h: production full_trace
# ---------------------------------------------------------------------------

def production_full_trace(model, layout):
    from neural_vm.speculative import DraftVM
    from neural_vm.verification.faithful_autoregressive import (
        FaithfulAutoregressiveRunner,
    )
    P = t1.packed

    def oracle_steps(bytecode, data=b""):
        vm = DraftVM(list(bytecode))
        vm.load_data(data)
        n = 0
        while not vm.halted and n < 400:
            if not vm.step():
                break
            n += 1
        return n

    battery = [
        ("add_boundary_0", [P("IMM", 0xFF), P("PSH"), P("IMM", 1),
                            P("ADD"), P("NOP"), P("EXIT")], b""),
        ("add_wrap32", [packed32("IMM", -1), P("PSH"), P("IMM", 1),
                        P("ADD"), P("NOP"), P("EXIT")], b""),
        ("sub_boundary_0", [P("IMM", 0), P("PSH"), P("IMM", 1),
                            P("SUB"), P("NOP"), P("EXIT")], b""),
        ("lt_signx_0", value_prefix(0xFFFFFFFF) + [P("PSH")] +
         value_prefix(0) + [P("LT"), P("NOP"), P("EXIT")], b""),
        ("eq_boundary_0", [P("IMM", 0x35), P("PSH"), P("IMM", 0x35),
                           P("EQ"), P("NOP"), P("EXIT")], b""),
        ("or_boundary_2", [P("IMM", 0xAA), P("PSH"), P("IMM", 0x55),
                           P("OR"), P("NOP"), P("EXIT")], b""),
        ("xor_boundary_0", [P("IMM", 0xF0), P("PSH"), P("IMM", 0x0F),
                            P("XOR"), P("NOP"), P("EXIT")], b""),
        ("and_boundary_0", [P("IMM", 0xF0), P("PSH"), P("IMM", 0x0F),
                            P("AND"), P("NOP"), P("EXIT")], b""),
        ("shl_edge_0", value_prefix(0xFF) + [P("PSH"), P("IMM", 4),
                        P("SHL"), P("NOP"), P("EXIT")], b""),
        ("shr_edge_0", value_prefix(0xFF) + [P("PSH"), P("IMM", 4),
                       P("SHR"), P("NOP"), P("EXIT")], b""),
        ("mul_boundary_0", [P("IMM", 0xFF), P("PSH"), P("IMM", 0xFF),
                            P("MUL"), P("NOP"), P("EXIT")], b""),
        ("div_boundary_0", [P("IMM", 255), P("PSH"), P("IMM", 7),
                            P("DIV"), P("NOP"), P("EXIT")], b""),
        ("mod_boundary_0", [P("IMM", 255), P("PSH"), P("IMM", 7),
                            P("MOD"), P("NOP"), P("EXIT")], b""),
        ("div_boundary_3_zero", [P("IMM", 5), P("PSH"), P("IMM", 0),
                                 P("DIV"), P("NOP"), P("EXIT")], b""),
        ("cmp_consume_bz", [P("IMM", 3), P("PSH"), P("IMM", 5), P("LT"),
                            P("BZ", 6), P("IMM", 99), P("EXIT"),
                            P("IMM", 42), P("EXIT")], b""),
        ("add_m00", [P("IMM", 0), P("PSH"), P("IMM", 0), P("ADD"),
                     P("IMM", 1), P("PSH"), P("IMM", 1), P("ADD"),
                     P("IMM", 2), P("PSH"), P("IMM", 3), P("ADD"),
                     P("NOP"), P("EXIT")], b""),
    ]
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
        print(f"[P3-h] {name:24s} -> {row['status']}  "
              f"(divergence_step={row['divergence_step']})")
    _report["lemmas"]["P3h_production_full_trace"] = out
    return out


# ---------------------------------------------------------------------------
# P3-i (reachability): the corpus's sign-crossing cmp exposure
# ---------------------------------------------------------------------------

def corpus_sign_reachability(max_programs=None):
    """How often does the 1096 corpus EXECUTE a cmp whose operand pair
    crosses the sign boundary (bit 31 differs)?  The model's comparator is
    the §574 signed fold (W-A5 lineage); the DraftVM oracle compares raw
    unsigned ints — the classes diverge exactly on these pairs.  Dynamic
    census: every compiled corpus program replayed on the DraftVM, every
    cmp step's (a, b) checked for sign-bit disagreement."""
    from neural_vm.speculative import DraftVM
    from src.compiler import compile_c
    from tests.test_suite_1000 import generate_test_programs

    CMP_OPS = {t1.opval(n) for n in ("EQ", "NE", "LT", "GT", "LE", "GE")}
    stats = {"n_programs": 0, "n_compiled": 0, "n_cmp_steps": 0,
             "n_sign_crossing": 0, "n_signed_operand": 0,
             "samples": [], "n_instrs": 0}
    tests = generate_test_programs()
    stats["n_programs"] = len(tests)
    for source, _expected, desc in tests:
        if max_programs and stats["n_compiled"] >= max_programs:
            break
        try:
            code, data = compile_c(source, link_stdlib=True)
            stats["n_compiled"] += 1
        except Exception:
            continue
        stats["n_instrs"] += len(code)
        vm = DraftVM(list(code))
        vm.load_data(data)
        steps = 0
        while not vm.halted and steps < 500:
            idx = vm.idx
            op = code[idx] & 0xFF if idx < len(code) else -1
            a = vm._mem_read(vm.sp)
            b = vm.ax
            if not vm.step():
                break
            if op in CMP_OPS:
                stats["n_cmp_steps"] += 1
                sign_cross = bool((a ^ b) & 0x80000000)
                signed_op = bool(a & 0x80000000) or bool(b & 0x80000000)
                if sign_cross:
                    stats["n_sign_crossing"] += 1
                    if len(stats["samples"]) < 12:
                        stats["samples"].append(
                            {"desc": desc[:48], "op": _opname(op),
                             "a": hex(a & 0xFFFFFFFF), "b": hex(b & 0xFFFFFFFF)})
                if signed_op:
                    stats["n_signed_operand"] += 1
            steps += 1
    _report["lemmas"]["P3i_corpus_sign_reachability"] = stats
    print(f"[P3-i] corpus cmp census: {stats['n_cmp_steps']} executed cmp "
          f"steps over {stats['n_compiled']} programs; sign-crossing pairs: "
          f"{stats['n_sign_crossing']}; any-negative operands: "
          f"{stats['n_signed_operand']}")
    return stats


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    t0 = now()
    stage = os.environ.get("VM1096_STAGE", "all")

    model, layout = anchor()

    prev_path = os.path.join(RESULTS_DIR, "phase3.json")
    if os.path.exists(prev_path):
        try:
            with open(prev_path) as f:
                prev = json.load(f)
            for k, v in prev.get("lemmas", {}).items():
                _report["lemmas"].setdefault(k, v)
        except Exception:
            pass
    flush_report()

    unit_maps = None
    if stage in ("all", "wiring"):
        unit_maps = op_wiring_all(model, layout)
        flush_report()
        table_owner_bijection(model, layout, unit_maps)
        flush_report()
    if stage in ("all", "composite"):
        if unit_maps is None:
            unit_maps = p1.layer_unit_maps(model, layout)
        l10_postop_provenance(model, layout, unit_maps)
        flush_report()
        composite_module_provenance(model, layout)
        flush_report()
        cmp_h4_qveto_overlay(model, layout)
        flush_report()
        loadbearing_ablation(model, layout)
        flush_report()
    if stage in ("all", "snap"):
        if unit_maps is None:
            unit_maps = p1.layer_unit_maps(model, layout)
        snap_all(model, layout, unit_maps)
        owner_snap(model, layout, unit_maps)
        flush_report()
    if stage in ("all", "t1e"):
        res_bat = step_differential_full(model, alu_batteries())
        _report["lemmas"]["P3f_operand_differential"] = res_bat
        flush_report()
        res_rand = step_differential_full(model, random_programs())
        _report["lemmas"]["P3g_random_arbitration"] = res_rand
        flush_report()
    if stage in ("all", "corpus"):
        corpus_sign_reachability()
        flush_report()
    if stage in ("all", "production"):
        production_full_trace(model, layout)
        flush_report()

    _report["wall_s"] = round(now() - t0, 1)
    _report["peak_rss_gb"] = round(rss_gb(), 2)
    flush_report()
    print(f"\nwrote {os.path.join(RESULTS_DIR, 'phase3.json')}  "
          f"wall={_report['wall_s']}s rss={_report['peak_rss_gb']}GB")


if __name__ == "__main__":
    main()
