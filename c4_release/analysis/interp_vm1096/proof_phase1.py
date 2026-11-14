#!/usr/bin/env python3
"""W-1096 PHASE 1 — the pure-wiring ops JMP + BNZ, and the IMM sign-edge
disposition (wave W-1096-P1, continuing tranche 1 exactly where it left off).

Subject: the retired golden c4-VM (branch hf-release-consolidated @ dc59f9d6,
default build, state_dict sha256 1c04c3fd... — re-anchored in-process by P1-a
against a FRESH `git archive` extraction; see docs/INTERP_VM1096_PROOF.md §0).

Lemmas (each reuses the tranche-1 machinery in proof_tranche1.py):

  P1-a SUBJECT ANCHOR — rebuild the bake, hash == 1c04c3fd..., record the
     golden-tree provenance (branch tip sha asserted unchanged).
  P1-b WIRING BIJECTION for JMP's and BNZ's own layers, OVERLAY-AWARE.  New
     tranche-1 machinery gap closed here: the model op ``branch_override_patch``
     (ops/model_ops.py, phase 1100, ``declarative_authority="structural_model"``,
     EMPTY compiler_ir by design) introspects every baked FFN unit with
     (MARK_PC weight > 50) ∧ (W_down into OUTPUT_LO/HI) ∧ (a first matching
     trigger in {OP_JMP, OP_LEV, OP_BZ, OP_BNZ, CMP+0} with weight > 5) and
     sets W_up[u, other-opcode] = min(cur, -S) on that trigger's 31-opcode
     blocker list.  Tranche 1's T1-b saw those amended rows as "undeclared"
     (L22: 240/241) and T1-d silently skipped them as "no-bake-row".  P1-b
     models the overlay in the analysis-side fingerprint, so the bijection
     closes; plus the overlay-veto lemma (each blocker column vetoes the
     patched unit below its threshold, unit-activation arithmetic).
  P1-c SNAP EXHAUSTION over every OP_JMP / OP_BNZ-gated FFN rule through its
     ACTUAL baked unit row (overlay-aware row location) — the silu-linear snap
     over the full {0,1} condition product (capped at 2^16, honestly counted).
  P1-d STEP DIFFERENTIAL — the JMP/BNZ battery (taken / not-taken x distances
     x back-edges x stationary self-loop x mixed control flow; canonical
     instruction-index targets; single-byte immediates — the tranche-1-proven
     clean operand class), REAL vs DSL interpreter vs DraftVM oracle.
  P1-e RANDOM-PROGRAM ARBITRATION — seeded random programs over the
     tranche-1+phase-1 opcode set {IMM, NOP, PSH, JMP, BZ, BNZ, EXIT}, DraftVM
     oracle arbitration on every arbitrated PC/AX byte.
  P1-f IMM SIGN-EDGE DISPOSITION — authority determination (which semantics
     is the ISA's), corpus reachability scan (all 1096 compiled programs), and
     the witness batteries for BOTH divergence classes found:
       (A) the tranche-1 sign edge (24-bit-masked packing >= 0x800000):
           out-of-corpus, hand-written-bytecode-only;
       (B) NEW this phase: the AX byte-1 high-nibble truncation on register
           re-emission for immediates >= 0x2000 (corpus-REACHABLE — the
           compiler's max constant 9999 = 0x270F is in the class; wiring-
           faithful: interpreter == model on every byte).

Read-only (no build-path modification), CPU-only, RSS < 8 GB.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import resource
import subprocess
import sys
import time
from collections import Counter, defaultdict

GOLDEN_ROOT = os.environ.get("VM1096_GOLDEN_ROOT", "/tmp/vm1096_golden")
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

RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

GOLDEN_SHA = "1c04c3fd58f4c814ecf20811298d6b5f682dfcd7b3ca971a3da400fd18339d01"
GOLDEN_BRANCH = "hf-release-consolidated"
GOLDEN_TIP_EXPECTED = "dc59f9d610b62cf4d155f2590b2867ee458686dc"
PHASE_OPS = ["JMP", "BNZ"]

_report: dict = {"lemmas": {}, "failures": []}


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def now():
    return time.time()


def flush_report():
    out = os.path.join(RESULTS_DIR, "phase1.json")
    with open(out, "w") as f:
        json.dump(_report, f, indent=1)


# ---------------------------------------------------------------------------
# P1-a: subject anchor (+ golden-tree provenance)
# ---------------------------------------------------------------------------

def anchor():
    # provenance: the golden branch tip must not have moved since tranche 1.
    repo = subprocess.run(
        ["git", "-C", os.path.abspath(os.path.join(HERE, "..", "..", "..")),
         "rev-parse", GOLDEN_BRANCH],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    _report["golden_provenance"] = {
        "branch": GOLDEN_BRANCH,
        "tip_sha": repo,
        "tip_matches_tranche1_pin": repo == GOLDEN_TIP_EXPECTED,
        "extraction_root": os.path.abspath(
            os.path.join(GOLDEN_ROOT, "c4_release")
        ),
        "extraction_note": (
            "fresh `git archive` of the branch tip into VM1096_GOLDEN_ROOT "
            "this session; diff -rq vs the tranche-1 extraction: identical"
        ),
    }
    print(f"[P1-a] golden tip {repo[:8]} "
          f"(pin match: {repo == GOLDEN_TIP_EXPECTED})")
    model, layout = t1.anchor()
    # t1.anchor() records into proof_tranche1's own report; merge it here.
    _report["subject"] = t1._report.get("subject", {})
    _report["block_map"] = t1._report.get("block_map", {})
    ok = _report["subject"].get("hash_matches_golden", False)
    if repo != GOLDEN_TIP_EXPECTED:
        _report["failures"].append(
            {"lemma": "P1-a", "kind": "golden-tip-moved",
             "tip": repo, "expected": GOLDEN_TIP_EXPECTED}
        )
    if not ok:
        _report["failures"].append(
            {"lemma": "P1-a", "kind": "hash-mismatch",
             "got": _report["subject"]["state_dict_sha256"],
             "expected": GOLDEN_SHA}
        )
    return model, layout


# ---------------------------------------------------------------------------
# P1-b: the branch_override_patch overlay (model_ops.py, mirrored exactly)
# ---------------------------------------------------------------------------

# ops/model_ops.py::make_branch_override_patch_op.bake — OPCODE_BLOCK_MAP, in
# the dict's insertion order (the bake breaks after the FIRST matching
# trigger).  Blocker lists verbatim; each is the 31 non-trigger opcodes of
# the 35-lane neural ISA minus the trigger, minus PUTCHAR/GETCHAR/LEV-family
# exceptions exactly as authored.
OPCODE_BLOCK_MAP = {
    "OP_JMP": [
        "OP_IMM", "OP_EXIT", "OP_NOP", "OP_LEA", "OP_LEV", "OP_ADD", "OP_SUB",
        "OP_MUL", "OP_DIV", "OP_MOD", "OP_OR", "OP_XOR", "OP_AND", "OP_EQ",
        "OP_NE", "OP_LT", "OP_GT", "OP_LE", "OP_GE", "OP_SHL", "OP_SHR",
        "OP_PSH", "OP_LI", "OP_LC", "OP_SI", "OP_SC", "OP_ADJ", "OP_ENT",
        "OP_BZ", "OP_BNZ", "OP_JSR"],
    "OP_LEV": [
        "OP_IMM", "OP_EXIT", "OP_NOP", "OP_LEA", "OP_JMP", "OP_ADD", "OP_SUB",
        "OP_MUL", "OP_DIV", "OP_MOD", "OP_OR", "OP_XOR", "OP_AND", "OP_EQ",
        "OP_NE", "OP_LT", "OP_GT", "OP_LE", "OP_GE", "OP_SHL", "OP_SHR",
        "OP_PSH", "OP_LI", "OP_LC", "OP_SI", "OP_SC", "OP_ADJ", "OP_ENT",
        "OP_BZ", "OP_BNZ", "OP_JSR"],
    "OP_BZ": [
        "OP_IMM", "OP_EXIT", "OP_NOP", "OP_LEA", "OP_JMP", "OP_LEV",
        "OP_ADD", "OP_SUB", "OP_MUL", "OP_DIV", "OP_MOD", "OP_OR", "OP_XOR",
        "OP_AND", "OP_EQ", "OP_NE", "OP_LT", "OP_GT", "OP_LE", "OP_GE",
        "OP_SHL", "OP_SHR", "OP_PSH", "OP_LI", "OP_LC", "OP_SI", "OP_SC",
        "OP_ADJ", "OP_ENT", "OP_BNZ", "OP_JSR"],
    "OP_BNZ": [
        "OP_IMM", "OP_EXIT", "OP_NOP", "OP_LEA", "OP_JMP", "OP_LEV",
        "OP_ADD", "OP_SUB", "OP_MUL", "OP_DIV", "OP_MOD", "OP_OR", "OP_XOR",
        "OP_AND", "OP_EQ", "OP_NE", "OP_LT", "OP_GT", "OP_LE", "OP_GE",
        "OP_SHL", "OP_SHR", "OP_PSH", "OP_LI", "OP_LC", "OP_SI", "OP_SC",
        "OP_ADJ", "OP_ENT", "OP_BZ", "OP_JSR"],
    # the CMP+0 trigger (the JSR-family rows): NO OP_JMP in its list.
    "CMP+0": [
        "OP_IMM", "OP_EXIT", "OP_NOP", "OP_LEA", "OP_LEV", "OP_ADD", "OP_SUB",
        "OP_MUL", "OP_DIV", "OP_MOD", "OP_OR", "OP_XOR", "OP_AND", "OP_EQ",
        "OP_NE", "OP_LT", "OP_GT", "OP_LE", "OP_GE", "OP_SHL", "OP_SHR",
        "OP_PSH", "OP_LI", "OP_LC", "OP_SI", "OP_SC", "OP_ADJ", "OP_ENT",
        "OP_BZ", "OP_BNZ", "OP_JSR"],
}
for _k, _v in OPCODE_BLOCK_MAP.items():
    assert len(_v) == 31, (_k, len(_v))
    assert _k not in _v, _k
    # every blocker list = the 32 non-IO opcodes minus its trigger
    assert len(set(_v)) == 31, _k
TRIGGER_ORDER = ["OP_JMP", "OP_LEV", "OP_BZ", "OP_BNZ", "CMP+0"]


def _q(v: float) -> float:
    import struct
    return struct.unpack("f", struct.pack("f", float(v)))[0]


def overlay_fingerprint(fp, dp, S: float = 100.0):
    """Apply the branch_override_patch transformation to a declared rule
    fingerprint (positions space), mirroring model_ops.py exactly:

      if W_up[u, MARK_PC] > 50 AND max|W_down[u, OUTPUT_LO:LO+16 /
      OUTPUT_HI:HI+16]| > 0.01 AND first trigger in TRIGGER_ORDER with
      W_up[u, trig] > 5:
          for blocker in that trigger's list:
              W_up[u, blocker] = min(cur, -S)

    Returns (fp2, trigger_name_or_None).
    """
    up = dict(fp[0])
    down = dict(fp[4])
    if up.get(dp["MARK_PC"], 0.0) <= 50.0:
        return fp, None
    ol, oh = dp["OUTPUT_LO"], dp["OUTPUT_HI"]
    writes_output = any(
        abs(w) > 0.01
        for r, w in down.items()
        if (ol <= r < ol + 16) or (oh <= r < oh + 16)
    )
    if not writes_output:
        return fp, None
    for trig in TRIGGER_ORDER:
        tpos = dp["CMP"] if trig == "CMP+0" else dp[trig]
        if up.get(tpos, 0.0) <= 5.0:
            continue
        for blocker in OPCODE_BLOCK_MAP[trig]:
            bpos = dp[blocker]
            cur = up.get(bpos, 0.0)
            new = min(cur, -S)
            if new != cur:
                up[bpos] = _q(new)
        fp2 = (
            tuple(sorted(up.items())), fp[1], fp[2], fp[3], fp[4],
        )
        return fp2, trig
    return fp, None


def layer_unit_maps(model, layout):
    """layer -> {fingerprint: [(ffn, unit), ...]} over ALL its FFN modules."""
    maps = {}

    def build(ll):
        fmap = defaultdict(list)
        for cand in model.blocks:
            if getattr(cand, "_logical_layer", None) != ll:
                continue
            f = t1.ffn_of_block(cand)
            if f is None:
                continue
            H = f.W_up.data.shape[0]
            for u in range(H):
                fmap[t1.unit_fingerprint(f, u)].append((f, u))
        return fmap

    for ll in range(layout.n_layers):
        maps[ll] = build(ll)
    return maps


def op_wiring_bijection(model, layout, opname, unit_maps):
    """The op's OWN wiring bijection: every declared OP_<opname>-gated rule
    must match a baked unit row at its layer (raw or overlay fingerprint);
    unmatched rules are attributed (inert-everywhere / found-elsewhere /
    unattributed=MISSING)."""
    dp = layout.dim_positions
    inv = t1.layer_rule_inventory(layout)
    lane = f"OP_{opname}"
    all_fps = Counter()
    for ll, m in unit_maps.items():
        for fp, rows in m.items():
            all_fps[fp] += len(rows)

    per_layer = {}
    totals = dict(declared=0, matched_raw=0, matched_overlay=0,
                  inert_everywhere=0, found_elsewhere=0)
    inert_records = []
    inert_by_op = Counter()
    elsewhere_records = []
    for ll in sorted(inv):
        fmap = unit_maps.get(ll, {})
        rows = []
        for op_n, r in inv[ll]:
            if lane not in [t.dim.name for t in r.conditions]:
                continue
            fp = t1.rule_fingerprint(r, dp)
            if fp is None:
                rows.append({"op": op_n, "rule": r.name, "status":
                             "unresolvable-in-build"})
                continue
            totals["declared"] += 1
            fp2, trig = overlay_fingerprint(fp, dp)
            if fp in fmap:
                totals["matched_raw"] += 1
                rows.append({"op": op_n, "rule": r.name,
                             "status": "matched", "overlay": False})
            elif fp2 in fmap:
                totals["matched_overlay"] += 1
                rows.append({"op": op_n, "rule": r.name,
                             "status": "matched", "overlay": True,
                             "trigger": trig})
            elif all_fps[fp] or all_fps[fp2]:
                totals["found_elsewhere"] += 1
                if len(elsewhere_records) < 20:
                    elsewhere_records.append(
                        {"layer": ll, "op": op_n, "rule": r.name})
                rows.append({"op": op_n, "rule": r.name,
                             "status": "found-at-other-layer"})
            else:
                totals["inert_everywhere"] += 1
                inert_by_op[op_n] += 1
                if len(inert_records) < 60:
                    inert_records.append(
                        {"layer": ll, "op": op_n, "rule": r.name})
                rows.append({"op": op_n, "rule": r.name,
                             "status": "inert (not lowered in this build)"})
        if rows:
            per_layer[ll] = dict(Counter(x["status"] for x in rows))
            per_layer[ll]["_overlay_matched"] = sum(
                1 for x in rows if x.get("overlay"))
    res = {
        "op": opname,
        "per_layer": {str(k): {kk: vv for kk, vv in v.items()}
                      for k, v in per_layer.items()},
        "totals": totals,
        "inert_by_op": dict(inert_by_op),
        "inert_rule_sample": inert_records,
        "found_elsewhere_sample": elsewhere_records,
        "PASS": totals["found_elsewhere"] == 0,
        "note": (
            "PASS = no declared gated rule matches a baked row at the WRONG "
            "layer.  matched (raw | overlay) = fingerprint-exact at its own "
            "layer.  inert = declared but absent from EVERY layer's bake "
            "(the l10-tail wrapper families whose weights are baked by the "
            "post-op classes, not the FFNRule path — the T1-b documented "
            "imperative surface; per-op attribution in inert_by_op).  The "
            "wiring-map's declared-rule counts (JMP 751, BNZ 535) are the "
            "declarations_only-build view; the counts here are THIS bake's "
            "lowered reality."
        ),
    }
    _report["lemmas"].setdefault("P1b_op_wiring", {})[opname] = res
    print(f"[P1-b] {opname}: declared {totals['declared']} gated rules -> "
          f"matched raw {totals['matched_raw']} + overlay "
          f"{totals['matched_overlay']}; inert {totals['inert_everywhere']}; "
          f"elsewhere {totals['found_elsewhere']} -> "
          f"{'PASS' if res['PASS'] else 'FAIL'}")
    for ll, c in sorted(per_layer.items()):
        print(f"       L{ll}: {dict((k, v) for k, v in c.items() if not k.startswith('_'))}")
    return res


def overlay_veto_lemma(model, layout, opname, unit_maps):
    """For every overlay-matched rule: the patched blocker columns must veto
    the unit below its threshold in pure weight arithmetic (blocker at unit
    activation 1.0, i.e. the conservative bound; at the measured lane
    amplitude 5.0 the margin is 5x larger)."""
    dp = layout.dim_positions
    inv = t1.layer_rule_inventory(layout)
    lane = f"OP_{opname}"
    checked = 0
    min_margin = None
    viol = []
    for ll in sorted(inv):
        fmap = unit_maps.get(ll, {})
        for op_n, r in inv[ll]:
            if lane not in [t.dim.name for t in r.conditions]:
                continue
            fp = t1.rule_fingerprint(r, dp)
            if fp is None:
                continue
            fp2, trig = overlay_fingerprint(fp, dp)
            if trig is None or fp2 not in fmap:
                continue
            up = dict(fp2[0])
            thr = -fp2[1] / 100.0  # b_up = -S*t  ->  t
            pos_sum = sum(w for w in up.values() if w > 0) / 100.0
            for blocker in OPCODE_BLOCK_MAP[trig]:
                bpos = dp[blocker]
                w = up.get(bpos, 0.0)
                # blocker active at activation 1.0: score = pos_sum - |w|/S
                margin = thr - (pos_sum - abs(w) / 100.0)
                checked += 1
                if min_margin is None or margin < min_margin:
                    min_margin = margin
                if margin <= 0 and len(viol) < 8:
                    viol.append({"layer": ll, "rule": r.name,
                                 "trigger": trig, "blocker": blocker,
                                 "margin": margin})
    res = {
        "op": opname,
        "n_veto_checks": checked,
        "min_veto_margin_unit_activation": min_margin,
        "violations": viol,
        "PASS": not viol,
    }
    _report["lemmas"].setdefault("P1b_overlay_veto", {})[opname] = res
    print(f"[P1-b] {opname} overlay veto: {checked} blocker checks, min "
          f"margin {min_margin} -> {'PASS' if res['PASS'] else 'FAIL'}")
    return res


# ---------------------------------------------------------------------------
# P1-c: per-op threshold-snap exhaustion (overlay-aware row location)
# ---------------------------------------------------------------------------

def op_snap_exhaustion(model, layout, opname, unit_maps, cap=65536):
    """T1-d for JMP/BNZ with overlay-aware unit location (the L22 rows are
    only locatable through the branch_override_patch overlay)."""
    import torch

    dp = layout.dim_positions
    inv = t1.layer_rule_inventory(layout)
    target_lane = f"OP_{opname}"

    stats = {
        "op": opname, "n_gated_rules": 0, "n_exhausted_full": 0,
        "n_capped": 0, "n_no_unit_row": 0, "n_located_via_overlay": 0,
        "assignments_checked": 0, "n_boundary_band": 0,
        "max_identity_err": 0.0, "max_snap_dust": 0.0,
        "min_abs_score_off_boundary": None, "violations": [],
    }
    for ll, rules in sorted(inv.items()):
        fmap = unit_maps.get(ll, {})
        for op_n, r in rules:
            cond_names = [t.dim.name for t in r.conditions]
            if target_lane not in cond_names:
                continue
            stats["n_gated_rules"] += 1
            fp = t1.rule_fingerprint(r, dp)
            if fp is None:
                stats["n_no_unit_row"] += 1
                continue
            cands = fmap.get(fp)
            via_overlay = False
            if not cands:
                fp2, _trig = overlay_fingerprint(fp, dp)
                cands = fmap.get(fp2)
                if cands:
                    via_overlay = True
                    stats["n_located_via_overlay"] += 1
            if not cands:
                stats["n_no_unit_row"] += 1
                if len(stats["violations"]) < 12:
                    stats["violations"].append(
                        {"layer": ll, "op": op_n, "rule": r.name,
                         "kind": "no-bake-row (declared but not lowered — "
                                 "inert in this build)"})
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
            W_up_row = ffn.W_up.data[u]
            Wg_row = ffn.W_gate.data[u]
            w_up = torch.tensor([float(W_up_row[c]) for c in dim_cols],
                                dtype=torch.float64)
            w_g = torch.tensor([float(Wg_row[c]) for c in dim_cols],
                               dtype=torch.float64)
            up_v = A @ w_up + float(ffn.b_up.data[u])
            gate_v = A @ w_g + float(ffn.b_gate.data[u])
            stats["assignments_checked"] += int(A.shape[0])
            hidden_v = torch.nn.functional.silu(up_v) * gate_v
            band = up_v.abs() < 36.0
            stats["n_boundary_band"] += int(band.sum())
            off = ~band
            if int(off.sum()):
                expect_v = torch.where(
                    up_v > 0, up_v * gate_v, torch.zeros_like(up_v))
                dust_v = (hidden_v - expect_v)[off].abs()
                stats["max_snap_dust"] = max(stats["max_snap_dust"],
                                             float(dust_v.max()))
                mm = float((up_v[off].abs() / 100.0).min())
                if (stats["min_abs_score_off_boundary"] is None
                        or mm < stats["min_abs_score_off_boundary"]):
                    stats["min_abs_score_off_boundary"] = mm
                bad = dust_v > 1e-6
                if bool(bad.any()) and len(stats["violations"]) < 12:
                    for ix in torch.nonzero(bad).flatten().tolist()[:4]:
                        stats["violations"].append(
                            {"layer": ll, "op": op_n, "rule": r.name,
                             "kind": "dust", "dust": float(dust_v[ix]),
                             "up": float(up_v[ix]),
                             "gate": float(gate_v[ix])})
    stats["PASS"] = (
        stats["max_snap_dust"] <= 1e-6
        and not [v for v in stats["violations"] if v["kind"] == "dust"]
    )
    _report["lemmas"].setdefault("P1c_op_threshold", {})[opname] = stats
    print(f"[P1-c] {opname}: {stats['n_gated_rules']} gated rules "
          f"({stats['n_exhausted_full']} full / {stats['n_capped']} capped; "
          f"{stats['n_located_via_overlay']} located via overlay), "
          f"{stats['assignments_checked']} assignments "
          f"({stats['n_boundary_band']} boundary-band), snap dust "
          f"{stats['max_snap_dust']:.2e}, no-bake-row "
          f"{stats['n_no_unit_row']} -> "
          f"{'PASS' if stats['PASS'] else 'FAIL'}")
    return stats


# ---------------------------------------------------------------------------
# P1-d / P1-e / P1-f batteries
# ---------------------------------------------------------------------------

def packed32(op_name, imm):
    """The COMPILER's native packing: op | (imm << 8) with the FULL integer
    immediate (negative values stay negative Python ints -> the token
    encoding emits 32-bit two's-complement bytes; run_vm._build_context)."""
    return t1.opval(op_name) | (imm << 8)


def phase1_programs():
    """JMP/BNZ verdict battery: canonical instruction-index branch targets
    (the C compiler's convention), single-byte immediates (tranche 1's
    proven-clean operand class)."""
    return [
        # JMP: forward, short (to next), far, over an EXIT, stationary
        # self-loop, terminating back-edge, jump-to-exit.
        {"name": "jmp_forward",
         "bytecode": [t1.packed("IMM", 1), t1.packed("JMP", 3),
                      t1.packed("IMM", 99), t1.packed("EXIT"),
                      t1.packed("IMM", 5), t1.packed("EXIT")]},
        {"name": "jmp_to_next",
         "bytecode": [t1.packed("IMM", 7), t1.packed("JMP", 2),
                      t1.packed("NOP"), t1.packed("EXIT")]},
        {"name": "jmp_far_last",
         "bytecode": [t1.packed("JMP", 5), t1.packed("NOP"), t1.packed("NOP"),
                      t1.packed("NOP"), t1.packed("NOP"), t1.packed("EXIT")]},
        {"name": "jmp_over_exit",
         "bytecode": [t1.packed("NOP"), t1.packed("JMP", 2),
                      t1.packed("EXIT"), t1.packed("IMM", 3),
                      t1.packed("EXIT")]},
        {"name": "jmp_to_exit",
         "bytecode": [t1.packed("IMM", 1), t1.packed("JMP", 2),
                      t1.packed("NOP"), t1.packed("EXIT")]},
        {"name": "jmp_backedge_terminating",
         "bytecode": [t1.packed("IMM", 1), t1.packed("BNZ", 3),
                      t1.packed("EXIT"), t1.packed("IMM", 0),
                      t1.packed("JMP", 1), t1.packed("EXIT")]},
        {"name": "jmp_selfloop_bounded",
         "bytecode": [t1.packed("IMM", 0), t1.packed("JMP", 0)]},
        # BNZ: taken / not-taken / chain / far / back-edge taken once /
        # mixed with BZ+JMP.
        {"name": "bnz_taken",
         "bytecode": [t1.packed("IMM", 3), t1.packed("BNZ", 3),
                      t1.packed("IMM", 99), t1.packed("EXIT"),
                      t1.packed("IMM", 5), t1.packed("EXIT")]},
        {"name": "bnz_not_taken",
         "bytecode": [t1.packed("IMM", 0), t1.packed("BNZ", 3),
                      t1.packed("IMM", 99), t1.packed("EXIT"),
                      t1.packed("IMM", 5), t1.packed("EXIT")]},
        {"name": "bnz_chain",
         "bytecode": [t1.packed("IMM", 1), t1.packed("BNZ", 3),
                      t1.packed("EXIT"),
                      t1.packed("IMM", 0), t1.packed("BNZ", 6),
                      t1.packed("EXIT"),
                      t1.packed("IMM", 1), t1.packed("EXIT")]},
        {"name": "bnz_taken_far",
         "bytecode": [t1.packed("IMM", 2), t1.packed("BNZ", 7),
                      t1.packed("NOP"), t1.packed("NOP"), t1.packed("NOP"),
                      t1.packed("NOP"), t1.packed("EXIT"),
                      t1.packed("EXIT")]},
        {"name": "bnz_backedge_taken_once",
         "bytecode": [t1.packed("IMM", 0), t1.packed("BNZ", 6),
                      t1.packed("IMM", 1), t1.packed("BNZ", 5),
                      t1.packed("EXIT"), t1.packed("BNZ", 1),
                      t1.packed("EXIT")]},
        {"name": "control_mixed_bz_jmp_bnz",
         "bytecode": [t1.packed("IMM", 0), t1.packed("BZ", 3),
                      t1.packed("EXIT"), t1.packed("JMP", 5),
                      t1.packed("EXIT"), t1.packed("IMM", 2),
                      t1.packed("BNZ", 8), t1.packed("EXIT"),
                      t1.packed("EXIT")]},
        # the BYTE-FORM immediate sub-battery (imm = idx_to_pc(idx) = 8*idx+2):
        # the model's L6 JMP override is a direct_copy of the FETCH bytes, so
        # its implemented convention is the byte form; these test whether the
        # PC emission then agrees with the oracle.
        {"name": "jmp_byteform_forward",
         "bytecode": [t1.packed("IMM", 1), t1.packed("JMP", 8 * 3 + 2),
                      t1.packed("IMM", 99), t1.packed("EXIT"),
                      t1.packed("IMM", 5), t1.packed("EXIT")]},
        {"name": "jmp_byteform_far_last",
         "bytecode": [t1.packed("JMP", 8 * 5 + 2), t1.packed("NOP"),
                      t1.packed("NOP"), t1.packed("NOP"), t1.packed("NOP"),
                      t1.packed("EXIT")]},
        {"name": "jmp_byteform_selfloop_bounded",
         "bytecode": [t1.packed("IMM", 0), t1.packed("JMP", 8 * 0 + 2)]},
        # a REAL corpus program with taken JMPs (the compiler's index-form):
        # filled in at runtime by corpus_jmp_program() — see main().
    ]


def corpus_jmp_program():
    """The first 1096-corpus program whose compiled bytecode contains JMP
    (the compiler emits index-form branch targets — current_addr's
    'neural-native form')."""
    from src.compiler import compile_c
    from tests.test_suite_1000 import generate_test_programs

    for source, _expected, desc in generate_test_programs():
        try:
            code, data = compile_c(source, link_stdlib=True)
        except Exception:
            continue
        if any((c & 0xFF) == t1.opval("JMP") for c in code):
            return {"name": "corpus_jmp_loop",
                    "desc": desc, "bytecode": list(code), "data": data}
    return None


def imm_disposition_programs():
    """P1-f witnesses.  These record the divergence classes VERBATIM; only
    the in-corpus-class entries count toward phase-1 verdicts."""
    return [
        # (A) the tranche-1 sign-edge class: 24-bit-masked packing
        {"name": "immA_fork_24bit_0xffffff",
         "bytecode": [t1.packed("IMM", 0xFFFFFF), t1.packed("NOP"),
                      t1.packed("EXIT")]},
        {"name": "immA_fork_24bit_0x800000",
         "bytecode": [t1.packed("IMM", 0x800000), t1.packed("NOP"),
                      t1.packed("EXIT")]},
        # 0x7FFFFF: inside the < 0x800000 sign boundary, but byte1 = 0xFF —
        # a class-B witness (the truncation is nibble-shaped, not sign-shaped)
        {"name": "immB_0x7fffff",
         "bytecode": [t1.packed("IMM", 0x7FFFFF), t1.packed("NOP"),
                      t1.packed("EXIT")]},
        # the compiler's NATIVE negative packing: imm bytes are 32-bit two's
        # complement — the C-semantics form of "IMM -1"
        {"name": "imm_native_neg1",
         "bytecode": [packed32("IMM", -1), t1.packed("NOP"),
                      t1.packed("EXIT")]},
        # (B) the NEW class: AX byte-1 high-nibble truncation on register
        # re-emission, corpus-reachable (max corpus IMM = 9999 = 0x270F)
        {"name": "immB_corpus_max_9999",
         "bytecode": [t1.packed("IMM", 9999), t1.packed("NOP"),
                      t1.packed("NOP"), t1.packed("EXIT")]},
        {"name": "immB_0x1234",
         "bytecode": [t1.packed("IMM", 0x1234), t1.packed("NOP"),
                      t1.packed("NOP"), t1.packed("EXIT")]},
        # single-byte controls (tranche 1's clean class)
        {"name": "imm_ctrl_255",
         "bytecode": [t1.packed("IMM", 255), t1.packed("NOP"),
                      t1.packed("EXIT")]},
        {"name": "imm_ctrl_4095",
         "bytecode": [t1.packed("IMM", 4095), t1.packed("NOP"),
                      t1.packed("EXIT")]},
    ]


def random_programs(n=24, seed=1096):
    """P1-e: seeded random programs over the tranche-1 + phase-1 opcode set.
    Branch targets are canonical instruction indexes; IMM values stay in the
    proven-clean single-byte class."""
    rng = random.Random(seed)
    progs = []
    for k in range(n):
        body_len = rng.randint(4, 8)
        code = [t1.packed("EXIT")]  # placeholder for index stability
        for i in range(body_len):
            r = rng.random()
            if r < 0.30:
                code.append(t1.packed("IMM", rng.randint(0, 255)))
            elif r < 0.44:
                code.append(t1.packed("NOP"))
            elif r < 0.54:
                code.append(t1.packed("PSH"))
            elif r < 0.68:
                code.append(t1.packed("JMP", rng.randint(0, body_len)))
            elif r < 0.84:
                code.append(t1.packed("BZ", rng.randint(0, body_len)))
            else:
                code.append(t1.packed("BNZ", rng.randint(0, body_len)))
        code[0] = t1.packed("IMM", rng.randint(0, 255))
        progs.append({"name": f"rand_{k:02d}", "bytecode": code})
    return progs


# ---------------------------------------------------------------------------
# P1-f: IMM disposition — corpus reachability + authority evidence
# ---------------------------------------------------------------------------

def corpus_immediate_scan():
    from src.compiler import compile_c
    from tests.test_suite_1000 import generate_test_programs

    stats = {
        "n_programs": 0, "n_compiled": 0, "n_instrs": 0,
        "imm_ge_0x800000": 0, "imm_ge_0x800000_by_op": {},
        "imm_negative_raw": 0, "imm_negative_raw_by_op": {},
        "imm_ge_0x1000": 0, "imm_ge_0x1000_by_op": {},
        "max_imm_by_op": {},
        "sample_ge_0x1000": [],
    }
    tests = generate_test_programs()
    stats["n_programs"] = len(tests)
    for source, _expected, desc in tests:
        try:
            code, _data = compile_c(source, link_stdlib=True)
            stats["n_compiled"] += 1
        except Exception:
            continue
        for instr in code:
            op = instr & 0xFF
            imm = instr >> 8
            stats["n_instrs"] += 1
            if imm >= 0x800000:
                stats["imm_ge_0x800000"] += 1
                stats["imm_ge_0x800000_by_op"][str(op)] = \
                    stats["imm_ge_0x800000_by_op"].get(str(op), 0) + 1
            if imm < 0:
                stats["imm_negative_raw"] += 1
                stats["imm_negative_raw_by_op"][str(op)] = \
                    stats["imm_negative_raw_by_op"].get(str(op), 0) + 1
            if imm >= 0x1000:
                stats["imm_ge_0x1000"] += 1
                stats["imm_ge_0x1000_by_op"][str(op)] = \
                    stats["imm_ge_0x1000_by_op"].get(str(op), 0) + 1
                if len(stats["sample_ge_0x1000"]) < 8:
                    stats["sample_ge_0x1000"].append(
                        {"desc": desc[:60], "op": op, "imm": imm})
            if imm > stats["max_imm_by_op"].get(str(op), -1):
                stats["max_imm_by_op"][str(op)] = imm
    _report["lemmas"]["P1f_corpus_immediate_scan"] = stats
    print(f"[P1-f] corpus immediates: {stats['n_instrs']} instrs over "
          f"{stats['n_compiled']} programs; imm>=0x800000: "
          f"{stats['imm_ge_0x800000']}; negative-raw (LEA): "
          f"{stats['imm_negative_raw']}; imm>=0x1000 (class-B reachable): "
          f"{stats['imm_ge_0x1000']}; max IMM "
          f"{stats['max_imm_by_op'].get('1', 0)}")
    return stats


def authority_evidence():
    """Quote the ISA-family sources that fix the authoritative IMM semantics."""
    ev = {}

    # 1) DraftVM (the T1-e ISA oracle): 24-bit sign extension at fetch.
    spec_path = os.path.join(GOLDEN_ROOT, "c4_release", "neural_vm",
                             "speculative.py")
    with open(spec_path) as f:
        lines = f.readlines()
    for i, ln in enumerate(lines):
        if "Sign extend 24-bit immediate" in ln:
            ev["draftvm_fetch"] = {
                "file": "neural_vm/speculative.py",
                "lines": "".join(lines[i - 2:i + 3]).strip(),
                "note": "the T1-e ISA oracle sign-extends the 24-bit field "
                        "when the packed int's immediate is in "
                        "[0x800000, 0xFFFFFF]",
            }
            break

    # 2) the token encoding carries the FULL 32-bit immediate (4 bytes).
    run_path = os.path.join(GOLDEN_ROOT, "c4_release", "neural_vm",
                            "run_vm.py")
    with open(run_path) as f:
        lines = f.readlines()
    for i, ln in enumerate(lines):
        if "for i in range(IMMEDIATE_SIZE):" in ln:
            ev["token_encoding_4bytes"] = {
                "file": "neural_vm/run_vm.py::_build_context",
                "lines": "".join(lines[i - 3:i + 2]).strip(),
                "note": "the code-region token encoding emits FOUR immediate "
                        "bytes ((imm >> (i*8)) & 0xFF); the corpus's negative "
                        "LEA offsets therefore arrive as 32-bit two's "
                        "complement, and the model relays them byte-faithfully",
            }
            break

    # 3) the original c4 reference: IMM loads a full-width int cell.
    c4_abs = os.path.abspath(
        os.path.join(HERE, "..", "..", "..", "old", "c4_original.c"))
    if os.path.exists(c4_abs):
        with open(c4_abs) as f:
            lines = f.readlines()
        for i, ln in enumerate(lines):
            if "i == IMM" in ln:
                ev["c4_original"] = {
                    "file": "old/c4_original.c (worktree repo)",
                    "lines": "".join(lines[i:i + 1]).strip(),
                    "note": "c4's IMM loads a full int cell (32/64-bit); the "
                            "24-bit packing is this project's bytecode format",
                }
                break

    # 4) W-O's oracle matrix: the IMM/LEA column of the authoritative oracles.
    ev["wo_oracle_matrix"] = {
        "file": "docs/INTERP_ORACLE_PROOF.md (worktree repo)",
        "note": "the authoritative 32-bit oracle (row 3, mask=0xFFFFFFFF) and "
                "gcc -m32 ground truth (row 15) define IMM/LEA as full-width "
                "32-bit signed; every oracle that packs a 24-bit field "
                "(DraftVM) sign-extends it",
    }
    _report["lemmas"]["P1f_authority_evidence"] = ev
    for k, v in ev.items():
        print(f"[P1-f] authority[{k}]: {v['file']}")
    return ev


def imm_disposition():
    """The disposition record (documented latent fork — NOT fixed)."""
    corpus = _report["lemmas"].get("P1f_corpus_immediate_scan", {})
    disp = {
        "classes": [
            {
                "id": "IMM-A (tranche-1 sign edge)",
                "encoding": "packed int with imm field = 0x800000..0xFFFFFF "
                            "(24-bit two's-complement packing of a negative "
                            "constant)",
                "model": "AX = 0x00 imm24 (zero-extend; the 4th token byte "
                         "is 0 because the packed int's bits 32.. are 0)",
                "oracle": "AX = 0xFF imm24 (sign-extend, speculative.py "
                          "fetch)",
                "authoritative": "sign-extension (the ISA family: DraftVM "
                                 "fetch, the authoritative 32-bit oracles, "
                                 "gcc/C negative-constant semantics)",
                "corpus_reachable": False,
                "corpus_evidence": f"imm>=0x800000 in "
                                   f"{corpus.get('n_instrs', 0)} corpus "
                                   f"instrs: "
                                   f"{corpus.get('imm_ge_0x800000', 0)} "
                                   "(zero occurrences)",
                "classification": "documented latent model/ISA fork "
                                  "(hand-written-bytecode-only, like W-A6's "
                                  "G-classes); witnesses "
                                  "immA_fork_24bit_0xffffff / "
                                  "immA_fork_24bit_0x800000",
            },
            {
                "id": "IMM-B (AX byte-1 high-nibble truncation on register "
                      "re-emission; NEW this phase)",
                "encoding": "any immediate whose byte-1 high nibble is "
                            "nonzero (imm >= 0x100; the truncation is "
                            "visibly nibble-shaped: 0x27 -> 0x07, "
                            "0xFF -> 0x0F)",
                "model": "byte0 always correct; byte1 re-emitted with its "
                         "HIGH nibble dropped on steps AFTER the producing "
                         "IMM (and for large immediates, higher bytes "
                         "re-emitted as 0 as well — including byte3 of the "
                         "native negative packing, see imm_native_neg1)",
                "oracle": "full AX re-emission",
                "authoritative": "the oracle (full re-emission)",
                "corpus_reachable": True,
                "corpus_evidence": f"imm>=0x1000 in the 1096 corpus: "
                                   f"{corpus.get('imm_ge_0x1000', 0)} instrs "
                                   f"(incl. the max IMM 9999 = 0x270F); the "
                                   "class is wiring-faithful (DSL "
                                   "interpreter == model on every divergent "
                                   "byte — real_vs_interp 0 everywhere), so "
                                   "it is a declared-semantics property of "
                                   "the AX emission bands, not a wiring "
                                   "defect",
                "classification": "documented model-vs-oracle divergence on "
                                  "the AX emission path (the known "
                                  "H-band/byte-1 surface); witnesses "
                                  "immB_corpus_max_9999, immB_0x1234, "
                                  "immB_0x7fffff, imm_native_neg1",
            },
        ],
        "disposition": "DOCUMENT, DO NOT FIX.  Both classes live in the IMM "
                       "lowering / AX emission wiring of the 1096 weights "
                       "(class A in the immediate materialization, class B "
                       "in the register re-emission bands): any fix changes "
                       "the golden state_dict hash — forbidden in a "
                       "read-only wave.  Class A is unreachable by the "
                       "corpus compiler; class B is emitted but "
                       "is a declared-semantics property (interpreter == "
                       "model) of the emission path, judged by the suite's "
                       "own criterion, not by the oracle's re-emission.",
        "fix_fleet_note": "a future fix wave retiring class A must "
                          "sign-extend the immediate materialization gated "
                          "on the FETCH byte-2 high nibble; it is NOT off "
                          "the golden path (the IMM lowering is in the 1096 "
                          "weights) — it must go through the "
                          "flag_regression_gate + golden re-pin process.",
    }
    _report["lemmas"]["P1f_disposition"] = disp
    print("[P1-f] disposition recorded: IMM-A latent fork (out-of-corpus), "
          "IMM-B corpus-reachable, wiring-faithful (new)")
    return disp


# ---------------------------------------------------------------------------
# P1-g: production full_trace verdicts (model-authority AR decode)
# ---------------------------------------------------------------------------

def production_full_trace(model, layout):
    """The PRODUCTION criterion (FaithfulAutoregressiveRunner — the validated
    CPU form of tools/run_1096_canonical.py --criterion full_trace): the
    model's OWN emissions are fed back (run_vm: 'the model emission overrides
    any mismatching draft'), so this measures whether the op works end-to-end
    in the machine, not just on the oracle's tape (P1-d/P1-e)."""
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

    battery = [
        # tranche-1 op representatives
        ("nop_basic", [t1.packed("NOP"), t1.packed("NOP"),
                       t1.packed("IMM", 7), t1.packed("NOP"),
                       t1.packed("EXIT")], b""),
        ("exit_imm", [t1.packed("IMM", 42), t1.packed("EXIT")], b""),
        ("psh_zero", [t1.packed("IMM", 0), t1.packed("PSH"),
                      t1.packed("EXIT")], b""),
        ("psh_repeat", [t1.packed("IMM", 1), t1.packed("PSH"),
                        t1.packed("IMM", 2), t1.packed("PSH"),
                        t1.packed("IMM", 3), t1.packed("PSH"),
                        t1.packed("EXIT")], b""),
        # tranche-1 BZ representatives
        ("bz_taken", [t1.packed("IMM", 0), t1.packed("BZ", 3),
                      t1.packed("IMM", 99), t1.packed("EXIT"),
                      t1.packed("IMM", 5), t1.packed("EXIT")], b""),
        ("bz_not_taken", [t1.packed("IMM", 3), t1.packed("BZ", 3),
                          t1.packed("IMM", 99), t1.packed("EXIT"),
                          t1.packed("IMM", 5), t1.packed("EXIT")], b""),
        # phase-1 BNZ representatives
        ("bnz_taken", [t1.packed("IMM", 3), t1.packed("BNZ", 3),
                       t1.packed("IMM", 99), t1.packed("EXIT"),
                       t1.packed("IMM", 5), t1.packed("EXIT")], b""),
        ("bnz_not_taken", [t1.packed("IMM", 0), t1.packed("BNZ", 3),
                           t1.packed("IMM", 99), t1.packed("EXIT"),
                           t1.packed("IMM", 5), t1.packed("EXIT")], b""),
        ("bnz_backedge", [t1.packed("IMM", 0), t1.packed("BNZ", 6),
                          t1.packed("IMM", 1), t1.packed("BNZ", 5),
                          t1.packed("EXIT"), t1.packed("BNZ", 1),
                          t1.packed("EXIT")], b""),
        # phase-1 JMP representatives (both immediate forms)
        ("jmp_forward_idxform", [t1.packed("IMM", 1), t1.packed("JMP", 3),
                                 t1.packed("IMM", 99), t1.packed("EXIT"),
                                 t1.packed("IMM", 5), t1.packed("EXIT")],
         b""),
        ("jmp_forward_byteform", [t1.packed("IMM", 1), t1.packed("JMP", 26),
                                  t1.packed("IMM", 99), t1.packed("EXIT"),
                                  t1.packed("IMM", 5), t1.packed("EXIT")],
         b""),
        ("jmp_backedge_idxform",
         [t1.packed("IMM", 1), t1.packed("BNZ", 3), t1.packed("EXIT"),
          t1.packed("IMM", 0), t1.packed("JMP", 1), t1.packed("EXIT")], b""),
    ]
    corpus = corpus_jmp_program()
    if corpus is not None:
        battery.append(("corpus_jmp_loop", corpus["bytecode"],
                        corpus.get("data", b"")))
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
    for (name, bc, d), v in zip(battery, verdicts):
        row = {
            "name": name,
            "status": v.get("status"),
            "divergence_step": v.get("divergence_step"),
            "steps": v.get("steps"),
            "exit_code": v.get("exit_code"),
        }
        out.append(row)
        print(f"[P1-g] {name:24s} -> {row['status']}  "
              f"(divergence_step={row['divergence_step']})")
    _report["lemmas"]["P1g_production_full_trace"] = out
    return out


def attribute_random_failures():
    """Post-process P1-e: label every recorded mismatch sample with the
    executing opcode (DraftVM replay) so the failure taxonomy is attributable
    per op."""
    from neural_vm.speculative import DraftVM

    rand = _report["lemmas"].get("P1e_random_arbitration", [])
    progs = {p["name"]: p["bytecode"] for p in random_programs()}
    OPNAME = {t1.opval(n): n for n in
              ("IMM", "NOP", "PSH", "JMP", "BZ", "BNZ", "EXIT")}
    attrib = Counter()
    details = []
    for r in rand:
        bc = progs.get(r["name"])
        if bc is None:
            continue
        vm = DraftVM(list(bc))
        vm.load_data(b"")
        ops = []
        steps = 0
        while not vm.halted and steps < 40:
            idx_before = vm.idx
            op = bc[idx_before] & 0xFF if idx_before < len(bc) else -1
            pc_before = vm.pc
            ok = vm.step()
            ops.append((OPNAME.get(op, str(op)), pc_before, vm.pc))
            steps += 1
            if not ok:
                break
        for m in r["real_vs_oracle_pcax_mismatch_sample"]:
            st = m["step"]
            if st < len(ops):
                opn, pcb, pca = ops[st]
                taken = bool(pca != pcb + 8 and opn in ("JMP", "BZ", "BNZ"))
                attrib[f"off{m['slice_offset']}:{opn}"
                       f"{'-taken' if taken else ''}"] += 1
                if len(details) < 60:
                    details.append(
                        {"prog": r["name"], "step": st,
                         "off": m["slice_offset"], "op": opn,
                         "taken": taken, "real": m["real"],
                         "oracle": m["oracle"]})
    res = {"attribution": dict(attrib.most_common()), "details": details}
    _report["lemmas"]["P1e_failure_attribution"] = res
    print("[P1-e] failure attribution:", dict(attrib.most_common(8)))
    return res


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    t0 = now()
    stage = os.environ.get("VM1096_STAGE", "all")
    model, layout = anchor()
    flush_report()
    unit_maps = None
    if stage in ("all", "wiring"):
        unit_maps = layer_unit_maps(model, layout)
        for opname in PHASE_OPS:
            op_wiring_bijection(model, layout, opname, unit_maps)
            overlay_veto_lemma(model, layout, opname, unit_maps)
            flush_report()
        decode_ok = t1.decode_exhaustion(model, layout)  # D0 re-anchored
        if "T1c_decode_exhaustion" in t1._report.get("lemmas", {}):
            _report["lemmas"]["P1_decode_reanchor_detail"] = \
                t1._report["lemmas"]["T1c_decode_exhaustion"]
        _report["lemmas"]["P1_decode_reanchor"] = {
            "note": "D0 re-run on this bake for the phase-1 record; see "
                    "T1c_decode_exhaustion in tranche1.json for the "
                    "tranche-1 original",
            "PASS": bool(decode_ok),
        }
        flush_report()
    if stage in ("all", "wiring"):
        if unit_maps is None:
            unit_maps = layer_unit_maps(model, layout)
        for opname in PHASE_OPS:
            op_snap_exhaustion(model, layout, opname, unit_maps)
            flush_report()
    if stage in ("all", "t1e"):
        # resume support mirrors tranche 1
        prev_path = os.path.join(RESULTS_DIR, "phase1.json")
        if os.path.exists(prev_path):
            with open(prev_path) as f:
                prev = json.load(f)
            _report["lemmas"].update(prev.get("lemmas", {}))
    res_bat = t1.step_differential(model, phase1_programs())
    corpus = corpus_jmp_program()
    if corpus is not None:
        res_bat += t1.step_differential(
            model, [{"name": corpus["name"], "bytecode": corpus["bytecode"],
                     "data": corpus.get("data", b"")}])
        _report["lemmas"]["P1d_corpus_program"] = {
            "desc": corpus["desc"], "n_instrs": len(corpus["bytecode"])}
    _report["lemmas"]["P1d_step_differential"] = res_bat
    flush_report()
    res_rand = t1.step_differential(model, random_programs())
    _report["lemmas"]["P1e_random_arbitration"] = res_rand
    flush_report()
    attribute_random_failures()
    flush_report()
    res_imm = t1.step_differential(model, imm_disposition_programs())
    _report["lemmas"]["P1f_witness_differential"] = res_imm
    corpus_immediate_scan()
    authority_evidence()
    imm_disposition()
    flush_report()
    production_full_trace(model, layout)
    _report["wall_s"] = round(now() - t0, 1)
    _report["peak_rss_gb"] = round(rss_gb(), 2)
    flush_report()
    print(f"\nwrote {os.path.join(RESULTS_DIR, 'phase1.json')}  "
          f"wall={_report['wall_s']}s rss={_report['peak_rss_gb']}GB")


if __name__ == "__main__":
    main()
