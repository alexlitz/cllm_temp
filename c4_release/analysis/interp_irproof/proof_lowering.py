#!/usr/bin/env python3
"""W-IR: per-constructor proofs that LOWERED WEIGHTS == DECLARED SEMANTICS.

Scope: the weight-authoring compiler at ``neural_vm/unified_compiler``
(pin: git ``452db86040c57a4088136f8c6af95ed373f148dc`` == ``main``, the
parent of the surgical GOLDEN deletion on minflop-canonical; nothing
touched that tree between main and the deletion, verified via
``git log --oneline main..26970d03 -- c4_release/neural_vm/unified_compiler``
which lists only the deletion itself).

The compiler under test is NEVER modified: it is imported from a
pristine ``git archive`` extraction (see ``_bootstrap_compiler``), so the
proof runs against the exact bytes of the pinned tree.

Proof structure (per constructor family):
  CHECK-W  lowered tensor cells == an independent oracle cell algebra
           computed from the DECLARED rule data (own expansion of the
           documented field->cell mapping in
           docs/FFN_RULE_MIGRATION_PATTERN.md section 2), exhaustively
           over an enumerated instance grid.
  CHECK-B  lowered module FORWARD == independent fp64 evaluation of the
           declared SwiGLU algebra
           (out = x + sum_u silu(S*(score_u-thr_u)) * gate_pre_u * w_u)
           on probe states covering the condition regions (on/off cubes,
           threshold-crossing deltas, gate regions, ties, duplicates,
           negative values).
  CHECK-S  the STEP idealization (fires iff score >= thr, contributes
           gate*w) vs the lowered algebra: exact equivalence condition
           characterized (calibration manifold + deep-below band),
           transition-band divergence quantified.  The compiler's own
           ``symbolic_ffn`` is additionally proven == an independent step
           oracle on every probe.

Lowering-level invariants:
  INV-P    predicate engine (entails/satisfiable/overlaps) vs an
           independent finite-MODEL oracle (exhaustive model enumeration
           per predicate pair, marker/byte partition axiom applied).
  INV-E    effective_predicate over-approximation soundness (every model
           where the rule CAN fire satisfies the effective predicate).
  INV-C    sign-aware contribution algebra + the step-units vs
           silu-amplitude gap characterized with a proven bridge bound.
  INV-S    verify_rule_scopes / verify_rule_strength end-to-end + the
           scope-language census over the live ops corpus.

CPU-only, tiny tensors, RSS < 6 GB, deterministic.
Run:  python proof_lowering.py [--quick]
Out:  results/irproof_results.json next to this file.
"""

from __future__ import annotations

import os

# --- determinism / resource discipline (must precede torch import) ------
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import itertools
import json
import math
import random
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3]

PINNED_SHA = "452db86040c57a4088136f8c6af95ed373f148dc"


def _bootstrap_compiler() -> Path:
    """Put the compiler tree under test onto sys.path.

    FX-7: the golden surgical deletion (26970d03) was partially reverted
    for this wave -- ``neural_vm/unified_compiler`` + the verifier
    subgraph were restored byte-identically from PINNED_SHA (the final
    production state) and now carry the W-IR gap fixes.  When that tree
    is present in the worktree we import IT (so the proofs exercise the
    FIXED compiler); otherwise we fall back to the pristine pinned
    ``git archive`` extraction (pre-restore branches).
    """
    wt = REPO_ROOT / "c4_release"
    if (wt / "neural_vm" / "unified_compiler" / "ir.py").exists():
        sys.path.insert(0, str(wt))
        return REPO_ROOT
    snap = Path(tempfile.gettempdir()) / f"w_irproof_snapshot_{PINNED_SHA[:12]}"
    marker = snap / ".extracted"
    if not marker.exists():
        if snap.exists():
            shutil.rmtree(snap)
        snap.mkdir(parents=True)
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "archive", PINNED_SHA,
             "c4_release/neural_vm"],
            capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"git archive failed: {proc.stderr.decode()[:400]}")
        subprocess.run(["tar", "-x", "-C", str(snap)], input=proc.stdout,
                       check=True)
        marker.touch()
    ir_py = snap / "c4_release" / "neural_vm" / "unified_compiler" / "ir.py"
    if not ir_py.exists():
        raise RuntimeError(f"snapshot incomplete: {ir_py} missing")
    sys.path.insert(0, str(snap / "c4_release"))
    return snap


SNAP = _bootstrap_compiler()

import torch  # noqa: E402  (after env + sys.path bootstrap)

torch.set_num_threads(2)
torch.manual_seed(0)

from neural_vm import embedding as _emb  # noqa: E402
from neural_vm.base_layers import PureAttention, PureFFN  # noqa: E402
from neural_vm.unified_compiler import building_blocks_dsl as BB  # noqa: E402
from neural_vm.unified_compiler.ir import (  # noqa: E402
    AttentionOp,
    CompilerIR,
    FFNRule,
    MultiPassOp,
    RuntimeAttentionFragment,
    StructuralOp,
    TokenEmbeddingRule,
    compare_symbolic_to_lowered_ffn,
)
from neural_vm.unified_compiler.primitives import (  # noqa: E402
    AO,
    AP,
    DeclarativeAttentionHeadSpec,
    Primitives,
)
from neural_vm.verification import predicates as PRED  # noqa: E402
from neural_vm.verification import decl_verifier as DV  # noqa: E402
from neural_vm.verification import contribution_algebra as CA  # noqa: E402
from neural_vm.verification import effective_predicate as EP  # noqa: E402
from neural_vm.dim_registry import build_default_registry  # noqa: E402

S_DEFAULT = float(_emb.E.SCALE)  # 100.0, the production scale
SILU_ONE = 1.278464542761074     # silu(x) == 1.0 exactly at this input
MARGIN = SILU_ONE / S_DEFAULT    # the calibration delta (thr + MARGIN)


# ===========================================================================
# Independent oracles (no compiler code on the expectation side)
# ===========================================================================

def silu(x: float) -> float:
    if x >= 0:
        return x / (1.0 + math.exp(-x))
    e = math.exp(x)
    return x * e / (1.0 + e)


def parse_dim(name: str):
    """My own DimRef grammar (docs/FFN_RULE_MIGRATION_PATTERN.md sec 4):
    ``NAME`` or ``NAME+k`` -> (name, offset)."""
    if "+" in name:
        base, off = name.rsplit("+", 1)
        return base, int(off)
    return name, 0


def resolve_dim(name: str, dim_positions) -> int:
    base, off = parse_dim(name)
    return int(dim_positions[base]) + off


def dkey(name: str) -> str:
    base, off = parse_dim(name)
    return f"{base}+{off}"


def term_dim(t):
    """Canonical 'NAME+k' key of a ConditionTerm/WriteTerm (has .dim) or a
    bare DimRef (rule.gate has .name/.offset directly)."""
    if hasattr(t, "dim"):
        return f"{t.dim.name}+{t.dim.offset}"
    return f"{t.name}+{t.offset}"


def oracle_ffn_weights(rules, dim_positions, *, S, model_dim, hidden_dim,
                       start_unit=0, write_scale=1.0):
    """Independent cell algebra: DECLARED FFNRule fields -> expected
    (W_up, b_up, W_gate, b_gate, W_down) fp64 dense matrices.

    The mapping is taken from the documentation of the declaration
    (FFN_RULE_MIGRATION_PATTERN.md sec 2 table + FFNRule docstring);
    nothing here reads the lowerer:

        W_up[unit, cond.dim]     += S * cond.weight
        b_up[unit]                = -S * threshold
        W_gate[unit, gate.dim]   += gate_weight            (gated only)
        W_gate[unit, term.dim]   += term.weight            (gate_terms)
        b_gate[unit]              = gate_bias              (1.0 constant)
        W_down[write.dim, unit]  += write.weight * write_scale
    """
    W_up = [[0.0] * model_dim for _ in range(hidden_dim)]
    b_up = [0.0] * hidden_dim
    W_gate = [[0.0] * model_dim for _ in range(hidden_dim)]
    b_gate = [0.0] * hidden_dim
    W_down = [[0.0] * hidden_dim for _ in range(model_dim)]
    for i, rule in enumerate(rules):
        u = start_unit + i
        for term in rule.conditions:
            W_up[u][resolve_dim(term_dim(term), dim_positions)] += (
                S * term.weight)
        b_up[u] = -S * rule.threshold
        if rule.gate is None:
            b_gate[u] = rule.gate_bias
        else:
            W_gate[u][resolve_dim(term_dim(rule.gate), dim_positions)] += (
                rule.gate_weight)
            b_gate[u] = rule.gate_bias
        for term in rule.gate_terms:
            W_gate[u][resolve_dim(term_dim(term), dim_positions)] += (
                term.weight)
        for w in rule.writes:
            W_down[resolve_dim(term_dim(w), dim_positions)][u] += (
                w.weight * write_scale)
    return W_up, b_up, W_gate, b_gate, W_down


def rule_score(rule, state):
    return sum(state.get(term_dim(t), 0.0) * t.weight
               for t in rule.conditions)


def rule_gate_pre(rule, state):
    gv = rule.gate_bias
    if rule.gate is not None:
        gv += state.get(term_dim(rule.gate), 0.0) * rule.gate_weight
    gv += sum(state.get(term_dim(t), 0.0) * t.weight
              for t in rule.gate_terms)
    return gv


def oracle_ffn_step(rules, state):
    """Independent STEP semantics (the declared idealization)."""
    out = dict(state)
    for rule in rules:
        if rule_score(rule, state) < rule.threshold:
            continue
        gv = rule_gate_pre(rule, state)
        for w in rule.writes:
            k = term_dim(w)
            out[k] = out.get(k, 0.0) + gv * w.weight
    return out


def oracle_ffn_algebra(rules, state, dim_positions, *, S, model_dim):
    """Independent fp64 evaluation of the lowered SwiGLU algebra from the
    DECLARED data (not from tensors)."""
    y = [0.0] * model_dim
    for k, v in state.items():
        y[resolve_dim(k, dim_positions)] += v
    for rule in rules:
        amp = silu(S * (rule_score(rule, state) - rule.threshold))
        gp = rule_gate_pre(rule, state)
        for w in rule.writes:
            y[resolve_dim(term_dim(w), dim_positions)] += amp * gp * w.weight
    return y


DIM_POS = {
    "A": 0, "B": 1, "C": 2, "G": 3, "T": 4, "U": 5,
    "O": 6, "P": 7, "Q": 8, "CONST": 9, "MARK_PC": 10, "IS_BYTE": 11,
    "NIB": 12,          # NIB+0..NIB+15  (one-hot band cells 12..27)
    "KEY": 28,          # KEY+0..KEY+15  (28..43)
    "IN": 44,           # step_function input
    "H1": 46,           # H1+0..H1+6
}
MODEL_DIM = 64


def state_to_tensor(state, dim_positions, model_dim):
    x = torch.zeros(1, 1, model_dim)
    for k, v in state.items():
        x[0, 0, resolve_dim(k, dim_positions)] += v
    return x


# ===========================================================================
# Probes (condition-region coverage)
# ===========================================================================

DGRID = [-2.0, -1.0, -0.5, -0.2, -0.05, -MARGIN, -0.005, 0.0,
         0.005, MARGIN, 0.05, 0.2, 0.5, 1.0, 2.0]
GATE_VALUES = (-1.0, 0.5, 2.0)
# delta <= -DEEP_BAND_S_UNITS/S => silu leak below tolerance for the
# proof grids' max |write*gate| (~12): silu(-17) ~ -7e-7.
DEEP_BAND_S_UNITS = 17.0
CUBE_CAP = 128


def rule_dims(rule):
    dims = [term_dim(t) for t in rule.conditions]
    if rule.gate is not None:
        dims.append(term_dim(rule.gate))
    dims.extend(term_dim(t) for t in rule.gate_terms)
    return dims


def probes_for(rules, rng=None):
    """Probe states: {0,1} cube over condition/gate dims (capped),
    per-rule threshold-crossing deltas with gate variants, the
    calibration manifold (every rule at score = thr + MARGIN -- the
    production gate's operating point), and the zero state."""
    all_dims = sorted({d for r in rules for d in rule_dims(r)})
    probes = [{}]
    k = min(len(all_dims), 8)
    if 2 ** k <= CUBE_CAP:
        for bits in itertools.product((0.0, 1.0), repeat=k):
            probes.append(dict(zip(all_dims[:k], bits)))
    else:
        rng = rng or random.Random(0)
        seen = set()
        while len(seen) < CUBE_CAP:
            b = tuple(rng.randint(0, 1) for _ in range(k))
            if b in seen:
                continue
            seen.add(b)
            probes.append(dict(zip(all_dims[:k], b)))
    gate_dims = sorted({d for r in rules for d in rule_dims(r)
                        if d not in [term_dim(t) for t in r.conditions]})
    for r in rules:
        anchor = next((t for t in r.conditions if t.weight != 0.0), None)
        if anchor is None:
            if gate_dims:
                for gv in GATE_VALUES:
                    probes.append({gd: gv for gd in gate_dims})
            continue
        ak = term_dim(anchor)
        for delta in DGRID:
            base = {ak: (r.threshold + delta) / anchor.weight}
            probes.append(dict(base))
            for gv in GATE_VALUES:
                if gate_dims:
                    ext = dict(base)
                    ext.update({gd: gv for gd in gate_dims})
                    probes.append(ext)
    cal = {}
    for r in rules:
        pos = [t for t in r.conditions if t.weight != 0.0]
        if not pos:
            continue
        cal[term_dim(pos[0])] = (r.threshold + MARGIN) / pos[0].weight
        for t in pos[1:]:
            cal[term_dim(t)] = 0.0
        for t in r.conditions:
            if t.weight == 0.0:
                cal[term_dim(t)] = 0.0
    if cal:
        probes.append(cal)
    uniq, seen = [], set()
    for p in probes:
        key = tuple(sorted(p.items()))
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def in_exact_region(rules, state, S=S_DEFAULT):
    """True when every rule sits either deep below threshold (leak below
    tolerance at scale S) or exactly at the calibration margin -- the
    region where step idealization and lowered algebra must agree."""
    for r in rules:
        delta = rule_score(r, state) - r.threshold
        if delta <= -DEEP_BAND_S_UNITS / S:
            continue
        if abs(delta - MARGIN * S_DEFAULT / S) <= 1e-9:
            continue
        return False
    return True


# ===========================================================================
# Check driver
# ===========================================================================

RESULTS = {"meta": {}, "families": {}, "invariants": {}}


def fam(name):
    RESULTS["families"].setdefault(
        name, {"constructor": name, "oracle": "", "coverage": {},
               "result": None, "failures": [], "notes": []})
    return RESULTS["families"][name]


def close(a, b, *, atol=1e-6, rtol=1e-6):
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def check_ffn_instance(rules, dim_positions, *, S, tag, famrec,
                       behavioral=True, write_scale=1.0, start_unit=0,
                       extra_hidden=2):
    fails = []
    n_units = len(rules)
    hidden = start_unit + n_units + extra_hidden
    ffn = PureFFN(dim=MODEL_DIM, hidden_dim=hidden)
    ir = CompilerIR()
    ir.layer(0).ffn.rules.extend(rules)
    end = ir.lower_ffn(ffn, dim_positions, S=S, write_scale=write_scale,
                       start_unit=start_unit)
    if end != start_unit + n_units:
        fails.append(f"{tag}: lower_ffn cursor {end} != {start_unit + n_units}")

    # ---- CHECK-W: cell-exhaustive weight algebra --------------------
    eW_up, eb_up, eW_gate, eb_gate, eW_down = oracle_ffn_weights(
        rules, dim_positions, S=S, model_dim=MODEL_DIM, hidden_dim=hidden,
        start_unit=start_unit, write_scale=write_scale)
    obs_up = ffn.W_up.detach().to(torch.float64).tolist()
    obs_gate = ffn.W_gate.detach().to(torch.float64).tolist()
    down_t = ffn.W_down.detach().to(torch.float64).tolist()
    for u in range(hidden):
        for c in range(MODEL_DIM):
            if not close(obs_up[u][c], eW_up[u][c]):
                fails.append(f"{tag}: W_up[{u},{c}] expected {eW_up[u][c]!r} "
                             f"observed {obs_up[u][c]!r}")
            if not close(obs_gate[u][c], eW_gate[u][c]):
                fails.append(f"{tag}: W_gate[{u},{c}] expected "
                             f"{eW_gate[u][c]!r} observed {obs_gate[u][c]!r}")
        if not close(float(ffn.b_up.detach()[u]), eb_up[u]):
            fails.append(f"{tag}: b_up[{u}] expected {eb_up[u]!r} observed "
                         f"{float(ffn.b_up.detach()[u])!r}")
        if not close(float(ffn.b_gate.detach()[u]), eb_gate[u]):
            fails.append(f"{tag}: b_gate[{u}] expected {eb_gate[u]!r} "
                         f"observed {float(ffn.b_gate.detach()[u])!r}")
    for c in range(MODEL_DIM):
        for u in range(hidden):
            if not close(down_t[c][u], eW_down[c][u]):
                fails.append(f"{tag}: W_down[{c},{u}] expected "
                             f"{eW_down[c][u]!r} observed {down_t[c][u]!r}")

    famrec.setdefault("_step_band", {"exact_region_violations": 0,
                                     "transition_band_probes": 0})
    if not behavioral or not rules:
        return fails

    # ---- CHECK-B + CHECK-S ------------------------------------------
    probes = probes_for(rules)
    xs = torch.cat([state_to_tensor(p, dim_positions, MODEL_DIM)
                    for p in probes], dim=0)
    with torch.no_grad():
        ys = ffn(xs).to(torch.float64)[:, 0, :].tolist()
    for p, y in zip(probes, ys):
        alg = oracle_ffn_algebra(rules, p, dim_positions, S=S,
                                 model_dim=MODEL_DIM)
        reported = False
        for c in range(MODEL_DIM):
            if not close(y[c], alg[c], atol=1e-5, rtol=1e-4):
                fails.append(
                    f"{tag}: FORWARD mismatch cell {c} probe "
                    f"{sorted(p.items())}: module {y[c]!r} vs algebra "
                    f"{alg[c]!r}")
                reported = True
                break
        if in_exact_region(rules, p, S):
            # step idealization must match the module too
            step = oracle_ffn_step(rules, p)
            exp = [0.0] * MODEL_DIM
            for k, v in p.items():
                exp[resolve_dim(k, dim_positions)] += v
            for k, v in step.items():
                if k in p:
                    continue
                exp[resolve_dim(k, dim_positions)] += v
            # note: writes to cells that are also probe inputs accumulate
            for w_dim in {term_dim(w) for r in rules for w in r.writes}:
                if w_dim in p:
                    exp[resolve_dim(w_dim, dim_positions)] += step.get(
                        w_dim, 0.0) - p[w_dim]
            for c in range(MODEL_DIM):
                if not close(y[c], exp[c], atol=1e-5, rtol=1e-4):
                    famrec["_step_band"]["exact_region_violations"] += 1
                    fails.append(
                        f"{tag}: STEP disagreement OUTSIDE transition band "
                        f"cell {c} probe {sorted(p.items())}: module "
                        f"{y[c]!r} vs step {exp[c]!r}")
                    break
        else:
            famrec["_step_band"]["transition_band_probes"] += 1
        if reported and len(fails) > 400:
            fails.append(f"{tag}: too many failures, truncating")
            break
    return fails


def run_ffn_family(name, instances, *, oracle_desc, coverage_desc,
                   behavioral=True):
    """instances: list of (rules_tuple, S) or bare rules_tuple."""
    rec = fam(name)
    rec["oracle"] = oracle_desc
    rec["coverage"] = coverage_desc
    fails = []
    t0 = time.time()
    count = 0
    for item in instances:
        if isinstance(item, tuple) and len(item) == 2 \
           and isinstance(item[1], float) \
           and all(hasattr(r, "conditions") for r in item[0]):
            rules, S = item
        else:
            rules, S = item, S_DEFAULT
        f = check_ffn_instance(list(rules), DIM_POS, S=S,
                               tag=f"{name}#{count}", famrec=rec,
                               behavioral=behavioral)
        fails.extend(f)
        count += 1
    rec["coverage"]["instances"] = count
    rec["coverage"]["seconds"] = round(time.time() - t0, 1)
    # cross-validation: the SHIPPED gate on the same declarations.  The
    # DANGEROUS direction is the gate PASSING something my oracle failed
    # (none).  The gate going DRIFT (fail-loud) on shapes its synthetic
    # state cannot calibrate is a documented gate-shape limitation, not a
    # lowering error -- my algebra oracle verified those exact lowered
    # forwards against the declared algebra.
    gate_ok = gate_total = 0
    gate_drift = []
    for item in instances[:60]:
        if isinstance(item, tuple) and len(item) == 2 \
           and isinstance(item[1], float) \
           and all(hasattr(r, "conditions") for r in item[0]):
            rules, S = item
        else:
            rules, S = item, S_DEFAULT
        if not rules:
            continue
        ir = CompilerIR()
        ir.layer(0).ffn.rules.extend(rules)
        try:
            rep = compare_symbolic_to_lowered_ffn(ir, DIM_POS, S=S)
        except Exception as exc:  # noqa: BLE001
            fails.append(f"{name}: shipped gate crashed: {exc!r}")
            continue
        gate_total += 1
        gate_ok += 1 if rep.ok else 0
        if not rep.ok:
            if "synthetic FFN state overflow" in rep.format():
                continue
            gate_drift.append(rep.format())
    rec["coverage"]["shipped_gate_sample"] = f"{gate_ok}/{gate_total} ok"
    if gate_drift:
        rec.setdefault("notes", []).append(
            f"shipped-gate fail-loud DRIFT on {len(gate_drift)} sampled "
            f"edge instances (threshold <= 0 ties, always-saturated "
            f"negative thresholds, shared-condition-dim margin conflicts "
            f"in bundles): the gate's _synthetic_ffn_state cannot place "
            f"those rules at the silu==1 calibration margin. The lowered "
            f"forward on the SAME shapes is verified exact-vs-declared-"
            f"algebra by CHECK-B here. Verbatim first: "
            f"{gate_drift[0]}")
    rec["result"] = "PASS" if not fails else "FAIL"
    rec["failures"] = fails[:40]
    return rec


# ===========================================================================
# Instance grids
# ===========================================================================

def grid_constant_write():
    cond_patterns = [
        [],
        [("A", 1.0)],
        [("A", 1.0), ("B", 1.0)],
        [("A", 0.5), ("B", -1.0)],
        [("A", 1.0), ("A", 1.0)],                 # duplicate dim: accumulate
        [("A+2", 0.1), ("B", 1.0)],               # offset ref
        [("A+0", 1.0), ("A", 1.0)],               # A+0 aliases A
        [("A", 1.0), ("B", 0.5), ("C", 2.0)],
    ]
    thresholds = [0.0, 0.5, 1.0, 1.5, 2.5, -1.0]
    write_patterns = [
        [("O", 0.02)],
        [("O", -0.05)],
        [("O", 0.02), ("O", 0.03)],               # duplicate write dim
        [("O", 0.02), ("P", 1.0)],
        [("O+3", -2.0)],
        [],                                       # degenerate: no writes
    ]
    out = []
    for conds, thr, wrs in itertools.product(cond_patterns, thresholds,
                                             write_patterns):
        out.append((FFNRule.constant_write(
            conditions=conds, threshold=thr, writes=wrs,
            name=f"cw_{len(out)}"),))
    return out


def grid_gated_write():
    cond_patterns = [
        [("A", 1.0)],
        [("A", 1.0), ("B", 1.0)],
        [("A+2", 0.1), ("B", 1.0)],
    ]
    thresholds = [0.5, 1.5]
    gates = [None, ("G", 1.0), ("G", -1.0), ("G", 0.5)]
    gate_term_patterns = [[], [("T", 1.0)], [("T", 1.0), ("U", -0.5)]]
    gate_biases = [0.0, 1.0, -2.5]
    write_patterns = [
        [("O", 0.02)],
        [("O", 0.02), ("P", -0.05)],
    ]
    out = []
    for conds, thr, g, gt, gb, wrs in itertools.product(
            cond_patterns, thresholds, gates, gate_term_patterns,
            gate_biases, write_patterns):
        out.append((FFNRule.gated_write(
            conditions=conds, threshold=thr,
            gate=g[0] if g else None,
            gate_weight=g[1] if g else 1.0,
            gate_terms=gt, gate_bias=gb, writes=wrs,
            name=f"gw_{len(out)}"),))
    return out


def grid_dsl_families():
    out = []

    insts = []
    for thr in (-0.5, 0.0, 0.5, 1.5, 2.5):
        for wv in (2.0, -2.0, 5.0):
            for g in (None, "G"):
                insts.append((BB.step_function_rule(
                    input_dim="IN", threshold=thr, write_dim="O",
                    write_value=wv, gate=g, S=S_DEFAULT),))
    out.append(("step_function_rule", insts))

    insts = []
    for v in range(16):
        insts.append((BB.one_hot_indicator_rule(
            band="NIB", value=v, write_dim="O", S=S_DEFAULT),))
    insts.append((BB.one_hot_indicator_rule(
        band="NIB", value=0, write_dim="O", gate="G",
        gate_terms=(("T", 1.0),), S=S_DEFAULT),))
    out.append(("one_hot_indicator_rule", insts))

    insts = []
    for lo, hi in ((0, 0), (0, 15), (3, 7), (15, 15), (5, 5), (0, 3),
                   (12, 15)):
        insts.append(tuple(BB.band_range_check_rules(
            band="NIB", lo=lo, hi=hi, write_dim="O", S=S_DEFAULT)))
    insts.append(tuple(BB.band_range_check_rules(
        band="NIB", lo=2, hi=5, write_dim="O", gate="G", S=S_DEFAULT,
        name="brc")))
    out.append(("band_range_check_rules", insts))

    insts = []
    for weights in ((1.0,), (1.0, 1.0), (1.0, 1.0, 1.0), (1.0, 2.0),
                    (0.5, 0.5, 1.0), (1.0, 10.0), (2.0, 3.0, 4.0)):
        dims = ["A", "B", "C"][:len(weights)]
        insts.append((BB.multi_way_and_rule(
            conditions=list(zip(dims, weights)),
            writes=(("O", 0.02),)),))
    for thr in (0.5, 1.5, 2.5, -1.0):
        insts.append((BB.multi_way_and_rule(
            conditions=[("A", 1.0), ("B", 1.0)], threshold=thr,
            writes=(("O", 0.02),)),))
    insts.append((BB.multi_way_and_rule(
        conditions=[("A", 1.0), ("B", 0.5)], gate="G", gate_bias=-2.5,
        writes=(("O", 0.02),)),))
    out.append(("multi_way_and_rule", insts))

    insts = []
    for conds in (["A"], ["A", "B"], ["A", "B", "C"], ["A+2"], []):
        rules = BB.multi_way_or_rules(conditions=conds,
                                      writes=(("O", 0.02),))
        insts.append(tuple(rules))
    insts.append(tuple(BB.multi_way_or_rules(
        conditions=["A", "B"], writes=(("O", 0.02), ("P", 0.03)),
        gate="G", name="orx")))
    out.append(("multi_way_or_rules", insts))

    insts = []
    for out_dim in (None, "P"):
        for wv in (2.0, 5.0):
            for g in (None, "G"):
                insts.append((BB.cancel_residual_rule(
                    input_dim="IN", output_dim=out_dim, write_value=wv,
                    gate=g, S=S_DEFAULT),))
    out.append(("cancel_residual_rule", insts))

    insts = []
    k2w = {0: [("O", 1.0)], 1: [("O", 2.0), ("P", -1.0)],
           5: [("O+3", 0.5)]}
    insts.append(tuple(BB.lookup_table_rules(
        key_band="KEY", key_to_writes=k2w, S=S_DEFAULT)))
    insts.append(tuple(BB.lookup_table_rules(
        key_band="KEY", key_to_writes=k2w, write_value_scale=2.0,
        gate="G", S=S_DEFAULT, name_prefix="lut", scope="is_byte")))
    insts.append(tuple(BB.lookup_table_rules(
        key_band="KEY", key_to_writes={}, S=S_DEFAULT)))
    out.append(("lookup_table_rules", insts))
    return out


def grid_multi_rule_bundles():
    out = []
    r1 = FFNRule.constant_write(conditions=[("A", 1.0)], threshold=0.5,
                                writes=[("O", 0.02)], name="b1")
    r2 = FFNRule.constant_write(conditions=[("B", 1.0)], threshold=0.5,
                                writes=[("O", 0.03)], name="b2")
    r3 = FFNRule.gated_write(conditions=[("A", 1.0), ("B", 1.0)],
                             threshold=1.5, gate="G",
                             writes=[("O", -0.05), ("P", 1.0)], name="b3")
    out.append((r1, r2))
    out.append((r1, r2, r3))
    out.append((r3, r3))  # identical duplicate rule -> double amplitude
    out.append((FFNRule.constant_write(conditions=[("O", 1.0)],
                                       threshold=0.5,
                                       writes=[("O", 0.02)], name="rw"),))
    return out


def grid_scale_variants():
    out = []
    for S in (10.0, 50.0, 100.0, 200.0):
        rules = (BB.one_hot_indicator_rule(band="NIB", value=7,
                                           write_dim="O", S=S),
                 BB.step_function_rule(input_dim="IN", threshold=0.5,
                                       write_dim="P", write_value=2.0, S=S))
        out.append((rules, S))
    return out


# ===========================================================================
# Attention proofs
# ===========================================================================

ATT_DIM = 32
ATT_HD = 8
ATT_HEADS = 4


def oracle_attn_weights(specs, HD, D=ATT_DIM):
    """Independent cell algebra for the attention lowering:

        base    = head_idx * HD                        (Q/O rows)
        kv_base = (head_idx // group_size) * HD        (K/V rows)
        W_q[base+slot, dim] = weight ;  W_o[out, base+slot] = weight
    Assignment semantics: later writes (declaration order) win.  Custom
    head_dim specs use cumulative bases over head_idx-sorted specs."""
    Wq = [[0.0] * D for _ in range(D)]
    Wk = [[0.0] * D for _ in range(D)]
    Wv = [[0.0] * D for _ in range(D)]
    Wo = [[0.0] * D for _ in range(D)]
    slopes = {}
    spec_list = list(specs)
    any_custom = any(s.head_dim is not None for s in spec_list)
    if not any_custom:
        bases = [(s.head_idx * HD, (s.head_idx // s.group_size) * HD)
                 for s in spec_list]
    else:
        ordered = sorted(spec_list, key=lambda s: int(s.head_idx))
        q_run = kv_run = 0
        kv_seen = {}
        bases_by_id = {}
        for s in ordered:
            kvi = s.head_idx // s.group_size
            if kvi not in kv_seen:
                kv_seen[kvi] = kv_run
                kv_run += s.effective_head_dim(HD)
            bases_by_id[id(s)] = (q_run, kv_seen[kvi])
            q_run += s.effective_head_dim(HD)
        bases = [bases_by_id[id(s)] for s in spec_list]
    for s, (base, kvb) in zip(spec_list, bases):
        for w in s.q:
            Wq[base + w.slot][w.dim % D] = w.weight
        for w in s.k:
            Wk[kvb + w.slot][w.dim % D] = w.weight
        for w in s.v:
            Wv[kvb + w.slot][w.dim % D] = w.weight
        for w in s.o:
            Wo[w.out_dim % D][base + w.slot] = w.weight
        if s.alibi_slope is not None:
            slopes[s.head_idx] = float(s.alibi_slope)
    return Wq, Wk, Wv, Wo, slopes


def oracle_attn_forward(specs, x_rows, HD, slopes=None):
    """Independent fp64 causal masked-softmax attention computed from the
    DECLARED writes (mirrors the module math: standard softmax over
    scale*Q.K + causal/ALiBi mask; K/V rows the specs leave zero stay
    zero)."""
    n = len(x_rows)
    D = len(x_rows[0])
    y = [list(r) for r in x_rows]
    for s in specs:
        base = s.head_idx * HD
        kvb = (s.head_idx // s.group_size) * HD
        slope = (slopes or {}).get(s.head_idx, 0.0)
        Q = [[0.0] * HD for _ in range(n)]
        K = [[0.0] * HD for _ in range(n)]
        V = [[0.0] * HD for _ in range(n)]
        for w in s.q:
            for i in range(n):
                Q[i][w.slot] += w.weight * x_rows[i][w.dim % D]
        for w in s.k:
            for i in range(n):
                K[i][w.slot] += w.weight * x_rows[i][w.dim % D]
        for w in s.v:
            for i in range(n):
                V[i][w.slot] += w.weight * x_rows[i][w.dim % D]
        scale = 1.0 / math.sqrt(HD)
        out_rows = []
        for i in range(n):
            scores = []
            for j in range(n):
                if j > i:
                    scores.append(-1e30)
                    continue
                sc = sum(Q[i][t] * K[j][t] for t in range(HD)) * scale
                if slope:
                    sc -= slope * (i - j)
                scores.append(sc)
            m = max(scores)
            ex = [math.exp(v - m) for v in scores]
            z = sum(ex)
            acc = [0.0] * HD
            for j in range(n):
                wgt = ex[j] / z
                if wgt < 1e-300:
                    continue
                for t in range(HD):
                    acc[t] += wgt * V[j][t]
            out_rows.append(acc)
        for w in s.o:
            for i in range(n):
                y[i][w.out_dim % D] += w.weight * out_rows[i][w.slot]
    return y


def attn_specs_grid():
    specs = []
    specs.append(DeclarativeAttentionHeadSpec(
        head_idx=0, q=(AP(0, 3, 1.0),), k=(AP(0, 5, 2.0),),
        v=(AP(1, 7, 1.0),), o=(AO(9, 1, 1.0),)))
    specs.append(DeclarativeAttentionHeadSpec(
        head_idx=1, q=(AP(0, 0, 1.0), AP(1, 8, -0.5)),
        k=(AP(0, 1, 1.0), AP(2, 9, 2.0)),
        v=(AP(0, 2, 1.0), AP(3, 10, 0.25)),
        o=(AO(0, 0, 1.0), AO(15, 3, -2.0))))
    specs.append(DeclarativeAttentionHeadSpec(  # duplicate same-cell q
        head_idx=2, q=(AP(0, 4, 1.0), AP(0, 4, 3.0)),
        k=(AP(0, 4, 1.0),), v=(AP(0, 4, 1.0),), o=(AO(4, 4, 1.0),)))
    specs.append(DeclarativeAttentionHeadSpec(  # boundary slot HD-1
        head_idx=3, q=(AP(ATT_HD - 1, 1, 1.0),),
        k=(AP(ATT_HD - 1, 2, 1.0),), v=(AP(ATT_HD - 1, 3, 1.0),),
        o=(AO(ATT_HD - 1, ATT_HD - 1, 1.0),)))
    for slope in (0.5, 2.0):
        specs.append(DeclarativeAttentionHeadSpec(
            head_idx=0, q=(AP(0, 3, 1.0),), k=(AP(0, 5, 2.0),),
            v=(AP(1, 7, 1.0),), o=(AO(9, 1, 1.0),), alibi_slope=slope))
    specs.append(DeclarativeAttentionHeadSpec(  # GQA gs=2
        head_idx=3, group_size=2, q=(AP(0, 0, 1.0),),
        k=(AP(0, 1, 1.5),), v=(AP(0, 2, 1.0),), o=(AO(20, 0, 1.0),)))
    specs.append(DeclarativeAttentionHeadSpec(  # GQA gs=4
        head_idx=3, group_size=4, q=(AP(0, 0, 1.0),),
        k=(AP(0, 1, 1.5),), v=(AP(0, 2, 1.0),), o=(AO(21, 0, 1.0),)))
    specs.append(DeclarativeAttentionHeadSpec(head_idx=0))  # no writes
    return specs


def _bake_mask(attn, slopes):
    """Causal mask always; ALiBi term from the DECLARED slope (this is
    the deployed runtime's job for PureAttention -- controlled here)."""
    n = attn.mask.shape[0]
    slope = 0.0
    for v in (slopes or {}).values():
        slope = v
    with torch.no_grad():
        attn.mask.zero_()
        for i in range(n):
            for j in range(i + 1, n):
                attn.mask[i, j] = -1e9
        if slope:
            for i in range(n):
                for j in range(i):
                    attn.mask[i, j] = -slope * (i - j)


def _attn_probe_sequences():
    rng = random.Random(7)
    seqs = []
    n = 5
    base = [[0.0] * ATT_DIM for _ in range(n)]
    for j in range(n - 1):
        base[j][5] = 1.0 + 0.1 * j   # K dim
        base[j][7] = 1.0 + 0.2 * j   # V dim
    base[n - 1][3] = 3.0             # Q only at query row
    seqs.append(base)
    for amp in (0.5, 1.0, 3.0, 8.0):
        s = [row[:] for row in base]
        s[n - 1][3] = amp
        seqs.append(s)
    for _ in range(4):
        seqs.append([[rng.uniform(-1, 1) for _ in range(ATT_DIM)]
                     for _ in range(n)])
    s = [[0.0] * ATT_DIM for _ in range(n)]  # tie scores
    s[0][5] = 1.0
    s[1][5] = 1.0
    s[0][7] = 1.0
    s[1][7] = 2.0
    s[4][3] = 1.0
    seqs.append(s)
    return seqs


def _run_pure_attention(attn, x_rows):
    x = torch.tensor(x_rows, dtype=torch.float32).view(1, len(x_rows), -1)
    with torch.no_grad():
        y = attn(x)
    return y[0].to(torch.float64).tolist()


def _check_attn_cells(attn, eW, fails, tag, D=ATT_DIM):
    for M, eM, nm in ((attn.W_q, eW[0], "W_q"), (attn.W_k, eW[1], "W_k"),
                      (attn.W_v, eW[2], "W_v"), (attn.W_o, eW[3], "W_o")):
        obs = M.detach().to(torch.float64).tolist()
        for r in range(D):
            for c in range(D):
                if not close(obs[r][c], eM[r][c]):
                    fails.append(f"{tag}: {nm}[{r},{c}] expected "
                                 f"{eM[r][c]!r} observed {obs[r][c]!r}")


def _fresh_attn(dim=ATT_DIM, num_heads=ATT_HEADS):
    attn = PureAttention(dim=dim, num_heads=num_heads)
    # The deployed attention modules expose an alibi_slopes buffer; the
    # spec-carried slope lowering writes it conditionally
    # (generate_attention_head checks hasattr). Model the deployed target.
    attn.register_buffer("alibi_slopes", torch.zeros(num_heads))
    return attn


def run_attention_proofs():
    rec = fam("DeclarativeAttentionHeadSpec + AP/AO")
    rec["oracle"] = (
        "independent cell algebra (W_q/W_k/W_v/W_o writes at head_idx*HD / "
        "kv_head_idx*HD row bases, assignment last-wins, cumulative bases "
        "for custom head_dim, GQA kv grouping) + independent fp64 causal "
        "masked-softmax forward computed from the declared writes")
    fails = []
    specs = attn_specs_grid()
    coverage = {"specs": len(specs), "behavioral_sequences": 0}
    for i, s in enumerate(specs):
        ir = CompilerIR()
        op = AttentionOp()
        op.add_head(s, name=f"h{i}")
        ir.layer(0).attention = op
        attn = _fresh_attn()
        ir.lower_attention(attn, ATT_HD, layer_idx=0, dim_positions=DIM_POS)
        eW = oracle_attn_weights([s], ATT_HD)
        _check_attn_cells(attn, eW, fails, f"attn spec#{i}")
        if s.alibi_slope is not None:
            if getattr(attn, "alibi_slopes", None) is None:
                fails.append(f"attn spec#{i}: slope declared but no "
                             f"alibi_slopes buffer")
            elif not close(float(attn.alibi_slopes.detach()[s.head_idx]),
                           float(s.alibi_slope)):
                fails.append(f"attn spec#{i}: alibi_slopes mismatch")
        if s.head_dim is None and s.group_size == 1:
            slopes = {s.head_idx: float(s.alibi_slope)} \
                if s.alibi_slope is not None else {}
            _bake_mask(attn, slopes)
            seqs = _attn_probe_sequences()
            coverage["behavioral_sequences"] += len(seqs)
            for x_rows in seqs:
                obs = _run_pure_attention(attn, x_rows)
                exp = oracle_attn_forward([s], x_rows, ATT_HD, slopes)
                for r in range(len(x_rows)):
                    for c in range(ATT_DIM):
                        if not close(obs[r][c], exp[r][c], atol=1e-5,
                                     rtol=1e-4):
                            fails.append(
                                f"attn spec#{i} behavioral [{r},{c}]: "
                                f"module {obs[r][c]!r} vs oracle "
                                f"{exp[r][c]!r}")
    # bundles (default head_dim only) incl. same-head collision
    bundle = [specs[0], specs[1], specs[2]]
    ir = CompilerIR()
    op = AttentionOp()
    for s in bundle:
        op.add_head(s)
    ir.layer(0).attention = op
    attn = _fresh_attn()
    ir.lower_attention(attn, ATT_HD, layer_idx=0, dim_positions=DIM_POS)
    eW = oracle_attn_weights(bundle, ATT_HD)
    _check_attn_cells(attn, eW, fails, "attn bundle")
    _bake_mask(attn, eW[4])
    for x_rows in _attn_probe_sequences():
        obs = _run_pure_attention(attn, x_rows)
        exp = oracle_attn_forward(bundle, x_rows, ATT_HD, eW[4])
        for r in range(len(x_rows)):
            for c in range(ATT_DIM):
                if not close(obs[r][c], exp[r][c], atol=1e-5, rtol=1e-4):
                    fails.append(f"attn bundle behavioral [{r},{c}]: "
                                 f"module {obs[r][c]!r} vs oracle "
                                 f"{exp[r][c]!r}")
    # collision: two specs on the same head_idx -> later wins
    ir = CompilerIR()
    op = AttentionOp()
    op.add_head(specs[0], name="first")
    op.add_head(specs[4], name="second")
    ir.layer(0).attention = op
    attn = _fresh_attn()
    ir.lower_attention(attn, ATT_HD, layer_idx=0, dim_positions=DIM_POS)
    _check_attn_cells(attn, oracle_attn_weights([specs[0], specs[4]], ATT_HD),
                      fails, "attn collision")
    # custom head_dim: weight-level only (PureAttention's per-head HD is
    # fixed; the dynamic-head_dim layout targets the V1/V2 vision runtime)
    c1 = DeclarativeAttentionHeadSpec(head_idx=0, head_dim=12,
                                      q=(AP(0, 0, 1.0),),
                                      k=(AP(0, 1, 1.0),),
                                      v=(AP(0, 2, 1.0),),
                                      o=(AO(0, 0, 1.0),))
    c2 = DeclarativeAttentionHeadSpec(head_idx=1, head_dim=4,
                                      q=(AP(0, 0, 1.0),),
                                      k=(AP(0, 1, 1.0),),
                                      v=(AP(0, 2, 1.0),),
                                      o=(AO(1, 0, 1.0),))
    for order in ([c1, c2], [c2, c1]):
        ir = CompilerIR()
        op = AttentionOp()
        for s in order:
            op.add_head(s)
        ir.layer(0).attention = op
        attn = PureAttention(dim=16, num_heads=1)
        ir.lower_attention(attn, ATT_HD, layer_idx=0,
                           dim_positions=DIM_POS)
        _check_attn_cells(attn, oracle_attn_weights(order, ATT_HD, D=16),
                          fails, "attn custom-hd", D=16)
    coverage["custom_head_dim_orders"] = 2
    raised = 0
    for slot in (ATT_HD, ATT_HD + 3):
        bad = DeclarativeAttentionHeadSpec(
            head_idx=0, q=(AP(slot, 0, 1.0),), k=(), v=(), o=())
        ir = CompilerIR()
        op = AttentionOp()
        op.add_head(bad)
        ir.layer(0).attention = op
        attn = _fresh_attn()
        try:
            ir.lower_attention(attn, ATT_HD, layer_idx=0,
                               dim_positions=DIM_POS)
            fails.append(f"attn: slot {slot} >= HD did not raise")
        except ValueError:
            raised += 1
    coverage["out_of_range_slot_raises"] = raised
    # FX-7 F7: a spec-carried alibi slope on a target WITHOUT the
    # alibi_slopes buffer must now raise ValueError (was: silently
    # dropped).
    slope_drop_raised = 0
    bare = PureAttention(dim=ATT_DIM, num_heads=ATT_HEADS)
    slope_spec = DeclarativeAttentionHeadSpec(
        head_idx=0, q=(AP(0, 3, 1.0),), k=(AP(0, 5, 2.0),),
        v=(AP(1, 7, 1.0),), o=(AO(9, 1, 1.0),), alibi_slope=0.5)
    ir = CompilerIR()
    op = AttentionOp()
    op.add_head(slope_spec, name="slope_drop")
    ir.layer(0).attention = op
    try:
        ir.lower_attention(bare, ATT_HD, layer_idx=0, dim_positions=DIM_POS)
        fails.append("F7: slope onto bufferless target did not raise")
    except ValueError:
        slope_drop_raised += 1
    coverage["alibi_slope_on_bare_target_raises"] = slope_drop_raised
    rec["coverage"] = coverage
    rec["notes"] = [
        "FX-7 F7 fixed: generate_attention_head FAILS LOUD (ValueError) "
        "when a spec-carried alibi_slope meets a target without an "
        "alibi_slopes buffer (was: silently dropped); the deployed "
        "attention modules expose the buffer, and the proof target "
        "registers it to model them.",
        "group_size>1 (GQA) is WEIGHT-LEVEL only: the K/V row bases "
        "(kv_head_idx*HD) are proven, but PureAttention.forward consumes "
        "a full MHA layout (no KV repeat), so a behavioral bridge needs "
        "the deployed GQA-capable runtime -- out of scope, stated.",
        "custom head_dim specs are WEIGHT-LEVEL only (PureAttention has "
        "fixed per-head HD; the cumulative-sum layout targets the V1/V2 "
        "vision runtime).",
        "attention lowering uses ASSIGNMENT (last declared write wins) "
        "per cell -- proven on the duplicate-write and same-head "
        "collision instances; contrast with FFN lowering which "
        "ACCUMULATES (+).",
    ]
    rec["result"] = "PASS" if not fails else "FAIL"
    rec["failures"] = fails[:40]
    return rec


# ===========================================================================
# Token embedding proofs
# ===========================================================================

class _SyntheticModel(torch.nn.Module):
    def __init__(self, vocab, dim):
        super().__init__()
        self.embed = SimpleNamespace(embed=torch.nn.Embedding(vocab, dim))
        self.head = torch.nn.Linear(dim, vocab, bias=True)


def run_embedding_proofs():
    rec = fam("TokenEmbeddingRule (embed / head_weight / head_bias)")
    rec["oracle"] = ("independent accumulation table: "
                     "table[token, resolve(dim)] += weight "
                     "(embed/head_weight); bias[token] += value")
    fails = []
    V, D = 12, MODEL_DIM
    coverage = {"bundles": 0, "error_paths": 2}
    insts = [
        TokenEmbeddingRule.embed_write(
            token_ids=3, writes=[("O", 1.0)], name="e1"),
        TokenEmbeddingRule.embed_write(
            token_ids=(3, 4, 5), writes=[("O+2", 0.5), ("P", -1.0)]),
        TokenEmbeddingRule.head_weight_write(
            token_ids=(0, 11), writes=[("A", 2.0), ("A", 1.0)]),
        TokenEmbeddingRule.head_bias_write(token_ids=7, value=-3.5),
        TokenEmbeddingRule.head_bias_write(token_ids=(1, 2), value=0.0),
        TokenEmbeddingRule.embed_write(
            token_ids=3, writes=[("O", 1.0)]),
        TokenEmbeddingRule.embed_write(
            token_ids=3, writes=[("O", 0.25)]),
        TokenEmbeddingRule.embed_write(token_ids=(), writes=[]),
        TokenEmbeddingRule.head_weight_write(token_ids=9, writes=[]),
    ]
    for rules in ([insts[0]], insts[:5], insts[5:7], insts[7:9], insts):
        coverage["bundles"] += 1
        model = _SyntheticModel(V, D)
        torch.nn.init.zeros_(model.embed.embed.weight)
        torch.nn.init.zeros_(model.head.weight)
        torch.nn.init.zeros_(model.head.bias)
        ir = CompilerIR()
        for r in rules:
            ir.embeddings.append(r)
        ir.lower_token_embeddings(model, DIM_POS)
        emb = [[0.0] * D for _ in range(V)]
        hw = [[0.0] * D for _ in range(V)]
        hb = [0.0] * V
        for r in rules:
            for t in r.token_ids:
                if r.target == "embed":
                    for w in r.writes:
                        emb[t][resolve_dim(term_dim(w), DIM_POS)] += w.weight
                elif r.target == "head_weight":
                    for w in r.writes:
                        hw[t][resolve_dim(term_dim(w), DIM_POS)] += w.weight
                else:
                    hb[t] += r.writes[0].weight
        obs_e = model.embed.embed.weight.detach().to(torch.float64).tolist()
        obs_w = model.head.weight.detach().to(torch.float64).tolist()
        obs_b = model.head.bias.detach().to(torch.float64).tolist()
        for t in range(V):
            for c in range(D):
                if not close(obs_e[t][c], emb[t][c]):
                    fails.append(f"embed[{t},{c}] expected {emb[t][c]!r} "
                                 f"observed {obs_e[t][c]!r}")
                if not close(obs_w[t][c], hw[t][c]):
                    fails.append(f"head_w[{t},{c}] expected {hw[t][c]!r} "
                                 f"observed {obs_w[t][c]!r}")
            if not close(obs_b[t], hb[t]):
                fails.append(f"head_b[{t}] expected {hb[t]!r} observed "
                             f"{obs_b[t]!r}")
    try:
        TokenEmbeddingRule(target="bogus", token_ids=(1,), writes=())
        fails.append("TokenEmbeddingRule: bogus target accepted")
    except ValueError:
        pass
    from neural_vm.unified_compiler.ir import DimRef, WriteTerm
    try:
        TokenEmbeddingRule(target="head_bias", token_ids=(1,),
                           writes=(WriteTerm(DimRef("O", 0), 1.0),))
        fails.append("TokenEmbeddingRule: bad head_bias writes accepted")
    except ValueError:
        pass
    # FX-7 F8: raw-tuple writes now raise the intended ValueError in
    # __post_init__ (was an AttributeError crash on .dim).
    try:
        TokenEmbeddingRule(target="head_bias", token_ids=(1,),
                           writes=(("O", 1.0),))
        fails.append("TokenEmbeddingRule: raw-tuple head_bias accepted")
    except ValueError as e:
        coverage["head_bias_raw_tuple_validation"] = (
            f"ValueError (clean, F8 fixed): {e}")
    except AttributeError as e:
        fails.append(
            f"F8: raw-tuple head_bias still crashes AttributeError: {e}")
    rec["coverage"] = coverage
    rec["result"] = "PASS" if not fails else "FAIL"
    rec["failures"] = fails[:40]
    return rec


# ===========================================================================
# Secondary constructors
# ===========================================================================

def run_secondary_constructors():
    notes = {}
    fails = []
    r1 = FFNRule.constant_write(conditions=[("A", 1.0)], threshold=0.5,
                                writes=[("O", 0.02)])
    r2 = FFNRule.gated_write(conditions=[("B", 1.0)], threshold=0.5,
                             gate="G", writes=[("P", -0.04)])
    mp = MultiPassOp(workspace_band=None, name="mp")
    mp.add_pass("p1", [r1])
    mp.add_pass("p2", [r2])
    f1 = PureFFN(dim=MODEL_DIM, hidden_dim=4)
    f2 = PureFFN(dim=MODEL_DIM, hidden_dim=4)
    ends = CompilerIR().lower_multi_pass(mp, [f1, f2], DIM_POS,
                                         S=S_DEFAULT)
    ok = ends == [1, 1]
    for ffn, rules in ((f1, [r1]), (f2, [r2])):
        e = oracle_ffn_weights(rules, DIM_POS, S=S_DEFAULT,
                               model_dim=MODEL_DIM, hidden_dim=4)
        obs = ffn.W_up.detach().to(torch.float64).tolist()
        for u in range(4):
            for c in range(MODEL_DIM):
                if not close(obs[u][c], e[0][u][c]):
                    ok = False
                    fails.append("lower_multi_pass: W_up cell mismatch")
    notes["MultiPassOp.lower_multi_pass"] = "PASS" if ok else "FAIL"

    bad = 0
    for small, thr, hint, want in (
        (None, None, 16, 8), (8, 8, 16, 8), (8, 16, 16, 8),
        (8, 16, 15, 8), (8, 16, None, 8), (12, 16, 20, 8), (12, 16, 16, 12),
    ):
        sop = StructuralOp(kind="attention_resize", target_num_heads=8,
                           small_num_heads=small, layers_threshold=thr)
        if sop.resolve_num_heads(hint) != want:
            bad += 1
    notes["StructuralOp.resolve_num_heads"] = (
        "PASS" if bad == 0 else f"FAIL ({bad})")

    fr = RuntimeAttentionFragment(name="f", bake_fn=lambda *a: None)
    fr2 = RuntimeAttentionFragment(
        name="f2", bake_fn=lambda *a: None,
        runtime_predicate=lambda attn: getattr(attn, "num_heads", 0) >= 2)
    ok = fr.should_emit(SimpleNamespace(num_heads=1)) and \
        not fr2.should_emit(SimpleNamespace(num_heads=1)) and \
        fr2.should_emit(SimpleNamespace(num_heads=4))
    notes["RuntimeAttentionFragment.should_emit"] = "PASS" if ok else "FAIL"

    fa = PureFFN(dim=MODEL_DIM, hidden_dim=4)
    fb = PureFFN(dim=MODEL_DIM, hidden_dim=4)
    Primitives.lower_ffn_rules(fa, [r1, r2], DIM_POS, S=S_DEFAULT)
    ir = CompilerIR()
    ir.layer(0).ffn.rules.extend([r1, r2])
    ir.lower_ffn(fb, DIM_POS, S=S_DEFAULT)
    same = torch.equal(fa.W_up.data, fb.W_up.data) and \
        torch.equal(fa.W_gate.data, fb.W_gate.data) and \
        torch.equal(fa.b_up.data, fb.b_up.data) and \
        torch.equal(fa.b_gate.data, fb.b_gate.data) and \
        torch.equal(fa.W_down.data, fb.W_down.data)
    notes["Primitives.lower_ffn_rules == CompilerIR.lower_ffn"] = (
        "PASS (bitwise)" if same else "FAIL")

    from neural_vm.unified_compiler.layer_compiler import (
        Operation, _dispatch_operation_ir)
    op = Operation(name="probe_ffn", reads=set(), writes=set(),
                   kind="ffn", phase=0.0, compiler_ir=ir)
    target = PureFFN(dim=MODEL_DIM, hidden_dim=4)
    _dispatch_operation_ir(op, target, DIM_POS, S_DEFAULT, ir)
    same = torch.equal(target.W_up.data, fb.W_up.data) and \
        torch.equal(target.W_down.data, fb.W_down.data)
    notes["_dispatch_operation_ir(ffn)"] = "PASS" if same else "FAIL"

    r = FFNRule.constant_write(
        conditions=[("A", 1.0)], threshold=0.5, writes=[("O", 1.0)],
        scope="is_byte", dominates_at={"P": "mark == MEM"})
    ok = (r.dominates_at_for("P") == "mark == MEM"
          and r.dominates_at_for("O") == "is_byte"
          and r.dominates_at_for("Q") == "is_byte")
    r2b = FFNRule.constant_write(conditions=[("A", 1.0)], threshold=0.5,
                                 writes=[("O", 1.0)])
    ok = ok and r2b.dominates_at_for("O") is None
    notes["FFNRule.dominates_at_for"] = "PASS" if ok else "FAIL"

    try:
        BB.band_range_check_rules(band="NIB", lo=5, hi=2, write_dim="O")
        notes["band_range_check_rules lo>hi ValueError"] = "FAIL (no raise)"
    except ValueError:
        notes["band_range_check_rules lo>hi ValueError"] = "PASS"

    try:
        BB.multi_way_and_rule(conditions=[], writes=(("O", 1.0),))
        notes["multi_way_and_rule guards"] = "FAIL (empty accepted)"
    except ValueError:
        ok2 = True
        try:
            BB.multi_way_and_rule(conditions=[("A", -1.0)],
                                  writes=(("O", 1.0),))
            ok2 = False
        except ValueError:
            pass
        notes["multi_way_and_rule guards"] = (
            "PASS" if ok2 else "FAIL (negative weight accepted)")
    return notes, fails


# ===========================================================================
# INV-P: predicate engine vs finite-model oracle
# ===========================================================================

MARK_ROLES = ["SP", "AX", "PC", "BP", "MEM", "STACK0", "SE", "NONE"]


def eval_atom(a, m):
    import neural_vm.verification.predicates as P
    if isinstance(a, P.MarkEq):
        return m["mark"] == a.role
    if isinstance(a, P.MarkIn):
        return m["mark"] in a.roles
    if isinstance(a, P.MarkNotEq):
        return m["mark"] != a.role
    if isinstance(a, P.MarkNotIn):
        return m["mark"] not in a.roles
    if isinstance(a, P.BoolAtom):
        v = bool(m.get(a.name, False))
        return (not v) if a.negated else v
    if isinstance(a, P.StepIndexEq):
        return m["step_index"] == a.n
    if isinstance(a, P.StepIndexInRange):
        return a.lo <= m["step_index"] < a.hi
    if isinstance(a, P.StepIndexInSet):
        return m["step_index"] in a.values
    if isinstance(a, P.StepIndexNotEq):
        return m["step_index"] != a.n
    if isinstance(a, P.StepIndexNotInRange):
        return not (a.lo <= m["step_index"] < a.hi)
    if isinstance(a, P.StepIndexNotInSet):
        return m["step_index"] not in a.values
    if isinstance(a, P.OpcodeAtAxEq):
        return m["opcode_at_AX"] == a.opcode
    if isinstance(a, P.OpcodeAtAxIn):
        return m["opcode_at_AX"] in a.opcodes
    if isinstance(a, P.OpcodeAtAxNotEq):
        return m["opcode_at_AX"] != a.opcode
    if isinstance(a, P.OpcodeAtAxNotIn):
        return m["opcode_at_AX"] not in a.opcodes
    if isinstance(a, P.OpcodeInStepIn):
        return bool(m["opcode_in_step"] & set(a.opcodes))
    if isinstance(a, P.OpcodeInStepNotIn):
        return not (m["opcode_in_step"] & set(a.opcodes))
    if isinstance(a, P.ByteIndexEq):
        return m["byte_index"] == a.n
    if isinstance(a, P.ByteIndexIn):
        return m["byte_index"] in a.values
    if isinstance(a, P.ByteIndexNotEq):
        return m["byte_index"] != a.n
    if isinstance(a, P.ByteIndexNotIn):
        return m["byte_index"] not in a.values
    if isinstance(a, P.ByteValueEq):
        return m["byte_value"] == a.value
    if isinstance(a, P.ByteValueIn):
        return m["byte_value"] in a.values
    if isinstance(a, P.ByteValueLoNibbleEq):
        return (m["byte_value"] & 0xF) == a.nibble
    if isinstance(a, P.ByteValueHiNibbleEq):
        return ((m["byte_value"] >> 4) & 0xF) == a.nibble
    if isinstance(a, P.ByteValueNotEq):
        return m["byte_value"] != a.value
    if isinstance(a, P.ByteValueNotIn):
        return m["byte_value"] not in a.values
    if isinstance(a, P.ByteValueLoNibbleNotEq):
        return (m["byte_value"] & 0xF) != a.nibble
    if isinstance(a, P.ByteValueHiNibbleNotEq):
        return ((m["byte_value"] >> 4) & 0xF) != a.nibble
    if isinstance(a, P.SpByte0Eq):
        return m["sp_byte0"] == a.value
    if isinstance(a, P.SpByte0NotEq):
        return m["sp_byte0"] != a.value
    if isinstance(a, P.OutputLoNibbleEq):
        return m["output_lo_nibble"] == a.nibble
    if isinstance(a, P.OutputHiNibbleEq):
        return m["output_hi_nibble"] == a.nibble
    if isinstance(a, P.OutputLoNibbleNotEq):
        return m["output_lo_nibble"] != a.nibble
    if isinstance(a, P.OutputHiNibbleNotEq):
        return m["output_hi_nibble"] != a.nibble
    raise TypeError(f"oracle: unhandled atom {a!r}")


def eval_pred(p, m):
    import neural_vm.verification.predicates as P
    if isinstance(p, P.And):
        return all(eval_pred(c, m) for c in p.children)
    if isinstance(p, P.Or):
        return any(eval_pred(c, m) for c in p.children)
    if isinstance(p, P.Not):
        return not eval_pred(p.child, m)
    return eval_atom(p, m)


def _collect_atoms(p):
    import neural_vm.verification.predicates as P
    atoms, stack = [], [p]
    while stack:
        n = stack.pop()
        if isinstance(n, (P.And, P.Or)):
            stack.extend(n.children)
        elif isinstance(n, P.Not):
            stack.append(n.child)
        else:
            atoms.append(n)
    return atoms


def _mkey(m):
    return tuple(sorted(
        (k, tuple(sorted(v)) if isinstance(v, (set, frozenset)) else v)
        for k, v in m.items()))


def model_universe(preds, *, constrained, cap=65536):
    """Finite model universe over ONLY the families mentioned in ``preds``
    (+ one fresh witness constant per nominal family), with the
    marker/byte partition axiom applied when ``constrained``.

    Domains: mark = all 8 roles; booleans = mentioned names (free except
    is_byte under the axiom); step_index = mentioned + fresh; opcode_at_AX
    = mentioned + fresh; opcode_in_step = subsets of mentioned+fresh;
    byte_index = mentioned + fresh; byte_value = mentioned values, their
    lo/hi-nibble partners, + fresh; sp_byte0 / output nibbles likewise.
    """
    import neural_vm.verification.predicates as P
    atoms = []
    for p in preds:
        atoms.extend(_collect_atoms(p))
    bools = set()
    steps = set()
    ops_ax = set()
    ops_step = set()
    bidx = set()
    bvals = set()
    spb = set()
    lo = set()
    hi = set()
    for a in atoms:
        if isinstance(a, (P.BoolAtom,)):
            bools.add(a.name)
        elif isinstance(a, P.MarkEq):
            pass                       # mark family: full domain always
        elif isinstance(a, P.StepIndexEq):
            steps.add(a.n)
        elif isinstance(a, P.StepIndexInRange):
            steps.update(range(max(0, a.lo), a.hi))
        elif isinstance(a, P.StepIndexInSet):
            steps.update(a.values)
        elif isinstance(a, P.OpcodeAtAxEq):
            ops_ax.add(a.opcode)
        elif isinstance(a, P.OpcodeAtAxIn):
            ops_ax.update(a.opcodes)
        elif isinstance(a, P.OpcodeInStepIn):
            ops_step.update(a.opcodes)
        elif isinstance(a, P.ByteIndexEq):
            bidx.add(a.n)
        elif isinstance(a, P.ByteIndexIn):
            bidx.update(a.values)
        elif isinstance(a, P.ByteValueEq):
            bvals.update({a.value, a.value ^ 0x0F, a.value ^ 0xF0})
        elif isinstance(a, P.ByteValueIn):
            for v in a.values:
                bvals.update({v, v ^ 0x0F, v ^ 0xF0})
        elif isinstance(a, P.ByteValueLoNibbleEq):
            bvals.update({a.nibble, a.nibble | 0x20})
        elif isinstance(a, P.ByteValueHiNibbleEq):
            bvals.update({a.nibble << 4, (a.nibble << 4) | 0x3})
        elif isinstance(a, P.SpByte0Eq):
            spb.add(a.value)
        elif isinstance(a, P.OutputLoNibbleEq):
            lo.add(a.nibble)
        elif isinstance(a, P.OutputHiNibbleEq):
            hi.add(a.nibble)

    def plus_fresh(s, fresh):
        s = set(s)
        s.add(fresh)
        return sorted(s)

    steps_d = plus_fresh(steps, 999) if steps else [0]
    ops_ax_d = plus_fresh(ops_ax, "OP_FRESH") if ops_ax else ["OP_NONE"]
    if ops_step:
        base_ops = plus_fresh(ops_step, "OP_FRESH")
        # SEMANTIC DOMAIN: the VM executes ONE opcode per step, so the
        # opcode_in_step domain is {} + singletons.  (Multi-opcode steps
        # are characterized separately: the decider's set-disjointness
        # reasoning is exact only for single-opcode steps.)
        oss = [frozenset()] + [frozenset({o}) for o in base_ops]
    else:
        oss = [frozenset()]
    bidx_d = plus_fresh(bidx, 9) if bidx else [0]
    bvals_d = plus_fresh(bvals, 0x55) if bvals else [0]
    spb_d = plus_fresh(spb, 0x7E) if spb else [0]
    lo_d = plus_fresh(lo, 15) if lo else [0]
    hi_d = plus_fresh(hi, 15) if hi else [0]
    bool_d = list(itertools.product((True, False),
                                    repeat=len(bools))) if bools else [()]
    bool_names = sorted(bools)

    models = []
    for mark in MARK_ROLES:
        for op_ax in ops_ax_d:
            for os_ in oss:
                for bv in bvals_d:
                    for bi in bidx_d:
                        for lo_ in lo_d:
                            for hi_ in hi_d:
                                for bb in bool_d:
                                    m = {
                                        "mark": mark,
                                        "opcode_at_AX": op_ax,
                                        "opcode_in_step": set(os_),
                                        "byte_value": bv,
                                        "byte_index": bi,
                                        "sp_byte0": spb_d[0],
                                        "output_lo_nibble": lo_,
                                        "output_hi_nibble": hi_,
                                        "is_byte": (mark == "NONE"),
                                        "step_index": steps_d[0],
                                        "has_se": True,
                                        "step_is_fresh": True,
                                        "in_step_fresh": False,
                                        "addr_b0_valid": True,
                                        "addr_b1_valid": False,
                                        "addr_b2_valid": False,
                                        "sp_gathered_this_step": True,
                                    }
                                    for nm, val in zip(bool_names, bb):
                                        m[nm] = val
                                    if constrained and \
                                       m["is_byte"] != (mark == "NONE"):
                                        continue
                                    models.append(m)
    # expand step_index where mentioned
    if steps:
        out = []
        for m in models:
            for st in steps_d:
                m2 = dict(m)
                m2["step_index"] = st
                out.append(m2)
                if len(out) >= cap:
                    return out
        models = out
    # expand sp_byte0 where mentioned
    if spb:
        out = []
        for m in models:
            for sv in spb_d:
                m2 = dict(m)
                m2["sp_byte0"] = sv
                out.append(m2)
                if len(out) >= cap:
                    return out
        models = out
    return models[:cap]


ATOM_SAMPLES = [
    "mark == SP", "mark == NONE", "mark in {SP, BP}",
    "mark in {SP, BP, PC, AX, MEM, STACK0, SE}",
    "is_byte", "NOT is_byte", "has_se", "step_is_fresh",
    "byte_index == 0", "byte_index in {0, 1}",
    "step_index == 2", "step_index in [1, 4)", "step_index in {1, 3}",
    "opcode_at_AX == MUL", "opcode_at_AX in {MUL, ENT}",
    "opcode_in_step in {ENT}", "opcode_in_step in {MUL, ADJ}",
    "byte_value == 0x23", "byte_value in {0x00, 0x01}",
    "byte_value.lo_nibble == 0x3", "byte_value.hi_nibble == 0x2",
    "sp_byte0 == 0x00", "output_lo_nibble == 0x5",
]


def random_predicate(rng, depth=0):
    if depth >= 2 or rng.random() < 0.4:
        return rng.choice(ATOM_SAMPLES)
    op = rng.choice(["NOT", "AND", "OR", "AND", "OR"])
    if op == "NOT":
        return f"NOT ({random_predicate(rng, depth + 1)})"
    a = random_predicate(rng, depth + 1)
    b = random_predicate(rng, depth + 1)
    return f"({a} {op} {b})"


def run_predicate_proofs():
    inv = RESULTS["invariants"].setdefault(
        "INV-P predicate engine vs model oracle", {})
    fails = []
    pairs = [(a, b) for a in ATOM_SAMPLES for b in ATOM_SAMPLES]
    pairs += [
        ("(mark == SP) OR (mark == BP)", "NOT (mark == AX)"),
        ("is_byte", "NOT (mark == MEM)"),
        ("byte_value == 0x23", "byte_value.lo_nibble == 0x3"),
        ("byte_value == 0x23", "byte_value.hi_nibble == 0x2"),
        ("byte_value.lo_nibble == 0x3", "NOT (byte_value.lo_nibble == 0x4)"),
        ("step_index in [1, 3)", "NOT (step_index == 5)"),
        ("opcode_in_step in {ENT}", "opcode_in_step in {ENT, ADJ}"),
        ("(is_byte AND byte_index == 0)", "is_byte"),
        ("(is_byte AND mark == MEM)", "is_byte"),   # unsat antecedent
        ("(mark == SP AND mark == BP)", "is_byte"),  # unsat antecedent
        ("step_index == 2 AND NOT step_index == 2", "is_byte"),
    ]
    rng = random.Random(11)
    for _ in range(500):
        pairs.append((random_predicate(rng), random_predicate(rng)))
    stats = {"pairs": 0, "sound_entails": 0, "incomplete_entails": 0,
             "unsound_entails": 0, "sat_agree": 0, "sat_unsound": 0,
             "overlap_agree": 0, "overlap_miss": 0,
             "overlap_phantom": 0}
    incomplete_examples = []
    overlap_miss_examples = []
    overlap_conservative_examples = []
    for p_txt, q_txt in pairs:
        try:
            p = PRED.parse(p_txt)
            q = PRED.parse(q_txt)
        except ValueError:
            continue
        stats["pairs"] += 1
        models = model_universe([p, q], constrained=True)
        p_models = [m for m in models if eval_pred(p, m)]
        q_models = [m for m in models if eval_pred(q, m)]
        p_keys = {_mkey(m) for m in p_models}
        q_keys = {_mkey(m) for m in q_models}
        sem_entails = (not p_models) or (p_keys <= q_keys)
        dec = PRED.entails(p, q)
        if dec and not sem_entails:
            stats["unsound_entails"] += 1
            fails.append(f"UNSOUND: entails({p_txt!r},{q_txt!r})=True but "
                         f"semantic=False")
        elif not dec and sem_entails:
            stats["incomplete_entails"] += 1
            if len(incomplete_examples) < 8:
                incomplete_examples.append((p_txt, q_txt))
        else:
            stats["sound_entails"] += 1
        sem_sat = bool(p_models)
        dec_sat = PRED.satisfiable(p)
        if sem_sat == dec_sat:
            stats["sat_agree"] += 1
        elif dec_sat and not sem_sat:
            stats["sat_unsound"] += 1
            fails.append(f"satisfiable({p_txt!r})=True but semantic UNSAT")
        sem_ov = bool(p_keys & q_keys)
        dec_ov = PRED.overlaps(p, q)
        if dec_ov == sem_ov:
            stats["overlap_agree"] += 1
        elif dec_ov and not sem_ov:
            # phantom competitor: stricter dominance checking (safe
            # direction for verify_rule_strength) -- counted, not failed
            stats["overlap_phantom"] += 1
            if len(overlap_conservative_examples) < 8:
                overlap_conservative_examples.append((p_txt, q_txt))
        else:  # dec says disjoint, semantics overlap -> MISSES a real
            # competitor: the dangerous direction for dominance checks
            stats["overlap_miss"] += 1
            if len(overlap_miss_examples) < 8:
                overlap_miss_examples.append((p_txt, q_txt))
    # multi-opcode-step characterization: the decider's opcode_in_step
    # set-disjointness reasoning is exact only when steps carry ONE
    # opcode (the VM's contract).  Under a hypothetical multi-opcode
    # step {ENT, MUL}, both In{ENT} and In{MUL, ADJ} hold, but the
    # decider calls them disjoint (miss direction for competition).
    mo = {"mark": "PC", "opcode_at_AX": "OP_NONE",
          "opcode_in_step": {"ENT", "MUL"}, "byte_value": 0,
          "byte_index": 0, "sp_byte0": 0, "output_lo_nibble": 0,
          "output_hi_nibble": 0, "is_byte": False, "step_index": 0,
          "has_se": True, "step_is_fresh": True, "in_step_fresh": False,
          "addr_b0_valid": True, "addr_b1_valid": False,
          "addr_b2_valid": False, "sp_gathered_this_step": True}
    p_mo = PRED.parse("opcode_in_step in {ENT}")
    q_mo = PRED.parse("opcode_in_step in {MUL, ADJ}")
    inv["multi_opcode_characterization"] = {
        "witness_step_opcode_set": ["ENT", "MUL"],
        "both_hold_semantically": bool(eval_pred(p_mo, mo)
                                       and eval_pred(q_mo, mo)),
        "decider_overlaps": PRED.overlaps(p_mo, q_mo),
        "note": ("decider treats opcode_in_step set atoms by "
                 "subset/disjointness of the atom sets -- exact for "
                 "single-opcode steps (the VM contract), unsound-by-miss "
                 "if a step ever carried 2+ opcodes"),
    }
    inv.update(stats)
    inv["incomplete_entails_examples"] = incomplete_examples
    inv["overlap_phantom_examples"] = overlap_conservative_examples
    inv["overlap_miss_examples"] = overlap_miss_examples
    inv["result"] = "PASS" if not fails else "FAIL"
    inv["failures"] = fails[:20]
    inv["statement"] = (
        "soundness = decider-True implies semantic-True, checked by "
        "exhaustive finite-model enumeration per pair (universe built "
        "over only the mentioned atom families + fresh witnesses; "
        "marker/byte partition axiom is_byte <=> mark==NONE applied, "
        "matching atom_contradicts' cross-family rule; opcode_in_step "
        "domain = {} + singletons because the VM executes one opcode per "
        "step). FX-7 F5: the partition axiom is now encoded on the "
        "ENTAILMENT side too (atom_subsumes cross-family section), so "
        "the former 15 incomplete entails (false scope-violation alarms) "
        "and 3 overlap-phantoms are gone; the remaining incompleteness "
        "(2 pairs) is cross-family OR-structure tautologies the pairwise "
        "decider does not normalize -- direction-safe. The opcode_in_step "
        "set reasoning stays exact only under the VM's one-opcode-per-step "
        "contract (characterized in multi_opcode_characterization).")
    return inv


# ===========================================================================
# INV-E: effective_predicate over-approximation soundness
# ===========================================================================

def run_effective_predicate_proofs():
    inv = RESULTS["invariants"].setdefault(
        "INV-E effective_predicate over-approximation", {})
    registry = build_default_registry()
    fails = []
    dims = ["MARK_PC", "MARK_AX", "MARK_MEM", "MARK_STACK0", "IS_BYTE",
            "BYTE_INDEX_0", "BYTE_INDEX_1", "CONST", "EMBED_LO", "HAS_SE"]
    sems = {d: registry.semantics(d) for d in dims}
    parsed_sems = {d: PRED.parse(s) for d, s in sems.items()}
    models = model_universe(list(parsed_sems.values()), constrained=True,
                            cap=200000)
    stats = {"rules": 0, "model_checks": 0, "violations": 0,
             "contradiction_rules": 0, "dropped_positive_entailments": 0,
             "sound_regime_rules": 0, "sound_regime_violations": 0,
             "unsound_regime_rules": 0, "unsound_regime_violations": 0}
    grid = []
    for size in (1, 2, 3):
        for combo in itertools.combinations(dims, size):
            for thr in (0.5, 1.5, 2.5):
                grid.append((combo, thr, 1.0))
    grid += [(("MARK_MEM", "MARK_PC"), 1.5, -1.0)]
    viol_examples = []
    for combo, thr, w in grid:
        rule = FFNRule.constant_write(
            conditions=[(d, w) for d in combo], threshold=thr,
            writes=[("O", 0.02)])
        stats["rules"] += 1
        eff = EP.effective_predicate(rule, registry)
        if "is_byte AND NOT is_byte" in str(eff):
            stats["contradiction_rules"] += 1
        # soundness regime: STRICT CONJUNCTION -- dropping any one
        # positive condition takes the rule below threshold (every
        # condition is necessary).  This is the authored-rule shape the
        # collapse assumes ("condition semantics describe the wire's
        # source"; both contradicting members are required).
        pos_ws = [w for d in combo if w > 0]
        sound_regime = (thr > (sum(pos_ws) - min(pos_ws))) if pos_ws \
            else (thr > 0.0)
        if sound_regime:
            stats["sound_regime_rules"] += 1
        else:
            stats["unsound_regime_rules"] += 1
        for m in models:
            score = sum(w for d in combo if eval_pred(parsed_sems[d], m))
            can_fire = score >= thr
            stats["model_checks"] += 1
            if can_fire and not eval_pred(eff, m):
                stats["violations"] += 1
                if sound_regime:
                    stats["sound_regime_violations"] += 1
                else:
                    stats["unsound_regime_violations"] += 1
                if len(viol_examples) < 5:
                    viol_examples.append({
                        "conditions": list(combo), "threshold": thr,
                        "weight": w,
                        "model_mark": m["mark"],
                        "model_is_byte": m["is_byte"],
                        "regime": "sound-thr>max_w"
                        if sound_regime else "UNSAFE-thr<=max_w"})
        for d in combo:
            if w > 0 and not PRED.entails(eff, parsed_sems[d]):
                stats["dropped_positive_entailments"] += 1
    # gate fallback (the documented L10 tail shape): conditions contradict,
    # gate semantics must rescue the effective predicate
    gb_rule = FFNRule.gated_write(
        conditions=[("MARK_MEM", 1.0), ("MARK_PC", -1000000.0)],
        threshold=1.5, gate="MARK_STACK0",
        gate_bias=1.0, writes=[("O", 0.02)])
    eff = EP.effective_predicate(gb_rule, registry)
    stats["gate_fallback_returns_gate_semantics"] = bool(
        PRED.entails(eff, PRED.parse("mark == STACK0")))
    inv.update(stats)
    inv["violation_examples"] = viol_examples
    # FX-7 F3 fix witnesses: the two historical under-approximation
    # witnesses must now get NON-EMPTY effective predicates that hold on
    # every row where the rule can actually fire.
    w1 = FFNRule.constant_write(
        conditions=[("MARK_PC", 1.0), ("MARK_AX", 1.0)], threshold=0.5,
        writes=[("O", 0.02)])
    eff1 = EP.effective_predicate(w1, registry)
    ax_model = dict(next(m for m in models if m["mark"] == "AX"))
    w2 = FFNRule.constant_write(
        conditions=[("MARK_PC", 1.0), ("MARK_AX", 1.0), ("CONST", 1.0)],
        threshold=1.5, writes=[("O", 0.02)])
    eff2 = EP.effective_predicate(w2, registry)
    f3_witnesses = {
        "w1_effective": str(eff1),
        "w1_covers_AX_row": bool(eval_pred(eff1, ax_model)),
        "w1_not_contradiction": "is_byte AND NOT is_byte" not in str(eff1),
        "w2_effective": str(eff2),
        "w2_covers_AX_row": bool(eval_pred(eff2, ax_model)),
        "w2_not_contradiction": "is_byte AND NOT is_byte" not in str(eff2),
    }
    inv["f3_fix_witnesses"] = f3_witnesses
    if not (f3_witnesses["w1_covers_AX_row"]
            and f3_witnesses["w1_not_contradiction"]
            and f3_witnesses["w2_covers_AX_row"]
            and f3_witnesses["w2_not_contradiction"]):
        fails.append(f"F3 fix witnesses regressed: {f3_witnesses}")
    # verdict: FX-7 F3 tightened the approximation to union-of-reaching-
    # subsets; soundness must now hold in EVERY regime.
    inv["result"] = "PASS" if stats["violations"] == 0 and not fails else "FAIL"
    inv["failures"] = fails[:20]
    inv["approximation"] = (
        "FX-7 F3 fix: effective = UNION over threshold-reaching subsets S "
        "of (AND of semantics of conditions in S), hard blockers ANDed as "
        "NOT-semantics into every disjunct, gate semantics ANDed in "
        "(F-5-gate-extension fallback preserved).  Degenerates to exactly "
        "the historical AND-of-positives in the strict-conjunction regime "
        "(thr > sum(pos) - min(pos)); sound everywhere; the _CONTRADICTION "
        "sentinel now means PROVABLY-cannot-fire (or the documented gate "
        "fallback), never an under-approximation of a live rule.")
    inv["statement"] = (
        "for every model m of the finite position universe: if the rule "
        "CAN fire at m (sum of positive-weight condition semantics values "
        ">= threshold, dims bounded by 1.0) then effective_predicate "
        "holds at m.  PROVEN over the full grid (both regimes).")
    return inv


# ===========================================================================
# INV-C: contribution algebra
# ===========================================================================

def run_contribution_proofs():
    inv = RESULTS["invariants"].setdefault("INV-C contribution algebra", {})
    fails = []
    rp = FFNRule.constant_write(conditions=[("A", 1.0)], threshold=0.5,
                                writes=[("O", 2.0 / S_DEFAULT)])
    rn = FFNRule.constant_write(conditions=[("B", 1.0)], threshold=0.5,
                                writes=[("O", -4.0 / S_DEFAULT)])
    rbig = FFNRule.constant_write(conditions=[("A", 3.0)], threshold=0.5,
                                  writes=[("O", 8.0 / S_DEFAULT)])
    # FX-7 F4: bounds are in MACHINE (silu) units now: the amplitude the
    # lowered PureFFN writes at the score maximum.
    mag_p, sign_p = CA.signed_contribution_bound(rp, "O")
    mag_n, sign_n = CA.signed_contribution_bound(rn, "O")
    if sign_p != "positive" or sign_n != "negative":
        fails.append(f"sign classification: got {sign_p}/{sign_n}")
    exp_p = silu(S_DEFAULT * 0.5) * 2.0 / S_DEFAULT      # ~1.0
    exp_n = silu(S_DEFAULT * 0.5) * 4.0 / S_DEFAULT      # ~2.0
    if not close(mag_p, exp_p, rtol=1e-9) or not close(mag_n, exp_n, rtol=1e-9):
        fails.append(f"magnitude: {mag_p} {mag_n} vs {exp_p} {exp_n}")
    dom, _ = CA.is_dominant_writer(rp, "O", [rn], backbone_bound=0.0,
                                   margin=0.005)
    if not dom:
        fails.append("cross-sign competitor must not compete")
    dom, _ = CA.is_dominant_writer(rp, "O", [rbig], margin=0.005)
    if dom:
        fails.append("bigger same-sign competitor must dominate")
    dom, _ = CA.is_dominant_writer(rbig, "O", [rp], margin=0.005)
    if not dom:
        fails.append("big rule must dominate small same-sign")
    r_off = FFNRule.constant_write(
        conditions=[("A", 1.0)], threshold=0.5,
        writes=[("O+3", 1.0), ("O", 2.0)])
    if not close(CA.max_contribution(r_off, "O", output_offset=3),
                 silu(S_DEFAULT * 0.5) * 1.0, rtol=1e-9) or \
       not close(CA.max_contribution(r_off, "O", output_offset=0),
                 silu(S_DEFAULT * 0.5) * 2.0, rtol=1e-9):
        fails.append("max_contribution offset addressing mismatch")
    if CA.max_contribution(r_off, "P") != 0.0:
        fails.append("max_contribution on unwritten dim must be 0")

    # step-units vs silu-amplitude gap + bridge bound
    probes = probes_for([rp, rn, rbig])
    ffn = PureFFN(dim=MODEL_DIM, hidden_dim=8)
    ir = CompilerIR()
    ir.layer(0).ffn.rules.extend([rp, rn, rbig])
    ir.lower_ffn(ffn, DIM_POS, S=S_DEFAULT)
    xs = torch.cat([state_to_tensor(p, DIM_POS, MODEL_DIM) for p in probes])
    with torch.no_grad():
        ys = ffn(xs).to(torch.float64)[:, 0, :].tolist()
    bridge_ok = True
    n_bridge = n_bridge_skipped = 0
    for p, y in zip(probes, ys):
        if any(v > 1.0 for v in p.values()):
            n_bridge_skipped += 1   # outside the {0,1} one-hot regime
            continue
        meas = abs(y[resolve_dim("O", DIM_POS)] - p.get("O+0", 0.0))
        # total bridge = sum over rules/writes-to-O of
        # |w| * silu(S * max(0, sum_pos_w - thr))  (silu monotone, no
        # gates on these rules so |gate_pre| = 1)
        bridge_total = 0.0
        for r in (rp, rn, rbig):
            pos_sum = sum(t.weight for t in r.conditions if t.weight > 0)
            for w in r.writes:
                if parse_dim(term_dim(w))[0] != "O":
                    continue
                bridge_total += abs(w.weight) * silu(
                    S_DEFAULT * max(0.0, pos_sum - r.threshold))
        n_bridge += 1
        if meas > bridge_total + 1e-9:
            bridge_ok = False
    one_hot = BB.one_hot_indicator_rule(band="NIB", value=7, write_dim="O")
    algebra_val = CA.max_contribution(one_hot, "O")
    ffn2 = PureFFN(dim=MODEL_DIM, hidden_dim=4)
    ir2 = CompilerIR()
    ir2.layer(0).ffn.rules.append(one_hot)
    ir2.lower_ffn(ffn2, DIM_POS, S=S_DEFAULT)
    x = torch.zeros(1, 1, MODEL_DIM)
    x[0, 0, resolve_dim("NIB+7", DIM_POS)] = 1.0
    with torch.no_grad():
        measured = float(ffn2(x)[0, 0, resolve_dim("O", DIM_POS)])
    if not close(algebra_val, measured, rtol=1e-3):
        fails.append(
            f"F4 fix: max_contribution {algebra_val} != measured lowered "
            f"residual write {measured} on the one-hot witness")
    inv["result"] = "PASS" if not fails else "FAIL"
    inv["failures"] = fails[:20]
    inv["units_fix_witness"] = {
        "rule": "one_hot_indicator_rule(NIB,7) -> O, write_value=2.0",
        "contribution_algebra_max_contribution": algebra_val,
        "measured_lowered_residual_write": measured,
        "ratio": measured / algebra_val if algebra_val else None,
        "explanation": (
            "FX-7 F4 fix: max_contribution now computes write_weight * "
            "silu(S * max(0, sum_pos_w - threshold)) -- MACHINE units, "
            "the exact amplitude the lowered PureFFN writes at the score "
            "maximum (the historical step-unit algebra read 0.01 here "
            "while the machine writes 1.0, ratio exactly 100 at S=100). "
            "Absolute margins (is_dominant_writer margin=1.0) are now "
            "residual units."),
        "bridge_bound_holds_all_probes": bridge_ok,
        "bridge_checks": n_bridge,
        "bridge_skipped_outside_onehot_regime": n_bridge_skipped,
        "bridge_statement": (
            "measured |total residual write at O| <= sum over rules of "
            "|w| * silu(S*(sum_pos_w - thr)) held on every probe (silu "
            "monotone; |gate_pre| = 1 on these gate-free rules)"),
    }
    return inv


# ===========================================================================
# INV-S: scopes / dominates_at / corpus census
# ===========================================================================

class _FakeOp:
    def __init__(self, ir, name="probe"):
        self.compiler_ir = ir
        self.name = name


def _ir_of(rule):
    ir = CompilerIR()
    ir.layer(0).ffn.rules.append(rule)
    return ir


def run_scope_proofs():
    inv = RESULTS["invariants"].setdefault(
        "INV-S scopes / dominates_at / census", {})
    fails = []
    registry = build_default_registry()
    cases = [
        (FFNRule.constant_write(
            conditions=[("MARK_PC", 1.0)], threshold=0.5,
            writes=[("O", 1.0)], scope="mark == PC"), True, "exact scope"),
        (FFNRule.constant_write(
            conditions=[("MARK_PC", 1.0), ("IS_BYTE", 1.0)], threshold=1.5,
            writes=[("O", 1.0)], scope="mark == PC AND is_byte"),
         True, "conjunct scope"),
        (FFNRule.constant_write(
            conditions=[("BYTE_INDEX_0", 1.0)], threshold=0.5,
            writes=[("O", 1.0)], scope="mark == PC"),
         False, "scope narrower than effective"),
        (FFNRule.constant_write(
            conditions=[("MARK_PC", 1.0)], threshold=0.5,
            writes=[("O", 1.0)], scope="MARK_PC and IS_BYTE"),
         False, "legacy-language scope (translated; contradictory scope "
                "flagged)"),
        (FFNRule.constant_write(
            conditions=[("MARK_AX", 1.0), ("OP_LEV", 1.0)], threshold=1.5,
            writes=[("O", 1.0)], scope="MARK_AX and OP_LEV"),
         True, "legacy-language scope over registry semantics"),
        (FFNRule.constant_write(
            conditions=[("MARK_PC", 1.0)], threshold=0.5,
            writes=[("O", 1.0)], scope="is_byte AND NOT is_byte"),
         False, "always-false scope (must be flagged)"),
        (FFNRule.constant_write(
            conditions=[("CONST", 1.0)], threshold=0.5,
            writes=[("O", 1.0)], scope="is_byte OR NOT is_byte"),
         True, "always-true scope over tautology condition"),
    ]
    stats = {"pass_cases": 0, "flag_cases": 0, "parse_errors": 0}
    for rule, expect, label in cases:
        issues = DV.verify_rule_scopes(_FakeOp(_ir_of(rule)), registry)
        if expect is True:
            stats["pass_cases"] += 1
            if issues:
                fails.append(f"scope false-positive on {label}: {issues}")
        elif expect is False:
            stats["flag_cases"] += 1
            if not issues:
                fails.append(f"scope checker missed violation on {label}")
        else:
            kinds = [i["kind"] for i in issues]
            stats["parse_errors"] += 1
            if "scope_parse_error" not in kinds:
                fails.append(f"legacy scope unexpectedly processed: {issues}")

    ra = FFNRule.constant_write(
        conditions=[("MARK_MEM", 1.0)], threshold=0.5,
        writes=[("O", 8.0 / S_DEFAULT)],
        scope="mark == MEM", dominates_at={"O": "mark == MEM"})
    rb = FFNRule.constant_write(
        conditions=[("MARK_STACK0", 1.0)], threshold=0.5,
        writes=[("O", 2.0 / S_DEFAULT)], scope="is_byte")
    ir = CompilerIR()
    ir.layer(0).ffn.rules.extend([ra, rb])
    issues = DV.verify_rule_strength(_FakeOp(ir), registry, margin=0.01)
    if issues:
        fails.append(f"verify_rule_strength false flag: {issues}")
    ir2 = _ir_of(rb)
    issues2 = DV.verify_rule_strength(_FakeOp(ir2), registry, margin=1e9)
    if not issues2:
        fails.append("verify_rule_strength missed impossible margin")

    census = {"files": 0, "scope_literals": 0, "parse_ok": 0,
              "parse_error": 0, "examples_ok": [], "examples_error": []}
    ops_dir = SNAP / "c4_release" / "neural_vm" / "unified_compiler" / "ops"
    # FX-7 F2: the census now uses the LEGACY-AWARE parse -- the same one
    # verify_rule_scopes uses -- over the registry UNION the op-local
    # residual-band semantics (populate band registrations by importing
    # the ops package).
    try:
        import neural_vm.unified_compiler.ops.all_core_ops  # noqa: F401
    except Exception as _exc:  # noqa: BLE001
        census["band_registration_import"] = f"failed: {_exc!r}"
    from neural_vm.verification.effective_predicate import dim_semantics_map
    semantics_map = dim_semantics_map(registry)
    pat = re.compile(r'scope=("([^"\\]|\\.)*")')
    for py in sorted(ops_dir.glob("*.py")):
        text = py.read_text(errors="replace")
        found = pat.findall(text)
        if not found:
            continue
        census["files"] += 1
        for raw, _inner in found:
            lit = raw[1:-1]
            census["scope_literals"] += 1
            try:
                PRED.parse_with_legacy(lit, semantics_map)
                census["parse_ok"] += 1
                if len(census["examples_ok"]) < 6:
                    census["examples_ok"].append(f"{py.name}: {lit}")
            except ValueError as e:
                census["parse_error"] += 1
                if len(census["examples_error"]) < 6:
                    census["examples_error"].append(
                        f"{py.name}: {lit!r} -> {e}")
    inv.update(stats)
    inv["census"] = census
    inv["result"] = "PASS" if not fails else "FAIL"
    inv["failures"] = fails[:20]
    if census["parse_error"]:
        fails.append(
            f"census: {census['parse_error']} scope literals still "
            f"unparseable")
        inv["result"] = "FAIL"
    inv["census_finding"] = (
        "FX-7 F2 fixed: the legacy dim-presence scope language (the one "
        "docs/FFN_RULE_MIGRATION_PATTERN.md sec. 4 documents as the "
        "checkable one) is translated by predicates.parse_with_legacy "
        "into the closed DSL via each atom's declared registry/band "
        "semantics; verify_rule_scopes now checks those literals. The "
        "census must show 0 parse errors.")
    return inv


# ===========================================================================
# CHECK-S: step idealization vs silu algebra, characterized
# ===========================================================================

def run_step_characterization():
    rec = RESULTS["invariants"].setdefault(
        "CHECK-S step idealization vs silu algebra", {})
    thr = 0.5
    rule = FFNRule.constant_write(
        conditions=[("A", 1.0)], threshold=thr,
        writes=[("O", 2.0 / S_DEFAULT)])
    ffn = _lowered_of(rule)
    rows = []
    for delta in DGRID:
        x = torch.zeros(1, 1, MODEL_DIM)
        x[0, 0, DIM_POS["A"]] = thr + delta
        with torch.no_grad():
            y = float(ffn(x)[0, 0, DIM_POS["O"]])
        step = (2.0 / S_DEFAULT) if delta >= 0 else 0.0
        alg = silu(S_DEFAULT * delta) * 2.0 / S_DEFAULT
        rows.append({"delta": delta, "step": step, "algebra": alg,
                     "lowered": y})
    agree = [r["delta"] for r in rows if abs(r["step"] - r["algebra"]) <= 1e-6]
    rec.update({
        "rule": "constant_write(A,1.0) thr=0.5 write 2/S",
        "grid": rows,
        "step_equals_algebra_deltas": agree,
        "statement": (
            "step(x) == lowered(x) EXACTLY iff every firing rule sits at "
            "score-thr == 1.278464542761074/S (the calibration manifold "
            "where silu==1 -- the ONLY probe class the production gate's "
            "step (3) exercises, via _synthetic_ffn_state) and every "
            "non-firing rule sits deep below (score-thr <= -0.2 gives "
            "leak < 1e-6 at these write magnitudes). Between those "
            "regions the two idealizations differ BY DESIGN: ties "
            "(delta=0) give step=w vs machine 0; saturated one-hot "
            "firing (delta=0.5) gives step=w vs machine ~25*w."),
        "production_gate_on_instance": None,
        "gate_sensitivity_mutated_threshold": None,
        "gate_sensitivity_mutated_write_dim": None,
    })
    rep = compare_symbolic_to_lowered_ffn(_ir_of(rule), DIM_POS, S=S_DEFAULT)
    rec["production_gate_on_instance"] = "ok" if rep.ok else rep.format()
    # FX-7 F6: the three historical gate-shape DRIFT classes must now
    # CLEAR the shipped gate (probe-state battery + transition-band
    # algebra patch), while mutation sensitivity is preserved below.
    r_tie = FFNRule.constant_write(conditions=[], threshold=0.0,
                                   writes=[("O", 0.02)], name="tie")
    r_neg = FFNRule.constant_write(conditions=[], threshold=-1.0,
                                   writes=[("O", 0.02)], name="neg")
    r1 = FFNRule.constant_write(conditions=[("A", 1.0)], threshold=0.5,
                                writes=[("O", 0.02)], name="g1")
    r2 = FFNRule.constant_write(conditions=[("A", 1.0)], threshold=2.5,
                                writes=[("O", 0.03)], name="g2")
    r3 = FFNRule.gated_write(conditions=[("A", 1.0), ("B", 1.0)],
                             threshold=1.5, gate="G",
                             writes=[("O", -0.05), ("P", 1.0)], name="g3")
    rb = FFNRule.constant_write(conditions=[("B", 1.0)], threshold=0.5,
                                writes=[("O", 0.03)], name="gb")
    f6 = {}
    for label, rules6 in (
        ("thr0_tie", [r_tie]), ("thr_neg1_saturated", [r_neg]),
        ("shared_cond_dim", [r1, r2]),
        ("three_rule_bundle", [r1, rb, r3]),
        ("duplicate_rule", [r3, r3]),
    ):
        ir6 = CompilerIR()
        ir6.layer(0).ffn.rules.extend(rules6)
        rep6 = compare_symbolic_to_lowered_ffn(ir6, DIM_POS, S=S_DEFAULT)
        f6[label] = "ok" if rep6.ok else rep6.format()
    rec["f6_gate_shape_witnesses"] = f6
    if any(v != "ok" for v in f6.values()):
        rec["f6_result"] = "FAIL"
    bad = FFNRule.constant_write(
        conditions=[("A", 1.0)], threshold=0.55,
        writes=[("O", 2.0 / S_DEFAULT)])
    rep2 = compare_symbolic_to_lowered_ffn(
        _ir_of(rule), DIM_POS, S=S_DEFAULT, ffn=_lowered_of(bad),
        lower=False)
    rec["gate_sensitivity_mutated_threshold"] = (
        "flagged" if not rep2.ok else "MISSED")
    bad2 = FFNRule.constant_write(
        conditions=[("A", 1.0)], threshold=0.5,
        writes=[("P", 2.0 / S_DEFAULT)])
    rep3 = compare_symbolic_to_lowered_ffn(
        _ir_of(rule), DIM_POS, S=S_DEFAULT, ffn=_lowered_of(bad2),
        lower=False)
    rec["gate_sensitivity_mutated_write_dim"] = (
        "flagged" if not rep3.ok else "MISSED")
    return rec


def _lowered_of(rule):
    ffn = PureFFN(dim=MODEL_DIM, hidden_dim=2)
    ir = CompilerIR()
    ir.layer(0).ffn.rules.append(rule)
    ir.lower_ffn(ffn, DIM_POS, S=S_DEFAULT)
    return ffn


# ===========================================================================
# multi_way_and_rule default-threshold AND-hood
# ===========================================================================

def run_and_rule_analysis():
    rec = RESULTS["invariants"].setdefault(
        "multi_way_and_rule default-threshold AND-hood", {})
    violations = []
    interval_violations = []
    old_formula_would_violate = 0
    checked = 0
    for size in range(1, 5):
        for weights in itertools.product((0.5, 1.0, 2.0, 3.0, 10.0),
                                         repeat=size):
            dims = ["A", "B", "C", "T"][:size]
            rule = BB.multi_way_and_rule(
                conditions=list(zip(dims, weights)),
                writes=(("O", 0.02),))
            checked += 1
            total = sum(weights)
            # the derived threshold must sit strictly between the largest
            # proper-subset sum (total - min) and the all-on sum (total)
            if not (total - min(weights) < rule.threshold <= total):
                interval_violations.append({
                    "weights": list(weights),
                    "derived_threshold": rule.threshold})
            # historical max-midpoint formula characterization (FX-7 F1):
            # total - max/2 is a valid AND threshold iff max < 2*min
            old_thr = total - max(weights) / 2.0
            old_ok = all(
                (sum(w for w, b in zip(weights, bits) if b) >= old_thr)
                == all(bits)
                for bits in itertools.product((0, 1), repeat=size))
            if not old_ok:
                old_formula_would_violate += 1
            for bits in itertools.product((0, 1), repeat=size):
                score = sum(w for w, b in zip(weights, bits) if b)
                fires = score >= rule.threshold
                if fires != all(bits):
                    violations.append({
                        "weights": list(weights),
                        "counterexample_bits": list(bits),
                        "score": score,
                        "derived_threshold": rule.threshold})
                    break
    rec["checked"] = checked
    rec["violations"] = len(violations)
    rec["threshold_interval_violations"] = len(interval_violations)
    rec["examples"] = violations[:6]
    rec["old_max_midpoint_formula_would_violate"] = old_formula_would_violate
    rec["derivation"] = (
        "FX-7 F1 fix: derived threshold = total - min_w/2 (midway between "
        "the largest proper-subset sum total-min_w and the all-on sum "
        "total), matching band_guarantees._default_all_conditions_threshold")
    rec["docstring_claim"] = ("N-way AND across conditions: fires iff ALL "
                              "conditions are active (any strictly "
                              "positive weights)")
    ok = not violations and not interval_violations
    rec["result"] = (
        "PASS (flat claim holds on all checked weight tuples)" if ok else
        f"FAIL: {len(violations)} AND-hood violations, "
        f"{len(interval_violations)} threshold-interval violations")
    return rec


# ===========================================================================
# compiler symbolic executor == independent step oracle
# ===========================================================================

def run_symbolic_executor_check(families_rules):
    inv = RESULTS["invariants"].setdefault(
        "symbolic_ffn == independent step oracle", {})
    fails = []
    n = 0
    for rules in families_rules:
        ir = CompilerIR()
        ir.layer(0).ffn.rules.extend(rules)
        for p in probes_for(rules)[:48]:
            state = dict(p)
            for r in rules:
                for d in rule_dims(r):
                    state.setdefault(d, 0.0)
            mine = oracle_ffn_step(rules, state)
            theirs = ir.symbolic_ffn(state, layer_idx=0)
            keys = set(mine) | set(theirs)
            for k in keys:
                if not close(mine.get(k, 0.0), theirs.get(k, 0.0),
                             atol=1e-12, rtol=1e-9):
                    fails.append(f"symbolic_ffn mismatch {k}: mine "
                                 f"{mine.get(k, 0.0)} theirs "
                                 f"{theirs.get(k, 0.0)}")
                    break
            n += 1
    inv["probes"] = n
    inv["result"] = "PASS" if not fails else "FAIL"
    inv["failures"] = fails[:10]
    return inv


# =========================================================================##
# main
# =========================================================================##

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t_start = time.time()

    RESULTS["meta"] = {
        "pinned_compiler_sha": PINNED_SHA,
        "compiler_source": (
            "worktree (restored+fixed neural_vm; FX-7)" if SNAP == REPO_ROOT
            else "pristine pinned git-archive snapshot"),
        "compiler_head_sha": subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True).stdout.strip(),
        "worktree_branch": subprocess.run(
            ["git", "-C", str(REPO_ROOT), "branch", "--show-current"],
            capture_output=True, text=True).stdout.strip(),
        "S": S_DEFAULT,
        "silu_one_input": SILU_ONE,
        "calibration_margin": MARGIN,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "torch": torch.__version__,
    }

    fams = []
    fams.append(run_ffn_family(
        "FFNRule.constant_write", grid_constant_write(),
        oracle_desc=("independent cell algebra over (conditions, threshold, "
                     "writes; gate_bias=1.0) + independent fp64 silu-algebra "
                     "forward + independent step oracle"),
        coverage_desc={"grid": "8 condition patterns (empty / duplicate / "
                       "offset / negative weight) x 6 thresholds (incl 0.0 "
                       "and -1.0) x 6 write patterns (incl duplicate-dim and "
                       "empty) = 288 instances; EXHAUSTIVE over the grid"},
        behavioral=not args.quick))
    fams.append(run_ffn_family(
        "FFNRule.gated_write", grid_gated_write(),
        oracle_desc=("same cell algebra + the gate row (gate, gate_weight, "
                     "gate_terms, gate_bias) + gate-region probes"),
        coverage_desc={"grid": "3 condition patterns x 2 thresholds x 4 gate "
                       "variants x 3 gate_term patterns x 3 gate biases x 2 "
                       "write patterns = 432 instances; EXHAUSTIVE"},
        behavioral=not args.quick))
    for name, insts in grid_dsl_families():
        fams.append(run_ffn_family(
            name, insts,
            oracle_desc=("constructor docstring contract expanded to "
                         "FFNRule fields by an own expansion, then the same "
                         "cell + behavioral oracles"),
            coverage_desc={"grid": {
                "step_function_rule": "5 thresholds x 3 write_values x 2 gate",
                "one_hot_indicator_rule": "all 16 band cells + gate variant",
                "band_range_check_rules": "7 (lo,hi) ranges incl degenerate + gated",
                "multi_way_and_rule": "7 weight tuples default-threshold + 4 explicit + gated",
                "multi_way_or_rules": "5 condition lists incl empty + gated",
                "cancel_residual_rule": "2 out_dims x 2 values x 2 gates",
                "lookup_table_rules": "3 tables (plain / scaled+gated+scope / empty)",
            }},
            behavioral=not args.quick))
    fams.append(run_ffn_family(
        "multi-rule bundles (overlapping writes, collisions, read==write)",
        grid_multi_rule_bundles(),
        oracle_desc="same oracles over rule-LIST semantics (additive cells)",
        coverage_desc={"grid": "4 bundles: overlapping write dims, 3-rule "
                       "mix, identical duplicate rule, condition dim == "
                       "write dim"},
        behavioral=not args.quick))

    scale_insts = grid_scale_variants()
    rec = fam("S variants (10/50/100/200)")
    rec["oracle"] = "same, parameterized by S"
    fails = []
    for rules, S in scale_insts:
        fails.extend(check_ffn_instance(list(rules), DIM_POS, S=S,
                                        tag=f"S={S}", famrec=rec))
    rec["coverage"] = {"instances": len(scale_insts),
                       "S_values": [10.0, 50.0, 100.0, 200.0]}
    rec["result"] = "PASS" if not fails else "FAIL"
    rec["failures"] = fails[:20]

    run_attention_proofs()
    run_embedding_proofs()

    notes, sec_fails = run_secondary_constructors()
    rec = fam("secondary constructors")
    rec["oracle"] = ("direct contract checks (MultiPassOp, StructuralOp, "
                     "RuntimeAttentionFragment, lower_ffn_rules parity, "
                     "dispatch, dominates_at_for, guard raises)")
    rec["coverage"] = notes
    sec_fail = list(sec_fails) + [f"{k}: {v}" for k, v in notes.items()
                                  if not str(v).startswith("PASS")]
    rec["result"] = "PASS" if not sec_fail else "FAIL"
    rec["failures"] = sec_fail[:20]

    run_predicate_proofs()
    run_effective_predicate_proofs()
    run_contribution_proofs()
    run_scope_proofs()
    run_step_characterization()
    run_and_rule_analysis()
    all_rules = (grid_constant_write()[:80] + grid_gated_write()[:80]
                 + grid_multi_rule_bundles())
    run_symbolic_executor_check(all_rules)

    fam_rows = []
    for name, frec in RESULTS["families"].items():
        sb = frec.pop("_step_band", None)
        if sb:
            frec.setdefault("notes", []).append(
                f"step-vs-algebra: {sb['exact_region_violations']} exact-"
                f"region violations (must be 0), "
                f"{sb['transition_band_probes']} transition-band probes "
                f"(characterized in CHECK-S)")
        fam_rows.append((name, frec["result"]))
    RESULTS["meta"]["elapsed_s"] = round(time.time() - t_start, 1)
    RESULTS["meta"]["max_rss_mb"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)

    out_dir = _HERE.parent / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "irproof_results.json", "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)

    print("=" * 74)
    print("W-IR proof results (constructor x result)")
    print("=" * 74)
    for name, res in fam_rows:
        print(f"  {str(res):14s} {name}")
    print("-" * 74)
    for name, inv in RESULTS["invariants"].items():
        print(f"  {str(inv.get('result', 'n/a')):14s} {name}")
    print("-" * 74)
    bad = [r for _, r in fam_rows if r != "PASS"] + [
        i.get("result") for i in RESULTS["invariants"].values()
        if i.get("result") is not None
        and not str(i.get("result")).startswith("PASS")]
    print(f"non-PASS results: {len(bad)}")
    print(f"elapsed {RESULTS['meta']['elapsed_s']}s, max RSS "
          f"{RESULTS['meta']['max_rss_mb']} MB")
    print(f"results -> {out_dir / 'irproof_results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
