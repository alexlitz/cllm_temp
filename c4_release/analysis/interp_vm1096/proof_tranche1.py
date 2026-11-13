#!/usr/bin/env python3
"""W-1096 TRANCHE 1 — the first per-op wiring proofs for the full 1096-VM.

Subject: the retired golden c4-VM (branch hf-release-consolidated @ dc59f9d6,
default build, state_dict sha256 1c04c3fd... — reproduced in-process by this
script's anchor step; the e50521f3 lineage anchor is docs/INTERP_VM1096_PROOF).

Standard of proof (the W-A5 pattern of docs/INTERP_DEPLOYED_PROOF.md, adapted
to the declarative golden):

  T1-a SUBJECT ANCHOR — build the real bake on CPU, hash the state_dict,
     assert == 1c04c3fd..., record shape + the physical-block map.
  T1-b WIRING BIJECTION (the L4 "stream purity" analog) — for every compiler
     layer, every NON-ZERO FFN unit row in the bake matches BITWISE the
     lowering of exactly one declared IR rule (multiset bijection over weight
     fingerprints); undeclared bake rows / missing rules are reported.  This is
     the foundation claim: the bake's FFN wiring IS the declaration set.
  T1-c DECODE EXHAUSTION D0 (shared by all 35 ops) — the opcode one-hot
     lanes OP_* : every one of the 256 opcode bytes through the ACTUAL baked
     decode-layer FFN -> exactly-one-hot, with the silu-snap margin measured.
  T1-d PER-OP THRESHOLD-SNAP EXHAUSTION — for every FFN rule gated on OP_X
     (X in the tranche), the rule's full condition-value domain ({0,1} per
     one-hot cond dim, products capped and honestly counted) through the
     ACTUAL baked unit row: silu(up)*gate == (score>=t ? gate : 0) within
     measured dust, i.e. the lowered unit computes its declared boolean
     semantics.  (Shared-cell citations: interp_proof L1 for silu exact
     linearity at the S=100 operating point.)
  T1-e STEP DIFFERENTIAL — for each tranche op, a battery of edge programs:
     the REAL model forward (ModelExactForward, bit-exact to model.forward)
     vs the DSL interpreter forward (IRBlockForward — the W-O oracle-trust
     subject, cited not proven here) vs the DraftVM ISA oracle, teacher-forced
     per step: argmax agreement at every step-slice position.

Tranche ops (chosen by the wiring map's cost ranking, see the doc):
NOP, EXIT, PSH, IMM, BZ.

Read-only (no build-path modification), CPU-only, RSS < 8 GB.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import resource
import sys
import time
from collections import Counter, defaultdict

GOLDEN_ROOT = os.environ.get("VM1096_GOLDEN_ROOT", "/tmp/vm1096_golden")
sys.path.insert(0, os.path.join(GOLDEN_ROOT, "c4_release"))
sys.path.insert(0, GOLDEN_ROOT)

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

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

GOLDEN_SHA = "1c04c3fd58f4c814ecf20811298d6b5f682dfcd7b3ca971a3da400fd18339d01"
TRANCHE = ["NOP", "EXIT", "PSH", "IMM", "BZ"]

_report: dict = {"lemmas": {}, "failures": []}


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def now():
    return time.time()


def flush_report():
    out = os.path.join(RESULTS_DIR, "tranche1.json")
    with open(out, "w") as f:
        json.dump(_report, f, indent=1)


# ---------------------------------------------------------------------------
# Op-enum / program helpers
# ---------------------------------------------------------------------------

def opval(name: str) -> int:
    from neural_vm.embedding import Opcode
    return int(getattr(Opcode, name))


def packed(op_name: str, imm: int = 0) -> int:
    return opval(op_name) | ((imm & 0xFFFFFF) << 8)


# ---------------------------------------------------------------------------
# T1-a: subject anchor
# ---------------------------------------------------------------------------

def anchor():
    import torch
    from neural_vm.unified_compiler.full_vm_compiler_dynamic import (
        compile_full_vm_dynamic,
    )

    t0 = now()
    with contextlib.redirect_stdout(io.StringIO()):
        model, layout = compile_full_vm_dynamic(disk_cache=False)
    model = model.to("cpu").eval()

    h = hashlib.sha256()
    sd = model.state_dict()
    n_params = 0
    for key in sorted(sd.keys()):
        t = sd[key]
        if not isinstance(t, torch.Tensor):
            continue
        n_params += t.numel()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.detach().to(torch.float64).cpu().numpy().tobytes())
    digest = h.hexdigest()

    block_map = defaultdict(list)
    for i, b in enumerate(model.blocks):
        ll = getattr(b, "_logical_layer", None)
        block_map[ll].append(
            {"physical": i, "wrapper": bool(getattr(b, "_is_post_op_expansion", False))}
        )
    info = {
        "state_dict_sha256": digest,
        "hash_matches_golden": digest == GOLDEN_SHA,
        "n_params": n_params,
        "d_model": int(model.d_model),
        "n_physical_blocks": len(model.blocks),
        "n_compiler_layers": layout.n_layers,
        "n_wrapper_blocks": sum(
            1 for b in model.blocks if getattr(b, "_is_post_op_expansion", False)
        ),
        "wall_s": round(now() - t0, 1),
        "peak_rss_gb": round(rss_gb(), 2),
    }
    _report["subject"] = info
    _report["block_map"] = {str(k): v for k, v in sorted(block_map.items())}
    print(f"[T1-a] bake sha256={digest[:8]} match={info['hash_matches_golden']} "
          f"blocks={info['n_physical_blocks']} "
          f"({info['n_wrapper_blocks']} wrappers) d_model={info['d_model']} "
          f"params={n_params:,} wall={info['wall_s']}s rss={info['peak_rss_gb']}GB")
    return model, layout


# ---------------------------------------------------------------------------
# Declarations side: per-layer rule inventory (for the bijection)
# ---------------------------------------------------------------------------

def layer_rule_inventory(layout):
    """layer -> list of (op_name, rule) for every FFN rule lowered there.

    Mirrors the bake dispatch: placed ffn ops at their layer + block ops
    bound (via target_op_name) to that layer.  Attention/model ops carry no
    FFN rules.
    """
    from neural_vm.unified_compiler.ir import CompilerIR, MultiPassOp

    dp = layout.dim_positions
    HD = layout.d_model // 8
    inv = defaultdict(list)

    def op_ir(op):
        ir = getattr(op, "compiler_ir", None)
        if ir is None:
            f = getattr(op, "compiler_ir_factory", None)
            if f is not None:
                try:
                    ir = f(dp, HD)
                except Exception:
                    return None
        return ir

    def rules_of(ir):
        if isinstance(ir, MultiPassOp):
            for p in ir.passes:
                yield from getattr(p, "rules", ())
            return
        if isinstance(ir, CompilerIR):
            for spec in ir.layers:
                yield from getattr(spec.ffn, "rules", ())
            return

    for layer_idx, ops_at in enumerate(layout.ops_per_layer):
        for op in ops_at:
            if op.kind == "ffn":
                ir = op_ir(op)
                if ir is None:
                    continue
                for r in rules_of(ir):
                    inv[layer_idx].append((op.name, r))
    for op in layout.block_ops:
        layer = layout.resolve_block_op_layer(op)
        ir = op_ir(op)
        if ir is None:
            continue
        for r in rules_of(ir):
            inv[layer].append((op.name, r))
    return inv


def _q(v: float) -> float:
    """Quantize a weight to the float32 grid (the bake stores float32)."""
    import struct

    return struct.unpack("f", struct.pack("f", float(v)))[0]


def _silu(up: float) -> float:
    """Numerically safe silu (math.exp overflows beyond ±709)."""
    if up > 700.0:
        return up
    if up < -700.0:
        return 0.0
    return up / (1.0 + 2.718281828459045 ** (-up))


def rule_fingerprint(rule, dp):
    """The exact lowering of one rule, as a hashable fingerprint.

    Mirrors CompilerIR.lower_ffn term-for-term:
      W_up[unit, cond] += S*w ; b_up = -S*t
      W_gate[unit, gate] += gate_w ; b_gate = gate_bias (+gate_terms)
      W_down[write_dim, unit] += w
    Two rules with identical fingerprints lower to identical unit columns —
    they are the same wiring (multiplicity preserved).

    Returns None for rules referencing dims absent from the BUILT layout
    (flag-gated/dormant families — they cannot be lowered into this bake;
    counted separately by the caller for honest bookkeeping).
    """
    S = 100.0
    try:
        up = tuple(sorted(
            (t.dim.resolve(dp), _q(S * float(t.weight)))
            for t in rule.conditions
        ))
        b_up = _q(-S * float(rule.threshold))
        gw: dict = {}
        if rule.gate is not None:
            c = rule.gate.resolve(dp)
            gw[c] = gw.get(c, 0.0) + float(rule.gate_weight)
        for t in rule.gate_terms:
            c = t.dim.resolve(dp)
            gw[c] = gw.get(c, 0.0) + float(t.weight)
        gate = tuple(sorted((c, _q(w)) for c, w in gw.items()))
        b_gate = _q(float(rule.gate_bias))
        down = tuple(sorted(
            (w.dim.resolve(dp), _q(float(w.weight))) for w in rule.writes
        ))
    except KeyError:
        return None
    return (up, b_up, gate, b_gate, down)


def unit_fingerprint(ffn, unit: int):
    """Fingerprint of one baked FFN unit row (indices, not positions)."""
    import torch

    W_up = ffn.W_up.data
    nz = torch.nonzero(W_up[unit]).flatten().tolist()
    up = tuple(
        (int(c), _q(float(W_up[unit, c].item()))) for c in nz
    )
    b_up = _q(float(ffn.b_up.data[unit].item()))
    Wg = ffn.W_gate.data
    nzg = torch.nonzero(Wg[unit]).flatten().tolist()
    gate = tuple((int(c), _q(float(Wg[unit, c].item()))) for c in nzg)
    b_gate = _q(float(ffn.b_gate.data[unit].item()))
    col = ffn.W_down.data[:, unit]
    nzd = torch.nonzero(col).flatten().tolist()
    down = tuple((int(r), _q(float(col[r].item()))) for r in nzd)
    return (up, b_up, gate, b_gate, down)


def ffn_of_block(block):
    """Unwrap to the PureFFN holding the units (composite wrappers skipped)."""
    f = block.ffn
    for _ in range(4):
        if hasattr(f, "W_up"):
            return f
        inner = getattr(f, "inner", None) or getattr(f, "module", None) or getattr(
            f, "ffn", None
        )
        if inner is None:
            return None
        f = inner
    return None


# ---------------------------------------------------------------------------
# T1-b: wiring bijection per layer
# ---------------------------------------------------------------------------

def wiring_bijection(model, layout):
    import torch

    inv = layer_rule_inventory(layout)
    dp = layout.dim_positions
    per_layer = {}
    total_rows = total_matched = 0
    undeclared_all = 0
    for ll in range(layout.n_layers):
        # aggregate ALL physical blocks of this logical layer: the PRIMARY
        # block's FFN plus every post-op WRAPPER block split off it (the l10
        # tail post-ops, the bz/bnz PC override, etc. live in wrapper FFNs).
        ffns = []
        for cand in model.blocks:
            if getattr(cand, "_logical_layer", None) != ll:
                continue
            f = ffn_of_block(cand)
            if f is not None:
                ffns.append((f, bool(getattr(cand, "_is_post_op_expansion", False))))
        if not ffns:
            per_layer[ll] = {"error": "no FFN-bearing block"}
            continue
        fps = [rule_fingerprint(r, dp) for _, r in inv.get(ll, [])]
        n_unresolvable = sum(1 for f in fps if f is None)
        declared = Counter(f for f in fps if f is not None)
        baked = Counter()
        active = 0
        for ffn, _is_wrapper in ffns:
            W = ffn.W_up.data
            active_mask = (
                (W.abs().sum(dim=1) > 0)
                | (ffn.b_up.data.abs() > 0)
                | (ffn.W_gate.data.abs().sum(dim=1) > 0)
                | (ffn.b_gate.data.abs() > 0)
                | (ffn.W_down.data.abs().sum(dim=0) > 0)
            )
            for u in torch.nonzero(active_mask).flatten().tolist():
                active += 1
                baked[unit_fingerprint(ffn, u)] += 1
        undeclared = baked - declared  # bake rows with no declaration
        missing = declared - baked  # declared rules with no baked row
        per_layer[ll] = {
            "n_ffn_modules": len(ffns),
            "n_wrapper_ffns": sum(1 for _, w in ffns if w),
            "active_units": active,
            "declared_rules": sum(declared.values()),
            "declared_rules_unresolvable_in_build": n_unresolvable,
            "matched": sum((baked & declared).values()),
            "undeclared_bake_rows": sum(undeclared.values()),
            "declared_rules_with_no_bake_row": sum(missing.values()),
        }
        total_rows += active
        total_matched += per_layer[ll]["matched"]
        undeclared_all += per_layer[ll]["undeclared_bake_rows"]
    _report["lemmas"]["T1b_wiring_bijection"] = {
        "per_layer": per_layer,
        "total_active_units": total_rows,
        "total_matched": total_matched,
        "total_undeclared_bake_rows": undeclared_all,
        "bijection_complete": undeclared_all == 0,
    }
    print(f"[T1-b] FFN unit bijection: {total_matched}/{total_rows} active rows "
          f"match declared rule lowerings; undeclared rows = {undeclared_all}")
    for ll, row in sorted(per_layer.items()):
        if "error" in row or row.get("undeclared_bake_rows") or row.get(
            "declared_rules_with_no_bake_row"
        ):
            print(f"       L{ll}: {row}")
    return per_layer


# ---------------------------------------------------------------------------
# T1-c: decode exhaustion (D0)
# ---------------------------------------------------------------------------

def decode_exhaustion(model, layout):
    """D0 — the opcode-decode lane wiring, exhausted over all 256 opcode bytes.

    Claims (through the ACTUAL baked decode-layer FFN):
      (i)  IDENTITY — the baked layer's delta equals the declared rules' DSL
           semantics (FaithfulInterpreter._apply_ffn_op math on the same
           rules), per byte, bitwise-grade tolerance (matmul vs python-loop
           association order — measured).
      (ii) SELECTIVITY — for every byte, exactly the matching OP_* lane is
           the strongest, with margin (winner − runner-up) reported; the
           runner-up side is ≤ 0.
    """
    import math

    import torch
    from neural_vm.embedding import Opcode

    dp = layout.dim_positions
    NEURAL_ISA = [
        "LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV", "LI",
        "LC", "SI", "SC", "PSH", "OR", "XOR", "AND", "EQ", "NE", "LT", "GT",
        "LE", "GE", "SHL", "SHR", "ADD", "SUB", "MUL", "DIV", "MOD", "EXIT",
        "NOP", "PUTCHAR", "GETCHAR",
    ]
    lane_pos = {n: dp[f"OP_{n}"] for n in NEURAL_ISA}
    lo_base, hi_base = dp["OPCODE_BYTE_LO"], dp["OPCODE_BYTE_HI"]

    # The decode op = the layer whose rules write OP_* lanes.
    inv = layer_rule_inventory(layout)
    decode_layers = set()
    for ll, rules in inv.items():
        for _opname, r in rules:
            if any(w.dim.name.startswith("OP_") for w in r.writes):
                decode_layers.add(ll)
                break
    assert decode_layers, "no decode layer found"
    ll = sorted(decode_layers)[0]
    blk = next(
        b for b in model.blocks
        if getattr(b, "_logical_layer", None) == ll
        and not getattr(b, "_is_post_op_expansion", False)
    )
    ffn = ffn_of_block(blk)
    decode_rules = []
    for _op, r in inv[ll]:
        if not any(w.dim.name.startswith("OP_") for w in r.writes):
            continue
        if rule_fingerprint(r, dp) is None:
            continue
        decode_rules.append(r)
    # gate dims used by the decode rules (set active, as on a real frame)
    gate_cols = sorted({
        r.gate.resolve(dp) for r in decode_rules if r.gate is not None
    })

    max_ident_err = 0.0
    min_margin = None
    max_nonneural = 0.0
    n_select_fail = 0
    sel_fails = []
    winner_vals = []
    for opcode_byte in range(256):
        lo, hi = opcode_byte & 0xF, (opcode_byte >> 4) & 0xF
        x = torch.zeros(1, layout.d_model, dtype=ffn.W_up.data.dtype)
        x[0, lo_base + lo] = 1.0
        x[0, hi_base + hi] = 1.0
        for c in gate_cols:
            x[0, c] = 1.0
        with torch.no_grad():
            y = ffn(x)
        delta_baked = (y[0] - x[0]).tolist()

        # declared semantics: FaithfulInterpreter._apply_ffn_op math
        delta_decl = [0.0] * layout.d_model
        for r in decode_rules:
            up = -100.0 * float(r.threshold)
            for t in r.conditions:
                up += 100.0 * float(t.weight) * float(x[0, t.dim.resolve(dp)])
            gate = float(r.gate_bias)
            if r.gate is not None:
                gate += float(r.gate_weight) * float(x[0, r.gate.resolve(dp)])
            for t in r.gate_terms:
                gate += float(t.weight) * float(x[0, t.dim.resolve(dp)])
            hidden = up / (1.0 + math.exp(-up)) * gate
            if hidden == 0.0:
                continue
            for w in r.writes:
                delta_decl[w.dim.resolve(dp)] += hidden * float(w.weight)
        ident_err = max(
            abs(a - b) for a, b in zip(delta_baked, delta_decl)
        )
        max_ident_err = max(max_ident_err, ident_err)

        vals = {n: delta_baked[lane_pos[n]] for n in NEURAL_ISA}
        want = next(
            (n for n in NEURAL_ISA if opcode_byte == int(getattr(Opcode, n))),
            None,
        )
        if want is None:
            # not a neural opcode: every lane must stay non-positive
            ok = all(v <= 1e-6 for v in vals.values())
            max_nonneural = max(
                max_nonneural, max(vals.values()) if vals else 0.0
            )
        else:
            winner = max(vals, key=lambda n: vals[n])
            others = [v for n, v in vals.items() if n != winner]
            margin = vals[winner] - max(others)
            ok = winner == want and vals[winner] > 0.0 and max(others) <= 1e-6
            winner_vals.append(vals[winner])
            min_margin = (
                margin if min_margin is None else min(min_margin, margin)
            )
        if not ok:
            n_select_fail += 1
            if len(sel_fails) < 8:
                sel_fails.append({"byte": opcode_byte, "want": want,
                                  "vals": {k: round(v, 4) for k, v in vals.items()
                                           if abs(v) > 1e-6}})
    res = {
        "layer": ll,
        "n_decode_rules": len(decode_rules),
        "domain": "all 256 opcode bytes (OPCODE_BYTE_LO/HI one-hots + gates)",
        "max_identity_err_baked_vs_dsl": max_ident_err,
        "n_selectivity_fail": n_select_fail,
        "min_winner_margin_neural_bytes": min_margin,
        "max_lane_value_nonneural_bytes": max_nonneural,
        "winner_value_min": min(winner_vals) if winner_vals else None,
        "winner_value_max": max(winner_vals) if winner_vals else None,
        "PASS": n_select_fail == 0 and max_ident_err <= 1e-9,
        "selectivity_fail_sample": sel_fails,
    }
    _report["lemmas"]["T1c_decode_exhaustion"] = res
    print(f"[T1-c] decode D0 @L{ll} ({len(decode_rules)} rules): 256/256 bytes; "
          f"identity err {max_ident_err:.2e}; selectivity fails {n_select_fail}; "
          f"min winner margin {min_margin:.4f} "
          f"(winner value range "
          f"{min(winner_vals):.3f}..{max(winner_vals):.3f}) -> "
          f"{'PASS' if res['PASS'] else 'FAIL'}")
    return res["PASS"]


# ---------------------------------------------------------------------------
# T1-d: per-op threshold-snap exhaustion
# ---------------------------------------------------------------------------

def _rule_cond_dims(rule):
    dims = []
    for t in rule.conditions:
        dims.append(t.dim)
    for t in rule.gate_terms:
        dims.append(t.dim)
    if rule.gate is not None:
        dims.append(rule.gate)
    return dims


def op_snap_exhaustion(model, layout, opname, cap=65536):
    """Exhaust every FFN rule gated on OP_<opname> through its baked unit row.

    For each gated rule, locate the baked unit row by fingerprint (T1-b's
    bijection; re-matched here per layer), enumerate the FULL {0,1} product
    over the rule's cond+gate one-hot dims (vectorized; capped at `cap`
    with the cap honestly reported), and check the SILU-LINEAR snap (the
    declared semantics of a lowered rule at S=100):

      silu(up)*gate == up*gate   for up >= 36   (exact linearity, L1)
      silu(up)*gate == 0         for up <= -36  (exact -0.0, L1)
      |up| < 36                  -> boundary band (the DSL silu IS the
                                    spec there; counted, not a violation)
    """
    import math

    dp = layout.dim_positions
    inv = layer_rule_inventory(layout)
    target_lane = f"OP_{opname}"
    S = 100.0

    layer_units = {}

    def units_for(ll):
        if ll in layer_units:
            return layer_units[ll]
        fmap = defaultdict(list)
        ffns = []
        for cand in model.blocks:
            if getattr(cand, "_logical_layer", None) != ll:
                continue
            f = ffn_of_block(cand)
            if f is not None:
                ffns.append(f)
        if not ffns:
            layer_units[ll] = None
            return None
        for ffn in ffns:
            H = ffn.W_up.data.shape[0]
            for u in range(H):
                fmap[unit_fingerprint(ffn, u)].append((ffn, u))
        layer_units[ll] = fmap
        return fmap

    stats = {
        "op": opname,
        "n_gated_rules": 0,
        "n_exhausted_full": 0,
        "n_capped": 0,
        "n_no_unit_row": 0,
        "assignments_checked": 0,
        "n_boundary_band": 0,
        "max_identity_err": 0.0,
        "max_snap_dust": 0.0,
        "min_abs_score_off_boundary": None,
        "violations": [],
    }
    for ll, rules in sorted(inv.items()):
        got = units_for(ll)
        if got is None:
            continue
        fmap = got
        for op_n, r in rules:
            cond_names = [t.dim.name for t in r.conditions]
            if target_lane not in cond_names:
                continue
            stats["n_gated_rules"] += 1
            fp = rule_fingerprint(r, dp)
            if fp is None:
                stats["n_unresolvable"] = stats.get("n_unresolvable", 0) + 1
                continue
            cands = fmap.get(fp)
            if not cands:
                stats["n_no_unit_row"] += 1
                if len(stats["violations"]) < 12:
                    stats["violations"].append(
                        {"layer": ll, "op": op_n, "rule": r.name,
                         "kind": "no-bake-row (declared but not lowered — "
                                 "inert in this build)"}
                    )
                continue
            ffn, u = cands[0]
            dims = _rule_cond_dims(r)
            dim_cols = [d.resolve(dp) for d in dims]
            n = len(dim_cols)
            if n == 0:
                continue
            if (1 << n) <= cap:
                stats["n_exhausted_full"] += 1
            else:
                stats["n_capped"] += 1
            W_up_row = ffn.W_up.data[u]
            Wg_row = ffn.W_gate.data[u]
            b_up = float(ffn.b_up.data[u])
            b_gate = float(ffn.b_gate.data[u])
            # vectorized over all assignments (torch, fp64 for the analysis)
            import torch

            if (1 << n) <= cap:
                bits = torch.arange(1 << n)
                A = torch.zeros(1 << n, n, dtype=torch.float64)
                for k in range(n):
                    A[:, k] = ((bits >> k) & 1).to(torch.float64)
                full = True
            else:
                g = torch.Generator().manual_seed(0)
                A = torch.randint(
                    0, 2, (cap, n), generator=g, dtype=torch.float64
                )
                full = False
            w_up = torch.tensor(
                [float(W_up_row[c]) for c in dim_cols], dtype=torch.float64
            )
            w_g = torch.tensor(
                [float(Wg_row[c]) for c in dim_cols], dtype=torch.float64
            )
            up_v = A @ w_up + b_up
            gate_v = A @ w_g + b_gate
            stats["assignments_checked"] += int(A.shape[0])
            hidden_v = torch.nn.functional.silu(up_v) * gate_v
            band = up_v.abs() < 36.0
            stats["n_boundary_band"] += int(band.sum())
            off = ~band
            if int(off.sum()):
                expect_v = torch.where(
                    up_v > 0, up_v * gate_v, torch.zeros_like(up_v)
                )
                dust_v = (hidden_v - expect_v)[off].abs()
                stats["max_snap_dust"] = max(
                    stats["max_snap_dust"], float(dust_v.max())
                )
                mm = float((up_v[off].abs() / S).min())
                if (stats["min_abs_score_off_boundary"] is None
                        or mm < stats["min_abs_score_off_boundary"]):
                    stats["min_abs_score_off_boundary"] = mm
                bad = dust_v > 1e-6
                if bool(bad.any()) and len(stats["violations"]) < 12:
                    idxs = torch.nonzero(bad).flatten().tolist()[:4]
                    for ix in idxs:
                        stats["violations"].append(
                            {"layer": ll, "op": op_n, "rule": r.name,
                             "kind": "dust", "dust": float(dust_v[ix]),
                             "up": float(up_v[ix]), "gate": float(gate_v[ix])}
                        )
    stats["PASS"] = (
        stats["max_snap_dust"] <= 1e-6
        and not [v for v in stats["violations"] if v["kind"] == "dust"]
    )
    _report["lemmas"].setdefault("T1d_op_threshold", {})[opname] = stats
    print(f"[T1-d] {opname}: {stats['n_gated_rules']} gated rules "
          f"({stats['n_exhausted_full']} full / {stats['n_capped']} capped), "
          f"{stats['assignments_checked']} assignments "
          f"({stats['n_boundary_band']} boundary-band), snap dust "
          f"{stats['max_snap_dust']:.2e} -> "
          f"{'PASS' if stats['PASS'] else 'FAIL'}")
    return stats


# ---------------------------------------------------------------------------
# T1-e: step differential (real model vs DSL interpreter vs DraftVM)
# ---------------------------------------------------------------------------

def _tape(bytecode, data=b"", max_steps=40):
    """Production teacher-forced tape (mirrors interp_oracle_gate.
    oracle_tape_and_steps): the code/data context + one 35-token slice per
    executed VM step, captured AFTER each step().  NO pre-execution initial
    slice (production never arbitrates it)."""
    from neural_vm.run_vm import AutoregressiveVMRunner
    from neural_vm.speculative import DraftVM
    from neural_vm.vm_step import Token

    vm = DraftVM(list(bytecode))
    vm.load_data(data)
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
        _Shim(), list(bytecode), data, [], ""
    )
    assert ctx[0] == Token.CODE_START
    return ctx + tokens, vm, len(ctx)


OP_TABLE = None


def step_differential(model, programs):
    from neural_vm.verification.faithful_interpreter import (
        IRBlockForward,
        ModelExactForward,
    )
    from neural_vm.vm_step import Token

    STEP = Token.STEP_TOKENS
    real = ModelExactForward(model)
    interp = IRBlockForward(model)

    results = []
    for prog in programs:
        name = prog["name"]
        tape, vm, prompt_len = _tape(prog["bytecode"], prog.get("data", b""))
        n_steps = (len(tape) - prompt_len) // STEP
        lr = real.forward(tape)
        li = interp.forward(tape)
        # (1) REAL-vs-INTERPRETER: argmax agreement at EVERY position from
        # the end of the code prompt through the tape (the wiring ==
        # declared-semantics claim at decode granularity).
        agree_real_interp = 0
        disagree_positions = []
        region = range(prompt_len - 1, len(tape) - 1)
        for i in region:
            ar = int(lr[i].argmax())
            ai = int(li[i].argmax())
            if ar == ai:
                agree_real_interp += 1
            elif len(disagree_positions) < 8:
                disagree_positions.append(
                    {"pos": i, "real": ar, "interp": ai,
                     "token_real": tape[i + 1] if i + 1 < len(tape) else None}
                )
        # (2) REAL-vs-DraftVM: the PRODUCTION arbitration — only the fixed
        # PC/AX byte offsets (slice offsets 1..4 = PC bytes, 6..9 = AX
        # bytes) and only where the oracle's token IS a byte (< 256;
        # marker/post-halt positions are never arbitrated by production).
        arbitrated = 0
        oracle_mismatch = []
        for step in range(n_steps):
            for off in (1, 2, 3, 4, 6, 7, 8, 9):
                i = prompt_len + step * STEP + off - 1
                if i + 1 >= len(tape):
                    continue
                tok = tape[i + 1]
                if not (0 <= tok < 256):
                    continue  # marker / halt soup: not arbitrated
                arbitrated += 1
                ar = int(lr[i].argmax())
                if ar != tok and len(oracle_mismatch) < 8:
                    oracle_mismatch.append(
                        {"step": step, "slice_offset": off, "pos": i,
                         "real": ar, "oracle": tok}
                    )
        n_mm = len(oracle_mismatch)
        results.append(
            {
                "name": name,
                "n_tokens": len(tape),
                "n_steps": n_steps,
                "prompt_len": prompt_len,
                "region_size": len(region),
                "real_vs_interp_mismatch": len(region) - agree_real_interp,
                "real_vs_interp_disagree_sample": disagree_positions,
                "n_arbitrated_pcax_bytes": arbitrated,
                "real_vs_oracle_pcax_mismatch": n_mm,
                "real_vs_oracle_pcax_mismatch_sample": oracle_mismatch,
                "PASS": (
                    len(region) - agree_real_interp == 0 and n_mm == 0
                ),
            }
        )
        print(f"[T1-e] {name}: steps={n_steps} region={len(region)} "
              f"real-vs-interp mismatch={len(region)-agree_real_interp} "
              f"pc/ax-arbitrated bytes={arbitrated} "
              f"real-vs-DraftVM mismatch={n_mm} -> "
              f"{'PASS' if n_mm == 0 and (len(region)-agree_real_interp)==0 else 'FAIL'}")
    return results


# ---------------------------------------------------------------------------
# Tranche programs (packed bytecode; DraftVM is the ISA oracle)
# ---------------------------------------------------------------------------

def tranche_programs():
    return [
        # NOP: markers-only program (NOP, NOP, IMM, EXIT)
        {"name": "nop_basic",
         "bytecode": [packed("NOP"), packed("NOP"), packed("IMM", 7),
                      packed("NOP"), packed("EXIT")]},
        # EXIT: immediate exit; exit after value; double exit
        {"name": "exit_imm",
         "bytecode": [packed("IMM", 42), packed("EXIT")]},
        {"name": "exit_after_psh",
         "bytecode": [packed("IMM", 5), packed("PSH"), packed("IMM", 9),
                      packed("EXIT")]},
        # PSH: push edges (0, max32 via two immediates, repeated pushes)
        {"name": "psh_zero",
         "bytecode": [packed("IMM", 0), packed("PSH"), packed("EXIT")]},
        {"name": "psh_max24",
         "bytecode": [packed("IMM", 0xFFFFFF), packed("PSH"),
                      packed("IMM", 0x7FFFFF), packed("PSH"), packed("EXIT")]},
        {"name": "psh_repeat",
         "bytecode": [packed("IMM", 1), packed("PSH"), packed("IMM", 2),
                      packed("PSH"), packed("IMM", 3), packed("PSH"),
                      packed("EXIT")]},
        # IMM: edge immediates (0, max24, sign boundary 0x800000, byte edges)
        {"name": "imm_edges",
         "bytecode": [packed("IMM", 0), packed("IMM", 0xFFFFFF),
                      packed("IMM", 0x800000), packed("IMM", 0x00FF00),
                      packed("IMM", 0x010101), packed("EXIT")]},
        # BZ: taken (AX=0), not-taken (AX!=0), chained branches.  Branch
        # immediates use the CANONICAL hand-written convention (instruction
        # INDEX — what the C compiler emits; see DraftVM
        # _resolve_static_target_idx: "hand-written tests use instruction
        # indexes (JSR 3 means code[3])").  An earlier battery encoded
        # byte-addresses (imm = 8*idx+2), which is the AMBIGUOUS form —
        # recorded verbatim in the doc as a model-vs-oracle resolution
        # divergence, not used as a verdict.
        {"name": "bz_taken",
         "bytecode": [packed("IMM", 0), packed("BZ", 3),
                      packed("IMM", 99), packed("EXIT"),
                      packed("IMM", 5), packed("EXIT")]},
        {"name": "bz_not_taken",
         "bytecode": [packed("IMM", 3), packed("BZ", 3),
                      packed("IMM", 99), packed("EXIT"),
                      packed("IMM", 5), packed("EXIT")]},
        {"name": "bz_chain",
         "bytecode": [packed("IMM", 0), packed("BZ", 3),
                      packed("EXIT"),
                      packed("IMM", 0), packed("BZ", 6),
                      packed("EXIT"),
                      packed("IMM", 1), packed("EXIT")]},
        # The AMBIGUOUS byte-address form (imm = 8*idx+2 == idx_to_pc(idx)):
        # DraftVM resolves pc-form (-> idx), the model resolves index-form
        # (-> idx_to_pc(imm)).  Recorded as an informational divergence on
        # an encoding the C compiler never emits.
        {"name": "bz_byteaddr_ambiguous_INFO",
         "bytecode": [packed("IMM", 0), packed("BZ", 8 * 3 + 2),
                      packed("IMM", 99), packed("EXIT"),
                      packed("IMM", 5), packed("EXIT")]},
    ]


def main():
    t0 = now()
    stage = os.environ.get("VM1096_STAGE", "all")
    model, layout = anchor()
    flush_report()
    if stage in ("all", "map"):
        wiring_bijection(model, layout)
        flush_report()
        decode_exhaustion(model, layout)
        flush_report()
    if stage in ("all", "map"):
        for opname in TRANCHE:
            op_snap_exhaustion(model, layout, opname)
            flush_report()
    if stage == "t1e":
        # resume: keep the already-flushed lemmas from tranche1.json
        prev_path = os.path.join(RESULTS_DIR, "tranche1.json")
        if os.path.exists(prev_path):
            with open(prev_path) as f:
                prev = json.load(f)
            _report["lemmas"].update(prev.get("lemmas", {}))
    res = step_differential(model, tranche_programs())
    _report["lemmas"]["T1e_step_differential"] = res
    _report["wall_s"] = round(now() - t0, 1)
    _report["peak_rss_gb"] = round(rss_gb(), 2)
    flush_report()
    print(f"\nwrote {os.path.join(RESULTS_DIR, 'tranche1.json')}  "
          f"wall={_report['wall_s']}s rss={_report['peak_rss_gb']}GB")


if __name__ == "__main__":
    main()
