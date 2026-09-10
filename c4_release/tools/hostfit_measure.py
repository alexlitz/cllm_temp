#!/usr/bin/env python3
"""MEASURE-ONLY host-fit arch spec for the three machines. Config/solver only; no dense model."""
import os, sys, json
os.environ["PYTHONHASHSEED"] = "0"
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/c4cache_hostfit")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import math
from c4_min import qwen_fit_solver as S
from c4_min import opconfig as OC
from c4_min import qwen_full_vm as Q

out = {}

# ============================================================ arch constants
out["arch_constants"] = {
    "STOCK_QHEADS": Q.STOCK_QHEADS, "QWEN_HEAD_DIM": Q.QWEN_HEAD_DIM,
    "VOCAB": Q.V.VOCAB,
    "QWEN2_5_ARCH": {"q_heads": Q.QWEN2_5_ARCH.num_attention_heads,
                     "kv_heads": Q.QWEN2_5_ARCH.num_key_value_heads,
                     "head_dim": Q.QWEN2_5_ARCH.head_dim},
    "stock_0.5b": {k: getattr(S.STOCK_TARGETS["stock-0.5b"], k)
                   for k in ("hidden","intermediate","layers","num_attention_heads",
                             "num_key_value_heads","head_dim")},
    "stock_1.5b": {k: getattr(S.STOCK_TARGETS["stock-1.5b"], k)
                   for k in ("hidden","intermediate","layers","num_attention_heads",
                             "num_key_value_heads","head_dim")},
    "MDM_TABLE_WOULD_BE": Q._MDM_TABLE_WOULD_BE,
}

# ============================================================ MACHINE 3: GOLDEN 0.5B host
# The DEFAULT (nibble/fp32/unrolled) opconfig routes through the REAL nibble fit solver.
g = S.account_opconfig(OC.DEFAULT)
out["golden_default_account_opconfig"] = {
    "label": g.label, "precision_set": g.precision_set, "extraction": g.extraction,
    "recurrence": g.recurrence, "hidden": g.hidden, "intermediate": g.intermediate,
    "stored_layers": g.stored_layers, "applied_depth": g.applied_depth,
    "params_estimate": g.params_estimate, "fits_stock_0_5b": g.fits_stock_0_5b,
    "binding": g.binding, "note": g.note,
}
# fit_report for the full ISA (the golden geometry rows, per subset)
try:
    fr = Q.fit_report()
    out["golden_fit_report"] = fr
except Exception as e:
    out["golden_fit_report_error"] = repr(e)

# Direct account of the FULL efficient-ALU-unrolled config (what account_opconfig DEFAULT uses)
acc_full = S.account(S.FitConfig(ops=S.FULL, muldiv_strategy="efficient-ALU-unrolled",
                                 precision=32))
out["golden_full_efficient_unrolled"] = {
    "hidden": acc_full.hidden, "intermediate": acc_full.intermediate,
    "stored_layers": acc_full.stored_layers, "applied_depth": acc_full.applied_depth,
    "query_heads": acc_full.query_heads, "params_estimate": acc_full.params_estimate,
}

# ============================================================ MACHINE 1: fp64-whole (min-flop)
# The min-flop clever cell: d_model=64, radix=4096, direct scheme.
# min_params_config == whole-value fp64 (fp128 for MUL), digit-extract, tied (LOOPED/UT).
mp = OC.min_params_config()
# LOOPED (UT) accounting — its natural mode
g_mp_looped = S.account_opconfig(mp)
# STANDARD feed-forward (forced unroll) accounting — what a stock FF model would need
g_mp_ff = S.account_opconfig(OC.force_standard_feedforward(mp))
sud_ff, per_fam_ff = S.summed_unrolled_depth(OC.force_standard_feedforward(mp))
out["minflop_fp64_whole"] = {
    "config": "min_params_config (whole-value fp64, MUL fp128, digit-extract, tied)",
    "looped_UT": {
        "hidden": g_mp_looped.hidden, "intermediate": g_mp_looped.intermediate,
        "stored_layers": g_mp_looped.stored_layers, "applied_depth": g_mp_looped.applied_depth,
        "recurrence": g_mp_looped.recurrence, "precision_set": g_mp_looped.precision_set,
        "params_estimate": g_mp_looped.params_estimate,
        "fits_stock_0_5b": g_mp_looped.fits_stock_0_5b, "binding": g_mp_looped.binding,
        "model_mode": g_mp_looped.model_mode, "note": g_mp_looped.note,
    },
    "standard_ff_unrolled": {
        "hidden": g_mp_ff.hidden, "intermediate": g_mp_ff.intermediate,
        "stored_layers": g_mp_ff.stored_layers, "applied_depth": g_mp_ff.applied_depth,
        "summed_unrolled_depth": sud_ff, "per_family": per_fam_ff,
        "fits_stock_0_5b": g_mp_ff.fits_stock_0_5b, "binding": g_mp_ff.binding,
        "model_mode": g_mp_ff.model_mode,
    },
}

# The ACTUAL runtime geometry of the min-flop cell (clever_minflop_layerspec + compact scoring)
from examples.clever_shallow_radix_realtime import summed_isa_depth
from examples.clever_compact_scoring_realtime import compact_inter
MINFLOP_DMODEL = 64; MINFLOP_RADIX = 4096; MINFLOP_SCHEME = "direct"
depth_info = summed_isa_depth(MINFLOP_RADIX)
inter_mf = compact_inter(MINFLOP_RADIX, MINFLOP_SCHEME)
# CompactStepLayer head derivation at d_model=64
head_dim = min(64, MINFLOP_DMODEL)
while MINFLOP_DMODEL % head_dim != 0:
    head_dim //= 2
n_heads_cell = max(1, MINFLOP_DMODEL // head_dim)
out["minflop_runtime_geometry"] = {
    "d_model": MINFLOP_DMODEL, "radix": MINFLOP_RADIX, "scheme": MINFLOP_SCHEME,
    "compact_inter": inter_mf, "COMPACT_FLOOR": 32,
    "add_step_depth (unrolled deepest ADD/pointer)": depth_info["add_step_depth"],
    "div_step_depth": depth_info["div_step_depth"],
    "mul_step_depth": depth_info["mul_step_depth"],
    "full_alu_budget_depth": depth_info["full_alu_budget_depth"],
    "add_limbs": depth_info["add_limbs"], "div_limbs": depth_info["div_limbs"],
    "mul_limbs": depth_info["mul_limbs"],
    "cell_head_dim": head_dim, "cell_n_heads (compact scoring cell)": n_heads_cell,
    "tied_stored_cells": 1, "applications_per_step (add_step)": depth_info["add_step_depth"],
}

# ============================================================ MACHINE 2: fp32-limb
# fp32-limb full-ISA: MUL via 8-bit limbs (radix 256), DIV radix 4096, digit-extract, fp32.
# Build an OpConfig: base fp32 digit-extract radix per the max-safe DIV bound; MUL radix 256.
r_div_fp32 = OC.max_safe_radix("DIV", "fp32")
ov32 = {op: dict(precision="fp32", radix=r_div_fp32, extraction="digit_extract",
                 recurrence="unrolled") for op in OC.ALL_OPS}
ov32["MUL"] = dict(precision="fp32", radix=256, extraction="digit_extract",
                   recurrence="unrolled")
cfg_fp32 = OC.OpConfig(base=OC.AxisConfig(precision="fp32", radix=r_div_fp32,
                                          extraction="digit_extract", recurrence="unrolled"),
                       overrides=ov32, looped_transformer=False)
OC.validate(cfg_fp32)
g_fp32_ff = S.account_opconfig(cfg_fp32)
sud32, per_fam32 = S.summed_unrolled_depth(cfg_fp32)
# also the LOOPED variant (fp32-limb as a UT/tied cell)
cfg_fp32_loop = OC.OpConfig(base=OC.AxisConfig(precision="fp32", radix=r_div_fp32,
                            extraction="digit_extract", recurrence="tied"),
                            overrides={op: dict(precision="fp32", radix=r_div_fp32,
                                                extraction="digit_extract", recurrence="tied")
                                       for op in OC.ALL_OPS} | {
                                "MUL": dict(precision="fp32", radix=256,
                                            extraction="digit_extract", recurrence="tied")},
                            looped_transformer=True)
g_fp32_loop = S.account_opconfig(cfg_fp32_loop)
out["fp32_limb"] = {
    "config": f"fp32 digit-extract, DIV radix {r_div_fp32} (max-safe), MUL radix 256 (8-bit limbs)",
    "max_safe_radix_DIV_fp32": r_div_fp32,
    "standard_ff_unrolled": {
        "hidden": g_fp32_ff.hidden, "intermediate": g_fp32_ff.intermediate,
        "stored_layers": g_fp32_ff.stored_layers, "applied_depth": g_fp32_ff.applied_depth,
        "summed_unrolled_depth": sud32, "per_family": per_fam32,
        "precision_set": g_fp32_ff.precision_set,
        "fits_stock_0_5b": g_fp32_ff.fits_stock_0_5b, "binding": g_fp32_ff.binding,
        "params_estimate": g_fp32_ff.params_estimate,
    },
    "looped_UT": {
        "hidden": g_fp32_loop.hidden, "intermediate": g_fp32_loop.intermediate,
        "stored_layers": g_fp32_loop.stored_layers, "applied_depth": g_fp32_loop.applied_depth,
        "fits_stock_0_5b": g_fp32_loop.fits_stock_0_5b, "binding": g_fp32_loop.binding,
    },
}
# MUL 8-bit-limb depth cross-check
out["fp32_limb"]["mul_limb_out_limbs"] = 8  # 64-bit product = 8 base-256 limbs

# ============================================================ JOINT FitConstraints solve (KV etc)
def joint(name, cfg, target_hidden, target_inter, target_layers):
    c = S.FitConstraints(max_layers=target_layers, max_hidden=target_hidden,
                         max_intermediate=target_inter, seq_len=2048, batch=1)
    r = S.solve_opconfig(cfg, c)
    return {"fits": r.fits, "binding": r.binding_constraint, "relax": r.relax_axis,
            "n_layers_kv (applied)": r.n_layers_kv, "kv_bytes": r.kv_bytes,
            "stored": r.geometry.stored_layers, "hidden": r.geometry.hidden,
            "inter": r.geometry.intermediate, "summary": r.summary()}
st05 = S.STOCK_TARGETS["stock-0.5b"]
out["joint_0.5b"] = {
    "minflop_fp64_UT": joint("mf_ut", mp, st05.hidden, st05.intermediate, st05.layers),
    "minflop_fp64_stdFF": joint("mf_ff", OC.force_standard_feedforward(mp),
                                st05.hidden, st05.intermediate, st05.layers),
    "fp32_limb_stdFF": joint("fp32_ff", cfg_fp32, st05.hidden, st05.intermediate, st05.layers),
    "fp32_limb_UT": joint("fp32_ut", cfg_fp32_loop, st05.hidden, st05.intermediate, st05.layers),
    "golden_default": joint("golden", OC.DEFAULT, st05.hidden, st05.intermediate, st05.layers),
}

# ============================================================ min_kv_precision frontier
kvc = S.FitConstraints(seq_len=2048, batch=1)
kvr = S.min_kv_precision(kvc, mode="natural", objective="total")
out["min_kv_precision"] = {
    "best_precision": kvr.best_precision, "mode": kvr.mode, "objective": kvr.objective,
    "seq_len": kvr.seq_len, "batch": kvr.batch,
    "frontier": [{"prec": r.precision, "bytes_per_elem": r.bytes_per_elem,
                  "radixDIV": r.max_safe_radix_div, "applied": r.applied_depth,
                  "stored": r.stored_layers, "kv_bytes": r.kv_bytes,
                  "param_bytes": r.param_bytes, "total_bytes": r.total_bytes}
                 for r in kvr.frontier],
}

# smallest-stock host fit: check each machine against 0.5b/1.5b/7b depth+width
def fits_stock(hidden, inter, stored, tgt):
    t = S.STOCK_TARGETS[tgt]
    return {"fits": hidden <= t.hidden and inter <= t.intermediate and stored <= t.layers,
            "hidden_ok": hidden <= t.hidden, "inter_ok": inter <= t.intermediate,
            "depth_ok": stored <= t.layers,
            "caps": {"hidden": t.hidden, "inter": t.intermediate, "layers": t.layers}}
out["host_fit_check"] = {
    "minflop_UT (stored=6)": {t: fits_stock(g_mp_looped.hidden, g_mp_looped.intermediate,
                                            g_mp_looped.stored_layers, t)
                              for t in ("stock-0.5b","stock-1.5b","stock-7b")},
    "minflop_stdFF (stored=%d)"%g_mp_ff.stored_layers:
        {t: fits_stock(g_mp_ff.hidden, g_mp_ff.intermediate, g_mp_ff.stored_layers, t)
         for t in ("stock-0.5b","stock-1.5b","stock-7b")},
    "fp32_limb_stdFF (stored=%d)"%g_fp32_ff.stored_layers:
        {t: fits_stock(g_fp32_ff.hidden, g_fp32_ff.intermediate, g_fp32_ff.stored_layers, t)
         for t in ("stock-0.5b","stock-1.5b","stock-7b")},
    "golden (stored=%d)"%g.stored_layers:
        {t: fits_stock(g.hidden, g.intermediate, g.stored_layers, t)
         for t in ("stock-0.5b","stock-1.5b","stock-7b")},
}

print(json.dumps(out, indent=2, default=str))
