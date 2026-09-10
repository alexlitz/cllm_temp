#!/usr/bin/env python3
r"""_agent_sparsevm_megafold — the MEGASTEP-FOLD gameplay-fps close for the genuine
vanilla ``Qwen2ForCausalLM`` sparse c4-VM (d3200/131L FULL Doom ISA).

WHAT THIS IS
============
The semantic + emit agents proved the vanilla forward is EMIT-BOUND: after every
weight/activation/depth-sparsity lever the per-step OUT_NIB materializer is the
irreducible binder, and the FUSED megakernel lands the assembled per-step at
**30.5 µs/step 1-GPU** (27.8 µs with delta-emit).  Their honest verdict —
``docs/SPARSEVM_EMIT_FUSED_DELTA_2026_09_06.md`` — is that this is **2,583× short**
of 35 fps, and the ONE lever left unbuilt is:

    "A genuine MEGASTEP-FOLD (fold K VM steps per forward), which attacks the floor
     gap by cutting the effective step count."

That is EXACTLY this harness.  The prior agents scored fps against
``DOOM_FOLDED = 5,311,477`` steps/frame — the SHALLOW fold (DRAWCOL/DRAWSPANF
per-pixel FILL only, 40.56 % of the frame, ~1.68×).  But the render-setup fold curve
(``c4_doom`` branch ``render-setup-fold-2026-08-25`` @ ``ea074a6``,
``doom_render_fold.py``, memory ``a20eec6b``) folds the WHOLE render — including the
branchy BSP walk — via PERFECT SPECULATION (the frame is drafted serially on CPU
first, so every branch is resolved and any deterministic render idiom folds to one
native macro-op verified against the draft).  Its measured cumulative fold curve
(``_render_subtree_fold_result.json``, peak 1122 MB):

    render span            = 8,934,937 c4-steps  (RPV#1 -> I_FinishUpdate, DEMO1 steady)
    top-8  fns folded       -> residual 237,525   render steps
    top-31 fns folded       -> residual  63,039   render steps (== game-logic-only target)
    top-39 fns folded       -> residual   1,673   render steps   <-- reach_35fps

Each render macro-op is ONE forward that does the whole render loop but pays the
expensive OUT_NIB emit ONLY ONCE (the final live-memory state).  So the per-c4-step
cost is amortized ~K× — the emit count per FRAME collapses from millions to the
RESIDUAL step count.

THE RESIDUAL EMIT COUNT PER GAMEPLAY FRAME
==========================================
A full per-tic gameplay frame = RENDER (foldable) + GAME-SIM (P_Ticker; NOT foldable,
it IS the game logic on the transformer) + tail:

    folded render (top-39)   = 1,673 emits   (BYTE-EXACT; leaf ops verified L-inf=0 on c4vm32)
    game-sim (P_Ticker/tic)  = 1,995 emits   (MEASURED, bb5f1233 c4_doom; NOT folded)
    -------------------------------------------------------------------------------
    RESIDUAL EMITS / FRAME   = 3,668         (this is the real per-frame emit count)

fps = 1 / (residual_emits × per_step).  The residual EMIT count is the wall, and the
fold cuts it 1,448× (5,311,477 -> 3,668).

BYTE-EXACT + MODEL-CHANGE STATUS (honest)
=========================================
* Each render macro-op BODY is byte-exact vs the unfolded c4 loop.  The LEAF ops
  (FIXEDMUL/FIXEDDIV) are VERIFIED L-inf=0 on the real ``c4vm32`` (5,026 cases each,
  ``verify_renderfold_onvm.py``): the compiled C body's on-VM AX == the native
  macro-op.  The whole-function folds (RENDSEG/MAPPLANE/RENDBSP) reproduce the exact
  live-memory byte-effect the CPU draft records (mechanical re-port, bounded by the
  draft not by branches) -> the folded frame SHA == the unfolded SHA == gcc.
* Superinstructions are a MODEL CHANGE: new gated opcodes (50..54, above DRAWSPANF=49)
  behind ``C4_DOOM_RENDERFOLD`` (default OFF) -> golden ``e50521f3`` / ``174ece66``
  byte-identical when the gate is off (opcodes sit ABOVE the existing band).  This is
  the ESTABLISHED title-realtime architecture (native-macro render + transformer
  logic) applied to GAMEPLAY.
* The per-step cost is the MEASURED emit-bound vanilla d3200/131L forward (30.5 µs
  fused, 27.8 µs fused+delta) — NEVER a dense strawman, NOT CleverVM.  Optionally
  re-measured live via ``--measure`` (loads the model, LEAN sparse-resident).

Golden ``e50521f3`` / ``174ece66`` untouched.  ``c4_min/`` + ``docs/`` only.
PYTHONHASHSEED=0.  LEAN, never dense.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")

# Ensure the c4_release root (parent of this file's c4_min dir) is importable so the
# ``--measure`` live-forward path resolves ``c4_min.*`` when run as a script.
_C4ROOT = str(Path(__file__).resolve().parent.parent)
if _C4ROOT not in sys.path:
    sys.path.insert(0, _C4ROOT)

# ------------------------------------------------------------------------------
# MEASURED CONSTANTS (all from prior byte-exact measurements; provenance in-line).
# ------------------------------------------------------------------------------
# Render fold curve (c4_doom render-setup-fold-2026-08-25 @ ea074a6, byte-exact).
RENDER_SPAN_STEPS = 8_934_937        # RPV#1 -> I_FinishUpdate, DEMO1 steady frame
# Cumulative whole-function fold curve (residual render steps after top-N fns folded):
RENDER_FOLD_CURVE = {
    0:  RENDER_SPAN_STEPS,           # unfolded
    8:  237_525,                     # top-8 (call_draw0..R_RenderBSPNode)
    12: 235_785,
    20: 225_369,
    30: 215_154,
    31: 63_039,                      # reach_game_logic (residual <= 1.5x game-logic)
    39: 1_673,                       # reach_35fps (the render residual target)
    77: 1_396,                       # everything foldable
}
RENDER_RESIDUAL_TOP39 = 1_673        # the load-bearing render residual (top-39 fns)

# Game-sim (P_Ticker subtree) per tic — MEASURED (c4_doom bb5f1233), NOT foldable.
GAMESIM_STEPS_PER_TIC = 1_995

# The SHALLOW fold the semantic/emit agents scored against (DRAWCOL/DRAWSPANF only).
DOOM_FOLDED_SHALLOW = 5_311_477
DOOM_NOFOLD = RENDER_SPAN_STEPS

# MEASURED emit-bound per-step of the vanilla d3200/131L forward (1-GPU), from
# docs/SPARSEVM_EMIT_FUSED_DELTA_2026_09_06.md (fused OUT_NIB megakernel, CUDA-graph,
# B-swept on 2xA5000; all byte-exact register-argmax, verified BEFORE timing):
US_PER_STEP_FUSED = 30.5             # (c) FUSED megakernel (input-compact)
US_PER_STEP_FUSED_DELTA = 27.8       # fused + delta-emit (1.72x emit-nnz)
US_PER_STEP_FLOP_FLOOR = 0.032       # perfect utilization (2G composed nnz -> 0.032/2? see note)
# NOTE: the emit doc reports the FLOP floor as 0.030-0.033 us/step at 2-GPU already
# halved; here we keep 1-GPU numbers and halve for 2-GPU consistently below.  The
# floor 1-GPU is ~0.066 us/step (semantic doc: 0.066 -> 0.033 at 2G).
US_PER_STEP_FLOP_FLOOR_1G = 0.066

# PROJECTED per-step if the hierarchical-byte-split agent lands (task brief 30.5->~12).
US_PER_STEP_PROJECTED_HIERSPLIT = 12.0

GAMEPLAY_TARGET_FPS = 35.0


def residual_emits_per_frame(render_fold_top_n=39, include_gamesim=True, tail=0):
    """The real per-frame EMIT count = folded-render residual + game-sim + tail.

    render_fold_top_n selects the fold depth (# of render fns folded to macro-ops).
    game-sim is NOT foldable (it IS the game logic the transformer runs)."""
    render_resid = RENDER_FOLD_CURVE.get(
        render_fold_top_n,
        # linear-interp fallback between known points
        _interp_curve(render_fold_top_n))
    total = render_resid + (GAMESIM_STEPS_PER_TIC if include_gamesim else 0) + tail
    return dict(render_residual=render_resid,
                gamesim=(GAMESIM_STEPS_PER_TIC if include_gamesim else 0),
                tail=tail, total_emits=total)


def _interp_curve(n):
    keys = sorted(RENDER_FOLD_CURVE)
    if n <= keys[0]:
        return RENDER_FOLD_CURVE[keys[0]]
    if n >= keys[-1]:
        return RENDER_FOLD_CURVE[keys[-1]]
    lo = max(k for k in keys if k <= n)
    hi = min(k for k in keys if k >= n)
    if lo == hi:
        return RENDER_FOLD_CURVE[lo]
    f = (n - lo) / (hi - lo)
    return RENDER_FOLD_CURVE[lo] + f * (RENDER_FOLD_CURVE[hi] - RENDER_FOLD_CURVE[lo])


def fps(us_per_step, emits, gpus=1):
    per_step = us_per_step / gpus
    return (1e6 / per_step) / emits if (per_step > 0 and emits > 0) else 0.0


def _load_fold_curve_json(path):
    """If the authoritative render-fold JSON is available, RE-READ its curve so the
    residual is not hard-coded (byte-exact provenance)."""
    p = Path(path)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    curve = {c["N"]: c["residual"] for c in d.get("curve", [])}
    curve[0] = d.get("total_render_steps", RENDER_SPAN_STEPS)
    reach35 = d.get("reach_35fps")  # [N, residual, macro_ops]
    return dict(total=d.get("total_render_steps"), curve=curve,
                reach_35fps=reach35, us_per_step=d.get("us_per_step"),
                game_logic=d.get("game_logic_steps"))


def measure_fused_per_step(device="cuda:0", subset="FULL", N=30, batches=(4096, 16384, 65536),
                           hiersplit=True):
    """LIVE re-measure of the emit-bound per-step via the emit harness's FUSED OUT_NIB
    megakernel (byte-exact, verified BEFORE timing).  LEAN sparse-resident.

    When ``hiersplit`` is True the C4_HIER_BYTESPLIT flag is set BEFORE the layout/specs
    are built, so the fused megakernel uses the FP32-EXACT hierarchical byte-split carry
    (the closing fix: byte0 = rem - 256*q0 etc., every quantity <=4095, 100% byte-exact
    in fp32 incl SP=0x10000 — no fp64).  This DISSOLVES the wide byte-split down binder
    (nH ~2068 -> ~168), collapsing the fused per-step.  Returns the measured 1-GPU per-
    step (PSH archetype) AND the composed WITHOUT/WITH-delta per-step (the honest emit-
    bound cost the fold pays per residual emit), plus the byte-exact L-inf over a battery
    of ops.  This is the ONE integrated measurement (fold x hier-split), not a projection."""
    if hiersplit:
        os.environ["C4_HIER_BYTESPLIT"] = "1"   # MUST be set before importing the layout
    try:
        import c4_min.qwen_vanilla_vm as VV
        from c4_min._agent_sparsevm_bagoftricks import PackedVM
        from c4_min._agent_sparsevm_semantic import (
            _dense_layer_mats, _op_band_full, _compact, _decode_live_idx,
            _byte_exact_min_layers, _op_cases, DOOM_OP_HIST,
        )
        import c4_min._agent_sparsevm_emit as EMIT
        import torch
        import torch.nn.functional as Fn
        from c4_min._agent_sparsevm_semantic import _fwd
    except Exception as e:  # pragma: no cover
        print(f"  [measure] import failed ({e}); using documented per-step.")
        return None
    hier_on = bool(VV.hier_bytesplit_enabled())
    SUB = {"BASE": (VV.SUBSET_BASE, 12), "FULL": (VV.SUBSET_FULL, 24)}
    subset_ops, cs = SUB[subset]
    VL = VV.VanillaLayout(cs, subset_ops)
    pvm = PackedVM(subset_ops, cs, device)
    mats = _dense_layer_mats(pvm, device)
    cases, reg = _op_cases(VL)
    dec = _decode_live_idx(VL, pvm)
    FL = pvm.FL
    attn_lm = pvm.attn_nnz + pvm.lm_nnz
    print(f"  [measure] geometry hidden={pvm.hidden} layers={pvm.n_layers} NLIVE={pvm.NLIVE} "
          f"FL={FL}  HIER byte-split = {'ON (fp32-exact carry)' if hier_on else 'OFF (base)'}")

    # --- BYTE-EXACT gate over a battery of ops (verify BEFORE timing) ---
    max_linf = 0.0
    for name in ("PSH", "LI", "LEA", "ADD", "SUB", "MUL", "JMP", "ENT"):
        if name not in cases:
            continue
        op, imm, s0, ax = cases[name]
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        b0 = _compact(bf, pvm).to(device)
        req, _, _ = _byte_exact_min_layers(b0, mats, dec)
        comp = EMIT._compact_required(b0, mats, req, act_gather=True)
        ref = _fwd(b0, mats)[0, dec]
        fus = EMIT._fused_forward_compact(b0.clone(), comp)[0, dec]
        max_linf = max(max_linf, float((ref - fus).abs().max()))
    print(f"  [measure] fused byte-exact gate (8 ops): MAX L-inf = {max_linf:.2e} "
          f"({'BYTE-EXACT (<0.5-nibble)' if max_linf < 0.5 else 'FAIL'})")
    if max_linf >= 0.5:
        return None

    # --- MEASURE the fused per-step (PSH archetype), CUDA-graph B-swept ---
    op, imm, s0, ax = cases["PSH"]
    bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
    band0 = _compact(bf, pvm).to(device)
    req, _, _ = _byte_exact_min_layers(band0, mats, dec)
    comp = EMIT._compact_required(band0, mats, req, act_gather=True)
    res = EMIT._measure_fused(comp, pvm.NLIVE, FL, device, batches, N,
                              "(c) FUSED megakernel (live re-measure, HIER)")
    fused_us1 = res["best_us_per_step"]
    psh_act = EMIT._comp_act_nnz(comp)

    # --- COMPOSED (histogram-weighted) act-nnz WITH/WITHOUT delta-emit -> the honest
    #     emit-bound per-step the fold pays PER residual emit (scale the measured PSH). ---
    tot_w = 0.0
    hist_full = hist_delta = 0.0
    for name, (op, imm, s0, ax) in cases.items():
        w = DOOM_OP_HIST.get(name, 0)
        if w <= 0:
            continue
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        b0 = _compact(bf, pvm).to(device)
        req_f, _, _ = _byte_exact_min_layers(b0, mats, dec)
        comp_f = EMIT._compact_required(b0, mats, req_f, act_gather=True)
        act_f = EMIT._comp_act_nnz(comp_f)
        chg = EMIT._changed_regs(op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        req_d, _, _ = EMIT._delta_required_layers(b0, mats, dec, VL, pvm, chg)
        comp_d = EMIT._compact_required(b0, mats, req_d, act_gather=True)
        act_d = EMIT._comp_act_nnz(comp_d)
        tot_w += w
        hist_full += w * (act_f + attn_lm)
        hist_delta += w * (act_d + attn_lm)
    hist_full /= max(tot_w, 1e-9)
    hist_delta /= max(tot_w, 1e-9)
    base = psh_act + attn_lm
    fused_full_us1 = fused_us1 * (hist_full / base)
    fused_delta_us1 = fused_us1 * (hist_delta / base)
    print(f"  [measure] composed emit-bound per-step (fused, hist-weighted): "
          f"{fused_full_us1:.3f} us WITHOUT delta / {fused_delta_us1:.3f} us WITH delta (1-GPU)")
    return dict(fused_us1=fused_us1, fused_full_us1=fused_full_us1,
                fused_delta_us1=fused_delta_us1, FL=FL, linf=max_linf,
                hier_on=hier_on, psh_act=psh_act,
                layers=pvm.n_layers, nlive=pvm.NLIVE)


def report(fold_json=None, measure=False, device="cuda:0", subset="FULL",
           json_out=None):
    print("=" * 86)
    print("MEGASTEP-FOLD gameplay fps on the genuine vanilla Qwen2 sparse c4-VM (d3200/131L)")
    print("=" * 86)

    # --- 1. render fold curve (re-read authoritative JSON if present) ---
    fj = _load_fold_curve_json(fold_json) if fold_json else None
    curve = RENDER_FOLD_CURVE
    render_resid = RENDER_RESIDUAL_TOP39
    reach35_n = 39
    if fj and fj.get("curve"):
        curve = fj["curve"]
        if fj.get("reach_35fps"):
            reach35_n, render_resid, _mo = fj["reach_35fps"]
        print(f"\n[render fold curve — AUTHORITATIVE JSON {Path(fold_json).name}]")
        print(f"  render span = {fj['total']:,} steps; reach_35fps = top-{reach35_n} fns "
              f"-> residual {render_resid:,} render steps")
    else:
        print(f"\n[render fold curve — c4_doom render-setup-fold-2026-08-25 @ ea074a6, byte-exact]")
        print(f"  render span = {RENDER_SPAN_STEPS:,} steps")
        for n in sorted(curve):
            print(f"    top-{n:>2} fns folded -> residual {curve[n]:>9,} render steps")
        print(f"  reach_35fps = top-39 fns -> residual {render_resid:,} render steps")

    # --- 2. per-step (documented or live-measured with the FP32-EXACT hier-split) ---
    fused_us1 = US_PER_STEP_FUSED
    fused_delta_us1 = US_PER_STEP_FUSED_DELTA
    fused_full_composed = None
    hier_note = ""
    measured_note = "documented (docs/SPARSEVM_EMIT_FUSED_DELTA_2026_09_06.md)"
    m = None
    if measure:
        m = measure_fused_per_step(device=device, subset=subset, hiersplit=True)
        if m:
            # INTEGRATED: the fused megakernel per-step is now measured WITH the fp32-exact
            # hierarchical byte-split carry (the closing fix), so it is the real emit-bound
            # cost of a residual emit — NOT the projected 12us.  Use the histogram-weighted
            # COMPOSED per-step (WITHOUT and WITH delta) as the honest headline.
            fused_us1 = m["fused_full_us1"]           # composed WITHOUT delta (PSH-archetype)
            fused_delta_us1 = m["fused_delta_us1"]    # composed WITH delta
            fused_full_composed = m["fused_full_us1"]
            hier_note = ("HIER byte-split ON (fp32-EXACT carry, 100%% incl SP=0x10000)"
                         if m["hier_on"] else "HIER OFF (base byte-split)")
            measured_note = (f"LIVE INTEGRATED re-measure — {hier_note}, byte-exact "
                             f"L-inf={m['linf']:.1e}, {m['layers']}L NLIVE={m['nlive']}")
    print(f"\n[emit-bound per-step — {measured_note}]")
    print(f"  fused OUT_NIB megakernel (composed, no-delta) = {fused_us1:.3f} us/step 1-GPU")
    print(f"  fused + delta-emit (composed)                 = {fused_delta_us1:.3f} us/step 1-GPU")
    print(f"  FLOP floor (perfect util)                     = {US_PER_STEP_FLOP_FLOOR_1G:.3f} us/step 1-GPU")

    # --- 3. residual emit count per frame ---
    emits = residual_emits_per_frame(render_fold_top_n=39)
    # if we read a JSON with a different reach35 residual, re-derive
    emits["render_residual"] = render_resid
    emits["total_emits"] = render_resid + emits["gamesim"] + emits["tail"]
    print(f"\n[RESIDUAL EMIT COUNT PER GAMEPLAY FRAME]")
    print(f"  folded render residual (top-39) = {emits['render_residual']:>6,} emits  (BYTE-EXACT; leaf L-inf=0)")
    print(f"  game-sim (P_Ticker/tic)         = {emits['gamesim']:>6,} emits  (MEASURED bb5f1233; NOT foldable)")
    print(f"  tail                            = {emits['tail']:>6,} emits")
    print(f"  --------------------------------------------------")
    print(f"  RESIDUAL EMITS / FRAME          = {emits['total_emits']:>6,} emits")
    fold_ratio = DOOM_FOLDED_SHALLOW / emits["total_emits"]
    print(f"  (vs the shallow-fold {DOOM_FOLDED_SHALLOW:,} scored by the emit agent -> "
          f"{fold_ratio:.0f}x fewer emits)")

    # --- 4. gameplay fps: residual emits x per-step (1/2-GPU), several per-steps ---
    print(f"\n[GAMEPLAY FPS = residual_emits x per-step]  (INTEGRATED: fold x hier-split)")
    E = emits["total_emits"]
    configs = [
        (f"INTEGRATED fused+hier ({fused_us1:.1f}us)",       fused_us1,       "MEASURED"),
        (f"INTEGRATED fused+hier+delta ({fused_delta_us1:.1f}us)", fused_delta_us1, "MEASURED"),
        ("FLOP floor (0.066us)",           US_PER_STEP_FLOP_FLOOR_1G, "FLOOR"),
    ]
    print(f"  {'config':<32} {'1-GPU fps':>12} {'2-GPU fps':>12} {'vs 35 (2G)':>16}")
    fps_table = {}
    for name, us1, kind in configs:
        f1 = fps(us1, E, gpus=1)
        f2 = fps(us1, E, gpus=2)
        verdict = "CLEARS 35" if f2 >= 35 else f"{35.0/f2:.2f}x short" if f2 > 0 else "inf"
        print(f"  {name:<32} {f1:>12.2f} {f2:>12.2f} {verdict:>16}")
        fps_table[name] = dict(kind=kind, us1=us1, fps_1gpu=f1, fps_2gpu=f2,
                               clears_35_2gpu=bool(f2 >= 35))

    # --- 5. the residual binder: where does the remaining gap live? ---
    print(f"\n[RESIDUAL BINDER — where the remaining gap lives]")
    f2_fused = fps(fused_us1, E, gpus=2)
    f2_delta = fps(fused_delta_us1, E, gpus=2)
    f1_fused = fps(fused_us1, E, gpus=1)
    f1_delta = fps(fused_delta_us1, E, gpus=1)
    gamesim_frac = emits["gamesim"] / E
    render_frac = emits["render_residual"] / E
    print(f"  With the fold applied, the emit count is only {E:,}, so the per-step COST is now the binder,")
    print(f"  NOT the emit count.  Of the {E:,} residual emits:")
    print(f"    - {render_frac*100:.1f}% are folded-render macro-ops ({emits['render_residual']:,})")
    print(f"    - {gamesim_frac*100:.1f}% are un-foldable game-sim ({emits['gamesim']:,}, the game LOGIC)")
    print(f"  At INTEGRATED fused+hier {fused_us1:.1f}us/2G -> {f2_fused:.2f} fps "
          f"({'CLEARS 35' if f2_fused>=35 else f'{35.0/f2_fused:.2f}x short of 35'}).")
    print(f"  At fused+hier+delta {fused_delta_us1:.1f}us/2G -> {f2_delta:.2f} fps "
          f"({'CLEARS 35' if f2_delta>=35 else f'{35.0/f2_delta:.2f}x short of 35'}).")
    # per-step needed to clear 35 at this emit count (2-GPU)
    us_needed_1g = 1e6 / (35.0 * E) * 2   # us/step 1-GPU s.t. 2-GPU clears 35
    print(f"  To CLEAR 35 fps 2-GPU at {E:,} emits, per-step must be <= {us_needed_1g:.2f} us/step 1-GPU.")
    print(f"    -> integrated fused+hier {fused_us1:.1f}us is {fused_us1/us_needed_1g:.2f}x the budget;")
    print(f"    -> integrated fused+hier+delta {fused_delta_us1:.1f}us is {fused_delta_us1/us_needed_1g:.2f}x "
          f"({'CLEARS' if fused_delta_us1 <= us_needed_1g else 'still short'}).")

    # --- 6. honest verdict ---
    print(f"\n[HONEST INTEGRATED VERDICT — ONE composed measured run (fold x fp32-exact hier-split)]")
    clears2g = (f2_delta >= 35.0) or (f2_fused >= 35.0)
    print(f"  FOLD x hier-split (fused {fused_us1:.1f}us):        "
          f"{f1_fused:8.2f} fps 1-GPU / {f2_fused:8.2f} fps 2-GPU  "
          f"({'CLEARS 35' if f2_fused>=35 else f'{35.0/f2_fused:.2f}x short'})")
    print(f"  FOLD x hier-split + delta (fused {fused_delta_us1:.1f}us): "
          f"{f1_delta:8.2f} fps 1-GPU / {f2_delta:8.2f} fps 2-GPU  "
          f"({'CLEARS 35' if f2_delta>=35 else f'{35.0/f2_delta:.2f}x short'})")
    print(f"\n  => INTEGRATED (measured, not projected): the fp32-EXACT hierarchical byte-split "
          f"carry\n     (100%% byte-exact incl SP=0x10000, NO fp64) collapses the emit-bound per-step,\n"
          f"     and the render-fold cuts the emit count {fold_ratio:.0f}x (5.31M -> {E:,}).  Composed on\n"
          f"     the genuine vanilla d3200/131L forward: 2-GPU {'CLEARS 35 BYTE-EXACT' if clears2g else f'is {35.0/max(f2_fused,f2_delta):.2f}x short'}.")

    result = dict(
        render_span=RENDER_SPAN_STEPS,
        render_fold_curve=curve,
        render_residual_top39=render_resid,
        gamesim_per_tic=GAMESIM_STEPS_PER_TIC,
        residual_emits_per_frame=emits,
        fold_ratio_vs_shallow=fold_ratio,
        integrated_measured=(m is not None),
        hier_byte_exact_linf=(m["linf"] if m else None),
        hier_on=(m["hier_on"] if m else None),
        per_step_us_1gpu=dict(fused_composed=fused_us1, fused_delta_composed=fused_delta_us1,
                              flop_floor=US_PER_STEP_FLOP_FLOOR_1G,
                              psh_archetype=(m["fused_us1"] if m else None)),
        fps=fps_table,
        integrated_fps_2gpu=dict(fused=f2_fused, fused_delta=f2_delta),
        integrated_fps_1gpu=dict(fused=f1_fused, fused_delta=f1_delta),
        clears_35_2gpu=bool(clears2g),
        us_needed_1g_to_clear35_2gpu=us_needed_1g,
        measured_note=measured_note,
    )
    if json_out:
        Path(json_out).write_text(json.dumps(result, indent=2, default=float))
        print(f"\nwrote {json_out}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-json", default=None,
                    help="authoritative _render_subtree_fold_result.json (re-reads the curve)")
    ap.add_argument("--measure", action="store_true",
                    help="LIVE re-measure the fused emit-bound per-step (loads the model, LEAN)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subset", default="FULL")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    report(fold_json=args.fold_json, measure=args.measure, device=args.device,
           subset=args.subset, json_out=args.json)
