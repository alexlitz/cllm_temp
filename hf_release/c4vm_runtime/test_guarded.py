#!/usr/bin/env python3
"""test_guarded.py -- prove the weight-guarded dispatcher is byte-exact on BOTH the
c4-VM weights (fast paths fire) and normal Qwen weights (dense fallback), and that
it NEVER produces wrong output on any weights.

Run:  PYTHONHASHSEED=0 python -m pytest hf_release/c4vm_runtime/test_guarded.py -q
  or: PYTHONHASHSEED=0 python hf_release/c4vm_runtime/test_guarded.py   (prints a report)

The tests assert, for every optimization:
  * on c4-VM-style weights: the guard PASSES (fast path) AND the fast output is
    L-inf == 0 vs the dense reference (byte-exact proof).
  * on normal (dense/random) weights: the guard DEGRADES to the dense base path
    AND the dense output is the correct un-optimized forward.
  * the dispatcher NEVER emits a wrong output: verify=True asserts L-inf==0 in
    both regimes; an unsound guard would trip the assert.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONHASHSEED", "0")

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_HF = os.path.dirname(_HERE)                       # hf_release/
_REPO = os.path.dirname(_HF)                        # c4_release/ (has c4_min)
for _p in (_HF, _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c4vm_runtime as R
from c4vm_runtime.guarded_dispatch import dense_swiglu
from c4vm_runtime.weights_fixtures import (
    c4_emit_block_hier, c4_emit_block_base, normal_qwen_block, stack_c4_hier,
)


# ------------------------------------------------------------------ helpers ----
def _linf(a, b):
    """L-inf(a,b); byte-exact means == 0.  torch.equal short-circuits the NaN-safe
    case (both paths ran the SAME arithmetic, so bit-identical incl any non-finite
    slot -> byte-exact); otherwise the fp L-inf.  The dispatcher's own verify=True
    uses the plain subtraction on the exact-integer c4-VM operands."""
    if a.shape == b.shape and torch.equal(a, b):
        return 0.0
    return float((a - b).abs().max()) if a.numel() else 0.0


# ============================================================== 1. COO gather ===
def test_coo_gather_c4_fast_byte_exact():
    x, G, U, D = c4_emit_block_hier()
    op = R.SparseCOOGather()
    dec = op.check(x, G, U, D)
    assert dec.use_fast, f"COO should fire on sparse c4 weights: {dec.reason}"
    out, dec = op.apply(x, G, U, D, verify=True)      # verify asserts L-inf==0
    assert _linf(out, dense_swiglu(x, G, U, D)) == 0.0


def test_coo_gather_normal_falls_back_correct():
    x, G, U, D = normal_qwen_block()
    op = R.SparseCOOGather()
    dec = op.check(x, G, U, D)
    assert not dec.use_fast, f"COO should degrade on dense weights: {dec.reason}"
    out, _ = op.apply(x, G, U, D, verify=True)
    assert _linf(out, dense_swiglu(x, G, U, D)) == 0.0


# ==================================================== 2. activation gather down ===
def test_activation_gather_c4_fast_byte_exact():
    x, G, U, D = c4_emit_block_hier()
    op = R.ActivationGatherDown()
    dec = op.check(x, G, U, D)
    assert dec.use_fast, f"activation-gather should fire (dead units): {dec.reason}"
    out, _ = op.apply(x, G, U, D, verify=True)
    assert _linf(out, dense_swiglu(x, G, U, D)) == 0.0


def test_activation_gather_normal_falls_back_correct():
    x, G, U, D = normal_qwen_block()
    op = R.ActivationGatherDown()
    dec = op.check(x, G, U, D)
    assert not dec.use_fast, f"no dead units on dense weights: {dec.reason}"
    out, _ = op.apply(x, G, U, D, verify=True)
    assert _linf(out, dense_swiglu(x, G, U, D)) == 0.0


# ================================================= 3. narrow byte-split (KEY) ===
def test_narrow_split_hier_fast_byte_exact():
    """On the HIER-split emit every down-row is bounded (<=2^24) -> narrow-exact."""
    x, G, U, D = c4_emit_block_hier()
    op = R.NarrowByteSplitEmit()
    dec = op.check(x, G, U, D)
    assert dec.use_fast, f"hier down-rows must be narrow-exact: {dec.reason}"
    assert dec.detail["down_row_peak"] <= R.FP32_EXACT_INT
    out, _ = op.apply(x, G, U, D, verify=True)
    assert _linf(out, dense_swiglu(x, G, U, D)) == 0.0


def test_narrow_split_base_falls_back_fullwidth():
    """On the BASE emit a -256 down-scale makes a down-row partial > 2^24 -> the
    narrow re-tile is fp32-fragile -> guard FAILS -> full-width reduction (correct).
    This is the weight-CHECK that makes hier-split not a gated flag."""
    x, G, U, D = c4_emit_block_base()
    op = R.NarrowByteSplitEmit()
    dec = op.check(x, G, U, D)
    assert not dec.use_fast, f"base emit must be flagged fp32-fragile: {dec.reason}"
    assert dec.detail["down_row_peak"] > R.FP32_EXACT_INT
    out, _ = op.apply(x, G, U, D, verify=True)         # full-width path, still exact
    assert _linf(out, dense_swiglu(x, G, U, D)) == 0.0


# ===================================================== 4. per-op-depth routing ===
def test_per_op_depth_c4_skips_dead_layers():
    x, layers, band = stack_c4_hier()
    op = R.PerOpDepthRouting()
    dec = op.check(x, layers, read_band=band)
    assert dec.use_fast and dec.detail["skip"], f"should skip dead layers: {dec.reason}"
    out, _ = op.apply(x, layers, verify=True, read_band=band)
    ref = op._fwd(x, layers, read_band=band)
    assert _linf(out, ref) == 0.0


def test_per_op_depth_normal_runs_all():
    torch.manual_seed(1)
    # small scale so the 6-layer stack stays numerically finite (a test-fixture
    # concern, not a dispatcher concern -- both paths run identical arithmetic).
    layers = [(torch.randn(64, 64) * 0.05, torch.randn(64, 64) * 0.05,
               torch.randn(64, 64) * 0.05) for _ in range(6)]
    x = torch.randn(4, 64) * 0.5
    band = list(range(16, 64))
    op = R.PerOpDepthRouting()
    dec = op.check(x, layers, read_band=band)
    assert not dec.use_fast, f"dense layers: none skippable: {dec.reason}"
    out, _ = op.apply(x, layers, verify=True, read_band=band)
    assert _linf(out, op._fwd(x, layers, read_band=band)) == 0.0


# ===================================================== 5. render-fold superinstr ===
def test_render_fold_probe_passes_and_byte_exact():
    if not R.HAVE_RENDER_FOLD:
        return
    op = R.RenderFoldSuperinstr()
    for name, fold, unfold, probes in R.render_macro_pairs():
        dec = op.check(fold, unfold, probe_inputs=probes)
        assert dec.use_fast, f"{name}: probe should pass (macro present): {dec.reason}"
        # take the macro on a real arg, verify it equals the unfolded loop
        a, b = probes[0]
        res, dec = op.apply(fold, unfold, (a, b), probe_inputs=probes, verify=True)
        assert res == unfold(a, b)


def test_render_fold_probe_fails_no_weights_uses_unfolded():
    """A model WITHOUT the fold weights: the probe compares fold==unfold where fold
    is a WRONG macro -> probe fails -> the unfolded loop runs (correct)."""
    op = R.RenderFoldSuperinstr()
    from c4vm_runtime.fast_paths import unfold_fixed_mul, FIXEDMUL_PROBES
    wrong_macro = lambda a, b: (a + b) & 0xFFFFFFFF     # a model that lacks the fold
    dec = op.check(wrong_macro, unfold_fixed_mul, probe_inputs=FIXEDMUL_PROBES)
    assert not dec.use_fast, "wrong/absent macro must fail the probe"
    a, b = FIXEDMUL_PROBES[0]
    res, _ = op.apply(wrong_macro, unfold_fixed_mul, (a, b),
                      probe_inputs=FIXEDMUL_PROBES)
    assert res == unfold_fixed_mul(a, b)                # ran the correct unfolded body


# ================================================= dispatcher: both regimes exact ===
def test_dispatcher_byte_exact_both_regimes():
    for tag, fx in (("c4-hier", c4_emit_block_hier), ("c4-base", c4_emit_block_base),
                    ("normal", normal_qwen_block)):
        x, G, U, D = fx()
        out, log = R.GuardedFFNDispatcher().run(x, G, U, D, verify=True)
        assert _linf(out, dense_swiglu(x, G, U, D)) == 0.0, tag
        assert log["_verified_linf"] == 0.0, tag


# ================================================================ report main ===
def _report():
    print("=" * 78)
    print("c4vm_runtime -- weight-guarded self-validating dispatcher: BOTH regimes")
    print("=" * 78)
    rows = [
        ("c4-VM  HIER emit (fast expected)", c4_emit_block_hier),
        ("c4-VM  BASE emit (narrow->full)", c4_emit_block_base),
        ("NORMAL qwen      (dense fallback)", normal_qwen_block),
    ]
    disp = R.GuardedFFNDispatcher()
    for tag, fx in rows:
        x, G, U, D = fx()
        out, log = disp.run(x, G, U, D, verify=True)
        linf = _linf(out, dense_swiglu(x, G, U, D))
        print(f"\n[{tag}]  dispatcher L-inf vs dense = {linf}")
        for k in ("sparse_coo_gather", "activation_gather_down",
                  "narrow_byte_split_emit"):
            d = log[k]
            print(f"    {k:<24} fast={str(d.use_fast):<5} | {d.reason} "
                  f"| check_flops={d.check_flops}")
    # per-op-depth
    x, layers, band = stack_c4_hier()
    dec = R.PerOpDepthRouting().check(x, layers, read_band=band)
    print(f"\n[per-op-depth c4 stack]  skip={dec.detail['skip']} "
          f"required={dec.detail['n_required']}  (fast={dec.use_fast})")
    # render fold
    print("\n[render-fold macro probes]")
    op = R.RenderFoldSuperinstr()
    for name, fold, unfold, probes in R.render_macro_pairs():
        dec = op.check(fold, unfold, probe_inputs=probes)
        print(f"    {name:<10} fast={str(dec.use_fast):<5} | {dec.reason}")
    print("\nALL dispatcher outputs L-inf == 0 vs the dense base (byte-exact both regimes).")


if __name__ == "__main__":
    # run the asserts, then print the report
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print()
    _report()
