"""DIV/MOD + END-anchored parking + positional phase compensation.

Every "dead query parks on BOS" mechanism in the base (bos_park, the bytecopy
/ wacopy / arith-gather parks, the marker-row park) puts its park score on
rope pair 21 against the single BOS key at position 0.  That score is
gain^2 * cos(theta_21 * position): it decays with ABSOLUTE position and
crosses zero at pi / (2 theta_21) = 13,603 tokens, after which the park is an
anti-park.  The 1,096-corpus wall (all 26 non-passes at steps 357-360,
~12.5k positions) is this lane; scaling the gain (the park x10 experiment)
cannot move a zero crossing.

Re-anchor: make every frame's END token an equivalent park key.  A query
then always has a park target at most one frame (<= 35 tokens) behind it,
where cos ~ 1 at any absolute position.  Implemented post-build by copying
K[lane 21, MID_BOS] to K[lane 21, MID_END] in every (layer, kv group) that
has a park.  No query-side change, no new channels, no frame-format change.

Phase compensation is kept: it addresses the separate key-AGE decay of the
CAM content pairs (750 fails at step 274 without it).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_SOURCE = Path(__file__).with_name("autonomous_qwen05b_divmod.py")
_spec = importlib.util.spec_from_file_location("c4_min.autonomous_qwen05b_divmod",
                                               _SOURCE)
_DIVMOD = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _DIVMOD
_spec.loader.exec_module(_DIVMOD)

import torch  # noqa: E402
from . import autonomous_phase_compensation as _PC  # noqa: E402

PARK_LANE = 21


def __getattr__(name):
    return getattr(_DIVMOD, name)


def _anchor_parks_on_end(vm):
    model, B = vm.model, vm.B
    bos = B.MID[0] + _DIVMOD.MID_NAMES.index("BOS")
    end = B.MID[0] + _DIVMOD.MID_NAMES.index("END")
    patched = []
    with torch.no_grad():
        for index, layer in enumerate(model.model.layers):
            k = layer.self_attn.k_proj.weight
            for group in range(k.shape[0] // 64):
                row = group * 64 + PARK_LANE
                gain = float(k[row, bos])
                if gain != 0.0:
                    assert float(k[row, end]) == 0.0, (index, group)
                    k[row, end] = gain
                    patched.append((index, group, gain))
    return patched


# v1 = the first released weights (state-dict sha256 5bccf8bb...ee09).
# v2 = v1 + four construction-derived fixes (docs/REBUILD_05B_V2.md):
#   1. memory-row flags from the emitted MEM marker (step-2 STK zero-read),
#   2. phase-compensation spline over every position the config admits,
#   3. every frame's END row is a zero-value memcam sink,
#   4. divide step units at the smallest gain whose OFF gates are exact fp32 zeros, and an
#      L2 operand setup whose products are exact in every summation order (GPU/COO fix).
#   5. the instruction-fetch CAM RoPE-compensated like the memory CAM (fetch reach 32,767).
#      plus a ROLE veto on the instruction-entry flag (no generated row is a fetch key).
# v3 (opt-in candidate, docs/REBUILD_05B_V3.md) = v2 + the memcam recency re-derivation
#   (autonomous_qwen05b_v3_fixes.apply_memcam_recency_v3): exact hits beat the zero sink at
#   every age up to the horizon; and four prompt-entry relays stop reading the shared gate lane
#   (apply_prompt_relay_gate_fix): fetch keys are exact at every prompt position <= 32,767.
# v4 (candidate, docs/REBUILD_05B_V4_DIVIDE.md) = v3 + the order-free exact radix-16 divide 'v4b'
#   (integer-offset steps, clamped candidate residue, IMM_ENT clear, two-layer MOD decoder into
#   ARITH_BITS): every divide accumulator is exact in every fp32 summation order.
V1_HORIZON = 20000
# Research tree: LLMVM_05B_VERSION selects the default for tools that call build() without
# arguments (proof extractors, provenance checks); unset = 2.  The vendored package
# (hf_release/llmvm-qwen2.5-0.5b, tools/vendor.py) pins its own default instead.
import os as _os  # noqa: E402
DEFAULT_VERSION = int(_os.environ.get('LLMVM_05B_VERSION', '2'))
# Divide construction (opt-in research switch, independent of `version`):
#   'v2' = the radix-16 divide of v1/v2/v3 (paired-SiLU half-integer steps);
#   'v4' = integer-offset steps + clamped candidate high residue + IMM_ENT clear
#          (c4_min/divide_radix16_v4.py, docs/REBUILD_05B_V4_DIVIDE.md);
#   'v4b' = v4 + a two-layer MOD decoder writing ARITH_BITS only (all remainder bits ready at
#          L22, emitted by the base VM's own DIV path; the divide writes no VBIT lane and the
#          byte-2 scalar copy/decoder is gone).
# LLMVM_05B_DIVIDE=v4b switches the default for tools that call build() with no argument.
DEFAULT_DIVIDE = _os.environ.get("LLMVM_05B_DIVIDE", "v2")
# Order-certification fixes (opt-in over version 4, docs/REBUILD_05B_ORDER_GAPS.md,
# c4_min/autonomous_qwen05b_order_fixes.py): a comma list of
#   'mul'    = exact MUL (predicate enable, conjunction products, integer-offset digit banks);
#   'memkey' = exact memory-CAM key address phases (L0 MSEL[6..9,30..33], L3 G_MEME, L6 KCARRY,
#              L7 ADRB units re-expressed as conjunction predicates at the exact step gain);
#   'cmp'    = exact comparison enable NFLG (L8; docs/REBUILD_05B_V5_MUL.md §4.5).
# LLMVM_05B_FIXES switches the default for tools that call build() with no argument.
ORDER_FIXES = ("mul", "memkey", "cmp")
DEFAULT_FIXES = tuple(f for f in _os.environ.get("LLMVM_05B_FIXES", "").split(",") if f)


# Signed DIV/MOD (opt-in, docs/SIGNED_DIVMOD.md): build(version=4, signed_divmod=True) = v4 with
# c4.c's signed truncating DIV/MOD (magnitude setup at L2, NEG at L12, sign restore at L23)
# around the unchanged v4b unsigned divider.  LLMVM_SIGNED_DIVMOD=1 switches the default.
DEFAULT_SIGNED = _os.environ.get("LLMVM_SIGNED_DIVMOD", "0") == "1"


def build(device=None, verbose=False, phasecomp=True, version=DEFAULT_VERSION, divide=None,
          signed_divmod=None, fixes=None, v5_layout='v5c'):
    assert version in (1, 2, 3, 4, 5), version
    signed_divmod = DEFAULT_SIGNED if signed_divmod is None else bool(signed_divmod)
    assert not signed_divmod or version >= 4, "signed DIV/MOD is an option of version 4+"
    fixes = tuple(DEFAULT_FIXES if fixes is None else fixes)
    assert all(f in ORDER_FIXES for f in fixes), fixes
    assert not fixes or version >= 4, "the order-certification fixes are defined over version 4"
    if version >= 4:
        # v4 is defined as v3 + the v4b divide; any other divide on version 4 would be ambiguous.
        # v5 = v4 + the v5 fixes (same divide).
        assert divide in (None, "v4b"), divide
        divide = "v4b"
    divide = DEFAULT_DIVIDE if divide is None else divide
    assert divide in ("v2", "v4", "v4b"), divide
    assert divide == "v2" or version >= 2, "the v4 divide needs the v2 exact setup"
    from . import divide_radix16_feasibility as _R
    from . import autonomous_qwen05b_v2_fixes as _FX
    step_gain = 128 if version == 1 else _R.silu_exact_step_gain()
    vm = _DIVMOD.build(device=None, verbose=verbose, step_gain=step_gain, exact_setup=version >= 2,
                       divide=divide, signed=signed_divmod)
    vm.end_parks = _anchor_parks_on_end(vm)
    assert len(vm.end_parks) >= 6, vm.end_parks
    if phasecomp:
        # v2: the last position the stock config admits (max_position_embeddings - 1).
        horizon = V1_HORIZON if version == 1 else vm.model.config.max_position_embeddings - 1
        _PC.compile_phase_compensation(vm, _DIVMOD, horizon=horizon)
    if version >= 2:
        assert phasecomp
        _FX.apply_fetch_phase_compensation(vm, _DIVMOD, _PC)
        _FX.apply_instruction_entry_role_veto(vm, _DIVMOD)
        _FX.apply_mnp_sink_fix(vm, _DIVMOD)
        _FX.apply_end_sink(vm, _DIVMOD)
    if version >= 3:
        from . import autonomous_qwen05b_v3_fixes as _FX3
        _FX3.apply_memcam_recency_v3(vm, _DIVMOD)
        _FX3.apply_prompt_relay_gate_fix(vm, _DIVMOD)
    if version >= 5:
        # v5 (opt-in candidate, docs/REBUILD_05B_V5_UNBOUNDED.md): RoPE anchor readouts replace the
        # 1/N phase on generated rows (fetch query + memory CAM), memory CAM without recency.
        from . import autonomous_qwen05b_v5_fixes as _FX5
        _FX5.apply_v5(vm, _DIVMOD, v5_layout)   # 'v5c' (b64acf40) or 'v5f' (the I/O-composable layout)
    # Order-certification fixes (docs/REBUILD_05B_ORDER_GAPS.md) are applied last; they were
    # certified over version 4 (v4 / v4+fixes hashes are unaffected by this placement).
    if "mul" in fixes:
        from . import autonomous_qwen05b_order_fixes as _OF
        _OF.apply_exact_mul(vm, _DIVMOD)
    if "memkey" in fixes:
        from . import autonomous_qwen05b_order_fixes as _OF
        _OF.apply_exact_mem_key_phases(vm, _DIVMOD)
    if "cmp" in fixes:                    # research opt-in (docs/REBUILD_05B_V5_MUL.md §4.5)
        from . import autonomous_qwen05b_order_fixes as _OF
        _OF.apply_exact_cmp_enable(vm, _DIVMOD)
    vm.version = version
    vm.fixes = fixes
    vm.step_gain = step_gain
    if device:
        vm.model.to(device)
    return vm
