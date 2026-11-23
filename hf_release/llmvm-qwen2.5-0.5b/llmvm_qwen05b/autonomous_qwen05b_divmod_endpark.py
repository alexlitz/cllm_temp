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
_spec = importlib.util.spec_from_file_location("llmvm_qwen05b.autonomous_qwen05b_divmod",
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


def build(device=None, verbose=False, phasecomp=True):
    vm = _DIVMOD.build(device=None, verbose=verbose)
    vm.end_parks = _anchor_parks_on_end(vm)
    assert len(vm.end_parks) >= 6, vm.end_parks
    if phasecomp:
        _PC.compile_phase_compensation(vm, _DIVMOD)
    if device:
        vm.model.to(device)
    return vm
