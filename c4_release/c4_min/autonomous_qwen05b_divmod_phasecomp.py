"""DIV/MOD variant + compiled positional phase compensation.

Chains the strict-frame divmod build (autonomous_qwen05b_divmod) with the
token-derived position correction (autonomous_phase_compensation): the long
corpus traces (350+ steps / 12k+ positions) drift the CAM's slow-pair address
phases, which the spline correction removes.  Channel 894 is the reserved
single scalar (893 + 1 = 894 of 896); FFN L8/L9/L10 headroom measured at
2642/4064/3762 free vs the +16/+906/+160 the compensation needs.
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

from . import autonomous_phase_compensation as _PC  # noqa: E402


def __getattr__(name):
    return getattr(_DIVMOD, name)


def build(device=None, verbose=False):
    vm = _DIVMOD.build(device=None, verbose=verbose)
    _PC.compile_phase_compensation(vm, _DIVMOD)
    if device:
        vm.model.to(device)
    return vm
