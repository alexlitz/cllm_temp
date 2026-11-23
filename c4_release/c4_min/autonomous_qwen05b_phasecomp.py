"""Isolated genuine-loop carrier with compiled positional phase correction."""
from . import autonomous_qwen05b as _BASE
from .autonomous_phase_compensation import compile_phase_compensation


def __getattr__(name):
    return getattr(_BASE, name)


def build(device=None, verbose=False):
    vm = _BASE.build(device=None, verbose=verbose)
    compile_phase_compensation(vm, _BASE)
    if device:
        vm.model.to(device)
    return vm
