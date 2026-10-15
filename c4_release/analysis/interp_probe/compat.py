"""Small shared shims (analysis-only)."""
from __future__ import annotations


def fits_nib_ax_ops(vm):
    """Replicates run_program's _nib_ax construction from _e2e_inline_bake_916."""
    from c4_min import isa
    from c4_min.qwen_full_vm import full32_enabled
    s = {isa.MUL, isa.DIV, isa.MOD}
    if vm.shift_via_mul:
        s |= {isa.SHIL} if False else {isa.SHL, isa.SHR}
    if full32_enabled():
        s |= {isa.OR, isa.XOR, isa.AND}
        s |= {isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE}
        s |= {isa.ADD, isa.SUB}
        s |= {isa.SHL, isa.SHR}
    return s
