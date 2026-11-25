"""ISA-level self-emulation programs for llmvm-qwen2.5-0.5b (emulation kinds B and C).

Reuses the fp64/fp32 emulator body (hf_release/c4-vm-minflop/tests/test_selfemu.py:
_BODIES / _dispatch / _lit -- a complete interpreter of the compiler-ABI bytecode) and changes
only what the 0.5B's standalone adapter cannot run:
  * no malloc (MALC is an I/O syscall on the 0.5B): the op/imm tables and the emulated memory
    live at fixed machine addresses (pointer = integer constant);
  * no data segment, main() without parameters (the autonomous seed: SP = BP = 0x10000).
The emulated program sees the same compiler-ABI semantics as on the fp64 machine.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'hf_release/c4-vm-minflop'))
sys.path.insert(0, str(ROOT / 'hf_release/c4-vm-minflop/tests'))
from test_selfemu import _BODIES, _CMP, _POP, _dispatch, _lit, SRC, EXPECT, ALU_PROGRAMS  # noqa

# machine addresses of the emulator's three arrays (word-per-slot, like the fp64 emulator)
COP_BASE = 0x00100000
CIMM_BASE = 0x00200000
MEM_BASE = 0x00400000
LEAF_TOP = 0x19000           # emulated address-space top for a malloc-free program


def interpreter_for_code(instrs, mem_init, top: int = LEAF_TOP, bases=None):
    """Emulator C source (0.5B standalone adapter) for compiled ``instrs``/``mem_init``."""
    cop, cimm, mem = bases or (COP_BASE, CIMM_BASE, MEM_BASE)
    n = len(instrs)
    load = []
    for i, ins in enumerate(instrs):
        if int(ins.op) != 0:
            load.append(f"    cop[{i}] = {int(ins.op)};")
        if int(ins.imm) & 0xFFFFFFFF:
            load.append(f"    cimm[{i}] = {_lit(int(ins.imm))};")
    for a in sorted(mem_init or {}):
        if int(mem_init[a]) & 0xFFFFFFFF:
            load.append(f"    mem[{int(a)}] = {_lit(int(mem_init[a]))};")
    return f"""
int main() {{
    int *cop; int *cimm; int *mem;
    int pc; int sp; int bp; int ax; int running; int op; int imm; int t; int r; int b;
    cop = {cop}; cimm = {cimm}; mem = {mem};
{chr(10).join(load)}
    pc = 0; sp = {top}; bp = {top}; ax = 0; running = 1;
    while (running == 1) {{
        if (pc < 0) {{ running = 0; }} else {{ if (pc >= {n}) {{ running = 0; }} else {{
            op = cop[pc]; imm = cimm[pc]; pc = pc + 1;
            {_dispatch()}
        }} }}
    }}
    return ax;
}}
"""
