"""CPU-only C4 oracle with byte-coherent 32-bit memory."""
from __future__ import annotations
from typing import Dict, List
from . import isa

SP_INIT = 0x10000
CMP_OPS = {isa.EQ,isa.NE,isa.LT,isa.GT,isa.LE,isa.GE}
# DIV/MOD semantics: unsigned floor (the default 0.5B builds) or, with
# LLMVM_SIGNED_DIVMOD=1, c4.c's signed truncating division (the opt-in
# build(version=4, signed_divmod=True); docs/SIGNED_DIVMOD.md).
import os as _os
SIGNED_DIVMOD = _os.environ.get("LLMVM_SIGNED_DIVMOD", "0") == "1"


def divmod_word(op, value, ax, signed=None):
    """DIV/MOD of two 32-bit words; 0 for ax == 0 (both semantics)."""
    signed = SIGNED_DIVMOD if signed is None else signed
    if ax == 0:
        return 0
    if not signed:
        return value // ax if op == isa.DIV else value % ax
    sv = value - (1 << 32) if value & 0x80000000 else value
    sa = ax - (1 << 32) if ax & 0x80000000 else ax
    q = abs(sv) // abs(sa)
    q = -q if (sv < 0) != (sa < 0) else q
    return (q if op == isa.DIV else sv - q * sa) & 0xFFFFFFFF

def byte_ref_steps(code: List[isa.Instr], max_steps: int = 4096) -> List[dict]:
    """Independent little-endian byte-memory oracle, evaluated after model execution.

    Every byte address wraps modulo2**32. Missing bytes are independently zero.
    No tensor, model channel, token codec, or generated token is consulted.
    """
    M = 0xFFFFFFFF
    mem: Dict[int, int] = {}
    def read_word(address):
        return sum(mem.get((address+j)&M,0) << (8*j) for j in range(4))

    def write_word(address,value):
        for j in range(4):
            mem[(address+j)&M] = (value >> (8*j)) & 255

    sp = bp = SP_INIT
    ax = pc = 0
    steps: List[dict] = []
    n = 0
    while 0 <= pc < len(code) and n < max_steps:
        n += 1
        ins = code[pc]
        op, imm, i = ins.op, ins.imm, pc
        pc = i + 1
        mrow = None
        if op == isa.IMM:
            ax = imm & M
        elif op == isa.LEA:
            ax = (bp + 4 * imm) & M
        elif op == isa.PSH:
            sp = (sp - 4) & M
            write_word(sp, ax & M)
            mrow = (sp, ax & M)
        elif op in (isa.ADD, isa.SUB):
            v = read_word(sp)
            sp = (sp + 4) & M
            ax = (v + ax) & M if op == isa.ADD else (v - ax) & M
        elif op in (isa.DIV,isa.MOD):
            value = read_word(sp)
            sp = (sp + 4) & M
            ax = divmod_word(op, value, ax)
        elif op in (isa.MUL, isa.SHL, isa.SHR):
            value = read_word(sp)
            sp = (sp + 4) & M
            count = ax & M
            if op == isa.MUL:
                ax = (value * ax) & M
            elif op == isa.SHL:
                ax = 0 if count >= 32 else (value << count) & M
            else:
                signed = value - (1 << 32) if value & 0x80000000 else value
                ax = (signed >> min(count,32)) & M
        elif op in (isa.OR, isa.XOR, isa.AND):
            v = read_word(sp)
            sp = (sp + 4) & M
            ax = {isa.OR: v | ax, isa.XOR: v ^ ax, isa.AND: v & ax}[op] & M
        elif op in CMP_OPS:
            v = read_word(sp)
            sp = (sp + 4) & M
            av = ax & M
            sv = v - (1 << 32) if v & 0x80000000 else v
            sax = av - (1 << 32) if av & 0x80000000 else av
            r = {isa.EQ: v == av, isa.NE: v != av, isa.LT: sv < sax,
                 isa.GT: sv > sax, isa.LE: sv <= sax, isa.GE: sv >= sax}[op]
            ax = 1 if r else 0
        elif op == isa.LI:
            ax = read_word(ax)
        elif op == isa.LC:
            value = mem.get(ax, 0)
            ax = (value if value < 128 else value-256) & M
        elif op in (isa.SI, isa.SC):
            addr = read_word(sp)
            sp = (sp + 4) & M
            value = ax & (M if op == isa.SI else 0xFF)
            if op == isa.SI:
                write_word(addr,value)
            else:
                mem[addr] = value
            mrow = (addr, value)
        elif op == isa.JMP:
            pc = imm
        elif op == isa.BZ:
            pc = imm if ax == 0 else pc
        elif op == isa.BNZ:
            pc = imm if ax != 0 else pc
        elif op == isa.JSR:
            sp = (sp - 4) & M
            write_word(sp, (i + 1) & M)
            pc = imm
            mrow = (sp, (i + 1) & M)
        elif op == isa.ENT:
            sp = (sp - 4) & M
            write_word(sp, bp & M)
            mrow = (sp, bp & M)
            bp = sp
            sp = (sp - 4 * imm) & M
        elif op == isa.ADJ:
            sp = (sp + 4 * imm) & M
        elif op == isa.LEV:
            sp = bp
            bp = read_word(sp)
            pc = read_word((sp + 4) & M)
            sp = (sp + 8) & M
        elif op == isa.NOP:
            pass
        elif op == isa.HALT:
            steps.append(dict(pc=pc & M, ax=ax & M, sp=sp & M, bp=bp & M,
                              stk=read_word(sp), mrow=mrow, op=op, halt=1))
            return steps
        else:
            raise NotImplementedError(f"op {isa.NAMES.get(op, op)} not wired")
        steps.append(dict(pc=pc & M, ax=ax & M, sp=sp & M, bp=bp & M,
                          stk=read_word(sp), mrow=mrow, op=op, halt=0))
    return steps

