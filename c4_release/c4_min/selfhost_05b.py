"""Self-hosting on the 0.5B VM: program image, initial-memory section, start state.

docs/SELFHOST_05B.md.  Opt-in wrappers over the v2 builder; nothing here changes a weight.

* ``compiler_variant()``: the system-prompt compiler with its two I/O sites replaced by
  memory (source text read from ``SRC_IN`` = 0x1C000, result returned as a header
  {NCODE, CODE, NDATA, DATA} at ``OUT_HDR`` = 0x1F000).  Built from
  ``analysis/selfhost_05b/system_prompt_mem.c`` by the package's host compiler.
* ``image(...)``: the compiler-ABI image (argc/argv prologue, data segment at 0x10000,
  argv block at 0x18000) as a 0.5B program: a start stub that moves SP = BP to the ABI's
  0x400000, an initial-memory section, then the ABI prologue and the relocated code.

The initial-memory section is code: for every 4-byte-aligned word that holds a non-zero
initial byte, ``IMM addr; PSH; IMM word; SI``.  The model executes it like any other
instruction, so every initial byte reaches memory through a store frame the model emits
(and that the reference checks).  The values are program constants (immediates), not
host-computed state.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from . import isa

ROOT = Path(__file__).resolve().parents[1]           # c4_release/
PKG = ROOT.parent / "hf_release" / "c4-vm-minflop"
VARIANT_C = ROOT / "analysis" / "selfhost_05b" / "system_prompt_mem.c"
VARIANT_JSON = ROOT / "analysis" / "selfhost_05b" / "system_prompt_mem.json"

M32 = 0xFFFFFFFF
DATA_BASE = 0x10000
ARGV_BASE = 0x18000
SRC_IN = 0x1C000
OUT_HDR = 0x1F000
STACK_TOP = 0x400000
SEED_SP = 0x10000                       # the 0.5B seed frame's SP = BP
BRANCH_OPS = {isa.JMP, isa.JSR, isa.BZ, isa.BNZ}


def _pkg():
    if str(PKG) not in sys.path:
        sys.path.insert(0, str(PKG))
    import c4vm_minflop.compiler32 as C32
    import c4vm_minflop.abi as ABI
    return C32, ABI


def host_compile(source: str) -> Tuple[List[int], List[int]]:
    """The package's host compiler (compiler32): C source -> (packed words, data bytes)."""
    C32, _ = _pkg()
    bc, data = C32.compile_c(source, link_stdlib=True)
    return [int(w) & M32 for w in bc], [int(b) & 0xFF for b in (data or [])]


def compiler_variant(rebuild: bool = False) -> Tuple[List[int], List[int]]:
    if VARIANT_JSON.exists() and not rebuild:
        d = json.load(open(VARIANT_JSON))
        return d["code"], d["data"]
    words, data = host_compile(VARIANT_C.read_text())
    json.dump({"code": words, "data": data}, open(VARIANT_JSON, "w"))
    return words, data


def words_to_instrs(words: Sequence[int]) -> List[isa.Instr]:
    """Packed c4 words (op | imm24 << 8) -> isa.Instr, as the package loader does."""
    _, ABI = _pkg()
    ops = [w & 0xFF for w in words]
    imms = [((w >> 8) & 0xFFFFFF) - (1 << 24) if (w >> 8) & 0x800000 else (w >> 8) & 0xFFFFFF
            for w in words]
    return [isa.Instr(int(i.op), int(i.imm) & M32) for i in ABI.tag_syscalls(ops, imms, len(ops))]


def abi_memory(data: Sequence[int], argv: Sequence[bytes], extra: Optional[Dict[int, int]] = None
               ) -> Tuple[Dict[int, int], int, int]:
    """Initial memory of the compiler ABI as BYTES: data segment at DATA_BASE, argv block
    (strings + word pointer array, little-endian) at ARGV_BASE, plus ``extra`` bytes."""
    _, ABI = _pkg()
    mem: Dict[int, int] = {DATA_BASE + i: b & 0xFF for i, b in enumerate(data)}
    argv_mem, arr, argc = ABI._argv_data(list(argv))
    for a, v in argv_mem.items():
        if a >= arr:                                    # word cells (pointer array)
            for j in range(4):
                mem[a + j] = (v >> (8 * j)) & 0xFF
        else:
            mem[a] = v & 0xFF
    for a, v in (extra or {}).items():
        mem[a] = v & 0xFF
    return mem, arr, argc


def start_stub() -> List[isa.Instr]:
    """SP = BP = 0x10000 (seed frame)  ->  SP = BP = STACK_TOP.  ADJ moves SP to
    STACK_TOP + 4; ENT 0 pushes the old BP there and sets BP = SP = STACK_TOP.  The word
    at STACK_TOP (old BP) lies above the ABI stack and is never read by the program."""
    return [isa.Instr(isa.ADJ, ((STACK_TOP + 4 - SEED_SP) // 4) & M32), isa.Instr(isa.ENT, 0)]


def init_section(mem: Dict[int, int]) -> List[isa.Instr]:
    out: List[isa.Instr] = []
    for w in sorted({a & ~3 for a, v in mem.items() if v}):
        val = sum((mem.get(w + j, 0) & 0xFF) << (8 * j) for j in range(4))
        out += [isa.Instr(isa.IMM, w & M32), isa.Instr(isa.PSH, 0),
                isa.Instr(isa.IMM, val), isa.Instr(isa.SI, 0)]
    return out


def image(words: Sequence[int], data: Sequence[int], argv: Sequence[bytes] = (b"cc",),
          extra_mem: Optional[Dict[int, int]] = None) -> Tuple[List[isa.Instr], Dict[int, int], dict]:
    """0.5B program for a compiler-ABI image.  Returns (code, initial memory bytes, info)."""
    mem, arr, argc = abi_memory(data, argv, extra_mem)
    stub = start_stub()
    init = init_section(mem)
    pro = [isa.Instr(isa.IMM, argc & M32), isa.Instr(isa.PSH, 0),
           isa.Instr(isa.IMM, arr & M32), isa.Instr(isa.PSH, 0)]
    pre = stub + init + pro
    body = [isa.Instr(i.op, (int(i.imm) + len(pre)) & M32) if i.op in BRANCH_OPS else i
            for i in words_to_instrs(words)]
    info = dict(stub=len(stub), init=len(init), prologue=len(pro), body=len(body),
                init_words=len(init) // 4, init_bytes=sum(1 for v in mem.values() if v))
    return pre + body, mem, info


def compiler_image(source: str, argv: Sequence[bytes] = (b"cc",)):
    """The memory-I/O compiler with ``source`` (stdlib linked as the package does) placed
    NUL-terminated at SRC_IN."""
    sys.path.insert(0, str(PKG))
    from c4vm_minflop.api import link_stdlib
    text = link_stdlib(source).encode() + b"\0"
    words, data = compiler_variant()
    extra = {SRC_IN + i: b for i, b in enumerate(text)}
    return image(words, data, argv, extra)


# ------------------------------------------------------------------ reference ----
def ref_stream(code: Sequence[isa.Instr], max_steps: int, sp0: int = SEED_SP
               ) -> Iterator[dict]:
    """Streaming byte-memory reference with the exact semantics of
    byte_memory_oracle_divmod.byte_ref_steps (asserted equal on prefixes in the tests).
    Yields one dict per step: pc, ax, sp, bp, stk, mrow, op, halt, ipc (executed index),
    width (store width)."""
    mem: Dict[int, int] = {}
    M = M32

    def rw(a):
        return (mem.get(a & M, 0) | mem.get((a + 1) & M, 0) << 8 | mem.get((a + 2) & M, 0) << 16
                | mem.get((a + 3) & M, 0) << 24)

    def ww(a, v):
        for j in range(4):
            mem[(a + j) & M] = (v >> (8 * j)) & 255

    sp = bp = sp0
    ax = pc = 0
    n = 0
    ncode = len(code)
    while 0 <= pc < ncode and n < max_steps:
        n += 1
        ins = code[pc]
        op, imm, i = ins.op, ins.imm, pc
        pc = i + 1
        mrow = None
        width = 0
        if op == isa.IMM:
            ax = imm & M
        elif op == isa.LEA:
            ax = (bp + 4 * imm) & M
        elif op == isa.PSH:
            sp = (sp - 4) & M; ww(sp, ax); mrow = (sp, ax); width = 4
        elif op in (isa.ADD, isa.SUB, isa.DIV, isa.MOD, isa.MUL, isa.SHL, isa.SHR,
                    isa.OR, isa.XOR, isa.AND, isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE):
            v = rw(sp); sp = (sp + 4) & M
            if op == isa.ADD:
                ax = (v + ax) & M
            elif op == isa.SUB:
                ax = (v - ax) & M
            elif op == isa.DIV:
                ax = 0 if ax == 0 else v // ax
            elif op == isa.MOD:
                ax = 0 if ax == 0 else v % ax
            elif op == isa.MUL:
                ax = (v * ax) & M
            elif op == isa.SHL:
                ax = 0 if ax >= 32 else (v << ax) & M
            elif op == isa.SHR:
                s = v - (1 << 32) if v & 0x80000000 else v
                ax = (s >> min(ax, 32)) & M
            elif op == isa.OR:
                ax = v | ax
            elif op == isa.XOR:
                ax = v ^ ax
            elif op == isa.AND:
                ax = v & ax
            else:
                sv = v - (1 << 32) if v & 0x80000000 else v
                sa = ax - (1 << 32) if ax & 0x80000000 else ax
                r = {isa.EQ: v == ax, isa.NE: v != ax, isa.LT: sv < sa, isa.GT: sv > sa,
                     isa.LE: sv <= sa, isa.GE: sv >= sa}[op]
                ax = 1 if r else 0
        elif op == isa.LI:
            ax = rw(ax)
        elif op == isa.LC:
            b = mem.get(ax, 0)
            ax = (b if b < 128 else b - 256) & M
        elif op == isa.SI:
            a = rw(sp); sp = (sp + 4) & M; ww(a, ax); mrow = (a, ax); width = 4
        elif op == isa.SC:
            a = rw(sp); sp = (sp + 4) & M; mem[a] = ax & 0xFF; mrow = (a, ax & 0xFF); width = 1
        elif op == isa.JMP:
            pc = imm
        elif op == isa.BZ:
            pc = imm if ax == 0 else pc
        elif op == isa.BNZ:
            pc = imm if ax != 0 else pc
        elif op == isa.JSR:
            sp = (sp - 4) & M; ww(sp, (i + 1) & M); pc = imm; mrow = (sp, (i + 1) & M); width = 4
        elif op == isa.ENT:
            sp = (sp - 4) & M; ww(sp, bp); mrow = (sp, bp); width = 4
            bp = sp; sp = (sp - 4 * imm) & M
        elif op == isa.ADJ:
            sp = (sp + 4 * imm) & M
        elif op == isa.LEV:
            sp = bp; bp = rw(sp); pc = rw((sp + 4) & M); sp = (sp + 8) & M
        elif op == isa.NOP:
            pass
        elif op == isa.HALT:
            yield dict(pc=pc & M, ax=ax, sp=sp, bp=bp, stk=rw(sp), mrow=mrow, op=op, halt=1,
                       ipc=i, width=0)
            ref_stream.memory = mem
            return
        else:
            raise NotImplementedError(f"op {isa.NAMES.get(op, op)} not wired on the 0.5B")
        yield dict(pc=pc & M, ax=ax, sp=sp, bp=bp, stk=rw(sp), mrow=mrow, op=op, halt=0,
                   ipc=i, width=width)
    ref_stream.memory = mem


def read_result(mem: Dict[int, int]) -> Tuple[List[int], List[int]]:
    """Decode the compiler variant's result header from a byte memory."""
    def rw(a):
        return sum(mem.get(a + j, 0) << (8 * j) for j in range(4))
    ncode, cptr, ndata, dptr = (rw(OUT_HDR + 4 * k) for k in range(4))
    return [rw(cptr + 4 * k) for k in range(ncode)], [mem.get(dptr + k, 0) for k in range(ndata)]
