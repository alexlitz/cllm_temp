"""Abstract store/read machine for the 0.5B frame protocol.

This is the formal object the compaction theorem is about.  It is a function
from a TOKEN CONTEXT (prompt + a list of 35-token frames, not necessarily the
full history) to the next tokens, built from exactly five read kinds:

  K1 PREV   fixed-distance reads of the tokens of the frame immediately before
            the current one IN THE CONTEXT STREAM (register carry: PC, AX, SP,
            BP, STK bytes), and of the current frame's own earlier tokens.
  K2 FETCH  the opcode/immediate of a frame, looked up in the prompt by the
            low 16 bits of the stream predecessor's PC.
  K3 MEM    a byte read at address a: the value of the most recent KEY for a
            in the context, else the zero sink.  Keys are made by frames:
              * real keys: a frame whose FETCHED opcode is a store exposes
                (MADDR+k -> MVAL byte k), k < 1 for SC else 4, from its own
                emitted tokens;
              * early keys: a frame whose fetched opcode is SI/SC exposes
                (stream-predecessor STK + k -> its own AX byte k);
            Sinks: BOS (zero), and row 33 of every frame whose fetched opcode
            is NOT a store, carrying that frame's own MVAL byte-3 token.
  K4 HALT   the token after a frame's END is HALT iff that frame's FETCHED
            opcode is HALT (so it depends on the frame before it).
  K5 POS    absolute position (phase compensation 1/N, park lanes).  It carries
            no machine state; it is a numeric side condition, not modelled.

A key frame is therefore fully determined by (its own tokens, the PC and STK
tokens of its stream predecessor, the program).  The machine deliberately
models MIS-fetched frames: after compaction a run head's predecessor is not
its true predecessor, and it is read with whatever opcode that PC names.

`Poison` is raised when a read would be decided by a non-zero sink or when an
opcode fetch has no matching program entry: the abstract machine refuses to
guess, so any such event counts as a counterexample.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

M32 = 0xFFFFFFFF
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from c4_min.isa import (LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV, LI, LC, SI, SC, PSH,  # noqa: E402
                        OR, XOR, AND, EQ, NE, LT, GT, LE, GE, SHL, SHR, ADD, SUB, MUL,
                        DIV, MOD, NOP, HALT)
STORE_OPS = frozenset({PSH, SI, SC, JSR, ENT})
SP_INIT = 0x10000


class Poison(Exception):
    pass


@dataclass(frozen=True)
class F:
    """Decoded frame tokens (exactly the information present in the context)."""
    pc: int
    ax: int
    sp: int
    bp: int
    stk: int
    mem: bool          # MEM marker token is MST
    maddr: int
    mval: int


SEED = F(0, 0, SP_INIT, SP_INIT, 0, False, 0, 0)


def fetch(code, pc) -> Optional[Tuple[int, int]]:
    """K2: program entry whose 16-bit index equals the low 16 PC bits."""
    idx = pc & 0xFFFF
    if idx < len(code):
        return code[idx]
    return None


def eff_op(code, ctx: List[F], k: int) -> Optional[int]:
    """Opcode the model computes for context frame k (k >= 1): fetched through
    the PC of the frame before it in the stream."""
    e = fetch(code, ctx[k - 1].pc)
    return None if e is None else e[0]


def read_byte(code, ctx: List[F], addr: int, early: Optional[Dict[int, int]] = None) -> int:
    """K3 over context ctx (ctx[0] is the seed frame).  `early` = early keys of
    the frame currently being generated (they are the most recent keys)."""
    addr &= M32
    if early is not None and addr in early:
        return early[addr]
    sink_nonzero = False
    for k in range(len(ctx) - 1, 0, -1):
        f = ctx[k]
        op = eff_op(code, ctx, k)
        if op is None:
            raise Poison(("fetch-miss for context frame", k))
        if op in STORE_OPS:
            width = 1 if op == SC else 4
            for j in range(width):                      # real keys (rows 30..33)
                if (f.maddr + j) & M32 == addr:
                    return (f.mval >> (8 * j)) & 0xFF
            if op in (SI, SC):                          # early keys (rows 6..9)
                for j in range(width):
                    if (ctx[k - 1].stk + j) & M32 == addr:
                        return (f.ax >> (8 * j)) & 0xFF
        else:
            if (f.mval >> 24) & 0xFF:
                sink_nonzero = True
    if sink_nonzero:
        raise Poison(("non-zero sink competes for unwritten address", addr))
    return 0


def read_word(code, ctx, addr, early=None) -> int:
    return sum(read_byte(code, ctx, addr + j, early) << (8 * j) for j in range(4))


def halt_after(code, ctx: List[F]) -> bool:
    """K4: is the token after the last frame's END a HALT?"""
    if len(ctx) < 2:
        return False
    op = eff_op(code, ctx, len(ctx) - 1)
    if op is None:
        raise Poison("fetch-miss on END row")
    return op == HALT


def _s(v):
    return v - (1 << 32) if v & 0x80000000 else v


def step(code, ctx: List[F]) -> F:
    """Next frame, from the context only (K1 + K2 + K3)."""
    P = ctx[-1]
    e = fetch(code, P.pc)
    if e is None:
        raise Poison("fetch-miss for the generated frame")
    op, imm = e
    pc, ax, sp, bp = (P.pc + 1) & M32, P.ax, P.sp, P.bp
    mrow = None
    early = None
    stk = None
    rd = lambda a: read_word(code, ctx, a)
    if op == IMM:
        ax = imm & M32
    elif op == LEA:
        ax = (bp + 4 * imm) & M32
    elif op == PSH:
        sp = (sp - 4) & M32
        mrow = (sp, ax)
        stk = ax
    elif op in (ADD, SUB, MUL, DIV, MOD, OR, XOR, AND, SHL, SHR, EQ, NE, LT, GT, LE, GE):
        v = P.stk                      # K1: previous frame's STK register tokens
        sp = (sp + 4) & M32
        a = ax
        if op == ADD: ax = v + a
        elif op == SUB: ax = v - a
        elif op == MUL: ax = v * a
        elif op == DIV: ax = v // a if a else 0
        elif op == MOD: ax = v % a if a else 0
        elif op == OR: ax = v | a
        elif op == XOR: ax = v ^ a
        elif op == AND: ax = v & a
        elif op == SHL: ax = (v << a) if a < 32 else 0
        elif op == SHR: ax = _s(v) >> min(a, 32)
        elif op == EQ: ax = int(v == a)
        elif op == NE: ax = int(v != a)
        elif op == LT: ax = int(_s(v) < _s(a))
        elif op == GT: ax = int(_s(v) > _s(a))
        elif op == LE: ax = int(_s(v) <= _s(a))
        elif op == GE: ax = int(_s(v) >= _s(a))
        ax &= M32
    elif op == LI:
        ax = rd(ax)
    elif op == LC:
        b = read_byte(code, ctx, ax)
        ax = (b if b < 128 else b - 256) & M32
    elif op in (SI, SC):
        addr = P.stk                   # K1: MADDR = previous STK register
        sp = (sp + 4) & M32
        width = 4 if op == SI else 1
        val = ax & (M32 if op == SI else 0xFF)
        mrow = (addr, val)
        early = {(addr + j) & M32: (ax >> (8 * j)) & 0xFF for j in range(width)}
    elif op == JMP:
        pc = imm & M32
    elif op == BZ:
        pc = imm & M32 if ax == 0 else pc
    elif op == BNZ:
        pc = imm & M32 if ax != 0 else pc
    elif op == JSR:
        sp = (sp - 4) & M32
        mrow = (sp, P.pc + 1 & M32)
        stk = (P.pc + 1) & M32
        pc = imm & M32
    elif op == ENT:
        sp = (sp - 4) & M32
        mrow = (sp, bp)
        if imm == 0:
            stk = bp                   # ENT_ZERO: STK = previous BP tokens
        bp = sp
        sp = (sp - 4 * imm) & M32
    elif op == ADJ:
        sp = (sp + 4 * imm) & M32
    elif op == LEV:
        sp = bp
        bp = rd(sp)
        pc = rd((sp + 4) & M32)
        sp = (sp + 8) & M32
    elif op in (NOP, HALT):
        pass
    else:
        raise NotImplementedError(op)
    if stk is None:
        stk = read_word(code, ctx, sp, early)
    if mrow is None:
        return F(pc, ax, sp, bp, stk, False, 0, 0)
    return F(pc, ax, sp, bp, stk, True, mrow[0] & M32, mrow[1] & M32)
