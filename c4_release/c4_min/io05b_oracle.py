"""Reference VM + token-stream serialiser for the 0.5B I/O build (docs/IO_05B.md).

Pure Python on ints.  Extends ``byte_memory_oracle_divmod.byte_ref_steps`` (byte-coherent
32-bit memory, the 0.5B v2 reference) with:

* initial memory from the input section (row i: T_IB(v) -> mem[IN_BASE+i] = v;
  T_IE / T_IEOF -> mem[FLAG_BASE+i] = 1 / 2), and input appended at runtime;
* neural mode: PRTF = output AX & 255 (registers as NOP); READ = input request
  (registers as NOP; the frame ends with T_TOOL_CALL);
* tool mode: OPEN/READ/CLOS/PRTF = tool call (registers as NOP; frame ends with
  T_TOOL_CALL); the host's ``on_request`` callback returns the tokens appended to the
  input section.

No tensor or model output is consulted; the expected token stream is derived from the
machine trace alone.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional

from . import isa
from . import autonomous_qwen05b_io as IO
from .byte_memory_oracle_divmod import SP_INIT

M = 0xFFFFFFFF
CMP_OPS = {isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE}


def apply_input(mem: Dict[int, int], tokens: List[int], start: int) -> int:
    """lay input-section tokens (rows start..) into memory; returns the next row index."""
    i = start
    for t in tokens:
        if IO.T_IB0 <= t < IO.T_IB0 + 256:
            mem[(IO.IN_BASE + i) & M] = t - IO.T_IB0
        elif IO.T_IS0 <= t < IO.T_IS0 + 256:
            mem[(IO.STDIN_BASE + i) & M] = t - IO.T_IS0
        elif t == IO.T_IE:
            mem[(IO.FLAG_BASE + i) & M] = IO.FLAG_IE
        elif t == IO.T_IEOF:
            mem[(IO.FLAG_BASE + i) & M] = IO.FLAG_EOF
        else:
            raise ValueError(t)
        i += 1
    return i


# Delivery-relative input (docs/REBUILD_05B_V5_UNBOUNDED.md §12, opt-in: LLMVM_IO_DELIVERY=relative).
# Every delivery (the next stdin block in neural mode, a tool result in tool mode) REPLACES the previous
# one: the previous delivery's stdin/flag bytes are cleared and the new rows are laid at row DLEN (the
# number of data-segment rows, which stay).  The libc rewinds its cursor to DLEN after every request
# (io05b_link.compile_io(relative=True)).  The per-delivery size is then bounded by the input bank
# (N_MAX - DLEN rows) while the total input is unbounded.
RELATIVE_DEFAULT = os.environ.get('LLMVM_IO_DELIVERY', 'append') == 'relative'


def data_rows(tokens: List[int]) -> int:
    """DLEN: the leading T_IB (data-segment) rows of an input section."""
    n = 0
    for t in tokens:
        if not (IO.T_IB0 <= t < IO.T_IB0 + 256):
            break
        n += 1
    return n


class Machine:
    def __init__(self, code: List[isa.Instr], mode: str, input_tokens: List[int], relative: Optional[bool] = None):
        self.code, self.mode = code, mode
        self.mem: Dict[int, int] = {}
        self.rows = apply_input(self.mem, input_tokens, 0)
        self.relative = RELATIVE_DEFAULT if relative is None else relative
        self.dlen = data_rows(input_tokens)
        self.sp = self.bp = SP_INIT
        self.ax = self.pc = 0
        self.stdout = bytearray()
        self.halted = False

    def deliver(self, tokens: List[int]):
        """lay a mid-run delivery into memory (append: after every earlier row; relative: replace the
        previous delivery at row DLEN)."""
        if self.relative and tokens:
            for i in range(self.dlen, self.rows):
                self.mem.pop((IO.STDIN_BASE + i) & M, None)
                self.mem.pop((IO.FLAG_BASE + i) & M, None)
            assert all(not (IO.T_IB0 <= t < IO.T_IB0 + 256) for t in tokens)
            assert self.dlen + len(tokens) <= IO.N_MAX, ('delivery beyond the input bank', self.dlen, len(tokens))
            self.rows = apply_input(self.mem, tokens, self.dlen)
        else:
            self.rows = apply_input(self.mem, tokens, self.rows)

    def rw(self, a):
        return sum(self.mem.get((a + j) & M, 0) << (8 * j) for j in range(4))

    def ww(self, a, v):
        for j in range(4):
            self.mem[(a + j) & M] = (v >> (8 * j)) & 255

    def step(self) -> dict:
        """one instruction; returns the frame state (with 'event' for I/O)."""
        code = self.code
        assert 0 <= self.pc < len(code), self.pc
        ins = code[self.pc]
        op, imm, i = ins.op, ins.imm, self.pc
        self.pc = i + 1
        ax, sp, bp = self.ax, self.sp, self.bp
        mrow, event = None, None
        if op == isa.IMM:
            ax = imm & M
        elif op == isa.LEA:
            ax = (bp + 4 * imm) & M
        elif op == isa.PSH:
            sp = (sp - 4) & M
            self.ww(sp, ax)
            mrow = (sp, ax)
        elif op in (isa.ADD, isa.SUB, isa.MUL, isa.DIV, isa.MOD, isa.SHL, isa.SHR,
                    isa.OR, isa.XOR, isa.AND) or op in CMP_OPS:
            v = self.rw(sp)
            sp = (sp + 4) & M
            if op == isa.ADD:
                ax = (v + ax) & M
            elif op == isa.SUB:
                ax = (v - ax) & M
            elif op == isa.MUL:
                ax = (v * ax) & M
            elif op in (isa.DIV, isa.MOD):
                # unsigned floor (default) or, with LLMVM_SIGNED_DIVMOD=1, c4.c's signed truncation
                from .byte_memory_oracle_divmod import divmod_word
                ax = divmod_word(op, v, ax)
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
                ax = int({isa.EQ: v == ax, isa.NE: v != ax, isa.LT: sv < sa,
                          isa.GT: sv > sa, isa.LE: sv <= sa, isa.GE: sv >= sa}[op])
        elif op == isa.LI:
            ax = self.rw(ax)
        elif op == isa.LC:
            b = self.mem.get(ax & M, 0)
            ax = (b if b < 128 else b - 256) & M
        elif op in (isa.SI, isa.SC):
            addr = self.rw(sp)
            sp = (sp + 4) & M
            if op == isa.SI:
                self.ww(addr, ax)
                mrow = (addr, ax)
            else:
                self.mem[addr & M] = ax & 255
                mrow = (addr, ax & 255)
        elif op == isa.JMP:
            self.pc = imm
        elif op == isa.BZ:
            self.pc = imm if ax == 0 else self.pc
        elif op == isa.BNZ:
            self.pc = imm if ax != 0 else self.pc
        elif op == isa.JSR:
            sp = (sp - 4) & M
            self.ww(sp, i + 1)
            mrow = (sp, i + 1)
            self.pc = imm
        elif op == isa.ENT:
            sp = (sp - 4) & M
            self.ww(sp, bp)
            mrow = (sp, bp)
            bp = sp
            sp = (sp - 4 * imm) & M
        elif op == isa.ADJ:
            sp = (sp + 4 * imm) & M
        elif op == isa.LEV:
            sp = bp
            bp = self.rw(sp)
            self.pc = self.rw(sp + 4)
            sp = (sp + 8) & M
        elif op == isa.NOP:
            pass
        elif op == isa.HALT:
            self.halted = True
        elif self.mode == "neural" and op == isa.PRTF:
            self.stdout.append(ax & 255)
            event = ("out", ax & 255)
        elif op in IO.request_ops(self.mode):
            event = ("request", op)
        else:
            raise NotImplementedError(f"op {isa.NAMES.get(op, op)} not in the I/O build ISA ({self.mode})")
        self.ax, self.sp, self.bp = ax & M, sp & M, bp & M
        return dict(pc=self.pc & M, ax=self.ax, sp=self.sp, bp=self.bp, stk=self.rw(self.sp),
                    mrow=mrow, op=op, halt=int(self.halted), event=event, at=i)


def frame_tokens(state: dict) -> List[int]:
    A = IO.EP
    out = []
    for name, key in (("PC", "pc"), ("AX", "ax"), ("SP", "sp"), ("BP", "bp"), ("STK", "stk")):
        out += [A.M_IDS[name]] + [A.T_BYTE((state[key] >> (8 * j)) & 255) for j in range(4)]
    m = state["mrow"]
    out.append(A.T_MST if m is not None else A.T_MNP)
    for value in (m if m is not None else (0, 0)):
        out += [A.T_BYTE((value >> (8 * j)) & 255) for j in range(4)]
    out.append(A.T_END)
    ev = state.get("event")
    if ev and ev[0] == "out":
        assert m is None
        out[25] = IO.T_THINK_END
        out[26] = A.T_BYTE(ev[1])
        out[27] = IO.T_THINK_START
    elif ev and ev[0] == "request":
        out[34] = IO.T_TOOL_CALL
    return out


def run(code, mode, input_tokens, on_request: Optional[Callable] = None, max_steps=100000):
    """Full reference run.  ``on_request(machine, state) -> list of input tokens`` appended to the
    input section on each request (None/[] = nothing).  Returns dict(frames tokens, events...)."""
    m = Machine(code, mode, input_tokens)
    tokens: List[int] = []
    appended: List[tuple] = []
    steps = 0
    status = "max_steps"
    while steps < max_steps:
        st = m.step()
        steps += 1
        tokens += frame_tokens(st)
        if st["halt"]:
            tokens.append(IO.EP.T_HALT)
            status = "halted"
            break
        if st["event"] and st["event"][0] == "request":
            add = list(on_request(m, st) or []) if on_request else []
            m.deliver(add)
            appended.append((steps, add))
    return dict(tokens=tokens, steps=steps, status=status, stdout=bytes(m.stdout),
                exit=m.ax, appended=appended, machine=m)
