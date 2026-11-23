#!/usr/bin/env python3
"""compiler-ABI -> c4vm32 bridge, and the compact cell (CleverDoomVM @ 6b6be7ca,
vendored under c4_min/compact_cell/) as a checkpoint spec-decode verifier.

THE BRIDGE (as built — it corrects the earlier written spec, see docs):
  The two dialects are SLOT-ISOMORPHIC: one value per stack slot in both; the
  compiler ABI's slot is 4 bytes, c4vm32's is 8.  Frame layout in SLOT units is
  identical (saved BP at bp, return address at bp+1 slot, args from bp+2 slots,
  locals at bp-k slots), so the instruction stream maps 1:1:
      LEA/ENT/ADJ k (slot units)   ->  same op, imm = 8*k (c4vm32 byte units)
      every other instruction      ->  unchanged (the cell multiplies branch /
                                       call targets by STRIDE itself; its PC is
                                       byte-encoded: instruction i <-> PC 8*i)
  No slot splitting is needed (that was an artefact of the spec's "halve" framing,
  which had the unit conversion backwards).
  What changes is VALUES that are stack addresses or code addresses:
      stack address a   <->  TOP_CELL - 2*(TOP_SRC - a)
      code address  i   <->  8*i                (return addresses, the PC)
  so the equivalence gate is state equality THROUGH this isomorphism.  The source
  draft tracks which register/memory values are stack addresses (LEA results,
  saved BP) or return addresses (JSR) with a shadow tag, and emits the expected
  CELL state for every step.  Plain data values — every AX that is not a stack
  address — must be IDENTICAL.

Known semantic differences of the cell vs the shipped machines (not bridged):
  DIV/MOD are SIGNED (C truncation) in the cell, unsigned in the shipped machines;
  shift counts are `& 63` vs clamped at 32; the cell's memory is byte-coherent
  (word reads assemble bytes) while the shipped machines are value-per-slot.
"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import tier2_core as T  # noqa: E402

TOP_CELL = 0x10000000
STACK_SPAN = 1 << 20
M = T.MASK


def to_c4vm32(code):
    return [(op, imm * 8) if op in (0, 6, 7) else (op, imm) for op, imm in code]


class IsoDraft:
    __slots__ = ("states", "cps", "halted", "io", "ax", "nsteps", "n_tagged_ax",
                 "ptr_arith")


def iso_draft(code, mem0, K, sp0, max_steps=20_000_000, base=0):
    """The source (compiler-ABI) draft with shadow tags; emits CELL-coordinate
    states + checkpoints.  tag 0 = plain, 1 = stack address, 2 = code address."""
    LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV = 0, 1, 2, 3, 4, 5, 6, 7, 8
    LI, LC, SI, SC, PSH = 9, 10, 11, 12, 13
    OR, XOR, AND = 14, 15, 16
    EQ, NE, LT, GT, LE, GE = 17, 18, 19, 20, 21, 22
    SHL, SHR, ADD, SUB, MUL, DIV, MOD = 23, 24, 25, 26, 27, 28, 29
    HALT, NOP = 38, 39
    sx = T._sx
    lo_stack = sp0 - STACK_SPAN

    def ma(a):                                    # stack address -> cell
        return (TOP_CELL - 2 * (sp0 - a)) & M

    mem = dict(mem0 or {})
    mt = {}                                       # addr -> tag (absent = 0)
    mk = {a: (0 if v > 0xFF else 1) for a, v in mem.items()}   # 0 word / 1 byte
    pc, ax, axt = base, 0, 0
    sp = bp = sp0
    states, cps = [], []
    n = len(code)
    steps = n_tag = ptr_arith = 0
    halted = io = False
    get = mem.get

    def snap():
        word, byte = {}, {}
        for a, v in mem.items():
            t = mt.get(a, 0)
            v2 = ma(v) if t == 1 else (8 * v if t == 2 else v)
            if lo_stack < a <= sp0:
                word[ma(a)] = v2 & M
            elif mk.get(a, 0) == 1 and t == 0:
                byte[a] = v2 & 0xFF
            else:
                word[a] = v2 & M
        return (8 * pc, ma(ax) if axt == 1 else ax, ma(sp), ma(bp), word, byte)

    while base <= pc < base + n and steps < max_steps:
        if steps % K == 0:
            cps.append(snap())
        op, imm = code[pc - base]
        i = pc
        pc += 1
        if op == IMM:
            ax, axt = imm & M, 0
        elif op == LEA:
            ax, axt = (bp + 4 * imm) & M, 1
        elif op == PSH:
            sp -= 4
            mem[sp] = ax; mt[sp] = axt; mk[sp] = 0
        elif op == LI:
            axt = mt.get(ax, 0)
            ax = get(ax, 0) & M
        elif op == LC:
            b = get(ax, 0) & 0xFF
            ax, axt = (b - 0x100 if b & 0x80 else b) & M, 0
        elif op == SI:
            a = get(sp, 0); sp += 4
            mem[a] = ax & M; mt[a] = axt; mk[a] = 0
        elif op == SC:
            a = get(sp, 0); sp += 4
            mem[a] = ax & 0xFF; mt[a] = 0; mk[a] = 1
        elif 14 <= op <= 29:
            v = get(sp, 0); vt = mt.get(sp, 0); sp += 4
            if (vt == 1 or axt == 1) and op in (ADD, SUB, MUL, DIV, MOD, AND, OR, XOR,
                                                SHL, SHR):
                ptr_arith += 1
            if op == ADD:
                ax = (v + ax) & M
            elif op == SUB:
                ax = (v - ax) & M
            elif op == MUL:
                ax = (v * ax) & M
            elif op == DIV:
                ax = (v // ax) & M if ax else 0
            elif op == MOD:
                ax = (v % ax) & M if ax else 0
            elif op == AND:
                ax = v & ax
            elif op == OR:
                ax = v | ax
            elif op == XOR:
                ax = v ^ ax
            elif op == SHL:
                ax = (v << min(ax, 32)) & M
            elif op == SHR:
                ax = (sx(v) >> min(ax, 32)) & M
            elif op == EQ:
                ax = 1 if v == ax else 0
            elif op == NE:
                ax = 1 if v != ax else 0
            elif op == LT:
                ax = 1 if sx(v) < sx(ax) else 0
            elif op == GT:
                ax = 1 if sx(v) > sx(ax) else 0
            elif op == LE:
                ax = 1 if sx(v) <= sx(ax) else 0
            else:
                ax = 1 if sx(v) >= sx(ax) else 0
            axt = 0
        elif op == BZ:
            if ax == 0:
                pc = imm
        elif op == BNZ:
            if ax != 0:
                pc = imm
        elif op == JMP:
            pc = imm
        elif op == JSR:
            sp -= 4
            mem[sp] = (i + 1) & M; mt[sp] = 2; mk[sp] = 0
            pc = imm
        elif op == ENT:
            mem[sp - 4] = bp & M; mt[sp - 4] = 1; mk[sp - 4] = 0
            bp = sp - 4
            sp = bp - 4 * imm
        elif op == ADJ:
            sp += 4 * imm
        elif op == LEV:
            nbp = get(bp, 0); npc = get(bp + 4, 0)
            sp = bp + 8; bp = nbp; pc = npc
        elif op == HALT:
            states.append((8 * pc, ma(ax) if axt == 1 else ax, ma(sp), ma(bp)))
            steps += 1
            halted = True
            break
        elif op == NOP:
            pass
        else:
            io = True
            break
        n_tag += axt == 1
        states.append((8 * pc, ma(ax) if axt == 1 else ax, ma(sp), ma(bp)))
        steps += 1
    r = IsoDraft()
    r.states = np.array(states, dtype=np.int64).reshape(-1, 4) & M
    r.cps, r.halted, r.io, r.ax, r.nsteps = cps, halted, io, ax & M, steps
    r.n_tagged_ax, r.ptr_arith = n_tag, ptr_arith
    return r


class CellLanes:
    """B lanes of the compact cell, seeded per lane from iso-draft checkpoints."""

    def __init__(self, cell_code, B, device="cpu", neural_commit=True):
        from c4_min.compact_cell import clever_doom_vm as C
        self.C = C
        self.B, self.dev = B, torch.device(device)
        self.vm = C.CleverDoomVM(cell_code, b"", {}, bytearray(), B=B, device=device,
                                 neural_commit=neural_commit)

    def seed(self, cps):
        """cps: list (len <= B) of (pc, ax, sp, bp, word, byte) in cell coordinates."""
        vm, C, B = self.vm, self.C, self.B
        regs = np.zeros((4, B), dtype=np.float64)
        for l, cp in enumerate(cps):
            regs[:, l] = cp[:4]
            vm.mem.word[l] = dict(cp[4])
            vm.mem.byte[l] = dict(cp[5])
        for l in range(len(cps), B):
            vm.mem.word[l] = {}
            vm.mem.byte[l] = {}
        rt = torch.from_numpy(regs).to(self.dev)
        vm.PC = C.LimbReg.from_val(rt[0]); vm.AX = C.LimbReg.from_val(rt[1])
        vm.SP = C.LimbReg.from_val(rt[2]); vm.BP = C.LimbReg.from_val(rt[3])
        vm.halted = torch.zeros(B, dtype=torch.bool, device=self.dev)

    def run(self, K):
        vm = self.vm
        out = []
        with torch.no_grad():
            for _ in range(K):
                vm.step()
                out.append(torch.stack([vm.PC.value(), vm.AX.value(), vm.SP.value(),
                                        vm.BP.value()]))
        return (torch.stack(out).round().to(torch.int64) & M).cpu().numpy()   # (K,4,B)


def verify_cell(dr, lanes, K, max_rounds=None, timing=None):
    """All segments of one iso-draft through the cell. Returns
    (accepted, divergences, first_divergence_step or None)."""
    B = lanes.B
    n = dr.states.shape[0]
    S = len(dr.cps)
    acc = div = 0
    first = None
    t_seed = t_run = t_cmp = 0.0
    rounds = 0
    for lo in range(0, S, B):
        if max_rounds is not None and rounds >= max_rounds:
            break
        rounds += 1
        seg = dr.cps[lo:lo + B]
        t0 = time.perf_counter()
        lanes.seed(seg)
        t1 = time.perf_counter()
        got = lanes.run(K)
        t2 = time.perf_counter()
        for l in range(len(seg)):
            s0 = (lo + l) * K
            want = dr.states[s0:s0 + K]
            if want.shape[0] == 0:
                continue
            eq = (got[:want.shape[0], :, l] == want).all(axis=1)
            a = int(eq.sum())
            acc += a
            d = want.shape[0] - a
            div += d
            if d and (first is None or s0 + int(np.argmin(eq)) < first):
                first = s0 + int(np.argmin(eq))
        t3 = time.perf_counter()
        t_seed += t1 - t0; t_run += t2 - t1; t_cmp += t3 - t2
    if timing is not None:
        timing.update(seed=t_seed, run=t_run, compare=t_cmp, rounds=rounds)
    return acc, div, first
