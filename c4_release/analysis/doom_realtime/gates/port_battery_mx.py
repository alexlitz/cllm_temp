#!/usr/bin/env python3
"""Port battery (Python side) for the opt-in llmvm-fp64-mx machine (c4_min/mx/machine.py):
random single-step cases over every opcode of the mx dispatch (0..39, the new 42, 43, 45, 62,
46..61, 66..81, plus the imm-generalised PSH / pops / LEV with random imm), memory words at
SP, AX, BP, BP+4 and BP+4*imm; run through MxFp64VM._neural_step_mx; outputs as float64 in the
port_battery layout with FIVE (addr, word) pairs per case.  The same cases are also run through
the mx reference interpreter (c4_min/mx/abi_mx.py loop semantics via a one-step driver) and the
two must agree (registers mod 2^32, the write).   usage: port_battery_mx.py [N] [outbase]
*[draft -- AI-written, pending review]*"""
import os, sys, time
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
from c4_min.mx.machine import MxFp64VM, NUM_OPS_MX  # noqa: E402
from c4_min.mx import abi_mx  # noqa: E402
from c4vm_minflop import isa as CIS  # noqa: E402
from c4vm_minflop.vm_runtime import one_hot_opcode  # noqa: E402

MASK = 0xFFFFFFFF
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
base = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "results", "rt2", "mx", "port_battery_mx")
rng = np.random.default_rng(20261217)
EDGE = np.array([0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 127, 128, 255, 256, 0x7fff,
                 0x8000, 0xffff, 0x10000, 0x7fffffff, 0x80000000, 0x80000001, 0xfffffffe,
                 0xffffffff, 0xfffffff8, 0xfffffff7, 0x10000000, 0x0ffffff0, 46341, 65535 * 65535 & MASK],
                dtype=np.int64)
OPS = np.array(list(range(0, 40)) + [42, 43, 45, 62] + list(range(46, 62)) + list(range(66, 82))
               + [13] * 8 + [8] * 4 + list(range(11, 30)), dtype=np.int64)   # extra weight on the changed ops


def draw(n):
    k = rng.integers(0, 5, n)
    out = np.where(k == 0, EDGE[rng.integers(0, len(EDGE), n)],
          np.where(k == 1, rng.integers(0, 1 << 32, n, dtype=np.int64),
          np.where(k == 2, rng.integers(0, 4096, n, dtype=np.int64),
          np.where(k == 3, (1 << 32) - rng.integers(1, 4096, n, dtype=np.int64),
                   rng.integers(0, 4, n, dtype=np.int64)))))      # small imms (the pop / PSH / LEV extra)
    return out.astype(np.int64)


class WordMem:
    def __init__(self, B, init):
        self.B, self.m = B, init
        self.wa = np.zeros(B); self.wv = np.zeros(B); self.wact = np.zeros(B); self.wbyte = np.zeros(B)
        self.byte_lane = [False] * B

    def read(self, q):
        qs = (q.round().to(torch.int64) & MASK).tolist()
        return torch.tensor([float(self.m[b].get(qs[b], 0)) for b in range(self.B)], dtype=q.dtype)

    def write(self, addr, val, active):
        self.wa[:] = addr.numpy(); self.wv[:] = val.numpy(); self.wact[:] = active.numpy()
        self.wbyte[:] = np.array(self.byte_lane, dtype=float)


def main():
    torch.set_num_threads(1)
    ops = OPS[rng.integers(0, len(OPS), N)]
    imm = draw(N)
    PC = np.arange(N, dtype=np.int64)
    AX, SP, BP = draw(N), draw(N), draw(N)
    SP = np.where(rng.random(N) < 0.9, SP & 0xfffffff8, SP)
    BP = np.where(rng.random(N) < 0.9, BP & 0xfffffff8, BP)
    mw = [draw(N) for _ in range(5)]
    init = []
    for b in range(N):
        d = {}
        for addr, w in zip((int(SP[b]) & MASK, int(AX[b]) & MASK, int(BP[b]) & MASK, (int(BP[b]) + 4) & MASK,
                            (int(BP[b]) + 4 * int(imm[b])) & MASK), mw):
            d.setdefault(addr, int(w[b]))
        init.append(d)
    instrs = [CIS.Instr(int(o), int(i) & MASK) for o, i in zip(ops, imm)]
    vm = MxFp64VM(instrs, B=N, device="cpu", mask=MASK, files={}, stdin_bytes=b"", mem_init=None, neural_stdin=True)
    mem = WordMem(N, init)
    vm.mem = mem
    dt = vm.dtype
    vm.PC = torch.tensor(PC, dtype=dt); vm.AX = torch.tensor(AX, dtype=dt)
    vm.SP = torch.tensor(SP, dtype=dt); vm.BP = torch.tensor(BP, dtype=dt)
    vm.halted = torch.zeros(N, dtype=torch.bool)
    op_f, _i, _r = vm.code.fetch(vm.PC)
    mem.byte_lane = (one_hot_opcode(op_f, NUM_OPS_MX)[:, CIS.SC] > 0.5).tolist()
    t0 = time.time()
    vm._neural_step_mx()
    t1 = time.time()
    words = np.zeros((N, 5, 2), dtype=np.float64)
    for b in range(N):
        items = list(init[b].items())
        for j in range(5):
            words[b, j] = items[j] if j < len(items) else (-1, 0)
    inp = np.stack([ops, imm & MASK, PC, AX, SP, BP], axis=1).astype(np.float64)
    out = np.stack([vm.PC.numpy(), vm.AX.numpy(), vm.SP.numpy(), vm.BP.numpy(),
                    mem.wa, mem.wv, mem.wact, mem.wbyte, vm.halted.numpy().astype(float)], axis=1)
    # the mx reference (abi_mx.mx_alu + the loop's mx branches) on the same cases, word memory
    bad = 0
    first = None
    for b in range(min(N, 50000)):
        o = int(ops[b])
        if o in (30, 31, 32, 33, 34, 35, 36, 37, 38, 39) or o == 44 or 40 <= o <= 41 or 63 <= o <= 65:
            continue
        r = ref_step(o, int(imm[b]) & MASK, int(PC[b]), int(AX[b]), int(SP[b]), int(BP[b]), init[b])
        m = (int(out[b, 0]) & MASK, int(out[b, 1]) & MASK, int(out[b, 2]) & MASK, int(out[b, 3]) & MASK)
        mw_ = (int(out[b, 4]) & MASK, int(out[b, 5]) & MASK) if out[b, 6] > 0.5 else None
        if (m, mw_) != r:
            bad += 1
            first = first or (b, o, m, mw_, r)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    np.ascontiguousarray(inp).tofile(base + "_in.f64")
    np.ascontiguousarray(words.reshape(N, 10)).tofile(base + "_words.f64")
    np.ascontiguousarray(out.astype(np.float64)).tofile(base + "_out.f64")
    print(f"mx: N={N} cases, package-style step {t1 - t0:.1f}s; machine vs mx reference on the first "
          f"{min(N, 50000)} (non-I/O) cases: {bad} mismatches {first}; wrote {base}_*.f64")


def ref_step(op, imm, pc, ax, sp, bp, mem0):
    """one step of abi_mx's loop semantics (registers mod 2^32, word memory) -> ((pc,ax,sp,bp), write)"""
    M = abi_mx._MASK32
    mem = dict(mem0)
    rw = lambda a: mem.get(a & M, 0) & M
    w = [None]
    def ww(a, v):
        w[0] = (a & M, v & M)
    i = pc; pc += 1; mask = M
    if op == CIS.IMM: ax = imm & mask
    elif op == CIS.LEA: ax = (bp + 4 * imm) & mask
    elif op == CIS.PSH: sp = (sp - 4 - 4 * imm) & M; ww(sp, ax & mask)
    elif 14 <= op <= 29:
        v = rw(sp) & mask; sp = (sp + 4 + 4 * imm) & M; ax = abi_mx.mx_alu(op, v, ax & mask)
    elif op == CIS.LI: ax = rw(ax) & mask
    elif op == CIS.LC:
        bb = rw(ax) & 0xFF; ax = (bb - 0x100 if bb & 0x80 else bb) & mask
    elif op == CIS.SI: a = rw(sp); sp = (sp + 4 + 4 * imm) & M; ww(a, ax & mask)
    elif op == CIS.SC: a = rw(sp); sp = (sp + 4 + 4 * imm) & M; ww(a, ax & 0xFF)
    elif op == CIS.JMP: pc = imm
    elif op == CIS.BZ: pc = imm if ax == 0 else pc
    elif op == CIS.BNZ: pc = imm if ax != 0 else pc
    elif op == CIS.JSR: sp = (sp - 4) & M; ww(sp, (i + 1) & mask); pc = imm
    elif op == CIS.ENT: ww((sp - 4) & M, bp & M); sp = (sp - 4) & M; bp = sp; sp = (sp - 4 * imm) & M
    elif op == 7: sp = (sp + 4 * imm) & M
    elif op == CIS.LEV: s2 = bp; bp = rw(s2); pc = rw(s2 + 4); sp = (s2 + 8 + 4 * imm) & M
    elif op == 42: sp = (sp - 12) & M; ww(sp, (i + 1) & mask); pc = imm
    elif op == 43: ax = rw(bp + 4 * imm) & mask
    elif op == 45: ax = rw(bp + 4 * imm) & mask; sp = (sp - 8) & M; ww(sp, ax)
    elif op == 62: ax = (bp + 4 * imm) & mask; sp = (sp - 8) & M; ww(sp, ax)
    elif 46 <= op <= 61: ww((sp - 8) & M, ax); ax = abi_mx.mx_alu(op - 32, ax & mask, imm & mask)
    elif 66 <= op <= 81: x = rw(bp + 4 * imm) & mask; ww((sp - 8) & M, ax); ax = abi_mx.mx_alu(op - 52, ax & mask, x)
    return ((pc & M, ax & M, sp & M, bp & M), w[0])


if __name__ == "__main__":
    main()
