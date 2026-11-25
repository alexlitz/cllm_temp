#!/usr/bin/env python3
"""Differential battery, part 1 (Python side): run the llmvm-fp64 PACKAGE step
(vm_runtime.CleverVM.step on an Fp64WholeFullISAVM, i.e. FullISA + Fp64Whole candidates)
on N random single-step cases, one lane per case, and write inputs + outputs as raw
float64 for gates/gate_port_battery.mjs, which runs the JS port on the same inputs.

Each case: op in 0..39 (uniform), imm and the four registers from an edge-heavy
distribution, and the memory words at SP, AX, BP, BP+4 (the four addresses the step
reads).  Memory here is a word map (read(q) = word stored at round(q) & MASK, else 0):
the gate is about the step function; the byte-composition shim is gated by the
end-to-end Doom runs.
"""
import os, sys, time
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "hf_release", "c4-vm-minflop"))
from c4vm_minflop import isa as CIS                       # noqa: E402
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM    # noqa: E402
from c4vm_minflop.vm_runtime import CleverVM, one_hot_opcode, NUM_OPS  # noqa: E402

MASK = 0xFFFFFFFF
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
rng = np.random.default_rng(20261124)
EDGE = np.array([0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 127, 128, 255, 256, 0x7fff,
                 0x8000, 0xffff, 0x10000, 0x7fffffff, 0x80000000, 0x80000001, 0xfffffffe,
                 0xffffffff, 0xfffffff8, 0xfffffff7, 0x10000000, 0x0ffffff0, 46341, 65535 * 65535 & MASK],
                dtype=np.int64)


def draw(n):
    k = rng.integers(0, 4, n)
    out = np.where(k == 0, EDGE[rng.integers(0, len(EDGE), n)],
          np.where(k == 1, rng.integers(0, 1 << 32, n, dtype=np.int64),
          np.where(k == 2, rng.integers(0, 4096, n, dtype=np.int64),
                   (1 << 32) - rng.integers(1, 4096, n, dtype=np.int64))))
    return out.astype(np.int64)


class WordMem:
    """word map per lane; read = exact-address word (else 0); records the write."""
    def __init__(self, B, init):
        self.B, self.m = B, init
        self.byte_lane = [False] * B
        self.wa = np.zeros(B); self.wv = np.zeros(B); self.wact = np.zeros(B); self.wbyte = np.zeros(B)

    def read(self, q):
        qs = (q.round().to(torch.int64) & MASK).tolist()
        return torch.tensor([float(self.m[b].get(qs[b], 0)) for b in range(self.B)], dtype=q.dtype)

    def write(self, addr, val, active):
        self.wa[:] = addr.numpy(); self.wv[:] = val.numpy(); self.wact[:] = active.numpy()
        self.wbyte[:] = np.array(self.byte_lane, dtype=float)


def main():
    torch.set_num_threads(1)
    ops = rng.integers(0, 40, N)
    imm = draw(N)
    PC = np.arange(N, dtype=np.int64)
    AX, SP, BP = draw(N), draw(N), draw(N)
    # registers in the canonical domain the verifier admits, and occasionally not
    SP = np.where(rng.random(N) < 0.9, SP & 0xfffffff8, SP)
    BP = np.where(rng.random(N) < 0.9, BP & 0xfffffff8, BP)
    mw = [draw(N) for _ in range(4)]        # words at SP, AX, BP, BP+4
    init = []
    for b in range(N):
        d = {}
        for addr, w in zip((int(SP[b]) & MASK, int(AX[b]) & MASK, int(BP[b]) & MASK,
                            (int(BP[b]) + 4) & MASK), mw):
            d.setdefault(addr, int(w[b]))
        init.append(d)
    instrs = [CIS.Instr(int(o), int(i) & MASK) for o, i in zip(ops, imm)]
    vm = Fp64WholeFullISAVM(instrs, B=N, device="cpu", mask=MASK, files={}, stdin_bytes=b"",
                            mem_init=None, neural_stdin=True)
    mem = WordMem(N, init)
    vm.mem = mem
    dt = vm.dtype
    vm.PC = torch.tensor(PC, dtype=dt); vm.AX = torch.tensor(AX, dtype=dt)
    vm.SP = torch.tensor(SP, dtype=dt); vm.BP = torch.tensor(BP, dtype=dt)
    vm.halted = torch.zeros(N, dtype=torch.bool)
    op_f, _i, _r = vm.code.fetch(vm.PC)
    mem.byte_lane = (one_hot_opcode(op_f, NUM_OPS)[:, CIS.SC] > 0.5).tolist()
    t0 = time.time()
    CleverVM.step(vm)                         # the package's step
    t1 = time.time()
    # the memory words actually present per lane (dedup by address order), for the JS side
    words = np.zeros((N, 4, 2), dtype=np.float64)
    for b in range(N):
        items = list(init[b].items())
        for j in range(4):
            if j < len(items):
                words[b, j] = items[j]
            else:
                words[b, j] = (-1, 0)
    inp = np.stack([ops, imm & MASK, PC, AX, SP, BP], axis=1).astype(np.float64)
    out = np.stack([vm.PC.numpy(), vm.AX.numpy(), vm.SP.numpy(), vm.BP.numpy(),
                    mem.wa, mem.wv, mem.wact, mem.wbyte, vm.halted.numpy().astype(float)], axis=1)
    os.makedirs(os.path.join(HERE, "..", "results"), exist_ok=True)
    base = os.path.join(HERE, "..", "results", "port_battery")
    np.ascontiguousarray(inp).tofile(base + "_in.f64")
    np.ascontiguousarray(words.reshape(N, 8)).tofile(base + "_words.f64")
    np.ascontiguousarray(out.astype(np.float64)).tofile(base + "_out.f64")
    print(f"N={N} cases, package step {t1 - t0:.1f}s; wrote {base}_*.f64")


if __name__ == "__main__":
    main()
