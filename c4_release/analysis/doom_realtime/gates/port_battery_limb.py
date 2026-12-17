#!/usr/bin/env python3
"""Port battery (Python side) for the llmvm-fp32 half-limb machine (hf_release/c4-vm-minflop-fp32
Fp32LimbFullISAVM) and the opt-in llmvm-mixed machine (c4_min/mixed_precision MixedFullISAVM):
the same random single-step case set as web_canonical/gates/port_battery.py (same seed, same
edge-heavy draws), one lane per case, run through the package's _neural_step; outputs written
as float64 in the same layout, for `port_battery` (Rust, LLMVM_MACHINE=fp32|mixed) and
`gpu_battery` (CUDA).   usage: port_battery_limb.py fp32|mixed [N] [outbase]
*[draft -- AI-written, pending review]*"""
import os, sys, time
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "c4_release"))
from c4_min.mixed_precision.machine import MixedFullISAVM, Fp32LimbFullISAVM  # noqa: E402
from c4vm_minflop_fp32 import isa as CIS  # noqa: E402

MASK = 0xFFFFFFFF
mach = sys.argv[1] if len(sys.argv) > 1 else "fp32"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
base = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "..", "results", "rt2", "mixed", f"port_battery_{mach}")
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


def halves(v):
    v = np.asarray(v, dtype=np.int64) & MASK
    return torch.tensor((v >> 16).astype(np.float32)), torch.tensor((v & 0xFFFF).astype(np.float32))


def join(h, l):
    return h.to(torch.float64).numpy() * 65536.0 + l.to(torch.float64).numpy()


class WordMemH:
    """word map per lane on halves; read = exact-address word (else 0); records the write"""
    def __init__(self, B, init):
        self.B, self.m = B, init
        self.wa = np.zeros(B); self.wv = np.zeros(B); self.wact = np.zeros(B)

    def read(self, qh, ql):
        q = (join(qh, ql).astype(np.int64) & MASK).tolist()
        v = np.array([self.m[b].get(q[b], 0) for b in range(self.B)], dtype=np.int64)
        return halves(v)

    def write(self, ah, al, vh, vl, active):
        self.wa[:] = join(ah, al); self.wv[:] = join(vh, vl); self.wact[:] = active.numpy()


def main():
    torch.set_num_threads(1)
    ops = rng.integers(0, 40, N)
    imm = draw(N)
    PC = np.arange(N, dtype=np.int64)
    AX, SP, BP = draw(N), draw(N), draw(N)
    SP = np.where(rng.random(N) < 0.9, SP & 0xfffffff8, SP)
    BP = np.where(rng.random(N) < 0.9, BP & 0xfffffff8, BP)
    mw = [draw(N) for _ in range(4)]
    init = []
    for b in range(N):
        d = {}
        for addr, w in zip((int(SP[b]) & MASK, int(AX[b]) & MASK, int(BP[b]) & MASK, (int(BP[b]) + 4) & MASK), mw):
            d.setdefault(addr, int(w[b]))
        init.append(d)
    instrs = [CIS.Instr(int(o), int(i) & MASK) for o, i in zip(ops, imm)]
    cls = MixedFullISAVM if mach == "mixed" else Fp32LimbFullISAVM
    vm = cls(instrs, B=N, device="cpu", mask=MASK, files={}, stdin_bytes=b"")
    mem = WordMemH(N, init)
    vm.mem = mem
    vm.PChi, vm.PClo = halves(PC); vm.AXhi, vm.AXlo = halves(AX)
    vm.SPhi, vm.SPlo = halves(SP); vm.BPhi, vm.BPlo = halves(BP)
    vm.halted = torch.zeros(N, dtype=torch.bool)
    t0 = time.time()
    vm._neural_step(*vm._fetch())
    t1 = time.time()
    words = np.zeros((N, 4, 2), dtype=np.float64)
    for b in range(N):
        items = list(init[b].items())
        for j in range(4):
            words[b, j] = items[j] if j < len(items) else (-1, 0)
    wbyte = (ops == CIS.SC).astype(float)
    inp = np.stack([ops, imm & MASK, PC, AX, SP, BP], axis=1).astype(np.float64)
    out = np.stack([join(vm.PChi, vm.PClo), join(vm.AXhi, vm.AXlo), join(vm.SPhi, vm.SPlo), join(vm.BPhi, vm.BPlo),
                    mem.wa, mem.wv, mem.wact, wbyte, vm.halted.numpy().astype(float)], axis=1)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    np.ascontiguousarray(inp).tofile(base + "_in.f64")
    np.ascontiguousarray(words.reshape(N, 8)).tofile(base + "_words.f64")
    np.ascontiguousarray(out.astype(np.float64)).tofile(base + "_out.f64")
    print(f"{mach}: N={N} cases, package step {t1 - t0:.1f}s; wrote {base}_*.f64")


if __name__ == "__main__":
    main()
