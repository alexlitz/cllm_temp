#!/usr/bin/env python3
"""Next-tier checkpoint spec-decode: a SYNC-FREE verify core + CUDA-graph capture.

The 13,777 accepted-steps/s CPU tier measured the SHIPPED machine's ceiling under
the stock runtime: its per-step cost is Python dispatch + host-side CAM-memory
walks (a `bool(found.all())` sync per log frame per read) + per-step tensor
allocations. This core keeps the machine's DATAPATH UNCHANGED (the same
`_step_candidates` + one-hot commit the shipped VM runs) but drives it with:

  * STATIC register/halt buffers (in-place `copy_` updates — graph-safe);
  * a DEVICE-RESIDENT bounded write-log memory: pre-allocated (K,B) addr/val/act
    rows + a device write-counter; latest-write-wins read = one batched compare +
    flipped argmax over the fixed K rows (no Python loop, no sync);
  * a per-segment seeded base table (M,B) for the checkpoint memory (log writes
    always beat base rows — the checkpoint is the pre-segment state);
  * per-step state ACCUMULATION on device ((K,4,B)); ONE readback per segment;
  * optional CUDA-GRAPH capture of a single step (replayed K times; the
    PERF_LADDER finding that multi-step graphs ran 3.3x slower is why we capture
    ONE step, not the loop).

Acceptance gate: IDENTICAL to e2e_specdecode — every lane's (pc, AX, SP, BP)
compared to the draft at EVERY step; any mismatch = divergence.

    PYTHONHASHSEED=0 python analysis/specdecode/graph_verify.py \
        [--device cuda:0|cpu] [--mode eager|graph] [--B 32 256 1024] [--K 1000 4000]
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PKG = "/home/alexlitz/Documents/misc/c4_release/hf_release/c4-vm-minflop"
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, "tests"))
sys.path.insert(0, HERE)
os.environ.setdefault("PYTHONHASHSEED", "0")

import torch  # noqa: E402

from c4vm_minflop import isa  # noqa: E402
from c4vm_minflop.api import compile_c, _MASK32  # noqa: E402
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM  # noqa: E402
from c4vm_minflop.vm_runtime import one_hot_opcode, commit_onehot  # noqa: E402
from e2e_specdecode import Draft, snapshot_at  # noqa: E402

MASK = _MASK32
NUM_OPS = 40
M_MAX = 2048          # base-table rows per lane (checkpoint memory cap)


class DeviceLog:
    """Bounded static write-log, latest-write-wins, no syncs, graph-safe."""

    def __init__(self, B, K, device, dtype):
        self.K, self.B, self.dtype = K, B, dtype
        self.addr = torch.full((K, B), -1.0, dtype=dtype, device=device)
        self.val = torch.zeros(K, B, dtype=dtype, device=device)
        self.act = torch.zeros(K, B, dtype=dtype, device=device)
        self.wcount = torch.zeros((), dtype=torch.int64, device=device)
        # seeded base table (refilled per segment OUTSIDE any graph)
        self.baddr = torch.full((M_MAX, B), -2.0, dtype=dtype, device=device)
        self.bval = torch.zeros(M_MAX, B, dtype=dtype, device=device)
        # hoisted constants (created ONCE — never during capture)
        self.rows_k = torch.arange(K, device=device, dtype=torch.int64)
        self.rows_m = torch.arange(M_MAX, device=device, dtype=torch.int64)
        self.k_const = torch.full((), K - 1, device=device, dtype=torch.int64)

    def reset_log(self):
        with torch.no_grad():
            self.addr.fill_(-1.0)
            self.act.zero_()
            self.wcount.zero_()

    def seed_base(self, lane, mem_dict):
        """Fill this lane's base rows from a checkpoint dict (outside graphs)."""
        with torch.no_grad():
            self.baddr[:, lane].fill_(-2.0)
            items = list(mem_dict.items())[:M_MAX]
            for i, (a, v) in enumerate(items):
                self.baddr[i, lane] = float(a)
                self.bval[i, lane] = float(v & MASK)

    # ---- the graph-safe ops (pure masked-where ops; no index_put_, no syncs) ----
    def write(self, waddr, wval, wactive):
        rows = self.rows_k
        sel = (rows == self.wcount).unsqueeze(1)               # (K,1) one-hot row
        self.addr.copy_(torch.where(sel, waddr.unsqueeze(0), self.addr))
        self.val.copy_(torch.where(sel, wval.unsqueeze(0), self.val))
        self.act.copy_(torch.where(sel, wactive.unsqueeze(0), self.act))
        self.wcount += 1

    def _latest(self, tab_addr, tab_val, q, act_mask):
        """Latest matching row's value per lane; 0 if none. Static shapes."""
        match = (tab_addr == q.unsqueeze(0)) & act_mask
        any_ = match.any(dim=0)
        # first True scanning from the END = the latest write
        T = tab_addr.shape[0]
        latest = (T - 1) - match.flip(0).to(torch.int64).argmax(0)
        v = tab_val.gather(0, latest.unsqueeze(0)).squeeze(0)
        return torch.where(any_, v, torch.zeros_like(v)), any_

    def read(self, q):
        v_log, m_log = self._latest(self.addr, self.val, q, self.act > 0.5)
        v_base, _ = self._latest(self.baddr, self.bval, q,
                                 self.baddr >= 0.0)
        return torch.where(m_log, v_log, v_base)


class GraphVerifyLanes:
    """B lanes of the fp64 machine's datapath, sync-free, optionally graphed."""

    def __init__(self, instrs, B, K, device="cpu"):
        self.vm = Fp64WholeFullISAVM(instrs, B=B, device=device, mask=MASK, files={})
        self.B, self.K = B, K
        self.dev = torch.device(device)
        dt = self.vm.dtype
        # static buffers; the machine's methods read self.PC/... so rebind ONCE
        self.vm.PC = torch.zeros(B, dtype=dt, device=self.dev)
        self.vm.SP = torch.zeros(B, dtype=dt, device=self.dev)
        self.vm.BP = torch.zeros(B, dtype=dt, device=self.dev)
        self.vm.AX = torch.zeros(B, dtype=dt, device=self.dev)
        self.vm.halted = torch.zeros(B, dtype=torch.bool, device=self.dev)
        self.mem = DeviceLog(B, K, self.dev, dt)
        self.vm.mem = self.mem
        self.states = torch.zeros(K, 4, B, dtype=dt, device=self.dev)
        self.graph = None

    def step_body(self, t):
        vm = self.vm
        op_f, imm_f, in_range = vm.code.fetch(vm.PC)
        onehot = one_hot_opcode(op_f, NUM_OPS)
        (nPC, nSP, nBP, nAX, wADDR, wVAL, wACT) = vm._step_candidates(op_f, imm_f)

        def stack(d):
            return torch.stack([d[k] for k in range(NUM_OPS)], dim=-1)

        pc_c = commit_onehot(onehot, stack(nPC))
        sp_c = commit_onehot(onehot, stack(nSP))
        bp_c = commit_onehot(onehot, stack(nBP))
        ax_c = commit_onehot(onehot, stack(nAX))
        waddr = commit_onehot(onehot, stack(wADDR))
        wval = commit_onehot(onehot, stack(wVAL))
        wact = commit_onehot(onehot, stack(wACT))

        is_halt = onehot[:, isa.HALT] > 0.5
        newly = is_halt & (~vm.halted)
        alive = (~vm.halted) & (in_range > 0.5)
        af = alive.to(vm.dtype)

        vm.PC.copy_(torch.where(alive, pc_c, vm.PC))
        vm.SP.copy_(torch.where(alive, sp_c, vm.SP))
        vm.BP.copy_(torch.where(alive, bp_c, vm.BP))
        vm.AX.copy_(torch.where(alive, ax_c, vm.AX))
        self.mem.write(waddr, wval, wact * af)
        vm.halted.copy_(vm.halted | newly | (in_range <= 0.5))
        # accumulate this step's committed registers (BEFORE the update would be
        # the pre-step state; the harness compares POST-step, so store after)
        self.states[t, 0].copy_(vm.PC)
        self.states[t, 1].copy_(vm.AX)
        self.states[t, 2].copy_(vm.SP)
        self.states[t, 3].copy_(vm.BP)

    def seed(self, cps):
        with torch.no_grad():
            self.vm.PC.copy_(torch.tensor([float(c["pc"]) for c in cps],
                                          dtype=self.vm.dtype, device=self.dev))
            self.vm.AX.copy_(torch.tensor([float(c["ax"]) for c in cps],
                                          dtype=self.vm.dtype, device=self.dev))
            self.vm.SP.copy_(torch.tensor([float(c["sp"]) for c in cps],
                                          dtype=self.vm.dtype, device=self.dev))
            self.vm.BP.copy_(torch.tensor([float(c["bp"]) for c in cps],
                                          dtype=self.vm.dtype, device=self.dev))
            self.vm.halted.zero_()
            self.mem.reset_log()
            for lane, cp in enumerate(cps):
                self.mem.seed_base(lane, cp["mem"])

    def capture(self):
        """Capture ONE step (t=0 slot; states rows are rewritten per replay by
        passing t as a rotated view — simplest: capture with t=0 and COPY the
        row out per replay)."""
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.step_body(0)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.step_body(0)
        self.graph = g

    def run_segment_states(self, K):
        """Graph-safe variant: returns (K,4,B) post-step states."""
        with torch.no_grad():
            if self.graph is None:
                for t in range(K):
                    self.step_body(t)
                return self.states[:K]
            out = torch.empty(K, 4, self.B, dtype=self.vm.dtype, device=self.dev)
            for t in range(K):
                self.graph.replay()
                out[t, 0].copy_(self.vm.PC)
                out[t, 1].copy_(self.vm.AX)
                out[t, 2].copy_(self.vm.SP)
                out[t, 3].copy_(self.vm.BP)
            return out


def compare(states_dev, draft_states_t, base, K, B):
    """Vectorized acceptance gate: per-step, per-lane (pc,AX,SP,BP) vs the draft.
    ``draft_states_t``: (n,4) int64 CPU tensor of the full draft trace."""
    got = states_dev.round().to(torch.int64).cpu()          # (K,4,B)
    n = draft_states_t.shape[0]
    usable = min(B, max(0, (n - base * K) // K))
    if usable <= 0:
        return 0, 0
    want = draft_states_t[base * K:(base + usable) * K]     # (usable*K,4)
    want = want.reshape(usable, K, 4).permute(1, 2, 0)    # (K,4,usable)
    eq = (got[:, :, :usable] & MASK) == (want & MASK)       # (K,4,usable)
    ok = eq.all(dim=1)                                      # (K,usable)
    accepted = int(ok.sum())
    div = ok.numel() - accepted
    return accepted, div


LONG = [
    ("loop20k", "int main() { int s; int i; s = 0; i = 0; "
     "while (i < 20000) { s = s + i; i = i + 1; } return s & 255; }"),
    ("loop300k", "int main() { int s; int i; s = 0; i = 0; "
     "while (i < 300000) { s = s + i; i = i + 1; } return s & 255; }"),
    ("nested", "int main() { int s; int i; int j; s = 0; i = 0; "
     "while (i < 60) { j = 0; while (j < 100) { s = s + i * j; j = j + 1; } "
     "i = i + 1; } return s & 255; }"),
    ("memshuffle", "int main() { int a; int b; int t; int i; a = 3; b = 7; i = 0; "
     "while (i < 15000) { t = a; a = b; b = t + a; i = i + 1; } return b & 255; }"),
    ("mulmod", "int main() { int x; int i; x = 1; i = 0; "
     "while (i < 12000) { x = (x * 31 + 7) & 1023; i = i + 1; } return x; }"),
]


def bench(B_list, K_list, device, mode, max_rounds=6):
    torch.set_num_threads(1)
    dev = torch.device(device)
    results = []
    for name, src in LONG:
        instrs, mem = compile_c(src)
        d = Draft(instrs, mem)
        st_full, _, _, nsteps, halted = d.run(max_steps=5_000_000)
        st_t = torch.tensor([[w & MASK for w in s] for s in st_full],
                             dtype=torch.int64)
        for B in B_list:
            for K in K_list:
                cps, _ = snapshot_at(d, K)
                vl = GraphVerifyLanes(instrs, B, K, device=device)
                if mode == "graph":
                    vl.capture()
                acc = div = 0
                rounds = 0
                t0 = time.perf_counter()
                while (rounds + 1) * B < len(cps) and rounds < max_rounds:
                    seg = cps[rounds * B:(rounds + 1) * B]
                    vl.seed(seg)
                    st = vl.run_segment_states(K)
                    a, dv = compare(st, st_t, rounds * B, K, len(seg))
                    acc += a
                    div += dv
                    rounds += 1
                wall = time.perf_counter() - t0
                rate = acc / wall if wall else 0.0
                results.append(dict(program=name, B=B, K=K, mode=mode,
                                    device=str(dev), accepted=acc, divergences=div,
                                    accepted_steps_per_s=rate, wall_s=wall))
                print(f"{name:10s} B={B:4d} K={K:5d} {mode:5s} {str(dev):6s}: "
                      f"{acc:7d} accepted, {div} div, {rate:9.1f} acc/s "
                      f"({wall:.2f}s)", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mode", default="eager", choices=["eager", "graph"])
    ap.add_argument("--B", type=int, nargs="+", default=[256])
    ap.add_argument("--K", type=int, nargs="+", default=[1000])
    args = ap.parse_args()
    res = bench(args.B, args.K, args.device, args.mode)
    out = os.path.join(HERE, f"results_graph_{args.mode}_{args.device.replace(':', '_')}.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
