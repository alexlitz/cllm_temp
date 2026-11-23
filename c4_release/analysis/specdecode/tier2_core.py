#!/usr/bin/env python3
"""Tier-2 checkpoint spec-decode core (sync-free; eager or CUDA-graph replay).

Supersedes graph_verify.py's prototype with:
  * ``MachineDraft`` — a pure-Python draft with the machine's UNIFIED value-per-slot
    memory (stack == memory) and the machine's exact op semantics (signed ordering
    compares, arithmetic SHR, unsigned DIV/MOD, clamped shift counts);
  * fully vectorised seeding + acceptance (no per-lane Python);
  * ragged segments (many short programs in one batch: the CORPUS mode);
  * a capture-safe COPY of the two ALU families whose host-scalar tensor
    constructions invalidated CUDA stream capture (``GraphFp64VM``) — the shipped
    package under hf_release is untouched;
  * a machine adapter so the same core drives the fp64 whole-value machine and the
    fp32 half-limb machine.

Acceptance gate (unchanged): every lane's (pc, AX, SP, BP) is compared with the draft
at EVERY step; a mismatch is a divergence.
"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG64 = "/home/alexlitz/Documents/misc/c4_release/hf_release/c4-vm-minflop"
PKG32 = ("/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/pkg-fp32/"
         "hf_release/c4-vm-minflop-fp32")
os.environ.setdefault("PYTHONHASHSEED", "0")
MASK = 0xFFFFFFFF
NUM_OPS = 40


# --------------------------------------------------------------------------- #
# the draft
# --------------------------------------------------------------------------- #
def _sx(v):
    return v - 0x100000000 if v & 0x80000000 else v


class DraftResult:
    __slots__ = ("states", "cps", "halted", "io", "ax", "nsteps", "final_mem")


def machine_draft(code, mem0, K, pc0=0, sp0=0x400000, max_steps=20_000_000, base=0):
    """Run the draft. ``code``: list of (op, imm) ints. Returns DraftResult with
    states (n,4) int64 [pc, ax, sp, bp] AFTER each step and a checkpoint
    (pc, ax, sp, bp, mem-dict) BEFORE every K-th step."""
    # opcode ids are the shared c4 ISA (identical in both shipped packages)
    LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV = 0, 1, 2, 3, 4, 5, 6, 7, 8
    LI, LC, SI, SC, PSH = 9, 10, 11, 12, 13
    OR, XOR, AND = 14, 15, 16
    EQ, NE, LT, GT, LE, GE = 17, 18, 19, 20, 21, 22
    SHL, SHR, ADD, SUB, MUL, DIV, MOD = 23, 24, 25, 26, 27, 28, 29
    HALT, NOP = 38, 39
    M = MASK
    mem = dict(mem0 or {})
    pc, ax = pc0, 0
    sp = bp = sp0
    states = []
    cps = []
    n = len(code)
    steps = 0
    halted = io = False
    get = mem.get
    hi_pc = base + n                 # ``code`` occupies image addresses [base, base+n)
    while base <= pc < hi_pc and steps < max_steps:
        if steps % K == 0:
            cps.append((pc, ax, sp, bp, dict(mem)))
        op, imm = code[pc - base]
        i = pc
        pc += 1
        if op == IMM:
            ax = imm & M
        elif op == LEA:
            ax = (bp + 4 * imm) & M
        elif op == PSH:
            sp -= 4
            mem[sp] = ax
        elif op == LI:
            ax = get(ax, 0) & M
        elif op == SI:
            a = get(sp, 0)
            sp += 4
            mem[a] = ax & M
        elif op == ADD:
            ax = (get(sp, 0) + ax) & M
            sp += 4
        elif op == SUB:
            ax = (get(sp, 0) - ax) & M
            sp += 4
        elif op == BZ:
            if ax == 0:
                pc = imm
        elif op == BNZ:
            if ax != 0:
                pc = imm
        elif op == JMP:
            pc = imm
        elif op == LT:
            ax = 1 if _sx(get(sp, 0)) < _sx(ax) else 0
            sp += 4
        elif op == GT:
            ax = 1 if _sx(get(sp, 0)) > _sx(ax) else 0
            sp += 4
        elif op == LE:
            ax = 1 if _sx(get(sp, 0)) <= _sx(ax) else 0
            sp += 4
        elif op == GE:
            ax = 1 if _sx(get(sp, 0)) >= _sx(ax) else 0
            sp += 4
        elif op == EQ:
            ax = 1 if get(sp, 0) == ax else 0
            sp += 4
        elif op == NE:
            ax = 1 if get(sp, 0) != ax else 0
            sp += 4
        elif op == MUL:
            ax = (get(sp, 0) * ax) & M
            sp += 4
        elif op == DIV:
            v = get(sp, 0)
            sp += 4
            ax = (v // ax) & M if ax else 0
        elif op == MOD:
            v = get(sp, 0)
            sp += 4
            ax = (v % ax) & M if ax else 0
        elif op == AND:
            ax = get(sp, 0) & ax
            sp += 4
        elif op == OR:
            ax = get(sp, 0) | ax
            sp += 4
        elif op == XOR:
            ax = get(sp, 0) ^ ax
            sp += 4
        elif op == SHL:
            ax = (get(sp, 0) << min(ax, 32)) & M
            sp += 4
        elif op == SHR:
            ax = (_sx(get(sp, 0)) >> min(ax, 32)) & M
            sp += 4
        elif op == LC:
            b = get(ax, 0) & 0xFF
            ax = (b - 0x100 if b & 0x80 else b) & M
        elif op == SC:
            a = get(sp, 0)
            sp += 4
            mem[a] = ax & 0xFF
        elif op == JSR:
            sp -= 4
            mem[sp] = (i + 1) & M
            pc = imm
        elif op == ENT:
            mem[sp - 4] = bp & M
            bp = sp - 4
            sp = bp - 4 * imm
        elif op == ADJ:
            sp += 4 * imm
        elif op == LEV:
            nbp = get(bp, 0)
            npc = get(bp + 4, 0)
            sp = bp + 8
            bp = nbp
            pc = npc
        elif op == HALT:
            states.append((pc, ax, sp, bp))
            steps += 1
            halted = True
            break
        elif op == NOP:
            pass
        else:
            io = True                       # a boundary syscall: not lane-verifiable here
            pc = i
            break
        states.append((pc, ax, sp, bp))
        steps += 1
    r = DraftResult()
    r.states = (np.array(states, dtype=np.int64).reshape(-1, 4) & M)
    r.cps = cps
    r.halted, r.io, r.ax, r.nsteps = halted, io, ax & M, steps
    r.final_mem = mem
    return r


# --------------------------------------------------------------------------- #
# device-resident memory (static shapes, no syncs, graph-safe)
# --------------------------------------------------------------------------- #
class DeviceLog:
    def __init__(self, B, K, M_base, device, dtype):
        self.K, self.B, self.M = K, B, max(1, M_base)
        self.addr = torch.full((K, B), -1.0, dtype=dtype, device=device)
        self.val = torch.zeros(K, B, dtype=dtype, device=device)
        self.act = torch.zeros(K, B, dtype=torch.bool, device=device)
        self.wcount = torch.zeros((), dtype=torch.int64, device=device)
        self.baddr = torch.full((self.M, B), -2.0, dtype=dtype, device=device)
        self.bval = torch.zeros(self.M, B, dtype=dtype, device=device)
        self.rows_k = torch.arange(K, device=device, dtype=torch.int64).unsqueeze(1)
        self._memo = {}

    def begin_step(self):
        self._memo = {}

    def reset(self, baddr, bval):
        with torch.no_grad():
            self.addr.fill_(-1.0)
            self.act.zero_()
            self.wcount.zero_()
            self.baddr.copy_(baddr)
            self.bval.copy_(bval)

    def write(self, waddr, wval, wactive):
        sel = (self.rows_k == self.wcount)                     # (K,1)
        self.addr.copy_(torch.where(sel, waddr.unsqueeze(0), self.addr))
        self.val.copy_(torch.where(sel, wval.unsqueeze(0), self.val))
        self.act.copy_(torch.where(sel, (wactive > 0.5).unsqueeze(0), self.act))
        self.wcount += 1

    @staticmethod
    def _latest(tab_addr, tab_val, q, act):
        match = (tab_addr == q.unsqueeze(0))
        if act is not None:
            match = match & act
        any_ = match.any(dim=0)
        T = tab_addr.shape[0]
        latest = (T - 1) - match.flip(0).to(torch.uint8).argmax(0)
        v = tab_val.gather(0, latest.unsqueeze(0)).squeeze(0)
        return v, any_

    def read(self, q):
        key = id(q)
        hit = self._memo.get(key)
        if hit is not None:
            return hit
        v_log, m_log = self._latest(self.addr, self.val, q, self.act)
        v_base, m_base = self._latest(self.baddr, self.bval, q, None)
        out = torch.where(m_log, v_log, torch.where(m_base, v_base,
                                                    torch.zeros_like(v_base)))
        self._memo[key] = out
        return out


# --------------------------------------------------------------------------- #
# machine adapters
# --------------------------------------------------------------------------- #
def make_fp64(instrs, B, device):
    """The shipped fp64 datapath with a capture-safe COPY of two ALU families."""
    if PKG64 not in sys.path:
        sys.path.insert(0, PKG64)
    from c4vm_minflop import isa
    from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM, _MASK32, DT
    from c4vm_minflop.vm_runtime import fp_mask

    class GraphFp64VM(Fp64WholeFullISAVM):
        """Byte-identical arithmetic to the shipped class. The ONLY differences:
        host-scalar tensors that the shipped methods construct per call
        (``torch.tensor(2.0, device=...)`` in the shift family; the module-level
        CPU ``_POW16.to(device)`` ladder in the log-sink reciprocal) are hoisted
        to buffers created once in ``__init__``. Both are H2D copies, which are
        illegal inside CUDA stream capture."""

        def _hoist(self):
            dev = self.device
            self._two = torch.full((), 2.0, dtype=DT, device=dev)
            self._pow16 = (16.0 ** torch.arange(8, dtype=DT)).to(dev)
            self._nib_sh = (4 * torch.arange(8, dtype=torch.int64)).to(dev)

        def _shift_candidates(self, v, n):
            m = self.mask
            width_bits = int(m).bit_length()
            n_shl = torch.clamp(n, max=float(width_bits))
            shl = fp_mask(v * torch.pow(self._two, n_shl), m)
            sign = float((m >> 1) + 1)
            v_signed = torch.where(v >= sign, v - float(m + 1), v)
            n_shr = torch.clamp(n, max=float(width_bits))
            shr = fp_mask(torch.floor(v_signed / torch.pow(self._two, n_shr)), m)
            return {isa.SHL: shl, isa.SHR: shr}

        def _recip(self, b):
            mm = (b.round().to(torch.int64) - 1) & _MASK32
            d = ((mm.unsqueeze(-1) >> self._nib_sh) & 0xF).to(DT)            # (B,8)
            logv = torch.where(d > 0, torch.log(self._pow16 * d),
                               torch.full_like(d, -1e30))
            mx = torch.clamp(logv.max(dim=-1).values, min=0.0)
            denom = torch.exp(-mx) + torch.exp(logv - mx.unsqueeze(-1)).sum(dim=-1)
            return torch.exp(-mx) / denom

        def _divmod_candidates(self, v, d):
            m = self.mask
            a, b = fp_mask(v, m), fp_mask(d, m)
            q = (a * self._recip(b)).round()
            q = q.round()
            ai = a.round().to(torch.int64)
            bi = b.round().to(torch.int64)
            qi = q.round().to(torch.int64)
            hi = qi * bi
            q = torch.where(hi > ai, q - 1.0, q)
            q = torch.where(hi + bi <= ai, q + 1.0, q)
            qi = q.round().to(torch.int64)
            r = (ai - qi * bi)
            zb = (b == 0.0)
            q = torch.where(zb, torch.zeros_like(q), q)
            r = torch.where(zb, ai, r)
            r = (r & _MASK32).to(DT)
            q = torch.where(zb, torch.zeros_like(q), q)
            r = torch.where(zb, torch.zeros_like(r), r)
            return {isa.DIV: fp_mask(q, m), isa.MOD: fp_mask(r, m)}

    vm = GraphFp64VM(instrs, B=B, device=device, mask=_MASK32, files={})
    vm._hoist()
    return vm


class Fp64Adapter:
    """Registers = four fp64 (B,) buffers; step = the machine's own candidates +
    one-hot commit (identical to CleverVM.step, minus host syncs)."""
    name = "fp64"

    def __init__(self, instrs, B, K, M_base, device):
        if PKG64 not in sys.path:
            sys.path.insert(0, PKG64)
        from c4vm_minflop import isa
        from c4vm_minflop.vm_runtime import one_hot_opcode, commit_onehot
        self.isa, self._oh, self._commit = isa, one_hot_opcode, commit_onehot
        self.vm = vm = make_fp64(instrs, B, device)
        self.B, self.K, self.dev = B, K, torch.device(device)
        dt = vm.dtype
        for r in ("PC", "SP", "BP", "AX"):
            setattr(vm, r, torch.zeros(B, dtype=dt, device=self.dev))
        vm.halted = torch.zeros(B, dtype=torch.bool, device=self.dev)
        self.mem = DeviceLog(B, K, M_base, self.dev, dt)
        vm.mem = self.mem
        self.cur = torch.zeros(4, B, dtype=dt, device=self.dev)

    def seed(self, regs, baddr, bval):
        """regs: (4,B) fp64 device tensor [pc, ax, sp, bp]."""
        vm = self.vm
        with torch.no_grad():
            vm.PC.copy_(regs[0])
            vm.AX.copy_(regs[1])
            vm.SP.copy_(regs[2])
            vm.BP.copy_(regs[3])
            vm.halted.zero_()
            self.mem.reset(baddr, bval)

    def step_body(self):
        vm, isa = self.vm, self.isa
        self.mem.begin_step()
        op_f, imm_f, in_range = vm.code.fetch(vm.PC)
        onehot = self._oh(op_f, NUM_OPS)
        (nPC, nSP, nBP, nAX, wADDR, wVAL, wACT) = vm._step_candidates(op_f, imm_f)

        def stack(d):
            return torch.stack([d[k] for k in range(NUM_OPS)], dim=-1)

        c = self._commit
        pc_c, sp_c = c(onehot, stack(nPC)), c(onehot, stack(nSP))
        bp_c, ax_c = c(onehot, stack(nBP)), c(onehot, stack(nAX))
        waddr, wval = c(onehot, stack(wADDR)), c(onehot, stack(wVAL))
        wact = c(onehot, stack(wACT))
        is_halt = onehot[:, isa.HALT] > 0.5
        newly = is_halt & (~vm.halted)
        alive = (~vm.halted) & (in_range > 0.5)
        vm.PC.copy_(torch.where(alive, pc_c, vm.PC))
        vm.SP.copy_(torch.where(alive, sp_c, vm.SP))
        vm.BP.copy_(torch.where(alive, bp_c, vm.BP))
        vm.AX.copy_(torch.where(alive, ax_c, vm.AX))
        self.mem.write(waddr, wval, wact * alive.to(vm.dtype))
        vm.halted.copy_(vm.halted | newly | (in_range <= 0.5))
        self.cur.copy_(torch.stack([vm.PC, vm.AX, vm.SP, vm.BP]))

    def seed_np(self, regs, baddr, bval):
        """numpy (B,4) int-valued regs, (B,M) base addr (-2 = empty) / val."""
        dev = self.dev
        self.seed(torch.from_numpy(regs).to(dev).t().contiguous(),
                  torch.from_numpy(baddr).to(dev).t().contiguous(),
                  torch.from_numpy(bval).to(dev).t().contiguous())

    def dump_log(self):
        m = self.mem
        return (m.addr.round().to(torch.int64).cpu().numpy(),
                (m.val.round().to(torch.int64) & MASK).cpu().numpy(),
                m.act.cpu().numpy())

    @staticmethod
    def decode(out):
        """(K,4,B) fp64 accumulated registers -> (K,4,B) int64, masked."""
        return out.round().to(torch.int64) & MASK


# --------------------------------------------------------------------------- #
# the lane runner
# --------------------------------------------------------------------------- #
class Tier2Lanes:
    def __init__(self, adapter, mode="eager"):
        self.a = adapter
        self.B, self.K, self.dev = adapter.B, adapter.K, adapter.dev
        self.out = torch.zeros(self.K, adapter.cur.shape[0], self.B,
                               dtype=adapter.cur.dtype, device=self.dev)
        self.graph = None
        self.mode = mode
        self.capture_error = None
        if mode == "graph":
            self._capture()

    def _capture(self):
        a = self.a
        try:
            with torch.no_grad():
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        a.step_body()
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    a.step_body()
                self.graph = g
        except Exception as e:                      # record the exact blocker
            self.capture_error = f"{type(e).__name__}: {str(e)[:200]}"
            self.graph = None

    def run(self, K=None):
        K = self.K if K is None else K
        a, out = self.a, self.out
        with torch.no_grad():
            if self.graph is not None:
                rep = self.graph.replay
                for t in range(K):
                    rep()
                    out[t].copy_(a.cur)
            else:
                for t in range(K):
                    a.step_body()
                    out[t].copy_(a.cur)
        return out


class SegmentPack:
    """All segments of a workload as padded arrays (built once, on CPU)."""

    def __init__(self, K):
        self.K = K
        self.regs, self.lens, self.want, self.mems, self.owner = [], [], [], [], []
        self.mem_after = []          # draft memory AFTER each segment (for memcheck)

    def add_program(self, dr, owner):
        K = self.K
        n = dr.states.shape[0]
        for si, cp in enumerate(dr.cps):
            lo = si * K
            if lo >= n:
                break
            seg = dr.states[lo:lo + K]
            self.regs.append(cp[:4])
            self.lens.append(seg.shape[0])
            self.want.append(seg)
            self.mems.append(cp[4])
            self.owner.append((owner, lo))
            self.mem_after.append(dr.cps[si + 1][4] if si + 1 < len(dr.cps)
                                  and (si + 1) * K < n else dr.final_mem)

    def finalize(self):
        S, K = len(self.regs), self.K
        self.S = S
        self.M = max(1, max((len(m) for m in self.mems), default=1))
        self.regs_np = (np.array(self.regs, dtype=np.int64).reshape(S, 4) & MASK
                        ).astype(np.float64)
        self.lens_np = np.array(self.lens, dtype=np.int64)
        want = np.zeros((S, K, 4), dtype=np.int64)
        for i, w in enumerate(self.want):
            want[i, :w.shape[0]] = w
        self.want_np = want
        baddr = np.full((S, self.M), -2.0, dtype=np.float64)
        bval = np.zeros((S, self.M), dtype=np.float64)
        for i, m in enumerate(self.mems):
            if m:
                ks = np.fromiter(m.keys(), dtype=np.int64, count=len(m))
                vs = np.fromiter(m.values(), dtype=np.int64, count=len(m))
                baddr[i, :len(m)] = ks.astype(np.float64)
                bval[i, :len(m)] = (vs & MASK).astype(np.float64)
        self.baddr_np, self.bval_np = baddr, bval
        self.mems_in = self.mems
        self.want = self.mems = None
        return self


def verify_pack(pack, lanes, max_rounds=None, timing=None, memcheck=None):
    """Run every segment of ``pack`` through ``lanes``; returns
    (accepted, divergences, seg_ok (S,) bool, seg_first_div (S,) int [-1=none])."""
    B, K, dev = lanes.B, lanes.K, lanes.dev
    S = pack.S
    seg_ok = np.ones(S, dtype=bool)
    seg_first = np.full(S, -1, dtype=np.int64)
    acc = div = 0
    t_seed = t_run = t_cmp = 0.0
    trange = torch.arange(K, device=dev).unsqueeze(1)                 # (K,1)
    rounds = 0
    for lo in range(0, S, B):
        if max_rounds is not None and rounds >= max_rounds:
            break
        rounds += 1
        hi = min(S, lo + B)
        nb = hi - lo
        t0 = time.perf_counter()
        regs = np.zeros((B, 4), dtype=np.float64)
        regs[:nb] = pack.regs_np[lo:hi]
        ba = np.full((B, pack.M), -2.0)
        bv = np.zeros((B, pack.M))
        ba[:nb] = pack.baddr_np[lo:hi]
        bv[:nb] = pack.bval_np[lo:hi]
        lens = np.zeros(B, dtype=np.int64)
        lens[:nb] = pack.lens_np[lo:hi]
        want = np.zeros((B, K, 4), dtype=np.int64)
        want[:nb] = pack.want_np[lo:hi]
        lens_t = torch.from_numpy(lens).to(dev)
        want_t = torch.from_numpy(want).to(dev).permute(1, 2, 0)      # (K,4,B)
        lanes.a.seed_np(regs, ba, bv)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        out = lanes.run()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        got = lanes.a.decode(out)
        ok = (got == want_t).all(dim=1)                               # (K,B)
        valid = trange < lens_t.unsqueeze(0)                          # (K,B)
        bad = (~ok) & valid
        acc += int((ok & valid).sum())
        div += int(bad.sum())
        lane_bad = bad.any(dim=0)
        first = torch.where(lane_bad, bad.to(torch.uint8).argmax(0),
                            torch.full_like(lens_t, -1))
        seg_ok[lo:hi] = (~lane_bad[:nb]).cpu().numpy()
        seg_first[lo:hi] = first[:nb].cpu().numpy()
        if memcheck is not None:
            la, lv, lact = lanes.a.dump_log()                     # (K,B) each
            for l in range(nb):
                sidx = lo + l
                m = dict(pack.mems_in[sidx])
                for t in range(int(pack.lens_np[sidx])):
                    if lact[t, l]:
                        m[int(la[t, l])] = int(lv[t, l])
                want_m = pack.mem_after[sidx]
                ok_m = all(m.get(k, 0) == (v & MASK) for k, v in want_m.items()) and \
                    all((want_m.get(k, 0) & MASK) == v for k, v in m.items())
                memcheck["segments"] = memcheck.get("segments", 0) + 1
                memcheck["cells"] = memcheck.get("cells", 0) + len(want_m)
                if not ok_m:
                    memcheck.setdefault("bad_segments", []).append(sidx)
        t3 = time.perf_counter()
        t_seed += t1 - t0
        t_run += t2 - t1
        t_cmp += t3 - t2
    if timing is not None:
        timing.update(seed=t_seed, run=t_run, compare=t_cmp, rounds=rounds)
    return acc, div, seg_ok, seg_first


def gpu_contention():
    """Other processes' load on the visible GPU, recorded with each number."""
    try:
        import subprocess
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=10).stdout.strip().splitlines()
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True,
                              text=True, timeout=10).stdout.strip().splitlines()
        return {"gpus": q, "compute_apps": len([a for a in apps if a.strip()]),
                "self_pid": os.getpid()}
    except Exception as e:
        return {"error": str(e)[:80]}
