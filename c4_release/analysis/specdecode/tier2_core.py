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

Acceptance gate (2026-11-23, docs/FIX_SPECVERIFY_AND_OWNFORWARD.md): ``verify_pack``
defaults to the SOUND rule C0-C7 -- boot checkpoint == boot state (C0), lane registers
== draft at every step (C1), each checkpoint's registers (C2) and memory (C3) == the
previous lane's computed end state, only lane-executable ops inside the program (C4),
a halt claim is a fetched HALT (C5), lane registers / writes / checkpoints canonical
(C6), one checkpoint per K steps (C7).  Accepted = the verified per-program PREFIX.
The old per-step-registers-only rule (C1 alone) is UNSOUND against an arbitrary draft
(docs/PROOF_FASTPATH_SOUNDNESS.md S1) and survives only behind
``verify_pack(..., unsafe_register_only=True)``.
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


def _mixed_runtime_alias():
    """LLMVM_RUNTIME=mixed (docs/LLMVM_MIXED.md): the 'fp32' machine is the local variant
    package hf_release/c4-vm-minflop-mixed.  Its module c4vm_minflop_mixed is served under the
    fp32 package's module name (every submodule, on import), and Fp32LimbFullISAVM is bound to
    MixedFullISAVM -- exactly what the variant's api.py does."""
    import importlib, importlib.abc, importlib.util
    root = os.environ.get("LLMVM_MIXED_PACKAGE", os.path.abspath(
        os.path.join(HERE, "..", "..", "..", "hf_release", "c4-vm-minflop-mixed")))
    if root not in sys.path:
        sys.path.insert(0, root)

    class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path, target=None):
            if name == "c4vm_minflop_fp32" or name.startswith("c4vm_minflop_fp32."):
                return importlib.util.spec_from_loader(name, self)
            return None

        def create_module(self, spec):
            return importlib.import_module(spec.name.replace("c4vm_minflop_fp32", "c4vm_minflop_mixed", 1))

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _Alias())
    FL = importlib.import_module("c4vm_minflop_fp32.fp32_limb")
    FL.Fp32LimbFullISAVM = importlib.import_module("c4vm_minflop_mixed.mixed").MixedFullISAVM
    return root


RUNTIME = os.environ.get("LLMVM_RUNTIME", "fp32")
if RUNTIME == "mixed":
    PKG32 = _mixed_runtime_alias()
MASK = 0xFFFFFFFF
NUM_OPS = 40


# --------------------------------------------------------------------------- #
# the draft
# --------------------------------------------------------------------------- #
def _sx(v):
    return v - 0x100000000 if v & 0x80000000 else v


class DraftResult:
    __slots__ = ("states", "cps", "halted", "io", "ax", "nsteps", "final_mem")


def machine_draft(code, mem0, K, pc0=0, sp0=0x400000, max_steps=20_000_000, base=0,
                  ax0=0, bp0=None):
    """Run the draft. ``code``: list of (op, imm) ints. Returns DraftResult with
    states (n,4) int64 [pc, ax, sp, bp] AFTER each step and a checkpoint
    (pc, ax, sp, bp, mem-dict) BEFORE every K-th step.  ``ax0``/``bp0`` resume the
    draft from an arbitrary state (defaults = boot: AX 0, BP = SP)."""
    # opcode ids are the shared c4 ISA (identical in both shipped packages)
    LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV = 0, 1, 2, 3, 4, 5, 6, 7, 8
    LI, LC, SI, SC, PSH = 9, 10, 11, 12, 13
    OR, XOR, AND = 14, 15, 16
    EQ, NE, LT, GT, LE, GE = 17, 18, 19, 20, 21, 22
    SHL, SHR, ADD, SUB, MUL, DIV, MOD = 23, 24, 25, 26, 27, 28, 29
    HALT, NOP = 38, 39
    M = MASK
    mem = dict(mem0 or {})
    pc, ax = pc0, ax0
    sp = sp0
    bp = sp0 if bp0 is None else bp0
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
    from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM, _MASK32, DT, _opt_flag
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
            # EXACT powers of two, computed on the CPU (where torch.pow(2.0, n) is exact)
            # and copied once.  On CUDA, fp64 torch.pow(2.0, n) is NOT exact for
            # n in {11, 21, 29, 31} (2^21 -> 2097151.9999999998; measured,
            # analysis/speculation_all), which made GPU lanes disagree with the shipped
            # CPU machine on SHL/SHR and on the bitwise place-value ladder.  Integer
            # exponents use this table; anything else falls back to torch.pow, so on the
            # CPU every result is bit-identical to the shipped method.
            self._pow2tab = (2.0 ** torch.arange(0, 65, dtype=DT)).to(dev)
            self._pow2_exact = os.environ.get("C4_T2_CUDA_POW", "0") != "1"
            self._pow16 = (16.0 ** torch.arange(8, dtype=DT)).to(dev)
            self._nib_sh = (4 * torch.arange(8, dtype=torch.int64)).to(dev)

        def _p2(self, e):
            p = torch.pow(self._two, e)
            if not self._pow2_exact:
                return p
            ok = (e == e.round()) & (e >= 0) & (e <= 64)
            tab = self._pow2tab[e.clamp(0, 64).round().to(torch.int64)]
            return torch.where(ok, tab, p)

        def _shift_candidates(self, v, n):
            m = self.mask
            width_bits = int(m).bit_length()
            n_shl = torch.clamp(n, max=float(width_bits))
            shl = fp_mask(v * self._p2(n_shl), m)
            sign = float((m >> 1) + 1)
            v_signed = torch.where(v >= sign, v - float(m + 1), v)
            n_shr = torch.clamp(n, max=float(width_bits))
            shr = fp_mask(torch.floor(v_signed / self._p2(n_shr)), m)
            return {isa.SHL: shl, isa.SHR: shr}

        def _bitwise_candidates(self, a, b):
            """The shipped vectorised bit-explode method, with the place-value ladder
            taken from the exact table (shipped: ``2.0 ** shifts``, exact on the CPU,
            inexact on CUDA at 2^11/2^21/2^29/2^31)."""
            if not self._pow2_exact:
                return super()._bitwise_candidates(a, b)
            import torch.nn.functional as F_
            m = self.mask
            nbits = int(m).bit_length()
            S = 1.0e6
            ai = fp_mask(a, m).round().to(torch.int64)
            bi = fp_mask(b, m).round().to(torch.int64)
            shifts = self._nbit_shifts[:nbits]
            abits = ((ai.unsqueeze(-1) >> shifts) & 1).to(DT)
            bbits = ((bi.unsqueeze(-1) >> shifts) & 1).to(DT)
            if not _opt_flag("C4_OPT_MUL_LEAN"):
                prod = (F_.silu(S * abits) + F_.silu(-S * abits)) * bbits / S
            else:
                prod = F_.silu(S * abits) * bbits / S
            pw = self._pow2tab[:nbits]
            out = {}
            for op, (ca, cb, cp) in (("OR", (1.0, 1.0, -1.0)),
                                     ("AND", (0.0, 0.0, 1.0)),
                                     ("XOR", (1.0, 1.0, -2.0))):
                rbits = ca * abits + cb * bbits + cp * prod
                out[getattr(isa, op)] = fp_mask((rbits * pw).sum(-1), m)
            return out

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
    vm._nbit_shifts = torch.arange(64, device=vm.device)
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
        assert (isa.OPEN, isa.READ, isa.CLOS, isa.PRTF) == IO_OPS and isa.HALT == HALT_OP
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

    def regs_int(self, out):
        """(K,4,B) raw fp64 lane registers -> (int64 values, (K,B) canonical flag): every
        register an integer in [0, 2^32), SP and BP <= 2^32 - 8 (check C6 -- the range
        on which the device write-log equals the shipped CAM, which masks addresses)."""
        r = out.round()
        ok = ((r == out) & (out >= 0) & (out <= MASK)).all(dim=1)
        ok = ok & (out[:, 2:] <= MASK - 8).all(dim=1)
        return r.to(torch.int64), ok

    def log_int(self):
        """The lane write-log as int64 (addr, val, act) + per-row canonical flag (C6)."""
        m = self.mem
        canon = lambda x: (x.round() == x) & (x >= 0) & (x <= MASK)  # noqa: E731
        ok = ~m.act | (canon(m.addr) & canon(m.val))
        return (m.addr.round().to(torch.int64), m.val.round().to(torch.int64), m.act, ok)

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


# --------------------------------------------------------------------------- #
# acceptance
# --------------------------------------------------------------------------- #
# Opcode ids of the shared c4 ISA (identical in both shipped packages; asserted
# against the package isa in Fp64Adapter / Fp32Adapter).
IO_OPS = (30, 31, 32, 33)                   # OPEN READ CLOS PRTF: serial step intercepts them
HALT_OP = 38
LANE_OPS = np.zeros(64, dtype=bool)         # ops the lane datapath executes itself
LANE_OPS[list(range(0, 30)) + [34, 35, 36, 37, 38, 39]] = True

# check names (docs/PROOF_FASTPATH_SOUNDNESS.md §1, docs/FIX_SPECVERIFY_AND_OWNFORWARD.md)
CHECKS = ("C0_boot", "C1_step_regs", "C2_seam_regs", "C3_seam_mem", "C4_lane_op",
          "C5_halt", "C6_canonical", "C7_shape", "unverified")


class SegmentPack:
    """All segments of a workload as padded arrays (built once, on CPU).

    ``add_program`` also runs the draft-side checks of the SOUND acceptance rule on the
    host (C0 boot, C2 seam registers, C4 lane-executable op at every step's PC, C5 halt
    claim, C6 canonical checkpoints, C7 segment shape); the lane-side checks (C1, C3,
    C6 on lane registers / writes) run in ``verify_pack``.  The draft is UNTRUSTED:
    nothing it supplies is accepted unless one of these checks ties it to the boot
    state or to a lane's computed state."""

    def __init__(self, K):
        self.K = K
        self.regs, self.lens, self.want, self.mems, self.owner = [], [], [], [], []
        self.mem_after = []          # draft memory AFTER each segment (for memcheck)
        self.interior = []           # segment has a next checkpoint (a seam to check)
        self.host_first = []         # first failing step (in segment) from host checks, -1 none
        self.host_why = []
        self.progs = []              # per program: owner, seg range, steps, boot/halt verdicts
        self.t_host_checks = 0.0
        self.sound_ready = True      # False once a program was added without boot/code

    def add_program(self, dr, owner, boot=None, code=None, code_base=0):
        """dr: DraftResult (untrusted).  boot=(pc0, sp0, mem0): the serial machine's boot
        state; code: THIS program's instructions ((op, imm) pairs or bare ops) occupying
        image addresses [code_base, code_base + len(code)) -- every step's PC must stay
        inside it (C4).  Without boot/code only the UNSAFE register-only rule can be run
        on this pack."""
        K = self.K
        n = dr.states.shape[0]
        states = np.asarray(dr.states, dtype=np.int64).reshape(-1, 4)
        cps = dr.cps
        S = (n + K - 1) // K
        s0 = len(self.regs)
        checked = boot is not None and code is not None
        self.sound_ready &= checked
        first = np.full(S, -1, dtype=np.int64)
        why = [None] * S

        def fail(seg, t, check):
            if 0 <= seg < S and (first[seg] < 0 or t < first[seg]):
                first[seg], why[seg] = t, check

        ncp = min(S, len(cps))                  # checkpoints that start a segment
        rl = [cps[i][:4] for i in range(ncp)]
        try:
            raw = np.array(rl, dtype=np.int64).reshape(ncp, 4)
        except OverflowError:                   # a draft value beyond int64: non-canonical
            raw = np.array([[v if -2 ** 62 < v < 2 ** 62 else -1 for v in r] for r in rl],
                           dtype=np.int64).reshape(ncp, 4)
        boot_ok = halt_ok = False
        t0 = time.perf_counter()                # host-side check time (C0 C2 C4-C7)
        if checked:
            ops = np.asarray([c[0] if isinstance(c, (tuple, list)) else c for c in code],
                             dtype=np.int64)
            lo_pc, hi_pc = code_base, code_base + len(ops)
            pc0, sp0, mem0 = boot
            nz = lambda m: {int(k) & MASK: int(v) & MASK for k, v in m.items()  # noqa: E731
                            if int(v) & MASK}
            canon_keys = lambda m: all(isinstance(k, (int, np.integer))  # noqa: E731
                                       and not isinstance(k, bool) and 0 <= k <= MASK
                                       for k in m)
            # C0 boot
            boot_ok = bool(ncp) and tuple(int(v) for v in raw[0]) == (pc0, 0, sp0, sp0) \
                and canon_keys(cps[0][4]) and nz(cps[0][4]) == nz(mem0 or {})
            # C7 shape: one checkpoint per segment (extra checkpoints are ignored)
            for s in range(ncp, S):
                fail(s, 0, "C7_shape")
            # C6 canonical checkpoint registers (a segment's seed) -- and so the seam
            # into it (C3); checkpoint memory keys are checked in finalize()
            hi_ = np.array([MASK, MASK, MASK - 8, MASK - 8], dtype=np.int64)
            for s in np.nonzero(((raw < 0) | (raw > hi_)).any(axis=1))[0]:
                fail(int(s), 0, "C6_canonical")
                fail(int(s) - 1, K, "C3_seam_mem")
            # C2 seam registers: cps[s+1] == the (lane-verified) last state of segment s
            if ncp > 1:
                last = states[K - 1:(ncp - 1) * K:K]
                for s in np.nonzero((raw[1:] != last).any(axis=1))[0]:
                    fail(int(s), K, "C2_seam_regs")
            # C4 every step's pre-state PC is in this program's code and its op is one the
            # lane datapath executes itself (I/O ops are intercepted by the serial step)
            if n:
                pre = np.empty(n, dtype=np.int64)
                pre[0] = raw[0, 0] if ncp else -1
                pre[1:] = states[:-1, 0]
                okpc = (ops >= 0) & (ops < 64) & LANE_OPS[ops & 63]    # per code address
                rel = pre - lo_pc
                inr = (rel >= 0) & (rel < len(ops))
                ok = okpc[np.where(inr, rel, 0)] & inr
                bad = np.flatnonzero(~ok)
                if bad.size:
                    t = int(bad[0])
                    fail(t // K, t % K, "C4_lane_op")
                # C5 a halt claim must be a fetched HALT at the last step
                halt_ok = bool(dr.halted) and bool(inr[-1]) and int(ops[rel[-1]]) == HALT_OP
        self.t_host_checks += time.perf_counter() - t0
        rawm = raw & MASK
        for si in range(ncp):
            lo = si * K
            if lo >= n:
                break
            cp = cps[si]
            self.regs.append(rawm[si])
            self.lens.append(min(K, n - lo))
            self.want.append(states[lo:lo + K])
            self.mems.append(cp[4])
            self.owner.append((owner, lo))
            interior = si + 1 < ncp and (si + 1) * K < n
            self.mem_after.append(cps[si + 1][4] if interior else dr.final_mem)
            self.interior.append(interior)
            self.host_first.append(int(first[si]))
            self.host_why.append(why[si])
        self.progs.append(dict(owner=owner, seg_lo=s0, seg_hi=len(self.regs), steps=n,
                               checked=checked, boot_ok=boot_ok, halt_claim=bool(dr.halted),
                               halt_ok=halt_ok, missing_segments=max(0, S - len(cps))))

    def finalize(self):
        S, K = len(self.regs), self.K
        self.S = S
        self.M = max(1, max((len(m) for m in self.mems), default=1))
        self.regs_np = np.array(self.regs, dtype=np.int64).reshape(S, 4).astype(np.float64)
        self.lens_np = np.array(self.lens, dtype=np.int64)
        want = np.zeros((S, K, 4), dtype=np.int64)
        for i, w in enumerate(self.want):
            want[i, :w.shape[0]] = w
        self.want_np = want
        addr = np.full((S, self.M), -2, dtype=np.int64)
        val = np.zeros((S, self.M), dtype=np.int64)
        key_ok = np.ones(S, dtype=bool)
        for i, m in enumerate(self.mems):
            if m:
                ks = np.array(list(m.keys()))
                if ks.dtype.kind not in "iu" or ks.min() < 0 or ks.max() > MASK:
                    key_ok[i] = False               # float / bool / out-of-range keys
                    ks = np.fromiter((int(k) & MASK for k in m.keys()), dtype=np.int64,
                                     count=len(m))
                vs = np.fromiter((int(v) & MASK for v in m.values()), dtype=np.int64,
                                 count=len(m))
                addr[i, :len(m)] = ks
                val[i, :len(m)] = vs
        t0 = time.perf_counter()
        # C6 canonical checkpoint memory (keys checked above: integers in [0, 2^32)); a
        # bad checkpoint fails its own segment at step 0 and the seam into it (C3)
        self.interior_np = np.array(self.interior, dtype=bool)
        hf = np.array(self.host_first, dtype=np.int64)
        for i in np.nonzero(~key_ok)[0]:
            if hf[i] < 0 or hf[i] > 0:
                hf[i], self.host_why[i] = 0, "C6_canonical"
            if i > 0 and self.interior_np[i - 1] and (hf[i - 1] < 0 or hf[i - 1] > K):
                hf[i - 1], self.host_why[i - 1] = K, "C3_seam_mem"
        self.host_first_np = hf
        self.baddr_np, self.bval_np = addr.astype(np.float64), val.astype(np.float64)
        self.baddr_i, self.bval_i = addr, val
        # the next checkpoint of an interior segment IS the next segment's seed table
        self.naddr_i = np.full_like(addr, -2)
        self.nval_i = np.zeros_like(val)
        if S > 1:
            inter = self.interior_np[:-1]
            self.naddr_i[:-1][inter] = addr[1:][inter]
            self.nval_i[:-1][inter] = val[1:][inter]
        self.t_host_checks += time.perf_counter() - t0
        self.mems_in = self.mems
        self.want = self.mems = None
        return self


def _lookup(tab_a, tab_v, tab_ok, q):
    """Latest matching row of a (T,b) table for (Q,b) queries -> (value, hit), (Q,b)."""
    match = (tab_a.unsqueeze(0) == q.unsqueeze(1)) & tab_ok.unsqueeze(0)      # (Q,T,b)
    hit = match.any(dim=1)
    T_ = tab_a.shape[0]
    idx = (T_ - 1) - match.flip(1).to(torch.uint8).argmax(dim=1)              # (Q,b)
    return tab_v.gather(0, idx), hit


def seam_memory_equal(la, lv, lact, ba, bv, na, nv, lanes_sel, chunk_elems=1 << 25):
    """C3 on device.  Lane memory after a segment is the function
        F(q) = latest active log write to q, else the seeded base value at q, else 0
    (exactly DeviceLog.read); the next checkpoint's memory is G(q) = its table value at
    q, else 0.  Both are 0 off the union of the three address sets, so F == G iff
    F(q) == G(q) for every q in (base addrs) u (active log addrs) u (next addrs).
    For a query that IS a row of the base (next) table, that row's value is used
    directly as F's base term (G); with duplicate keys this compares every duplicate
    row, which can only reject more (never accept a memory the lane would read
    differently).  All int64; padding rows < 0.  Shapes: la/lv/lact (K,B);
    ba/bv/na/nv (M,B).  Returns (B,) bool (True where equal or lane not selected)."""
    K, B = la.shape
    out = torch.ones(B, dtype=torch.bool, device=la.device)
    sel_idx = torch.nonzero(lanes_sel).flatten()
    if sel_idx.numel() == 0:
        return out
    # tables are packed at the front (rows 0..len-1, padding after): trim the padding
    # every selected lane shares (M is the workload-wide maximum)
    mb = max(1, int((ba[:, sel_idx] >= 0).sum(0).max()))
    mn = max(1, int((na[:, sel_idx] >= 0).sum(0).max()))
    ba, bv, na, nv = ba[:mb], bv[:mb], na[:mn], nv[:mn]
    M = max(mb, mn)
    step = max(1, chunk_elems // max(1, (2 * M + K) * (M + K)))
    for c0 in range(0, int(sel_idx.numel()), step):
        ix = sel_idx[c0:c0 + step]
        la_, lv_, lk_ = la[:, ix], lv[:, ix], lact[:, ix]
        ba_, bv_, na_, nv_ = ba[:, ix], bv[:, ix], na[:, ix], nv[:, ix]
        bok, nok = ba_ >= 0, na_ >= 0
        z = torch.zeros_like
        # (1) base-table addresses
        fl, hl = _lookup(la_, lv_, lk_, ba_)
        F = torch.where(hl, fl, bv_)
        g, hg = _lookup(na_, nv_, nok, ba_)
        e1 = ((F == torch.where(hg, g, z(g))) | ~bok).all(dim=0)
        # (2) active log addresses (F = the log's latest value, always a hit)
        fl, _ = _lookup(la_, lv_, lk_, la_)
        g, hg = _lookup(na_, nv_, nok, la_)
        e2 = ((fl == torch.where(hg, g, z(g))) | ~lk_).all(dim=0)
        # (3) next-table addresses
        fl, hl = _lookup(la_, lv_, lk_, na_)
        fb, hb = _lookup(ba_, bv_, bok, na_)
        F = torch.where(hl, fl, torch.where(hb, fb, z(fb)))
        e3 = ((F == nv_) | ~nok).all(dim=0)
        out[ix] = e1 & e2 & e3
    return out


def verify_pack(pack, lanes, max_rounds=None, timing=None, memcheck=None,
                unsafe_register_only=False, report=None):
    """Run every segment of ``pack`` through ``lanes``.

    DEFAULT = the SOUND rule (C0-C7, docs/FIX_SPECVERIFY_AND_OWNFORWARD.md): a step is
    accepted only if it lies in the verified PREFIX of its program, i.e. before the
    first failure of any check.  Every accepted step then equals the serial machine
    (Theorem S of docs/PROOF_FASTPATH_SOUNDNESS.md, against an ARBITRARY draft).

    ``unsafe_register_only=True`` is the pre-2026-11-23 rule (C1 only: per-step
    registers vs the draft, with seam registers, seam memory, boot state, halt claim,
    I/O ops and address range all TRUSTED from the draft).  It is UNSOUND against a
    wrong draft (six counterexamples, analysis/proof_fastpath/spec_adversarial.py) and
    is kept only to measure what the checks cost.

    Returns (accepted, rejected_or_divergent, seg_ok (S,), seg_first (S,) [-1 = ok]).
    In the sound mode ``accepted`` = sum over programs of the verified prefix and the
    second value = steps not accepted; ``report`` (dict) receives per-program verdicts
    and per-check failure counts."""
    B, K, dev = lanes.B, lanes.K, lanes.dev
    S = pack.S
    if not unsafe_register_only and not pack.sound_ready:
        raise ValueError("sound acceptance needs boot=(pc0, sp0, mem0) and code= for every "
                         "SegmentPack.add_program; pass unsafe_register_only=True to run "
                         "the UNSOUND register-only rule")
    seg_ok = np.ones(S, dtype=bool)
    seg_first = np.full(S, -1, dtype=np.int64)
    seg_why = [None] * S
    acc = div = 0
    t_seed = t_run = t_cmp = 0.0
    trange = torch.arange(K, device=dev).unsqueeze(1)                 # (K,1)
    rounds = 0
    for lo in range(0, S, B):
        if max_rounds is not None and rounds >= max_rounds:
            if not unsafe_register_only:
                seg_ok[lo:] = False
                seg_first[lo:] = 0
                seg_why[lo:] = ["unverified"] * (S - lo)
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
        if not unsafe_register_only:
            def up(x, fill):
                y = np.full((B,) + x.shape[1:], fill, dtype=x.dtype)
                y[:nb] = x[lo:hi]
                return torch.from_numpy(y).to(dev).t().contiguous()
            ba_i, bv_i = up(pack.baddr_i, -2), up(pack.bval_i, 0)
            na_i, nv_i = up(pack.naddr_i, -2), up(pack.nval_i, 0)
            inter = np.zeros(B, dtype=bool)
            inter[:nb] = pack.interior_np[lo:hi]
            inter_t = torch.from_numpy(inter).to(dev)
        lanes.a.seed_np(regs, ba, bv)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        out = lanes.run()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        valid = trange < lens_t.unsqueeze(0)                          # (K,B)
        if unsafe_register_only:
            got = lanes.a.decode(out)
            ok = (got == want_t).all(dim=1)                           # (K,B)
            bad = (~ok) & valid
            acc += int((ok & valid).sum())
            div += int(bad.sum())
            lane_bad = bad.any(dim=0)
            first = torch.where(lane_bad, bad.to(torch.uint8).argmax(0),
                                torch.full_like(lens_t, -1))
        else:
            vals, reg_ok = lanes.a.regs_int(out)                      # C6 on registers
            la, lv, lact, log_ok = lanes.a.log_int()                  # C6 on writes
            c1 = (vals == want_t).all(dim=1)                          # C1
            bad = valid & ~(c1 & reg_ok & log_ok)
            lane_bad = bad.any(dim=0)
            first = torch.where(lane_bad, bad.to(torch.uint8).argmax(0),
                                torch.full_like(lens_t, -1))
            # C3 seam memory, for interior segments whose own steps all passed
            sel = inter_t & ~lane_bad
            # only the segment's own steps' writes (a lane keeps stepping to K; for a
            # full interior segment valid is all-true, so this is the old behaviour --
            # it matters for a SHORT segment given a seam, e.g. a stretch ending at I/O)
            c3 = seam_memory_equal(la, lv, lact & valid, ba_i, bv_i, na_i, nv_i, sel)
            seam_bad = sel & ~c3
            first = torch.where(seam_bad, lens_t, first)
            fi = first.clamp(0, K - 1).unsqueeze(0)                    # label the FIRST failure
            c1_at = c1.gather(0, fi).squeeze(0)
            canon_at = (reg_ok & log_ok).gather(0, fi).squeeze(0)
            why_np = np.where(seam_bad[:nb].cpu().numpy(), 3,
                              np.where(~canon_at[:nb].cpu().numpy(), 6,
                                       np.where(~c1_at[:nb].cpu().numpy(), 1, 6)))
        f_np = first[:nb].cpu().numpy()
        seg_first[lo:hi] = f_np
        seg_ok[lo:hi] = f_np < 0
        if not unsafe_register_only:
            for j in np.nonzero(f_np >= 0)[0]:
                seg_why[lo + j] = {1: "C1_step_regs", 3: "C3_seam_mem",
                                   6: "C6_canonical"}[int(why_np[j])]
        if memcheck is not None:
            la_, lv_, lact_ = lanes.a.dump_log()                     # (K,B) each
            for l in range(nb):
                sidx = lo + l
                m = dict(pack.mems_in[sidx])
                for t in range(int(pack.lens_np[sidx])):
                    if lact_[t, l]:
                        m[int(la_[t, l])] = int(lv_[t, l])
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
    if not unsafe_register_only:
        t0 = time.perf_counter()
        # merge the host-side (draft) checks, then reduce to per-program prefixes
        hf = pack.host_first_np
        take = (hf >= 0) & ((seg_first < 0) | (hf < seg_first))
        seg_first = np.where(take, hf, seg_first)
        for s in np.nonzero(take)[0]:
            seg_why[s] = pack.host_why[s]
        seg_ok = seg_first < 0
        progs = []
        fails = {}
        for p in pack.progs:
            n = p["steps"]
            prefix = n
            why = None
            if not p["boot_ok"]:
                prefix, why = 0, "C0_boot"
            for s in range(p["seg_lo"], p["seg_hi"]):
                if seg_first[s] >= 0:
                    g = pack.owner[s][1] + int(seg_first[s])
                    if g < prefix:
                        prefix, why = g, seg_why[s]
                    break                       # segments of a program are in order
            if p["missing_segments"] and prefix == n:
                prefix, why = (p["seg_hi"] - p["seg_lo"]) * K, "C7_shape"
            prefix = min(prefix, n)
            complete = prefix == n and p["halt_ok"]
            if prefix == n and p["halt_claim"] and not p["halt_ok"]:
                why = "C5_halt"
            if why:
                fails[why] = fails.get(why, 0) + 1
            progs.append(dict(owner=p["owner"], steps=n, accepted_prefix=prefix,
                              complete_and_halted=complete, first_failed_check=why))
        acc = sum(p["accepted_prefix"] for p in progs)
        div = sum(p["steps"] for p in progs) - acc
        t_cmp += time.perf_counter() - t0
        if report is not None:
            report.update(rule="sound C0-C7", programs=progs, failures_by_check=fails,
                          t_host_checks_s=pack.t_host_checks)
    elif report is not None:
        report.update(rule="UNSAFE register-only (C1)")
    if timing is not None:
        timing.update(seed=t_seed, run=t_run, compare=t_cmp, rounds=rounds,
                      host_checks=(0.0 if unsafe_register_only else pack.t_host_checks))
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
