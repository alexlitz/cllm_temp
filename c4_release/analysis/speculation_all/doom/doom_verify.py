#!/usr/bin/env python3
"""Sound speculate-and-verify of a Doom window on the SHIPPED fp64 machine
(llmvm-fp64 = hf_release/c4-vm-minflop), starting from a saved MACHINE checkpoint
of the continuous fp64 Doom run.

Serial truth (what the continuous run does, run_machine_bc.py): one B=1
``ShimmedFp64VM`` (= the shipped ``Fp64WholeFullISAVM`` + the driver-side
byte-coherent CAM shim of bytecam.py), one ``step()`` per translated instruction.
For a non-I/O op that step is ``CleverVM.step`` of the package (the MRO has only
FullISACleverVM.step, whose I/O intercept falls through to it, and CleverVM.step).

Lanes (this file): B instances of the same state in ONE batched
``Fp64WholeFullISAVM``; every lane step calls the package's ``CleverVM.step``
itself (not a copy), after setting the shim's store-width bit from the machine's
own decode one-hot exactly as ``ShimmedFp64VM.step`` does.  Only the memory object
differs: ``LayeredByteMem`` (byte ground truth; a read returns the little-endian
word composed of bytes q..q+3, which is what the shim's cell holds by its invariant).

The draft (doom_draft.py, untrusted) proposes, per segment i of K steps: per-step
registers and the segment's byte delta D_i.  The verifier DEFINES checkpoint memory
as base_i = M0 (+) D_0 (+) ... (+) D_{i-1}, with M0 the checkpoint's memory, and
seeds lane i with registers = the draft's state after segment i-1 (lane 0 of the
window: the checkpoint's registers).  Acceptance = the verified PREFIX under:

  C0  window start = the machine checkpoint (its sha256 digest recomputed here)
  C1  lane (PC, AX, SP, BP) == draft at every step (exact integers)
  C2  segment i+1's seed registers == segment i's last draft state -- by
      construction (the seed IS that array entry, which C1 checks for lane i)
  C3  lane i's end memory == base_{i+1}: both are base_i overwritten by a byte
      set (the lane's own computed stores / D_i), so they are equal iff they agree
      on every byte in keys(lane stores) | keys(D_i) -- checked exactly
  C4  the op at every verified pre-state PC is lane-executable (not an I/O
      syscall the serial step intercepts, not out of the code range)
  C6  lane registers integral in [0, 2^32), SP/BP <= 2^32-8; every memory address
      the selected op reads or writes lies in [0, 2^32-8] (away from the wrap,
      where the shim's cell bookkeeping and plain byte composition could differ)

C0-C3 are the checks of Theorem S (docs/PROOF_FASTPATH_SOUNDNESS.md S2, Z3-proven
for any deterministic step function F on (registers, memory)): with C3 checked
against base_{i+1} as defined above it is full-memory C3, not a sample.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import resource
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "vendor"))
# fp32: the doom_minparam copies (run_machine_fp32 + the wrap-fixed bytecam, D1/D2 of
# docs/PROOF_BYTE_MEMORY.md) -- the vendor/ copies are the fp64 run's frozen snapshot
DM = os.path.abspath(os.path.join(HERE, "..", "..", "..", "c4_min", "doom_minparam"))
MACHINE = "fp32" if ("--machine=fp32" in sys.argv or
                     any(a == "--machine" and sys.argv[i + 1:i + 2] == ["fp32"]
                         for i, a in enumerate(sys.argv))) else "fp64"
if MACHINE == "fp32":
    sys.path.insert(0, DM)

MASK = 0xFFFFFFFF
PAGE_BITS = 16
PMASK = (1 << PAGE_BITS) - 1
LO_OK, HI_OK = 0, MASK - 8      # no access touches a byte past 2^32-5: no wrap


def host_state():
    out = dict(loadavg=list(os.getloadavg()), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    try:
        out["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=10).stdout.strip().splitlines()
    except Exception as e:                                  # pragma: no cover
        out["nvidia_smi"] = str(e)[:80]
    return out


# --------------------------------------------------------------------------- #
# memory
# --------------------------------------------------------------------------- #
class LayeredByteMem:
    """Per-lane byte memory = own stores, else the draft deltas of EARLIER segments
    of this round (latest wins), else the shared base pages.  read(q) = the
    little-endian word of bytes q..q+3 (the shim cell's invariant value)."""

    def __init__(self, B):
        self.B = B
        self.own = [dict() for _ in range(B)]
        self.byte_lane = [False] * B
        self.bad_addr = [False] * B           # an out-of-domain write this step
        self._cache = [dict() for _ in range(B)]
        # live[b] = lane b is still inside its own segment (t < lens[b]).  A lane past
        # its segment end keeps stepping (the batch runs to lens[0]) but its stores must
        # NOT enter own[b]: C3 compares own[b] with the draft delta D_b, and the next
        # round's base is M (+) D_0 (+) ...; a store from beyond the segment end would
        # otherwise reach the next round before the serial machine makes it
        # (counterexample: proof job ca-verify-e1m1-shortround-cex; regression test
        # analysis/speculation_all/soundness_regress/short_round.py).  None = all live.
        self.live = None

    def set_round(self, pages, deltas, nlanes):
        """pages: {page: bytes} = base of lane 0; deltas: D_0..D_{n-1}."""
        self.pages = pages
        dw = {}
        for i, d in enumerate(deltas[:max(0, nlanes - 1)]):
            for a, v in d.items():
                e = dw.get(a)
                if e is None:
                    dw[a] = ([i], [v])
                else:
                    e[0].append(i)
                    e[1].append(v)
        self.dw = dw
        self.live = None
        for o in self.own:
            o.clear()
        for c in self._cache:
            c.clear()

    def base_byte(self, b, a):
        """Byte a of base_b = M (+) D_0 (+) ... (+) D_{b-1}."""
        e = self.dw.get(a)
        if e is not None:
            j = bisect.bisect_left(e[0], b) - 1
            if j >= 0:
                return e[1][j]
        p = self.pages.get(a >> PAGE_BITS)
        return p[a & PMASK] if p is not None else 0

    def word(self, b, a):
        by = self._byte
        return (by(b, a) | (by(b, (a + 1) & MASK) << 8)
                | (by(b, (a + 2) & MASK) << 16) | (by(b, (a + 3) & MASK) << 24))

    def _byte(self, b, a):
        v = self.own[b].get(a)
        return v if v is not None else self.base_byte(b, a)

    def read(self, q):
        import torch
        qs = (q.round().to(torch.int64) & MASK).tolist()
        out = [0] * self.B
        for b in range(self.B):
            a = qs[b]
            c = self._cache[b]
            v = c.get(a)
            if v is None:
                v = c[a] = self.word(b, a)
            out[b] = v
        return torch.tensor(out, dtype=q.dtype)

    def write(self, addr, val, active):
        import torch
        a32 = (addr.round().to(torch.int64) & MASK).tolist()
        v32 = (val.round().to(torch.int64) & MASK).tolist()
        act = (active > 0.5).tolist()
        for b in range(self.B):
            self._cache[b].clear()            # reads of the next step see this store
            self.bad_addr[b] = False
            if not act[b] or (self.live is not None and not self.live[b]):
                continue
            a, v = a32[b], v32[b]
            if not (LO_OK <= a <= HI_OK):
                self.bad_addr[b] = True
            o = self.own[b]
            if self.byte_lane[b]:
                o[a] = v & 0xFF
            else:
                o[a] = v & 0xFF
                o[(a + 1) & MASK] = (v >> 8) & 0xFF
                o[(a + 2) & MASK] = (v >> 16) & 0xFF
                o[(a + 3) & MASK] = (v >> 24) & 0xFF


# --------------------------------------------------------------------------- #
# the lane verifier (one round = up to B consecutive segments)
# --------------------------------------------------------------------------- #
POP_OPS = set(range(14, 30)) | {11, 12}      # pop the stack operand (read mem[SP])
LI_OPS = {9, 10}                             # LI / LC read mem[AX]
LEV = 8
WAD_DIR = "/home/alexlitz/c4_runs/doom_fp64_continuous"     # doom1.wad (read-only input)


def fd_path(f):
    """Complete identity of an open read-only file for the fd seam state: the ABSOLUTE
    path of the file the descriptor refers to (the kernel's /proc/self/fd link; else
    realpath of the name it was opened with).  Was ``basename(f.name)`` re-opened under
    WAD_DIR, which is not complete for an OPEN of e.g. "sub/x" (proof job
    ca-verify-e1m1-fdext-cex; regression analysis/speculation_all/soundness_regress/
    fd_ext.py).  Assumption (stated, not checked): the opened files are not modified
    while the run is in progress (doom1.wad is a read-only input)."""
    try:
        p = os.readlink(f"/proc/self/fd/{f.fileno()}")
        if os.path.isabs(p) and not p.endswith(" (deleted)"):
            return p
    except (OSError, ValueError):
        pass
    return os.path.realpath(f.name)


def fd_reopen(name, off):
    """Re-open a seam fd entry.  Absolute names are the fd_path() identity; a bare /
    relative name (older checkpoints) is resolved under WAD_DIR, the serial run's cwd."""
    f = open(name if os.path.isabs(name) else os.path.join(WAD_DIR, name), "rb")
    f.seek(off)
    return f


class _LaneShim:
    """The I/O boundary's memory view of ONE lane: ``load_int`` is the serial
    ``FullISACleverVM._CAMemShim.load_int`` (cell read of round(addr) & MASK, masked
    to the width) over that lane's byte memory."""

    def __init__(self, mem, b):
        self.mem, self.b, self.bad = mem, b, False

    def load_int(self, addr, nbytes):
        a = int(round(float(addr))) & MASK
        if not (LO_OK <= a <= HI_OK):
            self.bad = True
        return self.mem.word(self.b, a) & (0xFF if nbytes == 1 else MASK)

    def store_int(self, addr, val, nbytes):          # only the non-shim READ uses it
        raise RuntimeError("store_int is not on the shimmed I/O path")


class _LaneFacade:
    """``io._vm.mem`` for one lane: the shim's explicit-width boundary stores."""

    class _M:
        def __init__(self, mem, b, shim):
            self.mem, self.b, self.shim = mem, b, shim

        def io_write_bytes(self, addr, data):
            a = int(addr) & MASK
            o = self.mem.own[self.b]
            for i, v in enumerate(bytes(data)):
                o[(a + i) & MASK] = v
            if data and not (LO_OK <= a and a + len(data) - 1 <= HI_OK):
                self.shim.bad = True

        def io_write_word(self, addr, v):
            a, v = int(addr) & MASK, int(v) & MASK
            o = self.mem.own[self.b]
            for i in range(4):
                o[(a + i) & MASK] = (v >> (8 * i)) & 0xFF
            if not (LO_OK <= a <= HI_OK):
                self.shim.bad = True

    def __init__(self, mem, b, shim):
        self.mem = _LaneFacade._M(mem, b, shim)


class LaneVerifier:
    def __init__(self, tcode, B, K):
        import torch
        import run_machine as RM  # (package path + doom I/O gate)
        import run_machine_bc as RB
        from c4vm_minflop import isa as CIS
        from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM
        from c4vm_minflop.vm_runtime import CleverVM, one_hot_opcode, NUM_OPS
        import c4vm_minflop.vm_fullisa as VF
        torch.set_num_threads(1)
        CIS.NAMES.setdefault(64, "GETCHAR")
        CIS.NAMES.setdefault(65, "PUTCHAR")
        self.torch, self.CIS = torch, CIS
        self.step_fn, self.oh, self.NUM_OPS = CleverVM.step, one_hot_opcode, NUM_OPS
        instrs = [CIS.Instr(int(op), int(imm) & MASK) for op, imm in tcode]
        self.vm = Fp64WholeFullISAVM(instrs, B=B, device="cpu", mask=MASK, files={},
                                     stdin_bytes=b"", mem_init=None, neural_stdin=True)
        self.IOcls = RB._make_io_bc(RM.DoomIO)               # the serial run's I/O class
        self.io_template = dict(self.vm.io.__dict__)
        self.mem = LayeredByteMem(B)
        self.vm.mem = self.mem
        self.B, self.K = B, K
        ops = np.array([op for op, _ in tcode], dtype=np.int64)
        self.imms = np.array([imm & MASK for _, imm in tcode], dtype=np.int64)
        self.io_ops = set(int(x) for x in VF.IO_SYSCALL_OPS)
        lane_ok = np.zeros(256, dtype=bool)
        lane_ok[list(range(0, 30)) + [34, 35, 36, 37, 38, 39]] = True
        for o in self.io_ops:                 # executed per lane by the serial boundary code
            lane_ok[o] = True
        self.ops = ops
        self.pc_ok = lane_ok[ops & 255] & (ops >= 0) & (ops < 256)

    def _lane_io(self, b, ext):
        io = self.IOcls.__new__(self.IOcls)
        io.__dict__.update(self.io_template)
        io.stdout = bytearray()
        fds, next_fd = ext
        io._doom_fds = {}
        for fd, name, off in fds:
            io._doom_fds[fd] = fd_reopen(name, off)
        io._next_fd = next_fd
        shim = _LaneShim(self.mem, b)
        io._vm = _LaneFacade(self.mem, b, shim)
        return io, shim

    @staticmethod
    def _io_ext(io):
        return (tuple(sorted((int(fd), fd_path(f), int(f.tell()))
                             for fd, f in io._doom_fds.items())), int(io._next_fd))

    # ---- machine hooks (fp64: the package's CleverVM.step on whole-value fp64 registers)
    def _set_seed(self, seed):
        torch, vm = self.torch, self.vm
        dt = vm.dtype
        vm.PC = torch.tensor(seed[:, 0], dtype=dt)
        vm.AX = torch.tensor(seed[:, 1], dtype=dt)
        vm.SP = torch.tensor(seed[:, 2], dtype=dt)
        vm.BP = torch.tensor(seed[:, 3], dtype=dt)
        vm.halted = torch.zeros(self.B, dtype=torch.bool)

    def _pre_step(self):
        vm = self.vm
        op_f, _imm, inr = vm.code.fetch(vm.PC)
        onehot = self.oh(op_f, self.NUM_OPS)
        self.mem.byte_lane = (onehot[:, self.CIS.SC] > 0.5).tolist()
        return op_f, inr

    def _regs(self):
        vm = self.vm
        return self.torch.stack([vm.PC, vm.AX, vm.SP, vm.BP]).numpy()

    def _halves_ok(self):
        return np.ones(self.B, dtype=bool)

    def _step(self):
        self.step_fn(self.vm)                                 # the package's CleverVM.step

    def _set_lane_io_result(self, b, pc, new_ax, sp, bp):
        vm = self.vm
        vm.AX[b] = float(new_ax)
        vm.SP[b] = float(sp)
        vm.PC[b] = pc + 1.0
        vm.BP[b] = float(bp)

    def verify_round(self, pages, start, ext0, states, segs, end_ext):
        """One round = S <= B consecutive segments.  Returns dict(prefix, n, why,
        stdout) -- prefix = number of leading steps of this round accepted; stdout =
        the bytes the accepted lanes emitted (model-side I/O boundary)."""
        torch, vm, mem, K, B = self.torch, self.vm, self.mem, self.K, self.B
        n = len(states)
        S = (n + K - 1) // K
        assert S <= B and len(segs) == S, (S, B, len(segs))
        deltas = [g["delta"] for g in segs]
        mem.set_round(pages, deltas, S)
        seed = np.zeros((B, 4), dtype=np.int64)
        seed[0] = start
        for i in range(1, S):
            seed[i] = states[i * K - 1]                      # C2 by construction
        seed[S:] = seed[0]
        ext_seed = [ext0] + [segs[i]["ext"] for i in range(1, S)]
        ext_next = [segs[i + 1]["ext"] for i in range(S - 1)] + [end_ext]
        self._set_seed(seed)
        lens = np.array([min(K, n - i * K) for i in range(S)] + [0] * (B - S))
        out = np.zeros((K, 4, B), dtype=np.float64)
        pre = np.zeros((K, 4, B), dtype=np.float64)          # pre-state registers
        badw = np.zeros((K, B), dtype=bool)
        lane_io = {}
        io_abort = {}                 # lane -> step t whose I/O dispatch raised
        io_steps = 0
        io_ops = self.io_ops
        for t in range(K):
            if t >= lens[0]:
                break                                         # no lane has step t
            op_f, inr = self._pre_step()                      # fetch + store-width bit
            mem.live = [t < int(lens[b]) for b in range(B)]   # no store past a segment end
            pre[t] = self._regs()
            halted_pre = vm.halted.tolist()
            self._step()                                      # the package's own step code
            badw[t] = mem.bad_addr
            ops_t = op_f.round().to(torch.int64).tolist()
            inr_t = (inr > 0.5).tolist()
            for b, op in enumerate(ops_t):
                # the serial step's I/O branch, for lane b
                if op not in io_ops or t >= lens[b] or halted_pre[b] or not inr_t[b]:
                    continue
                if b not in lane_io:
                    lane_io[b] = self._lane_io(b, ext_seed[b])
                io, shim = lane_io[b]
                pc_, ax_, sp_, bp_ = pre[t, :, b]
                ax = int(round(ax_)) & MASK
                imm = int(self.imms[int(round(pc_))]) & MASK
                spl = [int(round(sp_))]
                io._cur_sp = spl[0]

                def pop(spl=spl, shim=shim):
                    v = shim.load_int(spl[0], 4)
                    spl[0] += 4
                    return v
                try:
                    new_ax = io.dispatch(op, ax, imm, shim, pop)
                except Exception as e:                    # noqa: BLE001
                    # the serial run's boundary code raises here too (same code, same
                    # verified pre-state): the serial run ABORTS at this step, so this
                    # step and everything after it in the lane is never accepted
                    # (proof job ca-verify-e1m1-fromhex-cex: the serial Host raises on a
                    # frame-shaped non-hex line)
                    io_abort.setdefault(b, (t, f"{type(e).__name__}: {str(e)[:80]}"))
                    continue
                self._set_lane_io_result(b, int(round(pc_)), new_ax, spl[0], int(round(bp_)))
                mem._cache[b].clear()
                if shim.bad:
                    badw[t, b] = True
                    shim.bad = False
                io_steps += 1
            out[t] = self._regs()
            badw[t] |= ~self._halves_ok()
        # ---- checks, per lane, first failing step ----
        prefix_by_lane, why_by_lane, emitted = [], [], []
        for i in range(S):
            L = int(lens[i])
            o = out[:L, :, i]
            p = pre[:L, :, i]
            want = states[i * K:i * K + L]
            integral = (np.round(o) == o).all(axis=1)
            oi = np.round(o).astype(np.int64)
            canon = integral & (oi >= 0).all(axis=1) & (oi <= MASK).all(axis=1) \
                & (oi[:, 2] <= HI_OK) & (oi[:, 3] <= HI_OK)
            c1 = (oi == want).all(axis=1)
            pci = np.round(p[:, 0]).astype(np.int64)
            inr = (pci >= 0) & (pci < len(self.ops)) & (np.round(p[:, 0]) == p[:, 0])
            opc = np.where(inr, self.ops[np.clip(pci, 0, len(self.ops) - 1)], -1)
            c4 = inr & self.pc_ok[np.clip(pci, 0, len(self.ops) - 1)]
            # C6 on the addresses the selected op reads (pre-state registers)
            spv, axv, bpv = p[:, 2], p[:, 1], p[:, 3]
            dom = lambda x: (x >= LO_OK) & (x <= HI_OK) & (np.round(x) == x)  # noqa: E731
            rd_ok = np.ones(L, dtype=bool)
            rd_ok &= ~np.isin(opc, list(POP_OPS)) | dom(spv)
            rd_ok &= ~np.isin(opc, list(LI_OPS)) | dom(axv)
            rd_ok &= ~(opc == LEV) | (dom(bpv) & dom(bpv + 4))
            c6 = canon & rd_ok & ~badw[:L, i]
            ok = c1 & c4 & c6
            nab = np.ones(L, dtype=bool)                  # C4: no serial-run abort
            if i in io_abort and io_abort[i][0] < L:
                nab[io_abort[i][0]:] = False
            ok &= nab
            bad = np.flatnonzero(~ok)
            if bad.size:
                t = int(bad[0])
                why = ("C4_io_abort" if not nab[t] else "C4_lane_op" if not c4[t]
                       else "C6_canonical" if not c6[t] else "C1_step_regs")
                prefix_by_lane.append(t)
                why_by_lane.append(why)
                break
            # C3: lane end memory == base_{i+1} = base_i (+) D_i, exactly
            own, d = mem.own[i], deltas[i]
            c3 = True
            for a in own.keys() | d.keys():
                bb = None
                lv = own.get(a)
                dv = d.get(a)
                if lv is None or dv is None:
                    bb = mem.base_byte(i, a)
                if (lv if lv is not None else bb) != (dv if dv is not None else bb):
                    c3 = False
                    break
            # C3 (external state): the lane's emitted stdout == the draft's chunk, and
            # its file table == the next segment's seed
            if i in lane_io:
                io = lane_io[i][0]
                lane_out, lane_ext = bytes(io.stdout), self._io_ext(io)
            else:
                lane_out, lane_ext = b"", ext_seed[i]
            c3x = lane_out == segs[i]["out"] and lane_ext == ext_next[i]
            if not (c3 and c3x):
                prefix_by_lane.append(L)          # its steps are fine; the seam is not
                why_by_lane.append("C3_seam_mem" if not c3 else "C3_seam_io")
                break
            prefix_by_lane.append(L)
            why_by_lane.append(None)
            emitted.append(lane_out)
        for io, _shim in lane_io.values():
            for f in io._doom_fds.values():
                f.close()
        prefix, why = 0, None
        for i in range(len(prefix_by_lane)):
            prefix += prefix_by_lane[i]
            if why_by_lane[i] is not None:
                why = dict(check=why_by_lane[i], lane=i,
                           step_in_round=i * K + prefix_by_lane[i])
                break
        return dict(prefix=prefix, n=n, why=why, io_steps=io_steps,
                    stdout=b"".join(emitted))


# --------------------------------------------------------------------------- #
# fp32: the shipped half-limb machine (llmvm-fp32 = c4-vm-minflop-fp32)
# --------------------------------------------------------------------------- #
class LayeredByteMemFp32(LayeredByteMem):
    """The same per-lane byte memory, with the half-limb CAM interface of
    ``HalfLimbCAMMemory`` / the driver-side ``HalfLimbByteCoherentCAM`` shim:
    read(qhi, qlo) -> (vhi, vlo) fp32 halves of the cell word at addr32 =
    (qhi<<16)|(qlo&0xFFFF); write(ahi, alo, vhi, vlo, active) with the shim's
    rounding/masking ((h&0xFFFF)<<16 | (l&0xFFFF)).  An address whose halves are
    not integers in [0, 2^16) is flagged out of domain (C6): there the shim's
    searchsorted key and the byte composition could differ."""

    @staticmethod
    def _addr(h, l):
        import torch
        hr, lr = h.round(), l.round()
        ok = ((hr == h) & (lr == l) & (hr >= 0) & (hr < 65536) & (lr >= 0) & (lr < 65536))
        a = ((hr.to(torch.int64) & 0xFFFF) << 16) | (lr.to(torch.int64) & 0xFFFF)
        return a.tolist(), ok.tolist()

    def read(self, qhi, qlo):
        import torch
        qs, _ok = self._addr(qhi, qlo)          # the SELECTED op's address is C6-checked
        hi, lo = [0] * self.B, [0] * self.B     # from the pre-state registers
        for b in range(self.B):
            a = qs[b]
            c = self._cache[b]
            v = c.get(a)
            if v is None:
                v = c[a] = self.word(b, a)
            hi[b], lo[b] = (v >> 16) & 0xFFFF, v & 0xFFFF
        return (torch.tensor(hi, dtype=qhi.dtype), torch.tensor(lo, dtype=qhi.dtype))

    def write(self, ahi, alo, vhi, vlo, active):
        a32, aok = self._addr(ahi, alo)
        v32, vok = self._addr(vhi, vlo)
        act = (active > 0.5).tolist()
        for b in range(self.B):
            self._cache[b].clear()
            self.bad_addr[b] = False
            if not act[b] or (self.live is not None and not self.live[b]):
                continue                      # inactive, or past its segment end
            a, v = a32[b], v32[b]
            if not (LO_OK <= a <= HI_OK) or not aok[b] or not vok[b]:
                self.bad_addr[b] = True
            o = self.own[b]
            if self.byte_lane[b]:
                o[a] = v & 0xFF
            else:
                o[a] = v & 0xFF
                o[(a + 1) & MASK] = (v >> 8) & 0xFF
                o[(a + 2) & MASK] = (v >> 16) & 0xFF
                o[(a + 3) & MASK] = (v >> 24) & 0xFF


class LaneVerifierFp32(LaneVerifier):
    """B lanes of ONE batched ``Fp32LimbFullISAVM``; every lane step runs the package's
    own ``_fetch`` + ``_neural_step`` (exactly what its ``step()`` runs for a non-I/O op;
    ``step()`` itself branches on lane 0 only, so it is not called at B > 1).  I/O ops
    are executed per lane by the serial run's boundary code, then committed as the
    package's I/O branch does (AX/SP split to halves, PC += 1, BP unchanged)."""

    def __init__(self, tcode, B, K):
        import torch
        import run_machine_bc as RB
        RB.use_machine("fp32")                  # imports run_machine_fp32: package path +
        A = RB.ADAPTER                          # the widened I/O gate (LSEEK/FSTAT/GETCHAR/PUTCHAR)
        FL, CIS = A.FL, A.CIS
        torch.set_num_threads(1)
        self.torch, self.CIS, self.FL = torch, CIS, FL
        instrs = [CIS.Instr(int(op), int(imm) & MASK) for op, imm in tcode]
        self.vm = FL.Fp32LimbFullISAVM(instrs, B=B, device="cpu", mask=MASK, files={},
                                       stdin_bytes=b"", mem_init=None, neural_stdin=True)
        self.IOcls = RB._make_io_bc(A.RF.DoomIO)              # the serial run's I/O class
        self.io_template = dict(self.vm.io.__dict__)
        self.mem = LayeredByteMemFp32(B)
        self.vm.mem = self.mem
        self.B, self.K = B, K
        ops = np.array([op for op, _ in tcode], dtype=np.int64)
        self.imms = np.array([imm & MASK for _, imm in tcode], dtype=np.int64)
        self.io_ops = set(int(x) for x in FL.IO_SYSCALL_OPS)
        lane_ok = np.zeros(256, dtype=bool)
        lane_ok[list(range(0, 30)) + [34, 35, 36, 37, 38, 39]] = True
        for o in self.io_ops:
            lane_ok[o] = True
        self.ops = ops
        self.pc_ok = lane_ok[ops & 255] & (ops >= 0) & (ops < 256)
        self.package_root = A.package_root

    def _split(self, col):
        t = self.torch
        v = t.tensor(col, dtype=t.int64)
        return ((v >> 16) & 0xFFFF).to(self.FL.FP), (v & 0xFFFF).to(self.FL.FP)

    def _set_seed(self, seed):
        vm = self.vm
        vm.PChi, vm.PClo = self._split(seed[:, 0])
        vm.AXhi, vm.AXlo = self._split(seed[:, 1] & MASK)
        vm.SPhi, vm.SPlo = self._split(seed[:, 2])
        vm.BPhi, vm.BPlo = self._split(seed[:, 3])
        vm.halted = self.torch.zeros(self.B, dtype=self.torch.bool)

    def _pre_step(self):
        vm = self.vm
        self._f = vm._fetch()
        op, _ih, _il, inr = self._f
        sc = vm._one_hot(op, vm.NUM_OPS)[:, self.CIS.SC] > 0.5   # ShimmedFp32VM.step
        self.mem.byte_lane = sc.tolist()
        return op, inr

    def _pairs(self):
        vm = self.vm
        return [(vm.PChi, vm.PClo), (vm.AXhi, vm.AXlo), (vm.SPhi, vm.SPlo), (vm.BPhi, vm.BPlo)]

    def _regs(self):
        t = self.torch
        return t.stack([h.to(t.float64) * 65536.0 + l.to(t.float64)
                        for h, l in self._pairs()]).numpy()

    def _halves_ok(self):
        ok = np.ones(self.B, dtype=bool)
        for h, l in self._pairs():
            hn, ln = h.numpy().astype(np.float64), l.numpy().astype(np.float64)
            ok &= (np.round(hn) == hn) & (np.round(ln) == ln) & (hn >= 0) & (hn < 65536) \
                & (ln >= 0) & (ln < 65536)
        return ok

    def _step(self):
        self.FL.Fp32LimbFullISAVM._neural_step(self.vm, *self._f)

    def _set_lane_io_result(self, b, pc, new_ax, sp, bp):
        vm = self.vm
        nx = new_ax & MASK
        sp &= MASK
        pc1 = (pc + 1) & MASK                    # _addimm32_halves(PC, 1.0)
        vm.AXhi[b], vm.AXlo[b] = float(nx >> 16), float(nx & 0xFFFF)
        vm.SPhi[b], vm.SPlo[b] = float(sp >> 16), float(sp & 0xFFFF)
        vm.PChi[b], vm.PClo[b] = float(pc1 >> 16), float(pc1 & 0xFFFF)
        vm.BPhi[b], vm.BPlo[b] = float(bp >> 16), float(bp & 0xFFFF)


def package_info(machine):
    """Which package the lanes ran: path, git commit of its checkout, sha256 of its
    datapath source files."""
    if machine != "fp32":
        try:                                                # fp64: record which package dir ran
            import c4vm_minflop as _P
            root = os.path.dirname(os.path.dirname(os.path.abspath(_P.__file__)))
            src = {f: hashlib.sha256(open(os.path.join(root, "c4vm_minflop", f), "rb").read()).hexdigest()[:16]
                   for f in ("vm_fullisa.py", "isa.py", "abi.py", "vm_runtime.py")
                   if os.path.exists(os.path.join(root, "c4vm_minflop", f))}
            return dict(root=root, runtime="fp64", source_sha256_16=src)
        except Exception as e:                              # pragma: no cover
            return dict(error=str(e)[:200])
    import run_machine_fp32 as RF
    root = str(RF.PACKAGE_ROOT)
    try:
        commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip()
    except Exception as e:                                  # pragma: no cover
        commit = str(e)[:80]
    src = {}
    rt = getattr(RF, "RUNTIME", "fp32")
    mod = "c4vm_minflop_mixed" if rt == "mixed" else "c4vm_minflop_fp32"
    for f in ("fp32_limb.py", "vm_fullisa.py", "isa.py", "abi.py") + (("mixed.py", "fp64_cells.py") if rt == "mixed" else ()):
        p = os.path.join(root, mod, f)
        src[f] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    return dict(root=root, runtime=rt, lane_vm_class=RF.FL.Fp32LimbFullISAVM.__name__, commit=commit,
                source_sha256_16=src)


def _git_head():
    try:
        return subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception as e:                                  # pragma: no cover
        return str(e)[:80]


def make_lane_verifier(machine, tcode, B, K):
    return (LaneVerifierFp32 if machine == "fp32" else LaneVerifier)(tcode, B, K)


# --------------------------------------------------------------------------- #
# pipeline: draft (this process) -> W verifier processes
# --------------------------------------------------------------------------- #
def ckpt_digest(ck):
    """The continuous run's machine_state_digest, recomputed from the checkpoint
    contents (regs, halted, nonzero pages, stdout, next_fd, fds basename/offset)."""
    h = hashlib.sha256()
    h.update(repr(tuple(int(x) for x in tuple(ck["regs"]) + (int(bool(ck["halted"])),))).encode())
    for k in sorted(ck["pages"]):
        h.update(int(k).to_bytes(4, "little"))
        h.update(ck["pages"][k])
    h.update(b"|stdout|" + bytes(ck["stdout"]))
    fds = {fd: (os.path.basename(n), off) for fd, (n, off) in ck["fds"].items()}
    h.update(repr((int(ck["next_fd"]), sorted(fds.items()))).encode())
    return h.hexdigest()


def apply_deltas(pages, deltas):
    for d in deltas:
        for a, v in d.items():
            k = a >> PAGE_BITS
            p = pages.get(k)
            if p is None:
                p = pages[k] = bytearray(1 << PAGE_BITS)
            p[a & PMASK] = v


def worker(wid, nw, tcode, B, K, pages0, q_in, q_out, machine="fp64"):
    os.environ["OMP_NUM_THREADS"] = "1"
    lv = make_lane_verifier(machine, tcode, B, K)
    pages = {k: bytearray(v) for k, v in pages0.items()}
    t_ver = 0.0
    while True:
        msg = q_in.get()
        if msg is None:
            break
        r, start, ext0, states, segs, end_ext = msg
        if states is not None:                          # my round: verify, then advance
            t0 = time.perf_counter()
            res = lv.verify_round(pages, start, ext0, states, segs, end_ext)
            t_ver += time.perf_counter() - t0
            res.update(round=r, worker=wid, verify_s=time.perf_counter() - t0)
            q_out.put(res)
        apply_deltas(pages, [g["delta"] for g in segs])  # base of the next round
    q_out.put(dict(worker_done=wid, verify_s_total=t_ver,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/alexlitz/c4_runs/speculation_doom/start.ckpt")
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--B", type=int, default=256)
    ap.add_argument("--K", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tamper", default="",
                    help="negative control (window-relative step / segment): reg@STEP | "
                         "seedreg@SEG | mem@STEP | memnew@STEP | out@STEP | fdoff@SEG")
    ap.add_argument("--boot", action="store_true",
                    help="start at translated step 0 from the BOOT state the shipped machine "
                         "itself constructs from the program image (run_machine_bc.build), "
                         "not from a saved checkpoint")
    ap.add_argument("--machine", choices=("fp64", "fp32"), default="fp64")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    assert a.machine == MACHINE
    a.json = os.path.abspath(a.json)
    if not a.boot:
        a.ckpt = os.path.abspath(a.ckpt)
    import doom_draft as D
    t_all = time.perf_counter()
    h0 = host_state()
    tcode, _src, data = D.load_program()
    if a.boot:
        # C0 at boot: the start state is built HERE by the same code the serial run uses
        # at step 0 (the shipped machine + shim, loaded from the program image), and must
        # equal the plain-bytes reference's boot state digest
        import run_machine_bc as RB
        RB.use_machine(a.machine)
        vm0, ref0 = RB.build(tcode, data, mem="shim")
        dg_m, dg_r = RB.machine_state_digest(vm0), RB.ref_state_digest(ref0)
        if dg_m != dg_r:
            raise SystemExit(f"C0 REJECT: machine boot digest {dg_m[:16]} != reference "
                             f"boot digest {dg_r[:16]}")
        ck = dict(regs=tuple(int(x) for x in RB.ADAPTER.regs(vm0)), halted=False,
                  pages={k: bytes(v) for k, v in vm0.mem.core[0].snapshot_nonzero().items()},
                  stdout=bytes(vm0.io.stdout), next_fd=int(vm0.io._next_fd), fds={},
                  tsteps_abs=0, digest=dg_m)
        a.ckpt = "BOOT (shipped machine built from the program image)"
        del vm0, ref0
    else:
        ck = pickle.load(open(a.ckpt, "rb"))
    dg = ckpt_digest(ck)
    c0 = dg == ck["digest"]
    if not c0:
        raise SystemExit(f"C0 REJECT: checkpoint digest {dg[:16]} != recorded "
                         f"{ck['digest'][:16]} -- refusing to start")
    print(f"C0: checkpoint at translated step {ck['tsteps_abs']} digest {dg[:16]} == "
          f"recorded", flush=True)
    # the serial run's working directory: its OPEN resolves paths relative to it, so
    # the draft and every lane must too (else a lane OPEN could "agree" with the draft
    # on a failure the serial machine would not see)
    os.chdir(D.WAD_DIR)
    DM = D.make_draft_class()
    dr = D.seed_draft(DM, tcode, data, ck)
    # fd seam state: absolute identity (fd_path); the checkpoint's names are as opened
    # by the serial run, relative to its cwd = WAD_DIR
    ext_ck = (tuple(sorted((int(fd), os.path.realpath(os.path.join(D.WAD_DIR, n)), int(off))
                           for fd, (n, off) in ck["fds"].items())), int(ck["next_fd"]))
    ctx = mp.get_context("fork")
    q_out = ctx.Queue()
    qs = [ctx.Queue(maxsize=64) for _ in range(a.workers)]
    procs = [ctx.Process(target=worker, args=(w, a.workers, tcode, a.B, a.K, ck["pages"],
                                              qs[w], q_out, a.machine))
             for w in range(a.workers)]
    for p in procs:
        p.start()
    tamper = a.tamper.split("@") if a.tamper else None
    t_draft = 0.0
    r = done = 0
    res = {}
    abs0 = ck["tsteps_abs"]
    start = tuple(int(x) for x in ck["regs"])          # C0: the checkpoint's registers
    ext0 = ext_ck                                      # C0: the checkpoint's file table
    halted = False
    mpages = {k: bytearray(v) for k, v in ck["pages"].items()}
    while done < a.steps and not halted:
        t0 = time.perf_counter()
        _dstart, states, segs, end_ext, _io = D.run_round(dr, tcode, None, a.B, a.K,
                                                          a.steps - done)
        t_draft += time.perf_counter() - t0
        halted = dr.halted
        if len(states) == 0:
            break
        if tamper:
            kind, at = tamper[0], int(tamper[1])
            lo, hi = done, done + len(states)
            if kind == "reg" and lo <= at < hi:            # wrong AX in one draft step
                states[at - lo, 1] ^= 0x100
            if kind == "seedreg" and lo < at * a.K <= hi:   # wrong register at a seam
                states[at * a.K - 1 - lo, 1] ^= 0x1
            if kind in ("mem", "memnew", "out") and lo <= at < hi:
                g = segs[(at - lo) // a.K]
                if kind == "mem":                          # wrong value of a stored byte
                    k0 = next(iter(g["delta"]))
                    g["delta"][k0] = (g["delta"][k0] + 1) & 0xFF
                elif kind == "memnew":                     # a byte the draft never stored
                    k0 = 0x00FFFFF0
                    while k0 in g["delta"]:
                        k0 += 1
                    g["delta"][k0] = 0x5A
                else:                                      # wrong printed output
                    g["out"] = bytes(g["out"]) + b"X"
            if kind == "fdoff" and lo < at * a.K < hi:     # wrong file offset at a seam
                g = segs[at * a.K // a.K - lo // a.K]
                fds, nfd = g["ext"]
                g["ext"] = (tuple((fd, nm, off + 1) for fd, nm, off in fds), nfd)
        w = r % a.workers
        for j in range(a.workers):
            qs[j].put((r, start, ext0, states if j == w else None, segs, end_ext))
        apply_deltas(mpages, [g["delta"] for g in segs])
        start = tuple(int(x) for x in states[-1])         # C2 across rounds
        ext0 = end_ext                                    # checked by this round's last lane
        done += len(states)
        r += 1
        while True:                                   # progress: drain finished rounds
            try:
                m = q_out.get_nowait()
            except Exception:
                break
            res[m["round"]] = m
        if r % 10 == 0:
            nv = sum(m["prefix"] for m in res.values())
            bad = [m["round"] for m in res.values() if m["why"] is not None or m["prefix"] < m["n"]]
            print(f"  drafted {done:,} steps / {r} rounds; verified rounds {len(res)} "
                  f"({nv:,} steps accepted); failing rounds {bad[:3]}; "
                  f"{time.perf_counter() - t_all:.0f}s", flush=True)
            if bad and not a.tamper:
                print("EARLY STOP: a round failed", flush=True)
                break
    t_draft_end = time.perf_counter() - t_all
    for q in qs:
        q.put(None)
    wd = []
    while len(wd) < a.workers:
        m = q_out.get()
        if "worker_done" in m:
            wd.append(m)
        else:
            res[m["round"]] = m
    for p in procs:
        p.join()
    wall = time.perf_counter() - t_all
    acc, first_fail, io_steps = 0, None, 0
    stdout = bytearray(ck["stdout"])
    for i in range(r):
        m = res[i]
        acc += m["prefix"]
        io_steps += m["io_steps"]
        stdout += m["stdout"]
        if m["why"] is not None or m["prefix"] < m["n"]:
            first_fail = dict(round=i, window_step=acc, abs_step=abs0 + acc, **(m["why"] or {}))
            break
    complete = first_fail is None and acc == done
    rep = dict(
        machine=a.machine,
        package=package_info(a.machine),
        verifier_git_head=_git_head(),
        what=f"sound speculate-and-verify, Doom window on the shipped {a.machine} machine "
             "(lanes call the package's CleverVM.step; I/O ops run per lane through the "
             "serial run's own boundary code; byte-coherent memory per lane)",
        checkpoint=dict(path=a.ckpt, tsteps_abs=abs0, digest=dg, c0_digest_matches=c0,
                        source=("boot state built by run_machine_bc.build (the shipped machine + "
                                "shim from the program image), digest == the reference's boot "
                                "digest" if a.boot else
                                "continuous fp64 run machine.ckpt (the machine's own state, "
                                "full-memory-verified against the reference when written)")),
        window=dict(start=abs0, steps_drafted=done, end=abs0 + done), B=a.B, K=a.K,
        workers=a.workers, rounds=r, tamper=a.tamper or None,
        accepted_steps=acc, all_accepted=complete, first_failure=first_fail,
        io_steps_executed_by_lanes=io_steps, draft_halted=halted,
        halt_verified=bool(complete and halted),
        stdout_bytes=len(stdout), stdout_sha256=hashlib.sha256(bytes(stdout)).hexdigest(),
        draft_stdout_sha256=hashlib.sha256(bytes(dr.stdout)).hexdigest(),
        verified_stdout_equals_reference_stdout=bytes(stdout) == bytes(dr.stdout),
        title_frame_line_sha256_with_newline=[hashlib.sha256(ln + b"\n").hexdigest()
                                              for ln in bytes(stdout).split(b"\n")
                                              if len(ln) >= 100000],
        wall_s=wall, draft_s=t_draft, draft_loop_wall_s=t_draft_end,
        accepted_steps_per_s=acc / wall,
        draft_steps_per_s=done / max(t_draft, 1e-9),
        verify_cpu_s=[w["verify_s_total"] for w in wd],
        worker_peak_rss_mib=[w["peak_rss_mib"] for w in wd],
        host_start=h0, host_end=host_state(),
        main_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    if complete:
        # end-state digest in the continuous run's format (regs, halt, pages, stdout, fds)
        fin = dict(regs=tuple(int(x) for x in start), halted=halted,
                   pages={k: bytes(p) for k, p in mpages.items() if any(p)},
                   stdout=bytes(stdout), next_fd=ext0[1],
                   fds={fd: (nm, off) for fd, nm, off in ext0[0]}, digest=None)
        rep["end_state_digest"] = ckpt_digest(fin)
        rep["end_state_note"] = ("registers / file table / stdout are the verified chain; "
                                 "pages = M0 (+) every segment delta, each checked "
                                 "equal to the lane's computed stores by C3")
    _pk = sys.modules.get("c4vm_minflop")
    rep["fp64_package"] = os.path.dirname(os.path.dirname(_pk.__file__)) if _pk else None
    _fw = sys.modules.get("c4vm_minflop.fp64_whole")
    rep["fp64_has_pointer_wrap_cell"] = bool(_fw and hasattr(_fw.Fp64WholeFullISAVM,
                                                             "_wrap_ptr_candidates"))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("host_start", "host_end")},
                     indent=1))
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    json.dump(rep, open(a.json, "w"), indent=1)
    if a.tamper:
        print("NEGATIVE CONTROL", "REJECTED" if not complete else "ACCEPTED (BAD)")
    else:   # queue TEST verdict line (fix/fp64-horizon)
        good = bool(complete and rep.get("all_accepted"))
        if a.boot and rep.get("draft_halted"):
            good = good and bool(rep.get("halt_verified")) and bool(
                rep.get("verified_stdout_equals_reference_stdout"))
        print(("PROOF_RESULT: PROVEN (TEST) " if good else "PROOF_RESULT: REFUTED ")
              + f"doom_verify accepted={rep.get('accepted_steps')} all_accepted="
              f"{rep.get('all_accepted')} halt_verified={rep.get('halt_verified')} "
              f"title_sha={rep.get('title_frame_line_sha256_with_newline')} pkg={rep['fp64_package']}")
        if not good:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
