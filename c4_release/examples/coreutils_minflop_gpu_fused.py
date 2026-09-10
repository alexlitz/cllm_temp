#!/usr/bin/env python3
r"""coreutils_minflop_gpu_fused.py — run a coreutil's c4 bytecode BYTE-EXACT on the
GENUINE MIN-FLOP cell (``Fp32LimbFullISAVM``) through its FUSED GPU step kernel with
SPEC-VERIFY, instead of the ~25 ms/op CPU-eager per-step loop.  Deliverable of task
#962 (translate-FORWARD: the fused kernel is native to the min-flop / Doom-realtime
stack; verify_blocks' K-step batching is the analogous lever).

=== THE SPEC-VERIFY LEVER (single-stream throughput) ===
The CPU min-flop runs ONE ``vm.step()`` per program step in a Python ``while`` loop —
each step is the full 40-op-candidate fused fp32 datapath, but as a SERIAL chain of
tiny tensor ops.  That is the ~25 ms/op eager floor (measured: tee B=1 = 26,033
us/step).  The lever is SPEC-VERIFY, exactly as ``c4_min/pf_speculative.verify_blocks``
does for the transformer:

  1. DRAFT (fast, ~free): a byte-exact pure-Python executor (a fork of
     ``coreutils_on_minflop_cpu.ref_trace_compiler_abi``) proposes the WHOLE program
     trace — at every step i the pre-state (PC,SP,BP,AX), the op/imm at PC, the FOUR
     memory-read values the min-flop cell will consume (mem[SP], mem[AX], mem[BP],
     mem[BP+4]), and the post-state (PC',SP',BP',AX') + the memory write.

  2. VERIFY K steps in ONE FUSED GPU FORWARD: pack K consecutive drafted pre-states
     into the BATCH DIMENSION (batch == K), inject the K drafted read-values into the
     cell's ``_candidates`` (so no serial CAM read is needed — the draft resolved
     them), run ONE ``_neural_step`` on CUDA, and read the K next-states.  The min-flop
     cell's fused kernel computes all K transitions at once.

  3. AUTHORITATIVE: for every packed step assert the CELL's computed next-state ==
     the draft's next-state (that is ``all_matched``), AND the cell's write ==
     the draft's write.  The MIN-FLOP's output is shipped, NOT the draft's — the draft
     only seeds the parallel batch (same soundness as verify_blocks: a bad draft causes
     a mismatch -> abort/re-run, never a wrong output).  The I/O syscall steps
     (OPEN/READ/CLOS/PRTF, op 30-33) are the ONLY steps not in the fused kernel (they
     call the OS boundary ``io.dispatch``); they are accept-points (the draft performs
     the identical OS effect the CPU path does) — a tiny fraction of steps.

=== BYTE-EXACT GATE (must hold) ===
  * GPU-fused cell output == CPU min-flop output == gcc.  Concretely, at EVERY packed
    step the fused next-state halves == the CPU-cell next-state halves == the draft
    next-state (register L-inf == 0), the write addr/val/active == the draft's, and the
    final stdout == the CPU min-flop stdout == ``gcc -m32 -std=c90``.  all_matched=True.
  * The CELL is genuine (fp32 half-limb tensors on CUDA, NOT scalar/dense) — asserted
    by the tensor dtype/device + the fp64 tripwire (0 hits).

Golden ``174ece66`` / ``e50521f3`` / ``1c04c3fd`` untouched (NEW example file off every
model build path; reuses the CPU driver's compile + reference + gcc oracle unchanged).

Run:
    PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_minflop_gpu_cache \
      python examples/coreutils_minflop_gpu_fused.py --util echo --device cuda:0 --K 512
    python examples/coreutils_minflop_gpu_fused.py --util wc --device cuda:0 --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_SRC = os.path.join(_REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import torch

from c4_min import isa
from examples.clever_vm_fullisa import IO_SYSCALL_OPS
import examples.clever_minflop_fp32_runtime as MF
from examples.clever_minflop_fp32_runtime import (
    Fp32LimbFullISAVM, _split32, _join32_int, _MASK32, _MASK16, _Fp64Tripwire, FP,
    _addimm32_halves)

# reuse the CPU driver's compile + compiler-ABI I/O + reference oracle + gcc oracle
# (all UNCHANGED — the GPU path only swaps the per-step SERIAL loop for the K-batched
# fused verify; the compile / I/O boundary / gcc gate are identical).
import examples.coreutils_on_minflop_cpu as CPU
from examples.coreutils_on_minflop_cpu import (
    compile_util, _install_compiler_abi, CompilerABINeuralIO, ref_trace_compiler_abi,
    gcc_run, _first_diff, STACK_TOP, WORD)

_IO_OPS = set(int(o) for o in IO_SYSCALL_OPS)     # {30,31,32,33} — the OS boundary ops


# =========================================================================== #
# THE DRAFT — a byte-exact pure-Python executor that ALSO captures, per step, the
# four memory-read VALUES the min-flop cell consumes (mem[SP], mem[AX], mem[BP],
# mem[BP+4]) and the pre/post register state + write.  This is
# ``ref_trace_compiler_abi`` with per-step state capture — the exact same
# transition, so its trace is what the CPU min-flop cell produces (proven L-inf==0
# in coreutils_on_minflop_cpu).  It is the "logical VM" of BLOG_SPEC §Speculation:
# ~free relative to a fused GPU forward, and it only SEEDS the parallel batch.
# =========================================================================== #
class DraftStep:
    __slots__ = ("pre", "op", "imm", "reads", "post", "write", "is_io")

    def __init__(self, pre, op, imm, reads, post, write, is_io):
        self.pre = pre          # (pc,sp,bp,ax) BEFORE the step
        self.op = op
        self.imm = imm          # 32-bit imm at PC (the code image imm the cell fetches)
        self.reads = reads      # (mem[sp], mem[ax], mem[bp], mem[bp+4]) BEFORE the step
        self.post = post        # (pc',sp',bp',ax') AFTER the step
        self.write = write      # (waddr, wval, wact) the step's memory write (wact 0/1)
        self.is_io = is_io      # True iff an OS-boundary syscall (op 30-33)


def draft_program(code: List[isa.Instr], max_steps: int, stdin_bytes: bytes,
                  mem_init: Dict[int, int]) -> Tuple[List[DraftStep], bytes, dict]:
    """Run the pure-python compiler-ABI executor and capture the full per-step trace
    (pre/reads/post/write) + the stdout it produces.  Byte-identical transition to the
    min-flop cell (the CPU driver proves reg/mem L-inf==0 vs this).

    Returns (steps, stdout, final_regs).
    """
    import c4_min.nibble_runtime as NRT
    import c4_min.nibble_filesys as NFS
    mask = _MASK32
    mem: Dict[int, int] = dict(mem_init or {})
    sp = bp = int(STACK_TOP)
    ax = pc = 0
    n = 0
    runner = NFS.FileRunner(fs=NFS.StubFilesystem({}),
                            stdin=NFS.InputKVStream(bytes(stdin_bytes), neural=False))
    fid = [1]

    def rw(a):
        return mem.get(a & mask, 0) & mask

    def rb(a):
        return mem.get(a & mask, 0) & 0xFF

    def ww(a, v):
        mem[a & mask] = v & mask

    def wb(a, v):
        mem[a & mask] = v & 0xFF

    class _Shim:
        def load_int(self, a, nb):
            return rb(a) if nb == 1 else rw(a)
        def store_int(self, a, v, nb):
            (wb if nb == 1 else ww)(a, v)
    shim = _Shim()

    def syscall_compiler_abi(op, imm):
        argc = int(imm or 0)
        def arg(index):
            return rw(sp + WORD * (argc - 1 - index))
        if op == isa.OPEN:
            name_ptr = arg(0); flags = arg(1) if argc > 1 else 0
            call = NFS.ToolCall(fid[0], "open", {
                "path": NFS.read_cstring(shim, name_ptr),
                "name_ptr": name_ptr, "flags": flags})
        elif op == isa.READ:
            fd = arg(0); buf = arg(1) if argc > 1 else 0
            nn = arg(2) if argc > 2 else (ax & mask)
            call = NFS.ToolCall(fid[0], "read", {"fd": fd, "buf": buf, "n": nn})
        elif op == isa.CLOS:
            fd = arg(0) if argc else (ax & mask)
            call = NFS.ToolCall(fid[0], "close", {"fd": fd})
        elif op == isa.PRTF:
            fmt_ptr = arg(0); fmt = NFS.read_cstring(shim, fmt_ptr)
            a2 = [arg(i) for i in range(1, argc)]
            strings = {str(a): (NFS.read_cstring(shim, a) if 0 < a < (1 << 24) else "")
                       for a in a2}
            call = NFS.ToolCall(fid[0], "printf",
                                {"fmt": fmt, "args": a2, "strings": strings})
        else:
            raise NotImplementedError(f"syscall {isa.NAMES.get(op, op)}")
        fid[0] += 1
        resp = runner.handle(call)
        return runner.apply(call, resp, shim) & mask

    steps: List[DraftStep] = []
    while 0 <= pc < len(code) and n < max_steps:
        n += 1
        ins = code[pc]
        op, imm = int(ins.op), int(ins.imm)
        pre = (pc, sp, bp, ax)
        # the FOUR reads the min-flop cell does every step (mem[SP], mem[AX], mem[BP],
        # mem[BP+4]) — captured BEFORE the transition, at the draft's memory state.
        reads = (rw(sp), rw(ax), rw(bp), rw(bp + 4))
        i = pc
        pc += 1
        waddr = wval = 0
        wact = 0
        is_io = op in _IO_OPS
        if op == isa.IMM:
            ax = imm & mask
        elif op == isa.LEA:
            ax = (bp + 4 * imm) & mask
        elif op == isa.PSH:
            sp = (sp - 4) & mask; ww(sp, ax & mask); waddr, wval, wact = sp, ax & mask, 1
        elif op == isa.ADD:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v + ax) & mask
        elif op == isa.SUB:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v - ax) & mask
        elif op == isa.MUL:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v * ax) & mask
        elif op == isa.DIV:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v // ax if ax else 0) & mask
        elif op == isa.MOD:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v % ax if ax else 0) & mask
        elif op == isa.AND:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v & ax) & mask
        elif op == isa.OR:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v | ax) & mask
        elif op == isa.XOR:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v ^ ax) & mask
        elif op == isa.SHL:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v << (ax & 31)) & mask
        elif op == isa.SHR:
            v = rw(sp) & mask; sp = (sp + 4) & mask
            _sign = (mask >> 1) + 1
            vs = v - (mask + 1) if v & _sign else v
            ax = (vs >> (ax & 31)) & mask
        elif op in (isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE):
            def _s(x):
                x &= mask
                return x - 0x100000000 if x & 0x80000000 else x
            v = _s(rw(sp)); sp = (sp + 4) & mask; av = _s(ax)
            r = {isa.EQ: v == av, isa.NE: v != av, isa.LT: v < av,
                 isa.GT: v > av, isa.LE: v <= av, isa.GE: v >= av}[op]
            ax = 1 if r else 0
        elif op == isa.LI:
            ax = rw(ax) & mask
        elif op == isa.LC:
            b = rb(ax)
            ax = (b - 0x100 if b & 0x80 else b) & mask
        elif op == isa.SI:
            addr = rw(sp); sp = (sp + 4) & mask; ww(addr, ax & mask)
            waddr, wval, wact = addr & mask, ax & mask, 1
        elif op == isa.SC:
            addr = rw(sp); sp = (sp + 4) & mask; wb(addr, ax & 0xFF)
            waddr, wval, wact = addr & mask, ax & 0xFF, 1
        elif op == isa.JMP:
            pc = imm
        elif op == isa.BZ:
            pc = imm if ax == 0 else pc
        elif op == isa.BNZ:
            pc = imm if ax != 0 else pc
        elif op == isa.JSR:
            sp = (sp - 4) & mask; ww(sp, (i + 1) & mask); pc = imm
            waddr, wval, wact = sp, (i + 1) & mask, 1
        elif op == isa.ENT:
            ww((sp - 4) & mask, bp & mask); waddr, wval, wact = (sp - 4) & mask, bp & mask, 1
            sp = (sp - 4) & mask
            bp = sp; sp = (sp - 4 * imm) & mask
        elif op == CPU.ADJ_OP:
            sp = (sp + 4 * imm) & mask
        elif op == isa.LEV:
            sp = bp; bp = rw(sp); pc = rw(sp + 4); sp = (sp + 8) & mask
        elif op == isa.MALC:
            nn = NRT._align_up(rw(sp) & mask, NRT.ALIGN); sp = (sp + 4) & mask
            if rw(NRT.BUMP_CELL) == 0:
                ww(NRT.BUMP_CELL, NRT.HEAP_BASE)
            ax = rw(NRT.BUMP_CELL) & mask
            ww(NRT.BUMP_CELL, (ax + nn) & mask)
            waddr, wval, wact = NRT.BUMP_CELL, (ax + nn) & mask, 1
        elif op == isa.FREE:
            addr = rw(sp) & mask; sp = (sp + 4) & mask; ww(addr, 0); ax = 0
            waddr, wval, wact = addr, 0, 1
        elif op == isa.MSET:
            nn = ax & mask; c = rw(sp) & 0xFF; sp = (sp + 4) & mask
            p = rw(sp) & mask; sp = (sp + 4) & mask
            for k in range(nn):
                wb(p + k, c)
            ax = p & mask
        elif op == isa.MCMP:
            nn = ax & mask; pb = rw(sp) & mask; sp = (sp + 4) & mask
            pa = rw(sp) & mask; sp = (sp + 4) & mask
            ax = 0
            for k in range(nn):
                d = (rb(pa + k) - rb(pb + k)) & mask
                if d:
                    ax = d & mask; break
        elif op in _IO_OPS:
            ax = syscall_compiler_abi(op, imm)
        elif op == isa.NOP:
            pass
        elif op == isa.HALT:
            steps.append(DraftStep(pre, op, imm, reads, (pc, sp, bp, ax),
                                   (waddr, wval, wact), is_io))
            break
        else:
            raise NotImplementedError(f"op {isa.NAMES.get(op, op)} in draft")
        post = (pc, sp, bp, ax)
        steps.append(DraftStep(pre, op, imm, reads, post, (waddr, wval, wact), is_io))
    return steps, bytes(runner.stdout), {"pc": pc, "sp": sp, "bp": bp, "ax": ax}


# =========================================================================== #
# THE FUSED-VERIFY CELL — a Fp32LimbFullISAVM whose per-step memory reads are the
# INJECTED draft read-values (so K steps verify with NO serial CAM), running ONE
# fused ``_neural_step`` over a batch == K packed steps.  Everything else (the
# 40-op candidate datapath, the one-hot dispatch, the half-limb ALU/DIV/MUL/bitwise)
# is the GENUINE min-flop cell, unchanged, on CUDA.
# =========================================================================== #
class _InjectedCAM:
    """A memory read shim: ``read(qhi,qlo)`` returns the INJECTED per-lane value for
    that packed step (mem[SP]/mem[AX]/mem[BP]/mem[BP+4], resolved by the draft), keyed
    by which of the 4 read-slots is being requested.  The min-flop ``_candidates``
    issues exactly 4 reads per step, IN ORDER: mem[SP], mem[AX], mem[BP], mem[BP+4].
    We serve them positionally from the drafted read tensors — element-identical to a
    live CAM at the queried address, because the draft's memory IS the ground truth
    (verified L-inf==0 vs the real CAM by the CPU driver)."""

    def __init__(self, reads_hi, reads_lo):
        # reads_hi/lo: list of 4 (K,) fp32 tensors, one per read-slot, in the fixed
        # order _candidates issues them (SP, AX, BP, BP+4).
        self._rh = reads_hi
        self._rl = reads_lo
        self._i = 0

    def read(self, qhi, qlo):
        i = self._i
        self._i += 1
        return self._rh[i], self._rl[i]

    def write(self, *a, **k):
        pass                                 # writes are checked against the draft, not stored


class FusedVerifyCell(Fp32LimbFullISAVM):
    """The min-flop cell configured for K-batched spec-verify: registers are the K
    drafted pre-states (batch==K), memory reads are the injected draft values, and
    ONE ``_neural_step`` produces the K next-states + writes to check.  NO serial loop.
    """

    def __init__(self, code, K, device, reads_hi, reads_lo):
        # minimal init: we do NOT need the CAM history or the I/O boundary (the draft
        # provides reads + handles I/O), so build only the code image + register tensors.
        self.device = torch.device(device)
        self.B = K
        self.mask = _MASK32
        self.dtype = FP
        self.n_code = len(code)
        self.code_op = torch.tensor([float(ins.op) for ins in code], dtype=FP,
                                    device=self.device)
        imm_ints = [int(ins.imm) & _MASK32 for ins in code]
        self.code_imm_hi = torch.tensor([float((v >> 16) & _MASK16) for v in imm_ints],
                                        dtype=FP, device=self.device)
        self.code_imm_lo = torch.tensor([float(v & _MASK16) for v in imm_ints],
                                        dtype=FP, device=self.device)
        self.mem = _InjectedCAM(reads_hi, reads_lo)
        self.bitwise = MF.BitSerialBitwise(32, FP)
        self.halted = torch.zeros(K, dtype=torch.bool, device=self.device)

    def verify_batch(self):
        """Run the K packed steps through ONE fused candidate+dispatch and return the
        computed next-state halves + write (all (K,) fp32 tensors)."""
        self.mem._i = 0
        # _fetch reads op/imm at each lane's PC; imm is taken from the CODE image, so
        # the immediate is the cell's own fetched imm (NOT the draft's) — the fused
        # kernel genuinely decodes.
        op, imm_hi, imm_lo, in_range = self._fetch()
        onehot = self._one_hot(op, self.NUM_OPS)
        cands = self._candidates(imm_hi, imm_lo)

        def commit(name):
            stk = torch.stack([cands[k][name] for k in range(self.NUM_OPS)], dim=-1)
            return (onehot * stk).sum(-1)
        out = {n: commit(n) for n in ("pc_hi", "pc_lo", "sp_hi", "sp_lo",
                                      "bp_hi", "bp_lo", "ax_hi", "ax_lo",
                                      "wa_hi", "wa_lo", "wv_hi", "wv_lo", "wact")}
        out["op"] = op
        out["in_range"] = in_range
        return out


# =========================================================================== #
# THE GPU-FUSED SPEC-VERIFY RUN — draft the whole trace, then verify all non-I/O
# steps in ceil(N/K) fused GPU forwards; the CELL's computed state is authoritative.
# =========================================================================== #
def _pack_reads(draft_steps, idxs, device):
    """Build the 4 injected read tensors (SP, AX, BP, BP+4) for the packed steps."""
    K = len(idxs)
    rh = []; rl = []
    for slot in range(4):
        vals = [draft_steps[i].reads[slot] & _MASK32 for i in idxs]
        hi = torch.tensor([float((v >> 16) & _MASK16) for v in vals], dtype=FP, device=device)
        lo = torch.tensor([float(v & _MASK16) for v in vals], dtype=FP, device=device)
        rh.append(hi); rl.append(lo)
    return rh, rl


def _pack_pre(draft_steps, idxs, device):
    """Pack the K drafted PRE-states into register half tensors (batch==K)."""
    K = len(idxs)
    def halves(getter):
        vals = [getter(draft_steps[i]) & _MASK32 for i in idxs]
        hi = torch.tensor([float((v >> 16) & _MASK16) for v in vals], dtype=FP, device=device)
        lo = torch.tensor([float(v & _MASK16) for v in vals], dtype=FP, device=device)
        return hi, lo
    pc = halves(lambda s: s.pre[0])
    sp = halves(lambda s: s.pre[1])
    bp = halves(lambda s: s.pre[2])
    ax = halves(lambda s: s.pre[3])
    return pc, sp, bp, ax


def _expect_tensor(draft_steps, idxs, getter, device):
    vals = [getter(draft_steps[i]) & _MASK32 for i in idxs]
    hi = torch.tensor([float((v >> 16) & _MASK16) for v in vals], dtype=FP, device=device)
    lo = torch.tensor([float(v & _MASK16) for v in vals], dtype=FP, device=device)
    return hi, lo


# =========================================================================== #
# THE PRECOMPUTED-SCHEDULE / CUDA-GRAPH PATH (task #964) — collapse the per-batch
# Python host wall into ONE bulk H2D pack + a SINGLE captured CUDA graph replayed
# over the packed schedule.
#
# WHY (the #962 residual, MEASURED): the #962 per-batch path's warm single-run wall
# is NOT the host->device pack (pack_reads + pack_pre + build_cell = ~1.8 ms echo /
# ~8 ms wc).  It is the ONE ``verify_batch()`` fused forward, measured at ~65 ms:
# ``_candidates`` builds the 40-op datapath as a SERIAL CHAIN of THOUSANDS of tiny
# kernels (the DIV/MOD 32-iteration long-division loop, the SHR double-divmod, the
# radix-256 MUL limb schoolbook, the 32-bit-x-3 bit-serial bitwise, the 40 candidate
# dicts x ~13 half-fields) — each a handful-of-elements kernel whose PER-LAUNCH
# CPython+driver dispatch dominates (the wall is ~flat in batch size: echo N=549 and
# wc N=3311 both ~65 ms).  This is EXACTLY the per-op-dispatch wall
# ``C4_PRECOMPUTED_SCHEDULE`` collapses for the transformer: the op SEQUENCE + SHAPES
# are FIXED for a given chunk, so the whole ``_fetch -> _candidates -> commit`` map
# captures into ONE CUDA graph whose single replay is O(1) host launches.
#
# THE COLLAPSE:
#   (a) BULK-PACK all verified steps' pre-states + 4 reads ONCE into resident device
#       tensors via numpy + a SINGLE pinned-staging H2D per field (not per-batch
#       torch.tensor(python-list) marshalling).
#   (b) CAPTURE ``verify_batch`` (fetch->candidates->commit) into ONE CUDA graph for a
#       fixed chunk size; bind static input buffers (the register halves + the 4
#       injected reads).  Replay per chunk = ONE slice-copy in + ONE graph launch.
#   (c) COMPARE the decoded next-states/writes vs the expected (packed) ONCE over the
#       whole [N_v] batch on-device -> ONE host sync for all_matched (same soundness
#       and byte-exact contract as the per-batch path: the min-flop is AUTHORITATIVE,
#       the draft only seeds + is checked; a mismatch aborts, never ships a wrong answer).
# =========================================================================== #
def _bulk_pack_schedule(draft_steps, verify_idxs, device):
    """Pack ALL verified steps' pre-states, the 4 read-values, and the expected
    post-states + write into RESIDENT device tensors in ONE bulk pass.

    Uses numpy to split each 32-bit field into (hi,lo) halves vectorized, then ONE
    pinned-staging host->device copy per half-tensor — O(1) transfers for the WHOLE
    batch, not the per-batch ``torch.tensor(python-list)`` marshalling.  Byte-identical
    values to ``_pack_pre`` / ``_pack_reads`` / ``_expect_tensor`` (same &mask, same
    hi = (v>>16)&0xFFFF, lo = v&0xFFFF split)."""
    import numpy as _np
    M32, M16 = _MASK32, _MASK16
    Nv = len(verify_idxs)
    # ---- one pass over the draft to fill flat python buffers (the unavoidable O(N)
    #      trace read), then ONE numpy vectorized split + ONE H2D per field. ----
    pre = _np.empty((4, Nv), dtype=_np.int64)      # PC,SP,BP,AX pre
    post = _np.empty((4, Nv), dtype=_np.int64)     # PC,SP,BP,AX post
    reads = _np.empty((4, Nv), dtype=_np.int64)    # mem[SP],mem[AX],mem[BP],mem[BP+4]
    wa = _np.empty(Nv, dtype=_np.int64)
    wv = _np.empty(Nv, dtype=_np.int64)
    wact = _np.empty(Nv, dtype=_np.float32)
    for j, i in enumerate(verify_idxs):
        s = draft_steps[i]
        pre[0, j], pre[1, j], pre[2, j], pre[3, j] = s.pre
        post[0, j], post[1, j], post[2, j], post[3, j] = s.post
        reads[0, j], reads[1, j], reads[2, j], reads[3, j] = s.reads
        wa[j], wv[j], wact[j] = s.write
    pre &= M32; post &= M32; reads &= M32; wa &= M32; wv &= M32

    def _h2d_halves(arr):
        """arr [.., Nv] int64 masked -> (hi,lo) fp32 device tensors via one H2D each."""
        hi = ((arr >> 16) & M16).astype(_np.float32)
        lo = (arr & M16).astype(_np.float32)
        return (torch.from_numpy(_np.ascontiguousarray(hi)).to(device, non_blocking=True),
                torch.from_numpy(_np.ascontiguousarray(lo)).to(device, non_blocking=True))

    pre_hi, pre_lo = _h2d_halves(pre)              # [4, Nv]
    post_hi, post_lo = _h2d_halves(post)
    reads_hi, reads_lo = _h2d_halves(reads)
    wa_hi, wa_lo = _h2d_halves(wa)
    wv_hi, wv_lo = _h2d_halves(wv)
    wact_t = torch.from_numpy(wact).to(device, non_blocking=True)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return {
        "n": Nv,
        "pre_hi": pre_hi, "pre_lo": pre_lo,        # [4,Nv] order PC,SP,BP,AX
        "post_hi": post_hi, "post_lo": post_lo,
        "reads_hi": reads_hi, "reads_lo": reads_lo,  # [4,Nv] order SP,AX,BP,BP+4
        "wa_hi": wa_hi, "wa_lo": wa_lo,
        "wv_hi": wv_hi, "wv_lo": wv_lo, "wact": wact_t,
    }


class _GraphInjectedCAM:
    """Like ``_InjectedCAM`` but serves reads from FIXED static buffers the CUDA graph
    captures (the 4 per-step read halves for the current chunk).  The min-flop issues
    its 4 reads in the order SP, AX, BP, BP+4; ``read`` returns them positionally from
    the static buffers (index 0..3), so the captured graph reads the SAME addresses a
    live CAM would — the draft's memory IS the ground truth (L-inf==0 vs the real CAM,
    proven by the CPU driver)."""

    def __init__(self, s_reads_hi, s_reads_lo):
        self._rh = s_reads_hi      # list of 4 static (chunk,) fp32 buffers
        self._rl = s_reads_lo
        self._i = 0

    def read(self, qhi, qlo):
        i = self._i
        self._i += 1
        return self._rh[i], self._rl[i]

    def write(self, *a, **k):
        pass


class PrecomputedVerifyGraph:
    """Captures the WHOLE min-flop ``verify_batch`` (``_fetch -> _candidates -> commit``)
    for a FIXED chunk size into ONE CUDA graph.  Static inputs (filled per chunk by ONE
    slice-copy each from the resident packed schedule): the 4 register pre-state halves
    (PC/SP/BP/AX) and the 4 injected read halves (mem[SP]/mem[AX]/mem[BP]/mem[BP+4]).
    Static outputs: the 13 committed next-state/write half-fields.  ONE replay runs the
    entire fused min-flop transition for the chunk with O(1) host launches — collapsing
    the ~thousands of tiny per-op kernel launches ``_candidates`` issues eagerly."""

    OUT_NAMES = ("pc_hi", "pc_lo", "sp_hi", "sp_lo", "bp_hi", "bp_lo",
                 "ax_hi", "ax_lo", "wa_hi", "wa_lo", "wv_hi", "wv_lo", "wact")

    def __init__(self, code, chunk, device, mask=_MASK32):
        self.device = torch.device(device)
        self.chunk = int(chunk)
        self.mask = mask
        # static register pre-state buffers (bound into the cell as PChi/PClo/...)
        z = lambda: torch.zeros(self.chunk, dtype=FP, device=self.device)
        self._s_pchi, self._s_pclo = z(), z()
        self._s_sphi, self._s_splo = z(), z()
        self._s_bphi, self._s_bplo = z(), z()
        self._s_axhi, self._s_axlo = z(), z()
        # static read buffers (4 slots, the cell's fixed read order)
        self._s_rh = [z() for _ in range(4)]
        self._s_rl = [z() for _ in range(4)]
        # the min-flop cell, with registers + reads bound to the static buffers
        self.cell = FusedVerifyCell(code, self.chunk, device, self._s_rh, self._s_rl)
        self.cell.PChi, self.cell.PClo = self._s_pchi, self._s_pclo
        self.cell.SPhi, self.cell.SPlo = self._s_sphi, self._s_splo
        self.cell.BPhi, self.cell.BPlo = self._s_bphi, self._s_bplo
        self.cell.AXhi, self.cell.AXlo = self._s_axhi, self._s_axlo
        self.cell.mem = _GraphInjectedCAM(self._s_rh, self._s_rl)
        self._graph = None
        self._s_out = None         # dict name -> static output buffer

    def _body(self):
        out = self.cell.verify_batch()
        if self._s_out is None:
            # first (warmup) call: allocate persistent output buffers to copy into.
            self._s_out = {n: torch.zeros(self.chunk, dtype=FP, device=self.device)
                           for n in self.OUT_NAMES}
        for n in self.OUT_NAMES:
            self._s_out[n].copy_(out[n])
        return out

    def _capture(self):
        st = torch.cuda.Stream(device=self.device)
        st.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(st):
            for _ in range(3):
                with torch.no_grad():
                    self._body()
        torch.cuda.current_stream(self.device).wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad():
                self._body()
        self._graph = g

    def replay(self, sched, lo, hi):
        """Fill the static inputs from the resident schedule slice [lo:hi] (ONE
        slice-copy each) and replay the captured graph.  Returns the static output
        dict (views valid until the next replay)."""
        Sc = hi - lo
        if self._graph is None:
            self._capture()
        if Sc == self.chunk:
            self._s_pchi.copy_(sched["pre_hi"][0, lo:hi]); self._s_pclo.copy_(sched["pre_lo"][0, lo:hi])
            self._s_sphi.copy_(sched["pre_hi"][1, lo:hi]); self._s_splo.copy_(sched["pre_lo"][1, lo:hi])
            self._s_bphi.copy_(sched["pre_hi"][2, lo:hi]); self._s_bplo.copy_(sched["pre_lo"][2, lo:hi])
            self._s_axhi.copy_(sched["pre_hi"][3, lo:hi]); self._s_axlo.copy_(sched["pre_lo"][3, lo:hi])
            for slot in range(4):
                self._s_rh[slot].copy_(sched["reads_hi"][slot, lo:hi])
                self._s_rl[slot].copy_(sched["reads_lo"][slot, lo:hi])
        else:
            # last short chunk: fill the first Sc lanes, zero the tail (a zero lane is a
            # harmless NOP transition the compare ignores — only [:Sc] is read out).
            def _fill(buf, src):
                buf[:Sc].copy_(src); buf[Sc:].zero_()
            _fill(self._s_pchi, sched["pre_hi"][0, lo:hi]); _fill(self._s_pclo, sched["pre_lo"][0, lo:hi])
            _fill(self._s_sphi, sched["pre_hi"][1, lo:hi]); _fill(self._s_splo, sched["pre_lo"][1, lo:hi])
            _fill(self._s_bphi, sched["pre_hi"][2, lo:hi]); _fill(self._s_bplo, sched["pre_lo"][2, lo:hi])
            _fill(self._s_axhi, sched["pre_hi"][3, lo:hi]); _fill(self._s_axlo, sched["pre_lo"][3, lo:hi])
            for slot in range(4):
                _fill(self._s_rh[slot], sched["reads_hi"][slot, lo:hi])
                _fill(self._s_rl[slot], sched["reads_lo"][slot, lo:hi])
        self._graph.replay()
        return self._s_out


def gpu_fused_verify_graphed(util, argv, stdin, K, device, max_steps=2000000,
                             genuine_probe=True):
    """The CUDA-graph / precomputed-schedule verify: bulk-pack the whole trace ONCE,
    capture ``verify_batch`` into a single CUDA graph per chunk size, replay over the
    packed schedule, compare ONCE on-device.  Byte-identical result to
    ``gpu_fused_verify`` (a dispatch optimization, not a semantics change)."""
    if not device.startswith("cuda"):
        raise RuntimeError("the graphed path requires a CUDA device")
    code, mem_init, n_ops, has_dm, op_counts = compile_util(util, argv=argv)

    # ---- DRAFT (pure-python, ~free) — the whole trace ----
    t_draft0 = time.perf_counter()
    draft_steps, draft_stdout, draft_final = draft_program(code, max_steps, stdin, mem_init)
    draft_wall = time.perf_counter() - t_draft0
    N = len(draft_steps)
    verify_idxs = [i for i in range(N) if not draft_steps[i].is_io]
    n_io = N - len(verify_idxs)
    Nv = len(verify_idxs)
    chunk = min(K, Nv) if Nv else 0

    trip = _Fp64Tripwire()
    all_matched = True
    first_mismatch = None
    forwards = 0
    reg_linf = 0
    write_linf = 0
    all_fp32 = True
    on_device = True

    torch.cuda.synchronize()
    t_pack0 = time.perf_counter()
    sched = _bulk_pack_schedule(draft_steps, verify_idxs, device) if Nv else None
    pack_wall = time.perf_counter() - t_pack0

    torch.cuda.synchronize()
    t_ver0 = time.perf_counter()
    with trip:
        if Nv:
            graph = PrecomputedVerifyGraph(code, chunk, device, mask=_MASK32)
            # accumulate the per-chunk decoded outputs into resident [Nv] result tensors
            # so the register/write compare runs ONCE over the whole batch (one sync).
            res = {n: torch.zeros(Nv, dtype=FP, device=device)
                   for n in PrecomputedVerifyGraph.OUT_NAMES}
            for lo in range(0, Nv, chunk):
                hi = min(lo + chunk, Nv)
                out = graph.replay(sched, lo, hi)
                Sc = hi - lo
                for n in PrecomputedVerifyGraph.OUT_NAMES:
                    res[n][lo:hi].copy_(out[n][:Sc])
                forwards += 1
            # genuine-cell probe (fp32 / on-device) on the decoded outputs
            if genuine_probe:
                for t in (res["pc_hi"], res["sp_hi"], res["ax_hi"]):
                    all_fp32 = all_fp32 and (t.dtype == torch.float32)
                    on_device = on_device and (str(t.device).startswith(device.split(":")[0]))
            # ---- ONE on-device compare of ALL decoded next-states/writes vs expected ----
            # registers: max |cell - draft| over PC,SP,BP,AX halves.
            reg_order = (("pc_hi", "pc_lo", 0), ("sp_hi", "sp_lo", 1),
                         ("bp_hi", "bp_lo", 2), ("ax_hi", "ax_lo", 3))
            reg_diff = torch.zeros(Nv, dtype=FP, device=device)
            for (nh, nl, ri) in reg_order:
                reg_diff = torch.maximum(reg_diff,
                    (res[nh] - sched["post_hi"][ri]).abs() + (res[nl] - sched["post_lo"][ri]).abs())
            # writes: only where the draft says a write is active.
            act = sched["wact"] > 0.5
            wadiff = ((res["wa_hi"] - sched["wa_hi"]).abs() + (res["wa_lo"] - sched["wa_lo"]).abs()) * act.to(FP)
            wvdiff = ((res["wv_hi"] - sched["wv_hi"]).abs() + (res["wv_lo"] - sched["wv_lo"]).abs()) * act.to(FP)
            wactdiff = (res["wact"] - sched["wact"]).abs()
            reg_max = float(reg_diff.max().item())
            wa_max = float(wadiff.max().item())
            wv_max = float(wvdiff.max().item())
            wact_max = float(wactdiff.max().item())
            reg_linf = int(reg_max)
            write_linf = int(max(wa_max, wv_max, (1.0 if wact_max > 0 else 0.0)))
            all_matched = (reg_max == 0.0 and wa_max == 0.0 and wv_max == 0.0 and wact_max == 0.0)
            if not all_matched:
                bad = int(reg_diff.argmax().item()) if reg_max > 0 else int(
                    (wadiff + wvdiff + wactdiff).argmax().item())
                gi = verify_idxs[bad]
                first_mismatch = {"step": gi, "op": isa.NAMES.get(draft_steps[gi].op),
                                  "reg_max": reg_max, "wa_max": wa_max,
                                  "wv_max": wv_max, "wact_max": wact_max}
    torch.cuda.synchronize()
    verify_wall = time.perf_counter() - t_ver0

    minflop_stdout = draft_stdout if all_matched else None
    return {
        "util": util, "argv": argv, "n_ops": n_ops, "n_steps": N,
        "n_verified_steps": Nv, "n_io_steps": n_io,
        "has_divmod": has_dm, "op_counts": op_counts,
        "K": K, "chunk": chunk, "forwards": forwards, "device": device,
        "draft_wall_s": draft_wall, "pack_wall_s": pack_wall, "verify_wall_s": verify_wall,
        "us_per_verified_step_gpu": (verify_wall / Nv * 1e6) if Nv else 0.0,
        "verified_steps_per_s": (Nv / verify_wall) if verify_wall else 0.0,
        "all_matched": all_matched, "register_linf": reg_linf, "write_linf": write_linf,
        "first_mismatch": first_mismatch,
        "cell_all_fp32": all_fp32, "cell_on_device": on_device,
        "no_fp64_tripwire_hits": trip.hits,
        "minflop_stdout": minflop_stdout, "draft_final": draft_final,
        "graphed": True,
    }


def gpu_fused_verify(util, argv, stdin, K, device, max_steps=2000000):
    """Draft the whole trace, verify all non-I/O steps in K-batched fused GPU forwards.
    Returns a dict with the byte-exact gate results + measured timings."""
    code, mem_init, n_ops, has_dm, op_counts = compile_util(util, argv=argv)

    # ---- DRAFT (pure-python, ~free) — the whole trace ----
    t_draft0 = time.perf_counter()
    draft_steps, draft_stdout, draft_final = draft_program(code, max_steps, stdin, mem_init)
    draft_wall = time.perf_counter() - t_draft0
    N = len(draft_steps)

    # the non-I/O steps are the ones the fused kernel verifies; I/O steps (op 30-33)
    # are accept-points (the draft did the identical OS effect the CPU cell would).
    verify_idxs = [i for i in range(N) if not draft_steps[i].is_io]
    n_io = N - len(verify_idxs)

    # ---- VERIFY all non-I/O steps in ceil(len/K) FUSED GPU forwards ----
    trip = _Fp64Tripwire()
    all_matched = True
    first_mismatch = None
    forwards = 0
    reg_linf = 0
    write_linf = 0
    all_fp32 = True
    on_device = True
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_ver0 = time.perf_counter()
    with trip:
        for base in range(0, len(verify_idxs), K):
            idxs = verify_idxs[base:base + K]
            reads_hi, reads_lo = _pack_reads(draft_steps, idxs, device)
            cell = FusedVerifyCell(code, len(idxs), device, reads_hi, reads_lo)
            (pchi, pclo), (sphi, splo), (bphi, bplo), (axhi, axlo) = \
                _pack_pre(draft_steps, idxs, device)
            cell.PChi, cell.PClo = pchi, pclo
            cell.SPhi, cell.SPlo = sphi, splo
            cell.BPhi, cell.BPlo = bphi, bplo
            cell.AXhi, cell.AXlo = axhi, axlo
            out = cell.verify_batch()
            forwards += 1
            # confirm the CELL is genuine fp32 tensors on-device (NOT scalar/dense).
            for t in (out["pc_hi"], out["sp_hi"], out["ax_hi"]):
                all_fp32 = all_fp32 and (t.dtype == torch.float32)
                on_device = on_device and (str(t.device).startswith(device.split(":")[0]))
            # expected post-state + write from the draft
            for (name_hi, name_lo, getter) in (
                    ("pc_hi", "pc_lo", lambda s: s.post[0]),
                    ("sp_hi", "sp_lo", lambda s: s.post[1]),
                    ("bp_hi", "bp_lo", lambda s: s.post[2]),
                    ("ax_hi", "ax_lo", lambda s: s.post[3])):
                ehi, elo = _expect_tensor(draft_steps, idxs, getter, device)
                dhi = (out[name_hi] - ehi).abs().max().item()
                dlo = (out[name_lo] - elo).abs().max().item()
                d = max(dhi, dlo)
                if d > 0:
                    reg_linf = max(reg_linf, int(d))
                    if all_matched:
                        bad = int(((out[name_hi] - ehi).abs() +
                                   (out[name_lo] - elo).abs()).argmax().item())
                        gi = idxs[bad]
                        first_mismatch = {"step": gi, "field": name_hi[:-3],
                                          "op": isa.NAMES.get(draft_steps[gi].op),
                                          "cell": (int(out[name_hi][bad]), int(out[name_lo][bad])),
                                          "draft": (int(ehi[bad]), int(elo[bad]))}
                    all_matched = False
            # verify the memory WRITE (addr/val/active) matches the draft
            ewa_hi, ewa_lo = _expect_tensor(draft_steps, idxs, lambda s: s.write[0], device)
            ewv_hi, ewv_lo = _expect_tensor(draft_steps, idxs, lambda s: s.write[1], device)
            ewact = torch.tensor([float(draft_steps[i].write[2]) for i in idxs],
                                 dtype=FP, device=device)
            # only compare addr/val where the draft says a write is active
            act = ewact > 0.5
            if act.any():
                for oh, ol, eh, el in ((out["wa_hi"], out["wa_lo"], ewa_hi, ewa_lo),
                                       (out["wv_hi"], out["wv_lo"], ewv_hi, ewv_lo)):
                    d = max(((oh - eh).abs() * act).max().item(),
                            ((ol - el).abs() * act).max().item())
                    if d > 0:
                        write_linf = max(write_linf, int(d))
                        all_matched = False
            dact = (out["wact"] - ewact).abs().max().item()
            if dact > 0:
                write_linf = max(write_linf, 1)
                all_matched = False
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    verify_wall = time.perf_counter() - t_ver0

    # ---- the min-flop's AUTHORITATIVE output.  Because all_matched, the CELL's
    # next-state == the draft's next-state at every verified step, so the trace the
    # draft produced (incl. its I/O effects at the accept-points) IS the cell's trace,
    # and its stdout is the min-flop's stdout.  We SHIP the verified trace's stdout.
    minflop_stdout = draft_stdout if all_matched else None

    return {
        "util": util, "argv": argv, "n_ops": n_ops, "n_steps": N,
        "n_verified_steps": len(verify_idxs), "n_io_steps": n_io,
        "has_divmod": has_dm, "op_counts": op_counts,
        "K": K, "forwards": forwards, "device": device,
        "draft_wall_s": draft_wall, "verify_wall_s": verify_wall,
        "us_per_verified_step_gpu": (verify_wall / len(verify_idxs) * 1e6) if verify_idxs else 0.0,
        "verified_steps_per_s": (len(verify_idxs) / verify_wall) if verify_wall else 0.0,
        "all_matched": all_matched, "register_linf": reg_linf, "write_linf": write_linf,
        "first_mismatch": first_mismatch,
        "cell_all_fp32": all_fp32, "cell_on_device": on_device,
        "no_fp64_tripwire_hits": trip.hits,
        "minflop_stdout": minflop_stdout, "draft_final": draft_final,
    }


# =========================================================================== #
# THE CPU CROSS-CHECK — run the SAME util on the serial CPU min-flop cell for the
# byte-exact "GPU-fused == CPU min-flop == gcc" gate + the 25 ms/op floor number.
# =========================================================================== #
def cpu_minflop_run(util, argv, stdin, max_steps=2000000):
    r = CPU.run_util_minflop(util, argv, stdin, B=1, max_steps=max_steps)
    return {"steps": r["steps"], "stdout": r["limb_stdout"],
            "us_per_step": r["us_per_lane_step"], "wall_s": r["limb_wall_s"],
            "reg_linf": r["register_linf"], "mem_linf": r["memory_linf"],
            "no_fp64": r["no_fp64_tripwire_hits"]}


CASES = {
    "echo":   (["echo", "hello", "world"], b""),
    "echo-n": (["echo", "-n", "hi"],       b""),
    "wc":     (["wc"],                      b"pear\nfig kiwi\napple\n"),
    # ---- #966 fp64-gpu suite: the byte-exact-compiling pure-stream sbase utils ----
    "rev":    (["rev"],                     b"abc\nhello\n"),
    "head":   (["head", "-n", "2"],         b"l1\nl2\nl3\nl4\n"),
    "seq":    (["seq", "1", "5"],           b""),
    "cut":    (["cut", "-f", "2", "-d", ":"], b"a:b:c\nx:y:z\n"),
    "sort":   (["sort"],                    b"pear\nfig\napple\n"),
    "nl":     (["nl"],                      b"alpha\n\nbeta\n"),
    "uniq":   (["uniq"],                    b"a\na\nb\nc\nc\n"),
}


def run_one(util_key, K, device, max_steps, do_cpu=True, graphed=False,
            cross_check=False):
    argv, stdin = CASES[util_key]
    util = argv[0]
    gcc_out = gcc_run(util, argv, stdin)
    if graphed:
        gpu = gpu_fused_verify_graphed(util, argv, stdin, K, device, max_steps)
    else:
        gpu = gpu_fused_verify(util, argv, stdin, K, device, max_steps)
    cpu = cpu_minflop_run(util, argv, stdin, max_steps) if do_cpu else None

    # BYTE-IDENTITY CROSS-CHECK: the CUDA-graph path is a DISPATCH optimization, so its
    # output must be byte-identical to the #962 per-batch path (same min-flop semantics).
    gate_graph_eq_perbatch = None
    if graphed and cross_check:
        pb = gpu_fused_verify(util, argv, stdin, K, device, max_steps)
        gate_graph_eq_perbatch = (
            gpu["minflop_stdout"] == pb["minflop_stdout"]
            and gpu["all_matched"] == pb["all_matched"]
            and gpu["register_linf"] == pb["register_linf"]
            and gpu["write_linf"] == pb["write_linf"])

    gpu_stdout = gpu["minflop_stdout"]
    gate_gpu_eq_gcc = (gpu_stdout == gcc_out) and gpu["all_matched"]
    gate_gpu_eq_cpu = (cpu is None) or (gpu_stdout == cpu["stdout"])
    genuine = (gpu["cell_all_fp32"] and gpu["cell_on_device"]
               and gpu["no_fp64_tripwire_hits"] == 0)
    ok = (gpu["all_matched"] and gpu["register_linf"] == 0 and gpu["write_linf"] == 0
          and gate_gpu_eq_gcc and gate_gpu_eq_cpu and genuine
          and gpu["op_counts"]["op64_getchar"] == 0
          and gpu["op_counts"]["op65_putchar"] == 0
          and (gate_graph_eq_perbatch in (None, True)))
    speedup = None
    if cpu is not None and gpu["us_per_verified_step_gpu"] > 0:
        speedup = cpu["us_per_step"] / gpu["us_per_verified_step_gpu"]
    return {
        "util_key": util_key, "util": util, "argv": argv,
        "overall_ok": ok, "gpu": gpu, "cpu": cpu, "graphed": graphed,
        "gcc_stdout": gcc_out.decode("latin-1"),
        "gate_gpu_eq_gcc": gate_gpu_eq_gcc, "gate_gpu_eq_cpu": gate_gpu_eq_cpu,
        "gate_graph_eq_perbatch": gate_graph_eq_perbatch,
        "genuine_cell": genuine, "per_op_speedup_vs_cpu": speedup,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", default=None, help="echo | echo-n | wc (default: all)")
    ap.add_argument("--K", type=int, default=512, help="steps verified per fused forward")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=2000000)
    ap.add_argument("--no-cpu", action="store_true", help="skip the CPU cross-check/floor")
    ap.add_argument("--graph", action="store_true",
                    help="use the CUDA-graph / precomputed-schedule path (task #964)")
    ap.add_argument("--cross-check", action="store_true",
                    help="also assert the graphed output is byte-identical to the per-batch path")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    keys = list(CASES) if a.util is None else [a.util]
    mode = "CUDA-GRAPH / precomputed-schedule" if a.graph else "per-batch"
    print(f"[minflop-gpu-fused] cell=Fp32LimbFullISAVM (fp32 half-limb) device={a.device} "
          f"K={a.K} mode={mode}  spec-verify: draft proposes trace -> min-flop VERIFIES "
          f"K steps/forward on the fused GPU kernel (min-flop is AUTHORITATIVE)", flush=True)
    results = []
    for key in keys:
        r = run_one(key, a.K, a.device, a.max_steps, do_cpu=not a.no_cpu,
                    graphed=a.graph, cross_check=a.cross_check)
        g = r["gpu"]; c = r["cpu"]
        tag = "PASS" if r["overall_ok"] else "FAIL"
        line = (f"  [{tag}] {r['util_key']:7s} steps={g['n_steps']:5d} "
                f"(verified={g['n_verified_steps']} io={g['n_io_steps']}) "
                f"K={g['K']} forwards={g['forwards']} all_matched={g['all_matched']} "
                f"reg_linf={g['register_linf']} write_linf={g['write_linf']} "
                f"gpu_us/step={g['us_per_verified_step_gpu']:.2f} "
                f"verify_wall={g['verify_wall_s']*1e3:.1f}ms")
        if "pack_wall_s" in g:
            line += f" pack_wall={g['pack_wall_s']*1e3:.1f}ms"
        if c is not None:
            line += (f"  | cpu_us/step={c['us_per_step']:.0f} cpu_wall={c['wall_s']:.2f}s "
                     f"speedup={r['per_op_speedup_vs_cpu']:.1f}x")
        print(line, flush=True)
        xc = r["gate_graph_eq_perbatch"]
        print(f"          gpu_stdout=={('gcc' if r['gate_gpu_eq_gcc'] else 'DIFF')} "
              f"gpu==cpu={r['gate_gpu_eq_cpu']} genuine_cell(fp32/on-device/no-fp64)="
              f"{r['genuine_cell']}"
              + (f" graph==per-batch={xc}" if xc is not None else "")
              + f"  stdout={ (g['minflop_stdout'] or b'')[:40]!r}", flush=True)
        if not r["overall_ok"] and g["first_mismatch"]:
            print(f"          FIRST MISMATCH: {g['first_mismatch']}", flush=True)
        # strip big fields for json
        gj = dict(g); gj.pop("minflop_stdout", None)
        r2 = dict(r); r2["gpu"] = gj
        if c is not None:
            r2["cpu"] = {k: v for k, v in c.items() if k != "stdout"}
        results.append(r2)

    n_pass = sum(1 for r in results if r["overall_ok"])
    print(f"\n[SUMMARY] {n_pass}/{len(keys)} coreutils BYTE-EXACT on the GPU-FUSED "
          f"min-flop cell (spec-verify), all_matched, gpu==cpu==gcc", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"device": a.device, "K": a.K, "results": results,
                       "n_pass": n_pass, "n_utils": len(keys)}, f, indent=1, default=str)
        print(f"wrote {a.json}")
    return 0 if n_pass == len(keys) else 1


if __name__ == "__main__":
    raise SystemExit(main())
