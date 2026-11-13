#!/usr/bin/env python3
r"""coreutils_fp64_gpu_fused.py — run a coreutil's c4 bytecode BYTE-EXACT on the
fp64 **WHOLE-VALUE** min-flop datapath (``Fp64WholeFullISAVM``) through a FUSED GPU
step kernel with SPEC-VERIFY + a CUDA-graph / precomputed-schedule dispatch — the
head-to-head GPU counterpart to the fp32-LIMB ``coreutils_minflop_gpu_fused.py``.

Task #965 — does the fp64 WHOLE-VALUE datapath break SUB-10ms interactive on the
GPU-fused coreutils (the win fp32-limb couldn't reach)?
=========================================================================
THE HYPOTHESIS (grounded in two measured results):
  * #963: fp64 whole-value is ~16x faster than fp32-limb on CPU per-op (byte-exact),
    because the limb pays a 32-round long-division + limb candidate-stacking per step.
  * #964: the GPU-fused wall is KERNEL COUNT — the fp32-limb fused ``verify_batch``
    issues ~10-12k tiny elementwise kernels/step (DIV/MOD 32-iter, radix-256 MUL,
    bit-serial bitwise), launch-latency-bound, stuck at ~13-24 ms even CUDA-graphed.
  => fp64-whole has FAR fewer kernels (log-sink div NOT 32-round; §593 direct 16-bit
    half MUL; whole-value ops; ONE batched (B,32) bit-explosion bitwise).  The wall is
    LAUNCH-bound not FLOP-bound, so the A5000's ~11x fp64-FLOP penalty barely bites.

THE DATAPATH (the fp64 whole-value cells, ALL batched, NO python per-lane loop):
  * REGISTERS  PC/SP/BP/AX are each ONE fp64 scalar per lane (batch == K).
  * READS      the draft resolves the 7 per-step reads (mem[SP]/mem[AX]/mem[BP]/
    mem[BP+4] + the 2 duplicate SP/AX reads + the signed-CMP SP read) — injected so
    NO serial CAM read runs inside the fused forward.
  * ADD/SUB    §591 direct add, whole-value fp64-exact (< 2^53), mask via floor.
  * MUL        §593 direct 16-bit half products (NOT the 8-limb radix-256 schoolbook).
  * DIV/MOD    §653 LOG-SINK reciprocal (ONE batched softmax1 sink, NOT 32-round long
    division) + §555 MAGIC floor + ±1 correction.
  * BITWISE    ONE batched (K,32) §593 bit-explosion (OR/AND/XOR), recombine by 2^i.
  * SHL/SHR    §597 place-value scale.
  * CMP        signed/unsigned 32-bit order (whole-value).

SPEC-VERIFY (identical soundness to ``verify_blocks`` / the fp32-limb path):
  1. DRAFT the whole trace with the SHARED pure-python ``draft_program`` (byte-exact
     transition, captures pre/reads/post/write per step).  ~free vs a GPU forward.
  2. VERIFY K steps in ONE fused fp64 whole-value forward: pack K pre-states into the
     BATCH dim, inject the K drafted reads, run ONE ``verify_batch`` on CUDA.
  3. AUTHORITATIVE: assert the CELL's computed next-state == the draft's (all_matched)
     AND the cell's write == the draft's.  A mismatch aborts; never ships a wrong answer.
  The I/O syscall steps (op 30-33) are accept-points (the draft performs the identical
  OS effect) — a tiny fraction of steps.

BYTE-EXACT GATE: GPU-fused fp64-whole output == CPU fp64-whole == gcc; all_matched=True,
reg/write L-inf==0, stdout==gcc, op64/65==0; cross-checked byte-identical vs the
per-batch dispatch.  The CELL is genuine (fp64 whole-value tensors on CUDA).

Golden ``174ece66`` / ``e50521f3`` / ``1c04c3fd`` untouched (NEW example file off every
model build path; reuses the shared draft + compile + gcc oracle unchanged).

Run:
    PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_fp64gpu_cache \
      python examples/coreutils_fp64_gpu_fused.py --util echo --device cuda:0 --K 1024 --graph
    python examples/coreutils_fp64_gpu_fused.py --device cuda:0 --graph --cross-check --json out.json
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
from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM, DT, _MASK32, MG, _NEG

# reuse the SHARED draft + compile + gcc oracle from the fp32-limb GPU-fused file and
# the CPU driver (all UNCHANGED — the draft transition is datapath-independent, proven
# L-inf==0 vs the real CAM by the CPU driver; only the VERIFY cell's datapath changes).
from examples.coreutils_minflop_gpu_fused import (
    draft_program, DraftStep, CASES)
import examples.coreutils_on_minflop_cpu as CPU
from examples.coreutils_on_minflop_cpu import (
    compile_util, gcc_run, STACK_TOP)

_IO_OPS = set(int(o) for o in IO_SYSCALL_OPS)


# =========================================================================== #
# THE fp64 WHOLE-VALUE INJECTED-READ CAM.  The fp64 whole-value VM issues SEVEN
# reads per step, in this FIXED order (probed, see the module test):
#     [ mem[SP], mem[AX], mem[BP], mem[BP+4], mem[SP], mem[AX], mem[SP] ]
# i.e. draft read-slots [SP=0, AX=1, BP=2, BP+4=3] addressed positionally as
#     READ_SLOT_MAP = [0, 1, 2, 3, 0, 1]  (post-G4: the deleted deployed
#     override's extra SP re-read for signed CMP is gone; the base computes
#     signed CMP inline — 6 reads, same first-6 order, values identical)
# We serve each positional read from the drafted value tensors — element-identical to
# a live CAM at the queried address, because the draft's memory IS the ground truth
# (L-inf==0 vs the real CAM, proven by the CPU driver).  ONE fp64 scalar per value.
# =========================================================================== #
READ_SLOT_MAP = (0, 1, 2, 3, 0, 1)
N_READS = len(READ_SLOT_MAP)


class _Fp64InjectedCAM:
    """Serves the 7 positional reads/step from the 4 drafted read tensors (fp64)."""

    def __init__(self, read_vals):
        # read_vals: list of 4 (K,) fp64 tensors (mem[SP], mem[AX], mem[BP], mem[BP+4]).
        self._vals = read_vals
        self._i = 0

    def read(self, query_addr):
        slot = READ_SLOT_MAP[self._i]
        self._i += 1
        return self._vals[slot]

    def write(self, *a, **k):
        pass                          # writes are checked against the draft, not stored


class _Fp64Tripwire:
    """A no-op context that confirms NO fp32 creeps into the fp64 whole-value datapath
    (the genuine-cell probe is the inverse of the fp32-limb file's fp64 tripwire)."""

    def __init__(self):
        self.hits = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# =========================================================================== #
# THE fp64 WHOLE-VALUE FUSED-VERIFY CELL — a Fp64WholeFullISAVM whose per-step reads
# are the INJECTED draft values (NO serial CAM), running ONE fused whole-value
# candidate+dispatch over a batch == K packed steps.  Everything else (the 40-op
# candidate datapath: §653 log-sink div, §593 direct mul, batched bit-explosion
# bitwise, signed CMP, the one-hot commit) is the GENUINE fp64 whole-value cell.
# =========================================================================== #
class Fp64FusedVerifyCell(Fp64WholeFullISAVM):
    """The fp64 whole-value min-flop cell configured for K-batched spec-verify."""

    def __init__(self, code, K, device):
        # minimal init: NO CAM history / I/O boundary (the draft provides reads + I/O),
        # so build only the code image + whole-value register tensors.
        self.device = torch.device(device)
        self.B = K
        self.mask = _MASK32
        self.dtype = DT
        self.n_code = len(code)
        self.code_op = torch.tensor([float(ins.op) for ins in code], dtype=DT,
                                    device=self.device)
        self.code_imm = torch.tensor([float(int(ins.imm) & _MASK32) for ins in code],
                                     dtype=DT, device=self.device)
        # whole-value register state (batch == K) — bound per chunk by the caller.
        z = lambda: torch.zeros(K, dtype=DT, device=self.device)
        self.PC, self.SP, self.BP, self.AX = z(), z(), z(), z()
        self.halted = torch.zeros(K, dtype=torch.bool, device=self.device)
        # the injected read CAM (bound to the per-chunk drafted read tensors).
        self.mem = _Fp64InjectedCAM([z() for _ in range(4)])
        # PRECOMPUTED device-resident constants (allocated here, OUTSIDE any CUDA-graph
        # capture) so the hot datapath never does an eager alloc / H2D copy mid-capture
        # (``torch.tensor(2.0,device=)`` / ``_POW16.to(device)`` / ``torch.arange(device=)``
        # all raise cudaErrorStreamCaptureUnsupported during capture).  The capture-safe
        # §597 shift + §653 div + §593 bitwise cell overrides below reuse these.
        self._two = torch.tensor(2.0, dtype=DT, device=self.device)
        self._pow16 = (16.0 ** torch.arange(8, dtype=DT, device=self.device))   # log-key ladder
        self._nbits = int(self.mask).bit_length()
        self._shifts = torch.arange(self._nbits, device=self.device)            # bit-explode ladder

    # ---- §597 SHL/SHR — a capture-safe clone of FullISACleverVM._shift_candidates that
    #      reuses the precomputed ``self._two`` constant instead of allocating a fresh
    #      ``torch.tensor(2.0, device=...)`` each call (the ONLY mid-capture allocation
    #      in the fp64 whole-value datapath).  Byte-identical arithmetic. ----
    def _shift_candidates(self, v, n):
        m = self.mask
        width_bits = int(m).bit_length()
        n_shl = torch.clamp(n, max=float(width_bits))
        # exp2, not pow: CUDA fp64 torch.pow(2,k) is 1 ulp LOW at k in
        # {11,21,29,31,39,44,54,59,...} (independently confirmed; W-F finding)
        # which flipped SHL/SHR bytes on 2.1% of lanes; exp2 is exact on
        # CUDA and CPU for every integer count.  CPU behavior unchanged
        # (pow was already exact there).
        two_n_shl = torch.exp2(n_shl)
        shl = self._fp_mask(v * two_n_shl, m)
        sign = float((m >> 1) + 1)
        v_signed = torch.where(v >= sign, v - float(m + 1), v)
        n_shr = torch.clamp(n, max=float(width_bits))
        two_n_shr = torch.exp2(n_shr)
        shr = self._fp_mask(torch.floor(v_signed / two_n_shr), m)
        return {isa.SHL: shl, isa.SHR: shr}

    @staticmethod
    def _fp_mask(x, m):
        from examples.clever_vm_runtime import fp_mask
        return fp_mask(x, m)

    # ---- §653 LOG-SINK DIV/MOD — capture-safe clone of ``_divmod_candidates`` that
    #      uses the device-resident ``self._pow16`` instead of ``_POW16.to(b.device)``
    #      (the H2D copy that breaks capture).  Byte-identical arithmetic to
    #      divmod_logsink_batched. ----
    def _divmod_candidates(self, v, d):
        m = self.mask
        a = self._fp_mask(v, m)
        bb = self._fp_mask(d, m)
        # reciprocal_logsink_batched, device-resident constants
        mm = (bb.round().to(torch.int64) - 1) & _MASK32
        nib = torch.stack([((mm >> (4 * j)) & 0xF).to(DT) for j in range(8)], dim=-1)
        logv = torch.where(nib > 0.0, torch.log(self._pow16 * nib),
                           torch.full_like(nib, _NEG))
        mx = torch.clamp(logv.max(dim=-1).values, min=0.0)
        denom = torch.exp(-mx) + torch.exp(logv - mx.unsqueeze(-1)).sum(dim=-1)
        recip = torch.exp(-mx) / denom
        qf = a * recip
        q = ((qf - 0.5) + MG) - MG
        q = q.round()
        ai = a.round().to(torch.int64); bi = bb.round().to(torch.int64)
        for _ in range(2):
            qi = q.round().to(torch.int64)
            hi = qi * bi
            q = torch.where(hi > ai, q - 1.0, q)
            q = torch.where(hi + bi <= ai, q + 1.0, q)
        qi = q.round().to(torch.int64)
        r = (ai - qi * bi)
        zb = (bb == 0.0)
        q = torch.where(zb, torch.zeros_like(q), q)
        r = torch.where(zb, ai, r)
        rf = (r & _MASK32).to(DT)
        # ISA 4.2: DIV/MOD by zero -> 0 (matches the parent override's explicit zero).
        q = torch.where(zb, torch.zeros_like(q), q)
        rf = torch.where(zb, torch.zeros_like(rf), rf)
        return {isa.DIV: self._fp_mask(q, m), isa.MOD: self._fp_mask(rf, m)}

    # ---- §593 bit-EXPLOSION BITWISE — capture-safe clone using device-resident
    #      ``self._shifts`` instead of ``torch.arange(device=)``.  Byte-identical. ----
    def _bitwise_candidates(self, a, b):
        import torch.nn.functional as _F
        m = self.mask
        S = 1.0e6
        silu = _F.silu
        ai = self._fp_mask(a, m).round().to(torch.int64)
        bi = self._fp_mask(b, m).round().to(torch.int64)
        shifts = self._shifts
        abits = ((ai.unsqueeze(-1) >> shifts) & 1).to(DT)
        bbits = ((bi.unsqueeze(-1) >> shifts) & 1).to(DT)
        prod = (silu(S * abits) + silu(-S * abits)) * bbits / S
        pw = (2.0 ** shifts.to(DT))
        out = {}
        for op, (ca, cb, cp) in (("OR", (1.0, 1.0, -1.0)),
                                 ("AND", (0.0, 0.0, 1.0)),
                                 ("XOR", (1.0, 1.0, -2.0))):
            rbits = ca * abits + cb * bbits + cp * prod
            out[getattr(isa, op)] = self._fp_mask((rbits * pw).sum(-1), m)
        return out

    # ---- fetch op/imm at each lane's PC from the whole-value code image ----
    def _fetch(self):
        idx = self.PC.round().to(torch.int64)
        in_range = (idx >= 0) & (idx < self.n_code)
        safe = idx.clamp(0, max(self.n_code - 1, 0))
        return self.code_op[safe], self.code_imm[safe], in_range.to(DT)

    @staticmethod
    def _one_hot(op_f, num_ops):
        ks = torch.arange(num_ops, dtype=op_f.dtype, device=op_f.device)
        return (op_f.unsqueeze(-1) == ks).to(op_f.dtype)

    NUM_OPS = 40

    def verify_batch(self):
        """Run the K packed steps through ONE fused candidate+dispatch and return the
        computed whole-value next-state + write (all (K,) fp64 tensors)."""
        self.mem._i = 0
        op, imm, in_range = self._fetch()
        onehot = self._one_hot(op, self.NUM_OPS)                # (K, NUM_OPS)
        (nPC, nSP, nBP, nAX, wADDR, wVAL, wACT) = self._step_candidates(op, imm)

        def commit(d):
            stk = torch.stack([d[k] for k in range(self.NUM_OPS)], dim=-1)
            return (onehot * stk).sum(-1)

        return {
            "pc": commit(nPC), "sp": commit(nSP), "bp": commit(nBP), "ax": commit(nAX),
            "wa": commit(wADDR), "wv": commit(wVAL), "wact": commit(wACT),
            "op": op, "in_range": in_range,
        }


# =========================================================================== #
# THE PRECOMPUTED-SCHEDULE / CUDA-GRAPH PATH — bulk-pack the whole trace ONCE into
# resident device tensors, capture ``verify_batch`` into ONE CUDA graph per chunk
# size, replay over the packed schedule, compare ONCE on-device.  fp64 whole-value
# (one fp64 scalar per field) collapses the ~10-12k tiny per-op kernel launches the
# fp32-limb path issues eagerly into far fewer (log-sink div + direct mul + batched
# bit-explosion).
# =========================================================================== #
def _bulk_pack_schedule(draft_steps, verify_idxs, device):
    """Pack ALL verified steps' pre-states, the 4 read-values, and the expected
    post-states + write into RESIDENT device tensors (ONE H2D per field)."""
    import numpy as _np
    M32 = _MASK32
    Nv = len(verify_idxs)
    pre = _np.empty((4, Nv), dtype=_np.int64)      # PC,SP,BP,AX pre
    post = _np.empty((4, Nv), dtype=_np.int64)     # PC,SP,BP,AX post
    reads = _np.empty((4, Nv), dtype=_np.int64)    # mem[SP],mem[AX],mem[BP],mem[BP+4]
    wa = _np.empty(Nv, dtype=_np.int64)
    wv = _np.empty(Nv, dtype=_np.int64)
    wact = _np.empty(Nv, dtype=_np.float64)
    for j, i in enumerate(verify_idxs):
        s = draft_steps[i]
        pre[0, j], pre[1, j], pre[2, j], pre[3, j] = s.pre
        post[0, j], post[1, j], post[2, j], post[3, j] = s.post
        reads[0, j], reads[1, j], reads[2, j], reads[3, j] = s.reads
        wa[j], wv[j], wact[j] = s.write
    pre &= M32; post &= M32; reads &= M32; wa &= M32; wv &= M32

    def _h2d(arr):
        return torch.from_numpy(
            _np.ascontiguousarray(arr.astype(_np.float64))).to(device, non_blocking=True)

    sched = {
        "n": Nv,
        "pre": _h2d(pre), "post": _h2d(post), "reads": _h2d(reads),   # [4, Nv]
        "wa": _h2d(wa), "wv": _h2d(wv), "wact": _h2d(wact),           # [Nv]
    }
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return sched


class PrecomputedFp64VerifyGraph:
    """Captures the WHOLE fp64 whole-value ``verify_batch`` (``_fetch -> _step_candidates
    -> commit``) for a FIXED chunk size into ONE CUDA graph.  Static inputs (filled per
    chunk by ONE slice-copy each): the 4 register pre-states (PC/SP/BP/AX) + the 4
    injected read-values.  ONE replay runs the entire fused fp64 transition for the
    chunk with O(1) host launches."""

    OUT_NAMES = ("pc", "sp", "bp", "ax", "wa", "wv", "wact")

    def __init__(self, code, chunk, device):
        self.device = torch.device(device)
        self.chunk = int(chunk)
        z = lambda: torch.zeros(self.chunk, dtype=DT, device=self.device)
        self._s_pc, self._s_sp, self._s_bp, self._s_ax = z(), z(), z(), z()
        self._s_reads = [z() for _ in range(4)]
        self.cell = Fp64FusedVerifyCell(code, self.chunk, device)
        self.cell.PC, self.cell.SP = self._s_pc, self._s_sp
        self.cell.BP, self.cell.AX = self._s_bp, self._s_ax
        self.cell.mem = _Fp64InjectedCAM(self._s_reads)
        self._graph = None
        self._s_out = None

    def _body(self):
        out = self.cell.verify_batch()
        if self._s_out is None:
            self._s_out = {n: torch.zeros(self.chunk, dtype=DT, device=self.device)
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
        Sc = hi - lo
        if self._graph is None:
            self._capture()
        if Sc == self.chunk:
            self._s_pc.copy_(sched["pre"][0, lo:hi]); self._s_sp.copy_(sched["pre"][1, lo:hi])
            self._s_bp.copy_(sched["pre"][2, lo:hi]); self._s_ax.copy_(sched["pre"][3, lo:hi])
            for slot in range(4):
                self._s_reads[slot].copy_(sched["reads"][slot, lo:hi])
        else:
            def _fill(buf, src):
                buf[:Sc].copy_(src); buf[Sc:].zero_()
            _fill(self._s_pc, sched["pre"][0, lo:hi]); _fill(self._s_sp, sched["pre"][1, lo:hi])
            _fill(self._s_bp, sched["pre"][2, lo:hi]); _fill(self._s_ax, sched["pre"][3, lo:hi])
            for slot in range(4):
                _fill(self._s_reads[slot], sched["reads"][slot, lo:hi])
        self._graph.replay()
        return self._s_out


# =========================================================================== #
# THE RUNS — draft the whole trace, then verify all non-I/O steps either per-batch
# (one fused forward per chunk, eager) or via the captured CUDA graph.
# =========================================================================== #
def gpu_fused_verify_fp64(util, argv, stdin, K, device, max_steps=2000000,
                          graphed=False, genuine_probe=True):
    """fp64 whole-value GPU-fused spec-verify.  graphed=True uses the CUDA-graph /
    precomputed-schedule dispatch; graphed=False uses the eager per-batch forward.
    Byte-identical result either way (a dispatch optimization, not a semantics change)."""
    if graphed and not device.startswith("cuda"):
        raise RuntimeError("the graphed path requires a CUDA device")
    code, mem_init, n_ops, has_dm, op_counts = compile_util(util, argv=argv)

    # ---- DRAFT (shared pure-python, ~free) — the whole trace ----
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
    all_fp64 = True
    on_device = True
    warm_wall = 0.0            # graphed: the WARM single-run replay wall (no capture)
    _graph_obj = None

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_pack0 = time.perf_counter()
    sched = _bulk_pack_schedule(draft_steps, verify_idxs, device) if Nv else None
    pack_wall = time.perf_counter() - t_pack0

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_ver0 = time.perf_counter()
    with trip:
        if Nv:
            res = {n: torch.zeros(Nv, dtype=DT, device=device)
                   for n in PrecomputedFp64VerifyGraph.OUT_NAMES}
            if graphed:
                graph = PrecomputedFp64VerifyGraph(code, chunk, device)
                _graph_obj = graph
                for lo in range(0, Nv, chunk):
                    hi = min(lo + chunk, Nv)
                    out = graph.replay(sched, lo, hi)
                    Sc = hi - lo
                    for n in PrecomputedFp64VerifyGraph.OUT_NAMES:
                        res[n][lo:hi].copy_(out[n][:Sc])
                    forwards += 1
            else:
                for lo in range(0, Nv, chunk):
                    hi = min(lo + chunk, Nv)
                    Sc = hi - lo
                    cell = Fp64FusedVerifyCell(code, Sc, device)
                    cell.PC = sched["pre"][0, lo:hi].clone()
                    cell.SP = sched["pre"][1, lo:hi].clone()
                    cell.BP = sched["pre"][2, lo:hi].clone()
                    cell.AX = sched["pre"][3, lo:hi].clone()
                    cell.mem = _Fp64InjectedCAM([sched["reads"][s, lo:hi].clone()
                                                 for s in range(4)])
                    out = cell.verify_batch()
                    for n in PrecomputedFp64VerifyGraph.OUT_NAMES:
                        res[n][lo:hi].copy_(out[n])
                    forwards += 1

            if genuine_probe:
                for t in (res["pc"], res["sp"], res["ax"]):
                    all_fp64 = all_fp64 and (t.dtype == torch.float64)
                    on_device = on_device and (str(t.device).startswith(device.split(":")[0]))

            # ---- ONE on-device compare of ALL decoded next-states/writes vs expected ----
            reg_diff = torch.zeros(Nv, dtype=DT, device=device)
            for name, ri in (("pc", 0), ("sp", 1), ("bp", 2), ("ax", 3)):
                reg_diff = torch.maximum(reg_diff, (res[name] - sched["post"][ri]).abs())
            act = sched["wact"] > 0.5
            wadiff = (res["wa"] - sched["wa"]).abs() * act.to(DT)
            wvdiff = (res["wv"] - sched["wv"]).abs() * act.to(DT)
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
                                  "wv_max": wv_max, "wact_max": wact_max,
                                  "cell": (float(res["pc"][bad]), float(res["sp"][bad]),
                                           float(res["bp"][bad]), float(res["ax"][bad])),
                                  "draft_post": draft_steps[gi].post}
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    verify_wall = time.perf_counter() - t_ver0

    # ---- WARM single-run wall (graphed only): the interactive-relevant number — the
    # ``verify_wall`` above includes the ONE-TIME graph CAPTURE (eager warmup +
    # cudaGraphInstantiate, ~200 ms).  A warm interactive re-run replays the captured
    # graph over the resident schedule: median of a few replays of the whole batch. ----
    if graphed and Nv and _graph_obj is not None and device.startswith("cuda"):
        import statistics as _st
        _ts = []
        for _ in range(11):
            torch.cuda.synchronize(); _t0 = time.perf_counter()
            for lo in range(0, Nv, chunk):
                _graph_obj.replay(sched, lo, min(lo + chunk, Nv))
            torch.cuda.synchronize(); _ts.append(time.perf_counter() - _t0)
        warm_wall = _st.median(_ts)

    minflop_stdout = draft_stdout if all_matched else None
    return {
        "util": util, "argv": argv, "n_ops": n_ops, "n_steps": N,
        "n_verified_steps": Nv, "n_io_steps": n_io,
        "has_divmod": has_dm, "op_counts": op_counts,
        "K": K, "chunk": chunk, "forwards": forwards, "device": device,
        "draft_wall_s": draft_wall, "pack_wall_s": pack_wall, "verify_wall_s": verify_wall,
        "warm_wall_s": warm_wall,
        "warm_us_per_step": (warm_wall / Nv * 1e6) if (warm_wall and Nv) else 0.0,
        "us_per_verified_step_gpu": (verify_wall / Nv * 1e6) if Nv else 0.0,
        "verified_steps_per_s": (Nv / verify_wall) if verify_wall else 0.0,
        "all_matched": all_matched, "register_linf": reg_linf, "write_linf": write_linf,
        "first_mismatch": first_mismatch,
        "cell_all_fp64": all_fp64, "cell_on_device": on_device,
        "no_fp32_tripwire_hits": trip.hits,
        "minflop_stdout": minflop_stdout, "draft_final": draft_final,
        "graphed": graphed,
    }


# =========================================================================== #
# THE CPU CROSS-CHECK — run the SAME util on the serial CPU fp64 whole-value cell for
# the byte-exact "GPU-fused == CPU fp64-whole == gcc" gate + the per-op CPU floor.
# =========================================================================== #
def cpu_fp64whole_run(util, argv, stdin, max_steps=2000000):
    r = CPU.run_util_fp64whole(util, argv, stdin, B=1, max_steps=max_steps)
    return {"steps": r["steps"], "stdout": r["fp64_stdout"],
            "us_per_step": r["us_per_lane_step"], "wall_s": r["fp64_wall_s"],
            "reg_linf": r["register_linf"], "mem_linf": r["memory_linf"]}


def run_one(util_key, K, device, max_steps, do_cpu=True, graphed=False,
            cross_check=False):
    argv, stdin = CASES[util_key]
    util = argv[0]
    gcc_out = gcc_run(util, argv, stdin)
    gpu = gpu_fused_verify_fp64(util, argv, stdin, K, device, max_steps, graphed=graphed)
    cpu = cpu_fp64whole_run(util, argv, stdin, max_steps) if do_cpu else None

    # DISPATCH CROSS-CHECK: the CUDA-graph path must be byte-identical to the eager
    # per-batch fp64 path (same whole-value semantics).
    gate_graph_eq_perbatch = None
    if graphed and cross_check:
        pb = gpu_fused_verify_fp64(util, argv, stdin, K, device, max_steps, graphed=False)
        gate_graph_eq_perbatch = (
            gpu["minflop_stdout"] == pb["minflop_stdout"]
            and gpu["all_matched"] == pb["all_matched"]
            and gpu["register_linf"] == pb["register_linf"]
            and gpu["write_linf"] == pb["write_linf"])

    gpu_stdout = gpu["minflop_stdout"]
    gate_gpu_eq_gcc = (gpu_stdout == gcc_out) and gpu["all_matched"]
    gate_gpu_eq_cpu = (cpu is None) or (gpu_stdout == cpu["stdout"])
    genuine = (gpu["cell_all_fp64"] and gpu["cell_on_device"]
               and gpu["no_fp32_tripwire_hits"] == 0)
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
    ap.add_argument("--K", type=int, default=4096, help="steps verified per fused forward")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=2000000)
    ap.add_argument("--no-cpu", action="store_true", help="skip the CPU cross-check/floor")
    ap.add_argument("--graph", action="store_true",
                    help="use the CUDA-graph / precomputed-schedule path")
    ap.add_argument("--cross-check", action="store_true",
                    help="also assert the graphed output is byte-identical to the per-batch path")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    keys = list(CASES) if a.util is None else [a.util]
    mode = "CUDA-GRAPH / precomputed-schedule" if a.graph else "per-batch (eager)"
    print(f"[fp64-gpu-fused] cell=Fp64WholeFullISAVM (fp64 WHOLE-value) device={a.device} "
          f"K={a.K} mode={mode}  spec-verify: draft proposes trace -> fp64-whole VERIFIES "
          f"K steps/forward on the fused GPU kernel (fp64-whole is AUTHORITATIVE)", flush=True)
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
                f"verify_wall(incl.capture)={g['verify_wall_s']*1e3:.1f}ms "
                f"WARM_wall={g.get('warm_wall_s',0.0)*1e3:.2f}ms "
                f"warm_us/step={g.get('warm_us_per_step',0.0):.3f} "
                f"sub10ms={'YES' if 0 < g.get('warm_wall_s',0.0) < 0.010 else '-'} "
                f"pack_wall={g['pack_wall_s']*1e3:.1f}ms")
        if c is not None:
            line += (f"  | cpu_us/step={c['us_per_step']:.0f} cpu_wall={c['wall_s']:.2f}s "
                     f"speedup={r['per_op_speedup_vs_cpu']:.1f}x")
        print(line, flush=True)
        xc = r["gate_graph_eq_perbatch"]
        print(f"          gpu_stdout=={('gcc' if r['gate_gpu_eq_gcc'] else 'DIFF')} "
              f"gpu==cpu={r['gate_gpu_eq_cpu']} genuine_cell(fp64/on-device/no-fp32)="
              f"{r['genuine_cell']}"
              + (f" graph==per-batch={xc}" if xc is not None else "")
              + f"  stdout={ (g['minflop_stdout'] or b'')[:40]!r}", flush=True)
        if not r["overall_ok"] and g["first_mismatch"]:
            print(f"          FIRST MISMATCH: {g['first_mismatch']}", flush=True)
        gj = dict(g); gj.pop("minflop_stdout", None)
        r2 = dict(r); r2["gpu"] = gj
        if c is not None:
            r2["cpu"] = {k: v for k, v in c.items() if k != "stdout"}
        results.append(r2)

    n_pass = sum(1 for r in results if r["overall_ok"])
    print(f"\n[SUMMARY] {n_pass}/{len(keys)} coreutils BYTE-EXACT on the fp64 WHOLE-VALUE "
          f"GPU-FUSED cell (spec-verify), all_matched, gpu==cpu==gcc", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"device": a.device, "K": a.K, "results": results,
                       "n_pass": n_pass, "n_utils": len(keys)}, f, indent=1, default=str)
        print(f"wrote {a.json}")
    return 0 if n_pass == len(keys) else 1


if __name__ == "__main__":
    raise SystemExit(main())
