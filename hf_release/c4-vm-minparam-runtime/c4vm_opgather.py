#!/usr/bin/env python3
r"""c4vm_opgather.py — the OP-HOMOGENEOUS GATHER fast path for the min-param
CleverVM (``clever_vm_runtime.CleverVM``).

This is the self-contained, Doom-fixture-free extraction of the op-gather step
(the branch ``doom-minflop-opgather`` / ``_agent_minflop_opgather_step.py``). It
is the runtime dispatch that makes the batched (spec-decode / whole-frame-batch)
verify fast, and it is BYTE-EXACT to the dense ``CleverVM.step``.

THE FAST PATH (opcode-MoE runtime dispatch, WEIGHT-AGNOSTIC)
===========================================================
The dense ``CleverVM._step_candidates`` materializes EVERY opcode's candidate
next-state every step (``NUM_OPS`` register/write channels) then one-hot-commits
the ONE live candidate — the other candidates are dead work. The op-gather step
routes instead like a block-sparse MoE:

  1. FETCH + one-hot DECODE (cheap, per lane).
  2. STABLE-SORT the B lanes by their live opcode -> contiguous homogeneous
     groups; a bincount gives the per-op segment slices.
  3. For each PRESENT opcode, run ONLY that op's datapath ONCE on its lane-slice
     (a homogeneous sub-batch). ADD only adds, LI only reads. An ABSENT op's
     datapath NEVER runs (block-skip) — the expensive-but-rare ops fire only on
     the lanes running them, not on every lane every step.
  4. SCATTER the per-group results back to lane order + commit (identical
     alive/halt/memory-write commit as the dense step).

This is a RUNTIME dispatch (a scatter/gather + per-op branch) — NO weight change.
The (neural) semantics the min-param VM bakes are untouched; the routing is the
same host-side stable-sort-by-opcode the Doom megablock uses. So it stays valid
on the normal weights: WEIGHT-AGNOSTIC.

BYTE-EXACT: ``verify_opgather_vs_dense`` runs the op-gather step and the dense
``CleverVM.step`` in whole-step lockstep over a randomized state (fp64 32-bit
substrate) and asserts register + memory L-inf = 0. The dense step is itself
verified byte-exact vs the ``./c4`` semantic oracle (``ref_state_trace`` in
``clever_vm_runtime``), so op-gather == dense == ./c4.

Usage
-----
    import clever_vm_runtime as CVR
    from c4vm_opgather import attach_opgather, verify_opgather_vs_dense

    vm = CVR.CleverVM(code, B=4096, device="cuda:0")
    attach_opgather(vm)          # vm.step now dispatches via op-gather
    while not bool(vm.halted.all()):
        vm.step()                # byte-identical trace to the dense step

    verify_opgather_vs_dense()   # L-inf = 0 self-check (register + memory)
"""
from __future__ import annotations

import os
import sys
import types
from typing import List, Tuple

import torch

# make ``clever_vm_runtime`` importable whether this repo dir is on sys.path or
# run in-place next to it.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import clever_vm_runtime as CVR  # noqa: E402
from c4_min import isa as _isa  # noqa: E402

NOPS = CVR.NUM_OPS

# The ONLY opcodes that write memory (wact=1). Every other op leaves the write
# band at its pre-zeroed default, so the dispatch loop skips the 3 write-channel
# copies for the non-store ops (launch reduction, byte-neutral).
_STORE_OPS = frozenset({_isa.PSH, _isa.SI, _isa.SC, _isa.JSR, _isa.ENT})


# --------------------------------------------------------------------------- #
# THE PER-OP HOMOGENEOUS DATAPATH. Given the op id and a lane-slice's state
# (PC/SP/BP/AX + the shared memory reads), produce that ONE op's next-state
# 7-tuple (pc, sp, bp, ax, waddr, wval, wact). Byte-identical algebra to the
# matching branch of ``CleverVM._step_candidates`` — but computed ONLY for lanes
# running this op.
# --------------------------------------------------------------------------- #
def _op_datapath(op, PC, SP, BP, AX, imm, stk, li, lbp, lpc, m, dtype, dev):
    n = PC.shape[0]
    z = torch.zeros(n, dtype=dtype, device=dev)
    one = torch.ones(n, dtype=dtype, device=dev)
    fp_mask = CVR.fp_mask
    pc1 = PC + 1.0
    MASK8 = 0xFF
    # defaults (unchanged / sequential, no write)
    pc, sp, bp, ax = pc1, SP, BP, AX
    wa, wv, wact = z, z, z
    if op == _isa.IMM:
        ax = fp_mask(imm, m)
    elif op == _isa.LEA:
        ax = fp_mask(BP + 4.0 * imm, m)
    elif op == _isa.PSH:
        sp = SP - 4.0; wa = SP - 4.0; wv = fp_mask(AX, m); wact = one
    elif op == _isa.LI:
        ax = fp_mask(li, MASK8)
    elif op == _isa.LC:
        b = fp_mask(li, MASK8)
        s = torch.where(b >= 128.0, b - 256.0, b)
        ax = fp_mask(s, m)
    elif op in (_isa.SI, _isa.SC):
        sp = SP + 4.0; wa = stk; wv = fp_mask(AX, MASK8); wact = one
    elif op == _isa.ADD:
        sp = SP + 4.0; ax = fp_mask(stk + AX, m)
    elif op == _isa.SUB:
        sp = SP + 4.0; ax = fp_mask(stk - AX, m)
    elif op in (_isa.EQ, _isa.NE, _isa.LT, _isa.GT, _isa.LE, _isa.GE):
        sp = SP + 4.0
        v = stk
        r = {_isa.EQ: v == AX, _isa.NE: v != AX, _isa.LT: v < AX,
             _isa.GT: v > AX, _isa.LE: v <= AX, _isa.GE: v >= AX}[op]
        ax = r.to(dtype)
    elif op == _isa.JMP:
        pc = imm
    elif op == _isa.BZ:
        pc = torch.where(AX == 0.0, imm, pc1)
    elif op == _isa.BNZ:
        pc = torch.where(AX != 0.0, imm, pc1)
    elif op == _isa.JSR:
        sp = SP - 4.0; pc = imm; wa = SP - 4.0
        wv = fp_mask(PC + 1.0, MASK8); wact = one
    elif op == _isa.ENT:
        ent_sp = SP - 4.0
        bp = ent_sp; sp = ent_sp - 4.0 * imm
        wa = SP - 4.0; wv = fp_mask(BP, 0xFFFFFFFF); wact = one
    elif op == CVR.ADJ:
        sp = SP + 4.0 * imm
    elif op == _isa.LEV:
        bp = lbp; pc = lpc; sp = BP + 8.0
    # NOP / HALT / PRTF / anything else -> defaults (pc+1, no write)
    return pc, sp, bp, ax, wa, wv, wact


def opgather_step(self):
    """WHOLE VM step via op-homogeneous gather: stable-sort lanes by opcode ->
    run each present op's datapath ONCE on its homogeneous sub-batch -> scatter.
    Byte-identical result to ``CleverVM.step``, but NO dead-op materialization."""
    op_f, imm_f, in_range = self.code.fetch(self.PC)
    m, dt, dev, B = self.mask, self.dtype, self.device, self.B
    # the shared memory reads (one CAM read each; op picks what it needs) — done
    # once for all lanes, exactly as the dense datapath (read is op-agnostic).
    stk = self.mem.read(self.SP)
    li = self.mem.read(self.AX)
    lbp = self.mem.read(self.BP)
    lpc = self.mem.read(self.BP + 4.0)

    op_i = op_f.round().to(torch.int64)
    # STABLE-SORT lanes by opcode -> contiguous homogeneous groups.
    order = torch.argsort(op_i, stable=True)
    counts = torch.bincount(op_i, minlength=NOPS)      # lanes per opcode (device)
    counts_cpu = counts.to("cpu").tolist()             # ONE d2h for the segment bounds

    # gather the per-lane state into sorted order once (contiguous slices per op)
    PCs = self.PC[order]; SPs = self.SP[order]; BPs = self.BP[order]; AXs = self.AX[order]
    imm_s = imm_f[order]
    stk_s = stk[order]; li_s = li[order]; lbp_s = lbp[order]; lpc_s = lpc[order]

    out_pc = torch.empty(B, dtype=dt, device=dev)
    out_sp = torch.empty(B, dtype=dt, device=dev)
    out_bp = torch.empty(B, dtype=dt, device=dev)
    out_ax = torch.empty(B, dtype=dt, device=dev)
    # write channels default to "no write" -> zero once (vectorized) so the
    # non-store ops in the dispatch loop don't each re-launch 3 zero-writes.
    out_wa = torch.zeros(B, dtype=dt, device=dev)
    out_wv = torch.zeros(B, dtype=dt, device=dev)
    out_wact = torch.zeros(B, dtype=dt, device=dev)

    start = 0
    for op in range(NOPS):
        c = counts_cpu[op]
        if c == 0:
            continue                                   # BLOCK-SKIP absent ops
        s, e = start, start + c
        start = e
        pc, sp, bp, ax, wa, wv, wact = _op_datapath(
            op, PCs[s:e], SPs[s:e], BPs[s:e], AXs[s:e], imm_s[s:e],
            stk_s[s:e], li_s[s:e], lbp_s[s:e], lpc_s[s:e], m, dt, dev)
        out_pc[s:e] = pc; out_sp[s:e] = sp; out_bp[s:e] = bp; out_ax[s:e] = ax
        if op in _STORE_OPS:                           # only stores touch the write band
            out_wa[s:e] = wa; out_wv[s:e] = wv; out_wact[s:e] = wact

    # scatter back to lane order (inverse permutation)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(B, device=dev)
    pc_c = out_pc[inv]; sp_c = out_sp[inv]; bp_c = out_bp[inv]; ax_c = out_ax[inv]
    waddr = out_wa[inv]; wval = out_wv[inv]; wact = out_wact[inv]

    is_halt = (op_i == _isa.HALT)
    alive = (~self.halted) & (in_range > 0.5)
    af = alive.to(dt)
    self.PC = torch.where(alive, pc_c, self.PC)
    self.SP = torch.where(alive, sp_c, self.SP)
    self.BP = torch.where(alive, bp_c, self.BP)
    self.AX = torch.where(alive, ax_c, self.AX)
    self.mem.write(waddr, wval, wact * af)
    self.halted = self.halted | (is_halt & (~self.halted)) | (in_range <= 0.5)


def attach_opgather(vm: "CVR.CleverVM") -> "CVR.CleverVM":
    """Bind the op-gather fast path as ``vm.step`` (in place). Returns ``vm``."""
    vm.step = types.MethodType(opgather_step, vm)
    return vm


# --------------------------------------------------------------------------- #
# BYTE-EXACT SELF-CHECK: op-gather step vs the DENSE CleverVM.step (the
# reference NUM_OPS-candidate materialization), whole-step lockstep, on a
# randomized state, fp64 32-bit-exact. Register + memory L-inf must be 0.
# --------------------------------------------------------------------------- #
def _random_program(code_n: int, seed: int = 0) -> List["_isa.Instr"]:
    """A random valid program over the dispatched opcode slice (branch targets
    kept in range). Only used to exercise every op in the lockstep check."""
    g = torch.Generator().manual_seed(seed)
    slice_ops = [_isa.IMM, _isa.LEA, _isa.PSH, _isa.LI, _isa.LC, _isa.SI, _isa.SC,
                 _isa.ADD, _isa.SUB, _isa.EQ, _isa.NE, _isa.LT, _isa.GT, _isa.LE,
                 _isa.GE, _isa.JMP, _isa.BZ, _isa.BNZ, _isa.JSR, _isa.ENT, CVR.ADJ,
                 _isa.LEV, _isa.NOP]
    ops = torch.randint(0, len(slice_ops), (code_n,), generator=g).tolist()
    imms = torch.randint(0, 200, (code_n,), generator=g).tolist()
    out = []
    for i in range(code_n):
        op = slice_ops[ops[i]]
        imm = imms[i]
        if op in (_isa.JMP, _isa.BZ, _isa.BNZ, _isa.JSR):
            imm = imm % code_n                        # keep branch targets in range
        out.append(_isa.Instr(int(op), int(imm) & 0xFFFFFFFF))
    return out


def verify_opgather_vs_dense(device: str = "cpu", B: int = 4096,
                             code_n: int = 64, steps: int = 300,
                             seed: int = 0) -> dict:
    """Run the op-gather step and the dense ``CleverVM.step`` in lockstep over a
    randomized register/memory state; assert register + memory L-inf = 0."""
    DT = torch.float64                                 # 32-bit-exact substrate
    code = _random_program(code_n, seed=seed)
    vm_ref = CVR.CleverVM(code, B=B, device=device, mask=0xFFFFFFFF, dtype=DT)
    vm_gat = CVR.CleverVM(code, B=B, device=device, mask=0xFFFFFFFF, dtype=DT)

    # seed a shared randomized register + memory state so all opcodes exercise
    # real (not just-zero) operands.
    torch.manual_seed(seed)
    dev = vm_ref.device
    base = float(CVR.SP_INIT)
    W = 256
    vm_ref.PC = (torch.randint(0, code_n, (B,), device=dev)).to(DT)
    vm_ref.SP = base - 4.0 * torch.randint(0, W, (B,), device=dev).to(DT)
    vm_ref.BP = vm_ref.SP.clone()
    vm_ref.AX = torch.randint(0, 256, (B,), device=dev).to(DT)
    for _ in range(W):
        st = base - 4.0 * torch.randint(0, W, (B,), device=dev).to(DT)
        hp = torch.randint(0, 64000, (B,), device=dev).to(DT)
        ad = torch.where(torch.rand(B, device=dev) < 0.5, st, hp)
        vm_ref.mem.write(ad, torch.randint(0, 256, (B,), device=dev).to(DT),
                         torch.ones(B, device=dev, dtype=DT))
    # mirror the state into the op-gather VM
    for r in ("PC", "SP", "BP", "AX"):
        setattr(vm_gat, r, getattr(vm_ref, r).clone())
    for aa, vv, ac in zip(vm_ref.mem.addrs, vm_ref.mem.vals, vm_ref.mem.active):
        vm_gat.mem.write(aa, vv, ac)
    attach_opgather(vm_gat)

    def bound(vm):                                     # keep the write-log bounded
        if len(vm.mem.addrs) > W:
            vm.mem.addrs = vm.mem.addrs[-W:]
            vm.mem.vals = vm.mem.vals[-W:]
            vm.mem.active = vm.mem.active[-W:]

    ops_seen = set()
    reg_linf = 0.0
    for _ in range(steps):
        of, _, _ = vm_ref.code.fetch(vm_ref.PC)
        for o in of.round().to(torch.int64).unique().tolist():
            ops_seen.add(o)
        vm_ref.step(); bound(vm_ref); vm_ref.PC = vm_ref.PC % vm_ref.code.n; vm_ref.halted[:] = False
        vm_gat.step(); bound(vm_gat); vm_gat.PC = vm_gat.PC % vm_gat.code.n; vm_gat.halted[:] = False
        for r in ("PC", "SP", "BP", "AX"):
            reg_linf = max(reg_linf, float((getattr(vm_ref, r) - getattr(vm_gat, r)).abs().max()))

    # memory equivalence: read every address the reference log holds, compare.
    mem_linf = 0.0
    if vm_ref.mem.addrs:
        q = torch.cat(vm_ref.mem.addrs[-64:]).unique()[:2048]
        for qi in q.split(512):
            pad = qi.repeat((B // qi.numel()) + 1)[:B]
            rr = vm_ref.mem.read(pad); rg = vm_gat.mem.read(pad)
            mem_linf = max(mem_linf, float((rr - rg).abs().max()))

    ok = (reg_linf == 0.0) and (mem_linf == 0.0)
    return {"device": device, "batch": B, "code_n": code_n, "steps": steps,
            "register_linf": reg_linf, "memory_linf": mem_linf,
            "n_opcodes_exercised": len(ops_seen), "byte_exact": ok}


if __name__ == "__main__":
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    res = verify_opgather_vs_dense(device=dev)
    print("op-gather fast path vs dense CleverVM.step (lockstep, fp64 32-bit substrate):")
    print(f"  device={res['device']} batch={res['batch']} steps={res['steps']} "
          f"opcodes_exercised={res['n_opcodes_exercised']}")
    print(f"  register L-inf = {res['register_linf']}  memory L-inf = {res['memory_linf']}  "
          f"-> {'BYTE-EXACT (L-inf=0)' if res['byte_exact'] else 'FAIL'}")
    raise SystemExit(0 if res["byte_exact"] else 1)
