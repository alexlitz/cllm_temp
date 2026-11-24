#!/usr/bin/env python3
"""Fail-closed guard for LOCK-STEP lane batching of the SHIPPED min-param ``step()``.

Defect (docs/PROOF_OPTIMIZATIONS.md O2, queue ``opt-minparam-lockstep-io-cex``): the
shipped ``FullISACleverVM.step`` (fp64, vm_fullisa.py:576) and
``Fp32LimbFullISAVM.step`` (fp32_limb.py:419) decide "is this an I/O step?" from LANE 0
only.  They run lane 0's syscall and broadcast its AX and SP to every lane, and when
lane 0 is not at an I/O op, another lane's OPEN/READ/CLOS/PRTF runs as the datapath's
no-op.  No error is raised.  With B lanes in DIFFERENT states, lock-step batching is
therefore unsound as soon as any live lane fetches an I/O op.

The packages (stored weights and runtime) are not changed.  This harness-layer guard:

  * ``install_io_guard(vm)`` wraps ``vm.step``: when B > 1 and any LIVE lane (not
    halted, PC in range) fetches an I/O op, it raises ``MixedIOBatch`` BEFORE the step
    commits anything.  The batch's state is the last correct one.
  * ``split_lanes(vm, make_vm1)`` moves each lane into its own B=1 machine (registers
    and that lane's memory). The caller finishes the I/O-bearing stretch serially.
    At B=1 the shipped intercept is correct.

An all-lanes-at-I/O batch is also refused, because the intercept would still
broadcast lane 0's result.  The guard does not try to batch I/O.
"""
import types

import torch

IO_OPS = (30, 31, 32, 33)            # OPEN READ CLOS PRTF (asserted against the package isa)


class MixedIOBatch(RuntimeError):
    """A lock-step batch (B > 1) reached a step where a live lane fetches an I/O op."""

    def __init__(self, lanes, ops):
        self.lanes, self.ops = lanes, ops
        super().__init__(f"lock-step batch: live lanes {lanes} fetch I/O ops {ops}; the "
                         "shipped step() would run lane 0's I/O decision for every lane. "
                         "Run these lanes serially (split_lanes).")


def _is_fp32(vm):
    return hasattr(vm, "PChi")


def lane_ops(vm):
    """(op per lane (B,) int64, live per lane (B,) bool), computed exactly as the
    shipped step computes them (same fetch), without committing anything."""
    if _is_fp32(vm):
        op, _ih, _il, in_range = vm._fetch()
    else:
        op, _imm, in_range = vm.code.fetch(vm.PC)
    halted = vm.halted.to(torch.bool) if vm.halted.dtype != torch.bool else vm.halted
    live = (~halted) & (in_range > 0.5)
    return op.round().to(torch.int64), live


def install_io_guard(vm):
    """Wrap ``vm.step`` with the fail-closed I/O check (idempotent)."""
    if getattr(vm, "_io_guard_installed", False):
        return vm
    orig = vm.step

    def guarded_step(self):
        if self.B > 1:
            op, live = lane_ops(self)
            io = live & torch.isin(op, torch.tensor(IO_OPS, device=op.device))
            if bool(io.any()):
                idx = torch.nonzero(io).flatten().tolist()
                raise MixedIOBatch(idx, [int(op[i]) for i in idx])
        return orig()
    vm.step = types.MethodType(guarded_step, vm)
    vm._io_guard_installed = True
    return vm


def split_lanes(vm, make_vm1, lanes=None):
    """One B=1 machine per lane, holding that lane's registers, halt flag and memory.
    ``make_vm1()`` builds a fresh B=1 machine of the same kind and code (with the
    compiler ABI installed)."""
    out = []
    for b in (range(vm.B) if lanes is None else lanes):
        v1 = make_vm1()
        if _is_fp32(vm):
            for r in ("PChi", "PClo", "SPhi", "SPlo", "BPhi", "BPlo", "AXhi", "AXlo"):
                setattr(v1, r, getattr(vm, r)[b:b + 1].clone())
            m, m1 = vm.mem, v1.mem
            m1._srt_key[0] = list(m._srt_key[b])
            m1._srt_vhi[0] = list(m._srt_vhi[b])
            m1._srt_vlo[0] = list(m._srt_vlo[b])
            m1._key_t[0] = None
            m1._key_dirty[0] = True
        else:
            for r in ("PC", "SP", "BP", "AX"):
                setattr(v1, r, getattr(vm, r)[b:b + 1].clone())
            v1.mem._map[0] = dict(vm.mem._map[b])
            v1.mem._dirty[0] = True
        v1.halted = vm.halted[b:b + 1].clone()
        out.append(v1)
    return out
