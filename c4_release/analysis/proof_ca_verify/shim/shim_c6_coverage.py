#!/usr/bin/env python3
"""Does the Doom verifiers' C6 read-domain check cover every memory read whose value can
reach the committed state of the serial step?  (Target 3, docs/PROOF_CA_VERIFY.md.)

The serial step of the shipped fp64 machine (``Fp64WholeFullISAVM``; for a non-I/O op
``CleverVM.step``) computes EVERY opcode's candidate from SIX memory reads (vm_runtime
CleverVM._step_candidates: mem[SP], mem[AX], mem[BP], mem[BP+4]; vm_fullisa
FullISACleverVM._step_candidates: mem[SP], mem[AX] again) and commits the decoded op's
candidate (``commit_onehot`` = sum_k onehot_k * cand_k).  The verifier (doom_verify.py
verify_round, C6) restricts the PRE-STATE register used as read address only for the
selected op: SP for POP_OPS, AX for LI_OPS, BP and BP+4 for LEV.

This script runs the REAL ``_step_candidates`` of the shipped class once with every
register and every read result a TAINTED tensor (a torch.Tensor subclass whose
__torch_function__ unions the taints of all tensor inputs into every output -- a sound
over-approximation of data dependence for the executed op sequence).  It fails closed
if a tainted value escapes to the host (item/bool/int/float/tolist/numpy: the op
sequence could then depend on it) or if an in-place op writes tainted data into an
untainted tensor.  Result: for every op id, the set of reads its candidate
(nPC, nSP, nBP, nAX, wADDR, wVAL, wACT) depends on.  PROVEN iff for every op the
verifier lets a lane execute (doom_verify.LaneVerifier lane_ok: 0..29, 34..39; the I/O
ops are dispatched separately), each read it depends on is range-checked by C6 for
that op.

Not covered here (stated as assumptions in the doc): unselected candidates enter the
commit multiplied by 0.0, which is exact iff they are finite; every read returns a
value in [0, 2^32) on both sides (lane: an LE word; serial: a shim cell), and the
per-op candidate formulas are finite on 32-bit inputs (per-op proofs, INTERP_DEPLOYED).
"""
from __future__ import annotations

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
C4R = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.abspath(os.path.join(C4R, ".."))
PKG = os.path.join(REPO, "hf_release", "c4-vm-minflop")
DOOM = os.path.join(C4R, "analysis", "speculation_all", "doom")
sys.path.insert(0, PKG)
sys.path.insert(0, DOOM)

ESCAPES = {torch.Tensor.item, torch.Tensor.__bool__, torch.Tensor.__int__,
           torch.Tensor.__float__, torch.Tensor.tolist, torch.Tensor.numpy,
           torch.Tensor.__index__}
ESCAPED, LOST = [], []


class TT(torch.Tensor):
    @staticmethod
    def __new__(cls, x, taint=frozenset()):
        r = torch.Tensor._make_subclass(cls, x)
        r.taint = frozenset(taint)
        return r

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        ts = set()

        def collect(a):
            if isinstance(a, TT):
                ts.update(getattr(a, "taint", ()))
            elif isinstance(a, (list, tuple)):
                for x in a:
                    collect(x)
            elif isinstance(a, dict):
                for x in a.values():
                    collect(x)
        collect(args)
        collect(kwargs)
        if func in ESCAPES and ts:
            ESCAPED.append((getattr(func, "__name__", str(func)), sorted(ts)))
        with torch._C.DisableTorchFunctionSubclass():
            out = func(*args, **kwargs)
        name = getattr(func, "__name__", "")
        if ts and (name.endswith("_") and not name.startswith("__") or name in
                   ("__setitem__", "__iadd__", "__isub__", "__imul__")):
            tgt = args[0] if args else None
            if isinstance(tgt, TT):
                tgt.taint = tgt.taint | frozenset(ts)
            elif isinstance(tgt, torch.Tensor):
                LOST.append((name, sorted(ts)))
        return _wrap(out, ts)


def _wrap(out, ts):
    if isinstance(out, TT):
        out.taint = frozenset(getattr(out, "taint", frozenset())) | frozenset(ts)
        return out
    if isinstance(out, torch.Tensor):
        return TT(out, ts)
    if isinstance(out, (list, tuple)):
        return type(out)(_wrap(o, ts) for o in out)
    return out


def main():
    from c4vm_minflop import isa
    from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM, DT
    from c4vm_minflop.vm_runtime import NUM_OPS
    import doom_verify as DV
    regs = dict(PC=5.0, SP=1000.0, BP=3000.0, AX=2000.0)
    instrs = [isa.Instr(1, 7)] * 16
    vm = Fp64WholeFullISAVM(instrs, B=1, device="cpu", mask=0xFFFFFFFF, files={},
                            stdin_bytes=b"", mem_init=None, neural_stdin=True)
    for r, v in regs.items():
        setattr(vm, r, TT(torch.full((1,), v, dtype=DT), {"reg:" + r}))
    reads = []

    class Mem:
        def read(self, q):
            qv = float(torch.Tensor(q).as_subclass(torch.Tensor)[0])
            tag = {1000.0: "SP", 2000.0: "AX", 3000.0: "BP", 3004.0: "BP+4"}[qv]
            reads.append(tag)
            return TT(torch.full((1,), 77.0, dtype=DT), {"read:" + tag})

        def write(self, *a):
            raise RuntimeError("no write in _step_candidates")
    vm.mem = Mem()
    op_f = TT(torch.full((1,), 1.0, dtype=DT), {"op"})
    imm_f = TT(torch.full((1,), 7.0, dtype=DT), {"imm"})
    cands = vm._step_candidates(op_f, imm_f)
    names = ("nPC", "nSP", "nBP", "nAX", "wADDR", "wVAL", "wACT")
    deps = {}
    for op in range(NUM_OPS):
        s = set()
        for nm, d in zip(names, cands):
            t = d[op]
            s |= {x for x in getattr(t, "taint", ()) if x.startswith("read:")}
        deps[op] = sorted(s)
    lane_ok = set(range(0, 30)) | {34, 35, 36, 37, 38, 39}
    need = {"read:SP": set(DV.POP_OPS), "read:AX": set(DV.LI_OPS),
            "read:BP": {DV.LEV}, "read:BP+4": {DV.LEV}}
    uncovered = [(op, isa.NAMES.get(op, str(op)), r) for op in sorted(lane_ok & set(deps))
                 for r in deps[op] if op not in need[r]]
    overcheck = sorted((r, op) for r, ops in need.items() for op in ops
                       if r not in deps.get(op, []))
    res = dict(reads_in_order=reads, deps={isa.NAMES.get(k, str(k)): v for k, v in deps.items()},
               escaped=ESCAPED, lost=LOST, uncovered=uncovered,
               checked_but_not_read=overcheck,
               c6_sets=dict(POP_OPS=sorted(DV.POP_OPS), LI_OPS=sorted(DV.LI_OPS), LEV=DV.LEV))
    json.dump(res, open(os.path.join(HERE, "results_shim_c6_coverage.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "deps"}, indent=1))
    print("deps:", {k: v for k, v in res["deps"].items() if v})
    if ESCAPED or LOST:
        print("PROOF_RESULT: INCONCLUSIVE tainted value escaped to the host or was lost "
              f"in place: {ESCAPED[:3]} {LOST[:3]}")
        return 1
    if uncovered:
        print(f"PROOF_RESULT: REFUTED read(s) reach a lane-executable op's candidate without "
              f"a C6 range check: {uncovered}")
        return 1
    print("PROOF_RESULT: PROVEN every memory read of the shipped fp64 _step_candidates "
          f"({reads}) reaches only candidates of ops whose C6 check ranges that read's "
          "address (SP: POP_OPS, AX: LI/LC, BP and BP+4: LEV); taint over-approximation, "
          "no host escape")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
