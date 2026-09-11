#!/usr/bin/env python3
r"""capture_op_trace.py — capture a REAL byte-exact c4-VM op trace for the
SCRATCHPAD panel of the embodied-loop video.

WHAT THIS IS (honesty)
======================
Runs a memory-using c4 program (default ``rev``) on the byte-exact fp64-whole
MIN-FLOP c4 VM (``examples.clever_fp64_whole_runtime.Fp64WholeFullISAVM`` — the
CANONICAL reference basis; §591 direct-FFN add, §593 bit-explosion bitwise, §653
log-sink DIV) and records, PER STEP, the actual intermediate computation:

    (pc, opcode, AX, SP, BP, top-of-stack)

AX is the ALU accumulator, SP/BP the stack/frame pointers, top-of-stack the value
the VM is about to consume — i.e. the ALU temporaries, the stack pushes, and the
per-op result the fly "scribbles" on the scratchpad.  Every value is the REAL VM
register state at that step (no fabrication).  We GATE stdout byte-exact vs the
reference-oracle run before dumping (``ref_trace_compiler_abi``) so the trace is of
a genuine byte-exact execution.

The DIV step (§653 log-sink divide) is tagged so the animation can dwell on the
divide's operands/quotient — the "per-digit computation" the brief asks for.

Output: a compact .npz (gitignored) consumed by fly_embodied_gameplay.py.

MEASURE-ONLY: analysis/, off every model build path.  Deterministic.
"""
from __future__ import annotations
import argparse
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/connectome/c4cache")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

_MASK32 = (1 << 32) - 1
DT = torch.float64

# the c4 opcode order (PC indexes the instruction stream; op = code[pc].op)
_ORDER = ("LEA IMM JMP JSR BZ BNZ ENT ADJ LEV LI LC SI SC PSH OR XOR AND EQ NE "
          "LT GT LE GE SHL SHR ADD SUB MUL DIV MOD OPEN READ CLOS PRTF MALC "
          "FREE MSET MCMP").split()

# which opcodes are "compute" (ALU / stack) vs control/memory (for colouring)
_ALU = {"ADD", "SUB", "MUL", "DIV", "MOD", "OR", "XOR", "AND", "SHL", "SHR",
        "EQ", "NE", "LT", "GT", "LE", "GE"}
_MEM = {"LI", "LC", "SI", "SC", "LEA", "PSH"}


def _opnames():
    from c4_min import isa
    names = {}
    for nm in _ORDER:
        v = getattr(isa, nm, None)
        if v is not None:
            names[int(v)] = nm
    return names


def _op_at(code, pc):
    if 0 <= pc < len(code):
        e = code[pc]
        if hasattr(e, "op"):
            return int(e.op)
        return int(e[0]) if isinstance(e, (tuple, list)) else int(e)
    return -1


def capture(util="rev", max_steps=4000):
    import examples.coreutils_on_minflop_cpu as CU
    from examples.coreutils_on_minflop_cpu import (compile_util, ref_trace_compiler_abi,
                                                   _build_fp64_whole, STACK_TOP,
                                                   _sp_of_fp64, CompilerABINeuralIO)
    OPNAME = _opnames()
    case = {x[0]: x for x in CU.CASES}[util]
    _, argv, stdin = case
    code, mem_init, n_ops, has_dm, op_counts = compile_util(util, argv=argv)
    print(f"[op-trace] util={util}  {n_ops} ops  divmod={has_dm}  stdin={stdin!r}")

    B = 1
    # canonical byte-exact fp64-whole build (compiler-ABI I/O bridge + stack reloc)
    vm = _build_fp64_whole(code, B, stdin, mem_init)

    def _reg(t):
        return int(t[0].round().item()) & _MASK32

    pcs, ops, axs, sps, bps, tops = [], [], [], [], [], []
    steps = 0
    while steps < max_steps and not bool(vm.halted[0]):
        pc = int(vm.PC[0].round().item())
        op = _op_at(code, pc)
        try:
            top = int(vm.mem.read(vm.SP)[0].round().item()) & _MASK32
        except Exception:
            top = 0
        pcs.append(pc)
        ops.append(op)
        axs.append(_reg(vm.AX))
        sps.append(_reg(vm.SP))
        bps.append(_reg(vm.BP))
        tops.append(top)
        if isinstance(vm.io, CompilerABINeuralIO):
            vm.io._cur_sp = _sp_of_fp64(vm)
        vm.step()
        steps += 1

    vm_stdout = bytes(vm.io.stdout)

    # ---- BYTE-EXACT gate vs the reference oracle (stdout identity) ----
    ref_regs, ref_mem, ref_runner = ref_trace_compiler_abi(
        code, max_steps, stdin, mem_init, sp_init=STACK_TOP)
    ref_stdout = bytes(ref_runner.stdout)
    byte_exact = (vm_stdout == ref_stdout)
    print(f"[op-trace] ran {steps} steps  stdout={vm_stdout!r}  "
          f"byte-exact vs reference oracle: {'PASS' if byte_exact else 'FAIL'}")
    assert byte_exact, "op trace stdout != reference oracle — refusing to dump"

    opname_idx = [OPNAME.get(o, "?") for o in ops]
    kind = np.array([0 if n in _ALU else (1 if n in _MEM else 2)
                     for n in opname_idx], np.int8)  # 0=ALU 1=MEM 2=CTRL
    from collections import Counter
    hist = Counter(opname_idx)
    print(f"[op-trace] op histogram: {dict(hist)}")

    return dict(
        pc=np.array(pcs, np.int64), op=np.array(ops, np.int64),
        ax=np.array(axs, np.int64), sp=np.array(sps, np.int64),
        bp=np.array(bps, np.int64), top=np.array(tops, np.int64),
        opname=np.array(opname_idx, dtype=object), kind=kind,
        util=np.str_(util), steps=np.int64(steps),
        stdout=np.bytes_(vm_stdout), byte_exact=np.bool_(byte_exact),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", default="rev")
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--out", default=os.path.join(_HERE, "_op_trace.npz"))
    args = ap.parse_args()
    data = capture(args.util, args.max_steps)
    np.savez_compressed(args.out, **data)
    print(f"[op-trace] wrote {args.out} ({os.path.getsize(args.out):,} bytes, "
          f"{len(data['pc'])} steps)")


if __name__ == "__main__":
    main()
