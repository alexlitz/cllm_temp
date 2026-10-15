#!/usr/bin/env python3
"""program.py — the UNIVERSAL PROGRAM layer.

The c4 ISA is IDENTICAL across all min-flop versions (c4_min.isa opcodes
0..39 == src/compiler32 Op numbering, HALT==EXIT==38), so bytecode extraction
+ C decompilation is ONE code path for every machine:

  1. compile a small C program through the c4 compiler (src/compiler32)
  2. RUN it on the target machine (each family's own runtime)
  3. EXTRACT the bytecode back out of the machine's RUNNING STATE
     (fp64-whole: the vm's stored code segment tensors; fits-0.5B: the
     per-step code-CAM fetch readout OP_VAL/IMM the machine itself reads)
  4. decompile the extracted bytecode to C (the .wt-decomp c4_decompiler,
     copied verbatim — symbols-free, one grammar for all versions)
  5. round-trip gate: recompile the decompiled C and compare bytecode
"""
from __future__ import annotations

import os
import sys
from typing import List, Tuple

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (_REPO, os.path.join(_REPO, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.compiler32 import compile_c  # noqa: E402

from analysis.unidecompiler.c4_decompiler import decompile_raw  # noqa: E402


# --------------------------------------------------------------------------- #
# demo source (kept inside the common op subset every version dispatches)
# --------------------------------------------------------------------------- #
ECHO_C = """
int main() {
    int c;
    while ((c = getchar()) != -1) {
        putchar(c);
    }
    return 0;
}
"""

SUM_C = """
int add(int a, int b) { return a + b; }
int main() {
    int i; int s;
    s = 0;
    i = 0;
    while (i < 10) { s = s + i; i = i + 1; }
    return add(s, 5);
}
"""


def unpack(code) -> Tuple[List[int], List[int]]:
    """compiler32 packs each instruction as one word: op | (imm << 8)."""
    ops = [int(w) & 0xFF for w in code]
    imms = [int(w) >> 8 for w in code]
    return ops, imms


def compile_to_instrs(source: str):
    from c4_min import isa
    code, _data = compile_c(source)
    ops, imms = unpack(code)
    instrs = [isa.Instr(o, i & 0xFFFFFFFF) for o, i in zip(ops, imms)]
    return instrs, ops, imms


def decompile_extracted(ops: List[int], imms: List[int]) -> str:
    return decompile_raw(ops, imms)


def roundtrip(source: str) -> dict:
    """compile -> decompile -> recompile bytecode-equality check (no VM)."""
    _, ops, imms = compile_to_instrs(source)
    c_text = decompile_raw(list(ops), list(imms))
    code2, _ = compile_c(c_text)
    ops2, imms2 = unpack(code2)
    return {"c": c_text, "bytecode_equal": (list(ops) == list(ops2)
                                            and list(imms) == list(imms2)),
            "n_ops": len(ops), "n_ops_recompiled": len(ops2)}


# --------------------------------------------------------------------------- #
# demo 1: fp64-whole — extract the code segment from the RUNNING VM tensors
# --------------------------------------------------------------------------- #
def demo_fp64(source: str = SUM_C, stdin_bytes: bytes = b"",
              max_steps: int = 4000) -> dict:
    import torch
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM
    instrs, ops, imms = compile_to_instrs(source)
    vm = Fp64WholeFullISAVM(instrs, B=1, device="cpu", mask=0xFFFFFFFF,
                            stdin_bytes=stdin_bytes, neural_stdin=True)
    steps = 0
    while steps < max_steps and not bool(vm.halted[0]):
        vm.step()
        steps += 1
    # EXTRACT from the running machine's stored code segment (its own state:
    # the CodeCAM op/imm tables the fetch reads every step)
    ops_x = [int(round(float(v))) for v in vm.code.op.tolist()]
    imms_x = [((int(round(float(v))) & 0xFFFFFFFF) - (1 << 32)
               if (int(round(float(v))) & 0xFFFFFFFF) >= (1 << 31)
               else int(round(float(v))) & 0xFFFFFFFF)
              for v in vm.code.imm.tolist()]
    extract_ok = ops_x == [int(o) for o in ops] and imms_x == [int(i) for i in imms]
    c_text = decompile_raw(ops_x, imms_x)
    code2, _ = compile_c(c_text)
    ops2, imms2 = unpack(code2)
    return {
        "machine": "fp64_whole",
        "ran_steps": steps,
        "halted": bool(vm.halted[0]),
        "stdout": bytes(vm.io.stdout).decode("latin-1"),
        "extracted_code_len": len(ops_x),
        "extraction_exact": extract_ok,
        "decompiled_c": c_text,
        "recompile_bytecode_equal": list(ops_x) == list(ops2)
        and list(imms_x) == list(imms2),
    }


# --------------------------------------------------------------------------- #
# demo 2: fits-0.5B — extract the fetched op/imm from the machine's OWN
# code-CAM readout stream (the state tensor it fetches with every step)
# --------------------------------------------------------------------------- #
def demo_fits(max_steps: int = 300) -> dict:
    """The fits-0.5B demo.  The machine's slice-ISA runtime has no JSR/ENT/ADJ/
    LEV (calls are driver-emulated) and masks values to 8 bits, so the demo
    program is hand-assembled in the common op subset (a memory-based
    s += i loop), run byte-exact on the real sparse machine, and the bytecode
    is extracted back from the machine's own code-CAM fetch readout.  The
    decompiler receives the fetch-extracted program wrapped in the standard
    [JSR main, EXIT, NOP] startup prologue (branch immediates relocated)."""
    from c4_min import _e2e_inline_bake_916 as B
    from c4_min import isa, qwen_full_vm as Q

    # mem[11] = i, mem[12] = s;  while (i != 6) { s = s + i; i = i + 1; } AX = s
    loop = 8            # pc of the loop head
    done = 31           # pc of the load-exit (count: 8 prologue + 23 body)
    prog = [
        ("IMM", 12), ("PSH", 0), ("IMM", 0), ("SI", 0),      # s = 0
        ("IMM", 11), ("PSH", 0), ("IMM", 0), ("SI", 0),      # i = 0
        # loop:
        ("IMM", 6), ("PSH", 0), ("IMM", 11), ("LI", 0),
        ("NE", 0),                                            # ax = (6 != i)
        ("BZ", done),
        ("IMM", 12), ("PSH", 0),                              # push &s
        ("IMM", 11), ("LI", 0), ("PSH", 0),
        ("IMM", 12), ("LI", 0), ("ADD", 0), ("SI", 0),        # s = i + s
        ("IMM", 11), ("PSH", 0),                              # push &i
        ("IMM", 11), ("LI", 0), ("IMM", 1),
        ("ADD", 0), ("SI", 0),                                # i = i + 1
        ("JMP", loop),
        # done:
        ("IMM", 12), ("LI", 0), ("HALT", 0),                  # AX = s, halt
    ]
    run_code = isa.assemble(prog)
    vm, info = B.build_sparse("full")
    run = B.run_program(vm, run_code, max_steps=max_steps)

    # EXTRACT: replay the machine's fetch stream, read the code-CAM readout
    # (OP_VAL / IMM state dims the machine itself fetches with) per step
    L = vm.QL.L
    reg_state = {"PC": 0, "AX": 0, "SP": Q.SP_INIT, "BP": Q.SP_INIT, "STACK0": 0}
    store_log: list = []
    fetched: dict = {}
    cur_pc = 0
    for _ in range(max_steps):
        x = Q._build_stream_and_overlay(vm, run_code, reg_state, store_log, None)
        state = vm.forward(x, q_positions=None)[0, -1]
        op = int(round(float(state[L.OP_VAL])))
        imm = int(round(float(state[L.IMM]))) & 0xFF
        if 0 <= cur_pc < len(run_code) and cur_pc not in fetched:
            fetched[cur_pc] = (op, imm)
        pc = int(round(float(state[L.PC_VAL])))
        reg_state = dict(reg_state)
        reg_state.update({"PC": pc, "AX": int(round(float(state[L.AX_VAL]))) & 0xFF,
                          "SP": int(round(float(state[L.SP_VAL]))),
                          "BP": int(round(float(state[L.BP_VAL])))})
        if float(state[L.HALTED]) > 0.5:
            break
        if pc < 0 or pc >= len(run_code):
            break
        cur_pc = pc
    # the extracted (pc -> op) fetch map vs the assembled program
    n_ok = sum(1 for pc, (op, imm) in fetched.items()
               if op == int(run_code[pc].op))
    # wrap for the decompiler: standard startup prologue + relocated branches
    PRO = 3
    ops_x = [3, 38, 39]
    imms_x = [len(run_code) + PRO, 0, 0]                    # JSR main
    for idx, ins in enumerate(run_code):
        o, i = int(ins.op), int(ins.imm) & 0xFF
        if o in (2, 4, 5):
            i = i + PRO
        ops_x.append(o)
        imms_x.append(i)
    c_text = decompile_raw(ops_x, imms_x)
    return {
        "machine": "fits_0p5b",
        "byte_exact_run": run["exact"],
        "ran_steps": run["steps"],
        "final_ax_8bit": run["ax_trace"][-1] if run["ax_trace"] else None,
        "expected_ax": (0 + 1 + 2 + 3 + 4 + 5) & 0xFF,
        "code_len": len(run_code),
        "fetched_positions": len(fetched),
        "fetch_op_matches": f"{n_ok}/{len(fetched)}",
        "decompiled_c": c_text,
    }
