"""Run C programs on the fp32 half-limb min-flop c4 VM.

    from c4vm_minflop_mixed import run_c
    r = run_c('int main(){ printf("%d\\n", 6*7); return 0; }')
    r.stdout, r.exit_code, r.steps

``run_c`` compiles with the bundled c4 compiler, loads the bytecode into the
fp32-limb min-flop machine, and steps it to HALT.  Every 32-bit value is carried
as two fp32 half-limbs; no value on the datapath exceeds 2**17, so the machine is
fp32-exact end to end (no fp64 anywhere on the datapath — enforced by a tripwire
in the research verify suite).  ``reference_run_c`` runs the same bytecode on a
plain Python c4 interpreter, so the two can be compared.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from . import isa
from . import compiler32 as C
from .abi import (CompilerABINeuralIO, _install_compiler_abi, tag_syscalls, _argv_data,
                  ref_trace_compiler_abi, DATA_BASE, STACK_TOP, _BRANCH_OPS, _MASK32)
from .mixed import MixedFullISAVM as Fp32LimbFullISAVM   # llmvm-mixed: the fp32 limb machine + fp64 islands


@dataclass
class RunResult:
    stdout: bytes
    exit_code: int
    steps: int
    halted: bool


def compile_c(source: str, argv: Optional[Sequence[str]] = None):
    """C source -> (code: [isa.Instr], mem_init: {addr: value}).

    Same steps as the fp64 sibling: compile (stdlib linked on demand), fold each
    syscall's argc into its imm, lay out the data segment and argv, and prepend the
    ``main(argc, argv)`` startup prologue."""
    bytecode, data = C.compile_c(source, link_stdlib=True)
    ops = [int(w) & 0xFF for w in bytecode]
    imms = [int(w) >> 8 for w in bytecode]
    code = tag_syscalls(ops, imms, len(ops))
    mem_init: Dict[int, int] = {DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data or [])}
    argv_bytes = [a.encode() if isinstance(a, str) else a for a in (argv or ["a.out"])]
    argv_mem, argv_arr_ptr, argc = _argv_data(argv_bytes)
    mem_init.update(argv_mem)
    pro = [isa.Instr(int(isa.IMM), argc & _MASK32), isa.Instr(int(isa.PSH), 0),
           isa.Instr(int(isa.IMM), argv_arr_ptr & _MASK32), isa.Instr(int(isa.PSH), 0)]
    reloc = [isa.Instr(i.op, (int(i.imm) + len(pro)) & _MASK32) if i.op in _BRANCH_OPS else i
             for i in code]
    return pro + reloc, mem_init


def _halves(v: int, vm) -> Tuple[torch.Tensor, torch.Tensor]:
    v &= _MASK32
    hi = torch.full((vm.B,), float((v >> 16) & 0xFFFF), dtype=vm.dtype, device=vm.device)
    lo = torch.full((vm.B,), float(v & 0xFFFF), dtype=vm.dtype, device=vm.device)
    return hi, lo


def _join_AX(vm) -> int:
    return (int(vm.AXlo[0].round().item())
            | (int(vm.AXhi[0].round().item()) << 16)) & _MASK32


def _join_SP(vm) -> int:
    return (int(vm.SPlo[0].round().item())
            | (int(vm.SPhi[0].round().item()) << 16)) & _MASK32


def run_c(source: str, stdin: bytes = b"", argv: Optional[Sequence[str]] = None,
          max_steps: int = 2_000_000) -> RunResult:
    """Compile ``source`` and execute it on the fp32-limb min-flop machine (CPU)."""
    code, mem_init = compile_c(source, argv)
    vm = Fp32LimbFullISAVM(code, B=1, device="cpu", mask=_MASK32, files={},
                           stdin_bytes=stdin, mem_init=mem_init, neural_stdin=True)
    _install_compiler_abi(vm)
    vm.PChi, vm.PClo = _halves(0, vm)
    vm.SPhi, vm.SPlo = _halves(STACK_TOP, vm)
    vm.BPhi, vm.BPlo = _halves(STACK_TOP, vm)
    vm.AXhi, vm.AXlo = _halves(0, vm)
    steps = 0
    while steps < max_steps and not bool(vm.halted[0]):
        vm.io._cur_sp = _join_SP(vm)          # the compiler ABI reads args off SP
        vm.step()
        steps += 1
    return RunResult(stdout=bytes(vm.io.stdout),
                     exit_code=_join_AX(vm),
                     steps=steps, halted=bool(vm.halted[0]))


def reference_run_c(source: str, stdin: bytes = b"", argv: Optional[Sequence[str]] = None,
                    max_steps: int = 2_000_000) -> RunResult:
    """Same bytecode on the plain Python c4 interpreter (the correctness oracle)."""
    code, mem_init = compile_c(source, argv)
    regs, _mem, runner = ref_trace_compiler_abi(code, max_steps, stdin, mem_init,
                                                sp_init=STACK_TOP)
    return RunResult(stdout=bytes(runner.stdout), exit_code=regs["ax"] & _MASK32,
                     steps=regs.get("steps", -1), halted=True)


# --------------------------------------------------------------------------- #
# The compiler as the system prompt.  ``system_prompt.c`` is a C-to-c4 compiler
# written in the c4 subset; its bytecode (built once, shipped as
# system_prompt.json) is the machine's system prompt.  Compiling a user program
# means running that bytecode ON THE MACHINE with the source on stdin; it prints
# NCODE, the code words, NDATA, the data bytes.  No host compiler at runtime.
# --------------------------------------------------------------------------- #
import json as _json
import os as _os

_SP_PATH = _os.path.join(_os.path.dirname(__file__), "system_prompt.json")


def build_system_prompt(c_path: str, out_path: str = _SP_PATH) -> None:
    """Compile system_prompt.c with the bundled host compiler (build time only)."""
    bc, data = C.compile_c(open(c_path).read(), link_stdlib=True)
    _json.dump({"code": [int(w) & _MASK32 for w in bc], "data": [int(b) & 0xFF for b in data]},
               open(out_path, "w"))


def _load_words(code_words, data, argv):
    ops = [w & 0xFF for w in code_words]
    # the imm field is a 24-bit signed value (IMM -1 is 0xFFFFFF), as in c4.c
    imms = [((w >> 8) & 0xFFFFFF) - (1 << 24) if (w >> 8) & 0x800000 else (w >> 8) & 0xFFFFFF
            for w in code_words]
    code = tag_syscalls(ops, imms, len(ops))
    mem_init: Dict[int, int] = {DATA_BASE + i: b & 0xFF for i, b in enumerate(data)}
    argv_bytes = [a.encode() if isinstance(a, str) else a for a in (argv or ["a.out"])]
    argv_mem, argv_arr_ptr, argc = _argv_data(argv_bytes)
    mem_init.update(argv_mem)
    pro = [isa.Instr(int(isa.IMM), argc & _MASK32), isa.Instr(int(isa.PSH), 0),
           isa.Instr(int(isa.IMM), argv_arr_ptr & _MASK32), isa.Instr(int(isa.PSH), 0)]
    reloc = [isa.Instr(i.op, (int(i.imm) + len(pro)) & _MASK32) if i.op in _BRANCH_OPS else i
             for i in code]
    return pro + reloc, mem_init


def _execute(code, mem_init, stdin: bytes, engine: str, max_steps: int) -> RunResult:
    if engine == "reference":
        regs, _m, runner = ref_trace_compiler_abi(code, max_steps, stdin, mem_init,
                                                  sp_init=STACK_TOP)
        return RunResult(bytes(runner.stdout), regs["ax"] & _MASK32, regs.get("steps", -1), True)
    vm = Fp32LimbFullISAVM(code, B=1, device="cpu", mask=_MASK32, files={},
                           stdin_bytes=stdin, mem_init=mem_init, neural_stdin=True)
    _install_compiler_abi(vm)
    vm.PChi, vm.PClo = _halves(0, vm)
    vm.SPhi, vm.SPlo = _halves(STACK_TOP, vm)
    vm.BPhi, vm.BPlo = _halves(STACK_TOP, vm)
    vm.AXhi, vm.AXlo = _halves(0, vm)
    steps = 0
    while steps < max_steps and not bool(vm.halted[0]):
        vm.io._cur_sp = _join_SP(vm)
        vm.step()
        steps += 1
    return RunResult(bytes(vm.io.stdout), _join_AX(vm), steps, bool(vm.halted[0]))


_STDLIB = ("malloc", "free", "memset", "memcmp")


def link_stdlib(source: str) -> str:
    """Append the bundled C stdlib source when the program calls one of its functions
    without defining it -- the same text-level linking compiler32 does.  The machine
    then compiles the library along with the program."""
    import re
    need = any(re.search(r"\b%s\s*\(" % n, source) and
               not re.search(r"\b%s\s*\([^;{)]*\)\s*\{" % n, source) for n in _STDLIB)
    if not need:
        return source
    lib = open(_os.path.join(_os.path.dirname(__file__), "stdlib", "memory.c4")).read()
    return source + "\n" + lib


def compile_on_machine(source: str, engine: str = "minflop", max_steps: int = 50_000_000):
    """Run the system-prompt compiler on the machine; return (code_words, data, result)."""
    source = link_stdlib(source)
    sp = _json.load(open(_SP_PATH))
    code, mem_init = _load_words(sp["code"], sp["data"], ["cc"])
    r = _execute(code, mem_init, source.encode() + b"\0", engine, max_steps)
    nums = [int(t) for t in r.stdout.split()]
    ncode = nums[0]
    words = nums[1:1 + ncode]
    ndata = nums[1 + ncode]
    data = nums[2 + ncode:2 + ncode + ndata]
    return words, data, r


def run_program(code_words, data, stdin: bytes = b"", argv=None, engine: str = "minflop",
                max_steps: int = 2_000_000) -> RunResult:
    code, mem_init = _load_words(code_words, data, argv)
    return _execute(code, mem_init, stdin, engine, max_steps)
