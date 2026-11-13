#!/usr/bin/env python3
r"""coreutils_on_minflop_cpu.py — run the 10 c4-subset coreutils on the GENUINE
MIN-FLOP clever c4-VM cell (``Fp32LimbFullISAVM`` — fp32 half-limb, dim-64,
radix-4096, weight-tied ~42-param cell applied MSB-serial per digit), ENTIRELY ON
CPU, batched (B lanes, vLLM-style throughput), byte-exact vs ``gcc -m32 -std=c90``,
with NO ``putchar``/``getchar`` (opcode 64/65) ANYWHERE.

=== HARD RULE #1 — NO putchar / NO getchar ANYWHERE ===
The 10 coreutil .c sources (``examples/coreutils/*.c``) have had their I/O REWRITTEN
(logic unchanged) so the identifiers ``putchar`` / ``getchar`` never appear — neither
in the sources nor as any wrapper/shim we define.  Instead:
  * ALL output goes through ``printf("%c", c)`` -> the PRTF syscall (op 33), one byte
    exact per call (``%c`` writes ``arg & 0xFF``).
  * ALL input goes through ``read(0, &b, 1)`` -> the READ syscall (op 31), reading
    stdin fd 0 (returns bytes-read; 0 == EOF).
Each source defines its own small ``rdc()`` / ``wrc(c)`` helper over ``read`` / ``printf``
(NOT named putchar/getchar).  ``grep -c -E 'putchar|getchar'`` == 0 for every .c, AND
every compiled program contains ZERO opcode 64 (GETCHAR) and ZERO opcode 65 (PUTCHAR)
— asserted per util here.  The min-flop VM genuinely FETCHES + DECODES + DISPATCHES
PRTF/READ through its one-hot step; the driver performs ONLY the OS effect (append
bytes to ``vm.io.stdout`` / consume ``stdin_bytes``).  There is no ``write`` syscall in
the min-flop ISA (MALC/MSET/MCMP/PRTF/OPEN/READ/CLOS/EXIT) — output is PRTF.

=== HARD RULE #2 — min-flop model, ENTIRELY on CPU ===
Model = ``Fp32LimbFullISAVM`` from ``clever_minflop_fp32_runtime`` (the fp32 half-limb
FullISACleverVM, dim-64, radix-4096, weight-tied ~42-param cell applied MSB-serial per
digit) — the genuine minimal-FLOP transformer cell + CAM memory, NOT a scalar/dense
shortcut.  device="cpu" everywhere, no CUDA.  The B-lane batch is the CPU throughput
lever (amortize the python control/dispatch across B lanes, assert all lanes identical).

=== THE LEAN GATE (avoid the double-VM slowness) ===
We run ONLY the min-flop LIMB runtime (``Fp32LimbFullISAVM``) + a pure-python REFERENCE
trace (``ref_trace_compiler_abi`` below, a compiler-ABI fork of
``ref_state_trace_syscalls``).  We do NOT run the fp64 whole-value ``FullISACleverVM``
per util (that was the prior bottleneck — it is only an fp32-vs-fp64 equivalence check,
not the min-flop-math gate).  A ONE-OFF fp64 equivalence spot-check on the smallest
util is available via ``--fp64-spotcheck``.

=== BYTE-EXACT GATES (both must hold, per util) ===
  (i)  the min-flop LIMB runtime's register_linf==0 AND memory_linf==0 vs the pure
       reference trace (the genuine min-flop cell math is exact — the "transformer's
       math" proof), AND
  (ii) bytes(vm.io.stdout) == ``gcc -m32 -std=c90`` stdout on the same input.
Plus: all_lanes_identical over the B batch, all registers fp32, zero fp64-tripwire hits
(the min-flop cell never leaves fp32).  If (ii) fails we report the first-diff byte as a
FAIL — no papering over.

=== THE COMPILER-ABI I/O BRIDGE (the ONE guarded helper) ===
``compiler32`` uses the classic c4 syscall ABI: PSH every arg (arg0..argN-1, so the
stack TOP is argN-1), execute the syscall opcode, then ``ADJ argc*WORD`` to clean.  The
min-flop VM's ``NeuralIO.dispatch`` uses the hand-authored tool-call ABI (pops a fixed
set).  These are OPPOSITE push orders, so we bridge on the VM's **OS boundary only**
(NOT the neural datapath): ``CompilerABINeuralIO.dispatch`` reads the compiler-pushed
args BY INDEX off the stack (via the VM's own CAM shim), does NOT pop, and returns AX —
the following ``ADJ`` reclaims the args.  The argc for each syscall is folded into its
``imm`` by :func:`tag_syscalls` (from the following ADJ).  The transformer/limb cell
still FETCHES + DECODES + DISPATCHES PRTF/READ (op 33/31); only the arg marshalling at
the outside-world boundary follows the compiler ABI.  The pure reference trace uses the
IDENTICAL compiler-ABI marshalling so the two are directly comparable.

Golden ``174ece66`` / ``e50521f3`` / ``1c04c3fd`` untouched (this is a NEW example file
off every model build path + a guarded I/O bridge subclass).

Run:
    PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_minflop_cpu_cache \
      python examples/coreutils_on_minflop_cpu.py --batch 4
    python examples/coreutils_on_minflop_cpu.py --util seq --batch 4 --json out.json
    python examples/coreutils_on_minflop_cpu.py --util tee --fp64-spotcheck
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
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
from c4_min import nibble_filesys as NFS
import examples.clever_vm_fullisa as FI
from examples.clever_vm_fullisa import (FullISACleverVM, NeuralIO, IO_SYSCALL_OPS,
                                        STDIN_FD)
import examples.clever_minflop_fp32_runtime as MF
from examples.clever_minflop_fp32_runtime import (Fp32LimbFullISAVM, _split32,
                                                  _join32_int, _MASK32,
                                                  _Fp64Tripwire, FP)
from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM
from examples.clever_vm_runtime import SP_INIT, ADJ as ADJ_ISA

UTIL_DIR = os.path.join(_REPO_ROOT, "examples", "coreutils")
TMP = os.environ.get("C4_MINFLOP_TMP", "/media/data/tmp_coreutils_minflop")
os.makedirs(TMP, exist_ok=True)

WORD = 4
ADJ_OP = int(isa.ADJ)
LEA_OP, ENT_OP = int(isa.LEA), int(isa.ENT)
# syscalls the compiler emits with a following ADJ (argc in imm):
_SYSCALL_ARGC_OPS = {int(isa.OPEN), int(isa.READ), int(isa.CLOS), int(isa.PRTF)}
_BRANCH_OPS = {int(isa.JMP), int(isa.JSR), int(isa.BZ), int(isa.BNZ)}

# ------------------------------------------------------------------------- #
# ADDRESS LAYOUT (byte-addressed; matches gcc's flat model closely enough that
# the utils' pointer arithmetic is byte-identical):
#   data segment : 0x10000  (compiler32 data_base; string literals + globals)
#   argv region  : 0x18000  (argv C-strings + word-cell pointer array)
#   heap         : bump allocator (malloc grows UP; NRT default)
#   stack        : grows DOWN from STACK_TOP (well above the heap high-water)
# ------------------------------------------------------------------------- #
DATA_BASE = 0x10000
ARGV_BASE = 0x18000
STACK_TOP = 0x400000        # 4 MiB — far above any util's heap/argv use

# tiny representative inputs per util (SAME fixtures the selfemu/genuine-Qwen
# suites use — examples/coreutils driver CASES).
CASES = [
    ("rev",    ["rev"],                       b"abc\ndef\n"),
    ("head",   ["head", "-n", "2"],           b"l1\nl2\nl3\nl4\n"),
    ("tail",   ["tail", "-n", "2"],           b"l1\nl2\nl3\nl4\n"),
    ("tr",     ["tr", "abc", "xyz"],          b"cab\n"),
    ("cut",    ["cut", "-f", "2", "-d", ":"], b"a:b:c\n"),
    ("seq",    ["seq", "1", "5"],             b""),
    ("tee",    ["tee"],                       b"hi!\n"),
    ("od",     ["od"],                        b"Hi"),
    ("base64", ["base64"],                    b"Cat"),
    ("sort",   ["sort"],                      b"pear\nfig\nkiwi\n"),
    # #962 echo/wc — echo reads argv only; wc is DIV/MOD-heavy (v/10, v%10 per digit).
    ("echo",   ["echo", "hello", "world"],     b""),
    ("wc",     ["wc"],                         b"one two\nthree\n"),
]


# =========================================================================== #
# THE COMPILER-ABI I/O BRIDGE — read compiler-pushed args by index (no pop), the
# following ADJ cleans up.  Applied on the VM OS boundary ONLY.  Both the limb
# VM (min-flop) and the fp64 machine (spot-check only) use the SAME
# NeuralIO.dispatch signature, so ONE subclass services both.
# =========================================================================== #
class CompilerABINeuralIO(NeuralIO):
    r"""``NeuralIO`` with the classic-c4 compiler calling convention.

    ``dispatch`` receives the syscall imm (the argc folded in by
    :func:`tag_syscalls`) and the VM's memory shim + a NO-OP ``pop`` (the compiler
    ABI does not pop — the following ADJ reclaims the args).  It reads the args by
    index off the current stack (top = argN-1), performs the SAME OS effect the
    hand-authored ABI does (files via the tool-call runner, stdin via the neural
    input-KV stream, stdout via the think-tag PRTF), and returns AX.  The VM's step
    commits SP UNCHANGED (pop was a no-op) -> the ADJ does the cleanup.
    """

    _cur_sp = None      # the caller stashes the lane-0 SP here before dispatch.

    def dispatch(self, op: int, ax: int, imm: int, mem_shim, pop) -> int:
        argc = int(imm or 0)
        sp = int(self._cur_sp)

        def arg(index: int) -> int:
            # compiler pushes arg0..argN-1 (top = argN-1) -> arg(i) at sp+4*(argc-1-i)
            return mem_shim.load_int(sp + WORD * (argc - 1 - index), 4) & _MASK32

        fid = self._fid
        self._fid += 1
        if op == isa.OPEN:
            name_ptr = arg(0)
            flags = arg(1) if argc > 1 else 0
            call = NFS.ToolCall(fid, "open", {
                "path": NFS.read_cstring(mem_shim, name_ptr),
                "name_ptr": name_ptr, "flags": flags})
        elif op == isa.READ:
            fd = arg(0)
            buf = arg(1) if argc > 1 else 0
            n = arg(2) if argc > 2 else (ax & _MASK32)
            call = NFS.ToolCall(fid, "read", {"fd": fd, "buf": buf, "n": n})
        elif op == isa.CLOS:
            fd = arg(0) if argc else (ax & _MASK32)
            call = NFS.ToolCall(fid, "close", {"fd": fd})
        elif op == isa.PRTF:
            fmt_ptr = arg(0)
            fmt = NFS.read_cstring(mem_shim, fmt_ptr)
            args = [arg(i) for i in range(1, argc)]
            strings = {str(a): (NFS.read_cstring(mem_shim, a)
                                if 0 < a < (1 << 24) else "") for a in args}
            call = NFS.ToolCall(fid, "printf",
                                {"fmt": fmt, "args": args, "strings": strings})
        else:
            raise NotImplementedError(f"I/O syscall {isa.NAMES.get(op, op)}")
        resp = self.runner.handle(call)
        return self.runner.apply(call, resp, mem_shim) & _MASK32


def _install_compiler_abi(vm):
    """Swap the VM's NeuralIO for the compiler-ABI one, preserving its runner/state."""
    old = vm.io
    new = CompilerABINeuralIO.__new__(CompilerABINeuralIO)
    new.__dict__.update(old.__dict__)          # share runner/stdout/tool-calls/fid
    vm.io = new
    return vm


# =========================================================================== #
# THE PURE-PYTHON REFERENCE TRACE (compiler-ABI) — the LEAN exactness oracle.
# This is a fork of ``clever_vm_fullisa.ref_state_trace_syscalls`` with the
# syscall marshalling switched to the compiler ABI (read args by index, no pop;
# the following ADJ cleans up) so it exactly mirrors CompilerABINeuralIO.  It runs
# in PURE PYTHON (no neural forward, no tensors) — so the gate is min-flop-LIMB
# vs this, NOT the slow fp64 whole-value VM.
# =========================================================================== #
def ref_trace_compiler_abi(code: List[isa.Instr], max_steps: int, stdin_bytes: bytes,
                           mem_init: Dict[int, int], sp_init: int = STACK_TOP
                           ) -> Tuple[dict, Dict[int, int], "NFS.FileRunner"]:
    """Run ``code`` on a pure-python VM with the compiler syscall ABI; return
    (final_regs, mem, file_runner).  Memory is value-per-slot (word) + byte cells
    (the SAME model the direct-CAM uses)."""
    import c4_min.nibble_runtime as NRT
    mem: Dict[int, int] = dict(mem_init or {})
    sp = bp = int(sp_init)
    ax = pc = 0
    steps = 0
    runner = NFS.FileRunner(fs=NFS.StubFilesystem({}),
                            stdin=NFS.InputKVStream(bytes(stdin_bytes), neural=False))
    fid = [1]
    mask = _MASK32

    def rb(a):
        return mem.get(a & _MASK32, 0) & 0xFF

    def wb(a, v):
        mem[a & _MASK32] = v & 0xFF

    def rw(a):
        return mem.get(a & _MASK32, 0) & _MASK32

    def ww(a, v):
        mem[a & _MASK32] = v & _MASK32

    class _Shim:
        def load_int(self, a, n):
            return rb(a) if n == 1 else rw(a)
        def store_int(self, a, v, n):
            (wb if n == 1 else ww)(a, v)
    shim = _Shim()

    def popw():
        nonlocal sp
        v = rw(sp); sp = (sp + 4) & _MASK32; return v

    def syscall_compiler_abi(op, imm):
        """Compiler-ABI syscall: read argc args by index from sp (top = argN-1);
        do NOT pop (the following ADJ cleans up).  Returns the new AX."""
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
            n = arg(2) if argc > 2 else (ax & _MASK32)
            call = NFS.ToolCall(fid[0], "read", {"fd": fd, "buf": buf, "n": n})
        elif op == isa.CLOS:
            fd = arg(0) if argc else (ax & _MASK32)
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
        return runner.apply(call, resp, shim) & _MASK32

    while 0 <= pc < len(code) and steps < max_steps:
        steps += 1
        ins = code[pc]
        op, imm = ins.op, ins.imm
        i = pc
        pc += 1
        if op == isa.IMM:
            ax = imm & mask
        elif op == isa.LEA:
            ax = (bp + 4 * imm) & mask
        elif op == isa.PSH:
            sp = (sp - 4) & _MASK32; ww(sp, ax & mask)
        elif op == isa.ADD:
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v + ax) & mask
        elif op == isa.SUB:
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v - ax) & mask
        elif op == isa.MUL:
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v * ax) & mask
        elif op == isa.DIV:
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v // ax if ax else 0) & mask
        elif op == isa.MOD:
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v % ax if ax else 0) & mask
        elif op == isa.AND:
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v & ax) & mask
        elif op == isa.OR:
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v | ax) & mask
        elif op == isa.XOR:
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v ^ ax) & mask
        elif op == isa.SHL:
            # Shift count taken AS-IS (c4 ``pop << a``; the ISA refs + BOTH
            # deployed machines do NOT mask it to 5 bits): a count >= 32
            # collapses mod 2^32 (SHL -> 0), a count >= 2^16 included (the
            # limb machine's G2 fold — the old ``ax & 31`` here made
            # SHL(5, 32) = 5 and SHL(v, 0x10000) = v, forking from the
            # machine's 0 on every count >= 32; W-O oracle fix).
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32
            k = ax & _MASK32
            ax = (v << k) & mask if k < 32 else 0
        elif op == isa.SHR:
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32
            _sign = (mask >> 1) + 1
            vs = v - (mask + 1) if v & _sign else v
            k = ax & _MASK32            # count AS-IS (see SHL above)
            ax = (vs >> k) & mask if k < 32 else (mask if vs < 0 else 0)
        elif op in (isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE):
            # SIGNED 32-bit order (genuine c4 `int` compare; matches gcc + the limb
            # VM's _ge_s32_halves).  Interpret both operands as two's-complement.
            def _s(x):
                x &= _MASK32
                return x - 0x100000000 if x & 0x80000000 else x
            v = _s(rw(sp)); sp = (sp + 4) & _MASK32; av = _s(ax)
            r = {isa.EQ: v == av, isa.NE: v != av, isa.LT: v < av,
                 isa.GT: v > av, isa.LE: v <= av, isa.GE: v >= av}[op]
            ax = 1 if r else 0
        elif op == isa.LI:
            ax = rw(ax) & mask
        elif op == isa.LC:
            b = rb(ax)
            ax = (b - 0x100 if b & 0x80 else b) & mask
        elif op == isa.SI:
            addr = rw(sp); sp = (sp + 4) & _MASK32; ww(addr, ax & mask)
        elif op == isa.SC:
            addr = rw(sp); sp = (sp + 4) & _MASK32; wb(addr, ax & 0xFF)
        elif op == isa.JMP:
            pc = imm
        elif op == isa.BZ:
            pc = imm if ax == 0 else pc
        elif op == isa.BNZ:
            pc = imm if ax != 0 else pc
        elif op == isa.JSR:
            sp = (sp - 4) & _MASK32; ww(sp, (i + 1) & mask); pc = imm
        elif op == isa.ENT:
            ww((sp - 4) & _MASK32, bp & _MASK32); sp = (sp - 4) & _MASK32
            bp = sp; sp = (sp - 4 * imm) & _MASK32
        elif op == ADJ_ISA:
            sp = (sp + 4 * imm) & _MASK32
        elif op == isa.LEV:
            sp = bp; bp = rw(sp); pc = rw(sp + 4); sp = (sp + 8) & _MASK32
        # ---- the native syscalls ----
        elif op == isa.MALC:
            n = NRT._align_up(popw() & _MASK32, NRT.ALIGN)
            if rw(NRT.BUMP_CELL) == 0:
                ww(NRT.BUMP_CELL, NRT.HEAP_BASE)
            ax = rw(NRT.BUMP_CELL) & mask
            ww(NRT.BUMP_CELL, (ax + n) & _MASK32)
        elif op == isa.FREE:
            ww(popw() & _MASK32, 0); ax = 0
        elif op == isa.MSET:
            n = ax & _MASK32; c = popw() & 0xFF; p = popw() & _MASK32
            for k in range(n):
                wb(p + k, c)
            ax = p & mask
        elif op == isa.MCMP:
            n = ax & _MASK32; pb = popw() & _MASK32; pa = popw() & _MASK32
            ax = 0
            for k in range(n):
                d = (rb(pa + k) - rb(pb + k)) & _MASK32
                if d:
                    ax = d & mask; break
        elif op in _SYSCALL_ARGC_OPS:
            ax = syscall_compiler_abi(op, imm)
        elif op == isa.NOP:
            pass
        elif op == isa.HALT:
            break
        else:
            raise NotImplementedError(f"op {isa.NAMES.get(op, op)} in ref trace")
    return ({"pc": pc, "sp": sp & _MASK32, "bp": bp & _MASK32, "ax": ax & mask},
            mem, runner)


# =========================================================================== #
# COMPILE — compile examples/coreutils/<util>.c DIRECTLY (no prelude; the sources
# already use printf/read, so getchar/putchar Sys symbols are never referenced).
# =========================================================================== #
def tag_syscalls(ops, imms, n):
    """Convert (op, imm) words to isa.Instr, folding each syscall's following-ADJ
    argc into its imm (the compiler-ABI marshaller reads argc from there), and
    scaling LEA/ENT/ADJ byte offsets to slot units (the VM's contract)."""
    out: List[isa.Instr] = []
    for i in range(n):
        op, imm = int(ops[i]), int(imms[i])
        if op in _SYSCALL_ARGC_OPS and i + 1 < n and int(ops[i + 1]) == ADJ_OP:
            imm = int(imms[i + 1]) // WORD          # argc in words
        if op in (LEA_OP, ENT_OP, ADJ_OP):
            simm = imm if imm < (1 << 23) else imm - (1 << 24)
            assert simm % 4 == 0, f"unaligned {isa.NAMES.get(op)} imm {simm}"
            out.append(isa.Instr(op, simm // 4))
        else:
            out.append(isa.Instr(op, imm & _MASK32))
    return out


def _argv_data(argv_bytes):
    """Lay argv C-strings (BYTE cells — read via LC) + a pointer array (WORD-per-slot
    cells — read via ``argv[i]`` = LI word load) into memory.  This matches the
    value-per-slot memory model the direct-CAM / reference use: a WORD lives in ONE
    cell at its base address (NOT spread across 4 byte cells), while a char string is
    one byte per cell.  Byte and word slots are kept disjoint (the C-strings are in the
    ARGV_BASE.. region; the word pointer array is word-strided just past them).
    Returns (mem_init dict, argv_arr_ptr, argc)."""
    mem: Dict[int, int] = {}
    ptr = ARGV_BASE
    argv_ptrs = []
    for a in argv_bytes:
        for i, b in enumerate(a):
            mem[ptr + i] = b & 0xFF          # C-string: one byte per cell (LC reads)
        mem[ptr + len(a)] = 0
        argv_ptrs.append(ptr)
        ptr += len(a) + 1
    arr = (ptr + 3) & ~3
    for i, p in enumerate(argv_ptrs):
        mem[arr + i * WORD] = p & _MASK32     # pointer: whole WORD in ONE cell (LI reads)
    return mem, arr, len(argv_ptrs)


def compile_util(util, argv=None):
    """Compile examples/coreutils/<util>.c (UNCHANGED — its I/O already uses
    printf/read) + inject the argv startup prologue.
    Returns (code:[isa.Instr], mem_init dict, n_ops, has_divmod, op_counts)."""
    import compiler32 as C
    src = open(os.path.join(UTIL_DIR, util + ".c")).read()
    assert "putchar" not in src and "getchar" not in src, \
        f"{util}.c still names putchar/getchar (HARD RULE #1)"
    bytecode, data = C.compile_c(src, link_stdlib=True)
    ops = [int(w) & 0xFF for w in bytecode]
    imms = [int(w) >> 8 for w in bytecode]
    n = len(ops)
    code = tag_syscalls(ops, imms, n)
    op_counts = {"op64_getchar": ops.count(64), "op65_putchar": ops.count(65),
                 "PRTF": ops.count(int(isa.PRTF)), "READ": ops.count(int(isa.READ))}
    has_dm = any(o in (int(isa.DIV), int(isa.MOD)) for o in ops)

    # byte-addressed data segment (each literal byte its own cell for LC).
    mem_init: Dict[int, int] = {DATA_BASE + i: int(b) & 0xFF
                                for i, b in enumerate(data or [])}
    # argv startup prologue: IMM argc; PSH; IMM argv_arr_ptr; PSH  (c4 convention:
    # main(argc, argv) reads bp+12 / bp+8).  Relocate absolute branch targets.
    argv = argv or [util]
    argv_bytes = [a.encode() if isinstance(a, str) else a for a in argv]
    argv_mem, argv_arr_ptr, argc = _argv_data(argv_bytes)
    mem_init.update(argv_mem)
    PRO = 4
    prologue = [isa.Instr(int(isa.IMM), argc & _MASK32), isa.Instr(int(isa.PSH), 0),
                isa.Instr(int(isa.IMM), argv_arr_ptr & _MASK32), isa.Instr(int(isa.PSH), 0)]
    reloc = []
    for ins in code:
        if ins.op in _BRANCH_OPS:
            reloc.append(isa.Instr(ins.op, (int(ins.imm) + PRO) & _MASK32))
        else:
            reloc.append(ins)
    code = prologue + reloc
    return code, mem_init, n, has_dm, op_counts


# =========================================================================== #
# RUN — build the min-flop LIMB VM on CPU, seed stdin, run to HALT/EXIT.
# =========================================================================== #
def _build_limb(code, B, stdin_bytes, mem_init):
    vm = Fp32LimbFullISAVM(code, B=B, device="cpu", mask=_MASK32, files={},
                           stdin_bytes=stdin_bytes, mem_init=mem_init, neural_stdin=True)
    _install_compiler_abi(vm)
    # relocate the stack ABOVE the heap high-water; reset PC=0.
    vm.PChi, vm.PClo = _split32(0, B, vm.device)
    vm.SPhi, vm.SPlo = _split32(STACK_TOP, B, vm.device)
    vm.BPhi, vm.BPlo = _split32(STACK_TOP, B, vm.device)
    vm.AXhi, vm.AXlo = _split32(0, B, vm.device)
    return vm


def _build_fp64(code, B, stdin_bytes, mem_init):
    vm = FullISACleverVM(code, B=B, device="cpu", mask=_MASK32, files={},
                         stdin_bytes=stdin_bytes, mem_init=mem_init, neural_stdin=True)
    _install_compiler_abi(vm)
    z = lambda v: torch.full((B,), float(v), dtype=vm.dtype, device=vm.device)
    vm.PC = z(0); vm.SP = z(STACK_TOP); vm.BP = z(STACK_TOP); vm.AX = z(0)
    return vm


def _sp_of_limb(vm):
    return _join32_int(vm.SPhi, vm.SPlo)


def _sp_of_fp64(vm):
    return int(vm.SP[0].round().item())


def _run_to_halt(vm, max_steps, sp_getter):
    steps = 0
    while steps < max_steps and not bool(vm.halted[0]):
        if isinstance(vm.io, CompilerABINeuralIO):
            vm.io._cur_sp = sp_getter(vm)
        vm.step()
        steps += 1
    return steps


def run_util_minflop(util, argv, stdin, B, max_steps):
    """Run one util on the min-flop LIMB VM (CPU) with the compiler-ABI I/O bridge,
    then gate its register/memory against the pure-python compiler-ABI reference."""
    code, mem_init, n_ops, has_dm, op_counts = compile_util(util, argv=argv)

    # ---- min-flop LIMB run (with an fp64 tripwire over the whole run) ----
    trip = _Fp64Tripwire()
    t0 = time.perf_counter()
    with trip:
        limb = _build_limb(code, B, stdin, mem_init)
        steps = _run_to_halt(limb, max_steps, _sp_of_limb)
    limb_wall = time.perf_counter() - t0
    limb_stdout = bytes(limb.io.stdout)
    limb_ax = _join32_int(limb.AXhi, limb.AXlo) & _MASK32
    limb_sp = _join32_int(limb.SPhi, limb.SPlo)
    limb_bp = _join32_int(limb.BPhi, limb.BPlo)
    all_fp32 = all(t.dtype == torch.float32 for t in
                   (limb.PChi, limb.PClo, limb.SPhi, limb.SPlo, limb.BPhi,
                    limb.BPlo, limb.AXhi, limb.AXlo))
    lanes_identical = all(bool((t == t[0]).all()) for t in
                          (limb.PChi, limb.PClo, limb.SPhi, limb.SPlo,
                           limb.BPhi, limb.BPlo, limb.AXhi, limb.AXlo))
    limb_shim = Fp32LimbFullISAVM._CAMemShim(limb)

    # ---- pure-python REFERENCE (compiler ABI) — the lean exactness oracle ----
    ref_regs, ref_mem, ref_runner = ref_trace_compiler_abi(
        code, max_steps, stdin, mem_init, sp_init=STACK_TOP)
    ref_stdout = bytes(ref_runner.stdout)

    # ---- register + memory L-inf (limb vs reference) ----
    reg_linf = max(abs(limb_ax - (ref_regs["ax"] & _MASK32)),
                   abs(limb_sp - ref_regs["sp"]), abs(limb_bp - ref_regs["bp"]))
    mem_linf = 0
    n_cells = 0
    for addr in sorted(ref_mem.keys()):
        rv = ref_mem[addr] & _MASK32
        gv = limb_shim.load_int(addr, 4)
        n_cells += 1
        if gv != rv:
            mem_linf = max(mem_linf, abs(int(gv) - int(rv)))
    stdout_ref_ok = (limb_stdout == ref_stdout)

    return {
        "util": util, "n_ops": n_ops, "steps": steps, "batch": B,
        "has_divmod": has_dm, "op_counts": op_counts,
        "limb_wall_s": limb_wall,
        "us_per_lane_step": (limb_wall / (steps * B) * 1e6) if steps else 0.0,
        "lane_steps_per_s": (steps * B / limb_wall) if limb_wall else 0.0,
        "register_linf": reg_linf, "memory_linf": mem_linf,
        "all_lanes_identical": lanes_identical, "all_registers_fp32": all_fp32,
        "no_fp64_tripwire_hits": trip.hits,
        "n_ref_mem_cells": n_cells,
        "limb_stdout": limb_stdout, "ref_stdout": ref_stdout,
        "stdout_limb_eq_ref": stdout_ref_ok,
        "final_ax_limb": limb_ax, "final_ax_ref": ref_regs["ax"] & _MASK32,
    }


def _build_fp64_whole(code, B, stdin_bytes, mem_init):
    """The fp64 WHOLE-VALUE runtime (§653 log-sink div + §593 direct mul + O(log U)
    CAM) with the SAME compiler-ABI I/O bridge + stack relocation as the limb VM."""
    vm = Fp64WholeFullISAVM(code, B=B, device="cpu", mask=_MASK32, files={},
                            stdin_bytes=stdin_bytes, mem_init=mem_init, neural_stdin=True)
    _install_compiler_abi(vm)
    z = lambda v: torch.full((B,), float(v), dtype=vm.dtype, device=vm.device)
    vm.PC = z(0); vm.SP = z(STACK_TOP); vm.BP = z(STACK_TOP); vm.AX = z(0)
    return vm


def run_util_fp64whole(util, argv, stdin, B, max_steps):
    """Run one util on the fp64 WHOLE-VALUE VM (CPU) — the head-to-head counterpart
    to ``run_util_minflop``, SAME driver / I/O bridge / reference gate, swapping
    ONLY the arithmetic datapath (fp64 whole-value + log-sink div + direct mul)."""
    code, mem_init, n_ops, has_dm, op_counts = compile_util(util, argv=argv)

    t0 = time.perf_counter()
    vm = _build_fp64_whole(code, B, stdin, mem_init)
    steps = _run_to_halt(vm, max_steps, _sp_of_fp64)
    wall = time.perf_counter() - t0
    vm_stdout = bytes(vm.io.stdout)
    vm_ax = int(vm.AX[0].round().item()) & _MASK32
    vm_sp = int(vm.SP[0].round().item())
    vm_bp = int(vm.BP[0].round().item())
    all_fp64 = all(t.dtype == torch.float64 for t in (vm.PC, vm.SP, vm.BP, vm.AX))
    lanes_identical = all(bool((t == t[0]).all()) for t in (vm.PC, vm.SP, vm.BP, vm.AX))
    shim = Fp64WholeFullISAVM._CAMemShim(vm)

    ref_regs, ref_mem, ref_runner = ref_trace_compiler_abi(
        code, max_steps, stdin, mem_init, sp_init=STACK_TOP)
    ref_stdout = bytes(ref_runner.stdout)
    reg_linf = max(abs(vm_ax - (ref_regs["ax"] & _MASK32)),
                   abs(vm_sp - ref_regs["sp"]), abs(vm_bp - ref_regs["bp"]))
    mem_linf = 0
    n_cells = 0
    for addr in sorted(ref_mem.keys()):
        rv = ref_mem[addr] & _MASK32
        gv = shim.load_int(addr, 4)
        n_cells += 1
        if gv != rv:
            mem_linf = max(mem_linf, abs(int(gv) - int(rv)))
    stdout_ref_ok = (vm_stdout == ref_stdout)
    return {
        "util": util, "n_ops": n_ops, "steps": steps, "batch": B,
        "has_divmod": has_dm, "op_counts": op_counts,
        "fp64_wall_s": wall,
        "us_per_lane_step": (wall / (steps * B) * 1e6) if steps else 0.0,
        "lane_steps_per_s": (steps * B / wall) if wall else 0.0,
        "register_linf": reg_linf, "memory_linf": mem_linf,
        "all_lanes_identical": lanes_identical, "all_registers_fp64": all_fp64,
        "n_ref_mem_cells": n_cells,
        "fp64_stdout": vm_stdout, "ref_stdout": ref_stdout,
        "stdout_fp64_eq_ref": stdout_ref_ok,
        "final_ax_fp64": vm_ax, "final_ax_ref": ref_regs["ax"] & _MASK32,
    }


def fp64_spotcheck(util, argv, stdin, B, max_steps):
    """ONE-OFF fp32-limb-vs-fp64-whole-value equivalence check (NOT the min-flop
    math gate; just confirms the limb datapath == the fp64 datapath on this util)."""
    code, mem_init, n_ops, has_dm, op_counts = compile_util(util, argv=argv)
    limb = _build_limb(code, B, stdin, mem_init)
    _run_to_halt(limb, max_steps, _sp_of_limb)
    fp64 = _build_fp64(code, B, stdin, mem_init)
    _run_to_halt(fp64, max_steps, _sp_of_fp64)
    limb_ax = _join32_int(limb.AXhi, limb.AXlo) & _MASK32
    fp64_ax = int(fp64.AX[0].round().item()) & _MASK32
    reg_linf = abs(limb_ax - fp64_ax)
    fp64_shim = FullISACleverVM._CAMemShim(fp64)
    limb_shim = Fp32LimbFullISAVM._CAMemShim(limb)
    mem_linf = 0
    for a in fp64.mem.addrs:
        addr = int(a[0].round().item()) & _MASK32
        if limb_shim.load_int(addr, 4) != fp64_shim.load_int(addr, 4):
            mem_linf = max(mem_linf, abs(limb_shim.load_int(addr, 4) -
                                         fp64_shim.load_int(addr, 4)))
    return {"util": util, "reg_linf_vs_fp64": reg_linf, "mem_linf_vs_fp64": mem_linf,
            "stdout_limb_eq_fp64": bytes(limb.io.stdout) == bytes(fp64.io.stdout),
            "byte_exact_vs_fp64": reg_linf == 0 and mem_linf == 0 and
            bytes(limb.io.stdout) == bytes(fp64.io.stdout)}


# =========================================================================== #
# GCC ORACLE — the SAME gcc -m32 -std=c90 oracle (unchanged sources).
# =========================================================================== #
def gcc_run(util, argv, stdin):
    cpath = os.path.join(UTIL_DIR, util + ".c")
    exe = os.path.join(TMP, util + ".gccbin")
    r = subprocess.run(["gcc", "-m32", "-std=c90", "-w", cpath, "-o", exe],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(util + " gcc fail: " + r.stderr.decode())
    env = dict(os.environ); env["LD_PRELOAD"] = ""
    p = subprocess.run([exe] + argv[1:], input=stdin, capture_output=True, env=env)
    return p.stdout


def _first_diff(a: bytes, b: bytes):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i, a[i], b[i]
    if len(a) != len(b):
        return n, (a[n] if n < len(a) else None), (b[n] if n < len(b) else None)
    return None


def run_head_to_head(cases, B, max_steps, warm=True):
    """PRIORITY 1 — apples-to-apples: run each case on BOTH the deployed fp32-LIMB
    runtime AND the fp64 WHOLE-VALUE runtime (§653 log-sink div + §593 direct mul +
    O(log U) CAM), same input/driver/gate, and compare per-op cost + byte-exactness.
    A warm pass is timed (one warmup run each to amortize torch import / JIT)."""
    print("=" * 104)
    print("HEAD-TO-HEAD (PRIORITY 1): fp32-LIMB (deployed) vs fp64 WHOLE-VALUE (log-sink div)")
    print("  per-op = the FULL integrated step, warm perf_counter, B=1; byte-exact = "
          "reg/mem L-inf=0 + stdout==gcc.")
    print("=" * 104)
    hdr = (f"  {'util':6s} {'DIV/MOD':7s} {'steps':>6s}  "
           f"{'fp32-limb us/op':>16s} {'fp64-whole us/op':>17s} {'fp64/limb':>10s}  "
           f"{'limb BE':>8s} {'fp64 BE':>8s}")
    print(hdr)
    print("  " + "-" * 98)
    rows = []
    for util, argv, stdin in cases:
        gcc_out = gcc_run(util, argv, stdin)
        # warmup (not timed) to remove first-call overhead, then the timed run.
        if warm:
            run_util_minflop(util, argv, stdin, B, max_steps)
            run_util_fp64whole(util, argv, stdin, B, max_steps)
        rl = run_util_minflop(util, argv, stdin, B, max_steps)
        rf = run_util_fp64whole(util, argv, stdin, B, max_steps)
        limb_be = (rl["register_linf"] == 0 and rl["memory_linf"] == 0
                   and rl["stdout_limb_eq_ref"] and rl["limb_stdout"] == gcc_out)
        fp64_be = (rf["register_linf"] == 0 and rf["memory_linf"] == 0
                   and rf["stdout_fp64_eq_ref"] and rf["fp64_stdout"] == gcc_out)
        ratio = rf["us_per_lane_step"] / rl["us_per_lane_step"] if rl["us_per_lane_step"] else 0.0
        dm = "yes" if rl["has_divmod"] else "no"
        print(f"  {util:6s} {dm:7s} {rl['steps']:>6d}  "
              f"{rl['us_per_lane_step']:>16.1f} {rf['us_per_lane_step']:>17.1f} "
              f"{ratio:>9.2f}x  {str(limb_be):>8s} {str(fp64_be):>8s}", flush=True)
        rows.append({"util": util, "has_divmod": rl["has_divmod"], "steps": rl["steps"],
                     "fp32_limb_us_per_op": rl["us_per_lane_step"],
                     "fp64_whole_us_per_op": rf["us_per_lane_step"],
                     "fp64_over_limb_x": ratio,
                     "limb_byte_exact": limb_be, "fp64_byte_exact": fp64_be,
                     "fp32_limb_stdout_eq_gcc": rl["limb_stdout"] == gcc_out,
                     "fp64_whole_stdout_eq_gcc": rf["fp64_stdout"] == gcc_out})
    print("  " + "-" * 98)
    # aggregate verdict
    all_be = all(r["limb_byte_exact"] and r["fp64_byte_exact"] for r in rows)
    faster = sum(1 for r in rows if r["fp64_over_limb_x"] < 1.0)
    print(f"  both byte-exact on every case: {all_be}   "
          f"fp64 faster per-op on {faster}/{len(rows)} cases")
    dm_rows = [r for r in rows if r["has_divmod"]]
    if dm_rows:
        avg_dm = sum(r["fp64_over_limb_x"] for r in dm_rows) / len(dm_rows)
        print(f"  DIV/MOD-heavy cases (wc): fp64/limb per-op = "
              f"{avg_dm:.2f}x  (log-sink vs 32-round long-division)")
    return rows, all_be


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", default=None, help="single util (default: all 10)")
    ap.add_argument("--batch", type=int, default=4, help="B lanes (CPU throughput lever)")
    ap.add_argument("--max-steps", type=int, default=2000000)
    ap.add_argument("--fp64-spotcheck", action="store_true",
                    help="also run the ONE-OFF fp32-limb-vs-fp64 equivalence check")
    ap.add_argument("--head-to-head", action="store_true",
                    help="PRIORITY 1: run BOTH fp32-limb and fp64-whole, compare per-op")
    ap.add_argument("--no-warm", action="store_true",
                    help="skip the (timed-run-doubling) warmup pass in head-to-head")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    if a.head_to_head:
        cases = CASES if a.util is None else [c for c in CASES if c[0] == a.util]
        rows, all_be = run_head_to_head(cases, a.batch, a.max_steps, warm=not a.no_warm)
        if a.json:
            with open(a.json, "w") as f:
                json.dump({"mode": "head_to_head", "device": "cpu", "batch": a.batch,
                           "rows": rows, "both_byte_exact": all_be}, f, indent=1,
                          default=str)
            print(f"wrote {a.json}")
        return 0 if all_be else 1

    cases = CASES if a.util is None else [c for c in CASES if c[0] == a.util]
    print(f"[minflop-cpu] MODEL=Fp32LimbFullISAVM (fp32 half-limb, dim-64, "
          f"radix-4096, weight-tied ~42-param cell, MSB-serial per digit)  "
          f"device=cpu  B={a.batch}", flush=True)
    print(f"[minflop-cpu] I/O: output via printf->PRTF(33), input via read(0,..)->"
          f"READ(31); ZERO op64/op65.  gate=(reg/mem L-inf==0 vs pure ref) AND "
          f"(stdout==gcc)", flush=True)

    results = []
    for util, argv, stdin in cases:
        gcc_out = gcc_run(util, argv, stdin)
        try:
            r = run_util_minflop(util, argv, stdin, a.batch, a.max_steps)
        except Exception as e:
            import traceback
            print(f"  [ERROR] {util}: {e}"); traceback.print_exc()
            results.append({"util": util, "error": repr(e)})
            continue
        vm_out = r["limb_stdout"]
        exact_gcc = (vm_out == gcc_out)
        math_ok = (r["register_linf"] == 0 and r["memory_linf"] == 0
                   and r["stdout_limb_eq_ref"] and r["all_lanes_identical"]
                   and r["all_registers_fp32"] and r["no_fp64_tripwire_hits"] == 0)
        no_bypass = (r["op_counts"]["op64_getchar"] == 0
                     and r["op_counts"]["op65_putchar"] == 0)
        ok = math_ok and exact_gcc and no_bypass
        r["exact_vs_gcc"] = exact_gcc
        r["math_byte_exact"] = math_ok
        r["no_op64_65"] = no_bypass
        r["overall_ok"] = ok
        r["gcc_len"] = len(gcc_out)
        if a.fp64_spotcheck:
            r["fp64_spotcheck"] = fp64_spotcheck(util, argv, stdin, a.batch, a.max_steps)
        tag = "PASS" if ok else "FAIL"
        dm = "yes" if r["has_divmod"] else "no"
        print(f"  [{tag}] {util:7s} steps={r['steps']:5d} B={r['batch']} "
              f"DIV/MOD={dm:3s} us/lane-step={r['us_per_lane_step']:.1f} "
              f"steps/s={r['lane_steps_per_s']:.0f} wall={r['limb_wall_s']:.2f}s "
              f"reg_linf={r['register_linf']} mem_linf={r['memory_linf']} "
              f"stdout==gcc={exact_gcc} op64/65={r['op_counts']['op64_getchar']}/"
              f"{r['op_counts']['op65_putchar']}", flush=True)
        if not ok:
            d = _first_diff(vm_out, gcc_out)
            print(f"       gcc={gcc_out[:60]!r}\n       vm ={vm_out[:60]!r}")
            if d:
                print(f"       first-diff byte @{d[0]}: vm={d[1]!r} gcc={d[2]!r}")
            print(f"       math_ok={math_ok} lanes={r['all_lanes_identical']} "
                  f"fp32={r['all_registers_fp32']} trip={r['no_fp64_tripwire_hits']} "
                  f"stdout==ref={r['stdout_limb_eq_ref']}")
        r.pop("limb_stdout", None); r.pop("ref_stdout", None)
        results.append(r)

    n_pass = sum(1 for r in results if r.get("overall_ok"))
    print(f"\n[SUMMARY] {n_pass}/{len(cases)} coreutils byte-exact on the GENUINE "
          f"MIN-FLOP fp32-limb cell, ENTIRELY ON CPU, ZERO op64/65 (I/O via PRTF/READ)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"model": "Fp32LimbFullISAVM (fp32 half-limb, dim-64, "
                       "radix-4096, weight-tied ~42-param cell)", "device": "cpu",
                       "batch": a.batch, "results": results,
                       "n_pass": n_pass, "n_utils": len(cases)}, f, indent=1,
                      default=str)
        print(f"wrote {a.json}")
    return 0 if n_pass == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
