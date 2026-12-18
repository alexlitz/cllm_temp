# Vendored subset (tools/vendor.py) — definitions copied verbatim.
from __future__ import annotations

from typing import Optional, Dict, List, Tuple

import torch

from . import isa
from . import nibble_filesys as NFS
from . import vm_fullisa as FI
from .vm_fullisa import (FullISACleverVM, NeuralIO, IO_SYSCALL_OPS)
from .vm_runtime import SP_INIT, ADJ as ADJ_ISA

_MASK32 = 0xFFFFFFFF


WORD = 4

ADJ_OP = int(isa.ADJ)

LEA_OP, ENT_OP = int(isa.LEA), int(isa.ENT)

_SYSCALL_ARGC_OPS = {int(isa.OPEN), int(isa.READ), int(isa.CLOS), int(isa.PRTF)}

_BRANCH_OPS = {int(isa.JMP), int(isa.JSR), int(isa.BZ), int(isa.BNZ)}

DATA_BASE = 0x10000

ARGV_BASE = 0x18000

STACK_TOP = 0x400000        # 4 MiB — far above any util's heap/argv use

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

def ref_trace_compiler_abi(code: List[isa.Instr], max_steps: int, stdin_bytes: bytes,
                           mem_init: Dict[int, int], sp_init: int = STACK_TOP,
                           heap: Optional[Tuple[int, int]] = None
                           ) -> Tuple[dict, Dict[int, int], "NFS.FileRunner"]:
    """Run ``code`` on a pure-python VM with the compiler syscall ABI; return
    (final_regs, mem, file_runner).  Memory is value-per-slot (word) + byte cells
    (the SAME model the direct-CAM uses).  ``heap`` = (bump cell, heap base) overrides the
    default (0x30000, 0x30008) -- see ``layout_above_data``; None keeps the default."""
    from . import nibble_runtime as NRT
    BUMP_CELL, HEAP_BASE = heap if heap else (NRT.BUMP_CELL, NRT.HEAP_BASE)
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
            if rw(BUMP_CELL) == 0:
                ww(BUMP_CELL, HEAP_BASE)
            ax = rw(BUMP_CELL) & mask
            ww(BUMP_CELL, (ax + n) & _MASK32)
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

def layout_above_data(n_data: int, static_end: int = None):
    """Opt-in reference-VM layout for programs whose data segment is large (> 32 KB).  The
    default layout puts argv at ARGV_BASE = 0x18000 and the bump heap at 0x30000 / 0x30008, i.e.
    INSIDE any data segment longer than 32 KB / 128 KB (data starts at DATA_BASE = 0x10000).
    Here argv starts at the first 4 KB boundary past the data segment (+4 KB), and the bump cell
    and heap at 0x1000000 (16 MB), above the stack top (STACK_TOP = 0x400000), so a large heap
    cannot run into the stack.  Returns dict(argv_base, heap=(bump_cell, heap_base), heap_ptr).
    The data segment must end below 0x3F0000 (asserted).  Default behaviour is unchanged; the
    machine (vm_fullisa) keeps its fixed heap -- this is a reference-VM / loader option.

    heap_ptr: the initial value the loader gives the c4 stdlib's ``__heap_ptr`` (stdlib/memory.c4,
    whose malloc otherwise starts at the hard-coded 0x20000, inside any data segment over 64 KB).
    It is the first 1 MB boundary at or above both the end of the static region (``static_end``:
    data bytes and global variables; default DATA_BASE + n_data) and 0x1000000, plus 8 -- i.e.
    above the data segment and above the stack top, the same base as the MALC heap (compiler32
    programs allocate only through the stdlib; compiler32 emits no MALC)."""
    end = DATA_BASE + int(n_data)
    argv_base = ((end + 0xFFF) & ~0xFFF) + 0x1000
    assert argv_base + 0x10000 < 0x3F0000, "data segment too large for the stack region"
    top = max(end, int(static_end or 0))
    heap_ptr = max(0x1000000, (top + 0xFFFFF) & ~0xFFFFF) + 8
    return dict(argv_base=argv_base, heap=(0x1000000, 0x1000008), heap_ptr=heap_ptr)


def _argv_data(argv_bytes, base: int = None):
    """Lay argv C-strings (BYTE cells — read via LC) + a pointer array (WORD-per-slot
    cells — read via ``argv[i]`` = LI word load) into memory.  This matches the
    value-per-slot memory model the direct-CAM / reference use: a WORD lives in ONE
    cell at its base address (NOT spread across 4 byte cells), while a char string is
    one byte per cell.  Byte and word slots are kept disjoint (the C-strings are in the
    ARGV_BASE.. region; the word pointer array is word-strided just past them).
    Returns (mem_init dict, argv_arr_ptr, argc)."""
    mem: Dict[int, int] = {}
    ptr = ARGV_BASE if base is None else int(base)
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
