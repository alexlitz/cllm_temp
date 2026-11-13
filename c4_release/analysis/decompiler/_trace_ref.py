#!/usr/bin/env python3
"""_trace_ref.py — ref_trace_compiler_abi fork with a per-step register trace
(analysis-only divergence localizer for the round-trip gate / checker)."""
import sys, os
_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (_R, os.path.join(_R, "src"), os.path.join(_R, "examples")):
    if p not in sys.path:
        sys.path.insert(0, p)

from c4_min import isa
import c4_min.nibble_filesys as NFS
import c4_min.nibble_runtime as NRT

ADJ_ISA = isa.ADJ
WORD = 4
_MASK32 = 0xFFFFFFFF
STACK_TOP = 0x400000
_SYSCALL_ARGC_OPS = {int(isa.OPEN), int(isa.READ), int(isa.CLOS), int(isa.PRTF)}


def ref_traced(code, max_steps, stdin_bytes, mem_init, sp_init=STACK_TOP,
               trace=None):
    mem = dict(mem_init or {})
    sp = bp = int(sp_init)
    ax = pc = 0
    steps = 0
    runner = NFS.FileRunner(fs=NFS.StubFilesystem({}),
                            stdin=NFS.InputKVStream(bytes(stdin_bytes), neural=False))
    fid = [1]
    mask = _MASK32

    def rb(a): return mem.get(a & _MASK32, 0) & 0xFF
    def wb(a, v): mem[a & _MASK32] = v & 0xFF
    def rw(a): return mem.get(a & _MASK32, 0) & _MASK32
    def ww(a, v): mem[a & _MASK32] = v & _MASK32

    class _Shim:
        def load_int(self, a, n): return rb(a) if n == 1 else rw(a)
        def store_int(self, a, v, n): (wb if n == 1 else ww)(a, v)
    shim = _Shim()

    def popw():
        nonlocal sp
        v = rw(sp); sp = (sp + 4) & _MASK32; return v

    def syscall_compiler_abi(op, imm):
        argc = int(imm or 0)
        def arg(index): return rw(sp + WORD * (argc - 1 - index))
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
            fmt_ptr = arg(0)
            fmt = NFS.read_cstring(shim, fmt_ptr)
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
        if trace is not None:
            trace.append((pc, ax & mask, sp & _MASK32, bp & _MASK32))
        ins = code[pc]
        op, imm = ins.op, ins.imm
        pc += 1
        if op == isa.IMM: ax = imm & mask
        elif op == isa.LEA: ax = (bp + 4 * imm) & mask
        elif op == isa.PSH: sp = (sp - 4) & _MASK32; ww(sp, ax & mask)
        elif op == isa.ADD: v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v + ax) & mask
        elif op == isa.SUB: v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v - ax) & mask
        elif op == isa.MUL: v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v * ax) & mask
        elif op == isa.DIV: v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v // ax if ax else 0) & mask
        elif op == isa.MOD: v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v % ax if ax else 0) & mask
        elif op == isa.AND: v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v & ax) & mask
        elif op == isa.OR: v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v | ax) & mask
        elif op == isa.XOR: v = rw(sp) & mask; sp = (sp + 4) & _MASK32; ax = (v ^ ax) & mask
        elif op == isa.SHL:
            # count AS-IS (no 5-bit mask): >= 32 collapses mod 2^32 (SHL -> 0)
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32
            k = ax & _MASK32
            ax = (v << k) & mask if k < 32 else 0
        elif op == isa.SHR:
            v = rw(sp) & mask; sp = (sp + 4) & _MASK32
            _sign = (mask >> 1) + 1
            vs = v - (mask + 1) if v & _sign else v
            k = ax & _MASK32
            ax = (vs >> k) & mask if k < 32 else (mask if vs < 0 else 0)
        elif op in (isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE):
            def _s(x):
                x &= _MASK32
                return x - 0x100000000 if x & 0x80000000 else x
            v = _s(rw(sp)); sp = (sp + 4) & _MASK32; av = _s(ax)
            r = {isa.EQ: v == av, isa.NE: v != av, isa.LT: v < av,
                 isa.GT: v > av, isa.LE: v <= av, isa.GE: v >= av}[op]
            ax = 1 if r else 0
        elif op == isa.LI: ax = rw(ax) & mask
        elif op == isa.LC:
            b = rb(ax); ax = (b - 0x100 if b & 0x80 else b) & mask
        elif op == isa.SI:
            addr = rw(sp); sp = (sp + 4) & _MASK32; ww(addr, ax & mask)
        elif op == isa.SC:
            addr = rw(sp); sp = (sp + 4) & _MASK32; wb(addr, ax & 0xFF)
        elif op == isa.JMP: pc = imm
        elif op == isa.BZ: pc = imm if ax == 0 else pc
        elif op == isa.BNZ: pc = imm if ax != 0 else pc
        elif op == isa.JSR:
            sp = (sp - 4) & _MASK32; ww(sp, (pc) & mask); pc = imm  # pc already +1
        elif op == isa.ENT:
            ww((sp - 4) & _MASK32, bp & _MASK32); sp = (sp - 4) & _MASK32
            bp = sp; sp = (sp - 4 * imm) & _MASK32
        elif op == ADJ_ISA: sp = (sp + 4 * imm) & _MASK32
        elif op == isa.LEV:
            sp = bp; bp = rw(sp); pc = rw(sp + 4); sp = (sp + 8) & _MASK32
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
            for k in range(n): wb(p + k, c)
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
        elif op == isa.NOP: pass
        elif op == isa.HALT or op == 38: break
        else:
            raise NotImplementedError(f"op {isa.NAMES.get(op, op)} in ref trace")
    return ({"pc": pc, "sp": sp & _MASK32, "bp": bp & _MASK32, "ax": ax & mask},
            mem, runner)


def first_divergence(code_a, code_b, stdin, mem_a, mem_b, max_steps=2_000_000):
    """Run two programs step-by-step; return the first step where the register
    state (pc-remapped not possible) or future stdout diverges.  Since pcs are
    not comparable across programs, we compare (ax, sp-relative, step) paths:
    report the step index and both states."""
    ta, tb = [], []
    ra, ma, runa = ref_traced(code_a, max_steps, stdin, mem_a, trace=ta)
    rb_, mb, runb = ref_traced(code_b, max_steps, stdin, mem_b, trace=tb)
    n = min(len(ta), len(tb))
    div = None
    for i in range(n):
        pa, aa, sa, ba = ta[i]
        pb, ab, sb, bb = tb[i]
        if aa != ab or (sa - ba) != (sb - bb):
            div = i
            break
    return {"steps_a": len(ta), "steps_b": len(tb), "first_divergent_step": div,
            "state_a": ta[div] if div is not None and div < len(ta) else None,
            "state_b": tb[div] if div is not None and div < len(tb) else None,
            "trace_a": ta, "trace_b": tb, "regs_a": ra, "regs_b": rb_,
            "stdout_a": bytes(runa.stdout), "stdout_b": bytes(runb.stdout)}
