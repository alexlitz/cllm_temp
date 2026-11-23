"""Self-emulation gates (ISA level): the machine runs a C program that
INTERPRETS the machine's own compiled bytecode.

Depth 2: machine runs E1 = emulator(SRC).  Depth 3: machine runs
E2 = emulator(E1) — the emulator interpreting the emulator interpreting SRC.

The emulator is a complete interpreter of the compiler ABI
(``abi.ref_trace_compiler_abi`` semantics): one address-keyed value-per-slot
memory for data segment + heap + stack, separate op/imm tables (full 32-bit
immediates), and every opcode its own compiled form uses, so it can interpret
itself.  Written in the machine's C subset: no arrays (malloc'd pointers), no
bitwise, no break/switch/for, declarations at block top, ``0 - x`` negatives.
Store convention: ``SI: mem[pop()] = ax``.

Why depth 3 used to fail (exit 0, then garbage): the earlier emulator handled 21
opcodes but its own compiled form also needs ADJ/BNZ/LC/LEV/NOP/SC (stdlib
malloc + function frames); it kept the stack and memory in two unrelated
arrays (so args read through LEA+LI missed the pushed values), ignored the
data segment (mem_init), and packed ``op | imm<<8`` words that truncate any
immediate >= 2^24.

Measured 2026-11-23 on the fp64 machine (CPU, 1 thread, loaded host):
  depth 2  SRC: exit 15, 14,716 machine steps (= reference step count), 33 s
  depth 2  ALU battery: div 14 / mod 2 / subneg 4294967294 / mul 83810205 /
           cmp 2 — all equal, 2,712-4,732 steps each
  depth 3  SRC: exit 15, 1,437,850 machine steps (= reference step count),
           about 55 min; log tests/selfemu_depth3_machine_2026_11_23.log
  depth 3  ALU battery: equal on the REFERENCE engine only (machine not run)

    PYTHONHASHSEED=0 python tests/test_selfemu.py                   # A C D E-reference (fast)
    PYTHONHASHSEED=0 python tests/test_selfemu.py --depth3-machine  # + depth 3 on the machine
    PYTHONHASHSEED=0 python tests/test_selfemu.py --machine         # + depth 2 on the machine
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from c4vm_minflop.api import compile_c, reference_run_c, run_c  # noqa: E402

SRC = ("int main() { int s; int i; s = 0; i = 1; "
       "while (i < 6) { s = s + i; i = i + 1; } return s; }")
EXPECT = 15


# --------------------------------------------------------------------------- #
# The emulator: a COMPLETE interpreter of the machine's compiler-ABI bytecode
# (the semantics of ``abi.ref_trace_compiler_abi``), written in the machine's own
# C subset.  One address-keyed memory (value-per-slot, like the machine's CAM)
# holds data segment, heap and stack; op and imm live in separate tables so
# full 32-bit immediates survive (the earlier packed ``op | imm<<8`` words lost
# every immediate >= 2^24, e.g. the emulator's own 16777216 literal).
#
# It handles every opcode its OWN compiled form contains (IMM LEA PSH LI LC SI SC
# ADD SUB MUL DIV MOD cmp x6 JMP BZ BNZ JSR ENT ADJ LEV NOP HALT), so it can
# interpret itself: depth 3.  An opcode outside that set stops the run with
# AX = -777 instead of being silently skipped.
# --------------------------------------------------------------------------- #
HEAP_BASE = 0x30008            # nibble_runtime.HEAP_BASE (the stdlib bump allocator)
LEAF_TOP = 0x19000             # address-space top for a malloc-free program
STACK_SLACK = 0x2000           # bytes of stack room above the emulator's heap


def _lit(v: int) -> str:
    """A signed 32-bit C literal in the subset (no unary minus: ``0 - x``)."""
    v &= 0xFFFFFFFF
    if v >= 0x80000000:
        v -= 0x100000000
    return str(v) if v >= 0 else f"(0 - {-v})"


_CMP = {17: "==", 18: "!=", 19: "<", 20: ">", 21: "<=", 22: ">="}
_POP = "t = mem[sp]; sp = sp + 4;"
# dispatch order = measured opcode frequency of the compiled emulator itself
_BODIES = [
    (13, "sp = sp - 4; mem[sp] = ax;"),                               # PSH
    (0,  "ax = bp + 4 * imm;"),                                       # LEA
    (1,  "ax = imm;"),                                                # IMM
    (9,  "ax = mem[ax];"),                                            # LI
    (11, _POP + " mem[t] = ax;"),                                     # SI
    (25, _POP + " ax = t + ax;"),                                     # ADD
    (27, _POP + " ax = t * ax;"),                                     # MUL
    (4,  "if (ax == 0) { pc = imm; }"),                               # BZ
    (17, None), (8, "sp = bp; bp = mem[sp]; pc = mem[sp + 4]; sp = sp + 8;"),  # EQ, LEV
    (26, _POP + " ax = t - ax;"),                                     # SUB
    (2,  "pc = imm;"),                                                # JMP
    (6,  "sp = sp - 4; mem[sp] = bp; bp = sp; sp = sp - 4 * imm;"),   # ENT
    (3,  "sp = sp - 4; mem[sp] = pc; pc = imm;"),                     # JSR
    (21, None), (19, None), (20, None), (18, None), (22, None),       # LE LT GT NE GE
    (7,  "sp = sp + 4 * imm;"),                                       # ADJ
    (10, "b = mem[ax] % 256; if (b >= 128) { b = b - 256; } ax = b;"),  # LC
    (28, _POP + " if (ax == 0) { ax = 0; } else { ax = t / ax; }"),   # DIV
    (29, _POP + " if (ax == 0) { ax = 0; } else { ax = t % ax; }"),   # MOD
    (12, _POP + " mem[t] = ax % 256;"),                               # SC
    (5,  "if (ax != 0) { pc = imm; }"),                               # BNZ
    (39, "t = 0;"),                                                   # NOP
    (38, "running = 0;"),                                             # HALT
]


def _dispatch() -> str:
    out = "{ running = 0; ax = 0 - 777; }"                # unhandled opcode: fail loudly
    for k, body in reversed(_BODIES):
        if body is None:
            body = _POP + f" r = 0; if (t {_CMP[k]} ax) {{ r = 1; }} ax = r;"
        out = f"if (op == {k}) {{ {body} }} else {{ {out} }}"
    return out


def interpreter_for_code(instrs, mem_init, top: int):
    """(source, needed_top): the emulator for compiled ``instrs``/``mem_init`` with
    emulated address space [0, top]; ``needed_top`` = the address-space top a host
    emulator must give THIS emulator (its heap end + stack slack)."""
    n = len(instrs)
    load = []
    for i, ins in enumerate(instrs):
        if int(ins.op) != 0:
            load.append(f"    cop[{i}] = {int(ins.op)};")
        if int(ins.imm) & 0xFFFFFFFF:
            load.append(f"    cimm[{i}] = {_lit(int(ins.imm))};")
    for a in sorted(mem_init or {}):
        if int(mem_init[a]) & 0xFFFFFFFF:
            load.append(f"    mem[{int(a)}] = {_lit(int(mem_init[a]))};")
    ncode = 4 * (n + 8)
    nmem = 4 * (top + 8)
    src = f"""
int main() {{
    int *cop; int *cimm; int *mem;
    int pc; int sp; int bp; int ax; int running; int op; int imm; int t; int r; int b;
    cop = malloc({ncode}); cimm = malloc({ncode}); mem = malloc({nmem});
{chr(10).join(load)}
    pc = 0; sp = {top}; bp = {top}; ax = 0; running = 1;
    while (running == 1) {{
        if (pc < 0) {{ running = 0; }} else {{ if (pc >= {n}) {{ running = 0; }} else {{
            op = cop[pc]; imm = cimm[pc]; pc = pc + 1;
            {_dispatch()}
        }} }}
    }}
    return ax;
}}
"""
    heap_end = HEAP_BASE + 2 * ncode + nmem
    needed = (heap_end + STACK_SLACK + 0xFFF) // 0x1000 * 0x1000
    return src, needed


def interpreter_source_for(src: str, top: int = LEAF_TOP):
    """Emulator source for C program ``src`` (must fit address space ``top``)."""
    instrs, mem_init = compile_c(src)
    return interpreter_for_code(instrs, mem_init, top)[0]


def interpreter_source() -> str:
    return interpreter_source_for(SRC)


def depth3_source():
    """The emulator interpreting the emulator interpreting ``SRC``.  Returns
    (source, needed_top); needed_top must fit under the machine's STACK_TOP."""
    e1, top2 = interpreter_for_code(*compile_c(SRC), LEAF_TOP)
    return interpreter_for_code(*compile_c(e1), top2)


def emulator_on_machine():
    """Compile the interpreter, then run it ON the real machine (run_c plumbing)."""
    return run_c(interpreter_source(), max_steps=5_000_000)


def test_stage_a_reference():
    r = reference_run_c(interpreter_source())
    assert r.halted and r.exit_code == EXPECT, f"reference: {r.exit_code}"


def test_stage_c_machine_direct():
    r = run_c(SRC)
    assert r.halted and r.exit_code == EXPECT, f"direct: {r.exit_code}"


ALU_PROGRAMS = [
    ("div", "int main() { int a; int b; a = 100; b = 7; return a / b; }", 14),
    ("mod", "int main() { int a; int b; a = 100; b = 7; return a % b; }", 2),
    ("subneg", "int main() { int a; int b; a = 5; b = 7; return a - b; }", 4294967294),
    ("mul", "int main() { int a; int b; a = 12345; b = 6789; return a * b; }", 83810205),
    ("cmp", "int main() { int a; a = 0; if (100 > 7) { a = a + 1; } if (3 == 3) { a = a + 1; } return a; }", 2),
]


def test_stage_d_alu_battery():
    """The emulator also interprets the full ALU op set (DIV/MOD/SUB/MUL/cmp),
    byte-exact vs reference and direct, incl. a two's-complement negative."""
    for name, src, exp in ALU_PROGRAMS:
        r = reference_run_c(interpreter_source_for(src))
        assert r.halted and r.exit_code == exp, f"{name} ref: {r.exit_code}"
        d = run_c(src)
        assert d.halted and d.exit_code == exp, f"{name} direct: {d.exit_code}"


def machine_alu_battery():
    """Run the emulator (each ALU program) ON the real machine; returns results."""
    out = []
    for name, src, exp in ALU_PROGRAMS:
        r = run_c(interpreter_source_for(src), max_steps=5_000_000)
        out.append((name, r.exit_code, exp, r.steps, r.halted))
    return out


def test_stage_e_depth3_reference():
    """Depth 3 on the reference engine: emulator(emulator(SRC)) == 15."""
    from c4vm_minflop.abi import STACK_TOP
    src, needed = depth3_source()
    assert needed <= STACK_TOP, (needed, STACK_TOP)
    r = reference_run_c(src, max_steps=200_000_000)
    assert r.halted and r.exit_code == EXPECT, f"depth-3 reference: {r.exit_code}"


def depth3_on_machine():
    return run_c(depth3_source()[0], max_steps=200_000_000)


def test_stage_b_machine_selfemu():
    r = emulator_on_machine()
    assert r.halted and r.exit_code == EXPECT, (
        f"selfemu: {r.exit_code} (steps {r.steps})")


if __name__ == "__main__":
    test_stage_a_reference(); print("A reference-emulator: PASS (15)")
    test_stage_c_machine_direct(); print("C machine-direct:    PASS (15)")
    test_stage_d_alu_battery(); print("D ALU battery (reference-emulator + machine-direct): PASS")
    test_stage_e_depth3_reference(); print("E depth-3 reference: PASS (15)")
    if "--depth3-machine" in sys.argv:
        r = depth3_on_machine()
        print(f"E depth-3 MACHINE:   exit={r.exit_code} steps={r.steps} "
              f"halted={r.halted}", flush=True)
        assert r.exit_code == EXPECT and r.halted
        print("DEPTH-3 SELF-EMULATION PASS")
    if "--machine" in sys.argv:
        r = emulator_on_machine()
        print(f"B machine-selfemu:   exit={r.exit_code} steps={r.steps} "
              f"halted={r.halted}")
        assert r.exit_code == EXPECT and r.halted
        print("SELF-EMULATION PASS (loop program)")
        for name, got, exp, steps, halted in machine_alu_battery():
            ok = halted and got == exp
            print(f"D machine-selfemu {name:7s}: exit={got} want={exp} "
                  f"steps={steps} {'PASS' if ok else 'FAIL'}")
            assert ok, name
        print("SELF-EMULATION PASS (ALU battery)")
