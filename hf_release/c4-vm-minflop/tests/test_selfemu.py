"""Self-emulation gate (depth 2, ISA level): the machine runs a C program that
INTERPRETS the machine's own compiled c4 bytecode.

The emulated program is what the machine's own compiler emits for

    int main() { int s; int i; s = 0; i = 1; while (i < 6) { s = s + i; i = i + 1; } return s; }

(43 packed words, final coordinates, incl. its argc/argv prologue and JSR/ENT
frame — fetched at test time from ``compile_c`` so it can never drift).  The
interpreter implements the machine's own semantics (``isa``): SI stores
``mem[pop()] = ax`` (address popped — c4.c's convention is the reverse), LT is
``pop() < ax``, branch targets are absolute.  It is written in the machine's
own C subset: no arrays (malloc'd words), no bitwise (``% 256`` / ``/ 256``
decode), no break/switch, no init-at-decl, no mid-block declarations.

Byte-exactness = the emulated result (15) matches the reference engine (A),
the machine running the compiled program directly (C), and the machine running
the whole interpreter (B).

    PYTHONHASHSEED=0 python tests/test_selfemu.py           # A + C (fast)
    PYTHONHASHSEED=0 python tests/test_selfemu.py --machine # + B (slow, ~5-10 min CPU)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from c4vm_minflop.api import compile_c, reference_run_c, run_c  # noqa: E402

SRC = ("int main() { int s; int i; s = 0; i = 1; "
       "while (i < 6) { s = s + i; i = i + 1; } return s; }")
EXPECT = 15


def emulated_words():
    instrs, _mem = compile_c(SRC)
    return [int(i.op) | ((int(i.imm) & 0xFFFFFF) << 8) for i in instrs]


def interpreter_source() -> str:
    return _interpreter_source(emulated_words())


def _interpreter_source(words) -> str:
    load = "\n".join(f"    code[{i}] = {w};" for i, w in enumerate(words))
    n = len(words)
    ncode = max(96, 2 * n + 64)
    nstack = max(256, 4 * n)
    nmem = max(2048, 8 * n)
    return f"""
int main() {{
    int *code; int *stack; int *mem;
    int pc; int sp; int bp; int ax; int running; int w; int op; int imm; int t; int r;
    code = malloc({ncode}); stack = malloc({nstack}); mem = malloc({nmem});
{load}
    pc = 0; sp = 128; bp = 128; ax = 0; running = 1;
    while (running == 1) {{
        if (pc > {n}) {{
            running = 0;
        }}
        else {{
            w = code[pc];
            op = w % 256;
            imm = w / 256;
            if (imm > 8388607) {{ imm = imm - 16777216; }}
            pc = pc + 1;
            if (op == 0) {{ ax = bp + imm; }}
            if (op == 1) {{ ax = imm; }}
            if (op == 2) {{ pc = imm; }}
            if (op == 3) {{ sp = sp - 1; stack[sp] = pc; pc = imm; }}
            if (op == 4) {{ if (ax == 0) {{ pc = imm; }} }}
            if (op == 6) {{ sp = sp - 1; stack[sp] = bp; bp = sp; sp = sp - imm; }}
            if (op == 9) {{ ax = mem[ax]; }}
            if (op == 11) {{ t = stack[sp]; sp = sp + 1; mem[t] = ax; }}
            if (op == 13) {{ sp = sp - 1; stack[sp] = ax; }}
            if (op == 19) {{ t = stack[sp]; sp = sp + 1; r = 0; if (t < ax) {{ r = 1; }} ax = r; }}
            if (op == 25) {{ t = stack[sp]; sp = sp + 1; ax = t + ax; }}
            if (op == 26) {{ t = stack[sp]; sp = sp + 1; ax = t - ax; }}
            if (op == 27) {{ t = stack[sp]; sp = sp + 1; ax = t * ax; }}
            if (op == 28) {{ t = stack[sp]; sp = sp + 1; if (ax == 0) {{ ax = 0; }} else {{ ax = t / ax; }} }}
            if (op == 29) {{ t = stack[sp]; sp = sp + 1; if (ax == 0) {{ ax = 0; }} else {{ ax = t % ax; }} }}
            if (op == 17) {{ t = stack[sp]; sp = sp + 1; r = 0; if (t == ax) {{ r = 1; }} ax = r; }}
            if (op == 18) {{ t = stack[sp]; sp = sp + 1; r = 0; if (t != ax) {{ r = 1; }} ax = r; }}
            if (op == 20) {{ t = stack[sp]; sp = sp + 1; r = 0; if (t > ax) {{ r = 1; }} ax = r; }}
            if (op == 21) {{ t = stack[sp]; sp = sp + 1; r = 0; if (t <= ax) {{ r = 1; }} ax = r; }}
            if (op == 22) {{ t = stack[sp]; sp = sp + 1; r = 0; if (t >= ax) {{ r = 1; }} ax = r; }}
            if (op == 38) {{ running = 0; }}
        }}
    }}
    return ax;
}}
"""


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
        words = [int(i.op) | ((int(i.imm) & 0xFFFFFF) << 8)
                 for i in compile_c(src)[0]]
        _ = words  # fetched by interpreter_source via compile_c(SRC) only for SRC
        r = reference_run_c(interpreter_source_for(src))
        assert r.halted and r.exit_code == exp, f"{name} ref: {r.exit_code}"
        d = run_c(src)
        assert d.halted and d.exit_code == exp, f"{name} direct: {d.exit_code}"


def interpreter_source_for(src: str) -> str:
    """interpreter_source() parameterised over the emulated program."""
    instrs, _mem = compile_c(src)
    words = [int(i.op) | ((int(i.imm) & 0xFFFFFF) << 8) for i in instrs]
    return _interpreter_source(words)


def machine_alu_battery():
    """Run the emulator (each ALU program) ON the real machine; returns results."""
    out = []
    for name, src, exp in ALU_PROGRAMS:
        r = run_c(interpreter_source_for(src), max_steps=5_000_000)
        out.append((name, r.exit_code, exp, r.steps, r.halted))
    return out


def test_stage_b_machine_selfemu():
    r = emulator_on_machine()
    assert r.halted and r.exit_code == EXPECT, (
        f"selfemu: {r.exit_code} (steps {r.steps})")


if __name__ == "__main__":
    test_stage_a_reference(); print("A reference-emulator: PASS (15)")
    test_stage_c_machine_direct(); print("C machine-direct:    PASS (15)")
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
