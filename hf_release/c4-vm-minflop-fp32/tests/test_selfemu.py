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
from c4vm_minflop_fp32.api import compile_c, reference_run_c, run_c  # noqa: E402

SRC = ("int main() { int s; int i; s = 0; i = 1; "
       "while (i < 6) { s = s + i; i = i + 1; } return s; }")
EXPECT = 15


def emulated_words():
    instrs, _mem = compile_c(SRC)
    return [int(i.op) | ((int(i.imm) & 0xFFFFFF) << 8) for i in instrs]


def interpreter_source() -> str:
    words = emulated_words()
    load = "\n".join(f"    code[{i}] = {w};" for i, w in enumerate(words))
    n = len(words)
    return f"""
int main() {{
    int *code; int *stack; int *mem;
    int pc; int sp; int bp; int ax; int running; int w; int op; int imm; int t; int r;
    code = malloc(80); stack = malloc(128); mem = malloc(1024);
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
        print("SELF-EMULATION PASS")
