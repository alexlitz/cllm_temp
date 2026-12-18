"""Self-host gate (SLOW, ~8 min on CPU): the machine compiles C with its own
system-prompt compiler and the bytecode is IDENTICAL to the host compiler's.

Measured 2026-11-19 on 'int main(){ return 6*7; }': 19,815 machine steps,
463 s CPU, bytecode == host (packed words [1537, 13, 1793, 27, 38]), and the
machine-compiled program runs to exit 42.

    PYTHONHASHSEED=0 python tests/test_selfhost.py     # or pytest -m slow
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from c4vm_minflop_mixed import compiler32 as C                    # noqa: E402
from c4vm_minflop_mixed.api import (                              # noqa: E402
    compile_on_machine, link_stdlib, run_program)

SRC = "int main(){ return 6*7; }"


def test_selfhost_bytecode_identical():
    words, data, r = compile_on_machine(SRC, max_steps=200_000)
    assert r.halted, f"on-machine cc did not halt ({r.steps} steps)"
    raw, _data = C.compile_c(link_stdlib(SRC), link_stdlib=False)
    assert [int(w) for w in raw] == [int(w) for w in words], (
        "machine compiler output differs from host compiler")
    rr = run_program([int(w) for w in words], [int(b) for b in data],
                     max_steps=100_000)
    assert rr.halted and rr.exit_code == 42, f"compiled program: {rr.exit_code}"


if __name__ == "__main__":
    test_selfhost_bytecode_identical()
    print("SELFHOST PASS")
