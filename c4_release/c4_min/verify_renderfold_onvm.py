#!/usr/bin/env python3
"""verify_renderfold_onvm.py -- AUTHORITATIVE on-VM byte-exact oracle for the LEAF
render-fold macro-ops FIXEDMUL / FIXEDDIV (the fixed-point math the gameplay render
calls thousands of times per frame).

This is the perfect-speculation verification for a leaf fold: it compiles the EXACT
ported ``FixedMul`` / ``FixedDiv2`` / ``FixedDiv`` C bodies with the c4_release
``src.compiler`` (the SAME compiler the whole Doom image uses), runs each on a fresh
``c4vm32`` over a battery of operand cases, and asserts the VM's returned AX equals
the native :func:`doom_render_fold.fixed_mul` / ``fixed_div2`` / ``fixed_div``.  If
the compiled routine AS IT RUNS ON THE VM == the native macro-op for every case,
folding the routine to one native step is byte-exact -- exactly the equivalence
``verify_drawcol_onvm.py`` proves for the fill loops.

The battery targets the fixed-point edges: sign combinations, the 16.16 fractional
boundary, the ``abs(a)>>14 >= abs(b)`` overflow guard (FixedDiv), INT_MIN/MAX,
zero, and 4,000 randomized real-magnitude operands (view/scale/tangent-sized) so a
sign/shift/mask bug cannot hide.

Run:  PYTHONHASHSEED=0 python3 verify_renderfold_onvm.py
``doom_run.c`` / ``c4vm32.py`` are NOT modified.
"""
from __future__ import annotations

import importlib.util
import os
import random
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
# c4_release root = the parent of the c4_min dir this file lives in (worktree-local,
# so the byte-exact verify is self-contained on this branch); fall back to the
# canonical checkout if the local src/ is absent.
_C4_RELEASE = _HERE.parent
if not (_C4_RELEASE / "src" / "compiler.py").exists():
    _C4_RELEASE = Path("/home/alexlitz/Documents/misc/c4_release/c4_release")
sys.path.insert(0, str(_C4_RELEASE))
sys.path.insert(0, str(_HERE))

import c4vm32 as c4vm             # noqa: E402
import doom_render_fold as RF     # noqa: E402
from src.compiler import Compiler  # noqa: E402

_MASK = 0xFFFFFFFF

# The EXACT ported bodies (doom_run.c), driven by globals so no image is needed.
_FIXEDMUL_C = """
int g_a, g_b;
int FixedMul ( int a, int b )
{
    int ah; int al; int bh; int bl; int r;
    ah = a >> 16; al = a & 65535;
    bh = b >> 16; bl = b & 65535;
    r = (ah * bh) << 16;
    r = r + ah * bl + bh * al;
    r = r + (((al * bl) >> 16) & 65535);
    return r;
}
int run() { return FixedMul(g_a, g_b); }
int main() { return 0; }
"""

_FIXEDDIV2_C = """
int g_a, g_b;
int FixedDiv2 ( int a, int b )
{
    int neg; int q; int rem; int i; int bit; int bb; int fr; int fb;
    neg = 0;
    if (a < 0) { a = 0 - a; neg = neg + 1; }
    if (b < 0) { b = 0 - b; neg = neg + 1; }
    bb = b & 0xFFFFFFFF;
    q = 0; rem = 0; i = 47;
    while (i >= 0) {
        if (i >= 16) { bit = (a >> (i - 16)) & 1; } else { bit = 0; }
        rem = ((rem << 1) | bit) & 0xFFFFFFFF;
        q = (q << 1) & 0xFFFFFFFF;
        fr = (rem ^ 0x80000000) & 0xFFFFFFFF;
        fb = (bb  ^ 0x80000000) & 0xFFFFFFFF;
        if (fr >= fb) { rem = (rem - bb) & 0xFFFFFFFF; q = (q | 1) & 0xFFFFFFFF; }
        i = i - 1;
    }
    q = q & 0xFFFFFFFF;
    if ((neg & 1) == 1) { q = (0 - q) & 0xFFFFFFFF; }
    return q;
}
int run() { return FixedDiv2(g_a, g_b); }
int main() { return 0; }
"""

_FIXEDDIV_C = """
int g_a, g_b;
int abs(int x) { if (x < 0) return 0 - x; return x; }
int FixedDiv2 ( int a, int b )
{
    int neg; int q; int rem; int i; int bit; int bb; int fr; int fb;
    neg = 0;
    if (a < 0) { a = 0 - a; neg = neg + 1; }
    if (b < 0) { b = 0 - b; neg = neg + 1; }
    bb = b & 0xFFFFFFFF;
    q = 0; rem = 0; i = 47;
    while (i >= 0) {
        if (i >= 16) { bit = (a >> (i - 16)) & 1; } else { bit = 0; }
        rem = ((rem << 1) | bit) & 0xFFFFFFFF;
        q = (q << 1) & 0xFFFFFFFF;
        fr = (rem ^ 0x80000000) & 0xFFFFFFFF;
        fb = (bb  ^ 0x80000000) & 0xFFFFFFFF;
        if (fr >= fb) { rem = (rem - bb) & 0xFFFFFFFF; q = (q | 1) & 0xFFFFFFFF; }
        i = i - 1;
    }
    q = q & 0xFFFFFFFF;
    if ((neg & 1) == 1) { q = (0 - q) & 0xFFFFFFFF; }
    return q;
}
int FixedDiv ( int a, int b )
{
    if ( (abs(a)>>14) >= abs(b))
        return (a^b)<0 ? ((0 - 2147483647 - 1)) : (2147483647);
    return FixedDiv2 (a,b);
}
int run() { return FixedDiv(g_a, g_b); }
int main() { return 0; }
"""


def _compile(src: str):
    c = Compiler()
    code, data = c.compile(src)
    tuples = [(w & 0xFF, (w >> 8) & 0xFFFFFFFF) for w in code]
    return tuples, data, c.symbols


def _make_vm(code_t, data, syms):
    """Build ONE persistent VM (256 MB mem) reused across the whole battery -- a
    fresh VM per case would re-alloc 256 MB thousands of times (minutes -> seconds).
    The trampoline (JSR run(); EXIT) is appended once; each case just rewrites the
    two operand globals and resets PC/SP/BP/AX."""
    full = list(code_t)
    ti = len(full)
    entry = syms["run"].value
    full += [(c4vm.JSR, entry), (c4vm.EXIT, 0)]
    vm = c4vm.C4VM32(full, data, stdin=b"")
    vm.code = full
    vm._ti = ti
    return vm


def _run_on_vm(vm, syms, a, b):
    """Seed g_a/g_b, JSR run(), return AX (the routine's 32-bit result).  Reuses the
    persistent VM: reset the machine regs, rewrite the operand globals, run."""
    vm.ax = 0
    vm.sp = c4vm.STACK_TOP
    vm.bp = c4vm.STACK_TOP
    vm.pc = vm._ti * 8
    vm.cycle = 0
    vm.halted = False
    for name, val in (("g_a", a), ("g_b", b)):
        adr = syms[name].value
        vm.mem[adr:adr + 4] = (val & _MASK).to_bytes(4, "little")
    vm.run(max_cycles=200_000)         # 48-iter bit loop is ~4.5k steps; ample slack
    return vm.ax & _MASK


def _battery():
    """(a, b) edge cases + randomized real-magnitude operands."""
    FRAC = 1 << 16
    edges = [
        (0, 1), (1, 1), (-1, 1), (1, -1), (-1, -1),
        (FRAC, FRAC), (-FRAC, FRAC), (FRAC, -FRAC),
        (3 * FRAC, 2 * FRAC), (0x7FFFFFFF, 2), (-0x80000000, 2),
        (0x12345678, 0x0000ABCD), (-14680064, 65536),   # a real viewx-scale
        (2686976, 40000), (1073741824, 3),               # ANG90-ish, small b
        (0x40000000, 0x00010000), (65535, 65535),
        (0x00010000, 0x00000001), (0x7FFFFFFF, 0x7FFFFFFF),
        (-2147483648, -1), (12345, 0),                   # b==0 (div-guard path)
        (100000, 7), (-100000, 7), (100000, -7),
        (0x0000FFFF, 0x0000FFFF), (0x00FF00FF, 0x00F00F00),
    ]
    rng = random.Random(0)
    rand = []
    for _ in range(4000):
        a = rng.randint(-(1 << 31), (1 << 31) - 1)
        b = rng.randint(-(1 << 31), (1 << 31) - 1)
        rand.append((a, b))
    # a spread of real fixed-point magnitudes too
    for _ in range(1000):
        a = rng.randint(-(1 << 24), (1 << 24))
        b = rng.randint(1, 1 << 20) * (1 if rng.random() < 0.5 else -1)
        rand.append((a, b))
    return edges + rand


def verify_op(name, src, native):
    code_t, data, syms = _compile(src)
    vm = _make_vm(code_t, data, syms)
    checked = 0; fails = 0; detail = []
    for (a, b) in _battery():
        # FixedDiv2 / FixedMul both have their own b==0 behavior; the compiled body
        # is the oracle either way (we compare VM vs native, not vs a math ideal).
        got = _run_on_vm(vm, syms, a, b)
        ref = native(a, b) & _MASK
        checked += 1
        if got != ref:
            fails += 1
            if len(detail) < 12:
                detail.append((a, b, hex(got), hex(ref)))
    return checked, fails, detail


def main():
    print("compiling isolated FixedMul / FixedDiv2 / FixedDiv bodies + running on "
          "c4vm32 ...", flush=True)
    total_fail = 0
    for name, src, native in (
        ("FIXEDMUL == FixedMul", _FIXEDMUL_C, RF.fixed_mul),
        ("FIXEDDIV == FixedDiv2", _FIXEDDIV2_C, RF.fixed_div2),
        ("FIXEDDIV(guard) == FixedDiv", _FIXEDDIV_C, RF.fixed_div),
    ):
        checked, fails, detail = verify_op(name, src, native)
        total_fail += fails
        status = "BYTE-EXACT" if fails == 0 else f"{fails} FAIL"
        print(f"  {name:32s} checked {checked:>5} / {status}", flush=True)
        for d in detail:
            print(f"      MISMATCH a={d[0]} b={d[1]} vm={d[2]} native={d[3]}",
                  flush=True)
    if total_fail:
        print("  RENDER-FOLD LEAF OPS: NOT byte-exact", flush=True)
        sys.exit(1)
    print("  ALL leaf render-fold ops byte-identical: compiled body == native "
          "macro-op (FIXEDMUL / FIXEDDIV).", flush=True)


if __name__ == "__main__":
    main()
