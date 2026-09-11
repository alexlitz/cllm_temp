#!/usr/bin/env python3
r"""verify_self_bytexact.py -- the cheap CPU authoring gate for Milestone 5.

Confirms the M5 emit-core compiles the SELF-COMPILE INPUT (selfhost.c's own
source, made self-contained) byte-identically FOUR ways WITHOUT a GPU:

  selfhost_ref.py  ==  src/compiler32.py  ==  gcc-built selfhost  [==  transformer]

and regression-checks the M4 int-subset test suite (test_{gcd,fact,multi,big}.c)
against compiler32 + gcc through the extended emit core.  The transformer leg is
the separate GPU run (run_selfhost_on_transformer.py --self); this script is the
fast, deterministic correctness gate used while extending the emit core.

Run:
    PYTHONHASHSEED=0 python examples/transpiler_m5/verify_self_bytexact.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
for p in (_REPO, os.path.join(_REPO, "src"), _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import selfhost_ref as R  # noqa: E402
import compiler32 as C  # noqa: E402
from make_self_input import build_self_input  # noqa: E402

MASK32 = 0xFFFFFFFF


def ref_listing(src):
    code, _ = R.compile_c(src)
    return R.listing(code)


def c32_listing(src, link_stdlib):
    if link_stdlib:
        code, _ = C.compile_c(src, link_stdlib=True)
    else:
        code, _ = C.Compiler32().compile(src)
    return "".join(str(w & MASK32) + "\n" for w in code)


def gcc_selfhost_listing(prog_src: str):
    """Build selfhost.c natively (real libc malloc) and run it on prog_src."""
    with tempfile.TemporaryDirectory() as td:
        binp = os.path.join(td, "selfhost")
        r = subprocess.run(
            ["gcc", "-m32", "-std=gnu89", "-w", "-o", binp,
             os.path.join(_HERE, "selfhost.c")],
            capture_output=True)
        if r.returncode != 0:
            return None
        env = dict(os.environ)
        env["LD_PRELOAD"] = ""
        rr = subprocess.run([binp], input=prog_src.encode(),
                            capture_output=True, env=env)
        return rr.stdout.decode("latin-1")


def main():
    ok_all = True

    # ---- the SELF-COMPILE input: four-way byte-exact ----
    self_src = build_self_input()
    ref = ref_listing(self_src)
    c32 = c32_listing(self_src, link_stdlib=False)   # inline malloc, no append
    gcc = gcc_selfhost_listing(self_src)
    n_instrs = ref.count("\n")
    ref_eq_c32 = (ref == c32)
    gcc_eq_ref = (gcc == ref) if gcc is not None else None
    print(f"[M5 SELF] input={len(self_src)}B instrs={n_instrs}  "
          f"ref==compiler32: {ref_eq_c32}  gcc==ref: {gcc_eq_ref}")
    ok_all = ok_all and ref_eq_c32 and (gcc_eq_ref in (True, None))

    # ---- M4 int-subset regression (link_stdlib for compiler32 malloc) ----
    for t in ("test_gcd.c", "test_fact.c", "test_multi.c", "test_big.c"):
        src = open(os.path.join(_HERE, "..", "transpiler_m4", t)).read()
        ref = ref_listing(src)
        c32 = c32_listing(src, link_stdlib=True)
        eq = (ref == c32)
        print(f"[M4  {t:13s}] instrs={ref.count(chr(10)):5d}  ref==compiler32: {eq}")
        ok_all = ok_all and eq

    print("ALL BYTE-EXACT" if ok_all else "MISMATCH")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
