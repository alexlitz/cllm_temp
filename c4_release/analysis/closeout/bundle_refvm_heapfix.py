"""Bundle on the package reference VM with the above_data layout applied to the c4 stdlib heap too.
*[draft — AI-written, pending review]*  docs/CLOSEOUT_2026_12_18.md §2.

Why: `c4_min.onnx_c4.refvm_run --bundle` (job obq-bundle-refvm-fp32-100000, KILLED_MEMORY) applies
abi.layout_above_data, which moves argv and the MALC bump heap (BUMP_CELL) above the data segment.
But the bundle calls `malloc`, and compiler32 links that from the c4 stdlib (stdlib/memory.c4).
That malloc is a separate bump allocator whose pointer `__heap_ptr` starts at the hard-coded 0x20000.
For the bundle, 0x20000 lies inside the 297 KB data segment (0x10000..0x588AC). So the first
allocations (the payload copy IN = malloc(n + 65536) among them) overwrite the payload string
literal while it is being copied. The parse then reads a corrupted bytecode count, and emit() runs
away into fresh cells. Memory grows ~1 M cells/min until the 4 GB cap (diagnosis in the doc).

Fix (loader layout only, no value the program computes): before the run, set the stdlib heap pointer
cell `__heap_ptr` to the above_data heap base (layout_above_data(...)["heap"][1] = 0x1000008). This is
the stdlib's own "already initialised" state, at the same place the layout already puts the MALC heap.
The address of `__heap_ptr` is read from compiler32's symbol table for this exact source.
Everything else is c4_min.onnx_c4.refvm_run unchanged (same arguments, same checks, same PROOF_RESULT).

    python analysis/closeout/bundle_refvm_heapfix.py --bundle --select --kind fp32 --pid 100000 --out X.json
"""
import os
import runpy
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))

from c4vm_minflop import api as PKG, compiler32 as C32  # noqa: E402
from c4vm_minflop.abi import layout_above_data  # noqa: E402

_orig = PKG.compile_c
APPLIED = []


def _heap_ptr_addr(source):
    c = C32.Compiler32()
    try:
        c.compile(source)
        return None                      # no stdlib linked: nothing to move
    except SyntaxError:
        pass
    c = C32.Compiler32()
    c.compile(source + "\n" + (Path(C32.__file__).parent / "stdlib" / "memory.c4").read_text())
    s = c.symbols.get("__heap_ptr")
    return s.value if s is not None and s.sclass == "Glo" else None


def compile_c(source, argv=None, argv_base=None):
    code, mem = _orig(source, argv, argv_base=argv_base)
    if argv_base is not None:            # the above_data layout is in use
        lay = layout_above_data(len(C32.compile_c(source, link_stdlib=True)[1] or []))
        assert lay["argv_base"] == argv_base
        a = _heap_ptr_addr(source)
        if a is not None:
            assert a not in mem
            mem[a] = lay["heap"][1]
            APPLIED.append((hex(a), hex(lay["heap"][1])))
            print(f"[heapfix] stdlib __heap_ptr @ {hex(a)} preset to {hex(lay['heap'][1])}", flush=True)
    return code, mem


PKG.compile_c = compile_c
sys.argv = ["c4_min.onnx_c4.refvm_run", *sys.argv[1:]]
try:
    runpy.run_module("c4_min.onnx_c4.refvm_run", run_name="__main__")
    rc = 0
except SystemExit as e:
    rc = int(e.code or 0)
print(f"[heapfix] applied={APPLIED}", flush=True)
sys.exit(rc)
