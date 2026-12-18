#!/usr/bin/env python3
"""build_variant.py SRC OUT [--heap-shift N] [--tail FILE] -- build_interactive_image.py's
compile path, with the heap base moved up by N bytes (heap-shift invariance gate) and/or extra
c4 code appended after the stdlib (debug probes that need __heap_ptr).
*[draft -- AI-written, pending review]*"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "browser_doom"))
import build_interactive_image as B
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--heap-shift", type=int, default=0); ap.add_argument("--tail", default=None)
a = ap.parse_args()
src = Path(a.src).read_text()
std = B.C4_RELEASE / "src" / "compiler" / "stdlib" / "memory.c4"
if not std.exists():
    std = B.C4_RELEASE / "src" / "stdlib" / "memory.c4"
stdlib = std.read_text()
tail = Path(a.tail).read_text() if a.tail else ""
sys.setrecursionlimit(1_000_000)
probe = B.DoomCompiler(); probe.compile(src + "\n" + stdlib + "\n" + tail)
gtop = max((s.value for s in probe.symbols.values() if getattr(s, "sclass", "") == "Glo"), default=0x20000)
heap_base = max((((gtop + 0x10000) + 0xFFFF) & ~0xFFFF), 0x100000) + a.heap_shift
assert "__heap_ptr = 0x20000;" in stdlib
stdlib2 = stdlib.replace("__heap_ptr = 0x20000;", f"__heap_ptr = {hex(heap_base)};")
bytecode, data = B.DoomCompiler().compile(src + "\n" + stdlib2 + "\n" + tail)
code = B.decode(bytecode)
B.write_image(a.out, code, data, B.compute_argc(code))
print(f"heap base {hex(heap_base)} (shift {a.heap_shift})")
