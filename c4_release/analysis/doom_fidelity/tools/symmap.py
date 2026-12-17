#!/usr/bin/env python3
"""symmap.py SRC.c OUT.json -- function name -> code index for a doom_interactive-style source,
compiled exactly as build_interactive_image.py does.  *[draft -- AI-written, pending review]*"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "browser_doom"))
import build_interactive_image as B
src = Path(sys.argv[1]).read_text()
std = B.C4_RELEASE / "src" / "compiler" / "stdlib" / "memory.c4"
if not std.exists():
    std = B.C4_RELEASE / "src" / "stdlib" / "memory.c4"
sys.setrecursionlimit(1_000_000)
probe = B.DoomCompiler(); probe.compile(src + "\n" + std.read_text())
funs = {n: s.value for n, s in probe.symbols.items() if getattr(s, "sclass", "") == "Fun"}
json.dump(funs, open(sys.argv[2], "w"))
print(len(funs), "functions")
