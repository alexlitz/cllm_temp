#!/usr/bin/env python3
"""Recompile the E1M1 image source with the same compiler path as
analysis/browser_doom/build_interactive_image.py and dump the function symbol table
(name -> code index of the C4IMG32 image).  Checks that the recompiled code equals the
committed image instruction for instruction, so the addresses are the image's.
*[draft -- AI-written, pending review]*"""
import sys, json, struct, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "browser_doom"))
import build_interactive_image as B  # noqa: E402

img = (HERE.parent.parent / "browser_webgpu/web/doom_interactive_level32.c4img").read_bytes()
n_code = struct.unpack_from("<I", img, 8)[0]
icode = [struct.unpack_from("<bq", img, 32 + 9 * i) for i in range(n_code)]
icode = [((o + 256) % 256, v) for o, v in icode]

src = B._find_src()
srctext = Path(src).read_text()
stdlib = (B.C4_RELEASE / "src" / "stdlib" / "memory.c4").read_text()
sys.setrecursionlimit(1_000_000)
probe = B.DoomCompiler(); probe.compile(srctext + "\n" + stdlib)
gtop = max((s.value for s in probe.symbols.values() if getattr(s, "sclass", "") == "Glo"), default=0x20000)
hb = max(((gtop + 0x10000) + 0xFFFF) & ~0xFFFF, 0x100000)
c = B.DoomCompiler()
bytecode, data = c.compile(srctext + "\n" + stdlib.replace("__heap_ptr = 0x20000;", f"__heap_ptr = {hex(hb)};"))
code = B.decode(bytecode)
same = code == icode
funs = sorted(((s.value, s.name) for s in c.symbols.values() if getattr(s, "sclass", "") == "Fun" and s.value), key=lambda x: x[0])
# static/local functions overwritten in the table: also scan ENT sites (function entries)
ents = [i for i, (o, _) in enumerate(code) if o == 6]
out = {"src": str(src), "codeEqualsImage": same, "n_code": len(code), "functions": [[a, n] for a, n in funs], "entSites": ents}
(HERE / "e1m1_symbols.json").write_text(json.dumps(out))
print(json.dumps({"codeEqualsImage": same, "n": len(code), "nfun": len(funs), "nent": len(ents)}))
