#!/usr/bin/env python3
"""Print the translated code of named functions with per-frame execution counts, and the
call sites (caller function, calls/frame) of named callees.  *[draft -- AI-written]*"""
import sys, json, struct, bisect
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import load_img, translate_map, OPN
cb = Path(sys.argv[1]).read_bytes(); counts = struct.unpack(f"<{len(cb)//8}Q", cb)
meta = json.loads(Path(sys.argv[1] + ".json").read_text()); nf = meta["toFrame"] - meta["fromFrame"]
sym = json.loads((HERE / "e1m1_symbols.json").read_text()); funs = sym["functions"]; starts = [a for a, _ in funs]
code = load_img(); tm = translate_map(code, not meta["signedDivmod"])
# translated ops/imms
prog = Path("/tmp/aot_e1m1/prog.bin").read_bytes(); n = struct.unpack_from("<I", prog, 0)[0]
ops = [struct.unpack_from("<iI", prog, 4 + 8 * i) for i in range(n)]
t_of_src = {}
for t, (s, r) in enumerate(tm):
    t_of_src.setdefault(s, t)
def fn_of_t(t):
    if t >= len(tm): return "helper"
    k = bisect.bisect_right(starts, tm[t][0]) - 1; return funs[k][1]
fstart = {name: t_of_src[a] for a, name in funs}
for name in sys.argv[2:]:
    if name.startswith("@"):
        callee = fstart[name[1:]]; sites = {}
        for t, (o, i) in enumerate(ops):
            if o == 3 and i == callee and counts[t]:
                sites[fn_of_t(t)] = sites.get(fn_of_t(t), 0) + counts[t]
        print(f"== callers of {name[1:]}: " + ", ".join(f"{f} {c/nf:.0f}/frame" for f, c in sorted(sites.items(), key=lambda x: -x[1])))
        continue
    a = fstart[name]; b = a + 1
    while b < n and fn_of_t(b) == name: b += 1
    print(f"== {name} [{a},{b})")
    for t in range(a, b):
        o, i = ops[t]
        if i >= 1 << 31: i -= 1 << 32
        print(f"{t:7d} {counts[t]/nf:12.1f}  {OPN.get(o,o):5s} {i if o in (0,1,2,3,4,5,6,7) else ''}")
