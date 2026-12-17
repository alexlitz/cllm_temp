#!/usr/bin/env python3
"""Straight-line opcode n-grams weighted by execution count: a window starting at PC i
of length n counts count[i] executions if no instruction inside it (after the first) is a
control-flow target and none before the last is a branch.  These are exactly the
executions a peephole fusion of that window would collapse.  *[draft -- AI-written]*"""
import sys, json, struct, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); from analyze import OPN
cb = Path(sys.argv[1]).read_bytes(); counts = struct.unpack(f"<{len(cb)//8}Q", cb)
meta = json.loads(Path(sys.argv[1] + ".json").read_text()); nf = meta["toFrame"] - meta["fromFrame"]
prog = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/aot_e1m1/prog.bin").read_bytes(); n = struct.unpack_from("<I", prog, 0)[0]
ops = [struct.unpack_from("<iI", prog, 4 + 8 * i) for i in range(n)]
tgt = set()
for i, (o, v) in enumerate(ops):
    if o in (2, 3, 4, 5): tgt.add(v)
    if o == 3: tgt.add(i + 1)
BR = {2, 3, 4, 5, 8}
def tok(o, v):
    nm = OPN.get(o, str(o))
    if o == 7: return f"ADJ{v}"
    return nm
total = sum(counts); res = {}
for L in range(2, 9):
    c = collections.Counter()
    for i in range(n - L + 1):
        k = counts[i]
        if not k: continue
        ok = all((i + j) not in tgt for j in range(1, L)) and all(ops[i + j][0] not in BR for j in range(L - 1))
        if ok: c[" ".join(tok(*ops[i + j]) for j in range(L))] += k
    res[L] = [(g, k / nf, k / total) for g, k in c.most_common(25)]
json.dump(res, open(sys.argv[3], "w"), indent=0)
for L in res:
    print(f"--- n={L}")
    for g, pf, sh in res[L][:12]: print(f"  {pf/1e6:7.3f}M/frame {100*sh:5.1f}%  {g}")
