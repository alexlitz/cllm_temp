#!/usr/bin/env python3
"""Per-function steps/frame on the base translation and on the mx program (frames 1-11 of E1M1),
with calls/frame and steps per call.  *[draft -- AI-written, pending review]*
usage: function_table.py base_counts.bin[.gz] mx_counts.bin mxmap.bin out.json"""
import sys, json, struct, gzip, bisect, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import load_img, translate_map
def rd(p):
    b = gzip.open(p).read() if p.endswith(".gz") else open(p, "rb").read()
    return struct.unpack(f"<{len(b)//8}Q", b)
cb, cm = rd(sys.argv[1]), rd(sys.argv[2])
mb = open(sys.argv[3], "rb").read(); mp = struct.unpack(f"<{len(mb)//4}I", mb)
nf = 11
sym = json.loads((HERE / "e1m1_symbols.json").read_text()); funs = sym["functions"]
code = load_img(); tm = translate_map(code, True)
t_of_src = {}
for t, (s_, r) in enumerate(tm):
    t_of_src.setdefault(s_, t)
starts = sorted(t_of_src[a] for a, _ in funs)
names = {t_of_src[a]: n for a, n in funs}
nb = len(tm)
def fn_base(t):
    if t >= nb: return "__sdiv/__smod helper"
    k = bisect.bisect_right(starts, t) - 1
    return names[starts[k]]
mstarts = sorted(set(mp[t] for t in starts))
mnames = {}
for t in starts:
    mnames.setdefault(mp[t], names[t])
nm = mp[nb]
def fn_mx(t):
    if t >= nm: return "__sdiv/__smod helper"
    k = bisect.bisect_right(mstarts, t) - 1
    return mnames[mstarts[k]]
B = collections.Counter(); M = collections.Counter(); calls = collections.Counter()
for t, c in enumerate(cb):
    if c:
        B[fn_base(t)] += c
for t, c in enumerate(cm):
    if c:
        M[fn_mx(t)] += c
for t in starts:
    calls[names[t]] += cb[t]          # entries (ENT executions) per frame
tb, tmx = sum(B.values()), sum(M.values())
rows = []
for f, c in B.most_common(25):
    rows.append({"fn": f, "baseStepsPerFrame": c / nf, "baseShare": c / tb, "callsPerFrame": calls[f] / nf,
                 "baseStepsPerCall": c / calls[f] if calls[f] else None, "mxStepsPerFrame": M[f] / nf,
                 "mxOverBase": M[f] / c if c else None})
out = {"baseStepsPerFrame": tb / nf, "mxStepsPerFrame": tmx / nf, "functions": rows}
json.dump(out, open(sys.argv[4], "w"), indent=1)
print(f"base {tb/nf/1e6:.3f}M/frame, mx {tmx/nf/1e6:.3f}M/frame")
for r in rows:
    print(f"{r['fn']:26s} {r['baseStepsPerFrame']/1e6:7.3f}M {100*r['baseShare']:5.1f}%  calls/frame {r['callsPerFrame']:9.0f}  steps/call {r['baseStepsPerCall'] or 0:9.0f}  mx {r['mxStepsPerFrame']/1e6:7.3f}M ({r['mxOverBase'] or 0:.2f}x)")
