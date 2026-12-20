#!/usr/bin/env python3
"""summarise bench_chunks.py --prof output (per-chunk ms by part). *[draft — AI-written, pending review]*"""
import json, sys
r = json.loads([l for l in sys.stdin if l.startswith("{")][-1])
p = r["prof"]; n = r["tokens"] / int(sys.argv[1]) if len(sys.argv) > 1 else 1
tot = sum(p.values())
print("tok/s (timers on)", r["tok_s"], " per-chunk ms total", round(tot / n * 1000, 1))
grp = {}
for k, v in p.items():
    if k.startswith("ffn"):
        li = int(k[3:]); g = "ffn<=19" if li <= 19 else ("ffn21-217 (step)" if li < 218 else "ffn219+")
    else:
        g = k
    grp[g] = grp.get(g, 0) + v
for k, v in sorted(grp.items(), key=lambda kv: -kv[1]):
    print(f"{k:20s} {v / n * 1000:7.1f}")
