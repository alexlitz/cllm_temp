#!/usr/bin/env python3
"""progress.py OUT_A [OUT_B]  -- the per-frame lines of running `e1m1_faithful ref` logs: frames so far, distinct
frames, input rows by frame; with two logs, how many common frames have the same sha256.
*[draft -- AI-written, pending review]*"""
import json
import sys


def rd(p):
    out = []
    for ln in open(p):
        if ln.startswith('{"frame"'):
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    return out


logs = [rd(p) for p in sys.argv[1:3]]
for p, a in zip(sys.argv[1:], logs):
    eq = [x["equal"] for x in a if x["equal"] is not None]
    print(p.split("/")[-1], "frames", len(a), "distinct", len({x["sha256"] for x in a}), "rows", a[-1]["n_input"],
          "left", 2097151 - a[-1]["n_input"], "| vs want:", f"{sum(eq)}/{len(eq)}" if eq else "-")
    marks = [k for k in (0, 1, 100, 500, 1000, 2000, 2491, 3000, 4000, 6000, 10000, 15000, 20000, 30000, 40000, 50000, 63000, 70000)
             if k < len(a)]
    print("   rows at frame:", ", ".join(f"{k}: {a[k]['n_input']}" for k in marks))
    if len(a) > 2000:
        k0 = len(a) - 1001
        print(f"   last 1000 frames: {(a[-1]['n_input'] - a[k0]['n_input']) / 1000:.2f} rows per frame")
if len(logs) == 2:
    n = min(len(logs[0]), len(logs[1]))
    same = sum(logs[0][i]["sha256"] == logs[1][i]["sha256"] for i in range(n))
    bad = [i for i in range(n) if logs[0][i]["sha256"] != logs[1][i]["sha256"]][:10]
    print("common frames", n, "identical", same, "first differing", bad)
