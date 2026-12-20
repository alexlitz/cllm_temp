#!/usr/bin/env python3
"""GPU time of the torch (non-custom) kernels of one profiled chunk, by the innermost evaluator Python
function that launched them (bench_chunks --torchprof trace).  *[draft -- AI-written, pending review]*
    kernel_callers.py TRACE.json"""
import collections
import json
import sys

t = json.load(open(sys.argv[1]))
ev = [e for e in t["traceEvents"] if e.get("ph") == "X"]
kern = [e for e in ev if e.get("cat") == "kernel"]
pyf = sorted([e for e in ev if e.get("cat") == "python_function"], key=lambda e: e["ts"])
rt = [e for e in ev if e.get("cat") == "cuda_runtime"]
corr = {e["args"].get("correlation"): e for e in rt if "args" in e}


def enclosing(ts):
    best = None
    for f in pyf:
        if f["ts"] > ts:
            break
        if ts <= f["ts"] + f["dur"] and ("minparam_frames" in f["name"]):
            if best is None or f["dur"] < best["dur"]:
                best = f
    return best["name"].split("minparam_frames/")[-1] if best else "?"


agg = collections.Counter()
custom = 0.0
for e in kern:
    r = corr.get(e.get("args", {}).get("correlation"))
    nm = e["name"]
    if nm.startswith(("ns_", "st6_", "st_")) or " k_" in nm or nm.startswith("void k_"):
        custom += e["dur"]
        continue
    agg[enclosing(r["ts"]) if r else "?"] += e["dur"]
print(f"custom kernels {custom / 1e3:.1f} ms; torch kernels {sum(agg.values()) / 1e3:.1f} ms by caller:")
for n, v in agg.most_common(25):
    print(f"{v / 1e3:7.2f} ms  {n}")
