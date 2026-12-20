#!/usr/bin/env python3
"""GPU launches (kernels, copies, memsets) of one profiled chunk, by the innermost evaluator Python function
that issued them, with their GPU time and the GPU idle time just before each (bench_chunks --torchprof
trace).  *[draft -- AI-written, pending review]*
    launch_callers.py TRACE.json"""
import bisect
import collections
import json
import sys

t = json.load(open(sys.argv[1]))
ev = [e for e in t["traceEvents"] if e.get("ph") == "X"]
gpu = sorted([e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")], key=lambda e: e["ts"])
pyf = sorted([e for e in ev if e.get("cat") == "python_function" and "minparam_frames" in e["name"]], key=lambda e: e["ts"])
starts = [f["ts"] for f in pyf]
rt = {e["args"].get("correlation"): e for e in ev if e.get("cat") == "cuda_runtime" and "args" in e}


def enclosing(ts):
    best = None
    for f in pyf[:bisect.bisect_right(starts, ts)]:
        if ts <= f["ts"] + f["dur"] and (best is None or f["dur"] < best["dur"]):
            best = f
    return best["name"].split("minparam_frames/")[-1] if best else "?"


n, dur, idle = collections.Counter(), collections.Counter(), collections.Counter()
end = gpu[0]["ts"]
for e in gpu:
    r = rt.get(e.get("args", {}).get("correlation"))
    k = enclosing(r["ts"]) if r else "?"
    n[k] += 1
    dur[k] += e["dur"]
    idle[k] += max(0.0, e["ts"] - end)
    end = max(end, e["ts"] + e["dur"])
print(f"{len(gpu)} launches, {sum(dur.values()) / 1e3:.1f} ms GPU, {sum(idle.values()) / 1e3:.1f} ms idle before them")
print(" launches   GPU ms  idle ms  caller")
for k, v in n.most_common(40):
    print(f"{v:8d} {dur[k] / 1e3:8.2f} {idle[k] / 1e3:8.2f}  {k}")
