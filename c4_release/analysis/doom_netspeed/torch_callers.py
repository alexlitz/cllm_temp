#!/usr/bin/env python3
"""GPU time of the torch kernels of one profiled chunk by kernel kind and the innermost evaluator Python
frames that launched them (bench_chunks --torchprof trace).  *[draft -- AI-written, pending review]*
    torch_callers.py TRACE.json [N]"""
import bisect
import collections
import json
import sys

t = json.load(open(sys.argv[1]))
ev = [e for e in t["traceEvents"] if e.get("ph") == "X"]
gpu = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
pyf = sorted([e for e in ev if e.get("cat") == "python_function" and "minparam_frames" in e["name"]], key=lambda e: e["ts"])
starts = [f["ts"] for f in pyf]
rt = {e["args"].get("correlation"): e for e in ev if e.get("cat") == "cuda_runtime" and "args" in e}


def stack(ts):
    fs = [f for f in pyf[:bisect.bisect_right(starts, ts)] if ts <= f["ts"] + f["dur"]]
    fs.sort(key=lambda f: f["dur"])
    return " < ".join(f["name"].split("minparam_frames/")[-1][:38] for f in fs[:3])


agg, cnt = collections.Counter(), collections.Counter()
for e in gpu:
    nm = e["name"]
    if nm.startswith(("ns", "st", "unembed")) or " k_" in nm or nm.startswith("void k_"):
        continue
    r = rt.get(e.get("args", {}).get("correlation"))
    k = (nm.replace("void at::native::", "")[:48], stack(r["ts"]) if r else "?")
    agg[k] += e["dur"]
    cnt[k] += 1
for k, v in agg.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 30):
    print(f"{v / 1e3:6.2f} ms {cnt[k]:4d}  {k[1]}   [{k[0]}]")
