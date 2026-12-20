#!/usr/bin/env python3
"""GPU idle gaps of one profiled chunk (bench_chunks --torchprof trace): total kernel time, the idle time
between kernels, and the CPU operations running when each large gap starts.  *[draft -- AI-written, pending review]*
    gaps.py TRACE.json"""
import json, sys, collections
t = json.load(open(sys.argv[1]))
ev = [e for e in t["traceEvents"] if e.get("ph") == "X"]
gpu = sorted([e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")], key=lambda e: e["ts"])
cpu = [e for e in ev if e.get("cat") in ("cpu_op", "python_function", "user_annotation")]
t0, t1 = gpu[0]["ts"], gpu[-1]["ts"] + gpu[-1]["dur"]
busy, gaps, end = 0.0, [], gpu[0]["ts"]
for e in gpu:
    if e["ts"] > end:
        gaps.append((e["ts"] - end, end, e["name"][:50]))
    busy += e["dur"]
    end = max(end, e["ts"] + e["dur"])
nk = sum(1 for e in gpu if e.get("cat") == "kernel")
nsync = sum(1 for e in ev if e.get("cat") == "cuda_runtime" and e["name"] in ("cudaStreamSynchronize", "cudaDeviceSynchronize"))
print(f"span {(t1 - t0) / 1e3:.1f} ms, kernels {busy / 1e3:.1f} ms ({nk} kernel launches, {len(gpu) - nk} copies/memsets, "
      f"{nsync} stream syncs), idle {sum(g[0] for g in gaps) / 1e3:.1f} ms in {len(gaps)} gaps")
big = sorted(gaps, reverse=True)[:25]
by = collections.Counter()
for g, s0, nxt in gaps:
    # innermost python function running at gap start
    cands = [c for c in cpu if c["ts"] <= s0 + g / 2 <= c["ts"] + c["dur"] and c.get("cat") == "python_function"]
    nm = min(cands, key=lambda c: c["dur"])["name"][:70] if cands else "?"
    by[nm] += g
for nm, g in by.most_common(25):
    print(f"{g / 1e3:8.2f} ms  {nm}")
