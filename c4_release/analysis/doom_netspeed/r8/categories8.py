#!/usr/bin/env python3
"""GPU time and the idle before each launch of one profiled chunk (bench_chunks --torchprof trace), by CATEGORY of
the evaluator code that launched it (the whole Python stack of the launching runtime call), and per step row / per
non-step row.  *[draft -- AI-written, pending review]*  (docs/FRAMES_DOOM_FAITHFUL.md §3.20)
    categories7.py TRACE.json ROWS STEP_ROWS"""
import bisect
import collections
import json
import sys

t = json.load(open(sys.argv[1]))
N, NS = int(sys.argv[2]), int(sys.argv[3])
ev = [e for e in t["traceEvents"] if e.get("ph") == "X"]
gpu = sorted([e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")], key=lambda e: e["ts"])
pyf = sorted([e for e in ev if e.get("cat") == "python_function" and "minparam_frames" in e["name"]], key=lambda e: e["ts"])
starts = [f["ts"] for f in pyf]
rt = {e["args"].get("correlation"): e for e in ev if e.get("cat") == "cuda_runtime" and "args" in e}

RULES = [  # round 8: v10 categories first; (category, substrings of any enclosing frame), first match wins
    ("v10 lookup descriptors (cat + entry_dot, LSM chunk part)", ["_ld10", "_ls10"]),
    ("cache commit / eviction", ["commit", "evict_merge", "lsm.py", "flag_commit"]),
    ("non-step (role) rows", ["gpu_frames8.py(252): _seg", "gather_entries", "gpu_frames8.py(91): _feed"]),
    ("step FFN", ["_ffn", "_run_ns", "_opc_rows"]),
    ("attention lookups (step / dense rows)", ["_lookup_lsm", "_rows_add", "_ld", "sort_new", "_lookup"]),
    ("entries: K/V maps + merge", ["_merge_own", "_attn6m", "_attn7", "_attn"]),
    ("embedding / unembedding (dense rows)", ["_embed5", "_unembed", "_step_rows"]),
    ("token upload", ["_upload_tokens"]),
]


def stack(ts):
    fr = [f for f in pyf[:bisect.bisect_right(starts, ts)] if ts <= f["ts"] + f["dur"]]
    fr.sort(key=lambda f: f["dur"])               # innermost first
    return [f["name"].split("minparam_frames/")[-1] for f in fr]


NAMES = [("k10_", "v10 step kernels (K1-K4)"), ("front8", "non-step (role) rows"), ("seg8_", "non-step (role) rows"),
         ("pre8", "non-step (role) rows"), ("k_gather_entries", "non-step (role) rows"), ("k_hist", "partitions (row classes)"),
         ("k_place", "partitions (row classes)")]


def cat(e):
    if e.get("cat") == "gpu_memcpy":
        return "copies (memcpy)"
    for pre, c in NAMES:
        if e.get("name", "").startswith(pre) or ("void " + pre) in e.get("name", ""):
            return c
    r = rt.get(e.get("args", {}).get("correlation"))
    if r is None:
        return "?"
    st = stack(r["ts"])
    for f in st:
        for c, subs in RULES:
            if any(s in f for s in subs):
                return c
    return "other: " + (st[0] if st else "?")


dur, idle, n = collections.Counter(), collections.Counter(), collections.Counter()
end = gpu[0]["ts"]
for e in gpu:
    c = cat(e)
    n[c] += 1
    dur[c] += e["dur"]
    idle[c] += max(0.0, e["ts"] - end)
    end = max(end, e["ts"] + e["dur"])
span = (gpu[-1]["ts"] + gpu[-1]["dur"] - gpu[0]["ts"]) / 1e3
print(f"span {span:.1f} ms; GPU {sum(dur.values()) / 1e3:.1f} ms; idle {sum(idle.values()) / 1e3:.1f} ms; "
      f"{N} rows, {NS} step rows; per step = per 35 rows")
print(f"{'category':42s} {'launches':>8s} {'GPU ms':>7s} {'idle ms':>7s} {'GPU ns/step':>11s}")
for c, v in dur.most_common():
    print(f"{c[:42]:42s} {n[c]:8d} {v / 1e3:7.2f} {idle[c] / 1e3:7.2f} {v * 1e3 / NS:11.1f}")
print(f"{'all':42s} {sum(n.values()):8d} {sum(dur.values()) / 1e3:7.2f} {sum(idle.values()) / 1e3:7.2f} "
      f"{sum(dur.values()) * 1e3 / NS:11.1f}  (span {span * 1e6 / NS:.1f} ns per step)")
