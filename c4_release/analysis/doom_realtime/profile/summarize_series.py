#!/usr/bin/env python3
"""Summarize an interleaved series directory: per configuration, median (range) of verified fps,
accepted steps/s, in-pipeline draft rate, draft busy fraction, GPU in-kernel accepted steps/s.
usage: summarize_series.py DIR [out.json]   *[draft -- AI-written, pending review]*"""
import json, sys, glob, os, re, statistics as S
d = sys.argv[1]
rows = {}
for f in sorted(glob.glob(os.path.join(d, "*.json"))):
    cfg = re.sub(r"_r\d+\.json$", "", os.path.basename(f))
    try:
        j = json.load(open(f))
    except Exception:
        continue
    r = {}
    if j.get("draftOnly"):
        r["draftAloneMsps"] = j["stepsPerS"] / 1e6
        r["frames"] = j["framesEqualCommitted"]
    else:
        r["fps"] = j.get("verifiedFpsAfterFirst")
        r["frames"] = j.get("framesEqualCommitted")
        r["acceptedMsps"] = j["acceptedStepsPerS"] / 1e6
        if j.get("draftBusyS"):
            r["draftBusyMsps"] = j["drafted"] / j["draftBusyS"] / 1e6
            r["draftBusyFrac"] = j["draftBusyS"] / j["wallS"]
        g = j.get("gpu")
        if g:
            g = g if isinstance(g, list) else [g]
            ks = sum(x["gpuKernelS"] for x in g)
            st = sum(x["gpuSteps"] for x in g)
            r["gpuKernelMsps"] = st / max(ks, 1e-9) / 1e6 if st else None
            r["gpuKernelBusyFrac"] = max(x["gpuKernelS"] for x in g) / j["wallS"]
            r["gpuSteps"] = st
        r["rejected"] = j.get("rejected")
    rows.setdefault(cfg, []).append(r)
out = {}
for cfg, rs in rows.items():
    o = {"n": len(rs)}
    for k in ("fps", "acceptedMsps", "draftBusyMsps", "draftBusyFrac", "gpuKernelMsps", "gpuKernelBusyFrac", "draftAloneMsps"):
        v = [x[k] for x in rs if x.get(k) is not None]
        if v:
            o[k] = {"median": round(S.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3)}
    o["framesEqualCommitted"] = [x.get("frames") for x in rs]
    o["rejected"] = [x.get("rejected") for x in rs if x.get("rejected")]
    out[cfg] = o
    def f(k):
        x = o.get(k)
        return f"{x['median']:.2f} ({x['min']:.2f}-{x['max']:.2f})" if x else "-"
    print(f"{cfg:22s} fps {f('fps'):20s} acc {f('acceptedMsps'):22s} draftBusy {f('draftBusyMsps'):22s} busyFrac {f('draftBusyFrac'):18s} gpuK {f('gpuKernelMsps'):22s} gpuBusy {f('gpuKernelBusyFrac'):16s} alone {f('draftAloneMsps')} frames {o['framesEqualCommitted']}")
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)
