#!/usr/bin/env python3
"""Frame-time statistics of a run from the per-frame lines tools/timed_run.py wrote (FRAMES_TIMING files; one per
worker), with the whole-run exactness against the frame reference.  *[draft -- AI-written, pending review]*

    python analysis/doom_generality/tools/frame_stats.py --timing w0.jsonl w1.jsonl --bounds 0,2000,...,12000 \
        --want REF.json [--native-chain HEX] --out stats.json

Reported: frames (distinct), duplicate reports, frames equal to the reference (and the whole frame stream equal to a
native build's stream when --native-chain is the chain the reference tool computed over the same lines); wall span,
sustained fps over the whole run and excluding the first second; fps per 30-second window (first, last, worst) over
the merged output of all workers; per worker: frame time p50 / p95 / p99 / max and the 1 % low (the mean of the
slowest 1 % of frames), gaps over 100 / 250 / 1000 ms, the inter-segment gaps (seed + first frame); per segment:
frames, seconds, fps.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load(paths):
    rows = []
    for p in paths:
        for ln in Path(p).read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                r["file"] = p
                rows.append(r)
    return rows


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", nargs="+", required=True)
    ap.add_argument("--bounds", required=True)
    ap.add_argument("--want", default=None, help="the frame reference JSON (frames with frame/sha256)")
    ap.add_argument("--native-chain", default=None, help="the hash chain of a native run's stdout lines over the same frames")
    ap.add_argument("--reference-chain", default=None, help="the reference tool's hash chain over the same frames (vm_ref: tool_hash_chain)")
    ap.add_argument("--fps-expected", type=float, default=None, help="the reference steps per frame (for the rule's prediction)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    bounds = [int(x) for x in a.bounds.split(",")]
    rows = load(a.timing)
    rows.sort(key=lambda r: (r["wall"], r["k"]))
    by_file = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append(r)

    def seg_of(k):
        for i in range(len(bounds) - 1):
            if bounds[i] < k <= bounds[i + 1]:
                return i
        return -1

    # ---- frames: distinct, duplicates, equality
    by_k = {}
    dup = 0
    conflicts = []
    for r in rows:
        k = r["k"]
        if k in by_k:
            if by_k[k]["sha256"] != r["sha256"]:
                conflicts.append(k)
            else:
                dup += 1
            if r.get("equal") is False:
                by_k[k]["equal"] = False
        else:
            by_k[k] = r
    want = None
    if a.want:
        j = json.loads(Path(a.want).read_text())
        fl = j["frames"] if isinstance(j, dict) else j
        want = {int(x.get("k", x.get("frame"))): x["sha256"] for x in fl}
    ks = sorted(by_k)
    want_range = list(range(bounds[0] + 1, bounds[-1] + 1))
    equal_ref = sum(1 for k in ks if want is not None and want.get(k) == by_k[k]["sha256"]) if want is not None else None
    equal_flagged = sum(1 for k in ks if by_k[k].get("equal") is True)
    not_equal = [k for k in ks if by_k[k].get("equal") is False]
    deferred = sum(1 for k in ks if by_k[k].get("deferred"))

    # ---- per worker / per segment frame times
    workers = []
    all_times = []
    gaps = {100: 0, 250: 0, 1000: 0}
    largest = []
    seg_stats = {}
    for f, lst in sorted(by_file.items()):
        lst.sort(key=lambda r: r["t"])
        times = []
        inter = []
        prev = None
        for r in lst:
            s = seg_of(r["k"])
            if prev is not None:
                dt = (r["t"] - prev["t"]) * 1000.0
                if r["k"] == prev["k"]:
                    prev = r                                        # a duplicate report of one frame: no time of its own
                    continue
                if seg_of(prev["k"]) == s and r["k"] > prev["k"]:   # the next frame of the same segment
                    times.append(dt)
                    all_times.append(dt)
                    for g in gaps:
                        if dt > g:
                            gaps[g] += 1
                    if dt > 100:
                        largest.append(dict(ms=round(dt, 1), k=r["k"], segment=s, file=Path(f).name))
                else:
                    inter.append(dict(ms=round(dt, 1), from_k=prev["k"], to_k=r["k"], segment=s))
            prev = r
            st = seg_stats.setdefault(s, dict(frames=0, t0=r["wall"], t1=r["wall"], file=Path(f).name))
            st["frames"] += 1
            st["t1"] = r["wall"]
        times_a = np.asarray(times)
        slow1 = times_a[times_a >= np.percentile(times_a, 99)] if len(times_a) else times_a
        workers.append(dict(file=Path(f).name, pid=lst[0]["pid"] if lst else None, frames=len(lst),
                            span_s=round(lst[-1]["wall"] - lst[0]["wall"], 3) if lst else None,
                            fps=round((len(lst) - 1) / (lst[-1]["wall"] - lst[0]["wall"]), 2) if len(lst) > 1 else None,
                            frame_ms=dict(p50=round(pct(times, 50), 3), p95=round(pct(times, 95), 3), p99=round(pct(times, 99), 3),
                                          max=round(float(times_a.max()), 3) if len(times_a) else None,
                                          mean=round(float(times_a.mean()), 4) if len(times_a) else None),
                            low_1pct_fps=round(1000.0 / float(slow1.mean()), 2) if len(slow1) else None,
                            inter_segment_gaps=inter))
    for s, st in seg_stats.items():
        st["seconds"] = round(st["t1"] - st["t0"], 3)
        st["fps"] = round((st["frames"] - 1) / st["seconds"], 2) if st["seconds"] > 0 else None

    # ---- merged stream: sustained fps and 30-second windows
    walls = np.asarray([r["wall"] for r in rows])
    t0, t1 = float(walls.min()), float(walls.max())
    n = len(ks)
    whole_fps = n / (t1 - t0) if t1 > t0 else None
    after1 = int((walls >= t0 + 1.0).sum())
    fps_after1 = after1 / (t1 - (t0 + 1.0)) if t1 > t0 + 1.0 else None
    win = 30.0
    nb = int((t1 - t0) // win) + 1
    counts = np.bincount(np.minimum(((walls - t0) // win).astype(int), nb - 1), minlength=nb)
    full = counts[:max(0, nb - 1)]            # whole windows only
    win_fps = dict(window_s=win, n_full_windows=int(len(full)), first=round(float(full[0]) / win, 2) if len(full) else None,
                   last=round(float(full[-1]) / win, 2) if len(full) else None,
                   worst=round(float(full.min()) / win, 2) if len(full) else None,
                   best=round(float(full.max()) / win, 2) if len(full) else None,
                   per_window=[round(float(c) / win, 2) for c in full])
    all_a = np.asarray(all_times)
    slow1_all = all_a[all_a >= np.percentile(all_a, 99)] if len(all_a) else all_a
    out = dict(timing=a.timing, bounds=bounds, frames_distinct=n, frames_reported=len(rows), duplicate_reports=dup,
               hash_conflicts=sorted(set(conflicts)), complete=(ks == want_range),
               frames_equal_reference=equal_ref, frames_flagged_equal=equal_flagged, frames_not_equal=not_equal[:20],
               frames_deferred_reported=deferred,
               native_chain_equal=(a.native_chain == a.reference_chain) if (a.native_chain and a.reference_chain) else None,
               wall_span_s=round(t1 - t0, 3), fps_whole=round(whole_fps, 3) if whole_fps else None,
               frames_after_first_second=after1, fps_excluding_first_second=round(fps_after1, 3) if fps_after1 else None,
               windows_30s=win_fps, workers=workers, segments={str(k): v for k, v in sorted(seg_stats.items())},
               gaps_over_ms={str(g): c for g, c in gaps.items()}, largest_gaps=sorted(largest, key=lambda x: -x["ms"])[:10],
               all_workers_frame_ms=dict(p50=round(pct(all_times, 50), 3), p95=round(pct(all_times, 95), 3),
                                         p99=round(pct(all_times, 99), 3), max=round(float(all_a.max()), 3) if len(all_a) else None),
               low_1pct_fps_worst_worker=min((w["low_1pct_fps"] for w in workers if w["low_1pct_fps"]), default=None))
    if a.fps_expected:
        out["rule_prediction"] = dict(one_gpu_fps=a.fps_expected, two_gpu_fps_if_ideal_scaling=round(2 * a.fps_expected, 2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("workers", "segments")}, default=str))
    for w in workers:
        print(json.dumps(w))
    print(json.dumps(out["segments"]))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
