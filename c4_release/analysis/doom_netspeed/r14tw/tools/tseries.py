"""tseries.py: within a segment's run window (sampler at 10 Hz), the busy rate (cores) of each thread group of the segment's
worker in 10 equal slices: the 8 hash threads, the 4 expanders, the fast pass (the drafter's main thread), the host + main
threads of the worker, the spare drafter's set-up thread.  Threads are grouped by their allowed-CPU set and picked by CPU growth.
usage: tseries.py TAG:seg ..."""
import glob
import json
import sys

S = [json.loads(l) for l in open("/home/alexlitz/c4_runs/wave14_netspeed_two_workers/samples.jsonl") if l.startswith("{") and '"thr"' in l]


def series(tag, seg):
    fs = glob.glob(f"/home/alexlitz/c4_runs/wave14_netspeed_two_workers/results/segments_walk2_fp32_{tag}_seg{seg}.json")
    if not fs:
        return None
    r = json.load(open(fs[0]))
    t0, t1 = r["run_t_abs"]
    W = [s for s in S if t0 - 0.3 <= s["t"] <= t1 + 0.3]
    if len(W) < 5:
        return None
    groups = {}
    for i, s in enumerate(W):
        for k, v in s["thr"].items():
            g = groups.setdefault(k, {"allow": v["allow"], "pid": k.split("/")[0], "on": [None] * len(W)})
            g["on"][i] = v["oncpu"]
    L = len(W)
    for g in groups.values():
        last = None
        for i, x in enumerate(g["on"]):            # forward-fill a thread's missing samples
            if x is None:
                g["on"][i] = last if last is not None else 0
            last = x = g["on"][i]
        g["grow"] = g["on"][-1] - g["on"][0]
    hset = "24-31" if seg == 1 else "16-23"
    wset = "8-15,40-47" if seg == 1 else "0-7,32-39"
    dset = "56-63" if seg == 1 else "48-55"
    hash_k = sorted([k for k, g in groups.items() if g["allow"] == hset], key=lambda k: -groups[k]["grow"])[:8]
    wp = groups[hash_k[0]]["pid"] if hash_k else None
    draft_pids = {}
    for k, g in groups.items():
        if g["allow"] == dset:
            draft_pids.setdefault(g["pid"], []).append(k)
    # the drafter of this worker: the pid on dset with the most threads that have CPU growth (the active drafter has 5 busy threads)
    dp = max(draft_pids, key=lambda p: sum(groups[k]["grow"] > 1e8 for k in draft_pids[p])) if draft_pids else None
    exp_k = sorted([k for k in draft_pids.get(dp, []) if k.split("/")[1] != dp], key=lambda k: -groups[k]["grow"])[:4]
    fast_k = [f"{dp}/{dp}"] if dp and f"{dp}/{dp}" in groups else []
    hm_k = [k for k, g in groups.items() if g["allow"] == wset and g["pid"] == wp and k.split("/")[1] == k or (g["allow"] == wset and g["pid"] == wp and groups[k]["grow"] > 5e8)]
    hm_k = sorted(set(hm_k), key=lambda k: -groups[k]["grow"])[:2]
    spare_k = [f"{p}/{p}" for p in draft_pids if p != dp]
    spare_k = [k for k in spare_k if groups[k]["grow"] > 1e8]
    out = {"span": t1 - t0, "fps": 55 / (t1 - t0)}

    def rate(keys, n=10):
        if not keys:
            return []
        res = []
        for i in range(n):
            a, b = int(i * L / n), int((i + 1) * L / n)
            if b - a < 2:
                res.append(0)
                continue
            res.append(round(sum(groups[k]["on"][b - 1] - groups[k]["on"][a] for k in keys) / 1e9 / (W[b - 1]["t"] - W[a]["t"]), 2))
        return res
    out["hash8"] = rate(hash_k)
    out["expand4"] = rate(exp_k)
    out["fast"] = rate(fast_k)
    out["host+main"] = rate(hm_k)
    out["spare"] = rate(spare_k)
    return out


for arg in sys.argv[1:]:
    tag, _, seg = arg.partition(":")
    o = series(tag, int(seg or 1))
    if not o:
        print(tag, seg, "no samples")
        continue
    print(f"{tag}:{seg or 1}  {o['fps']:.1f} fps over {o['span']:.2f} s — cores busy per tenth of the run:")
    for k in ("hash8", "expand4", "fast", "host+main", "spare"):
        print(f"    {k:<10}", o[k])
