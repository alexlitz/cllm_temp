"""summ.py: one line per run for a list of segment results (with the sampler window): fps, host-side per frame, drafter per
step, per-thread CPU per unit work, run-queue waits, DRAM-latency probes, temperatures.
usage: summ.py TAG1 TAG2 ...   (results in $MY/results/segments_walk{1,2}_fp32_TAG_seg*.json)"""
import glob
import json
import os
import sys
from collections import defaultdict

MY = os.path.expanduser("~/c4_runs/wave14_netspeed_two_workers")
S = None
if os.path.exists(f"{MY}/samples.jsonl"):
    S = [json.loads(l) for l in open(f"{MY}/samples.jsonl") if l.startswith("{") and '"thr"' in l]


def ccd(c):
    return c % 32 // 8


def one(tag, worker=0):
    fs = sorted(glob.glob(f"{MY}/results/segments_walk1_fp32_{tag}_seg0.json") + glob.glob(f"{MY}/results/segments_walk2_fp32_{tag}_seg{worker}.json"))
    if not fs:
        return None
    r = json.load(open(fs[0]))
    nf = r.get("frames") if isinstance(r.get("frames"), int) else len(r.get("frames_verified", []))
    hs, ds = r["host_stats"], r["draft_stats"]
    t0, t1 = r["run_t_abs"]
    span = t1 - t0
    nch = hs.get("v11_rec_chunks", 0) + hs.get("v14_mlazy_chunks", 0)
    out = dict(tag=tag, dev=r["dev"], fps=round(nf / span, 2), exact=r["exact"], dec=round(1000 * hs["dec_s"] / nf, 1),
               hash=round(1000 * hs["hash_s"] / nf, 1), dec_c=round(1000 * hs["dec_s"] / nch, 2), hash_c=round(1000 * hs["hash_s"] / nch, 2),
               fast=round(1e9 * ds["fast_s"] / max(ds["fast_steps"], 1), 2),
               exp=round(1e9 * sum(ds["workers_busy_s"]) / max(sum(ds["workers_steps"]), 1), 1), gpu_s=r["gpu_s"], host_s=r["host_s"])
    if S:
        W = [s for s in S if t0 - 0.3 <= s["t"] <= t1 + 0.3]
        if len(W) >= 2:
            first, last = {}, {}
            for s in W:
                for k, v in s["thr"].items():
                    first.setdefault(k, v)
                    last[k] = v
            groups = defaultdict(lambda: dict(cpu=0.0, rq=0.0, n=0, pid=set()))
            for k in last:
                x, y = first[k], last[k]
                cpu = ((y["ut"] - x["ut"]) + (y["sti"] - x["sti"])) / 100.0
                rq = (y["rq"] - x["rq"]) / 1e9
                g = groups[y["allow"]]
                g["cpu"] += cpu; g["rq"] += rq; g["n"] += 1; g["pid"].add(k.split("/")[0])
            dur = W[-1]["t"] - W[0]["t"]
            out["cpu_total_per_frame"] = round(sum(g["cpu"] for g in groups.values()) / nf, 3)
            # the hash threads of this worker: allow = hash set; cpu per block
            nb = nch * 16.8 / 8
            hset = [a for a in groups if a in ("16-23", "24-31")]
            # pick the hash set with the pid == worker pid? simpler: report both
            for a in sorted(groups):
                g = groups[a]
                out[f"cpu[{a}]"] = f"{g['cpu']:.1f}s/{g['n']}t rq{g['rq']:.2f}"
            # per-process detail for the worker and its drafter: hash cpu per block, host thread cpu, fast pass cpu
            wp = [p for p in set(k.split("/")[0] for k in last) if any(last[k]["allow"] in ("0-7,32-39", "8-15,40-47") and k.startswith(p + "/") for k in last)]
            temps = {k: (min(int(s["temp"][k]) for s in W) / 1000, max(int(s["temp"][k]) for s in W) / 1000) for k in W[0]["temp"]}
            out["T"] = " ".join(f"{k[4:] if k.startswith('Tccd') else k}:{v[0]:.0f}-{v[1]:.0f}" for k, v in temps.items() if k != "Tctl")
            ch = {}
            for cf in glob.glob(f"{MY}/chase_{tag}_*.jsonl"):
                c = cf.rsplit("_", 1)[1].split(".")[0]
                v = [json.loads(l)["ns_per_load"] for l in open(cf) if l.startswith("{") and t0 <= json.loads(l)["t"] <= t1]
                if v:
                    ch[ccd(int(c))] = round(sum(v) / len(v))
            out["lat"] = " ".join(f"c{c}:{v}" for c, v in sorted(ch.items()))
    return out


if __name__ == "__main__":
    rows = [one(t) for t in sys.argv[1:]]
    keys = ["tag", "dev", "fps", "dec", "hash", "dec_c", "hash_c", "fast", "exp", "gpu_s", "host_s", "cpu_total_per_frame", "lat", "T"]
    print(" ".join(f"{k:>8}" if k not in ("lat", "T", "tag", "dev") else f"{k}" for k in keys))
    for r in rows:
        if r is None:
            print("missing"); continue
        print(" ".join(f"{r.get(k, '')!s:>8}" if k not in ("lat", "T", "tag", "dev") else f"{r.get(k, '')!s}" for k in keys))
    print()
    for r in rows:
        if r:
            print(r["tag"], " ".join(f"{k}={r[k]}" for k in r if k.startswith("cpu[")))
