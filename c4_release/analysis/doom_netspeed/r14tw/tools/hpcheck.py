"""hpcheck.py TAG ...: from the sampler's window of each run: the processes' AnonHugePages / Rss (mid-run sample) with their
core-set label, the total, and the buddy allocator's free blocks of orders 8-10 (zone Normal) at that moment."""
import glob
import json
import sys

S = [json.loads(l) for l in open("/home/alexlitz/c4_runs/wave14_netspeed_two_workers/samples.jsonl") if l.startswith("{") and '"thr"' in l and '"hp"' in l]
for tag in sys.argv[1:]:
    fs = glob.glob(f"/home/alexlitz/c4_runs/wave14_netspeed_two_workers/results/segments_walk*_fp32_{tag}_seg0.json")
    if not fs:
        print(tag, "no result")
        continue
    r = json.load(open(fs[0]))
    t0, t1 = r["run_t_abs"]
    W = [s for s in S if t0 - 0.3 <= s["t"] <= t1 + 0.3]
    if not W:
        print(tag, "no samples")
        continue
    for frac in (0.1, 0.5, 0.9):
        s = W[int(frac * (len(W) - 1))]
        lab = {}
        for k, v in s["thr"].items():
            lab.setdefault(k.split("/")[0], v["allow"])
        parts = []
        for p, v in s["hp"].items():
            if v and (v.get("Rss", 0) > 200000):
                parts.append(f"{lab.get(p, '?')}:{v.get('AnonHugePages', 0) // 1024}MB huge/{v.get('Rss', 0) // 1024}MB")
        buddy = [b for b in s.get("buddy", []) if "Normal" in b]
        print(f"{tag} @{int(frac * 100)}%: " + "  ".join(parts) + f"  | buddy Normal orders 8-10: {buddy[0].split()[9:12] if buddy else None}")
