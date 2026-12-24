"""freqcmp.py TAG ...: over each run's window (sampler): per CCD the mean requested P-state (GHz) of its physical cores, the
mean of the SMT siblings, the CCD temperature (min/mean/max) and the load average."""
import glob
import json
import sys
from collections import defaultdict

S = [json.loads(l) for l in open("/home/alexlitz/c4_runs/wave14_netspeed_two_workers/samples.jsonl") if l.startswith("{") and '"thr"' in l]
for tag in sys.argv[1:]:
    fs = glob.glob(f"/home/alexlitz/c4_runs/wave14_netspeed_two_workers/results/segments_walk*_fp32_{tag}_seg0.json")
    if not fs:
        print(tag, "no result")
        continue
    r = json.load(open(fs[0]))
    t0, t1 = r["run_t_abs"]
    W = [s for s in S if t0 - 0.3 <= s["t"] <= t1 + 0.3]
    if len(W) < 3:
        print(tag, "no samples")
        continue
    out = []
    for ccd in range(4):
        phys = [ccd * 8 + i for i in range(8)]
        sib = [32 + ccd * 8 + i for i in range(8)]
        fp = [int(s["freq"][str(c)]) for s in W for c in phys if s["freq"].get(str(c), "").isdigit()]
        fsi = [int(s["freq"][str(c)]) for s in W for c in sib if s["freq"].get(str(c), "").isdigit()]
        busy_p = [f for f in fp if f > 3000000]
        busy_s = [f for f in fsi if f > 3000000]
        tp = [int(s["temp"].get(f"Tccd{2 * ccd + 1}", "0")) / 1000 for s in W]
        out.append(f"CCD{'ABCD'[ccd]}: phys cores busy {len(busy_p)}/{len(fp)} mean {sum(busy_p) / max(len(busy_p), 1) / 1e6:.2f} GHz; "
                   f"siblings busy {len(busy_s)}/{len(fsi)} mean {sum(busy_s) / max(len(busy_s), 1) / 1e6:.2f} GHz; T {min(tp):.0f}/{sum(tp) / len(tp):.0f}/{max(tp):.0f} C")
    print(tag, f"({W[-1]['t'] - W[0]['t']:.1f} s, load {W[len(W) // 2]['loadavg'][0]})")
    for o in out:
        print("    ", o)
