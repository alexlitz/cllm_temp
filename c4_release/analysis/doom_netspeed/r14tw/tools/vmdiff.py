"""vmdiff.py TAG ...: kernel memory counters (/proc/vmstat deltas) and meminfo over each run's window, from the sampler."""
import glob
import json
import sys

S = [json.loads(l) for l in open("/home/alexlitz/c4_runs/wave14_netspeed_two_workers/samples.jsonl") if l.startswith("{") and '"thr"' in l]
KEYS = ["pgfault", "pgmajfault", "pswpin", "pswpout", "pgsteal_kswapd", "pgsteal_direct", "pgscan_kswapd", "pgscan_direct", "allocstall_normal",
        "compact_stall", "compact_success", "compact_fail", "thp_fault_alloc", "thp_fault_fallback", "thp_collapse_alloc", "pgdemote_kswapd",
        "pgdemote_direct", "kswapd_low_wat_hit", "pageoutrun", "slabs_scanned", "pgpgin", "pgpgout"]
for tag in sys.argv[1:]:
    fs = glob.glob(f"/home/alexlitz/c4_runs/wave14_netspeed_two_workers/results/segments_walk*_fp32_{tag}_seg0.json")
    if not fs:
        print(tag, "no result")
        continue
    r = json.load(open(fs[0]))
    t0, t1 = r["run_t_abs"]
    W = [s for s in S if t0 - 0.5 <= s["t"] <= t1 + 0.5]
    if len(W) < 3:
        print(tag, "no samples")
        continue
    a, b = W[0], W[-1]
    d = {k: int(b["vmstat"].get(k, 0)) - int(a["vmstat"].get(k, 0)) for k in KEYS}
    dur = b["t"] - a["t"]
    fr = [k for k, v in d.items() if v]
    print(f"{tag} ({dur:.1f} s): " + "  ".join(f"{k}={d[k]}" for k in fr) + f"  | MemFree {int(a['meminfo']['MemFree'].split()[0])//1024}->{int(b['meminfo']['MemFree'].split()[0])//1024} MB, "
          f"SwapFree {int(a['meminfo']['SwapFree'].split()[0])//1048576} GB, buddy o9/o10 before {a.get('buddy',[''])[0].split()[13:15]} after {b.get('buddy',[''])[0].split()[13:15]}")
