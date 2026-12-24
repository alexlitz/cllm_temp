"""summ2.py TAG [TAG ...]: two-worker runs (segments_walk2_fp32_TAG_seg{0,1}.json): per worker the run's own numbers and
the sampler's per-thread accounting (worker host / main thread, hash pool, drafter fast pass / expanders, spare) and the
DRAM-latency probes.  Worker w = cores 8w.., hash w = HC + 8 (w % 2), drafter w = DC + 8 (w % 2) (runs14.sh defaults:
0 / 16 / 48; pass WC=, HC=, DC= to override)."""
import glob
import json
import os
import sys
from collections import defaultdict

MY = os.path.expanduser("~/c4_runs/wave14_netspeed_two_workers")
WC = int(os.environ.get("WC", 0)); HC = int(os.environ.get("HC", 16)); DC = os.environ.get("DC", "48")
DC = int(DC) if DC else None
S = [json.loads(l) for l in open(f"{MY}/samples.jsonl") if l.startswith("{") and '"thr"' in l]
OFFS = sorted(x["t"] - x["mono"] for x in S if "mono" in x)
OFF = OFFS[len(OFFS) // 2] if OFFS else 0.0


def rng(b):
    return f"{b}-{b + 7}"


for tag in sys.argv[1:]:
    print("=" * 110)
    for w in (0, 1):
        fs = glob.glob(f"{MY}/results/segments_{os.environ.get('W2', 'walk2')}_fp32_{tag}_seg{w}.json")
        if not fs:
            continue
        r = json.load(open(fs[0]))
        nf = r["frames"] if isinstance(r["frames"], int) else len(r["frames_verified"])
        hs, ds = r["host_stats"], r["draft_stats"]
        t0, t1 = r["run_t_abs"]
        span = t1 - t0
        nch = hs.get("v11_rec_chunks", 0) + hs.get("v14_mlazy_chunks", 0)
        wset = {WC + 8 * w + i for i in range(8)} | {WC + 32 + 8 * w + i for i in range(8)}
        hset = {HC + 8 * (w % 2) + i for i in range(8)}
        dset = {DC + 8 * (w % 2) + i for i in range(8)} if DC is not None else set()
        print(f"{tag} worker {w} dev={r['dev']} frames={nf} exact={r['exact']} hash={r['stream_sha256'][:8]}  fps_span={nf / span:.2f}"
              f"  dec={1000 * hs['dec_s'] / nf:.1f} ms/frame  hash={1000 * hs['hash_s'] / nf:.1f}  hflush={1000 * hs.get('hflush_s', 0) / nf:.2f}"
              f"  dec/chunk={1000 * hs['dec_s'] / nch:.2f}  fast={1e9 * ds['fast_s'] / max(ds['fast_steps'], 1):.2f} ns/step"
              f"  exp={1e9 * sum(ds['workers_busy_s']) / max(sum(ds['workers_steps']), 1):.1f} ns/step  post_wait={ds['post_wait_s']:.2f}s"
              f"  gpu_s={r['gpu_s']} host_s={r['host_s']}")
        W = [s for s in S if t0 - 0.3 <= s["t"] <= t1 + 0.3]
        if len(W) < 2:
            print("   (no sampler window)")
            continue
        first, last = {}, {}
        for s in W:
            for k, v in s["thr"].items():
                first.setdefault(k, v)
                last[k] = v
        pids = defaultdict(lambda: defaultdict(dict))          # pid -> allow -> {tid: (cpu, rq)}
        for k, y in last.items():
            x = first[k]
            pid, tid = k.split("/")
            cpu = ((y["ut"] - x["ut"]) + (y["sti"] - x["sti"])) / 100.0
            rq = (y["rq"] - x["rq"]) / 1e9
            pids[pid][y["allow"]][int(tid)] = (cpu, rq)
        dur = W[-1]["t"] - W[0]["t"]

        def setof(allow):
            out = set()
            for part in allow.split(","):
                lo, _, hi = part.partition("-")
                if lo:
                    out.update(range(int(lo), int(hi or lo) + 1))
            return out
        # classify
        rows = []
        for pid, groups in pids.items():
            for allow, th in groups.items():
                a = setof(allow)
                cpus = sum(c for c, _ in th.values())
                if cpus < 0.3:
                    continue
                if a == wset:
                    main = th.get(int(pid))
                    others = {t: v for t, v in th.items() if t != int(pid) and v[0] > 0.3}
                    if main and main[0] > 0.5:
                        rows.append((f"pid {pid} worker main", main[0], main[1], dur, 1))
                        for t, v in others.items():
                            rows.append((f"pid {pid} worker host thread {t}", v[0], v[1], dur, 1))
                    elif others:
                        rows.append((f"pid {pid} on the worker's cores (spare set-up?) ", sum(v[0] for v in others.values()), sum(v[1] for v in others.values()), dur, len(others)))
                elif a == hset and len(th) >= 4:
                    c = sum(v[0] for v in th.values()); q = sum(v[1] for v in th.values())
                    blocks = nch * 16.8 / len(th)
                    rows.append((f"pid {pid} hash pool ({len(th)} threads)", c, q, dur, len(th)))
                    print(f"      hash: {1000 * c / len(th) / blocks:.2f} ms CPU per 2 MB block per thread")
                elif (DC is not None and a == dset) or (DC is None and a == wset):
                    main = th.get(int(pid))
                    ex = {t: v for t, v in th.items() if t != int(pid) and v[0] > 0.5}
                    if main:
                        rows.append((f"pid {pid} main thread (fast pass if the drafter)", main[0], main[1], dur, 1))
                    if ex:
                        c = sum(v[0] for v in ex.values()); q = sum(v[1] for v in ex.values())
                        rows.append((f"pid {pid} expanders ({len(ex)} threads)", c, q, dur, len(ex)))
        print(f"    {'thread group':<52} {'cpu_s':>6} {'% of run':>8} {'rq_wait_s':>9}  ({dur:.2f} s window)")
        for name, c, q, d, n in sorted(rows, key=lambda z: -z[1]):
            print(f"    {name:<52} {c:6.2f} {100 * c / d / n:7.0f}% {q:9.2f}")
        temps = {k: (min(int(s["temp"][k]) for s in W) / 1000, max(int(s["temp"][k]) for s in W) / 1000) for k in W[0]["temp"]}
        print("    temps: " + " ".join(f"{k}={v[0]:.0f}-{v[1]:.0f}" for k, v in temps.items() if k != "Tctl"))
        if w == 1 or not glob.glob(f"{MY}/results/segments_{os.environ.get('W2', 'walk2')}_fp32_{tag}_seg1.json"):
            ch = {}
            for cf in glob.glob(f"{MY}/chase_{tag}_*.jsonl"):
                c = cf.rsplit("_", 1)[1].split(".")[0]
                v = [json.loads(l)["ns_per_load"] for l in open(cf) if l.startswith("{") and t0 <= json.loads(l)["t"] + OFF <= t1]
                if v:
                    ch[int(c)] = (round(sum(v) / len(v)), round(max(v)))
            print("    DRAM latency probes (mean/max ns): " + " ".join(f"cpu{c}:{v[0]}/{v[1]}" for c, v in sorted(ch.items())))
