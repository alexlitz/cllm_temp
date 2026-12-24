"""analyze.py RESULT.json [RESULT2.json ...] [--samples samples.jsonl] [--all-threads]

per segment result (segments_*_seg*.json or walk110_*.json): the per-frame host-side numbers, the loop profile, and (with
--samples) the sampler's view of the run window [run_t_abs[0], run_t_abs[1]]: per-thread CPU time (utime+stime), run-queue
wait (schedstat field 2), context switches, the CPU the thread ran on last, allowed CPUs; temperatures (min/mean/max) and
the requested P-state of the CPUs of each CCD (min/mean/max) over the window; nvidia-smi samples in the window."""
import json
import os
import sys
from collections import defaultdict

CCD = {}
for c in range(64):
    CCD[c] = c % 32 // 8


def thr_key(pid, tid):
    return f"{pid}/{tid}"


def main():
    argv = sys.argv[1:]
    args = [a for i, a in enumerate(argv) if not a.startswith("--") and not (i > 0 and argv[i - 1] == "--samples")]
    samples = None
    all_threads = "--all-threads" in sys.argv
    if "--samples" in sys.argv:
        samples = sys.argv[sys.argv.index("--samples") + 1]
    S = []
    if samples:
        for ln in open(samples):
            try:
                S.append(json.loads(ln))
            except Exception:              # noqa: BLE001
                pass
    for f in args:
        r = json.load(open(f))
        frames = r.get("frames") if isinstance(r.get("frames"), int) else (len(r.get("frames_verified", [])) or r.get("n_frames"))
        nf = max(frames or 1, 1)
        hs, ds = r.get("host_stats", {}), r.get("draft_stats", {}) or {}
        t0, t1 = r.get("run_t_abs", [None, None])
        print("=" * 100)
        print(f"{f.split('/')[-1]}  dev={r.get('dev')} frames={frames} exact={r.get('exact')} tokens={r.get('tokens')} hash={str(r.get('stream_sha256'))[:10]}")
        print(f"  run_t_abs={t0} .. {t1}  span={(t1 - t0) if t0 else None}  fps_span={nf / (t1 - t0) if t0 else None}")
        print(f"  gpu_s={r.get('gpu_s')} host_s={r.get('host_s')} ref_s={r.get('ref_s')} wait_s={r.get('wait_s')} tail_marks={r.get('tail_marks')}")
        print(f"  host_stats per frame (ms): " + "  ".join(f"{k}={1000 * v / nf:.2f}" for k, v in hs.items() if k.endswith("_s")))
        nch = hs.get("v11_rec_chunks", 0) + hs.get("v14_mlazy_chunks", 0)
        print(f"  host_stats per chunk (ms): " + "  ".join(f"{k}={1000 * v / max(nch, 1):.3f}" for k, v in hs.items() if k.endswith("_s")) + f"   (chunks={nch})")
        if ds:
            st = ds.get("fast_steps", 1)
            wb = ds.get("workers_busy_s", [0])
            ws = ds.get("workers_steps", [1])
            print(f"  draft: fast_s={ds.get('fast_s')} ({1e9 * ds.get('fast_s', 0) / max(st, 1):.2f} ns/step)  post_wait_s={ds.get('post_wait_s')}  req_s={ds.get('req_s')}")
            print(f"         expanders busy_s={wb} steps={ws} ns/step=" + str([round(1e9 * b / max(s, 1), 1) for b, s in zip(wb, ws)]) +
                  f"  wait_s={ds.get('workers_wait_s')}  apply_s={ds.get('workers_apply_s')}")
        if r.get("loop_prof"):
            lp = r["loop_prof"]
            print("  loop_prof (s): " + "  ".join(f"{k}={v}" for k, v in lp.items()))
            n_ = max(lp.get("n_rec", 0) + lp.get("n_mlazy", 0) + lp.get("n_merged", 0) + lp.get("n_tok", 0), 1)
            print("  loop_prof per chunk (ms): " + "  ".join(f"{k}={1000 * v / n_:.3f}" for k, v in lp.items() if not k.startswith("n_")))
        if r.get("first_chunks"):
            print("  first_chunks:", json.dumps(r["first_chunks"]))
        if samples is None or t0 is None:
            continue
        W = [s for s in S if "thr" in s and t0 - 0.3 <= s["t"] <= t1 + 0.3]
        if len(W) < 2:
            print("  (no sampler window)")
            continue
        a, b = W[0], W[-1]
        print(f"  sampler window: {len(W)} samples, {b['t'] - a['t']:.2f} s")
        # temperatures / frequencies
        for k in a.get("temp", {}):
            v = [int(s["temp"][k]) / 1000 for s in W if k in s.get("temp", {})]
            if v:
                print(f"    {k}: min {min(v):.1f} mean {sum(v) / len(v):.1f} max {max(v):.1f} C", end="")
            print()
        for ccd in range(4):
            cpus = [c for c in range(64) if CCD[c] == ccd]

            def vals(fn):
                out = []
                for s in W:
                    v = [int(s["freq"][c]) for c in cpus if s["freq"].get(c) not in (None, "") and str(s["freq"][c]).isdigit()]
                    if v:
                        out.append(fn(v) / 1e6)
                return out
            fr, fr2, fr3 = vals(min), vals(max), vals(lambda v: sum(v) / len(v))
            if fr:
                print(f"    CCD{ccd} (cpus {cpus[0]}-{cpus[-1]}) requested P-state GHz over the window: lowest cpu min {min(fr):.2f} mean {sum(fr) / len(fr):.2f} | highest cpu mean {sum(fr2) / len(fr2):.2f} | all-cpu mean {sum(fr3) / len(fr3):.2f}")
        # per-thread deltas: each thread from its first to its last sample in the window
        first, last = {}, {}
        for s in W:
            for k, v in s["thr"].items():
                first.setdefault(k, v)
                last[k] = v
        ta, tb = first, last
        groups = defaultdict(lambda: dict(cpu=0.0, rq=0.0, vol=0, nvol=0, n=0, names=set()))
        rows = []
        for k in tb:
            if int(k.split("/")[0]) == os.getpid() or tb[k]["name"].startswith("sampler") or tb[k]["allow"] == "39" and tb[k]["name"] == "python3" and k.endswith(k.split("/")[0]):
                continue
            x, y = ta[k], tb[k]
            cpu_s = ((y["ut"] - x["ut"]) + (y["sti"] - x["sti"])) / 100.0
            rq = (y["rq"] - x["rq"]) / 1e9
            rows.append((cpu_s, k, y, rq, (y["vol"] - x["vol"]) if y["vol"] is not None and x["vol"] is not None else None,
                         (y["nvol"] - x["nvol"]) if y["nvol"] is not None and x["nvol"] is not None else None, x, (y["oncpu"] - x["oncpu"]) / 1e9))
        rows.sort(key=lambda z: -z[0])
        print(f"    {'thread':>14} {'cpu_s':>7} {'oncpu_s':>7} {'rq_wait_s':>8} {'vol':>6} {'nvol':>5}  allow        last_cpus")
        for cpu_s, k, y, rq, dv, dn, x, oncpu in rows:
            if cpu_s < 0.05 and not all_threads:
                continue
            g = groups[y["allow"]]
            g["cpu"] += cpu_s; g["rq"] += rq; g["vol"] += dv or 0; g["nvol"] += dn or 0; g["n"] += 1; g["names"].add(y["name"])
            # last cpu seen over the window
            cp = sorted({s["thr"][k]["cpu"] for s in W if k in s["thr"]})
            print(f"    {k:>14} {cpu_s:7.2f} {oncpu:7.2f} {rq:8.3f} {dv if dv is not None else -1:6d} {dn if dn is not None else -1:5d}  {y['allow']:<12} {cp[:6]}{'..' if len(cp) > 6 else ''} {y['name']}")
        for allow, g in groups.items():
            print(f"    SUM allow={allow:<12} threads={g['n']:<3} cpu_s={g['cpu']:.2f} ({100 * g['cpu'] / (b['t'] - a['t']):.0f}% of a core each on avg / {100 * g['cpu'] / (b['t'] - a['t']) / max(g['n'], 1):.0f}%) rq_wait_s={g['rq']:.3f} vol={g['vol']} nvol={g['nvol']} names={sorted(g['names'])[:3]}")
        # DRAM-latency probes (memprobe chase) in the window
        import glob, os as _os
        tag = _os.path.basename(f).split("_")[-2] if "_seg" in f or f.endswith("_seg0.json") else None
        m = __import__("re").search(r"_(fp32|fp64|mixed-plan)_([a-z0-9]+)(_seg\d)?\.json$", _os.path.basename(f))
        if m:
            tag = m.group(2)
        chdir = _os.path.expanduser("~/c4_runs/wave14_netspeed_two_workers")
        for cf in sorted(glob.glob(f"{chdir}/chase_{tag}_*.jsonl")):
            cpu = cf.rsplit("_", 1)[1].split(".")[0]
            v = []
            offs = sorted(x["t"] - x["mono"] for x in S if "mono" in x)
            off = offs[len(offs) // 2] if offs else 0.0          # the probes print CLOCK_MONOTONIC; run_t_abs is epoch
            for ln in open(cf):
                try:
                    d = json.loads(ln)
                except Exception:      # noqa: BLE001
                    continue
                if t0 <= d["t"] + off <= t1:
                    v.append(d["ns_per_load"])
            if v:
                print(f"    DRAM latency probe cpu{cpu} (CCD{CCD[int(cpu)]}): mean {sum(v) / len(v):.0f} ns  min {min(v):.0f}  max {max(v):.0f}  (n={len(v)})")
        g = [s for s in S if "gpu" in s and t0 - 0.3 <= s["t"] <= t1 + 0.3]
        if g:
            print("    nvidia-smi in window (first / mid / last):")
            for s in (g[0], g[len(g) // 2], g[-1]):
                print("      ", s["t"] - t0, s["gpu"])


if __name__ == "__main__":
    main()
