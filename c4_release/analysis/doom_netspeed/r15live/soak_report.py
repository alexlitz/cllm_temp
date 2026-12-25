"""(wave 15) the table of a sustained two-GPU replay (soak_chain.sh).  *[draft — AI-written, pending review]*
    soak_report.py DIR -> DIR/report.json + a table
Every frame against the reference VM's; fps over the whole run (the first replay's start to the last verified frame, the
restarts between replays included) and within the replays; fps per second and per 30-second window; frame time (the time
between consecutive verifications on the merged timeline of the two GPUs, and per GPU) p50 / p95 / p99 / max; gaps."""
import glob
import json
import re
import sys
from pathlib import Path


def q(v, p):
    if not v:
        return None
    v = sorted(v)
    return round(v[min(len(v) - 1, int(p * len(v)))], 2)


def main():
    D = Path(sys.argv[1])
    runs = sorted(glob.glob(str(D / "segments_soak*_r*.json")), key=lambda p: int(re.search(r"_r(\d+)(?:_seg\d+)?\.json$", p).group(1)))
    mains = [p for p in runs if "_seg" not in Path(p).name]
    T, per_dev, reps = [], {}, []
    frames = equal = tokens = 0
    accepted = True
    gaps_m, restarts = [], []
    prev_last = None
    for mp in mains:
        m = json.loads(Path(mp).read_text())
        accepted = accepted and bool(m.get("accepted"))
        ts, t0s = [], []
        for sp in sorted(glob.glob(mp.replace(".json", "_seg*.json"))):
            s = json.loads(Path(sp).read_text())
            fv = s.get("frames_verified") or []
            t = [f["t_abs"] for f in fv]
            ts += t
            per_dev.setdefault(str(s.get("dev")), []).extend([(b - a) * 1000.0 for a, b in zip(t, t[1:])])
            t0s.append(s["run_t_abs"][0])
            equal += sum(1 for f in fv if f.get("equal"))
            frames += len(fv)
            tokens += int(s.get("tokens") or 0)
        ts.sort()
        gaps_m += [(b - a) * 1000.0 for a, b in zip(ts, ts[1:])]
        if prev_last is not None:
            restarts.append(round(ts[0] - prev_last, 3))
        prev_last = ts[-1]
        T += ts
        t0 = min(t0s)
        reps.append(dict(run=Path(mp).name, accepted=m.get("accepted"), frames=m.get("frames"), frames_equal=m.get("frames_equal"),
                         seams_equal=all(x.get("equal") for x in m.get("seams") or []), t_start=t0, span_s=round(ts[-1] - t0, 2),
                         fps=round(len(ts) / (ts[-1] - t0), 2), fps_decode_span=m.get("verified_fps_decode_span"),
                         fps_wall_span=m.get("verified_fps_wall_span"),
                         streams=[str(x.get("stream_sha256"))[:12] for x in m.get("segments") or []]))
    if not T:
        print("no accepted replay in", D)
        return 1
    T0, T1 = reps[0]["t_start"], max(T)
    wall = T1 - T0
    series = [0] * (int(wall) + 1)
    for t in T:
        series[int(t - T0)] += 1
    win = [round(sum(series[i:i + 30]) / max(min(30, len(series) - i), 1), 2) for i in range(0, len(series), 30)]
    full = win[:-1] if len(win) > 1 and len(series) % 30 else win
    gs = sorted(gaps_m, reverse=True)
    k1 = max(1, len(gs) // 100)
    ms, me = [json.loads((D / n).read_text()) if (D / n).exists() else {} for n in ("machine_start.json", "machine_end.json")]
    res = (D / "resources.txt").read_text().splitlines() if (D / "resources.txt").exists() else []
    rep = dict(what="sustained two-GPU replay of a committed key log (two segments at the same time, one persistent worker pair), every frame against the reference VM",
               replays=len(reps), frames=frames, frames_equal_reference=equal, every_replay_accepted=accepted, tokens_checked=tokens,
               wall_s=round(wall, 2), fps=dict(whole_run_restarts_included=round(len(T) / wall, 3),
                                             within_replays=round(len(T) / sum(r["span_s"] for r in reps), 3)),
               fps_per_second=series, fps_per_30s=dict(first=full[0], last=full[-1], worst=min(full), series=win),
               frame_time_ms_merged=dict(p50=q(gaps_m, .5), p95=q(gaps_m, .95), p99=q(gaps_m, .99), max=q(gaps_m, 1.0)),
               frame_time_ms_per_gpu={d: dict(p50=q(g, .5), p95=q(g, .95), p99=q(g, .99), max=q(g, 1.0)) for d, g in per_dev.items()},
               one_pct_low_fps_merged=round(1000.0 / (sum(gs[:k1]) / k1), 2),
               gaps_merged=dict(over_100ms=sum(1 for g in gaps_m if g > 100), over_250ms=sum(1 for g in gaps_m if g > 250), over_1s=sum(1 for g in gaps_m if g > 1000)),
               gaps_per_gpu={d: dict(over_100ms=sum(1 for x in g if x > 100), over_250ms=sum(1 for x in g if x > 250), over_1s=sum(1 for x in g if x > 1000)) for d, g in per_dev.items()},
               restart_gaps_s=restarts, per_replay=reps, resources_i_t_pid_rsskb_gpumib_shmmb=res,
               machine=dict(load_start=ms.get("loadavg"), load_end=me.get("loadavg"), gpu_apps_start=ms.get("gpu_apps"), gpu_apps_end=me.get("gpu_apps")))
    (D / "report.json").write_text(json.dumps(rep, indent=1))
    print(f"replays {len(reps)}  frames {frames}  equal to the reference {equal}  every replay accepted {accepted}  tokens checked {tokens}")
    print(f"fps            {rep['fps']['whole_run_restarts_included']} whole run ({rep['wall_s']} s, restarts included); {rep['fps']['within_replays']} within replays; per replay {[r['fps'] for r in reps]}")
    print(f"per 30 s       first {full[0]}  last {full[-1]}  worst {min(full)}  {win}")
    f = rep["frame_time_ms_merged"]
    print(f"frame time ms  merged p50 {f['p50']} p95 {f['p95']} p99 {f['p99']} max {f['max']}; 1% low {rep['one_pct_low_fps_merged']} fps; per GPU {json.dumps(rep['frame_time_ms_per_gpu'])}")
    print(f"gaps           merged {json.dumps(rep['gaps_merged'])}; per GPU {json.dumps(rep['gaps_per_gpu'])}; restarts {restarts}")
    print(f"machine        load start {ms.get('loadavg')} end {me.get('loadavg')}")
    for ln in res[:2] + res[-2:]:
        print("resources     ", ln)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
