"""The standard report of a live session (wave 15; owner 2026-12-24: "I want to measure for like ongoing fps") — the same
fields for a 60-second test and a 30-minute run.  *[draft — AI-written, pending review]*

    python analysis/doom_netspeed/r15live/live_report.py SESSION_DIR OUTDIR [--mode "one GPU"] [--worker fresh|persistent]
                                                     [--from "frame-0 seed"|boot] [--name NAME]

SESSION_DIR holds the orchestrator's records (summary.json, frames.tsv, events.jsonl); OUTDIR the run's (result.json,
machine_start.json, machine_end.json, processes_during.json, resources.json, sampler.jsonl -- live_job.py writes them all,
live.sh / base.sh the machine snapshots).  Writes OUTDIR/report.json and prints a fixed short table:
  * sustained fps = verified frames / wall time over the whole session, and the same excluding the first second;
  * the per-second fps series and fps per 30-second window (first, last, worst) — so drift shows;
  * verified-frame time distribution p50 / p95 / p99 / max ms and the "1 % low" (mean fps over the worst 1 % of frames);
  * stalls: gaps over 100 ms / 250 ms / 1 s between consecutive verified frames, with the largest gap;
  * exactness: tokens checked, drafted tokens the network contradicted in the accepted stream (must be 0), draft tokens
    discarded by a lazy rollback, rollbacks, rejected segments, hangs, timeouts;
  * input latency p50 / p95 / max per key source;
  * the pair's resource drift (worker and drafter RSS, GPU memory, /dev/shm: start and end), CPU temperature and GPU
    clocks / temperature over the session (sampler.jsonl), the machine state at the start and what else ran.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def pct(v, p):
    if not v:
        return None
    v = sorted(v)
    return round(v[min(len(v) - 1, int(p * len(v)))], 1)


def stats(v, nd=1):
    if not v:
        return None
    v = sorted(v)
    return dict(n=len(v), p50=round(v[len(v) // 2], nd), p95=round(v[min(len(v) - 1, int(0.95 * len(v)))], nd),
                p99=round(v[min(len(v) - 1, int(0.99 * len(v)))], nd), min=round(v[0], nd), max=round(v[-1], nd),
                mean=round(sum(v) / len(v), nd))


def sampler_summary(path, t0, t1, dev_index):
    cpu, gpu_temp, gpu_clk, gpu_power, loads = [], [], [], [], []
    if not path.exists():
        return None
    for ln in open(path):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if not (t0 <= r.get("t", 0) <= t1):
            continue
        if "temp" in r:
            for k, v in (r.get("temp") or {}).items():
                try:
                    cpu.append(float(v) / 1000.0)
                except ValueError:
                    pass
            try:
                loads.append(float(r["loadavg"][0]))
            except (KeyError, ValueError, IndexError):
                pass
        if "gpu" in r:
            for g in r["gpu"]:
                p = [x.strip() for x in g.split(",")]
                if len(p) >= 4 and p[0] == str(dev_index):
                    try:
                        gpu_clk.append(float(p[1]))
                        gpu_power.append(float(p[2]))
                        gpu_temp.append(float(p[3]))
                    except ValueError:
                        pass
    if not cpu and not gpu_temp:
        return None
    return dict(cpu_temp_c=stats(cpu), gpu_temp_c=stats(gpu_temp), gpu_clock_sm_mhz=stats(gpu_clk), gpu_power_w=stats(gpu_power),
                loadavg_1m=stats(loads, 2))


def jload(p):
    """a JSON file that may be missing or empty (a snapshot that failed): None then"""
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("out")
    ap.add_argument("--mode", default="one GPU")
    ap.add_argument("--worker", default="fresh", help="fresh process | persistent worker")
    ap.add_argument("--from", dest="from_", default="frame-0 seed")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    S, O = Path(a.session), Path(a.out)
    s = json.loads((S / "summary.json").read_text())
    r = json.loads((O / "result.json").read_text())
    info = s.get("info") or {}
    t_run = s["t_run"]
    vt = []
    for ln in open(S / "frames.tsv"):
        p = ln.split("\t")
        if len(p) >= 2:
            vt.append((int(p[0]), float(p[1])))
    vt.sort(key=lambda x: x[1])
    t_first, t_last = vt[0][1], vt[-1][1]
    n = len(vt)
    after1 = [t for _, t in vt if t >= t_run + 1.0]
    dur = max(t_last - t_run, 1e-9)
    per_sec = {}
    for _, t in vt:
        sec = int(t - t_run)
        per_sec[sec] = per_sec.get(sec, 0) + 1
    total_secs = int(t_last - t_run) + 1
    series = [per_sec.get(i, 0) for i in range(total_secs)]
    win = 30
    windows = [round(sum(series[i:i + win]) / max(min(win, total_secs - i), 1), 2) for i in range(0, total_secs, win)]
    gaps = [(b[1] - a_[1]) * 1000.0 for a_, b in zip(vt, vt[1:])]
    gaps_sorted = sorted(gaps, reverse=True)
    k = max(1, len(gaps_sorted) // 100)
    worst1 = gaps_sorted[:k]
    res = jload(O / "resources.json")
    ms = jload(O / "machine_start.json")
    me = jload(O / "machine_end.json")
    during = jload(O / "processes_during.json")
    dev_index = 0
    try:
        dev_index = int(str(info.get("dev", "cuda:0")).split(":")[-1])
    except ValueError:
        pass
    exact = bool(r.get("exact")) and bool(s.get("exact"))
    log_frames = O / "log.jsonl"
    rollbacks = None
    if log_frames.exists():
        rollbacks = sum(1 for ln in open(log_frames) if '"event": "lazy_rollback"' in ln)
    rep = dict(
        what="live session: ongoing fps, latency, exactness, resources (the standard report of the live mode)",
        name=a.name or O.name, mode=a.mode, worker=a.worker, image=info.get("image"), start=info.get("from", a.from_),
        lead=s["lead"], key_sources=list((s.get("latency_ms") or {}).keys()), dev=info.get("dev"),
        t_start=t_run, t_first_frame=t_first, t_end=t_last, session_s=round(t_last - t_run, 3),
        sustained_fps=dict(over_the_session=round(n / dur, 3), excluding_first_second=(round(len(after1) / max(t_last - t_run - 1.0, 1e-9), 3)
                                                                      if after1 else None)),
        fps_per_second=series,
        fps_per_30s=dict(first=windows[0] if windows else None, last=windows[-1] if windows else None,
                         worst=min(windows) if windows else None, series=windows),
        frame_time_ms=dict(p50=pct(gaps, 0.5), p95=pct(gaps, 0.95), p99=pct(gaps, 0.99), max=pct(gaps, 1.0)),
        one_pct_low_fps=(round(1000.0 / (sum(worst1) / len(worst1)), 2) if worst1 and sum(worst1) > 0 else None),
        stalls=dict(over_100ms=sum(1 for g in gaps if g > 100), over_250ms=sum(1 for g in gaps if g > 250),
                    over_1s=sum(1 for g in gaps if g > 1000), largest_gap_ms=pct(gaps, 1.0)),
        exactness=dict(tokens_checked=r.get("tokens"), exact=exact,
                       contradicted_accepted_tokens=(0 if exact else None),
                       first_bad=r.get("first_bad") if not exact else None,
                       draft_tokens_discarded_by_rollback=r.get("lazy_redone", s.get("rejected_draft_tokens")),
                       rollbacks=rollbacks, segments=1,
                       rejected_segments=(0 if exact else 1), hangs=s.get("hangs"), timeouts=(1 if r.get("timed_out") else 0)),
        latency_ms={k: {q: v.get(q) for q in ("n", "p50", "p95", "p99", "max", "min", "mean")}
                    for k, v in (s.get("latency_ms") or {}).items()},
        resources=(dict(worker_rss_mb=[round(res["start"]["worker_rss_kb"] / 1024), round(res["end"]["worker_rss_kb"] / 1024)],
                        drafter_rss_mb=[[round(x / 1024) for x in res["start"]["drafter_rss_kb"] if x],
                                        [round(x / 1024) for x in res["end"]["drafter_rss_kb"] if x]],
                        worker_gpu_mib=[res["start"]["worker_gpu_mib"], res["end"]["worker_gpu_mib"]],
                        shm_used_mb=[round(res["start"]["shm_used_bytes"] / 2 ** 20), round(res["end"]["shm_used_bytes"] / 2 ** 20)])
                   if res else None),
        temperatures=sampler_summary(O / "sampler.jsonl", t_run, t_last, dev_index),
        machine_at_start=(dict(loadavg=ms["loadavg"], mem_available_gb=round(ms["mem"].get("MemAvailable_kb", 0) / 2 ** 20, 1),
                               other_gpu_apps=[x for x in ms["gpu_apps"] if x["pid"] != r.get("worker_pid")],
                               largest_processes=ms["largest_processes"][:8]) if ms else None),
        machine_at_end=(dict(loadavg=me["loadavg"], mem_available_gb=round(me["mem"].get("MemAvailable_kb", 0) / 2 ** 20, 1),
                             other_gpu_apps=me["gpu_apps"]) if me else None),
        ran_during=(dict(n=len(during), processes=during) if during is not None else None),
    )
    (O / "report.json").write_text(json.dumps(rep, indent=1))
    sp, w, ft, st = rep["sustained_fps"], rep["fps_per_30s"], rep["frame_time_ms"], rep["stalls"]
    ex, lat = rep["exactness"], rep["latency_ms"]
    print(f"session        {rep['name']}  image {rep['image']}  {rep['mode']}  {rep['worker']} worker  from {rep['start']}  lead {rep['lead']}  "
          f"sources {rep['key_sources']}")
    print(f"length         {rep['session_s']:.1f} s, {n} verified frames")
    print(f"sustained fps  {sp['over_the_session']} over the session; {sp['excluding_first_second']} excluding the first second")
    print(f"per 30 s       first {w['first']}  last {w['last']}  worst {w['worst']}  {w['series']}")
    print(f"frame time ms  p50 {ft['p50']}  p95 {ft['p95']}  p99 {ft['p99']}  max {ft['max']}   1% low {rep['one_pct_low_fps']} fps")
    print(f"stalls         >100 ms {st['over_100ms']}  >250 ms {st['over_250ms']}  >1 s {st['over_1s']}  largest {st['largest_gap_ms']} ms")
    print(f"exactness      tokens {ex['tokens_checked']}  contradicted in accepted stream {ex['contradicted_accepted_tokens']}  "
          f"discarded by rollback {ex['draft_tokens_discarded_by_rollback']} in {ex['rollbacks']} rollbacks  rejected segments "
          f"{ex['rejected_segments']}  hangs {ex['hangs']}  timeouts {ex['timeouts']}")
    for k, v in lat.items():
        print(f"latency ms     {k}: n {v['n']}  p50 {v['p50']}  p95 {v['p95']}  max {v['max']}")
    rs, tp = rep["resources"], rep["temperatures"]
    if rs:
        print(f"resources      worker RSS MB {rs['worker_rss_mb']}  drafter RSS MB {rs['drafter_rss_mb']}  GPU MiB {rs['worker_gpu_mib']}  "
              f"/dev/shm MB {rs['shm_used_mb']}  (start, end)")
    if tp:
        c = tp["cpu_temp_c"] or {}
        g = tp["gpu_temp_c"] or {}
        k_ = tp["gpu_clock_sm_mhz"] or {}
        print(f"temperatures   CPU C p50/max {c.get('p50')}/{c.get('max')}  GPU C p50/max {g.get('p50')}/{g.get('max')}  "
              f"GPU SM MHz p50/min {k_.get('p50')}/{k_.get('min')}")
    m = rep["machine_at_start"]
    if m:
        print(f"machine start  load {m['loadavg'][0]:.2f}/{m['loadavg'][1]:.2f}/{m['loadavg'][2]:.2f}  mem available {m['mem_available_gb']} GB  "
              f"other GPU apps {len(m['other_gpu_apps'])}  processes seen during: {rep['ran_during']['n'] if rep['ran_during'] else 'not recorded'}")


if __name__ == "__main__":
    main()
