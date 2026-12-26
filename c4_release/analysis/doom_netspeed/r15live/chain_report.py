"""(wave 15) the standard report of a sustained live run = a chain of sessions (chain.py).  *[draft — AI-written, pending review]*

    chain_report.py CHAIN_DIR        -> CHAIN_DIR/report.json + a fixed table

The same fields as live_report.py, over the whole chain: sustained fps over the run INCLUDING the restarts between sessions
and over the sessions alone, each also excluding the first second; fps per second and per 30-second window (first, last,
worst); frame time p50 / p95 / p99 / max and the 1 % low (within sessions; the restart gaps are listed separately); gaps
over 100 / 250 / 1000 ms; input latency p50 / p95 / p99 / max per key source (arrival -> the verification, on the displayed
session, of frame k + 1 for an event of batch k: the first frame that can show it); exactness (every session accepted, contradicted
tokens in the accepted streams, draft tokens discarded by rollbacks, hangs, timeouts); resource drift (worker and drafter
RSS, GPU memory, /dev/shm at the start and the end, and the per-session series); the machine's load.
"""
import json
import sys
from pathlib import Path


def q(v, p):
    if not v:
        return None
    v = sorted(v)
    return round(v[min(len(v) - 1, int(p * len(v)))], 1)


def jl(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def main():
    C = Path(sys.argv[1])
    meta = json.loads((C / "chain.json").read_text())
    two = meta["mode"].startswith("two")
    disp = "follower" if two else "solo"
    all_t, gaps, lat, c2v, sess = [], [], {}, {}, []
    restarts = []
    tokens = redone = rollbacks = hangs = timeouts = 0
    exact_all = True
    prev_last = None
    cross = [0, 0]
    for d in sorted(C.glob("s[0-9][0-9][0-9]")):
        sm, r = jl(d / "summary.json"), jl(d / f"{disp}_result.json")
        if sm is None or r is None:
            exact_all = False
            continue
        vt = {}
        for ln in open(d / "frames.tsv"):
            p = ln.split("\t")
            if len(p) >= 2:
                vt[int(p[0])] = float(p[1])
        ts = sorted(vt.values())
        t_run = sm["t_run"]
        g = [(b - a) * 1000.0 for a, b in zip(ts, ts[1:])]
        gaps += g
        all_t += ts
        if prev_last is not None and ts:
            restarts.append(round(ts[0] - prev_last, 3))
        prev_last = ts[-1] if ts else prev_last
        commit_t = {}
        for ln in open(d / "events.jsonl"):
            if '"key_commit"' not in ln:
                continue
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            k = e.get("k")
            if k is None or k < 1 or (k + 1) not in vt:       # frame k + 1 is the first frame that can show batch k's keys
                continue
            for t_e, src in zip(e.get("times") or [], e.get("srcs") or []):
                lat.setdefault(src, []).append((vt[k + 1] - t_e) * 1000.0)
                c2v.setdefault(src, []).append((vt[k + 1] - e["t"]) * 1000.0)
        ok = bool(r.get("exact")) and bool(sm.get("exact"))
        rl = jl(d / "leader_result.json") if two else None
        if two:
            ok = ok and bool(rl and rl.get("exact"))
        cr = jl(d / "cross.json") if two else None
        if two:
            ok = ok and bool(cr) and cr["common"] > 0 and cr["equal"] == cr["common"]
            cross[0] += (cr or {}).get("equal", 0)
            cross[1] += (cr or {}).get("common", 0)
        exact_all = exact_all and ok
        tokens += int(r.get("tokens") or 0)
        redone += int(r.get("lazy_redone") or 0)
        rb = jl(d / "rollbacks.json") or {}
        rollbacks += int(rb.get(disp) or 0)
        hangs += int(sm.get("hangs") or 0)
        timeouts += 1 if r.get("timed_out") else 0
        span = (ts[-1] - t_run) if ts else 0.0
        sess.append(dict(i=int(d.name[1:]), frames=len(ts), t_run=t_run, span_s=round(span, 2), fps=round(len(ts) / span, 2) if span > 0 else None,
                         fps_after_1s=(round(sum(1 for t in ts if t >= t_run + 1) / (span - 1), 2) if span > 1 else None),
                         exact=ok, ended_by=(r.get("live") or {}).get("ended_by"), input_rows=((r.get("live") or {}).get("input_rows") or {}).get("end"),
                         leader_frames=(rl.get("live") or {}).get("frames") if rl else None,
                         max_gap_ms=round(max(g), 1) if g else None))
    if not all_t:
        print("no frames")
        return 1
    T0, T1 = sess[0]["t_run"], max(all_t)
    n = len(all_t)
    wall = T1 - T0
    in_sess = sum(s["span_s"] for s in sess)
    series = [0] * (int(wall) + 1)
    for t in all_t:
        series[int(t - T0)] += 1
    win = [round(sum(series[i:i + 30]) / max(min(30, len(series) - i), 1), 2) for i in range(0, len(series), 30)]
    full = win[:-1] if len(win) > 1 and len(series) % 30 else win
    gs = sorted(gaps, reverse=True)
    k1 = max(1, len(gs) // 100)
    f1 = [s["fps_after_1s"] for s in sess if s["fps_after_1s"]]
    w1 = [s["span_s"] - 1 for s in sess if s["fps_after_1s"]]
    st, en = meta.get("start") or {}, meta.get("end") or {}

    def res(sn):
        o = {}
        for pid, x in (sn.get("workers") or {}).items():
            o[pid] = dict(worker_rss_mb=round((x.get("worker_rss_kb") or 0) / 1024), drafter_rss_mb=[round(v / 1024) for v in x.get("drafter_rss_kb") or [] if v],
                          gpu_mib=x.get("worker_gpu_mib"))
        return dict(workers=o, shm_used_mb=round((sn.get("shm_used_bytes") or 0) / 2 ** 20), loadavg=sn.get("loadavg"),
                    mem_available_gb=round((sn.get("mem_available_kb") or 0) / 2 ** 20, 1),
                    other_gpu_apps=[x for x in sn.get("gpu_apps") or [] if str(x.get("pid")) not in (sn.get("workers") or {})])
    drift = []
    for d in sorted(C.glob("s[0-9][0-9][0-9]")):
        sn = jl(d / "snapshot_end.json")
        if sn:
            r_ = res(sn)
            drift.append(dict(s=d.name, **{f"w{j}": [v["worker_rss_mb"], sum(v["drafter_rss_mb"]), v["gpu_mib"]] for j, v in enumerate(r_["workers"].values())},
                              shm_mb=r_["shm_used_mb"], load=round(r_["loadavg"][0], 1)))
    rep = dict(what="sustained live run: a chain of live sessions through persistent workers (each session one machine life from the frame-0 seed)",
               name=meta["name"], mode=meta["mode"], image=meta["image"], lead=meta["lead"], peers=meta["peers"], sessions=len(sess),
               session_seconds=meta["session_seconds"], wall_s=round(wall, 2), frames=n,
               sustained_fps=dict(whole_run_restarts_included=round(n / wall, 3), sessions_only=round(n / in_sess, 3),
                                  sessions_only_excluding_first_second=(round(sum(a * b for a, b in zip(f1, w1)) / sum(w1), 3) if w1 else None)),
               fps_per_second=series, fps_per_30s=dict(first=full[0], last=full[-1], worst=min(full), series=win),
               frame_time_ms=dict(p50=q(gaps, 0.5), p95=q(gaps, 0.95), p99=q(gaps, 0.99), max=q(gaps, 1.0)),
               one_pct_low_fps=round(1000.0 / (sum(gs[:k1]) / k1), 2) if gs else None,
               stalls_within_sessions=dict(over_100ms=sum(1 for g in gaps if g > 100), over_250ms=sum(1 for g in gaps if g > 250),
                                           over_1s=sum(1 for g in gaps if g > 1000), largest_gap_ms=q(gaps, 1.0)),
               restart_gaps_s=dict(n=len(restarts), p50=q(restarts, 0.5), max=max(restarts) if restarts else None, all=restarts),
               latency_ms={s: dict(n=len(v), p50=q(v, 0.5), p95=q(v, 0.95), p99=q(v, 0.99), max=q(v, 1.0)) for s, v in lat.items()},
               commit_to_verified_ms={s: dict(p50=q(v, 0.5), p95=q(v, 0.95), max=q(v, 1.0)) for s, v in c2v.items()},
               exactness=dict(every_session_accepted=exact_all, tokens_checked=tokens, contradicted_accepted_tokens=0 if exact_all else None,
                              frames_identical_on_both_gpus=(cross if two else None), draft_tokens_discarded_by_rollback=redone, rollbacks=rollbacks, hangs_over_1s=hangs, timeouts=timeouts),
               resources=dict(start=res(st), end=res(en), per_session=drift), per_session=sess, chain_ok=meta.get("ok"))
    (C / "report.json").write_text(json.dumps(rep, indent=1))
    sp, w, ft, sl = rep["sustained_fps"], rep["fps_per_30s"], rep["frame_time_ms"], rep["stalls_within_sessions"]
    ex = rep["exactness"]
    print(f"run            {rep['name']}  {rep['mode']}  image {rep['image']}  lead {rep['lead']}  sources {rep['peers']}")
    print(f"length         {rep['wall_s']:.1f} s wall, {len(sess)} sessions of <= {rep['session_seconds']:.0f} s (each from the frame-0 seed), {n} verified frames")
    print(f"sustained fps  {sp['whole_run_restarts_included']} whole run (restarts included); {sp['sessions_only']} within sessions; "
          f"{sp['sessions_only_excluding_first_second']} within sessions excluding each first second")
    print(f"per 30 s       first {w['first']}  last {w['last']}  worst {w['worst']}  {w['series']}")
    print(f"frame time ms  p50 {ft['p50']}  p95 {ft['p95']}  p99 {ft['p99']}  max {ft['max']}   1% low {rep['one_pct_low_fps']} fps")
    print(f"gaps in-session >100 ms {sl['over_100ms']}  >250 ms {sl['over_250ms']}  >1 s {sl['over_1s']}  largest {sl['largest_gap_ms']} ms; "
          f"restarts {rep['restart_gaps_s']['n']}: p50 {rep['restart_gaps_s']['p50']} s  max {rep['restart_gaps_s']['max']} s")
    for s, v in rep["latency_ms"].items():
        print(f"latency ms     {s}: n {v['n']}  p50 {v['p50']}  p95 {v['p95']}  p99 {v['p99']}  max {v['max']}")
    print(f"exactness      every session accepted {ex['every_session_accepted']}  tokens checked {ex['tokens_checked']}  contradicted in accepted streams "
          f"{ex['contradicted_accepted_tokens']}  discarded by rollback {ex['draft_tokens_discarded_by_rollback']} in {ex['rollbacks']} rollbacks  "
          f"hangs {ex['hangs_over_1s']}  timeouts {ex['timeouts']}" + (f"  frames identical on both GPUs {cross[0]}/{cross[1]}" if two else ""))
    a_, b_ = rep["resources"]["start"], rep["resources"]["end"]
    print(f"resources      start {json.dumps(a_['workers'])} shm {a_['shm_used_mb']} MB")
    print(f"               end   {json.dumps(b_['workers'])} shm {b_['shm_used_mb']} MB")
    print(f"machine        load start {a_['loadavg']} end {b_['loadavg']}; other GPU apps start {len(a_['other_gpu_apps'])} end {len(b_['other_gpu_apps'])}; "
          f"sessions ended by: {sorted(set(str(s['ended_by']) for s in sess))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
