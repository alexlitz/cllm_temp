#!/usr/bin/env python3
"""session_report.py -- the sustained-play report of ANY live session directory, from its files alone.

*[draft -- AI-written, pending review]*

    python3 session_report.py SESSION_DIR [--out OUTDIR] [--driver-out DIR] [--json]
    python3 session_report.py --table DIR DIR ...          # one markdown row per session

Works on a directory written by the mock (mock_driver.py), by the doom_play adapter and by the GPU
driver's live mode (c4_min/minparam_frames/live_play.py on wave15-live-input), with or without a
front-end attached.  Reads what is there:

  frames.tsv            k, verified_t, event_t                      (the driver)      required
  events.jsonl          key_commit (and, GPU driver, key_event) records                for the latency
  front_frames.tsv      k, verified_t, event_t, display_t            (the front-end)   displayed-frame figures
  front_keys.jsonl      the front-end's key events                                     when the driver logs none
  front_resource.tsv, driver_resource.tsv   t, RSS kB, RAM-disk kB used, frames        resource drift
  summary.json, summary_front.json, info.json                                           cross-checks

and reports, for the verified frames and (when a front-end ran) for the displayed frames:

  sustained fps over the whole session and excluding the first second; the per-second series and the
  per-30-second windows (first, last, worst); frame time p50 / p95 / p99 / max; the 1 % low; gaps over
  100 / 250 / 1000 ms and the largest (sustained.frame_series: one implementation);
  input latency = key event -> the first verified frame showing it (and -> that frame on screen),
  p50 / p95 / p99 / max, over all events and per key source;
  resource drift: RSS and RAM-disk use at the start, after 10 s, at the end, and the slope per minute;
  cross-checks against the driver's own summary.json; the differences from the interface text.

The frame of an event.  An event at t belongs to the first commit (k order) whose event_t >= t (the
GPU driver also lists the batch's event times: then by exact time).  The interface's frames.tsv
gives, per frame row, the event_t of the newest event that frame shows; the row whose event_t equals
the commit's is the frame showing the batch.  For the mock and the adapter that is row k; the GPU
driver writes batch k's event_t on row k + 1; its summary.json counted to frame k at first and now
counts to frame k + 1 and says so in `latency_definition` (`driver_rule`).  Both are computed here and the offset is reported:
`latency_ms.verified` follows frames.tsv (the frame the interface says shows the event),
`latency_ms.to_frame_k_verified` is one frame earlier, the older sessions' definition.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liveproto as lp  # noqa: E402
from sustained import frame_series  # noqa: E402

INTERFACE_NAMES = set("up down left right ctrl alt shift space enter esc".split()) | set("0123456789") | set("abcdefghijklmnopqrstuvwxyz")


def read_tsv(path, ncol):
    """Complete rows of a tab-separated file as lists of str ([] when absent)."""
    out = []
    try:
        with open(path) as f:
            for ln in f:
                p = ln.rstrip("\n").split("\t")
                if ln.endswith("\n") and len(p) >= ncol:
                    out.append(p)
    except FileNotFoundError:
        pass
    return out


def batch_row_offset(commits, rows):
    """(offset, votes): batch k's event_t stands on frames.tsv row k + offset."""
    by_et = {}
    for (k, vt, et) in rows:
        if et > 0:
            by_et.setdefault(round(et, 6), k)
    votes = collections.Counter()
    for c in commits:
        et = float(c.get("event_t") or 0.0)
        if et > 0 and round(et, 6) in by_et:
            votes[by_et[round(et, 6)] - int(c["k"])] += 1
    return (votes.most_common(1)[0][0] if votes else 0), {str(k): v for k, v in sorted(votes.items())}


def load(d):
    rows = [(int(p[0]), float(p[1]), float(p[2])) for p in read_tsv(os.path.join(d, lp.FRAMES_TSV), 3)]
    shown = [(int(p[0]), float(p[1]), float(p[2]), None if p[3] in ("None", "nan") else float(p[3]))
             for p in read_tsv(os.path.join(d, "front_frames.tsv"), 4)]
    ev = lp.read_jsonl(os.path.join(d, lp.EVENTS))
    commits = sorted((e for e in ev if e.get("event") == "key_commit"), key=lambda c: int(c["k"]))
    drv_events = [e for e in ev if e.get("event") == "key_event"]
    front_events = [e for e in lp.read_jsonl(os.path.join(d, "front_keys.jsonl")) if e.get("seq") is not None and e.get("name") is not None]
    return {"rows": rows, "shown": shown, "commits": commits, "driver_key_events": drv_events, "front_key_events": front_events,
            "other_events": [e for e in ev if e.get("event") not in ("key_commit", "key_event")],
            "info": lp.read_json_if_present(d, lp.INFO), "summary": lp.read_json_if_present(d, lp.SUMMARY),
            "summary_front": lp.read_json_if_present(d, lp.SUMMARY_FRONT),
            "front_res": lp.read_resource_log(os.path.join(d, "front_resource.tsv")),
            "driver_res": lp.read_resource_log(os.path.join(d, "driver_resource.tsv"))}


def driver_rule(summary):
    """Which of the report's two latencies the driver's summary.json states: since wave 15's fix, to frame k + 1."""
    return "verified" if "frame k + 1" in (summary.get("latency_definition") or "") else "to_frame_k_verified"


def latencies(S):
    """Every key event with its commit, its frame and its latencies (seconds).  Events: the driver's
    key_event records when it logs them (every source, the front-end's included, with the time the
    source gave), else the front-end's journal."""
    rows, commits = S["rows"], S["commits"]
    if S["driver_key_events"]:
        events = [{"t": float(e["t"]), "name": e.get("key"), "down": e.get("type") == 0, "source": e.get("source") or "?", "seq": e.get("seq")}
                  for e in S["driver_key_events"]]
        origin = "events.jsonl key_event"
    else:
        events = [{"t": float(e["t"]), "name": e["name"], "down": bool(e["down"]), "source": "front-end", "seq": e["seq"]} for e in S["front_key_events"]]
        origin = "front_keys.jsonl"
    events.sort(key=lambda e: e["t"])
    off, votes = batch_row_offset(commits, rows)
    vt = {k: v for (k, v, _) in rows}
    dt = {k: d for (k, _, _, d) in S["shown"] if d is not None}
    exact = {}  # the GPU driver lists the event times of each batch
    for c in commits:
        for t in c.get("times") or ():
            exact.setdefault(round(float(t), 6), []).append(c)
    used = collections.Counter()
    j, prev_et = 0, 0.0
    for e in events:
        t = e["t"]
        c = None
        cands = exact.get(round(t, 6))
        if cands:
            c = cands[min(used[round(t, 6)], len(cands) - 1)]  # equal times (one bot decision): in order
            used[round(t, 6)] += 1
            e["commit_by"] = "exact time"
        else:
            while j < len(commits) and not (float(commits[j].get("event_t") or 0.0) >= t):
                prev_et = float(commits[j].get("event_t") or 0.0)
                j += 1
            if j < len(commits):
                c = commits[j]
                e["commit_by"] = "first event_t >= t"
                if not (prev_et < t and float(c["t"]) >= t - 1e-6):
                    e["error"] = "commit does not include the event"
        if c is None:
            e["unresolved"] = "not committed"
            continue
        k = int(c["k"])
        e["k"], e["commit_t"] = k, float(c["t"])
        e["commit_wait"] = float(c["t"]) - t
        if "error" in e:
            continue
        kf = k + off
        e["frame"] = kf
        if kf in vt:
            e["verified"] = vt[kf] - t
            if kf in dt:
                e["displayed"] = dt[kf] - t
        else:
            e["unresolved"] = "frame not verified (the session ended)"
        if k in vt:
            e["to_frame_k_verified"] = vt[k] - t
    return events, origin, off, votes


def _by_source(events, field):
    out = {"all": lp.stats_ms([e[field] for e in events if field in e])}
    for src in sorted({e["source"] for e in events}):
        out[src] = lp.stats_ms([e[field] for e in events if field in e and e["source"] == src])
    return out


def _res(series):
    if not series:
        return None
    t0, t1 = series[0][0], series[-1][0]
    return {"samples": len(series), "seconds": t1 - t0,
            "rss_kb": lp.drift([(t, r) for t, r, _, _ in series]),
            "ramdisk_used_kb": lp.drift([(t, u) for t, _, u, _ in series])}


def report(d, driver_out=None):
    S = load(d)
    rows = S["rows"]
    R = {"what": "live session report: sustained fps, frame times, stalls, input latency, resource drift (session_report.py)",
         "dir": os.path.abspath(d), "info": S["info"]}
    R["files"] = {n: os.path.exists(os.path.join(d, n)) for n in
                  ("keys.json", "info.json", "frames.tsv", "events.jsonl", "summary.json", "front_frames.tsv", "front_keys.jsonl",
                   "summary_front.json", "front_resource.tsv", "driver_resource.tsv")}
    try:
        raw = [n for n in os.listdir(os.path.join(d, "frames")) if n.endswith(".raw")]
        R["raw_frames_on_disk"] = {"n": len(raw), "kb": sum(os.path.getsize(os.path.join(d, "frames", n)) for n in raw) // 1024}
    except FileNotFoundError:
        R["raw_frames_on_disk"] = None
    ks = [k for k, _, _ in rows]
    R["frames"] = {"rows": len(rows), "first_k": ks[0] if ks else None, "last_k": ks[-1] if ks else None,
                   "out_of_order": sum(1 for a, b in zip(ks, ks[1:]) if b <= a),
                   "missing_k": (ks[-1] - ks[0] + 1 - len(set(ks))) if ks else 0}
    R["verified"] = frame_series([v for _, v, _ in rows])
    shown = [s for s in S["shown"] if s[3] is not None]
    if S["shown"]:
        R["displayed"] = frame_series([s[3] for s in shown])
        lags = [s[3] - s[1] for s in shown]
        R["display"] = {"rows": len(S["shown"]), "displayed": len(shown), "not_displayed": len(S["shown"]) - len(shown),
                        "never_seen_by_front_end": len(set(ks) - {s[0] for s in S["shown"]}),
                        "lag_ms": lp.stats_ms(lags), "shown_later_than_250ms": sum(1 for x in lags if x > 0.25),
                        "displayed_minus_verified_fps": (R["displayed"]["fps_whole_session"] - R["verified"]["fps_whole_session"])
                        if R["displayed"]["fps_whole_session"] and R["verified"]["fps_whole_session"] else None}
    else:
        R["displayed"], R["display"] = None, None
    ev, origin, off, votes = latencies(S)
    R["latency_ms"] = {
        "events": len(ev), "events_from": origin,
        "definition": "key event time -> verification of the first frame showing it (frames.tsv: the row carrying its batch's event_t)",
        "frame_row_of_batch_offset": off, "offset_votes": votes,
        "verified": _by_source(ev, "verified"),
        "displayed": _by_source(ev, "displayed") if S["shown"] else None,
        "to_frame_k_verified": _by_source(ev, "to_frame_k_verified"),
        "commit_wait": _by_source(ev, "commit_wait"),
        "errors": sum(1 for e in ev if "error" in e),
        "unresolved": dict(collections.Counter(e["unresolved"] for e in ev if "unresolved" in e)),
        "committed_by": dict(collections.Counter(e["commit_by"] for e in ev if "commit_by" in e))}
    R["commits"] = {"n": len(S["commits"]), "with_events": sum(1 for c in S["commits"] if float(c.get("event_t") or 0) > 0)}
    R["resources"] = {"front_end": _res(S["front_res"]), "driver": _res(S["driver_res"]), "driver_out": None}
    if driver_out:  # the GPU driver's run directory (live_report.py's report.json: worker / drafter RSS, GPU memory)
        for n in ("report.json", "resources.json"):
            o = lp.read_json_if_present(driver_out, n)
            if isinstance(o, dict):
                R["resources"]["driver_out"] = {"file": os.path.join(driver_out, n), "resources": o.get("resources", o if n == "resources.json" else None),
                                                "exactness": o.get("exactness")}
                break
    R["cross_check"] = cross_check(S, R)
    R["interface_differences"] = interface_differences(S, R, ev)
    return R


def cross_check(S, R):
    """This report against the driver's own summary.json (the GPU driver's fields, or the mock's)."""
    s, out = S["summary"], {}
    if not isinstance(s, dict):
        return None
    v = R["verified"]
    if s.get("fps_decode_span") is not None and v["fps_whole_session"]:
        out["fps"] = {"driver_fps_decode_span": s["fps_decode_span"], "report_fps_whole_session": v["fps_whole_session"],
                      "difference": v["fps_whole_session"] - s["fps_decode_span"]}
    m = (s.get("measured") or {}).get("sustained") if isinstance(s.get("measured"), dict) else None
    if m and m.get("fps_whole_session") and v["fps_whole_session"]:
        out["fps"] = {"driver_fps_whole_session": m["fps_whole_session"], "report_fps_whole_session": v["fps_whole_session"],
                      "difference": v["fps_whole_session"] - m["fps_whole_session"]}
    if isinstance(s.get("frame_gap_ms"), dict) and v["frame_time_ms"]["max"] is not None:
        out["frame_gap_max_ms"] = {"driver": s["frame_gap_ms"].get("max"), "report": v["frame_time_ms"]["max"]}
    if s.get("frames") is not None:
        out["frames"] = {"driver": s["frames"], "report": v["frames"]}
    if isinstance(s.get("latency_ms"), dict):  # the GPU driver: per source, to the verification of frame k
        lat = {}
        for src, st in s["latency_ms"].items():
            mine = R["latency_ms"][driver_rule(s)].get(src)
            if isinstance(st, dict) and mine and mine["n"]:
                lat[src] = {"driver_n": st.get("n"), "report_n": mine["n"],
                            "driver_p50_p95_max": [st.get("p50"), st.get("p95"), st.get("max")],
                            "report_same_rule_p50_p95_max": [round(mine[q], 1) for q in ("p50", "p95", "max")],
                            "report_by_frames_tsv_p50_p95_max": [round(R["latency_ms"]["verified"][src][q], 1) if R["latency_ms"]["verified"][src]["n"] else None
                                                                 for q in ("p50", "p95", "max")]}
        out["latency_ms"] = lat
    return out


def interface_differences(S, R, ev):
    """What this directory holds that differs from the interface text (keys.json {"t","seq","keys"},
    info.json, frames/f<k>.raw + frames.tsv k / verified_t / event_t, events.jsonl, summary.json)."""
    D = []
    f = R["files"]
    for n in ("info.json", "frames.tsv", "events.jsonl", "summary.json"):
        if not f[n]:
            D.append(f"{n} is absent")
    if not f["keys.json"]:
        D.append("no keys.json: no front-end wrote keys in this session (the keys came from a source inside the driver)")
    if R["frames"]["first_k"] not in (None, 0):
        D.append(f"frames.tsv starts at k = {R['frames']['first_k']}, not 0 (frame 0 is the seed of the GPU driver's start checkpoint)")
    off = R["latency_ms"]["frame_row_of_batch_offset"]
    if off:
        a, b = R["latency_ms"]["verified"]["all"], R["latency_ms"]["to_frame_k_verified"]["all"]
        D.append(f"frames.tsv row k carries the event_t of batch k - {off} (votes {R['latency_ms']['offset_votes']}); the interface reads row k's event_t as "
                 f"the newest event frame k shows. By frames.tsv an event of batch k is shown by frame k + {off}; an older driver's summary.json counts its latency to "
                 f"the verification of frame k. The two differ by {off} frame(s): p50 {a['p50']:.1f} ms by frames.tsv, {b['p50']:.1f} ms to frame k"
                 if a["n"] and b["n"] else f"frames.tsv row k carries the event_t of batch k - {off}")
    cs = S["commits"]
    if any("types" in c for c in cs):
        D.append('key_commit "keys" lists the key names of the batch\'s EVENTS (with "types" 0 = down / 1 = up, "times", "srcs"), not the held set; '
                 "a reader that wants the held set must replay the events")
    if S["driver_key_events"]:
        D.append("events.jsonl also holds key_event records (one per event, with its source) and session_end; readers must skip unknown events")
    names = {str(n) for c in cs for n in (c.get("keys") or ())} | {str(e["name"]) for e in ev if e.get("name")}
    extra = sorted(names - INTERFACE_NAMES)
    if extra:
        D.append(f"key names outside the interface's list: {extra}")
    if R["raw_frames_on_disk"] and R["frames"]["rows"] and R["raw_frames_on_disk"]["n"] < R["frames"]["rows"]:
        D.append(f"frames/ holds {R['raw_frames_on_disk']['n']} raw frames of {R['frames']['rows']} rows (a bounded window, or cleaned after the session)")
    if R["frames"]["out_of_order"] or R["frames"]["missing_k"]:
        D.append(f"frames.tsv: {R['frames']['out_of_order']} rows out of order, {R['frames']['missing_k']} k missing")
    s = S["summary"]
    if isinstance(s, dict) and not (isinstance(s.get("measured"), dict) and "sustained" in s["measured"]):
        D.append("summary.json has no measured.sustained (the front-end's reconciliation line is computed from frames.tsv instead)")
    return D


def f(x, n=1):
    return ("%" + ".%df" % n) % x if isinstance(x, (int, float)) else "-"


def _series_lines(name, s):
    if not s or not s.get("fps_whole_session"):
        return [f"  {name}: no frames"]
    ft, st, w = s["frame_time_ms"], s["stalls"], s["windows_30s"]
    ps = [x for x in s["per_second"] if x is not None]
    return [f"  {name}: {s['frames']} frames over {f(s['session_s'])} s: {f(s['fps_whole_session'], 3)} fps whole session, {f(s['fps_excluding_first_s'], 3)} fps excluding the first second",
            f"    per second: min {f(min(ps))} / median {f(lp.pct(ps, 0.5))} / max {f(max(ps))} fps over {len(ps)} s; 30 s windows ({len(w['series'])}): first {f(w['first'], 2)}, last {f(w['last'], 2)}, worst {f(w['worst'], 2)}",
            f"    frame time ms: p50 {f(ft['p50'])} / p95 {f(ft['p95'])} / p99 {f(ft['p99'])} / max {f(ft['max'])}; 1 % low {f(s['fps_1pct_low'], 2)} fps; "
            f"gaps > 100 ms {st['over_100ms']}, > 250 ms {st['over_250ms']}, > 1 s {st['over_1s']} (largest {f(st['largest_ms'])} ms)"]


def _lat_line(name, d):
    out = []
    for src, st in (d or {}).items():
        if st["n"]:
            out.append(f"    {name:26s} {src:16s} n {st['n']:5d}  p50 {f(st['p50'])} / p95 {f(st['p95'])} / p99 {f(st['p99'])} / max {f(st['max'])} ms")
    return out


def _drift_line(name, r):
    if not r:
        return []
    a, u = r["rss_kb"], r["ramdisk_used_kb"]
    return [f"    {name}: RSS {f(a['start'] / 1024)} MB at start, {f((a['after_settle'] or a['start']) / 1024)} MB after {a['settle_s']:.0f} s, {f(a['end'] / 1024)} MB at the end "
            f"(min {f(a['min'] / 1024)}, max {f(a['max'] / 1024)}), slope {f(a['slope_per_min'])} kB/min over {f(r['seconds'])} s; "
            f"RAM disk used (whole file system) {f(u['start'] / 1048576, 2)} -> {f(u['end'] / 1048576, 2)} GB"]


def human(R):
    L = [f"live session {R['dir']}  ({(R['info'] or {}).get('image')}, {(R['info'] or {}).get('dev', '')})"]
    L += _series_lines("verified frames", R["verified"])
    if R["displayed"]:
        L += _series_lines("displayed frames", R["displayed"])
        dl = R["display"]
        L.append(f"    display: verified -> on screen p50 {f(dl['lag_ms']['p50'], 2)} / p95 {f(dl['lag_ms']['p95'], 2)} / max {f(dl['lag_ms']['max'], 2)} ms; not displayed {dl['not_displayed']}, "
                 f"never seen {dl['never_seen_by_front_end']}, later than 250 ms {dl['shown_later_than_250ms']}")
    la = R["latency_ms"]
    L.append(f"  input latency ({la['events']} key events from {la['events_from']}; errors {la['errors']}, unresolved {la['unresolved'] or 0}):")
    L += _lat_line("event -> frame verified", la["verified"])
    L += _lat_line("event -> frame on screen", la["displayed"])
    if la["frame_row_of_batch_offset"]:
        L += _lat_line("event -> frame k verified", la["to_frame_k_verified"])
    L += _lat_line("event -> commit", la["commit_wait"])
    rs = R["resources"]
    if rs["front_end"] or rs["driver"] or rs["driver_out"]:
        L.append("  resources:")
        L += _drift_line("front-end", rs["front_end"])
        L += _drift_line("driver   ", rs["driver"])
        if rs["driver_out"]:
            L.append(f"    driver's own record ({rs['driver_out']['file']}): resources {json.dumps(rs['driver_out']['resources'])[:300]}; exactness {json.dumps(rs['driver_out']['exactness'])[:300]}")
    cc = R["cross_check"]
    if cc:
        if "fps" in cc:
            L.append(f"  vs the driver's summary.json: fps {f(cc['fps']['report_fps_whole_session'], 3)} here, {f(list(cc['fps'].values())[0], 3)} there")
        for src, c in (cc.get("latency_ms") or {}).items():
            L.append(f"    latency {src}: driver p50/p95/max {c['driver_p50_p95_max']} (n {c['driver_n']}); here by the driver's rule {c['report_same_rule_p50_p95_max']}, by frames.tsv {c['report_by_frames_tsv_p50_p95_max']} (n {c['report_n']})")
    if R["interface_differences"]:
        L.append("  differences from the interface text:")
        L += [f"    - {x}" for x in R["interface_differences"]]
    return "\n".join(L)


def table_row(name, R):
    """One markdown row of the session table (NOTES.md)."""
    v, la = R["verified"], R["latency_ms"]
    s = R["displayed"] or v
    w, ft, st = s["windows_30s"], s["frame_time_ms"], s["stalls"]
    lv = (la["displayed"] or la["verified"])["all"] if (la["displayed"] and la["displayed"]["all"]["n"]) else la["verified"]["all"]
    fe = (R["resources"]["front_end"] or {}).get("rss_kb") or {}
    return (f"| {name} | {s['frames']} | {f(s['fps_whole_session'], 3)} ({f(v['fps_whole_session'], 3)}) | {f(s['fps_excluding_first_s'], 3)} | "
            f"{f(w['first'], 2)} / {f(w['last'], 2)} / {f(w['worst'], 2)} | {f(ft['p50'])} / {f(ft['p95'])} / {f(ft['p99'])} / {f(ft['max'])} | {f(s['fps_1pct_low'])} | "
            f"{st['over_100ms']} / {st['over_250ms']} / {st['over_1s']} ({f(st['largest_ms'], 0)}) | {f(lv['p50'])} / {f(lv['p95'])} / {f(lv['p99'])} / {f(lv['max'])} ({lv['n']}) | "
            f"{f((fe.get('after_settle') or 0) / 1024)} -> {f((fe.get('end') or 0) / 1024)} ({f(fe.get('slope_per_min'))}) |")


TABLE_HEAD = ("| session | frames | fps displayed (verified) | excl. 1 s | 30 s windows first / last / worst | frame time p50 / p95 / p99 / max ms | 1 % low | "
              "gaps >100 / >250 / >1000 ms (largest) | latency p50 / p95 / p99 / max ms (n) | front-end RSS MB at 10 s -> end (kB/min) |\n" + "|---" * 10 + "|")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="+")
    ap.add_argument("--out", default=None, help="write report.json and report.txt here (default: print only)")
    ap.add_argument("--driver-out", default=None, help="the GPU driver's run directory (report.json of live_report.py), for its resources")
    ap.add_argument("--json", action="store_true", help="print the JSON instead of the table")
    ap.add_argument("--table", action="store_true", help="one markdown table row per directory")
    a = ap.parse_args()
    if a.table:
        print(TABLE_HEAD)
    for d in a.dir:
        if not os.path.exists(os.path.join(d, lp.FRAMES_TSV)):
            raise SystemExit(f"no {lp.FRAMES_TSV} in {d}")
        R = report(d, a.driver_out)
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            json.dump(R, open(os.path.join(a.out, "report.json"), "w"), indent=1)
            open(os.path.join(a.out, "report.txt"), "w").write(human(R) + "\n")
        print(table_row(os.path.basename(os.path.normpath(d)), R) if a.table else json.dumps(R) if a.json else human(R))
    return 0


if __name__ == "__main__":
    sys.exit(main())
