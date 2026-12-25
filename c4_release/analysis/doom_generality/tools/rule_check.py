#!/usr/bin/env python3
"""The frame-time rule of docs/GENERALITY_2026_12_24.md §4 against measured runs.
*[draft -- AI-written, pending review]*

    rule (one GPU, fp32 8b5d4fe1, v14):  frame time = A ns x VM steps + B ms x requests      (A = 12.85, B = 0.056)

For every result file given (a one-GPU run's result.json, or the per-segment result of a two-GPU run: both hold
frames_verified with the wall time and the token count at every frame, and the run's request count) it prints the
measured mean frame time between the first and the last verified frame, the rule's prediction from the run's own steps
and requests per frame, and the error.  A segment of a two-GPU run is one worker on one GPU, so the one-GPU rule is
compared with each segment (the two-GPU rate itself depends on how the workers share the host).

    python analysis/doom_generality/tools/rule_check.py [--a 12.85] [--b 0.056] [--out X.json] NAME=result.json ...
"""
import argparse
import json
from pathlib import Path


def one(name, path, A, B):
    r = json.loads(Path(path).read_text())
    fr = r["frames_verified"]
    seen, f2 = set(), []
    for f in fr:                       # (a frame reported twice counts once: the first report)
        if f["k"] not in seen:
            seen.add(f["k"])
            f2.append(f)
    n = len(f2) - 1
    if n < 1:
        return dict(name=name, error="fewer than two frames")
    dt = f2[-1]["wall_s"] - f2[0]["wall_s"]
    steps = (f2[-1]["tokens"] - f2[0]["tokens"]) / 35.0
    req = r["requests"] * n / len(f2)   # (the run's requests, per frame, over the n timed frames)
    meas = 1e3 * dt / n
    pred = (A * 1e-6 * steps + B * req) / n
    return dict(name=name, kind=r.get("kind"), fingerprint=(r.get("fingerprint") or "")[:8], dev=r.get("dev"), chunk=r.get("chunk"),
                frames_timed=n, steps_per_frame=round(steps / n), requests_per_frame=round(req / n, 2),
                measured_ms=round(meas, 4), rule_ms=round(pred, 4), error_pct=round(100 * (pred - meas) / meas, 2),
                ns_per_step=round(1e9 * dt / steps, 3), fps=round(n / dt, 3), exact=r.get("exact"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=float, default=12.85)
    ap.add_argument("--b", type=float, default=0.056)
    ap.add_argument("--out", default=None)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    rows = []
    for x in a.runs:
        name, path = x.split("=", 1)
        if not Path(path).exists():
            rows.append(dict(name=name, error="no result file"))
            continue
        rows.append(one(name, path, a.a, a.b))
    for r in rows:
        print(json.dumps(r))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(a_ns_per_step=a.a, b_ms_per_request=a.b, runs=rows), indent=1))


if __name__ == "__main__":
    main()
