#!/usr/bin/env python3
"""launch_straddle.py — start the machine runs around one frame boundary of the
looping Doom image (detached processes, one torch thread each).

fp64 (shim): a contiguous chain of segments [D-nb*L, D+na*L] in doom steps,
where D is the doom step of frame F's newline; fp32 (shim) and bytecell: one
window each that starts shortly before D and runs to the wall budget.
Each process seeds from the reference checkpoint after frame ``--ckpt-frame``
(the reference alone advances to the segment start).
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=7)
    ap.add_argument("--ckpt-frame", type=int, default=2)
    ap.add_argument("--seg", type=int, default=1350000, help="doom steps per fp64 segment")
    ap.add_argument("--before", type=int, default=2)
    ap.add_argument("--after", type=int, default=5)
    ap.add_argument("--max-wall", type=float, default=6000)
    ap.add_argument("--fp32-lead", type=int, default=40000)
    ap.add_argument("--bytecell-lead", type=int, default=600000)
    ap.add_argument("--ref-json", default=os.path.join(HERE, "results", "ref_frames_26.json"))
    ap.add_argument("--ckpt-dir", default=os.path.expanduser("~/c4_runs/doom_indef"))
    ap.add_argument("--out", default=os.path.expanduser("~/c4_runs/doom_indef/straddle"))
    ap.add_argument("--only", default="fp64,fp32,bytecell")
    ap.add_argument("--offsets", default=None,
                    help="fp64 chain bounds as doom-step offsets from the frame "
                         "newline, comma list (overrides --seg/--before/--after)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = {r["frame"]: r for r in json.load(open(a.ref_json))["frames"]}
    D = rows[a.frame]["doom_step_newline"]
    ck = os.path.join(a.ckpt_dir, f"ref_after_frame_{a.ckpt_frame:04d}.pkl")
    ck_at = os.path.join(a.ckpt_dir, f"ref_after_frame_{a.frame:04d}.pkl")
    env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def go(tag, machine, seed_ckpt, seed, stop, extra):
        js = os.path.join(a.out, tag + ".json")
        cmd = [sys.executable, os.path.join(HERE, "run_loop.py"), "--machine", machine,
               "--seed-ckpt", seed_ckpt, "--seed-doom-step", str(seed),
               "--stop-doom-step", str(stop), "--max-wall", str(a.max_wall),
               "--json", js] + extra
        log = open(os.path.join(a.out, tag + ".log"), "w")
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                             cwd="/tmp", start_new_session=True)
        print("launched", tag, "pid", p.pid, " ".join(cmd[2:]))

    only = a.only.split(",")
    if "fp64" in only:
        if a.offsets:
            bounds = [D + int(x) for x in a.offsets.split(",")]
        else:
            bounds = [D + a.seg * i for i in range(-a.before, a.after + 1)]
        for lo, hi in zip(bounds, bounds[1:]):
            # a segment starting exactly at the frame newline seeds from the
            # checkpoint written at that step (no prefix); others advance from ck
            sc, sd = (ck_at, 0) if lo == D else ((ck_at, lo) if lo > D else (ck, lo))
            go(f"fp64_seg_{lo:010d}_{hi:010d}", "fp64", sc, sd, hi,
               ["--mem-check-every", "100000", "--sample-every", "20000"])
    if "fp32" in only:
        go(f"fp32_window_{D - a.fp32_lead:010d}", "fp32", ck, D - a.fp32_lead, 0,
           ["--mem-check-every", "10000", "--sample-every", "2000"])
    if "bytecell" in only:
        go(f"bytecell_window_{D - a.bytecell_lead:010d}", "bytecell", ck,
           D - a.bytecell_lead, 0, ["--mem-check-every", "100000", "--sample-every", "20000"])
    print("frame", a.frame, "newline at doom step", D)


if __name__ == "__main__":
    main()
