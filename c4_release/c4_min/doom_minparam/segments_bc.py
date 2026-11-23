#!/usr/bin/env python3
"""segments_bc.py — SEGMENT-PARALLEL verification of the shimmed fp64 machine.

The machine runs ~400-850 translated steps/s, so one continuous process cannot
cover the program in a session.  Instead the doom-step axis is cut at
boundaries b0 < b1 < ... < bK; segment i is one run_machine_bc.py process:

  * the plain-bytes reference alone executes doom steps [0, b_i)   (pure python)
  * the machine is seeded with that reference state (its digest is recorded
    and asserted equal to the machine's own state digest)
  * machine + reference run in lockstep over [b_i, b_{i+1}) — PC/AX/SP/BP/halt
    compared at EVERY translated step, full memory + stdout periodically
  * at b_{i+1} the complete MACHINE state (registers, every nonzero memory
    byte, stdout, fd table + offsets) is digested.

``collect`` checks the chain: every segment ok, boundaries contiguous, and
machine end digest of segment i == seed digest of segment i+1.  If the chain
holds, the machine started from the true initial state at b0 = 0 would pass
through exactly these states (it is deterministic and each segment starts
from precisely the state the previous segment's machine ended in).

This is NOT one continuous machine execution; say "segment-parallel" wherever a
number from it is quoted.

    python segments_bc.py launch  --out DIR --start 0 --end 8140000 --n 16
    python segments_bc.py collect --out DIR[,DIR2,...] --json chain.json
"""
import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def launch(a):
    os.makedirs(a.out, exist_ok=True)
    if a.bounds:
        bounds = [int(x) for x in a.bounds.split(",")]
    else:
        bounds = [a.start + (a.end - a.start) * i // a.n for i in range(a.n + 1)]
    env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    for lo, hi in zip(bounds, bounds[1:]):
        tag = f"seg_{lo:09d}_{hi:09d}"
        js = os.path.join(a.out, tag + ".json")
        if os.path.exists(js) and json.load(open(js)).get("ok") \
                and json.load(open(js)).get("stopped") == "doom-step boundary":
            print("skip (done)", tag)
            continue
        cmd = [sys.executable, os.path.join(HERE, "run_machine_bc.py"),
               "--mem", "shim", "--seed-doom-step", str(lo),
               "--stop-doom-step", str(hi if not (a.to_halt and hi == bounds[-1])
                                       else 0),
               "--steps", "1000000000", "--mem-check-every", "200000",
               "--log-every", "50000", "--json", js]
        log = open(os.path.join(a.out, tag + ".log"), "w")
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                             start_new_session=True)
        print("launched", tag, "pid", p.pid)


def collect(a):
    segs = []
    files = []
    for out in a.out.split(","):
        files += glob.glob(os.path.join(out, "seg_*.json"))
    for js in sorted(files):
        d = json.load(open(js))
        d["_file"] = os.path.basename(js)
        segs.append(d)
    segs.sort(key=lambda d: d["seed_doom_step"])
    rows = []
    chain_ok = True
    done_until = None
    total_t = total_d = 0
    wall = 0.0
    for i, d in enumerate(segs):
        finished = ("end_state_sha256_machine" in d)
        ok = bool(d.get("ok")) and finished
        link = None
        if i == 0:
            link = (d["seed_doom_step"] == a.expect_start)
        else:
            prev = segs[i - 1]
            link = (prev.get("doom_step_abs") == d["seed_doom_step"]
                    and prev.get("translated_step_abs") == d["seed_translated_step"]
                    and prev.get("end_state_sha256_machine")
                    == d["seed_state_sha256_reference"])
        rows.append(dict(
            file=d["_file"], seed_doom=d["seed_doom_step"],
            end_doom=d.get("doom_step_abs"),
            translated=d.get("translated_steps_verified"),
            steps_per_s=d.get("verified_steps_per_s"), wall_s=d.get("wall_s"),
            finished=finished, ok=ok, links_to_previous=link,
            reads=len(d.get("reads", [])), parse_complete=d.get("parse_complete"),
            halted=d.get("halted"), divergence=d.get("divergence"),
            peak_rss_mib=d.get("peak_rss_mib")))
        if chain_ok and ok and link:
            done_until = d["doom_step_abs"]
            total_t += d["translated_steps_verified"]
            total_d += d["doom_steps_verified"]
            wall += d.get("wall_s", 0)
        else:
            chain_ok = False
    last = segs[-1] if segs else {}
    out = dict(
        segments=len(segs),
        chain_verified_from_doom_step=a.expect_start,
        chain_verified_through_doom_step=done_until,
        chain_translated_steps=total_t, chain_doom_steps=total_d,
        sum_of_segment_wall_s=round(wall, 1),
        all_segments_ok_and_linked=chain_ok,
        program_halted_in_last_segment=(chain_ok and last.get("halted") == [True, True]),
        final_stdout_sha256=last.get("stdout_sha256") if chain_ok else None,
        final_stdout_bytes=last.get("stdout_bytes") if chain_ok else None,
        rows=rows)
    for r in rows:
        print(f"{r['file']}: doom {r['seed_doom']}->{r['end_doom']} "
              f"T={r['translated']} {r['steps_per_s']}/s finished={r['finished']} "
              f"ok={r['ok']} link={r['links_to_previous']} reads={r['reads']}"
              + (f" DIVERGENCE {r['divergence']}" if r['divergence'] else ""))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("launch")
    l.add_argument("--out", required=True)
    l.add_argument("--start", type=int, default=0)
    l.add_argument("--end", type=int, default=0)
    l.add_argument("--n", type=int, default=1)
    l.add_argument("--bounds", default=None, help="explicit comma list")
    l.add_argument("--to-halt", action="store_true",
                   help="last segment runs to program HALT")
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("--json", default=None)
    c.add_argument("--expect-start", type=int, default=0)
    a = ap.parse_args()
    (launch if a.cmd == "launch" else collect)(a)


if __name__ == "__main__":
    main()
