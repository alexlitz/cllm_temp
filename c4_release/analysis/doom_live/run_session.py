#!/usr/bin/env python3
"""run_session.py -- one live session of the front-end against the mock driver, collected.

    python3 run_session.py --name busy_5min --seconds 300 --bot busy --display none
    python3 run_session.py --name reactive_5min --seconds 300 --bot reactive:5 --display window:3 --xvfb
    python3 run_session.py --name term_5min --seconds 300 --keyboard-pty --display none
    python3 run_session.py --name busy_30min --seconds 1800 --bot busy --display window:3 --xvfb

Writes results/<name>/{summary_front.json, summary.json, session.json} under this directory
(override with --out).  A session with --xvfb opens the window on a private X display (never the
owner's).  --keyboard-pty runs the terminal keyboard over a pty and types a key every
--type-every seconds (arrows, f = fire, r = run, u = alt, space, digits, letters), as a slow
human would.  The front-end stops when the mock's summary.json appears.

*[draft -- AI-written, pending review]*
"""
import argparse
import json
import os
import pty
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session_report  # noqa: E402
PY = sys.executable


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--bot", default=None)
    ap.add_argument("--keyboard-pty", action="store_true")
    ap.add_argument("--type-every", type=float, default=0.5)
    ap.add_argument("--display", default="none")
    ap.add_argument("--xvfb", action="store_true")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--latency-ms", type=float, default=60.0)
    ap.add_argument("--lead", default="1")
    ap.add_argument("--gap-every", type=float, default=0.0)
    ap.add_argument("--gap-ms", default="150:600")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--dir", default=None)
    ap.add_argument("--archive", default=os.path.expanduser("~/c4_runs/wave15-live-front/sessions"), help="the session's records (no raw frames) are kept here")
    ap.add_argument("--keep-session", action="store_true", help="leave the session directory (and its newest 256 raw frames) in /dev/shm")
    a = ap.parse_args()
    d = a.dir or f"/dev/shm/llmvm_live/{a.name}"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ)
    xv = None
    if a.xvfb:
        # a private X server that is OURS: Xvfb picks a free display number itself and reports it
        # (-displayfd), so runners started together never share one (three that raced for :89
        # shared the first one's server and died when it stopped it)
        r, w = os.pipe()
        xv = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1600x1200x24", "-nolisten", "tcp"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, pass_fds=(w,))
        os.close(w)
        num = b""
        while not num.endswith(b"\n"):
            c = os.read(r, 16)
            assert c, "Xvfb did not start"
            num += c
        os.close(r)
        env["DISPLAY"] = ":" + num.decode().strip()
    mock_cmd = [PY, os.path.join(HERE, "mock_driver.py"), "--dir", d, "--duration-s", str(a.seconds), "--fps", str(a.fps),
                "--latency-ms", str(a.latency_ms), "--lead", a.lead]
    if a.gap_every:
        mock_cmd += ["--gap-every", str(a.gap_every), "--gap-ms", a.gap_ms]
    front_cmd = [PY, os.path.join(HERE, "live_front.py"), "--dir", d, "--display", a.display, "--quiet"]
    if a.bot:
        front_cmd += ["--bot", a.bot]
    stdin = None
    master = None
    typer = None
    if a.keyboard_pty:
        front_cmd += ["--keyboard", "--term-hold", "120"]
        master, slave = pty.openpty()
        stdin = slave
        seqs = [b"\x1b[A", b"f", b"\x1b[D", b"r", b" ", b"u", b"\x1b[C", b"1", b"y", b"\x1b[B", b",", b".", b"5", b"n", b"\t", b"\r"]

        def type_loop():
            i = 0
            try:
                time.sleep(1.0)
                while True:
                    os.write(master, seqs[i % len(seqs)])
                    i += 1
                    time.sleep(a.type_every)
            except OSError:
                pass

    t0 = time.time()
    fp = subprocess.Popen(front_cmd, stdout=open(os.path.join(d, ".front.out"), "w"), stderr=subprocess.STDOUT, stdin=stdin, env=env)
    time.sleep(2.5 if a.display.startswith("window") else 0.15)  # the front-end's start-up (its window) skips no frame
    mp = subprocess.Popen(mock_cmd, stdout=open(os.path.join(d, ".mock.out"), "w"), stderr=subprocess.STDOUT, env=env)
    if a.keyboard_pty:
        typer = threading.Thread(target=type_loop, daemon=True)
        typer.start()
    rc = fp.wait(timeout=a.seconds * 2 + 120)
    mp.wait(timeout=120)
    if master is not None:
        try:
            os.close(master)
        except OSError:
            pass
    if xv is not None:
        xv.terminate()
        try:
            xv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            xv.kill()
    if not os.path.exists(os.path.join(d, "summary_front.json")):  # the front-end died hard: rebuild from its journals
        subprocess.run([PY, os.path.join(HERE, "live_front.py"), "--dir", d, "--resummarize"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sf = json.load(open(os.path.join(d, "summary_front.json")))
    sm = json.load(open(os.path.join(d, "summary.json")))
    shutil.copy(os.path.join(d, "summary_front.json"), os.path.join(out, "summary_front.json"))
    shutil.copy(os.path.join(d, "summary.json"), os.path.join(out, "summary.json"))
    shutil.copy(os.path.join(d, "mock_events.jsonl"), os.path.join(out, "mock_events.jsonl")) if os.path.exists(os.path.join(d, "mock_events.jsonl")) else None
    sess = {"name": a.name, "seconds_requested": a.seconds, "bot": a.bot, "keyboard_pty": a.keyboard_pty, "display": a.display, "xvfb": a.xvfb,
            "fps": a.fps, "latency_ms": a.latency_ms, "lead": a.lead, "gap_every": a.gap_every, "gap_ms": a.gap_ms,
            "front_exit": rc, "mock_exit": mp.returncode, "wall_s": time.time() - t0, "python": PY, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "loadavg_end": open("/proc/loadavg").read().split()[:3]}
    # the session's records (everything but the raw frames: a few MB) go to disk, the standard
    # report is written from them, and the session directory leaves the shared RAM disk
    keep = os.path.join(a.archive, a.name)
    shutil.rmtree(keep, ignore_errors=True)
    shutil.copytree(d, keep, ignore=shutil.ignore_patterns("frames", "*.raw", "*.tmp"))
    sess["archive"] = keep
    rep = session_report.report(keep)
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
    open(os.path.join(out, "report.txt"), "w").write(session_report.human(rep) + "\n")
    if not a.keep_session:
        shutil.rmtree(d, ignore_errors=True)
    json.dump(sess, open(os.path.join(out, "session.json"), "w"), indent=1)
    print(json.dumps(sess))
    print(session_report.human(rep))
    if rc != 0:
        print(open(os.path.join(keep, ".front.out")).read()[-2000:])
    return 0 if rc == 0 and mp.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
