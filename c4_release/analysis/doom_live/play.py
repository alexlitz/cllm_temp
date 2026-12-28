#!/usr/bin/env python3
"""Play Doom with every token checked by the fp32 frame network.   *[draft -- AI-written, pending review]*

    python3 play.py                         one NVIDIA GPU (cuda:0), up to 10 minutes, a window with the keyboard
    python3 play.py --gpu 1 --minutes 3
    python3 play.py --remote ssh box ...    a verifier elsewhere: the rest of the line runs `verify_one --push --view`
    python3 play.py --bot busy --no-window  no human (a test)

Arrows or WASD move, Ctrl fires, Space opens doors, Shift runs, 1-7 pick weapons.  Close the window to stop.
Starts the driver and the front end, stops both, prints what was checked and how fast.  Records stay in ~/c4_runs/play/<name>/."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parent
A = H.parent
SL = Path.home() / "c4_runs/wave16_session_length"
HZ = 35


def fail(text):
    raise SystemExit("play: " + text)


def local(a, name, out):
    env = dict(os.environ, L=str(out), LOCKWAIT="3600")
    if a.image == "sl3":                                   # the image whose sessions last 30 minutes
        env.update(LLMVM_IMG=str(A/"doom_session_length/images/sl3.c4img"), LLMVM_PREFIX=str(SL/"prefix_sl3_fp32.pkl"),
                   LLMVM_CKPT=str(SL/"refck_sl3_idle/frame00_read.pkl"))
        for k in ("LLMVM_IMG", "LLMVM_PREFIX", "LLMVM_CKPT"):
            if not Path(env[k]).exists():
                fail(f"missing {env[k]} (made by analysis/doom_session_length/net.sh ref / mirror)")
    job = Path("/dev/shm/w15live")/name
    drv = subprocess.Popen(["bash", str(A/"doom_netspeed/r15live/live.sh"), name, f"cuda:{a.gpu}", "1", str(round(a.minutes*60)),
                            *(["--f"] if a.image == "f" else []), "file"], env=env, start_new_session=True)
    while not (job/"t_submit").exists():                   # live.sh has reset the session directory
        if drv.poll() is not None:
            fail(f"the driver did not start (see {out})")
        time.sleep(.05)
    return drv


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--image", choices=["sl3", "e", "f"], default="sl3", help="e and f end after about 2,600 frames")
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--bot", help="a generated player instead of the keyboard (busy, slow, reactive)")
    p.add_argument("--no-window", action="store_true")
    p.add_argument("--name", default=time.strftime("play_%m%d_%H%M%S"))
    p.add_argument("--remote", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if not a.no_window and not os.environ.get("DISPLAY"):
        fail("no DISPLAY: run this from the desktop, or use --bot busy --no-window")
    if a.no_window and not a.bot:
        fail("--no-window needs --bot")
    S = Path("/dev/shm/llmvm_live/w15")/a.name
    out = Path.home()/"c4_runs/play"/a.name
    if S.exists() or out.exists():
        fail(f"a session named {a.name} exists")
    out.mkdir(parents=True)
    if a.remote:
        S.mkdir(parents=True)
        drv = subprocess.Popen([sys.executable, str(H/"view_bridge.py"), "--dir", str(S), "--", *a.remote],
                               stdout=open(out/"bridge.json", "w"), start_new_session=True)
    else:
        shutil.rmtree(Path("/dev/shm/w15live")/a.name, ignore_errors=True)
        drv = local(a, a.name, out)
    front = None
    closed = False

    def stop(*_):                                          # a terminated launcher must not leave its driver on the GPU
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)                     # the terminal was closed
    try:
        front = subprocess.Popen([sys.executable, str(H/"live_front.py"), "--dir", str(S), *(["--bot", a.bot] if a.bot else ["--keyboard"]),
                                  "--display", "none" if a.no_window else f"window:{a.scale}"],
                                 stdout=open(out/"front.json", "w"), stderr=open(out/"front.err", "w"))
        t0, said = time.time(), 0
        while drv.poll() is None and front.poll() is None:
            if said >= 0 and (S/"frames.tsv").exists() and (S/"frames.tsv").stat().st_size:
                print(f"play: first checked frame after {time.time()-t0:.0f} s", flush=True)
                said = -1
            elif said >= 0 and time.time()-t0 > said:
                print("play: starting (about 40 s; longer if another run holds the GPU) ..." if not said else f"play: still starting, {said} s", flush=True)
                said += 30
            time.sleep(.2)
        closed = drv.poll() is None                        # the window went first: the player stopped
    except KeyboardInterrupt:
        closed = True
    if front and front.poll() is None:
        try:
            front.wait(5 if closed else 30)
        except subprocess.TimeoutExpired:
            front.send_signal(signal.SIGTERM); front.wait(20)
    if drv.poll() is None:
        os.killpg(drv.pid, signal.SIGINT)
        try:
            drv.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(drv.pid, signal.SIGTERM); drv.wait(10)
    for f in S.glob("*"):
        if f.is_file():
            shutil.copy(f, out)
    r = Path("/dev/shm/w15live")/a.name/"result.json"
    if r.exists():
        shutil.copy(r, out)
    shutil.rmtree(S, ignore_errors=True)
    load = lambda n: json.loads((out/n).read_text()) if (out/n).exists() else {}
    s, f = load("summary.json"), load("summary_front.json")
    if not f.get("frames", {}).get("displayed"):
        fail(f"no frame was shown (driver exit code {drv.returncode}; see {out})")
    lat, fr, fps = f.get("latency_ms") or {}, f["frames"], f["fps"]
    v = s.get("verifier_report") or {}
    if s.get("exact"):
        ok = "every token accepted by the network"
    elif v.get("stand_in"):
        ok = "TEST STAND-IN, nothing was checked by a network"
    elif closed:
        ok = "you stopped it: each frame was accepted before it was shown, but there is no closing report"
    else:
        ok = "NOT ACCEPTED, or the run failed"
    print(f"play: {fr['displayed']} frames shown at {fps['first_to_last']:.1f} fps (full speed is {HZ}); {fr['skipped']} skipped, {fr['order_errors']} out of order")
    if lat.get("n"):
        print(f"play: key to screen {lat['p50']:.0f} ms median, {lat['p95']:.0f} ms p95, over {lat['n']} key events")
    print(f"play: {ok}\nplay: records in {out}")
    return 0 if s.get("exact") or v.get("stand_in") or closed else 1


if __name__ == "__main__":
    sys.exit(main())
