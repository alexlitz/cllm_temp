#!/usr/bin/env python3
"""One live session of the REAL network pipeline with the REAL front-end window: Doom in live_front.py's X11 window on a private
Xvfb (never the owner's display), key presses injected as X11 events by xdotool, the fp32 network verifying on one GPU.
*[draft -- AI-written, pending review]*
    python3 real_window_session.py NAME [SECONDS=60] [DEV=cuda:0] [--f]          results in $OUT/NAME (default ~/c4_runs/wave17_quiet_work/window)
Checks: every injected press and release is committed in order, every verified frame is displayed in order, the network accepted."""
import json, os, random, shutil, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent
f = "--f" in sys.argv; av = [x for x in sys.argv[1:] if x != "--f"]
name, secs, dev = av[0], int(av[1]) if len(av) > 1 else 60, av[2] if len(av) > 2 else "cuda:0"
out = Path(os.environ.get("OUT", Path.home()/"c4_runs/wave17_quiet_work/window"))/name
shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
S = Path("/dev/shm/llmvm_live/w15")/name; J = Path("/dev/shm/w15live")/name
r, w = os.pipe()
xv = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1280x1024x24", "-nolisten", "tcp"], pass_fds=(w,),
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
os.close(w); disp = ":" + os.read(r, 16).decode().strip(); env = dict(os.environ, DISPLAY=disp, SDL_VIDEODRIVER="x11")
drv = front = None; sent = []; shots = []
def x(*a): subprocess.run(["xdotool", *a], env=env, check=True, capture_output=True, timeout=8)
def shot(n):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "x11grab", "-video_size", "1280x1024", "-i", disp, "-frames:v", "1", str(out/f"{n}.png")], timeout=20); shots.append(n)
try:
    drv = subprocess.Popen(["bash", str(H.parent/"doom_netspeed/r15live/live.sh"), name, dev, "1", str(secs), *(["--f"] if f else []), "file"],
                           env=dict(os.environ, L=str(out)))
    time.sleep(2)                                   # live.sh resets the session directory first
    front = subprocess.Popen([sys.executable, str(H/"live_front.py"), "--dir", str(S), "--keyboard", "--display", "window:3"], env=env,
                             stdout=open(out/"front.json", "w"), stderr=open(out/"front.err", "w"))
    t = time.time(); tsv = S/"frames.tsv"
    while not (tsv.exists() and tsv.read_text().count("\n") > 10):
        if drv.poll() is not None or front.poll() is not None or time.time()-t > 300: raise SystemExit("no frames: driver %s front %s" % (drv.poll(), front.poll()))
        time.sleep(.1)
    tree = subprocess.run(["xwininfo", "-root", "-tree"], env=env, capture_output=True, text=True).stdout
    x("windowfocus", next(l.split()[0] for l in tree.splitlines() if "llmvm live" in l)); time.sleep(.3); shot("start")
    rng = random.Random(1); end = time.time()+secs-12; n = 0
    while time.time() < end and drv.poll() is None:
        k, nm = rng.choice([("Up", "up"), ("Left", "left"), ("Right", "right"), ("Control_L", "ctrl"), ("w", "up"), ("space", "space")])
        x("keydown", k); sent.append((nm, "down")); time.sleep(rng.uniform(.1, .5)); x("keyup", k); sent.append((nm, "up")); time.sleep(rng.uniform(.05, .3))
        n += 1
        if n in (20, 50): shot(f"after{n}")
    drv.wait(180); front.wait(60)
finally:
    for p in (front, drv):
        if p and p.poll() is None: p.terminate()
    xv.terminate()
for p in (S/"summary.json", S/"events.jsonl", S/"frames.tsv", S/"summary_front.json", S/"info.json", S/"commits.bin", J/"result.json"):
    if p.exists(): shutil.copy(p, out)
s = json.loads((out/"summary.json").read_text()); fr = json.loads((out/"summary_front.json").read_text())
ev = [json.loads(l) for l in open(out/"events.jsonl")]
print(json.dumps(dict(sent=len(sent), rc=drv.returncode, front_rc=front.returncode, exact=s["exact"], frames=s["frames"], fps=s["fps_decode_span"], gap=s["frame_gap_ms"],
      latency=s["latency_ms"], sample_event=next((e for e in ev if e.get("event") == "key_event" or "key" in e), ev[0])), indent=1))
print(json.dumps(fr)[:2500]); json.dump(sent, open(out/"sent.json", "w"))
