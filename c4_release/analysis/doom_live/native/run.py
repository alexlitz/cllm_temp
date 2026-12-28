#!/usr/bin/env python3
"""run.py NAME [SECONDS] [SEED] -- native Doom behind the same window front end (private Xvfb), generated keys (mean 250 ms).
The baseline for key press to screen.  *[draft -- AI-written, pending review]*"""
import json, os, shutil, subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent
name, secs, seed = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "60", sys.argv[3] if len(sys.argv) > 3 else "1"
S, out = Path("/dev/shm/llmvm_live/native")/name, Path.home()/"c4_runs/play"/f"native_{name}"
if S.exists() or out.exists(): raise SystemExit("that name exists")
(S/"frames").mkdir(parents=True); out.mkdir(parents=True)
B = Path(os.environ.get("NATIVE", Path.home()/"c4_runs/doom_native_live"))
wad = os.environ.get("WADDIR", str(Path.home()/"c4_runs/doom_fp64_continuous"))
r, w = os.pipe()
xv = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1280x1024x24", "-nolisten", "tcp"], pass_fds=(w,), stderr=subprocess.DEVNULL)
os.close(w); disp = ":"+os.read(r, 16).decode().strip()
front = subprocess.Popen([sys.executable, str(H.parent/"live_front.py"), "--dir", str(S), "--bot", f"poisson:250:{seed}", "--display", "window:3", "--quiet"],
                         env=dict(os.environ, DISPLAY=disp), stdout=open(out/"front.json", "w"), stderr=open(out/"front.err", "w"))
try:
    while not (S/"keys.json").exists() and front.poll() is None: pass
    home = out/"home"; home.mkdir()
    subprocess.run([str(B/"doom")], cwd=wad, env=dict(os.environ, HOME=str(home), LIVE_DIR=str(S), LIVE_SECONDS=secs),
                   stdout=open(out/"doom.log", "w"), stderr=subprocess.STDOUT, timeout=float(secs)+60)
    front.wait(30)
finally:
    if front.poll() is None: front.terminate(); front.wait(10)
    xv.terminate()
for f in S.glob("*"):
    if f.is_file(): shutil.copy(f, out)
shutil.rmtree(S)
s = json.loads((out/"summary_front.json").read_text())
print(json.dumps(dict(name=name, load=os.getloadavg()[0], fps=s["fps"]["first_to_last"], frames=s["frames"]["displayed"], raw_errors=s["frames"]["raw_errors"],
                      latency={k: s["latency_ms"][k] for k in ("n", "p50", "p95", "p99", "max", "errors", "unresolved")})))
