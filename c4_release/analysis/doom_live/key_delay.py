#!/usr/bin/env python3
"""key_delay.py NAME SECONDS SEED PLAY_ARGUMENTS... -- play.py behind a private Xvfb with the generated keys of native/run.py (mean 250 ms).
Prints fps and key press to screen on the window's clock.  *[draft -- AI-written, pending review]*"""
import json, os, subprocess, sys
from pathlib import Path
name, secs, seed, *args = sys.argv[1:]
r, w = os.pipe()
xv = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1280x1024x24", "-nolisten", "tcp"], pass_fds=(w,), stderr=subprocess.DEVNULL)
os.close(w); disp = ":"+os.read(r, 16).decode().strip()
try:
    rc = subprocess.run([sys.executable, os.environ.get("PLAY", str(Path(__file__).parent/"play.py")), "--name", name, "--minutes", str(float(secs)/60), "--bot", f"poisson:250:{seed}", *args],
                        env=dict(os.environ, DISPLAY=disp)).returncode
finally:
    xv.terminate()
s = json.loads((Path.home()/"c4_runs/play"/name/"summary_front.json").read_text())
L = s["latency_ms"]
first = min(e["display_t"] for e in s["events"] if "display_t" in e)
after = sorted(e["latency"]*1e3 for e in s["events"] if "latency" in e and e["t"] > first + 2)      # keys pressed while the first frames start up apart
q = lambda f: round(after[int(f*(len(after)-1))], 1)
print(json.dumps(dict(name=name, args=args, rc=rc, load=round(os.getloadavg()[0], 1), fps=round(s["fps"]["first_to_last"], 1), frames=s["frames"]["displayed"],
                      skipped=s["frames"]["skipped"]-s["frames"]["skipped_at_join"], exact=(s["driver_summary"] or {}).get("exact"), early=s.get("early"),
                      after_2s=dict(n=len(after), p50=q(.5), p95=q(.95), max=q(1)),
                      latency={k: L[k] for k in ("n", "p50", "p95", "p99", "max", "errors", "unresolved")})))
