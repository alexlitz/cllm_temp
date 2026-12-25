"""(round 15) gate of the persistent drafter (`NS15_LIVE_DRAFT=1`, fastdraft.py / fastdraft.c fd_reset): ONE served worker
runs two jobs of two segments each (walk_7 frames 1-55 then 56-110, twice) through the same drafter process -- segments 2, 3 and 4
start by resetting the kept drafter in place.  Every job must be accepted: 110/110 frames == refvm, the seam at 55 equal, the
segment stream hashes equal to the recorded ones (`21c76e45…`, `a9101f3f…`); the drafter process must be the same across the four
segments (the reset path taken; the `fastdraft` events of segments 2-4 report `spare: false` with no unpickle / init); and no
`psm_*` block may outlive the worker.  Negative control (`--control`): `NS15_LIVE_CTL=1` makes fd_reset leave the stale pages of
the previous segment in the drafter's copies -- the second segment's draft is then wrong and the network's comparison must FAIL
the job (REFUTED = not caught).
usage: live_gate.py [--dev cuda:1] [--control] [--out X.json]
prints PROOF_RESULT: PROVEN|REFUTED|INCONCLUSIVE ..."""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = sys.executable
ap = argparse.ArgumentParser()
ap.add_argument("--dev", default="cuda:1")
ap.add_argument("--control", action="store_true")
ap.add_argument("--out", default=None)
ap.add_argument("--cpus", default="0-7,32-39", help="the worker's core set (taskset)")
ap.add_argument("--hash-cpus", default="16-23")
ap.add_argument("--draft-cpus", default="48-55")
ap.add_argument("--long", action="store_true", help="the sustained test: two jobs of frames 1-1099 (550 / 549) back to back through the "
                "same worker -- the second job's first segment resets the kept drafter after a long run (more rounds than the ring holds)")
ap.add_argument("--job-timeout", type=float, default=600.0)
a = ap.parse_args()
S = os.environ.get("S", "/dev/shm/w14f")
IMG = os.environ.get("IMG_E", str(ROOT / "analysis/doom_steps_opt/images/r2_e_o2.c4img"))      # e8d9b910 (portable: the committed copy)
WANT = str(ROOT / "analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json")
REC = ["21c76e45", "a9101f3f"]          # the recorded segment stream hashes of the e8d9b910 walk (FRAMES_DOOM_FAITHFUL.md 3.26)
rec_ok = all(Path(p).exists() for p in (f"{S}/prefix_e_fp32.pkl", f"{S}/refck_e_walk7/frame00_read.pkl",
                                         f"{S}/refck_e_walk7/frame55_read.pkl"))
if not rec_ok:
    print(f"PROOF_RESULT: INCONCLUSIVE seeds missing under {S} (prefix_e_fp32.pkl, refck_e_walk7/frame00_read.pkl, frame55_read.pkl)")
    raise SystemExit(1)                  # (wave 16 integration: a result line and a non-zero status, as the other gates)
work = Path(S) / f"live_gate_{os.getpid()}"
work.mkdir(parents=True, exist_ok=True)
jd = work / "jobs"
jd.mkdir()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from psm_own import OwnBlocks                    # noqa: E402
# (wave 16 integration) only the blocks this gate's own processes map are its blocks: another session's psm_* file made
# during the run was counted as a leak here (and removed if nothing mapped it)
own = OwnBlocks()
env = dict(os.environ, NS15_LIVE_DRAFT="1", **({"NS15_LIVE_CTL": "1"} if a.control else {}),
           NS_DRAFT_PROC="1", NS_FAST_SEED="1", NS_HASH_THREADS="8", NS_LOOP="4", NS_FD_WORKERS="4", NS_DRAFT_NATIVE="1",
           NS_HOST_NATIVE="1", NS11_REC="1", NS14_HASH_ASYNC="1", NS_FD_SPARE_NEXT="1", NS_PREFIX_MEMO="1", NS_NO_FINAL_CKPT="1",
           NS14_DRAFT_CPUS=a.draft_cpus, NS14_HASH_CPUS=a.hash_cpus, OMP_NUM_THREADS="4", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
common = ["--img", IMG, "--expect", "", "--compact", "--wordhex"]
out = open(a.out, "w") if a.out else None


def say(m):
    m.setdefault("t", time.strftime("%H:%M:%S"))
    line = json.dumps(m)
    print(line, flush=True)
    if out:
        out.write(line + "\n")
        out.flush()


p = subprocess.Popen(["taskset", "-c", a.cpus, PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "gpu-serve", "--kind", "fp32",
                      "--dev", a.dev, "--ev", "v14", "--jobs", str(jd), "--out", str(work / "x"), "--keys", "walk_7", "--want", WANT,
                      "--prefix-cache", f"{S}/prefix_e_fp32.pkl"] + common, cwd=ROOT, env=env,
                     stdout=open(work / "serve.out", "w"), stderr=subprocess.STDOUT)
verdict = None
try:
    t0 = time.time()
    while not (jd / "ready.json").exists():
        if p.poll() is not None:
            break
        time.sleep(0.5)
    if p.poll() is not None:
        say(dict(event="worker_died", rc=p.returncode, tail=open(work / "serve.out").read()[-1500:]))
        # (wave 16 integration) a worker that died before it was ready tested nothing: INCONCLUSIVE and a non-zero status
        # (it was `PROOF_RESULT: None` with status 0 -- the five w15liveb-live-* queue records, whose frozen copy had no image)
        verdict = "INCONCLUSIVE"
        raise SystemExit(1)
    say(dict(event="ready", s=round(time.time() - t0, 1)))
    results = []
    bounds = "0,550,1099" if a.long else "0,55,110"
    nfr = 1099 if a.long else 110
    for job in (1, 2):
        d = work / f"job{job}"
        r = subprocess.run([PY, "-m", "c4_min.minparam_frames.fast_segments", "--kind", "fp32", "--bounds", bounds, "--devs", a.dev,
                           "--job-timeout", str(a.job_timeout),
                           "--ev", "v14", "--chunk", "16800000", "--keys", "walk_7", "--want", WANT, "--refck", f"{S}/refck_e_walk7",
                           "--prefix-cache", f"{S}/prefix_e_fp32.pkl", "--out", str(d), "--serve", str(jd)] + common,
                          cwd=ROOT, env=env, capture_output=True, text=True)
        try:
            res = json.loads((d / "result.json").read_text())
        except Exception:                                  # noqa: BLE001
            say(dict(event="job_no_result", job=job, tail=(r.stdout + r.stderr)[-1500:]))
            res = None
        results.append(res)
        say(dict(event="job", job=job, accepted=None if res is None else res.get("accepted"),
                 hashes=None if res is None else [s["stream_sha256"][:8] for s in res["segments"]],
                 seams=None if res is None else [s["equal"] for s in res["seams"]],
                 fps=None if res is None else res.get("verified_fps_decode")))
    serve = open(work / "serve.out").read()
    fds = [json.loads(l) for l in serve.splitlines() if l.startswith('{"event": "fastdraft"')]
    spares = [x.get("spare") for x in fds]
    say(dict(event="fastdraft_events", spares=spares, builds=[[b.split(" ")[0] for b in x.get("build", [])] for x in fds]))
    if a.control:
        # the control is caught when a job FAILS: a wrong draft is refused by the network's comparison.  (At the first reset,
        # the seam at frame 55, the stale pages of segment 1 are all dirty in the frame-55 state too, so nothing is left stale
        # there; the control bites at the reset back to the frame-0 state, job 2's first segment.)
        caught = any(r is not None and r.get("accepted") is False for r in results)
        verdict = "PROVEN" if caught else "REFUTED"
        say(dict(event="verdict", verdict=verdict, accepted=results[0] and results[0].get("accepted")))
    else:
        hashes_ok = True
        for res in results:
            if not a.long:
                hashes_ok = hashes_ok and res is not None and [s["stream_sha256"][:8] for s in res["segments"]] == REC
        ok = all(r is not None and r.get("accepted") and r.get("frames_equal") == nfr and all(s["equal"] for s in r["seams"])
                 for r in results) and hashes_ok
        if a.long:
            for job, res in enumerate(results, 1):
                if res is None:
                    continue
                for sg in res["segments"]:
                    q = json.loads((work / f"job{job}" / f"seg{sg['i']}" / "result.json").read_text())
                    fv = q["frames_verified"]
                    n = len(fv)
                    parts = []
                    for k in range(4):
                        x0, x1 = fv[k * n // 4], fv[min((k + 1) * n // 4, n) - 1]
                        if x1["k"] > x0["k"]:
                            parts.append(round((x1["k"] - x0["k"]) / (x1["seg_wall_s"] - x0["seg_wall_s"]), 1))
                    say(dict(event="quarters", job=job, seg=sg["i"], dev=sg["dev"], fps_per_quarter=parts,
                             whole=round((fv[-1]["k"] - fv[0]["k"]) / (fv[-1]["seg_wall_s"] - fv[0]["seg_wall_s"]), 1)))
        # the drafter was kept and reset: segment 1 of job 1 came from the warm-up spare or a fresh process, the other three
        # from the reset path (spare false, no unpickle / init in the build log)
        resets = [x for x in fds[1:] if x.get("spare") is False and not any(b.startswith(("unpickle", "fastdraft_init")) for b in x.get("build", []))]
        kept = len(fds) == 4 and len(resets) == 3
        verdict = "PROVEN" if (ok and kept) else "REFUTED"
        say(dict(event="verdict", verdict=verdict, all_exact=ok, kept_drafter_resets=len(resets), fastdraft_events=len(fds)))
finally:
    (jd / "stop").touch()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.terminate()
    time.sleep(1.0)
    own.stop()
    leaked = own.left()                              # this gate's blocks that outlived its worker
    removed = own.remove_unmapped()
    say(dict(event="worker_stopped", rc=p.returncode, own_blocks_seen=len(own.names), leaked_blocks=len(leaked), removed=len(removed)))
    if verdict == "PROVEN" and leaked:
        verdict = "REFUTED"
    if out:
        out.close()
    print(f"PROOF_RESULT: {verdict} persistent drafter ({'control' if a.control else ('two 1,099-frame jobs back to back' if a.long else 'two jobs of two segments through one worker')}, {a.dev})",
          flush=True)
raise SystemExit(0 if verdict == "PROVEN" else 1)
