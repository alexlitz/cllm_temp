"""(round 11) loop-level checks of evaluator v13's new mechanisms on short Doom runs (fp32, e8d9b910, scripted keys, from
the frame-0 reference checkpoint), each a separate process:
  base          v13, every mechanism on: exact, stream hash H
  v12           the same frames through v12: exact, the same H (the new loop changes no token)
  rollback      a premise failure injected into lazy chunk 3 (its flag set after its kernels): the chunk and the one
                launched behind it are rolled back and evaluated again by v12's own path -> exact, the same H, >= 1 rollback
  piece_retry   the injected failure, the redo forced through the safe retry (16.8M rows: in pieces, each piece fast
                then safe): exact, the same H, pieces >= 2
CONTROLS (each must be caught: the run reports a failure, never an accepted wrong frame):
  piece_nocommit  the retry's first piece never committed (the second piece evaluated without its entries)
  copy_flip     one bit of a chunk's records flipped on the copy stream after the upload
  tamper_read   the drafter answers its first READ wrongly (crossed into a chunk / deferred: the host's own answer differs)
*[draft -- AI-written, pending review]*
    loop_controls13.py --out X.json [--dev cuda:1] [--frames 3]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parents[3]
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--work", default=None)
    a = ap.parse_args()
    work = Path(a.work or tempfile.mkdtemp(prefix="lc13_", dir="/dev/shm"))
    work.mkdir(parents=True, exist_ok=True)
    common = ["--img", IMG, "--expect", "", "--compact", "--wordhex"]
    rc = work / "refck"
    if not (rc / "frame00_read.pkl").exists():
        subprocess.run([PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "ref", "--frames", str(a.frames + 2), "--want", "",
                        "--ckpt-dir", str(rc), "--ckpt-frames", "0", "--out", str(work / "ref.json")] + common,
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    env0 = dict(os.environ, OMP_NUM_THREADS="4", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", NS_DRAFT_PROC="1",
                NS_FAST_SEED="1", NS_HASH_THREADS="4", NS_LOOP="4", NS_FD_WORKERS="4", NS_DRAFT_NATIVE="1",
                NS_HOST_NATIVE="1", NS11_REC="1")

    def run(name, ev="v13", ctl="", extra_env=None):
        d = work / name
        env = dict(env0, NS13_CTL=ctl, **(extra_env or {}))
        t0 = time.time()
        p = subprocess.run([PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "gpu", "--kind", "fp32", "--dev", a.dev,
                            "--ckpt", str(rc / "frame00_read.pkl"), "--frames", str(a.frames), "--ev", ev, "--pipe",
                            "--need-gib", "4", "--chunk", "16800000", "--prefix-cache", str(work / "prefix.pkl"),
                            "--out", str(d)] + common, cwd=ROOT, env=env, capture_output=True, text=True)
        r = dict(name=name, ev=ev, ctl=ctl, rc=p.returncode, s=round(time.time() - t0, 1))
        rf = d / "result.json"
        if rf.exists():
            j = json.loads(rf.read_text())
            r.update(exact=j["exact"], first_bad=j["first_bad"], frames=len(j["frames_verified"]),
                     frames_equal=j["frames_equal"], hash=j["stream_sha256"],
                     ev_stats={k: v for k, v in j["ev_stats"].items() if "v13" in k or "safe" in k})
        else:
            r.update(exact=False, error=(p.stdout + p.stderr)[-1500:])
        print(json.dumps(r), flush=True)
        return r

    res = {}
    res["base"] = run("base")
    res["v12"] = run("v12", ev="v12")
    res["rollback"] = run("rollback", ctl="fail=3")
    res["piece_retry"] = run("piece_retry", ctl="fail=2,redo_safe=1")
    res["piece_nocommit"] = run("piece_nocommit", ctl="fail=2,redo_safe=1,piece_nocommit=1")
    res["copy_flip"] = run("copy_flip", ctl="copy_flip=5")
    res["tamper_read"] = run("tamper_read", ctl="tamper_read=1")
    H = res["base"].get("hash")
    good = lambda r: r.get("exact") and r.get("frames_equal") == a.frames and r.get("hash") == H   # noqa: E731
    caught = lambda r: not r.get("exact")                                                           # noqa: E731
    checks = dict(
        base=bool(res["base"].get("exact")) and res["base"].get("frames_equal") == a.frames,
        v12_same_hash=good(res["v12"]),
        rollback=good(res["rollback"]) and res["rollback"]["ev_stats"].get("v13_rollbacks", 0) >= 1,
        piece_retry=good(res["piece_retry"]) and res["piece_retry"]["ev_stats"].get("v13_safe_pieces", 0) >= 2,
        piece_nocommit_caught=caught(res["piece_nocommit"]),
        copy_flip_caught=caught(res["copy_flip"]),
        tamper_read_caught=caught(res["tamper_read"]))
    ok = all(checks.values())
    Path(a.out).write_text(json.dumps(dict(checks=checks, runs=res, frames=a.frames, image=IMG), indent=1))
    print("PROOF_RESULT:", "PROVEN" if ok else "REFUTED", json.dumps(checks))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
