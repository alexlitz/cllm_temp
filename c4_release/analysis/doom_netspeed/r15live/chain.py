"""(wave 15) a SUSTAINED live run = a chain of live sessions through persistent workers.  *[draft — AI-written, pending review]*

Why a chain: one machine life cannot be longer than its input region.  Every tool answer is appended at 0xC00000 + i,
i < 2^21 - 1, and nothing is evicted; the level load uses 1,906,013 of the 2,097,151 bytes, and a frame of the lean images
costs 70 (idle) to ~85 bytes (NOTES.md §11).  A session from the frame-0 seed therefore ends after about 2,500 frames
(about 70 s at 35 fps), whatever the pipeline does.  A sustained run is session after session, each from the frame-0
seed (the game restarts), through the same warm worker(s); the restart gaps are part of the run and are reported.

    chain.py NAME --minutes 5 [--mode two|one] [--dev cuda:0] [--session-seconds 60] [--lead 1] [--peer bot:1].. [--f]

  two : leader on cuda:1 (commits by the lead rule), follower on cuda:0 (the displayed session; NOTES.md §6)
  one : one worker on --dev
The workers are started here (as analysis/doom_netspeed/r14tw/runs15.sh starts them), under ~/c4_runs/gpu_bench.lock
(and gpu1_long.lock when cuda:1 is used), and stopped at the end by PID.  Per session the small records are kept in
~/c4_runs/wave15_live_input/chains/NAME/sNN (frames.tsv, events.jsonl, summaries, results, resources); everything in
/dev/shm is removed after each session.  The aggregate is CHAIN/report.json + a fixed table (chain_report.py).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

R15 = Path(__file__).resolve().parent
ROOT = R15.parents[2]
sys.path.insert(0, str(ROOT))
PY = sys.executable
HOME = Path.home()
RUNS = HOME / "c4_runs"
S14 = "/dev/shm/w14f"
CORES = [("0-7,32-39", "16-23", "48-55"), ("8-15,40-47", "24-31", "56-63")]


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout
    except Exception:                                   # noqa: BLE001
        return ""


def snapshot(pids):
    from c4_min.minparam_frames.live_job import resources, machine_snapshot
    m = machine_snapshot()
    return dict(t=time.time(), workers={str(p): resources(p) for p in pids}, loadavg=m["loadavg"],
                mem_available_kb=m["mem"].get("MemAvailable_kb"), shm_used_bytes=m["shm_used_bytes"], gpus=m["gpus"],
                gpu_apps=m["gpu_apps"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--mode", default="two", choices=["two", "one"])
    ap.add_argument("--dev", default="cuda:0", help="one GPU: the device")
    ap.add_argument("--session-seconds", type=float, default=60.0)
    ap.add_argument("--lead", type=int, default=1)
    ap.add_argument("--peer", action="append", default=[])
    ap.add_argument("--f", action="store_true", help="the ff751b71 image (default e8d9b910)")
    ap.add_argument("--no-lock", action="store_true", help="the caller holds the bench lock(s)")
    ap.add_argument("--min-sessions", type=int, default=0, help="(gates) at least this many full-length sessions, whatever --minutes says")
    ap.add_argument("--min-frames", type=int, default=0, help="(gates) per session: live_job --min-frames")
    ap.add_argument("--max-seconds", type=float, default=None, help="(gates) per session: live_job --max-seconds")
    a = ap.parse_args()
    peers = a.peer or ["bot:1"]
    img = str(HOME / "c4_runs/steps_opt" / ("r3_o3.c4img" if a.f else "r2_e_o2.c4img"))
    px = f"{S14}/prefix_{'r3' if a.f else 'e'}_fp32.pkl"
    ck = f"{S14}/refck_{'r3' if a.f else 'e'}_walk7/frame00_read.pkl"
    # (wave 16) another image with its own prefix cache and frame-0 checkpoint (e.g. the session-length images)
    img, px, ck = os.environ.get("LLMVM_IMG", img), os.environ.get("LLMVM_PREFIX", px), os.environ.get("LLMVM_CKPT", ck)
    for p in (img, px, ck):
        assert Path(p).exists(), f"missing {p}"
    chain = RUNS / "wave15_live_input/chains" / a.name
    if chain.exists():
        shutil.rmtree(chain)
    chain.mkdir(parents=True)
    scratch = Path(f"/dev/shm/w15c_{a.name}")
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    devs = ["cuda:1", "cuda:0"] if a.mode == "two" else [a.dev]
    locks = []
    if not a.no_lock:
        names = (["gpu1_long.lock"] if "cuda:1" in devs else []) + ["gpu_bench.lock"]
        for n in names:
            f = open(RUNS / n, "w")
            t_w = time.time()
            fcntl.flock(f, fcntl.LOCK_EX)
            locks.append(f)
            print(json.dumps(dict(event="lock", name=n, waited_s=round(time.time() - t_w, 1))), flush=True)
    env0 = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                NS12_SEEDPROF="0", NS_DRAFT_PROC="1", NS_FAST_SEED="1", NS_HASH_THREADS="8", NS_LOOP="4", NS_FD_WORKERS="4",
                NS_DRAFT_NATIVE="1", NS_HOST_NATIVE="1", NS11_REC="1", NS14_HASH_ASYNC="1", NS_PREFIX_MEMO="1",
                NS_NO_FINAL_CKPT="1")
    sys.path.insert(0, str(R15.parent / "r14tw"))
    from psm_own import OwnBlocks                    # (wave 16 integration) only the blocks this chain's processes map are its own
    own = OwnBlocks()
    workers = []                                         # (serve dir, Popen, dev)
    rc_all = 1
    try:
        for w, d in enumerate(devs):
            sd = scratch / f"serve_{w}"
            sd.mkdir()
            co, hc, dc = CORES[w]
            lf = open(chain / f"worker_{w}.out", "w")
            p = subprocess.Popen(["taskset", "-c", co, PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "gpu-serve", "--kind", "fp32",
                                  "--dev", d, "--ev", "v14", "--jobs", str(sd), "--out", str(scratch / "x"), "--img", img,
                                  "--expect", "", "--compact", "--wordhex", "--keys", "walk_7", "--prefix-cache", px],
                                 cwd=str(ROOT), env=dict(env0, NS14_DRAFT_CPUS=dc, NS14_HASH_CPUS=hc), stdout=lf, stderr=subprocess.STDOUT)
            workers.append((sd, p, d))
        t_w = time.time()
        for sd, p, d in workers:
            while not (sd / "ready.json").exists():
                if p.poll() is not None:
                    raise RuntimeError(f"worker on {d} died at start (see {chain}/worker_*.out)")
                time.sleep(0.5)
        pids = [json.loads((sd / "ready.json").read_text())["pid"] for sd, _, _ in workers]
        print(json.dumps(dict(event="workers_ready", pids=pids, devs=devs, s=round(time.time() - t_w, 1))), flush=True)
        meta = dict(name=a.name, mode="two GPUs (leader cuda:1, follower cuda:0)" if a.mode == "two" else f"one GPU ({a.dev})",
                    image=os.path.basename(img), lead=a.lead, peers=peers, session_seconds=a.session_seconds, minutes=a.minutes,
                    worker_pids=pids, devs=devs, t_chain=time.time(), start=snapshot(pids), sessions=[])
        t_end = time.time() + a.minutes * 60.0
        i = 0
        ok = True
        while True:
            left = t_end - time.time()
            if i < a.min_sessions:
                left = max(left, a.session_seconds)     # (gates) a slow first session does not use up the chain
            if left < 5.0:
                break
            secs = min(a.session_seconds, left)
            sn = f"{a.name}_s{i:03d}"
            sess = Path(f"/dev/shm/llmvm_live/w15/{sn}")
            if sess.exists():
                shutil.rmtree(sess)
            outs = []
            jobs = []
            roles = ["leader", "follower"] if a.mode == "two" else ["solo"]
            t_s = time.time()
            for (sd, _, d), role in zip(workers, roles):
                o = Path(f"/dev/shm/w15live/{sn}_{role}")
                if o.exists():
                    shutil.rmtree(o)
                outs.append(o)
                cmd = [PY, "-m", "c4_min.minparam_frames.live_job", "--serve", str(sd), "--session", str(sess), "--seconds", str(secs),
                       "--out", str(o), "--img", img, "--ckpt", ck, "--prefix-cache", px, "--role", role, "--no-sampler",
                       "--lead", str(0 if role == "follower" else a.lead)]
                if a.min_frames:
                    cmd += ["--min-frames", str(a.min_frames)] + (["--max-seconds", str(a.max_seconds)] if a.max_seconds else [])
                if role != "follower":
                    cmd += ["--record-keys", f"/dev/shm/w15live/{sn}.record.bin"]      # the committed key log (kept: it replays the session)
                    for pr in peers:
                        cmd += ["--peer", pr]
                jobs.append(subprocess.Popen(["taskset", "-c", "28-31"] + cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
            rcs = [j.wait() for j in jobs]
            keep = chain / f"s{i:03d}"
            keep.mkdir()
            for name in ("frames.tsv", "frames_leader.tsv", "events.jsonl", "summary.json", "summary_leader.json", "run.json", "info.json"):
                if (sess / name).exists():
                    shutil.copy(sess / name, keep / name)
            rb = {}
            for o, role in zip(outs, roles):
                for name in ("result.json", "resources.json"):
                    if (o / name).exists():
                        shutil.copy(o / name, keep / f"{role}_{name}")
                lg = o / "seg0" / "log.jsonl"
                rb[role] = sum(1 for ln in open(lg) if '"event": "lazy_rollback"' in ln) if lg.exists() else None
            (keep / "rollbacks.json").write_text(json.dumps(rb))
            recf = Path(f"/dev/shm/w15live/{sn}.record.bin")
            if recf.exists():
                shutil.move(str(recf), keep / "record.bin")
            for o, role in zip(outs, roles):               # the verified frames' hashes (the reference replay compares with them)
                try:
                    fv = json.loads((o / "seg0" / "result.json").read_text())["frames_verified"]
                    (keep / f"{role}_frames_sha.json").write_text(json.dumps({int(f["k"]): f["sha256"] for f in fv}))
                except (OSError, ValueError, KeyError):
                    pass
            if a.mode == "two":                           # the cross-check: every common frame identical on the two GPUs
                try:
                    hs = [{int(f["k"]): f["sha256"] for f in json.loads((o / "seg0" / "result.json").read_text())["frames_verified"]} for o in outs]
                    common = set(hs[0]) & set(hs[1])
                    cross = dict(common=len(common), equal=sum(1 for k in common if hs[0][k] == hs[1][k]))
                except (OSError, ValueError, KeyError) as e:
                    cross = dict(common=0, equal=0, error=repr(e)[:200])
                (keep / "cross.json").write_text(json.dumps(cross))
            shutil.rmtree(sess, ignore_errors=True)       # raw frames and the 200,000 release batches: not kept
            for o in outs:
                shutil.rmtree(o, ignore_errors=True)
            snap = snapshot(pids)
            (keep / "snapshot_end.json").write_text(json.dumps(snap))
            sm = json.loads((keep / "summary.json").read_text()) if (keep / "summary.json").exists() else {}
            rec = dict(i=i, rcs=rcs, seconds=secs, t_submit=t_s, t_done=time.time(), frames=sm.get("frames"), exact=sm.get("exact"),
                       fps=sm.get("fps_decode_span"), hangs=sm.get("hangs"), input_full=sm.get("input_full"),
                       loadavg=snap["loadavg"][0])
            sl = json.loads((keep / "summary_leader.json").read_text()) if (keep / "summary_leader.json").exists() else sm
            rec.update(role=sm.get("role"), key_events=sl.get("key_events"))
            if sm.get("role") != roles[-1] or not sl.get("key_events"):     # the session ran as configured: its role, its key sources
                ok = False
            if a.mode == "two":
                rec["cross"] = cross
                if cross["common"] == 0 or cross["equal"] != cross["common"]:
                    ok = False
            meta["sessions"].append(rec)
            print(json.dumps(dict(event="session", **rec)), flush=True)
            (chain / "chain.json").write_text(json.dumps(meta, indent=1))
            if any(rcs) or not sm.get("exact") or not ok:
                ok = False
                break
            i += 1
        meta["end"] = snapshot(pids)
        meta["ok"] = ok
        (chain / "chain.json").write_text(json.dumps(meta, indent=1))
        rc_all = 0 if ok else 1
    finally:
        for sd, p, d in workers:                         # stop by PID: the stop file, then SIGTERM, then SIGKILL
            (sd / "stop").touch()
        for sd, p, d in workers:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.send_signal(signal.SIGTERM)
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
        time.sleep(1.0)
        own.stop()
        own.remove_unmapped()                             # a killed worker leaves its block: its own blocks no live process maps
        shutil.rmtree(scratch, ignore_errors=True)
        for f in locks:
            f.close()
    subprocess.run([PY, str(R15 / "chain_report.py"), str(chain)])
    return rc_all


if __name__ == "__main__":
    raise SystemExit(main())
