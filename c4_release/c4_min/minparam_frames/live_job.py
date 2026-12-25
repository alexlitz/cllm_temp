"""A live-keys session through a persistent worker (wave 15).  *[draft — AI-written, pending review]*

    python -m c4_min.minparam_frames.live_job --serve DIR --session DIR --lead D --seconds S --out OUTDIR [--peer SPEC]..
                                    [--ckpt frame00_read.pkl | --boot] [--record-keys FILE] [--img .. --compact --wordhex ..]

`--serve` is a running `e1m1_faithful gpu-serve` worker's job directory (started by analysis/doom_netspeed/r14tw/runs15.sh
`start` / `startf`; `ready.json` names its device, build and evaluator).  This writes one job = one segment with `live:`
keys (`e1m1_faithful.gpu(live=...)`: the trusted key orchestrator `live_play.LiveSession` runs inside the worker), waits for
the worker's `.done.json` (bounded by --job-timeout: a session is reported failed, never awaited forever) and copies the
verdict to OUTDIR/result.json.  Around the job it records what a sustained measurement needs:
  * OUTDIR/machine_start.json, machine_end.json: load, free memory, per-GPU utilisation / memory / clocks / temperature,
    the GPU compute apps, the largest processes, /dev/shm use;
  * OUTDIR/processes_during.json: every process seen while the session ran (first-seen time, pid, its command);
  * OUTDIR/resources.json: the worker's and its drafter's RSS, the worker's GPU memory and /dev/shm use at the start
    and the end;
  * OUTDIR/sampler.jsonl (unless --no-sampler): analysis/doom_netspeed/r14tw/tools/sampler.py at 2 Hz (CPU frequency and
    k10temp, nvidia-smi at 3 Hz, the worker's threads) from before the job to after it.
`live_report.py SESSION_DIR OUTDIR` turns these into the standard report.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SAMPLER = ROOT / "analysis/doom_netspeed/r14tw/tools/sampler.py"
E_FRAME0 = "/dev/shm/w14f/refck_e_walk7/frame00_read.pkl"
F_FRAME0 = "/dev/shm/w14f/refck_r3_walk7/frame00_read.pkl"
E_IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
F_IMG = "/home/alexlitz/c4_runs/steps_opt/r3_o3.c4img"


def sh(cmd, timeout=20):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:                                   # noqa: BLE001
        return ""


def rss_kb(pid):
    try:
        for ln in open(f"/proc/{int(pid)}/status"):
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1])
    except (OSError, ValueError):
        pass
    return None


def children(pid):
    out = []
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            out += [int(x) for x in open(f"/proc/{pid}/task/{t}/children").read().split()]
    except OSError:
        pass
    return out


def gpu_apps():
    apps = {}
    for ln in sh("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits").splitlines():
        p = ln.split(",")
        if len(p) == 2 and p[0].strip().isdigit():
            apps[int(p[0])] = int(p[1].strip())
    return apps


def shm_used():
    ln = sh("df -B1 --output=used /dev/shm").splitlines()
    try:
        return int(ln[1].strip())
    except (IndexError, ValueError):
        return None


def machine_snapshot():
    gpus = []
    for ln in sh("nvidia-smi --query-gpu=index,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw "
                 "--format=csv,noheader,nounits").splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 7:
            gpus.append(dict(index=int(p[0]), util_pct=int(p[1]), mem_used_mib=int(p[2]), clock_sm_mhz=int(p[3]),
                             clock_mem_mhz=int(p[4]), temp_c=int(p[5]), power_w=float(p[6])))
    apps = []
    for ln in sh("nvidia-smi --query-compute-apps=pid,used_memory,gpu_bus_id --format=csv,noheader,nounits").splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) == 3 and p[0].isdigit():
            apps.append(dict(pid=int(p[0]), mem_mib=int(p[1]), bus_id=p[2], cmd=sh(f"ps -o args= -p {p[0]}")[:160]))
    procs = []
    for ln in sh("ps -eo pid,pcpu,rss,etimes,args --sort=-rss | head -30").splitlines()[1:]:
        p = ln.split(None, 4)
        if len(p) == 5:
            procs.append(dict(pid=int(p[0]), cpu_pct=float(p[1]), rss_mb=round(int(p[2]) / 1024), elapsed_s=int(p[3]),
                              args=p[4][:200]))
    mi = {}
    for ln in open("/proc/meminfo"):
        k, v = ln.split(":", 1)
        if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Shmem", "Cached"):
            mi[k + "_kb"] = int(v.split()[0])
    return dict(t=time.time(), loadavg=list(os.getloadavg()), mem=mi, gpus=gpus, gpu_apps=apps, largest_processes=procs,
                shm_used_bytes=shm_used())


def processes_seen(seen, keep_own):
    """every process now alive that was not seen before: {pid: first_seen_t, etimes, args}"""
    new = []
    for ln in sh("ps -eo pid,etimes,args --no-headers").splitlines():
        p = ln.split(None, 2)
        if len(p) != 3 or int(p[0]) in seen or int(p[0]) in keep_own:
            continue
        seen.add(int(p[0]))
        new.append(dict(pid=int(p[0]), first_seen_t=time.time(), elapsed_s_at_first_seen=int(p[1]), args=p[2][:200]))
    return new


def resources(pid):
    kids = children(pid)
    return dict(t=time.time(), worker_rss_kb=rss_kb(pid), drafter_rss_kb=[rss_kb(c) for c in kids],
                drafter_pids=kids, worker_gpu_mib=gpu_apps().get(pid), shm_used_bytes=shm_used())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--lead", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--peer", action="append", default=[])
    ap.add_argument("--record-keys", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None, help="the segment's checkpoint (default: the image's frame-0 read checkpoint)")
    ap.add_argument("--boot", action="store_true", help="from the program start (no frame-0 checkpoint)")
    ap.add_argument("--img", default=E_IMG)
    ap.add_argument("--expect", default="")
    ap.add_argument("--compact", action="store_true", default=True)
    ap.add_argument("--planar", action="store_true")
    ap.add_argument("--wordhex", action="store_true", default=True)
    ap.add_argument("--chunk", type=int, default=16_800_000)
    ap.add_argument("--prefix-cache", default=None)
    ap.add_argument("--min-frames", type=int, default=0, help="the session does not end at --seconds before this many frames are "
                    "verified (live_play; 0 = off); it ends at --max-seconds in any case")
    ap.add_argument("--max-seconds", type=float, default=None, help="with --min-frames: the cap (default --seconds + 600)")
    ap.add_argument("--job-timeout", type=float, default=None, help="default: seconds (the cap with --min-frames) + 600")
    ap.add_argument("--sampler", default=str(SAMPLER))
    ap.add_argument("--no-sampler", action="store_true")
    ap.add_argument("--name", default=None, help="the session's name in reports (default: OUTDIR's name)")
    ap.add_argument("--role", default="solo", choices=["solo", "leader", "follower"],
                    help="two GPUs (NOTES.md §6): leader = this worker commits the key batches (its --lead is the session's); "
                         "follower = the displayed session, waits for the leader's commits at every READ (--lead 0).  One session "
                         "directory for both; start the leader first (the follower waits for its info.json)")
    a = ap.parse_args()

    sd, sess, out = Path(a.serve), Path(a.session), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rd = json.loads((sd / "ready.json").read_text())
    pid = int(rd["pid"])
    img = str(Path(a.img).expanduser())
    ckpt = "boot" if a.boot else (a.ckpt or (F_FRAME0 if img == F_IMG else E_FRAME0))
    px = a.prefix_cache or ("/dev/shm/w14f/prefix_r3_fp32.pkl" if img == F_IMG else "/dev/shm/w14f/prefix_e_fp32.pkl")
    info = dict(w=320, h=200, image=os.path.basename(img), ev=rd["ev"], dev=rd["dev"])
    live = dict(lead=a.lead, seconds=a.seconds, sources=list(a.peer), record_keys=a.record_keys, info=info, role=a.role,
                min_frames=a.min_frames, max_seconds=a.max_seconds)
    if a.role == "follower":
        assert a.lead == 0 and not a.peer, "a follower takes the leader's commits: --lead 0 and no --peer"
    job = dict(kind=rd["kind"], ev=rd["ev"], chunk=a.chunk, keys=f"live:{sess}", img=img, expect=a.expect, compact=True,
               planar="word" if a.wordhex else a.planar, want="", prefix_cache=px, env={},
               segments=[dict(ckpt=ckpt, out=str(out / "seg0"), frames=None, stop_step=None)], live=live)
    cap = max(a.seconds, a.max_seconds or (a.seconds + 600.0)) if a.min_frames else a.seconds
    timeout = a.job_timeout or (cap + 600.0)
    (out / "job.json").write_text(json.dumps(job, indent=1))
    own = {os.getpid(), pid} | set(children(pid))
    (out / "machine_start.json").write_text(json.dumps(machine_snapshot(), indent=1))
    res0 = resources(pid)
    sampler = None
    stopf = out / "sampler.stop"
    if stopf.exists():
        stopf.unlink()
    if not a.no_sampler and Path(a.sampler).exists():
        sampler = subprocess.Popen([sys.executable, str(a.sampler), "--out", str(out / "sampler.jsonl"), "--hz", "2",
                                    "--match-pid", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        own.add(sampler.pid)
    seen, during = set(), []
    t0 = time.time()
    name = f"{int(time.time() * 1000)}_{os.getpid()}"
    tmp, jf = sd / f".{name}.tmp", sd / f"{name}.job.json"
    tmp.write_text(json.dumps(job))
    os.replace(tmp, jf)
    done = sd / f"{name}.done.json"
    timed_out, rc = False, 0
    print(json.dumps(dict(event="job_sent", name=name, worker_pid=pid, dev=rd["dev"], session=str(sess), lead=a.lead,
                          seconds=a.seconds, sources=a.peer, ckpt=ckpt)), flush=True)
    while not done.exists():
        if time.time() - t0 > timeout:
            timed_out = True
            break
        during += processes_seen(seen, own)
        time.sleep(1.0)
    t1 = time.time()
    if stopf.exists() or sampler is not None:
        stopf.touch()
    res1 = resources(pid)
    (out / "machine_end.json").write_text(json.dumps(machine_snapshot(), indent=1))
    (out / "processes_during.json").write_text(json.dumps(during, indent=1))
    (out / "resources.json").write_text(json.dumps(dict(start=res0, end=res1), indent=1))
    result = dict(name=a.name or out.name, session=str(sess), serve=str(sd), dev=rd["dev"], worker_pid=pid, exact=False,
                  timed_out=timed_out, job_s=round(t1 - t0, 3), lead=a.lead, seconds=a.seconds, sources=list(a.peer),
                  ckpt=ckpt, image=os.path.basename(img), role=a.role)
    if done.exists():
        dj = json.loads(done.read_text())
        done.unlink()
        result["worker_ok"] = dj.get("ok")
        seg = (dj.get("segments") or [{}])[0]
        if "error" in seg:
            result["error"] = seg["error"][-3000:]
        rp = out / "seg0" / "result.json"
        if rp.exists():
            r = json.loads(rp.read_text())
            result.update(exact=bool(r.get("exact")), tokens=r.get("tokens"), stream_sha256=r.get("stream_sha256"),
                          lazy_redone=r.get("lazy_redone"), call_s=seg.get("call_s"), live=r.get("live"),
                          draft_stats=r.get("draft_stats"), host_stats=r.get("host_stats"))
            rc = 0 if r.get("exact") else 1
        jf.unlink(missing_ok=True)
    else:
        result["error"] = "job_timeout"
        rc = 2
    (out / "result.json").write_text(json.dumps(result, indent=1))
    if sampler is not None:
        try:
            sampler.wait(timeout=30)
        except subprocess.TimeoutExpired:
            sampler.kill()
    lv = result.get("live") or {}
    print(json.dumps(dict(event="live_done", name=result["name"], exact=result["exact"], timed_out=timed_out,
                          frames=lv.get("frames"), fps_decode_span=lv.get("fps_decode_span"),
                          latency_ms={k: (v["p50"], v["p95"], v["max"]) for k, v in (lv.get("latency_ms") or {}).items()} if lv else None,
                          hangs=lv.get("hangs"), job_s=result["job_s"])), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
