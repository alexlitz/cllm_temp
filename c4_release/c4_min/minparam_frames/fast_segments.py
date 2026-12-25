"""Segment-parallel verification of faithful E1M1 frames on several GPUs, with explicit seam checks.
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.11

Frames [b_0, b_n] are split at frame boundaries b_0 < b_1 < ... < b_n.  Segment i is an ordinary
seeded run (e1m1_faithful gpu, the pipelined verifier): the network is seeded ONCE, as tokens, with
the reference checkpoint at the fd-0 read of frame b_i (one store frame per live memory word, as
every seeded run here), then decodes one causal stream in which every emitted token is checked
against the reference.  Segments run concurrently, one per GPU.

Chaining (the seam check).  A segment's seed is a host-chosen copy of a reference state, so a
segment counts only if that state is the state the previous segment's network actually reached:
segment i (i < n-1) runs past frame b_{i+1} exactly to the reference step S at which segment i+1's
seed was taken, and writes what its host decoded from the network's own tokens there (seam_out:
the memory words the network's stores wrote, the I/O tool state, the input-row count, the last
frame's 35 tokens); segment i+1 writes the state it was seeded with (seam_in).  The run is
accepted only if every seam_out == the next seam_in, field by field.  Two things are NOT equal at a
seam and are not claimed: the KV caches (the seeded segment's cache holds the seed frames at other
positions) -- the seam is the VM state the cache encodes, the same premise as every seeded run of
FRAMES_DOOM_FAITHFUL.md (and checked there once against an unseeded run, §3.9).

    python -m c4_min.minparam_frames.fast_segments --kind fp32 --bounds 0,5,10 --devs cuda:0,cuda:1 --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def seed_step(ckpt, img, expect, compact, keys, planar):
    """the reference step S0 at which e1m1_faithful.gpu seeds from this checkpoint"""
    from . import e1m1_faithful as EF
    from .frref import FastRef
    prog = EF.load_program(img, expect, compact)
    fr = FastRef(prog, EF.make_tool(keys, planar, EF.E.read_wad()))
    fr.load(pickle.load(open(ckpt, "rb"))["ref"])
    while True:
        f, ev = fr.step()
        if ev is None:
            break
    return fr.steps


def collect_frames(frame_lists, bounds, first=None):
    """The frames of all segments by frame index, and the frame part of the verdict.
    (wave 15, 2026-12-24) A segment's frames_verified may name one frame twice with the same hash: the LAST segment's
    final chunk ends at the request that completes the run's last frame, and the loop (fast_verify4.run) reports the
    frames its drained path detects from a count taken BEFORE its resolve_all(); drain() -- a frame that a deferred
    request of a still-queued lazy chunk had already reported is listed again.  The frame was verified once either
    way (the same sha256 from the host tool's own list), so it counts once here.  Two reports of one frame index with
    DIFFERENT hashes, or any report with equal == False, are failures: the verdict needs every frame index of
    [b0 + 1, b_n] exactly once as a distinct index, all equal to the wanted hash.
    -> (frames sorted by k, dict(complete, all_equal, duplicate_reports, hash_conflicts))"""
    by_k, dup, conflict = {}, 0, []
    for lst in frame_lists:
        for fr in lst:
            k = int(fr["k"])
            eq = fr.get("equal")
            if k in by_k:
                if by_k[k]["sha256"] != fr["sha256"]:
                    conflict.append(k)
                else:
                    dup += 1
                if eq is False:
                    by_k[k]["equal"] = False        # a report that says "not equal" is never hidden by another
                continue
            by_k[k] = dict(k=k, sha256=fr["sha256"], equal=eq)
    frames = [by_k[k] for k in sorted(by_k)]
    # first: the first wanted frame index (0 for a run with a boot segment); default b0 + 1
    want = list(range(bounds[0] + 1 if first is None else first, bounds[-1] + 1))
    verdict = dict(complete=sorted(by_k) == want and not conflict,
                   all_equal=all(f["equal"] for f in frames),
                   duplicate_reports=dup, hash_conflicts=sorted(set(conflict)),
                   reported=sum(len(x) for x in frame_lists), distinct=len(frames))
    return frames, verdict


def _abs_times(res, segs, nframes):
    """(round 12) the same two rates from unrounded clocks: decode = the longest per-device span of its segments' runs
    (each worker's own [run start, run end], absolute), wall = first segment start to last segment end as above
    (decode_wall_s above is each segment's wall rounded to 0.1 s)"""
    try:
        sp = {}
        for r in res:
            t0_, t1_ = r["run_t_abs"]
            lo, hi = sp.get(r["dev"], (t0_, t1_))
            sp[r["dev"]] = (min(lo, t0_), max(hi, t1_))
        dec = max(hi - lo for lo, hi in sp.values())
        wall = max(s["t1"] for s in segs) - min(s["t0"] for s in segs)
        return dict(decode_span_s=round(dec, 3), verified_fps_decode_span=round(nframes / max(dec, 1e-9), 3), wall_span_s=round(wall, 3),
                    verified_fps_wall_span=round(nframes / max(wall, 1e-9), 3))
    except Exception:                    # noqa: BLE001
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--bounds", required=True, help="frame boundaries, e.g. 0,5,10")
    ap.add_argument("--devs", default="cuda:0,cuda:1")
    ap.add_argument("--keys", default="script")
    ap.add_argument("--img", default=None)
    ap.add_argument("--expect", default=None)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--planar", action="store_true")
    ap.add_argument("--wordhex", action="store_true",
                    help="opt-in word-hex frame line (printf %%08x per framebuffer word; DOOM_STEPS_OPT.md §8)")
    ap.add_argument("--want", default="script26")
    ap.add_argument("--chunk", type=int, default=2_100_000)
    ap.add_argument("--ev", default="v3")
    ap.add_argument("--refck", default=None, help="dir of reference checkpoints frameKK_read.pkl (made if missing)")
    ap.add_argument("--prefix-cache", default=None)
    ap.add_argument("--tamper-seam", type=int, default=None, help="negative control: seed segment i with one wrong word")
    ap.add_argument("--long-lived", action="store_true", help="one worker process per device builds the network and "
                    "runner once and runs its segments (i = d, d + #devs, ...) in turn (e1m1_faithful gpu-seq)")
    ap.add_argument("--serve", default=None, help="round 5 (opt-in): job dirs of running persistent workers "
                    "(e1m1_faithful gpu-serve), one per device in --devs order; segments as --long-lived")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--job-timeout", type=float, default=900.0,
                    help="seconds a served worker may take for its job(s); past it the job is reported failed (never an endless wait)")
    a = ap.parse_args()
    if a.wordhex:
        a.planar = "word"                       # as e1m1_faithful --wordhex
    from . import e1m1_faithful as EF
    img = a.img or str(EF.FID_IMG)
    expect = EF.FID_SHA if a.expect is None else (a.expect or None)
    # (wave 16) "boot,b0,b1,...": a first segment with NO seed -- from step 0 of the image to the reference step at which the
    # segment of frame b0 is seeded (it verifies the boot's every token and frames 0..b0); its seam_out is compared with that
    # segment's seam_in as at every other seam.  "boot,b0" alone: one unseeded run through frame b0.
    boot = a.bounds.split(",")[0] == "boot"
    bounds = [int(x) for x in a.bounds.split(",")[1 if boot else 0:]]
    devs = a.devs.split(",")
    a.out.mkdir(parents=True, exist_ok=True)
    refck = Path(a.refck) if a.refck else a.out / "refck"
    refck.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "segments_log.jsonl", "a")

    def say(m):
        m.setdefault("t", time.strftime("%Y-%m-%d %H:%M:%S"))
        log.write(json.dumps(m) + "\n")
        log.flush()
        print(json.dumps(m), flush=True)

    if a.want == "script26":
        want = EF.script_ref_frames()
    elif a.want:
        j = json.loads(Path(a.want).read_text())
        fl = j["frames"] if isinstance(j, dict) else j
        want = {int(x.get("k", x.get("frame"))): x["sha256"] for x in fl}
    else:
        want = None
    # 1. reference checkpoints at the boundaries (native reference, seconds)
    need = [b for b in bounds[:-1] if not (refck / f"frame{b:02d}_read.pkl").exists()]
    if need:
        t0 = time.time()
        r = EF.reference(max(bounds) + 1, a.keys, img, expect, a.compact, a.planar, want, refck, set(need),
                         log=lambda m: None)
        say(dict(event="reference", frames=r["n_frames"], all_equal=r["all_equal"], s=round(time.time() - t0, 1)))
    # 2. the prefix prefill, once
    pc = Path(a.prefix_cache) if a.prefix_cache else a.out / f"prefix_{a.kind}.pkl"
    common = ["--kind", a.kind, "--img", img, "--expect", expect or "", "--keys", a.keys]
    common += (["--compact"] if a.compact else [])
    common += ["--wordhex"] if a.planar == "word" else (["--planar"] if a.planar else [])
    if not pc.exists():
        t0 = time.time()
        subprocess.run([PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "prefix", "--out", str(a.out / "x"),
                        "--prefix-cache", str(pc)] + common, cwd=ROOT, check=True)
        say(dict(event="prefix_cache", path=str(pc), s=round(time.time() - t0, 1)))
    # 3. segments, concurrently (one per device; more segments than devices run in turn)
    # one entry per segment: its seed (a reference checkpoint, or "boot"), where it stops (the next segment's seed step) or
    # how many frames it runs (the last segment), and the frames it contributes
    plan = []
    if boot and len(bounds) == 1:
        plan.append(dict(ckpt="boot", stop_step=None, nframes=bounds[0] + 1, frames=(0, bounds[0])))
    else:
        if boot:
            plan.append(dict(ckpt="boot", stop_step=seed_step(refck / f"frame{bounds[0]:02d}_read.pkl", img, expect, a.compact,
                                                              a.keys, a.planar), nframes=None, frames=(0, bounds[0])))
        for j in range(len(bounds) - 1):
            last = j == len(bounds) - 2
            plan.append(dict(ckpt=str(refck / f"frame{bounds[j]:02d}_read.pkl"),
                             stop_step=None if last else seed_step(refck / f"frame{bounds[j + 1]:02d}_read.pkl", img, expect,
                                                                   a.compact, a.keys, a.planar),
                             nframes=bounds[-1] - bounds[j] if last else None, frames=(bounds[j] + 1, bounds[j + 1])))
    segs = []
    for i, pl in enumerate(plan):
        d = a.out / f"seg{i}"
        cmd = [PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "gpu", "--ckpt", pl["ckpt"], "--out", str(d), "--ev", a.ev,
               "--pipe", "--chunk", str(a.chunk), "--need-gib", "0", "--prefix-cache", str(pc), "--want", a.want] + common
        if pl["stop_step"] is not None:
            cmd += ["--stop-step", str(pl["stop_step"])]
        else:
            cmd += ["--frames", str(pl["nframes"])]
        segs.append(dict(i=i, dir=d, cmd=cmd, frames=pl["frames"], ckpt=pl["ckpt"], stop_step=pl["stop_step"],
                         nframes=pl["nframes"]))
    t_all = time.time()
    if a.serve:
        sdirs = [Path(x) for x in a.serve.split(",")]
        assert len(sdirs) == len(devs)
        waits = []
        for d, (dev, sd) in enumerate(zip(devs, sdirs)):
            rd = json.loads((sd / "ready.json").read_text())
            assert rd["dev"] == dev and rd["kind"] == a.kind and rd["ev"] == a.ev, (rd, dev, a.kind, a.ev)
            mine = [x for x in segs if x["i"] % len(devs) == d]
            if not mine:
                continue
            job = dict(kind=a.kind, ev=a.ev, chunk=a.chunk, keys=a.keys, img=img, expect=expect or "", compact=a.compact,
                       planar=a.planar, want=a.want, prefix_cache=str(pc),
                       env=({"NS_TAMPER_SEED": "1"} if a.tamper_seam is not None
                            and any(x["i"] == a.tamper_seam for x in mine) else {}),
                       segments=[dict(ckpt=x["ckpt"], out=str(x["dir"]), frames=x["nframes"], stop_step=x["stop_step"])
                                 for x in mine])
            name = f"{int(time.time() * 1000)}_{os.getpid()}_{d}"
            tmp = sd / f".{name}.tmp"
            tmp.write_text(json.dumps(job))
            os.replace(tmp, sd / f"{name}.job.json")
            for x in mine:
                x["dev"] = dev
            waits.append((sd / f"{name}.done.json", mine, time.time()))
            say(dict(event="job_sent", dev=dev, segments=[x["i"] for x in mine], worker_pid=rd["pid"]))
        for df, mine, t0 in waits:
            while not df.exists():
                if time.time() - t0 > a.job_timeout:
                    say(dict(event="job_timeout", segments=[x["i"] for x in mine], after_s=round(time.time() - t0, 1),
                             worker_pid=rd["pid"]))
                    for x in mine:
                        x["timeout"] = True
                    break
                time.sleep(0.05)
            if not df.exists():
                continue
            dj = json.loads(df.read_text())
            df.unlink()
            for x, r in zip(mine, dj["segments"]):
                x["rc"] = 0 if r.get("exact") else 1
                x["t0"], x["t1"] = t0, time.time()
            say(dict(event="job_done", ok=dj["ok"], segments=[x["i"] for x in mine],
                     errors=[r["error"][-3000:] for r in dj["segments"] if "error" in r]))
    if a.long_lived:
        procs = []
        for d, dev in enumerate(devs):
            mine = [x for x in segs if x["i"] % len(devs) == d]
            if not mine:
                continue
            jobs = [dict(ckpt=x["ckpt"], out=str(x["dir"]), frames=x["nframes"], stop_step=x["stop_step"]) for x in mine]
            jf = a.out / f"worker{d}_jobs.json"
            jf.write_text(json.dumps(jobs))
            cmd = [PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "gpu-seq", "--jobs", str(jf), "--out", str(a.out / "x"),
                   "--ev", a.ev, "--chunk", str(a.chunk), "--prefix-cache", str(pc), "--want", a.want, "--dev", dev] + common
            env = dict(os.environ)
            if a.tamper_seam is not None and any(x["i"] == a.tamper_seam for x in mine):
                env["NS_TAMPER_SEED"] = "1"            # (control: every segment of that worker is tampered)
            t0 = time.time()
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(a.out / f"worker{d}.out", "w"), stderr=subprocess.STDOUT)
            procs.append((d, dev, mine, p, t0))
            for x in mine:
                x["dev"] = dev
            say(dict(event="worker_start", dev=dev, segments=[x["i"] for x in mine]))
        for d, dev, mine, p, t0 in procs:
            rc = p.wait()
            t1 = time.time()
            for x in mine:
                x["rc"], x["t0"], x["t1"] = rc, t0, t1
            say(dict(event="worker_end", dev=dev, rc=rc, wall_s=round(t1 - t0, 1)))
    running, pending = {}, ([] if (a.long_lived or a.serve) else list(segs))
    free = list(devs)
    while pending or running:
        while pending and free:
            s = pending.pop(0)
            dev = free.pop(0)
            env = dict(os.environ)
            if a.tamper_seam is not None and s["i"] == a.tamper_seam:
                env["NS_TAMPER_SEED"] = "1"
            s["dev"] = dev
            s["t0"] = time.time()
            s["proc"] = subprocess.Popen(s["cmd"] + ["--dev", dev], cwd=ROOT, env=env,
                                         stdout=open(a.out / f"seg{s['i']}.out", "w"), stderr=subprocess.STDOUT)
            running[s["i"]] = s
            say(dict(event="segment_start", i=s["i"], dev=dev, frames=s["frames"]))
        for i, s in list(running.items()):
            if s["proc"].poll() is not None:
                s["rc"] = s["proc"].returncode
                s["t1"] = time.time()
                free.append(s["dev"])
                del running[i]
                say(dict(event="segment_end", i=i, rc=s["rc"], wall_s=round(s["t1"] - s["t0"], 1)))
        time.sleep(2)
    # 4. seams and the verdict
    res, seams, frame_lists = [], [], []
    for s in segs:
        if not (s["dir"] / "result.json").exists():
            # (round 15) no result at all (a worker died, or a job that timed out before writing one): a failed segment
            (s["dir"] / "result.json").write_text(json.dumps(dict(
                exact=False, first_bad={"where": "no_result" if not s.get("timeout") else "job_timeout"}, tokens=0, frames_verified=[],
                frames_equal=0, stream_sha256=None, dev=s["dev"],
                wall_s=round(s.setdefault("t1", time.time()) - s.setdefault("t0", t_all), 1))))   # (a served job that failed sets neither)
        r = json.loads((s["dir"] / "result.json").read_text())
        res.append(dict(i=s["i"], dev=s["dev"], rc=s["rc"], exact=r["exact"] and not s.get("timeout", False), first_bad=r["first_bad"],
                        tokens=r["tokens"], stream_sha256=r["stream_sha256"], decode_wall_s=r["wall_s"],
                        gpu_s=r.get("gpu_s"), frames=[(f["k"], f.get("equal")) for f in r["frames_verified"]],
                        seed=r.get("seed"), process_wall_s=round(s.setdefault("t1", time.time()) - s.setdefault("t0", t_all), 1), run_t_abs=r.get("run_t_abs"),
                        timeout=s.get("timeout", False)))
        frame_lists.append([f for f in r["frames_verified"] if s["frames"][0] <= f["k"] <= s["frames"][1]])
    for s, t in zip(segs, segs[1:]):
        so = json.loads((s["dir"] / "seam_out.json").read_text()) if (s["dir"] / "seam_out.json").exists() else None
        si = json.loads((t["dir"] / "seam_in.json").read_text()) if (t["dir"] / "seam_in.json").exists() else dict(step=None)
        diff = None if so is None else sorted(k for k in si if so.get(k) != si[k])
        seams.append(dict(between=(s["i"], t["i"]), step=si["step"], equal=(so is not None and not diff),
                          differing=diff, seam_out=so is not None))
    # (wave 16) a boot segment contributes frames 0..b0 as well: every frame index of [0, b_n] exactly once
    frames, verdict = collect_frames(frame_lists, bounds, first=0 if boot else None)
    ok = (all(r["exact"] for r in res) and all(x["equal"] for x in seams) and verdict["complete"]
          and verdict["all_equal"])
    wall = max(s["t1"] for s in segs) - min(s["t0"] for s in segs)
    # decode wall per device: its segments run in turn in long-lived mode, concurrently otherwise
    per_dev = {}
    for r in res:
        per_dev.setdefault(r["dev"], []).append(r["decode_wall_s"])
    dec = max(sum(v) for v in per_dev.values()) if (a.long_lived or a.serve) else max(r["decode_wall_s"] for r in res)
    if a.serve and len(set(devs)) < len(devs):
        # (round 11) several persistent workers per GPU, one segment each, running concurrently: a device's decode wall
        # is the span from its first segment's decode start to its last one's end (absolute times)
        sp = {}
        for r in res:
            t0_, t1_ = r["run_t_abs"]
            lo, hi = sp.get(r["dev"], (t0_, t1_))
            sp[r["dev"]] = (min(lo, t0_), max(hi, t1_))
        dec = max(hi - lo for lo, hi in sp.values())
    out = dict(kind=a.kind, bounds=bounds, boot=boot, devs=devs, evaluator=a.ev, long_lived=a.long_lived, served=bool(a.serve),
               accepted=ok,
               segments=res, seams=seams, frame_reports=verdict,
               frames_equal=sum(1 for f in frames if f.get("equal")), frames=len(frames),
               tokens=sum(r["tokens"] for r in res),
               wall_all_s=round(wall, 1), max_decode_wall_s=round(dec, 1),
               verified_fps_decode=round(len(frames) / max(dec, 1e-9), 5), verified_fps_wall=round(len(frames) / max(wall, 1e-9), 5),   # (a run of no segment: `start`)
               **_abs_times(res, segs, len(frames)),
               total_s=round(time.time() - t_all, 1))
    (a.out / "result.json").write_text(json.dumps(out, indent=1))
    say(dict(event="end", **{k: v for k, v in out.items() if k != "segments"}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
