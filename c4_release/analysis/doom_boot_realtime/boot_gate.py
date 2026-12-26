"""(wave 16) gate of the unseeded boot through evaluator v14 and the persistent worker machinery
(`e1m1_faithful gpu --ckpt boot --prefix-cache`, `fast_segments --bounds boot,...`).   *[draft -- AI-written, pending review]*

Default mode: ONE served worker (kept drafter, NS15_LIVE_DRAFT=1) runs two jobs of `--bounds boot,0,2` back to back: a boot
segment with no seed (step 0 of the image to the seed step S0 of the frame-0 segment; every token compared by the network), then
frames 1-2 seeded at the frame-0 reference checkpoint.  Every job must be accepted: the boot segment exact with 35 * S0 tokens
verified and no seed (memory_frames 0), frame 0 == the reference, the seam at S0 equal (the network-derived state after the boot
== the state the frame-0 segment was seeded with), frames 1-2 == the reference; the two jobs' boot stream hashes equal (and equal
to --rec if given); the second job's boot comes from the worker's device copy of the prefix and the drafter reset back to step
0; no psm_* block outlives the worker.

--controls: negative controls, each must be REFUSED:
  draft-early / draft-late   one bit of one drafted boot token flipped (NS_TAMPER_DRAFT; step 1,000,000 and S0 - 5,000): the
                             run must fail with first_bad.index == the tampered token
  read / read-big            the drafter answers its N-th READ of the level load wrongly (one WAD byte; NS13_CTL=tamper_read=N;
                             N = 200, and the first READ of 16,385 bytes or more, which rides inside a chunk only with the
                             raised merge threshold): the run must fail
  seam                       the frame-0 segment seeded with one wrong memory word (--tamper-seam 1): the seam after the boot
                             must be unequal and the run not accepted
usage: boot_gate.py [--dev cuda:1] [--controls] [--rec HASH8] [--out X.jsonl]
prints PROOF_RESULT: PROVEN|REFUTED|INCONCLUSIVE ..."""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
ap = argparse.ArgumentParser()
ap.add_argument("--dev", default="cuda:1")
ap.add_argument("--controls", action="store_true")
ap.add_argument("--only", default="", help="controls: a comma list of draft-early,draft-late,read,seam")
ap.add_argument("--rec", default="", help="the recorded boot-segment stream hash (first 8 hex digits)")
ap.add_argument("--out", default=None)
ap.add_argument("--cpus", default="0-7,32-39", help="the worker's core set (taskset); '' = unpinned")
ap.add_argument("--hash-cpus", default="16-23")
ap.add_argument("--draft-cpus", default="48-55")
ap.add_argument("--job-timeout", type=float, default=900.0)
ap.add_argument("--frames", type=int, default=2, help="frames after frame 0 in the seeded segment")
ap.add_argument("--read-n", type=int, default=200)
ap.add_argument("--max-merge", default="65536", help="NS16_MAX_MERGE of every run here ('' = the verifier's default 4,096)")
a = ap.parse_args()
S = os.environ.get("S", "/dev/shm/w16boot")
IMG = os.environ.get("IMG_E", str(ROOT / "analysis/doom_steps_opt/images/r2_e_o2.c4img"))      # e8d9b910
WANT = str(ROOT / "analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json")
PX, RC = f"{S}/prefix_e_fp32.pkl", f"{S}/refck_e_walk7"
if not all(Path(p).exists() for p in (PX, f"{RC}/frame00_read.pkl")):
    print(f"PROOF_RESULT: INCONCLUSIVE inputs missing under {S} (prefix_e_fp32.pkl, refck_e_walk7/frame00_read.pkl)")
    raise SystemExit(1)
work = Path(S) / f"boot_gate_{os.getpid()}"
work.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "doom_netspeed" / "r14tw"))
from psm_own import OwnBlocks                    # noqa: E402
# (wave 16 integration) only the blocks this gate's own processes map are its blocks (another session's psm_* file made
# during the run was counted, and removed if nothing mapped it)
own = OwnBlocks()
env = dict(os.environ, NS15_LIVE_DRAFT="1", NS_DRAFT_PROC="1", NS_FAST_SEED="1", NS_HASH_THREADS="8", NS_LOOP="4",
           NS_FD_WORKERS="4", NS_DRAFT_NATIVE="1", NS_HOST_NATIVE="1", NS11_REC="1", NS14_HASH_ASYNC="1", NS_FD_SPARE_NEXT="1",
           NS_PREFIX_MEMO="1", NS_NO_FINAL_CKPT="1", NS14_DRAFT_CPUS=a.draft_cpus, NS14_HASH_CPUS=a.hash_cpus,
           OMP_NUM_THREADS="4", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
if a.max_merge:
    env["NS16_MAX_MERGE"] = a.max_merge
else:
    env.pop("NS16_MAX_MERGE", None)
common = ["--img", IMG, "--expect", "", "--compact", "--wordhex"]
pin = ["taskset", "-c", a.cpus] if a.cpus else []
out = open(a.out, "w") if a.out else None


def say(m):
    m.setdefault("t", time.strftime("%H:%M:%S"))
    line = json.dumps(m)
    print(line, flush=True)
    if out:
        out.write(line + "\n")
        out.flush()


sys.path.insert(0, str(ROOT))
from c4_min.minparam_frames.fast_segments import seed_step  # noqa: E402

S0 = seed_step(f"{RC}/frame00_read.pkl", IMG, None, True, "walk_7", "word")
say(dict(event="seed_step", S0=S0, boot_tokens=35 * S0, max_merge=a.max_merge or 4096))


def big_read():
    """the ordinal (as the drafter counts: tool answers longer than 4 bytes) of the boot's first answer of >= 16,385 bytes, from
    the native reference"""
    import numpy as np
    from c4_min.minparam_frames import e1m1_faithful as EF
    from c4_min.minparam_frames.frref import FastRef
    prog = EF.load_program(IMG, None, True)
    tool = EF.make_tool("walk_7", "word")
    fr = FastRef(prog, tool)
    buf = np.empty(35 * (1 << 20) + 1, np.uint16)
    n = 0
    while len(tool.frames) < 1:
        _, evs, _ = fr.run(1 << 20, buf)
        for _, add in evs:
            if add is not None and len(add) > 4:
                n += 1
                if len(add) >= 16385:
                    return n, len(add)
    return None, None


verdict, summary = None, ""


def segments(d, bounds, extra=(), serve=None, e=None):
    cmd = [PY, "-m", "c4_min.minparam_frames.fast_segments", "--kind", "fp32", "--bounds", bounds, "--devs", a.dev,
           "--job-timeout", str(a.job_timeout), "--ev", "v14", "--chunk", "16800000", "--keys", "walk_7", "--want", WANT,
           "--refck", RC, "--prefix-cache", PX, "--out", str(d)] + (["--serve", str(serve)] if serve else []) + list(extra) + common
    r = subprocess.run(cmd, cwd=ROOT, env=e or env, capture_output=True, text=True)
    try:
        return json.loads((d / "result.json").read_text()), r
    except Exception:                                      # noqa: BLE001
        say(dict(event="no_result", dir=str(d), tail=(r.stdout + r.stderr)[-1500:]))
        return None, r


def one_shot(name, e_extra, stop=True):
    """an unseeded boot in its own process (no served worker), to the seed step"""
    d = work / name
    e = dict(env, **e_extra)
    e.pop("NS15_LIVE_DRAFT", None)
    e.pop("NS_FD_SPARE_NEXT", None)
    cmd = pin + [PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "gpu", "--kind", "fp32", "--dev", a.dev, "--ckpt", "boot",
                 "--ev", "v14", "--pipe", "--need-gib", "3", "--chunk", "16800000", "--keys", "walk_7", "--want", WANT,
                 "--prefix-cache", PX, "--out", str(d), "--stop-step", str(S0)] + common
    r = subprocess.run(cmd, cwd=ROOT, env=e, capture_output=True, text=True)
    try:
        return json.loads((d / "result.json").read_text())
    except Exception:                                      # noqa: BLE001
        say(dict(event="no_result", name=name, rc=r.returncode, tail=(r.stdout + r.stderr)[-1500:]))
        return None


try:
    if a.controls:
        only = [x for x in a.only.split(",") if x] or ["draft-early", "draft-late", "read", "read-big", "seam"]
        caught = {}
        for name, step in (("draft-early", 1_000_000), ("draft-late", S0 - 5_000)):
            if name not in only:
                continue
            k = 35 * step + 1                      # byte 0 of that step's PC field
            r = one_shot(name, {"NS_TAMPER_DRAFT": str(k)})
            fb = None if r is None else r.get("first_bad")
            caught[name] = bool(r is not None and r.get("exact") is False and fb and fb.get("index") == k)
            say(dict(event="control", name=name, token=k, exact=None if r is None else r.get("exact"), first_bad=fb,
                     caught=caught[name]))
        if "read" in only:
            r = one_shot("read", {"NS13_CTL": f"tamper_read={a.read_n}"})
            fb = None if r is None else r.get("first_bad")
            caught["read"] = bool(r is not None and r.get("exact") is False and fb)
            say(dict(event="control", name="read", read_n=a.read_n, exact=None if r is None else r.get("exact"), first_bad=fb,
                     tokens=None if r is None else r.get("tokens"), caught=caught["read"]))
        if "read-big" in only:
            nb, lb = big_read()
            r = one_shot("read_big", {"NS13_CTL": f"tamper_read={nb}"}) if nb else None
            fb = None if r is None else r.get("first_bad")
            caught["read-big"] = bool(r is not None and r.get("exact") is False and fb)
            say(dict(event="control", name="read-big", read_n=nb, answer_bytes=lb, exact=None if r is None else r.get("exact"),
                     first_bad=fb, tokens=None if r is None else r.get("tokens"), caught=caught["read-big"]))
        if "seam" in only:
            e = dict(env)
            e.pop("NS15_LIVE_DRAFT", None)
            e.pop("NS_FD_SPARE_NEXT", None)
            res, _ = segments(work / "seam", f"boot,0,{a.frames}", extra=["--tamper-seam", "1"], e=e)
            sm = None if res is None else res["seams"]
            caught["seam"] = bool(res is not None and res.get("accepted") is False and sm and sm[0]["equal"] is False
                                  and "words_sha256" in (sm[0].get("differing") or []) and res["segments"][0]["exact"])
            say(dict(event="control", name="seam", accepted=None if res is None else res.get("accepted"), seams=sm,
                     boot_exact=None if res is None else res["segments"][0]["exact"], caught=caught["seam"]))
        verdict = "PROVEN" if caught and all(caught.values()) else "REFUTED"
        summary = "negative controls of the unseeded boot: " + ", ".join(f"{k} {'caught' if v else 'NOT CAUGHT'}" for k, v in caught.items())
    else:
        jd = work / "jobs"
        jd.mkdir()
        p = subprocess.Popen(pin + [PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "gpu-serve", "--kind", "fp32", "--dev", a.dev,
                                    "--ev", "v14", "--jobs", str(jd), "--out", str(work / "x"), "--keys", "walk_7", "--want", WANT,
                                    "--prefix-cache", PX] + common, cwd=ROOT, env=env,
                             stdout=open(work / "serve.out", "w"), stderr=subprocess.STDOUT)
        try:
            t0 = time.time()
            while not (jd / "ready.json").exists() and p.poll() is None:
                time.sleep(0.5)
            if p.poll() is not None:
                say(dict(event="worker_died", rc=p.returncode, tail=open(work / "serve.out").read()[-1500:]))
                raise SystemExit(1)
            say(dict(event="ready", s=round(time.time() - t0, 1)))
            results, boots = [], []
            for job in (1, 2):
                res, _ = segments(work / f"job{job}", f"boot,0,{a.frames}", serve=jd)
                results.append(res)
                b = None
                if res is not None and (work / f"job{job}" / "seg0" / "result.json").exists():
                    b = json.loads((work / f"job{job}" / "seg0" / "result.json").read_text())
                boots.append(b)
                say(dict(event="job", job=job, accepted=None if res is None else res.get("accepted"),
                         frames_equal=None if res is None else res.get("frames_equal"),
                         hashes=None if res is None else [(s["stream_sha256"] or "")[:8] for s in res["segments"]],
                         seams=None if res is None else [(s["step"], s["equal"]) for s in res["seams"]],
                         boot=None if b is None else dict(tokens=b["tokens"], exact=b["exact"], start_step=b["start_step"],
                                                          seed=dict(memory_frames=b["seed"]["memory_frames"],
                                                                    seed_tokens=b["seed"]["seed_tokens"],
                                                                    boot_fast=b["seed"].get("boot_fast")),
                                                          wall_s=b["wall_s"], frames=[(f["k"], f.get("equal")) for f in b["frames_verified"]],
                                                          phase_s=b.get("phase_s"))))
            ok = all(r is not None and r.get("accepted") and r.get("frames_equal") == a.frames + 1
                     and all(s["equal"] for s in r["seams"]) and r["seams"] and r["seams"][0]["step"] == S0 for r in results)
            ok_boot = all(b is not None and b["exact"] and b["tokens"] == 35 * S0 and b["start_step"] == 0
                          and b["seed"]["memory_frames"] == 0 and b["seed"]["seed_tokens"] == 0 and b["seed"].get("boot_fast")
                          and [(f["k"], f.get("equal")) for f in b["frames_verified"]] == [(0, True)] for b in boots)
            hs = [None if b is None else b["stream_sha256"] for b in boots]
            ok_hash = hs[0] is not None and hs[0] == hs[1] and (not a.rec or hs[0].startswith(a.rec))
            verdict = "PROVEN" if (ok and ok_boot and ok_hash) else "REFUTED"
            summary = (f"unseeded boot through v14 and one served worker, twice: jobs accepted {ok}, boot segments exact with "
                       f"{35 * S0:,} tokens and no seed {ok_boot}, boot stream hash {(hs[0] or '')[:8]} equal in both jobs"
                       f"{' and == recorded ' + a.rec if a.rec else ''} {ok_hash}")
        finally:
            (jd / "stop").touch()
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
finally:
    time.sleep(1.0)
    own.stop()
    leaked = own.left()                              # this gate's blocks that outlived its workers
    unmapped = own.remove_unmapped()
    say(dict(event="cleanup", own_blocks_seen=len(own.names), new_blocks=len(leaked), unmapped_removed=len(unmapped)))
    if verdict == "PROVEN" and unmapped:
        verdict, summary = "REFUTED", summary + "; a drafter block outlived its process"
    if os.environ.get("BG_KEEP") != "1":
        shutil.rmtree(work, ignore_errors=True)
    if out:
        out.close()
    print(f"PROOF_RESULT: {verdict or 'INCONCLUSIVE'} {summary} ({a.dev})", flush=True)
raise SystemExit(0 if verdict == "PROVEN" else 1)
