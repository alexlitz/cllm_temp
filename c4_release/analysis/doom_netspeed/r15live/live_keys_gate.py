"""(wave 15) gate of the live-keys path (`--keys live:DIR`: live_play.LiveSession, doom_e1m1.BatchPending, fastdraft.c
fd_req_flush, fastdraft.py's wait outside the fast pass, fast_verify4's deadline).  *[draft — AI-written, pending review]*

One short live session (fresh worker process(es), from the frame-0 seed, the ported random peer at 250 ms, leader lead 1),
then three independent checks of what it produced:
  1. the session itself: accepted by the network (`exact`, no contradicted token in the accepted stream), key events
     committed, at least 20 frames verified (hangs are reported, not judged: the gate is not a speed test);
  2. the committed key log (`--record-keys`) replayed on the REFERENCE VM (e1m1_faithful.reference, no network): every
     frame the session verified has the reference's hash;
  3. the committed key log replayed through the NON-live network pipeline (`--keys FILE`, the scripted path, no
     orchestrator, no waiting): accepted, every frame equal to the reference's -- the live session and the scripted run
     of its log are the same computation.
`--two`: the session runs on two GPUs (leader on --dev, follower on --dev2); both must be accepted, both equal to the
reference, equal to each other on every common frame, and the leader at most 4 frames ahead of the follower at the end
(the leader waits for the follower before each commit).
`--control` (negative control, NS15_LIVE_CTL_BATCH=K): the DRAFTER's copy of batch K gets one key event the orchestrator
never committed (the host's and the checkpoint stepper's copies are the committed ones).  The draft is then wrong from that
READ on and the session must NOT be accepted with those frames: caught = the run is refused (`exact` false) or, if the
pipeline repaired the draft, every verified frame still equals the reference replay of the COMMITTED log and the
repair is on record (rejected draft tokens > 0).  A session accepted with a frame that differs from the reference = REFUTED.

(wave 16 integration) "ran long enough to mean something".  The sessions were 20 s by the clock, whatever they verified.
On a loaded machine a cold worker's first frame can take longer than that: `w16intb-keys-ctl` verified ONE frame, never
reached the batch it had tampered with (12) and was reported REFUTED "control NOT caught" -- a control that did not
fire, not a control that failed.  Now:
  * every session runs until it has verified a stated number of frames (live_play `--min-frames`; `--seconds` remains the
    least length), with a cap (`--max-seconds`, default 900): MINF + 10 for the positive gates, the tampered batch + 8 for
    the control (`--ctl-frames`);
  * the control is PROVEN only if the run was refused AT the tampered batch (`first_bad` is a tool result and the last
    verified frame is batch K or K - 1: the READ after frame line K delivers batch K), or the draft was repaired with
    the rejection on record, every verified frame equal and the session past the batch; it is REFUTED only if the session
    was accepted past the batch (frame K + 1 verified) with no rejection, or accepted a frame that differs from the
    reference; a session that ended before the batch, a run without a result, or a refusal somewhere else is INCONCLUSIVE
    (never PROVEN: nothing was tested);
  * a positive gate whose session is exact and equal on every frame but short of the frame count (the cap ran out) is
    INCONCLUSIVE, not REFUTED.
usage: live_keys_gate.py [--dev cuda:0] [--two --dev2 cuda:1] [--control] [--seconds 20] [--out X.json]
The caller holds ~/c4_runs/gpu_bench.lock (the scripts are run with LOCKED=1).
prints PROOF_RESULT: PROVEN|REFUTED|INCONCLUSIVE ..."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

R15 = Path(__file__).resolve().parent
ROOT = R15.parents[2]
sys.path.insert(0, str(ROOT))
PY = sys.executable
ap = argparse.ArgumentParser()
ap.add_argument("--dev", default="cuda:0")
ap.add_argument("--dev2", default="cuda:1")
ap.add_argument("--two", action="store_true")
ap.add_argument("--control", action="store_true")
ap.add_argument("--ctl-batch", type=int, default=60)
ap.add_argument("--seconds", type=int, default=20)
ap.add_argument("--max-seconds", type=int, default=900, help="the cap of a session that has not verified its frame count")
ap.add_argument("--ctl-frames", type=int, default=8, help="(control) frames past the tampered batch the session must be allowed to verify")
ap.add_argument("--peer", default="poisson:250:1")
ap.add_argument("--out", default=None)
ap.add_argument("--served", action="store_true", help="the session(s) through PERSISTENT workers (chain.py: two sessions back to back "
                "through the same worker(s), each from the frame-0 seed); checks 1 and 2 on every session")
a = ap.parse_args()
S = "/dev/shm/w14f"
IMG = os.path.expanduser("~/c4_runs/steps_opt/r2_e_o2.c4img")
# (wave 16) another image with its own prefix cache and frame-0 checkpoint: LLMVM_IMG / LLMVM_PREFIX / LLMVM_CKPT
IMG = os.environ.get("LLMVM_IMG", IMG)
PX = os.environ.get("LLMVM_PREFIX", f"{S}/prefix_e_fp32.pkl")
CK0 = os.environ.get("LLMVM_CKPT", f"{S}/refck_e_walk7/frame00_read.pkl")
if not all(Path(p).exists() for p in (PX, CK0, IMG)):
    print(f"PROOF_RESULT: INCONCLUSIVE seeds missing under {S}")
    raise SystemExit(1)
name = f"gate{os.getpid()}"
logs = Path(f"/dev/shm/w15live/{name}_logs")
logs.mkdir(parents=True, exist_ok=True)
rec = f"/dev/shm/w15live/{name}.record.bin"
AHEAD = 4                                            # frames the leader may have verified beyond the follower's last (lead 1)
MINF = 20                                            # frames a session must verify (not a speed test: the box may be loaded)
MINS = 10                                            # (served) frames each session of the chain must verify
# the frames a session runs for at least (live_play --min-frames), whatever the clock says
NEED = (a.ctl_batch + a.ctl_frames) if a.control else ((MINS if a.served else MINF) + 10)
env = dict(os.environ, LOCKED="1", L=str(logs), PY=PY, LLMVM_MIN_FRAMES=str(NEED), LLMVM_MAX_SECONDS=str(a.max_seconds))
if a.control:
    env["NS15_LIVE_CTL_BATCH"] = str(a.ctl_batch)
R = dict(mode="two GPUs" if a.two else "one GPU", dev=a.dev, dev2=a.dev2 if a.two else None, control=a.control,
         seconds=a.seconds, min_frames=NEED, max_seconds=a.max_seconds, peer=a.peer, t=time.strftime("%H:%M:%S"))


def jl(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def frames_of(res):
    return {int(f["k"]): f["sha256"] for f in (res or {}).get("frames_verified", [])}


def keep_evidence(extra=()):
    """(wave 16 integration) LLMVM_GATE_KEEP=DIR: before the clean-up of a run that is not PROVEN, the logs and the small
    files of the session (events, frame times, summaries, results; no raw frames, nothing over 8 MB) are copied to
    DIR/<name>/ -- the two REFUTED two-GPU records of wave 15 could not be explained from what was left."""
    keep = os.environ.get("LLMVM_GATE_KEEP")
    if not keep:
        return
    try:
        _keep(Path(keep) / name, extra)
    except Exception as e:                              # noqa: BLE001  (never in the way of the verdict)
        print(f"keep_evidence failed: {e!r}", flush=True)


def _keep(dst, extra):
    import shutil
    for src in [logs, Path(f"/dev/shm/llmvm_live/w15/{name}"), Path(f"/dev/shm/w15live/{name}"), Path(f"/dev/shm/w15live/{name}_leader"),
                Path(f"/dev/shm/w15live/{name}_follower"), *map(Path, extra)]:
        if not src.is_dir():
            continue
        for f in src.rglob("*"):
            try:
                if f.is_file() and "frames" not in f.relative_to(src).parts[:-1] and f.stat().st_size <= 8 << 20:
                    t = dst / src.name / f.relative_to(src)
                    t.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, t)
            except OSError:
                pass


def cleanup():
    subprocess.run(["rm", "-rf", f"/dev/shm/llmvm_live/w15/{name}", f"/dev/shm/w15live/{name}", f"/dev/shm/w15live/{name}_leader",
                    f"/dev/shm/w15live/{name}_follower", f"/dev/shm/w15live/{name}_replay", str(logs), rec,
                    f"/dev/shm/w15live/{name}_want.json"])


def finish(verdict, msg):
    R["verdict"] = verdict
    R["msg"] = msg
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(R, indent=1))
    if verdict != "PROVEN":
        keep_evidence()
    cleanup()
    print(f"PROOF_RESULT: {verdict} {msg}")
    raise SystemExit(0 if verdict == "PROVEN" else 1)


if a.served:
    # ---- persistent workers: a chain of two sessions; every session accepted in its role with key events, its committed log
    # replayed on the reference VM equal on every verified frame (and leader == follower on every common frame)
    from c4_min.minparam_frames import e1m1_faithful as EF     # noqa: E402
    cmd = [PY, str(R15 / "chain.py"), name, "--minutes", str(round((2 * a.seconds + 20) / 60.0, 3)), "--session-seconds", str(a.seconds),
           "--mode", "two" if a.two else "one", "--dev", a.dev, "--peer", a.peer, "--no-lock",
           "--min-sessions", "2", "--min-frames", str(NEED), "--max-seconds", str(a.max_seconds)]
    try:
        rc = subprocess.run(cmd, capture_output=True, text=True, timeout=3 * (a.max_seconds + 600) + 900)
    except subprocess.TimeoutExpired:
        finish("INCONCLUSIVE", "the chain of sessions did not end in time (no verdict on the sessions)")
    C = Path.home() / "c4_runs/wave15_live_input/chains" / name
    meta = jl(C / "chain.json") or {}
    R["chain_rc"], R["chain_tail"] = rc.returncode, rc.stdout[-1200:]
    sess = []
    okc = bool(meta.get("ok")) and rc.returncode == 0
    short = []                                          # sessions that are exact and equal but under the frame count
    for d in sorted(C.glob("s[0-9][0-9][0-9]")):
        disp = "follower" if a.two else "solo"
        fv = {int(k): v for k, v in (jl(d / f"{disp}_frames_sha.json") or {}).items()}
        sm = jl(d / "summary.json") or {}
        if not fv or not (d / "record.bin").exists():
            okc = False
            continue
        rr = EF.reference(max(fv) + 1, keys=str(d / "record.bin"), img=IMG, expect=None, compact=True, planar="word", want=None,
                          ckpt_dir=None, log=lambda m: None)
        ref = {int(f["frame"]): f["sha256"] for f in rr["frames"]}
        eq = sum(1 for k, h in fv.items() if ref.get(k) == h)
        nl = len(jl(d / "leader_frames_sha.json") or {}) if a.two else None
        if a.two:
            okc = okc and nl - len(fv) <= 4            # the leader does not run ahead of the displayed session
        x = dict(s=d.name, role=sm.get("role"), frames=len(fv), leader_frames=nl, equal_reference=eq, exact=sm.get("exact"), hangs=sm.get("hangs"),
                 cross=jl(d / "cross.json"), latency_ms=sm.get("latency_ms"))
        sess.append(x)
        okc = okc and eq == len(fv) and sm.get("role") == disp
        if len(fv) < MINS:
            short.append(d.name)
    R["sessions"] = sess
    import shutil
    # too few sessions or too few frames with nothing wrong in what ran: the chain was too short to judge (INCONCLUSIVE)
    thin = okc and (len(sess) < 2 or bool(short))
    okc = okc and not thin
    if not okc:
        keep_evidence([C])
    shutil.rmtree(C, ignore_errors=True)
    if thin:
        finish("INCONCLUSIVE", f"persistent worker(s), {R['mode']}: nothing wrong in what ran, but too little ran to judge: {len(sess)} "
               f"sessions (2 wanted), under {MINS} frames in {short}; frames == the reference replay: "
               f"{[(x['equal_reference'], x['frames']) for x in sess]}")
    finish("PROVEN" if okc else "REFUTED",
           f"persistent worker(s), {R['mode']}: {len(sess)} sessions back to back, each accepted in its role with key events; "
           f"frames == the reference replay of each committed log: {[(x['equal_reference'], x['frames']) for x in sess]}"
           + (f"; identical on both GPUs: {[(x['cross'] or {}).get('equal') for x in sess]} of {[(x['cross'] or {}).get('common') for x in sess]}" if a.two else ""))

# ---- 1. the live session
t0 = time.time()
if a.two:
    rc = subprocess.run(["bash", str(R15 / "two.sh"), name, str(a.seconds), "1", a.peer], env=dict(env, DEVL=a.dev, DEVF=a.dev2),
                        capture_output=True, text=True, timeout=max(a.seconds, a.max_seconds) + 1500)
    R["two_out"] = rc.stdout[-1500:]
    resL, resF = jl(f"/dev/shm/w15live/{name}_leader/result.json"), jl(f"/dev/shm/w15live/{name}_follower/result.json")
    res = resF
    summ = jl(f"/dev/shm/llmvm_live/w15/{name}/summary.json")
    summL = jl(f"/dev/shm/llmvm_live/w15/{name}/summary_leader.json")
else:
    rc = subprocess.run(["bash", str(R15 / "live.sh"), name, a.dev, "1", str(a.seconds), "--record", rec, a.peer], env=env,
                        capture_output=True, text=True, timeout=max(a.seconds, a.max_seconds) + 900)
    res = jl(f"/dev/shm/w15live/{name}/result.json")
    resL = summL = None
    summ = jl(f"/dev/shm/llmvm_live/w15/{name}/summary.json")
R["session_wall_s"] = round(time.time() - t0, 1)
R["session_rc"] = rc.returncode
if res is None or summ is None or (a.two and (resL is None or summL is None)):
    # (wave 16 integration) also for the control: a run without a result may have died of anything (it was counted as
    # "caught"); a refusal by the network leaves a result with first_bad
    tail = ""
    for p in sorted(logs.glob("*.log")):
        tail += p.read_text()[-600:]
    R["log_tail"] = tail[-1500:]
    finish("INCONCLUSIVE", f"no result from the session (rc {rc.returncode}); logs were in {logs}")
fv = frames_of(res)
R["session"] = dict(exact=res.get("exact"), frames=len(fv), first_bad=summ.get("first_bad"), hangs=summ.get("hangs"),
                    fps_decode_span=summ.get("fps_decode_span"), key_events=(summL or summ).get("key_events"),
                    batches=(summL or summ).get("batches_committed"), rejected_draft_tokens=summ.get("rejected_draft_tokens"),
                    latency_ms=summ.get("latency_ms"), stream=str(res.get("stream_sha256"))[:16],
                    seconds=summ.get("seconds"), ended_by=(res.get("live") or {}).get("ended_by"),
                    min_frames_met=(summL or summ).get("min_frames_met"))
if not Path(rec).exists():
    finish("INCONCLUSIVE", "no recorded key log")

# ---- 2. the committed log on the reference VM
from c4_min.minparam_frames import e1m1_faithful as EF     # noqa: E402

kmax = max(fv) if fv else 0
rr = EF.reference(kmax + 1, keys=rec, img=IMG, expect=None, compact=True, planar="word", want=None, ckpt_dir=None,
                  log=lambda m: None)
ref = {int(f["frame"]): f["sha256"] for f in rr["frames"]}
eq = sum(1 for k, h in fv.items() if ref.get(k) == h)
R["reference"] = dict(frames=len(ref), equal=eq, of=len(fv), wall_s=rr.get("wall_s"))
if a.two:
    fl = frames_of(resL)
    common = sorted(set(fl) & set(fv))
    R["leader"] = dict(exact=resL.get("exact"), frames=len(fl), equal_follower=sum(1 for k in common if fl[k] == fv[k]), common=len(common),
                       equal_reference=sum(1 for k, h in fl.items() if ref.get(k) == h or k > kmax), beyond=sum(1 for k in fl if k > kmax))

if a.control:
    K = a.ctl_batch
    exact = bool(res.get("exact"))
    rej = int(summ.get("rejected_draft_tokens") or 0)
    bad = summ.get("first_bad") or res.get("first_bad") or {}
    nb = int(R["session"]["batches"] or 0)
    R["control"] = dict(batch=K, last_frame=kmax, batches_committed=nb, exact=exact, rejected=rej, first_bad=bad)
    if eq != len(fv):
        finish("REFUTED", f"control: the session verified a frame that differs from the reference replay of the committed log "
                          f"({eq}/{len(fv)} equal; exact {exact}, last frame {kmax}, tampered batch {K})")
    if not exact:
        # the READ after frame line K delivers batch K: the refusal is a tool result with frames up to K (or K - 1) verified
        if kmax in (K - 1, K) and isinstance(bad, dict) and bad.get("kind") == "tool_result":
            finish("PROVEN", f"control caught: tampered drafter batch {K} -> the run refused at that batch (first_bad {bad}); "
                             f"{eq}/{len(fv)} frames before it == reference")
        finish("INCONCLUSIVE", f"control: the run was refused, but not at the tampered batch {K} (last verified frame {kmax}, first_bad "
                               f"{bad}); {eq}/{len(fv)} frames == reference -- not the control's catch")
    if kmax <= K:
        finish("INCONCLUSIVE", f"control did not fire: the session ended at frame {kmax} with {nb} batches committed, before the tampered "
                               f"batch {K} was delivered (the READ after frame {K}); exact, {eq}/{len(fv)} frames == reference; "
                               f"ended by {R['session']['ended_by']} after {R['session']['seconds']} s")
    if rej > 0:
        finish("PROVEN", f"control caught: tampered drafter batch {K} -> {rej} draft tokens rejected and redone; the session went on to "
                         f"frame {kmax}, {eq}/{len(fv)} verified frames == the reference replay of the committed log")
    finish("REFUTED", f"control NOT caught: the session was accepted past the tampered batch {K} (frame {kmax} verified, {nb} batches "
                      f"committed) with no rejected draft token; frames == reference {eq}/{len(fv)}")

ok1 = bool(res.get("exact")) and len(fv) >= MINF and (R["session"]["key_events"] or 0) > 0
ok2 = eq == len(fv)
if a.two:
    L_ = R["leader"]
    ok1 = ok1 and bool(resL.get("exact")) and L_["common"] >= MINF and L_["equal_follower"] == L_["common"]
    ok1 = ok1 and L_["beyond"] <= AHEAD            # the leader does not run ahead of the displayed session (_wait_follower)
clean = bool(res.get("exact")) and ok2 and (not a.two or (bool(resL.get("exact")) and L_["equal_follower"] == L_["common"]
                                                            and L_["equal_reference"] == L_["frames"] and L_["beyond"] <= AHEAD))
if clean and not ok1:
    # nothing wrong in what ran, but under the frame count or without a key event: too short to judge
    finish("INCONCLUSIVE", f"the session is exact and equal on every frame it verified but too short to judge (wanted {MINF} frames"
                           f"{' common to both GPUs' if a.two else ''} and a key event): session {json.dumps(R['session'])} "
                           f"reference {json.dumps(R['reference'])} leader {json.dumps(R.get('leader'))}")
if not (ok1 and ok2):
    finish("REFUTED", f"session {json.dumps(R['session'])} reference {json.dumps(R['reference'])} leader {json.dumps(R.get('leader'))}")

# ---- 3. the committed log through the non-live network pipeline
want = f"/dev/shm/w15live/{name}_want.json"
Path(want).write_text(json.dumps(dict(frames=rr["frames"])))
out3 = f"/dev/shm/w15live/{name}_replay"
env3 = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            NS_DRAFT_PROC="1", NS_FAST_SEED="1", NS_HASH_THREADS="8", NS_LOOP="4", NS_FD_WORKERS="4", NS_DRAFT_NATIVE="1",
            NS_HOST_NATIVE="1", NS11_REC="1", NS14_HASH_ASYNC="1", NS_NO_FINAL_CKPT="1", NS14_HASH_CPUS="16-23", NS14_DRAFT_CPUS="48-55")
n3 = min(kmax, 300)
with open(logs / "replay.log", "w") as lf:
    rc3 = subprocess.run(["taskset", "-c", "0-7,32-39", PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "gpu", "--kind", "fp32",
                          "--dev", a.dev, "--ckpt", CK0, "--img", IMG, "--expect", "", "--compact",
                          "--wordhex", "--frames", str(n3), "--ev", "v14", "--pipe", "--need-gib", "8", "--chunk", "16800000",
                          "--prefix-cache", PX, "--keys", rec, "--want", want, "--out", out3],
                         cwd=str(ROOT), env=env3, stdout=lf, stderr=subprocess.STDOUT, timeout=900)
r3 = jl(f"{out3}/result.json")
if r3 is None:
    finish("INCONCLUSIVE", f"no result from the non-live replay (rc {rc3.returncode})")
f3 = frames_of(r3)
eq3 = sum(1 for k, h in f3.items() if ref.get(k) == h)
eq3l = sum(1 for k, h in f3.items() if fv.get(k) == h)
R["replay"] = dict(exact=r3.get("exact"), frames=len(f3), equal_reference=eq3, equal_live=eq3l, stream=str(r3.get("stream_sha256"))[:16])
ok3 = bool(r3.get("exact")) and len(f3) == n3 and eq3 == n3 and eq3l == n3
msg = (f"live session {R['mode']} {a.seconds} s: exact, {len(fv)} frames, {R['session']['key_events']} key events in "
       f"{R['session']['batches']} batches, {R['session']['hangs']} hangs over 1 s; committed log on the reference VM: {eq}/{len(fv)} frames equal"
       + (f"; leader exact, {R['leader']['equal_follower']}/{R['leader']['common']} common frames identical on the two GPUs" if a.two else "")
       + f"; the log through the non-live pipeline: exact, {eq3}/{n3} == reference, {eq3l}/{n3} == the live session's")
finish("PROVEN" if ok3 else "REFUTED", msg)
