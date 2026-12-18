#!/usr/bin/env python3
"""Closed-loop interactivity gate: doom_gpu --input-peer with live peers (peers/doom_peer.py).
*[draft -- AI-written, pending review]*
For every case: play N frames with the peer in the loop (rule C1', port verifier), dump the
committed input log, replay it on refvm (c4draft + the host input rule), and require
  - no rejection, no hang (the run reaches N frames or its wall limit),
  - every presented (verified) frame == refvm on the committed log,
  - frames reached the peer in order (orderErrors == 0),
and report the peer-side latency (peer clock: key sent -> first verified frame after its batch)
next to the pipeline's internal figure (arrival at the pipeline -> that frame verified).
  python3 gates/peer_closed_loop.py OUTDIR CASES...   (CASES: random bot replay:FILE remote slow
                                                         bursty flaky; default: all but replay)
Env: DOOM_GPU, REFVM, LIBMIR, LIBGPU, IMG, FRAMES (1000), PY, EXTRA (extra doom_gpu args)."""
import json, os, socket, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.abspath(os.path.join(HERE, ".."))
W = os.path.abspath(os.path.join(D, "..", "browser_webgpu", "web"))
G = os.environ.get("DOOM_GPU", "/tmp/doom_mirror_target/release/doom_gpu")
REF = os.environ.get("REFVM", "/tmp/refvm_target/release/c4draft")
MIR = os.environ.get("LIBMIR", "/tmp/mirror_patch/m/libmir_e1m1.so")
LIB = os.environ.get("LIBGPU", "/tmp/doom_mirror_target/libgpu_verify.so")
IMG = os.environ.get("IMG", "/tmp/mirror_patch/doom_angle_patch.c4img")
PY = os.environ.get("PY", sys.executable)
N = int(os.environ.get("FRAMES", "1000"))
PEER = f"{PY} {D}/peers/doom_peer.py"
OUT = os.path.abspath(sys.argv[1])
os.makedirs(OUT, exist_ok=True)
base = [G, "--mode", "e1m1", "--img", IMG, "--lib", LIB, "--mirror", MIR, "--rule", "c1prime", "--block-aligned", "--K", "4096", "--S", "32",
        "--pin-draft", "29", "--gpus", os.environ.get("GPUS", "0,1"), "--verifier-cpus", "0-27", "--cpu-workers", os.environ.get("CPU_WORKERS", "24"),
        "--cpu-queue", "4", "--cpu-K", "262144", "--cpu-S", "1", "--batch-steps", "8388608", "--lead", "1", "--quiet"] + os.environ.get("EXTRA", "").split()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def case(name, n=N):
    """-> (doom_gpu extra args, peer argv to start separately or None)"""
    pj = f"{OUT}/{name.replace('/', '_').replace(':', '_')[:40]}_peer.json"
    if name == "random":
        return ["--input-peer", f"cmd:{PEER} --connect stdio --policy random:150:7 --out {pj}"], None
    if name.startswith("bot"):
        return ["--input-peer", f"cmd:{PEER} --connect stdio --policy {name} --out {pj}"], None
    if name.startswith("replay:"):
        return ["--input-peer", f"cmd:{PEER} --connect stdio --policy replay:{name[7:]} --out {pj}"], None
    port = free_port()
    pol = {"remote": ["--policy", "bot:2"], "remote-random": ["--policy", "random:150:9"], "slow": ["--policy", "random:150:3", "--slow-ms", "250"],
           "bursty": ["--policy", "random:400:5", "--burst", "24:700"], "flaky": ["--policy", "random:150:4", "--flaky", "6:1.5"]}[name]
    return ["--input-peer", f"tcp:127.0.0.1:{port}"], PEER.split() + ["--connect", f"tcp:127.0.0.1:{port}", "--out", pj] + pol


names = sys.argv[2:] or ["random", "bot", "remote", "slow", "bursty", "flaky"]
res, ok = [], True
for name in names:
    tag = name.replace("/", "_").replace(":", "_")[:40]
    extra, peer = case(name)
    js, kb, rf = f"{OUT}/{tag}.json", f"{OUT}/{tag}_keys.bin", f"{OUT}/{tag}_ref.json"
    t0 = time.time()
    p = subprocess.Popen(base + extra + ["--frames", str(N), "--max-wall-s", os.environ.get("MAX_WALL_S", "400"), "--dump-inputs", kb, "--json", js],
                         stdout=subprocess.DEVNULL, stderr=open(f"{OUT}/{tag}_err.txt", "w"))
    pp = subprocess.Popen(peer, stdout=subprocess.DEVNULL, stderr=open(f"{OUT}/{tag}_peer_err.txt", "w")) if peer else None
    if os.environ.get("MEMLOG"):
        # RSS + swap of the pipeline process every 5 s -> {tag}_mem.txt (time, rss kB, swap kB)
        import threading
        def sample(pid=p.pid, path=f"{OUT}/{tag}_mem.txt"):
            with open(path, "w") as f:
                while p.poll() is None:
                    try:
                        st = dict(l.split(":", 1) for l in open(f"/proc/{pid}/status"))
                        f.write(f"{time.time():.0f} {st['VmRSS'].split()[0]} {st['VmSwap'].split()[0]}\n"); f.flush()
                    except Exception:
                        pass
                    time.sleep(5)
        threading.Thread(target=sample, daemon=True).start()
    try:
        p.wait(timeout=float(os.environ.get("MAX_WALL_S", "400")) + 240)
        hang = False
    except subprocess.TimeoutExpired:
        p.kill()
        hang = True
    if pp:
        try:
            pp.wait(timeout=180)
        except subprocess.TimeoutExpired:
            pp.kill()
    wall = time.time() - t0
    d = json.load(open(js)) if os.path.exists(js) else {}
    frames = {f["k"]: f["sha256"] for f in d.get("frames", [])}
    if os.path.exists(rf + ".partial"):
        os.remove(rf + ".partial")
    subprocess.run([REF, IMG, "--cwd", W, "--keys", kb, "--want-frames", str(max(len(frames), 1)), "--frames-out", rf, "--max-cycles", "100000000000000"],
                   capture_output=True, text=True)
    ref = {}
    if os.path.exists(rf + ".partial"):
        for line in open(rf + ".partial"):
            k, h = line.split()
            ref[int(k)] = h
    eq = sum(1 for k, h in frames.items() if ref.get(k) == h)
    pj = f"{OUT}/{tag}_peer.json"
    pr = json.load(open(pj)) if os.path.exists(pj) else {}
    keys = d.get("keys") or {}
    # the run ends at N frames, at the wall limit, or because the GUEST exited (a verified HALT:
    # the Doom port's I_Error); the pipeline properties are required in every case, and
    # reachedN says whether N frames were played
    reached = len(frames) >= N or d.get("wallS", 0) >= float(os.environ.get("MAX_WALL_S", "400")) - 1
    passed = (not hang and d.get("rejected") is None and len(frames) > 0 and eq == len(frames) and pr.get("orderErrors", 1) == 0
              and (reached or d.get("haltVerified") is True))
    ok &= passed
    r = dict(case=name, passed=passed, reachedN=reached, guestExitVerified=d.get("haltVerified"), hang=hang, frames=len(frames), framesEqualRefvm=eq, rejected=d.get("rejected"),
             verifiedFps=keys.get("verifiedFpsAfterFirst"), keyEvents=keys.get("keyEvents"), internalLatencyMs=keys.get("latencyImmediate"),
             pipelinePeer=keys.get("peer"), peer=pr, wallS=round(wall, 1), loadavg=open("/proc/loadavg").read().split()[:3])
    res.append(r)
    print(json.dumps(r), flush=True)
json.dump({"what": "closed-loop input peers on the GPU rule-C1' path (port verifier); determinism vs refvm on the committed log",
           "verdict": "PASS" if ok else "FAIL", "cases": res}, open(f"{OUT}/peer_closed_loop.json", "w"), indent=1)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
