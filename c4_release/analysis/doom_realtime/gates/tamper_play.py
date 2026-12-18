#!/usr/bin/env python3
"""Tampers during live play (keys mode, key events flowing) on the GPU rule-C1' pipeline.
*[draft -- AI-written, pending review]*
Each run plays a key trace (combat / turns) at lead 1 and injects one lie during gameplay:
checkpoint lies in round R (ckreg, ckmem, ckpage, ckext, ckout) and orchestrator tampers at
step X (reg, mem, memnew, out).  Pass = (1) rejected with the expected check (checkpoint lies:
in exactly round R), and (2) NO unverified frame was presented: every frame the run presented
equals the reference VM (refvm = c4draft + the host input rule) replaying the run's committed
input log, and the rejection came before any frame computed from the lie.
  DOOM_GPU=... REFVM=... python3 gates/tamper_play.py LIBMIR LIBGPU OUTDIR
PEER=bot (or random:MS:SEED): closed loop -- the key events come from a live peer
(peers/doom_peer.py --policy PEER over --input-peer cmd:) instead of the scripted trace.
IMG=...: the program image (default: the committed image)."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
G = os.environ.get("DOOM_GPU", "/tmp/doom_mirror_target/release/doom_gpu")
REF = os.environ.get("REFVM", "/tmp/refvm_target/release/c4draft")
MIR, LIB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
W = os.path.abspath(os.path.join(HERE, "..", "..", "browser_webgpu", "web"))
os.makedirs(OUT, exist_ok=True)
IMG = os.environ.get("IMG", f"{W}/doom_interactive_level32.c4img")
PEER = os.environ.get("PEER")
PY = os.environ.get("PY", sys.executable)
base = [G, "--mode", "e1m1", "--img", IMG, "--lib", LIB, "--quiet", "--mirror", MIR, "--rule", "c1prime", "--block-aligned", "--K", "4096", "--S", "32",
        "--gpus", os.environ.get("GPUS", "0,1"), "--verifier-cpus", "0-27", "--cpu-workers", "24", "--cpu-queue", "4", "--cpu-K", "262144", "--cpu-S", "1",
        "--batch-steps", "8388608", "--lead", "1", "--frames", "120"]
cases = [("combat:3", ["--ckpt-tamper", "ckreg@2600"], "C1p_end_regs", 2600),
         ("turns:3", ["--ckpt-tamper", "ckmem@2700"], "C3_seam_mem", 2700),
         ("combat:4", ["--ckpt-tamper", "ckpage@2800"], "C3_seam_mem", 2800),
         ("turns:4", ["--ckpt-tamper", "ckext@2900"], "C3_seam_io", 2900),
         ("combat:5", ["--ckpt-tamper", "ckout@3000"], "C3_seam_io", 3000),
         ("turns:5", ["--tamper", "reg@600000000"], "C1p_end_regs", None),
         ("combat:6", ["--tamper", "mem@650000000"], "C3_seam_mem", None),
         ("turns:6", ["--tamper", "memnew@680000000"], "C3_seam_mem", None),
         ("combat:7", ["--tamper", "out@700000000"], "C3_seam_io", None)]
res, ok = [], True
for i, (tr, extra, expect, R) in enumerate(cases):
    js, kb, rf = f"{OUT}/play_tamper_{i}.json", f"{OUT}/keys_{i}.bin", f"{OUT}/ref_{i}.json"
    src = ["--events", tr]
    if PEER:
        pol = PEER if ":" in PEER else f"{PEER}:{tr.split(':')[1]}"
        src = ["--input-peer", f"cmd:{PY} {HERE}/../peers/doom_peer.py --connect stdio --policy {pol} --out {OUT}/peer_{i}.json"]
    subprocess.run(base + src + ["--dump-inputs", kb, "--json", js] + extra, capture_output=True, text=True)
    d = json.load(open(js))
    rej = d["rejected"]
    frames = {f["k"]: f["sha256"] for f in d["frames"]}
    n = len(frames)
    if os.path.exists(rf + ".partial"):
        os.remove(rf + ".partial")
    subprocess.run([REF, IMG, "--cwd", W, "--keys", kb, "--want-frames", str(max(n, 1)), "--frames-out", rf,
                    "--max-cycles", "100000000000"], capture_output=True, text=True)
    ref = {}
    if os.path.exists(rf + ".partial"):
        for line in open(rf + ".partial"):
            k, h = line.split()
            ref[int(k)] = h
    presented_ok = all(ref.get(k) == h for k, h in frames.items())
    p = rej is not None and rej["check"] == expect and (R is None or rej["round"] == R) and presented_ok and d["keys"]["keyEvents"] > 0
    ok &= p
    res.append(dict(trace=f"peer {PEER}" if PEER else tr, tamper=" ".join(extra), expect=expect, round=R, rejected=rej, framesPresented=n,
                    presentedEqualReference=presented_ok, keyEventsBeforeRejection=d["keys"]["keyEvents"], pass_=p))
    print(tr, " ".join(extra), "->", rej and rej["check"], "round", rej and rej["round"], "frames presented", n,
          "all == reference", presented_ok, "key events", d["keys"]["keyEvents"], "PASS" if p else "FAIL", flush=True)
json.dump({"what": "tampers during live play, GPU rule C1' path (port verifier)" + (f"; closed loop, peer {PEER}" if PEER else ""), "image": IMG, "verdict": "PASS" if ok else "FAIL", "cases": res},
          open(os.path.join(OUT, "tamper_play.json"), "w"), indent=1)
print("PROOF_RESULT: PROVEN tampers during play rejected, no unverified frame presented (TEST)" if ok else "PROOF_RESULT: REFUTED see tamper_play.json")
sys.exit(0 if ok else 1)
