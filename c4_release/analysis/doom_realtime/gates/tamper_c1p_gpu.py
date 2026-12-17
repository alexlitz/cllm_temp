#!/usr/bin/env python3
"""Negative controls for rule C1' (segment-granular; opt-in) on the GPU verifier path
(doom_gpu --rule c1prime; LLMVM_MACHINE selects the kernel: fp64 default, mixed).
*[draft -- AI-written, pending review]*  Rounds are S segments of exactly K steps (no
--block-aligned here, so the predictions are exact).
  checkpoint lies in round R (segment 0 for ckreg; the first segment with claims otherwise):
     ckreg -> C1p_end_regs with exactly R*S*K accepted; ckmem / ckpage -> C3_seam_mem,
     ckext / ckout -> C3_seam_io, in round R with R*S*K <= accepted < (R+1)*S*K
  orchestrator tampers at step X (round R = X // (S K)): reg -> C1p_end_regs, mem / memnew ->
     C3_seam_mem, out -> C3_seam_io; rejected in round R, accepted in [R*S*K, X]
  boot -> C0_boot at 0; honest 3M windows accepted in full.
  DOOM_GPU=... python3 gates/tamper_c1p_gpu.py LIBMIR LIBGPU [K S]"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
G = os.environ.get("DOOM_GPU", "/tmp/doom_mirror_target/release/doom_gpu")
MIR, LIB = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
S = int(sys.argv[4]) if len(sys.argv) > 4 else 16
RS = K * S
def run(mode, steps, extra):
    mir = MIR if mode == "e1m1" else "none"
    cmd = [G, "--mode", mode, "--steps", str(steps), "--lib", LIB, "--gpus", os.environ.get("GPUS", "1"), "--mirror", mir, "--rule", "c1prime",
           "--K", str(K), "--S", str(S), "--quiet"] + extra
    p = subprocess.run(cmd, capture_output=True, text=True)
    return json.loads(p.stdout.strip().splitlines()[-1])
out, ok = [], True
cases = [("title", ["--tamper", "boot@0"], "C0_boot", 0, (0, 0)),
         ("title", ["--tamper", "reg@1234567"], "C1p_end_regs", 1234567 // RS, (1234567 // RS * RS, 1234567)),
         ("title", ["--tamper", "mem@1500000"], "C3_seam_mem", 1500000 // RS, (1500000 // RS * RS, 1500000)),
         ("title", ["--tamper", "memnew@1500000"], "C3_seam_mem", 1500000 // RS, (1500000 // RS * RS, 1500000)),
         ("title", ["--tamper", "out@100"], "C3_seam_io", 0, (0, 100)),
         ("e1m1", ["--tamper", "reg@2500000"], "C1p_end_regs", 2500000 // RS, (2500000 // RS * RS, 2500000)),
         ("e1m1", ["--tamper", "mem@2500000"], "C3_seam_mem", 2500000 // RS, (2500000 // RS * RS, 2500000))]
for mode in ("title", "e1m1"):
    for kind, R, expect in (("ckreg", 5, "C1p_end_regs"), ("ckmem", 3, "C3_seam_mem"), ("ckpage", 7, "C3_seam_mem"), ("ckext", 4, "C3_seam_io"), ("ckout", 6, "C3_seam_io")):
        rng = (R * RS, R * RS) if kind == "ckreg" else (R * RS, (R + 1) * RS - 1)
        cases.append((mode, ["--ckpt-tamper", f"{kind}@{R}"], expect, R, rng))
for mode, extra, expect, R, (lo, hi) in cases:
    r = run(mode, 3000000, extra)
    rej = r["rejected"]
    p = rej is not None and rej["check"] == expect and rej["round"] == R and lo <= r["acceptedSteps"] <= hi
    ok &= p
    out.append(dict(mode=mode, tamper=" ".join(extra), expect=expect, round=R, acceptedRange=[lo, hi], rejected=rej, acceptedSteps=r["acceptedSteps"], gpuError=r.get("gpuError"), pass_=p))
    print(mode, " ".join(extra), "->", rej and rej["check"], "round", rej and rej["round"], "accepted", r["acceptedSteps"], [lo, hi], "PASS" if p else "FAIL", flush=True)
for mode in ("title", "e1m1"):
    r = run(mode, 3000000, [])
    p = r["allAccepted"] and r["acceptedSteps"] == 3000000
    ok &= p
    out.append(dict(mode=mode, tamper=None, acceptedSteps=r["acceptedSteps"], pass_=p))
    print(mode, "honest 3M ->", r["acceptedSteps"], "PASS" if p else "FAIL", flush=True)
mach = os.environ.get("LLMVM_MACHINE", "fp64")
os.makedirs(os.path.join(HERE, "..", "results", "mirror", "gpu_c1p"), exist_ok=True)
json.dump({"rule": "C1' (segment-granular; opt-in)", "path": "GPU", "machine": mach, "K": K, "S": S, "verdict": "PASS" if ok else "FAIL", "cases": out},
          open(os.path.join(HERE, "..", "results", "mirror", "gpu_c1p", f"tamper_c1p_gpu_{mach}.json"), "w"), indent=1)
print("PROOF_RESULT: PROVEN GPU C1' tampers rejected as predicted (TEST)" if ok else "PROOF_RESULT: REFUTED see results")
sys.exit(0 if ok else 1)
