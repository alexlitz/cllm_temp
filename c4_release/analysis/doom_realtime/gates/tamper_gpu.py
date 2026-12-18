#!/usr/bin/env python3
"""Negative controls for the GPU driver (doom_gpu): the same 7 tampered drafts as tamper_native.py;
each must be REJECTED by the predicted check at an accepted prefix no later than the tampered
step (C1) / the end of its segment (C3); plus the honest 3M-step windows accepted in full.
  tamper_gpu.py [label] [extra doom_gpu args...]   e.g.  tamper_gpu.py hybrid --cpu-workers 2
*[draft -- AI-written, pending review]*"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.environ.get("DOOM_GPU", "/tmp/doom_gpu_target/release/doom_gpu")
label = sys.argv[1] if len(sys.argv) > 1 else "gpu"
extra = sys.argv[2:]
cases = [("title", "boot@0", 2000000, "C0_boot"), ("title", "reg@1234567", 3000000, "C1_step_regs"),
         ("title", "mem@1500000", 3000000, "C3_seam_mem"), ("title", "memnew@1500000", 3000000, "C3_seam_mem"),
         ("title", "out@100", 3000000, "C3_seam_io"), ("e1m1", "inbyte@20000", 3000000, "C3_seam_io"),
         ("e1m1", "reg@2500000", 3000000, "C1_step_regs")]
out, ok, gpu_unavailable = [], True, False
# rounds verified by CPU threads are drafted with segments of --cpu-K (default 8192): a C3
# rejection lands at the end of the segment holding the tampered step, so bound it by the longest
# segment length of the run
KMAX = 8192 if "--cpu-workers" in extra else None
def run(args):
    p = subprocess.run([B, "--K", "1024", "--S", "128", "--min-batch-steps", "262144", "--quiet"] + args + extra, capture_output=True, text=True)
    lines = p.stdout.strip().splitlines()
    if not lines:
        print("doom_gpu produced no JSON; rc", p.returncode, "stderr tail:", p.stderr[-2000:], flush=True)
        return {"rejected": None, "allAccepted": False, "acceptedSteps": -1, "gpuError": "no output rc=%s" % p.returncode, "K": 1024}
    return json.loads(lines[-1])
for mode, tamper, steps, expect in cases:
    r = run(["--mode", mode, "--steps", str(steps), "--tamper", tamper])
    at = int(tamper.split("@")[1])
    k = KMAX or r["K"]
    limit = at - at % k + k if expect.startswith("C3") else at
    rej = r["rejected"]
    p = (not r["allAccepted"]) and rej is not None and rej["check"] == expect and r["acceptedSteps"] <= limit and r["gpuError"] is None
    if r["gpuError"] is not None:
        gpu_unavailable = True
    ok &= p
    out.append(dict(mode=mode, tamper=tamper, expect=expect, rejected=rej, acceptedSteps=r["acceptedSteps"], limit=limit, cpuRounds=r.get("cpuRounds"), gpuError=r["gpuError"], pass_=p, ngpu=r.get("ngpu"), gpu=r.get("gpu")))
    print(mode, tamper, "->", rej and rej["check"], "accepted", r["acceptedSteps"], "PASS" if p else "FAIL", flush=True)
for mode in ("title", "e1m1"):
    r = run(["--mode", mode, "--steps", "3000000"])
    if r["gpuError"] is not None:
        gpu_unavailable = True
    p = r["allAccepted"] and r["acceptedSteps"] == 3000000
    ok &= p
    out.append(dict(mode=mode, tamper=None, acceptedSteps=r["acceptedSteps"], pass_=p))
    print(mode, "honest 3M ->", r["acceptedSteps"], "PASS" if p else "FAIL", flush=True)
OUT = os.environ.get("TAMPER_OUT", os.path.join(HERE, "..", "results", "gpu"))
os.makedirs(OUT, exist_ok=True)
json.dump({"verdict": "PASS" if ok else "FAIL", "label": label, "extra": extra, "cases": out}, open(os.path.join(OUT, f"tamper_{label}.json"), "w"), indent=1)
if ok:
    print("PROOF_RESULT: PROVEN all tampers rejected as predicted (TEST)")
elif gpu_unavailable:
    print("PROOF_RESULT: INCONCLUSIVE the shared GPU was unavailable for some case (gpuError); see results/gpu/tamper_%s.json" % label)
    sys.exit(2)
else:
    print("PROOF_RESULT: REFUTED see results/gpu/tamper_%s.json" % label)
sys.exit(0 if ok else 1)
