#!/usr/bin/env python3
"""Negative controls for the CHECKPOINT-PARALLEL draft (doom_rt --mirror; src/mirror.rs).
*[draft -- AI-written, pending review]*

1. The 7 tampers of tamper_native.py (applied by the orchestrator to the expanded rounds),
   with the parallel draft: each must be rejected by the predicted check at an accepted
   prefix no later than the tampered step (C1) / the end of its segment (C3).
2. Lies inside the untrusted draft itself (the fast pass's checkpoints):
   ckreg@R  round R's checkpoint start SP ^= 0x100 (the expander resumes from a wrong state):
            must be rejected IN round R (C1), every earlier round accepted;
   ckmem@R  every value of round R's checkpoint store set ^= 1 (the expanders that do not own
            round R apply wrong memory): must be rejected AFTER round R (rounds <= R accepted).
   Both run with --no-expander-check (the draft's own end-state check would otherwise stop the
   draft before the lie reaches the verifier).
3. Honest windows (title + e1m1, 3M steps) accepted in full.
E1M1 uses the compiled mirror (--mirror LIB); title uses the Rust fast pass (--mirror none:
same parallel structure; no title mirror library is built).

  DOOM_RT=/tmp/doom_mirror_target/release/doom_rt [MIRROR_EXTRA="--local-states"] python3 gates/tamper_mirror.py LIBMIR [LIBAOT]
"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.environ.get("DOOM_RT", "/tmp/doom_mirror_target/release/doom_rt")
MIR = sys.argv[1]
AOT = sys.argv[2] if len(sys.argv) > 2 else None
SK = 32 * 8192


def run(mode, steps, extra):
    mir = MIR if mode == "e1m1" else "none"
    cmd = [B, "--mode", mode, "--workers", "3", "--expanders", "3", "--steps", str(steps), "--mirror", mir, "--quiet"] + extra
    if AOT and mode == "e1m1":
        cmd += ["--aot", AOT]
    # IMG=... [REF=...]: another E1M1 program image (e.g. the faithful image); title is unchanged
    if mode == "e1m1" and os.environ.get("IMG"):
        cmd += ["--img", os.environ["IMG"]] + (["--ref", os.environ["REF"]] if os.environ.get("REF") else [])
    cmd += os.environ.get("MIRROR_EXTRA", "").split()
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


cases = [("title", "boot@0", 2000000, "C0_boot"), ("title", "reg@1234567", 3000000, "C1_step_regs"),
         ("title", "mem@1500000", 3000000, "C3_seam_mem"), ("title", "memnew@1500000", 3000000, "C3_seam_mem"),
         ("title", "out@100", 3000000, "C3_seam_io"), ("e1m1", "inbyte@20000", 3000000, "C3_seam_io"),
         ("e1m1", "reg@2500000", 3000000, "C1_step_regs")]
out, ok = [], True
for mode, tamper, steps, expect in cases:
    r = run(mode, steps, ["--tamper", tamper])
    at = int(tamper.split("@")[1])
    limit = at - at % r["K"] + r["K"] if expect.startswith("C3") else at
    rej = r["rejected"]
    p = (not r["allAccepted"]) and rej is not None and rej["check"] == expect and r["acceptedSteps"] <= limit
    ok &= p
    out.append(dict(mode=mode, tamper=tamper, expect=expect, rejected=rej, acceptedSteps=r["acceptedSteps"], limit=limit, pass_=p))
    print(mode, tamper, "->", rej and rej["check"], "accepted", r["acceptedSteps"], "PASS" if p else "FAIL", flush=True)
for mode in ("title", "e1m1"):
    for kind, R in (("ckreg", 5), ("ckmem", 3)):
        r = run(mode, 40000000, ["--ckpt-tamper", f"{kind}@{R}", "--no-expander-check"])
        rej = r["rejected"]
        if kind == "ckreg":
            p = rej is not None and rej["round"] == R and rej["check"] == "C1_step_regs" and R * SK <= r["acceptedSteps"] < (R + 1) * SK
        else:
            p = rej is not None and rej["round"] > R and r["acceptedSteps"] >= (R + 1) * SK
        ok &= p
        out.append(dict(mode=mode, ckptTamper=f"{kind}@{R}", rejected=rej, acceptedSteps=r["acceptedSteps"], draftError=r["draftError"], pass_=p))
        print(mode, f"{kind}@{R}", "->", rej, "accepted", r["acceptedSteps"], "PASS" if p else "FAIL", flush=True)
for mode in ("title", "e1m1"):
    r = run(mode, 3000000, [])
    p = r["allAccepted"] and r["acceptedSteps"] == 3000000
    ok &= p
    out.append(dict(mode=mode, tamper=None, acceptedSteps=r["acceptedSteps"], pass_=p))
    print(mode, "honest 3M ->", r["acceptedSteps"], "PASS" if p else "FAIL", flush=True)
json.dump({"verdict": "PASS" if ok else "FAIL", "e1m1Image": os.environ.get("IMG", "committed"), "mirror": MIR, "aot": AOT, "cases": out},
          open(os.path.join(HERE, "..", "results", "mirror", os.environ.get("TAMPER_OUT", "tamper_mirror.json")), "w"), indent=1)
print("PROOF_RESULT: PROVEN all tampers rejected as predicted (TEST)" if ok else "PROOF_RESULT: REFUTED see results/mirror/tamper_mirror.json")
sys.exit(0 if ok else 1)
