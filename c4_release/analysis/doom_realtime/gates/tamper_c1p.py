#!/usr/bin/env python3
"""Negative controls for rule C1' (segment-granular; opt-in), restated at segment granularity.
*[draft -- AI-written, pending review]*

Under C1' a round is one segment of K steps whose claim is: start (chained), end registers,
seam state, stdout, and the dirty pages (every byte) + out-of-flat bytes.  Acceptance is
whole-segment: a lie in round R must be rejected IN round R, with exactly R*K steps accepted.

  orchestrator tampers (pipeline.rs Tamper): boot@0 -> C0_boot; reg@X (the round's claimed end
     AX ^= 0x100) -> C1p_end_regs; mem@X (first claimed byte + 1) -> C3_seam_mem;
     memnew@X (a byte the draft never stored) -> C3_seam_mem; out@X (an extra stdout byte)
     -> C3_seam_io
  checkpoint lies inside the draft (--ckpt-tamper): ckreg@R (end SP ^= 0x100) -> C1p_end_regs;
     ckmem@R (every claimed page byte ^= 1) -> C3_seam_mem; ckpage@R (one page byte ^= 0x40)
     -> C3_seam_mem; ckext@R (an fd that is not open in the end seam state) -> C3_seam_io;
     ckout@R (an extra stdout byte) -> C3_seam_io
  honest: 3M-step windows accepted in full.
The default-rule inbyte case flips a seam state of segment >= 1; a C1' round has one segment,
so its counterpart is ckext (a seam-state lie).

  DOOM_RT=... python3 gates/tamper_c1p.py LIBMIR_DIRTY [K]
"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.environ.get("DOOM_RT", "/tmp/doom_mirror_target/release/doom_rt")
MIR = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 65536


def run(mode, steps, extra):
    mir = MIR if mode == "e1m1" else "none"
    cmd = [B, "--mode", mode, "--workers", "3", "--steps", str(steps), "--mirror", mir, "--rule", "c1prime",
           "--K", str(K), "--S", "1", "--quiet"] + extra
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


out, ok = [], True
cases = [("title", ["--tamper", "boot@0"], 0, "C0_boot"),
         ("title", ["--tamper", "reg@1234567"], 1234567 // K, "C1p_end_regs"),
         ("title", ["--tamper", "mem@1500000"], 1500000 // K, "C3_seam_mem"),
         ("title", ["--tamper", "memnew@1500000"], 1500000 // K, "C3_seam_mem"),
         ("title", ["--tamper", "out@100"], 0, "C3_seam_io"),
         ("e1m1", ["--tamper", "reg@2500000"], 2500000 // K, "C1p_end_regs"),
         ("e1m1", ["--tamper", "mem@2500000"], 2500000 // K, "C3_seam_mem")]
for mode in ("title", "e1m1"):
    for kind, R, expect in (("ckreg", 5, "C1p_end_regs"), ("ckmem", 3, "C3_seam_mem"), ("ckpage", 7, "C3_seam_mem"),
                            ("ckext", 4, "C3_seam_io"), ("ckout", 6, "C3_seam_io")):
        cases.append((mode, ["--ckpt-tamper", f"{kind}@{R}"], R, expect))
for mode, extra, R, expect in cases:
    r = run(mode, 3000000, extra)
    rej = r["rejected"]
    p = rej is not None and rej["check"] == expect and rej["round"] == R and r["acceptedSteps"] == R * K
    ok &= p
    out.append(dict(mode=mode, tamper=" ".join(extra), expect=expect, expectRound=R, expectAccepted=R * K, rejected=rej, acceptedSteps=r["acceptedSteps"], pass_=p))
    print(mode, " ".join(extra), "->", rej and rej["check"], "round", rej and rej["round"], "accepted", r["acceptedSteps"], "PASS" if p else "FAIL", flush=True)
for mode in ("title", "e1m1"):
    r = run(mode, 3000000, [])
    p = r["allAccepted"] and r["acceptedSteps"] == 3000000 and r["rule"].startswith("C1prime")
    ok &= p
    out.append(dict(mode=mode, tamper=None, acceptedSteps=r["acceptedSteps"], pass_=p))
    print(mode, "honest 3M ->", r["acceptedSteps"], "PASS" if p else "FAIL", flush=True)
os.makedirs(os.path.join(HERE, "..", "results", "mirror", "c1p"), exist_ok=True)
json.dump({"rule": "C1' (segment-granular; opt-in)", "K": K, "verdict": "PASS" if ok else "FAIL", "cases": out},
          open(os.path.join(HERE, "..", "results", "mirror", "c1p", os.environ.get("TAMPER_OUT", "tamper_c1p.json")), "w"), indent=1)
print("PROOF_RESULT: PROVEN all C1' tampers rejected in the tampered round with exactly R*K accepted (TEST)" if ok
      else "PROOF_RESULT: REFUTED see results/mirror/c1p/tamper_c1p.json")
sys.exit(0 if ok else 1)
