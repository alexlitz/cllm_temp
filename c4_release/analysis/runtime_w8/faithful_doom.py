#!/usr/bin/env python3
"""The FAITHFUL E1M1 image (analysis/doom_fidelity/doom_fidelity.c4img, sha256 b0737433...) on a
runtime PACKAGE under that package's own sound speculate-and-verify verifier
(analysis/speculation_all/doom/e1m1_verify.py: the lanes call the package's step(); every
translated step from boot is accepted only under checks C0-C6; I/O through the serial boundary
code; host input rule as checked seam state).  Not the ported realtime pipeline.
*[draft -- AI-written, pending review]*

    python3 analysis/runtime_w8/faithful_doom.py {fp64|fp32|mixed} --frames 26 --workers 3

fp64  = hf_release/c4-vm-minflop (C4_FP64_PKG = this tree's copy), lanes Fp64 package step
fp32  = hf_release/c4-vm-minflop-fp32 (LLMVM_FP32_PACKAGE = this tree's copy)
mixed = hf_release/c4-vm-minflop-mixed (LLMVM_RUNTIME=mixed, lanes MixedFullISAVM)

Every verified frame's sha256 is compared with results/fidelity_script26_ref.json (the reference
VM's frames on the scripted input, == native linuxdoom-1.10, DOOM_PORT_FIDELITY.md section 5.1).
Prints one PROOF_RESULT line (TEST semantics): PROVEN iff every drafted step was accepted and every
verified frame equals the reference (and at least --min-frames frames were verified)."""
import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))          # c4_release
TREE = os.path.dirname(REPO)
FID = os.path.join(REPO, "analysis", "doom_fidelity")
IMG = os.path.join(FID, "doom_fidelity.c4img")
REF = os.path.join(FID, "results", "fidelity_script26_ref.json")
SHA = "b0737433e832fcfd469412374dfcc4fb2c6e27d6105cd75b2e941fc85560b43a"
E1 = os.path.join(REPO, "analysis", "speculation_all", "doom", "e1m1_verify.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("machine", choices=["fp64", "fp32", "mixed"])
    ap.add_argument("--frames", type=int, default=26)
    ap.add_argument("--min-frames", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--B", type=int, default=256)
    ap.add_argument("--K", type=int, default=200)
    ap.add_argument("--max-draft-wall", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--keys", default="script", help="script (batch_for_frame) | a fidelity key trace name, e.g. walk_7")
    ap.add_argument("--ckpt-dir", default=None, help="opt-in resume (e1m1_verify --ckpt-dir)")
    ap.add_argument("--ck-every", type=float, default=1800.0)
    ap.add_argument("--ref", default=REF, help="reference frames json (k, sha256)")
    a = ap.parse_args()
    a.ref = os.path.abspath(a.ref)
    assert hashlib.sha256(open(IMG, "rb").read()).hexdigest() == SHA, "image sha"
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONHASHSEED="0", C4_DOOM_IMG=IMG, C4_DOOM_REF_JSON=a.ref)
    if a.keys != "script":
        env["C4_DOOM_KEYS"] = os.path.join(FID, "results", f"keys_{a.keys}.bin")
    if a.machine == "fp64":
        env["C4_FP64_PKG"] = os.path.join(TREE, "hf_release", "c4-vm-minflop")
    elif a.machine == "fp32":
        env["LLMVM_FP32_PACKAGE"] = os.path.join(TREE, "hf_release", "c4-vm-minflop-fp32")
        env.pop("LLMVM_RUNTIME", None)
    else:
        env["LLMVM_RUNTIME"] = "mixed"
        env["LLMVM_MIXED_PACKAGE"] = os.path.join(TREE, "hf_release", "c4-vm-minflop-mixed")
    js = a.json or os.path.join(HERE, "results", f"faithful_e1m1_{a.machine}_{'' if a.keys == 'script' else a.keys + '_'}{a.frames}f_w{a.workers}.json")
    os.makedirs(os.path.dirname(js), exist_ok=True)
    cmd = [sys.executable, E1, "--machine", "fp64" if a.machine == "fp64" else "fp32",
           "--frames", str(a.frames), "--B", str(a.B), "--K", str(a.K), "--workers", str(a.workers),
           "--json", js]
    if a.max_draft_wall:
        cmd += ["--max-draft-wall", str(a.max_draft_wall)]
    if a.steps:
        cmd += ["--steps", str(a.steps)]
    if a.ckpt_dir:
        cmd += ["--ckpt-dir", os.path.abspath(a.ckpt_dir), "--ck-every", str(a.ck_every)]
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, env=env)
    if p.returncode != 0 or not os.path.exists(js):
        print(f"PROOF_RESULT: INCONCLUSIVE e1m1_verify exited {p.returncode}")
        return 3
    r = json.load(open(js))
    want = {int(f["k"] if "k" in f else f["frame"]): f["sha256"] for f in json.load(open(a.ref))["frames"]}
    fr = r["frames"]
    eq = [f["frame"] for f in fr if want.get(f["frame"]) == f["sha256"]]
    noref = [f["frame"] for f in fr if f["frame"] not in want]
    pk = r.get("package") or {}
    ok_pkg = (a.machine != "mixed") or (pk.get("runtime") == "mixed" and pk.get("lane_vm_class") == "MixedFullISAVM")
    ok_img = (r.get("image") or {}).get("sha256") == SHA or os.path.abspath(r.get("image_path", "")) == IMG
    good = (r["all_accepted"] and len(fr) >= a.min_frames and len(eq) == len(fr) - len(noref)
            and ok_pkg and ok_img)
    per = [f["wall_since_previous_frame_s"] for f in fr[1:]]
    msg = (f"faithful image b0737433 on the {a.machine} runtime package ({pk.get('lane_vm_class', pk.get('runtime'))}, "
           f"{pk.get('root')}) under its sound verifier: accepted {r['accepted_steps']:,} of "
           f"{r['steps_drafted']:,} drafted steps (all_accepted {r['all_accepted']}); frames verified "
           f"{len(fr)} (0..{len(fr) - 1}), == reference {len(eq)} (keys {a.keys}; {len(noref)} without a reference); wall {r['wall_s']:.0f} s, "
           f"{r['accepted_steps_per_s']:,.0f} accepted steps/s, {a.workers} workers; resumes {len(r.get('resumes') or [])}; per-frame wall after frame 0 "
           f"{min(per) if per else 0:.0f}-{max(per) if per else 0:.0f} s; json {js}")
    print(f"PROOF_RESULT: {'PROVEN' if good else 'REFUTED'} {msg}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
