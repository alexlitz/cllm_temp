#!/usr/bin/env python3
"""llmvm-mixed RUNTIME form (hf_release/c4-vm-minflop-mixed) on Doom, under the fixed sound
speculate-and-verify verifier (analysis/speculation_all/doom): the lanes run the mixed package's
MixedFullISAVM (LLMVM_RUNTIME=mixed in c4_min/doom_minparam/run_machine_fp32.py).
*[draft -- AI-written, pending review]*

  boot   doom_verify.py --boot to HALT     compared with doom/results/boot_to_halt_cpu_w4.json
  e1m1   e1m1_verify.py --frames 12        compared with doom/results/e1m1_boot_12frames_w7.json
Prints one PROOF_RESULT line (TEST semantics)."""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DOOM = os.path.join(REPO, "analysis", "speculation_all", "doom")
OUT = os.path.join(HERE, "runtime")
ENV = dict(os.environ, LLMVM_RUNTIME="mixed", OMP_NUM_THREADS="1", PYTHONHASHSEED="0")


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, env=ENV)
    if p.returncode != 0:
        print(f"PROOF_RESULT: INCONCLUSIVE command exited {p.returncode}")
        sys.exit(1)


def keys(d, ks):
    return {k: d.get(k) for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["boot", "e1m1"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what == "boot":
        js = os.path.join(OUT, f"mixed_boot_to_halt_w{a.workers}.json")
        run([sys.executable, os.path.join(DOOM, "doom_verify.py"), "--machine", "fp32", "--boot",
             "--steps", "200000000", "--B", "256", "--K", "200", "--workers", str(a.workers), "--json", js])
        old = json.load(open(os.path.join(DOOM, "results", "boot_to_halt_cpu_w4.json")))
        ks = ("accepted_steps", "all_accepted", "halt_verified", "stdout_sha256",
              "title_frame_line_sha256_with_newline", "verified_stdout_equals_reference_stdout")
    else:
        js = os.path.join(OUT, f"mixed_e1m1_12frames_w{a.workers}.json")
        run([sys.executable, os.path.join(DOOM, "e1m1_verify.py"), "--machine", "fp32", "--frames", "12",
             "--B", "256", "--K", "200", "--workers", str(a.workers), "--json", js])
        old = json.load(open(os.path.join(DOOM, "results", "e1m1_boot_12frames_w7.json")))
        ks = ("all_accepted", "frames_verified", "frames_equal_committed")
    new = json.load(open(js))
    pk = new.get("package") or {}
    mixed_ok = pk.get("runtime") == "mixed" and pk.get("lane_vm_class") == "MixedFullISAVM"
    same = all(new.get(k) == old.get(k) for k in ks)
    if a.what == "e1m1":
        same = same and [f["sha256"] for f in new["frames"]] == [f["sha256"] for f in old["frames"]]
    else:
        same = same and new.get("halt_verified")
    msg = (f"llmvm-mixed runtime ({pk.get('lane_vm_class')}, package {pk.get('root')}) Doom {a.what} "
           f"under the fixed verifier: {keys(new, ks)}; wall {new.get('wall_s', 0):.0f} s, "
           f"{a.workers} workers; == recorded fp64 result on {list(ks)}"
           + ("" if a.what == "boot" else " + the 12 frame sha256s"))
    print(f"PROOF_RESULT: {'PROVEN' if (same and mixed_ok) else 'REFUTED'} {msg}")
    return 0 if (same and mixed_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
