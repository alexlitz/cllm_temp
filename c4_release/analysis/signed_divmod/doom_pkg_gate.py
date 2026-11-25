"""Doom on the SHIPPED-code signed-DIV/MOD fp64 package (llmvm-fp64 version 3) under the
sound speculate-and-verify pipeline (analysis/speculation_all/doom: lanes call the
package's own CleverVM.step), with NO signed-divide bridge in the translated stream.
TEST job wrapper: runs the verifier and prints one PROOF_RESULT line.

    python3 doom_pkg_gate.py title   [--workers 3]     boot -> HALT, title line 2e883404
    python3 doom_pkg_gate.py e1m1 --frames 12          frames == committed c4vm32 hashes
"""
import argparse, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PKG = os.path.abspath(os.path.join(REPO, "..", "hf_release", "c4-vm-minflop-v3"))
DOOM = os.path.join(REPO, "analysis", "speculation_all", "doom")
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["title", "e1m1"])
ap.add_argument("--frames", type=int, default=12)
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--out", default="")
a = ap.parse_args()
out = a.out or os.path.join(HERE, "results", f"doom_pkg_v3_{a.mode}.json")
env = dict(os.environ, LLMVM_SIGNED_DIVMOD="1", C4_FP64_PKG=PKG, OMP_NUM_THREADS="1", PYTHONHASHSEED="0")
if a.mode == "title":
    cmd = [sys.executable, "doom_verify.py", "--boot", "--steps", "100000000", "--B", "256", "--K", "200",
           "--workers", str(a.workers), "--json", out]
else:
    cmd = [sys.executable, "e1m1_verify.py", "--frames", str(a.frames), "--B", "256", "--K", "200",
           "--workers", str(a.workers), "--json", out]
print("run:", " ".join(cmd), flush=True)
rc = subprocess.run(cmd, cwd=DOOM, env=env).returncode
d = json.load(open(out))
flat = {k: v for k, v in d.items() if not isinstance(v, (list, dict))}
print(json.dumps(flat, indent=1)[:3000])
if a.mode == "title":
    title = str(d.get("title_sha", d.get("title_line_sha256", "")))
    ok = (d.get("all_accepted") and d.get("halt_verified") and "2e883404" in json.dumps(d)
          and str(d.get("fp64_package", "")).endswith("c4-vm-minflop-v3"))
    msg = (f"llmvm-fp64 v3 (signed DIV/MOD) Doom title boot->HALT under sound speculation: accepted "
           f"{d.get('accepted_steps')} steps, all_accepted={d.get('all_accepted')}, halt_verified="
           f"{d.get('halt_verified')}, title line 2e883404 found={'2e883404' in json.dumps(d)}")
else:
    ok = (d.get("frames_equal_committed") == a.frames and d.get("frames_verified") == a.frames
          and d.get("first_failure") is None and d.get("signed_divmod") and d.get("bridge") is False
          and str(d.get("fp64_package", "")).endswith("c4-vm-minflop-v3"))
    msg = (f"llmvm-fp64 v3 (signed DIV/MOD) E1M1 from boot under sound speculation, no signed-divide "
           f"bridge ({d.get('translated_instructions')} translated instructions): "
           f"{d.get('frames_equal_committed')}/{a.frames} frames == committed c4vm32 hashes, "
           f"{d.get('accepted_steps')} steps accepted, first_failure={d.get('first_failure')}")
print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} {msg}")
sys.exit(0 if ok else 1)
