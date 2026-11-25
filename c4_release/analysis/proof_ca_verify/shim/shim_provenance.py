#!/usr/bin/env python3
"""Which bytecam.py does each Doom verifier's SERIAL side import?  (TEST, Target 3.)

Reproduces the sys.path setup of doom_verify.py (--boot builds the serial start state
with run_machine_bc.build) and of e1m1_verify.py (common.build), in fresh
subprocesses, and reports the resolved module file + sha256 of bytecam and
run_machine_bc, next to the two bytecam versions in the tree.  Also records the
continuous fp64 run's start time / restart count (the serial truth of the window runs).
"""
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C4R = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DOOM = os.path.join(C4R, "analysis", "speculation_all", "doom")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


PROBE = r"""
import sys, os, importlib.util, json
doom = sys.argv[1]
mode = sys.argv[2]
sys.path.insert(0, doom)
sys.path.insert(0, os.path.join(doom, "vendor"))
if mode == "e1m1":
    repo = os.path.abspath(os.path.join(doom, "..", "..", ".."))
    sys.path.insert(0, os.path.join(repo, "c4_min", "doom_indefinite"))
import doom_verify, doom_draft
if mode == "e1m1":
    import common
out = {m: importlib.util.find_spec(m).origin for m in ("bytecam", "run_machine_bc")}
print(json.dumps(out))
"""


def main():
    res = dict(vendored=sha(os.path.join(DOOM, "vendor", "bytecam.py")),
               fixed=sha(os.path.join(C4R, "c4_min", "doom_minparam", "bytecam.py")),
               resolved={})
    for mode in ("doom_verify", "e1m1"):
        r = subprocess.run([sys.executable, "-I", "-c", PROBE, DOOM, mode],
                           capture_output=True, text=True, timeout=120)
        if r.returncode:
            print(r.stderr[-2000:])
            print("PROOF_RESULT: INCONCLUSIVE probe failed")
            return 1
        o = json.loads(r.stdout.strip().splitlines()[-1])
        res["resolved"][mode] = {k: dict(path=os.path.relpath(v, C4R), sha256=sha(v))
                                 for k, v in o.items()}
    prog = os.path.expanduser("~/c4_runs/doom_fp64_continuous/progress.json")
    if os.path.exists(prog):
        d = json.load(open(prog))
        res["continuous_run"] = {k: d.get(k) for k in ("start_utc", "process_restarts",
                                                      "checkpoint_start",
                                                      "resumed_from_own_checkpoint",
                                                      "translated_steps_verified")}
    json.dump(res, open(os.path.join(HERE, "results_shim_provenance.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    bv = res["resolved"]["doom_verify"]["bytecam"]["sha256"]
    be = res["resolved"]["e1m1"]["bytecam"]["sha256"]
    print(f"PROOF_RESULT: PROVEN doom_verify serial side imports bytecam "
          f"{'VENDORED pre-fix' if bv == res['vendored'] else 'OTHER'} ({bv[:12]}); "
          f"e1m1_verify serial side imports {'FIXED' if be == res['fixed'] else 'OTHER'} "
          f"({be[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
