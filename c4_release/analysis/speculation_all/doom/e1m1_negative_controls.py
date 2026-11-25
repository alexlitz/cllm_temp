#!/usr/bin/env python3
"""E1M1 verifier negative controls (same cases as the fp64 run): honest 1M steps from boot
accepted in full; wrong signed quotient, wrong pending input at a seam, wrong frame count at
a seam each rejected at the predicted step and check.  --machine fp32|fp64."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
MACHINE = "fp32" if "fp32" in sys.argv[1:] else "fp64"
OUT = os.environ.get("NEG_OUT", os.path.join(HERE, "results" if MACHINE == "fp64"
                                             else "results_fp32"))
os.makedirs(OUT, exist_ok=True)
N = 1_000_000
cases = [("", N, None), ("sdiv@0", 82, "C1_step_regs"),
         ("inbyte@3000", 600_000, "C3_seam_io"), ("drain@4000", 800_000, "C3_seam_io")]
rows = []
for tamper, want, check in cases:
    js = os.path.join(OUT, f"e1m1_neg_{tamper.replace('@', '_') or 'honest'}.json")
    cmd = [sys.executable, os.path.join(HERE, "e1m1_verify.py"), "--machine", MACHINE,
           "--steps", str(N), "--B", "256", "--K", "200", "--workers", "2", "--json", js]
    if tamper:
        cmd += ["--tamper", tamper]
    subprocess.run(cmd, check=True, capture_output=True,
                   env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
    r = json.load(open(js))
    got = (r["first_failure"] or {}).get("check")
    ok = r["accepted_steps"] == want and got == check
    rows.append(dict(tamper=tamper or "honest", accepted=r["accepted_steps"], expected=want,
                     first_failed_check=got, expected_check=check, ok=ok))
    print(rows[-1], flush=True)
allok = all(x["ok"] for x in rows)
json.dump(dict(machine=MACHINE, rows=rows, all_ok=allok),
          open(os.path.join(OUT, "e1m1_negative_controls.json"), "w"), indent=1)
print("PROOF_RESULT:", "PROVEN" if allok else "REFUTED",
      f"E1M1 verifier ({MACHINE}): honest 1M accepted; sdiv/inbyte/drain tampers rejected at "
      "the predicted step and check" if allok else rows)
sys.exit(0 if allok else 1)
