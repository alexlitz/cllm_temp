#!/usr/bin/env python3
"""Run a gate command that is a NEGATIVE CONTROL: it must fail (print PROOF_RESULT: REFUTED or exit non-zero
without PROVEN).  Prints PROOF_RESULT: PROVEN "control caught" in that case, REFUTED if the gate passed.
*[draft -- AI-written, pending review]*
    ctl_expect_fail.py -- CMD ARGS..."""
import subprocess
import sys

cmd = sys.argv[sys.argv.index("--") + 1:]
p = subprocess.run(cmd, capture_output=True, text=True)
out = p.stdout + p.stderr
res = [ln for ln in out.splitlines() if ln.startswith("PROOF_RESULT:")]
print(out[-3000:])
if any(ln.startswith("PROOF_RESULT: PROVEN") for ln in res) and p.returncode == 0:
    print("PROOF_RESULT: REFUTED control NOT caught: the gate passed")
    raise SystemExit(1)
print(f"PROOF_RESULT: PROVEN control caught (exit {p.returncode}; {res[-1][:160] if res else 'no verdict line'})")
