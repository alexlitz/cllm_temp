#!/usr/bin/env python3
"""chain.py — run several proof commands in sequence as ONE queue job.

    python analysis/proof_gaps/chain.py --claim "<summary>" -- "<cmd1>" "<cmd2>" ...

Each sub-command's own `PROOF_RESULT:` line is re-printed as `sub-result:` so the
job ends with exactly one PROOF_RESULT line: PROVEN only if every sub-command
exited 0 and printed PROOF_RESULT: PROVEN.  `{T0}` in a command is replaced by
the chain's start time (unix seconds), for freshness checks.
"""
import subprocess, sys, time

T0 = int(time.time())
argv = sys.argv[1:]
claim = argv[argv.index("--claim") + 1] if "--claim" in argv else "all sub-proofs"
cmds = argv[argv.index("--") + 1:]
results = []
for c in cmds:
    c = c.replace("{T0}", str(T0))
    print(f"[chain] $ {c}", flush=True)
    p = subprocess.Popen(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last = None
    for line in p.stdout:
        if line.startswith("PROOF_RESULT:"):
            last = line.strip()
            line = "sub-result:" + line[len("PROOF_RESULT:"):]
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = p.wait()
    results.append((c, rc, last))
    print(f"[chain] rc={rc} result={last}", flush=True)
    if rc != 0:
        break
ok = len(results) == len(cmds) and all(rc == 0 and r and r.startswith("PROOF_RESULT: PROVEN")
                                        for _, rc, r in results)
if ok:
    print(f"PROOF_RESULT: PROVEN {claim}")
    sys.exit(0)
bad = [(c, rc, r) for c, rc, r in results if not (rc == 0 and r and r.startswith("PROOF_RESULT: PROVEN"))]
kind = "REFUTED" if any(r and r.startswith("PROOF_RESULT: REFUTED") for _, _, r in bad) else "INCONCLUSIVE"
print(f"PROOF_RESULT: {kind} failing step: {bad[0] if bad else 'not all steps ran'}")
sys.exit(1)
