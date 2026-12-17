#!/usr/bin/env python3
"""Queue wrapper for the DOOM_REALTIME_2 opt-in machines.  *[draft -- AI-written, pending review]*
  variant_proof_job.py mx     : proof_step.py --machine mx (every opcode of the 82-way dispatch except
                                34..37, all control cases, I/O argc 0..7) + 4 seeded mutants that
                                must be REFUTED
  variant_proof_job.py mixed  : proof_mixed_units.py (MIXMUL/MIXDIV/MIXSHR/FOLD + mutant) and
                                proof_step.py --machine mixed (every opcode 0..39 except 34..37)
Prints one PROOF_RESULT line."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
which = sys.argv[1]


def run(args, env=None):
    e = dict(os.environ)
    e.update(env or {})
    p = subprocess.run([PY] + args, cwd=HERE, capture_output=True, text=True, env=e)
    sys.stdout.write(p.stdout[-6000:])
    sys.stderr.write(p.stderr[-3000:])
    lines = [l for l in p.stdout.splitlines() if l.startswith("PROOF_RESULT:")]
    return lines[-1] if lines else "PROOF_RESULT: INCONCLUSIVE no result line"


if which == "mx":
    main = run(["proof_step.py", "--machine", "mx", "--max-argc", "7", "--json", "results/rt2_proof_step_mx.json"])
    muts = {}
    for mu, op in (("opi-no-shadow", "57"), ("ldl-no-scale", "43"), ("pop-ignores-imm", "25"), ("jsrp-ret-pc", "42")):
        muts[mu] = run(["proof_step.py", "--machine", "mx", "--ops", op, "--json", f"results/rt2_mx_mutant_{mu}.json"],
                       {"PROOF_MX_MUTANT": mu})
    ok = main.startswith("PROOF_RESULT: PROVEN") and all(v.startswith("PROOF_RESULT: REFUTED") for v in muts.values())
    if ok:
        print("PROOF_RESULT: PROVEN llmvm-fp64-mx: " + main[len("PROOF_RESULT: PROVEN "):] +
              "; negative controls REFUTED: " + ", ".join(muts))
    else:
        print("PROOF_RESULT: REFUTED main=" + main[:300] + " mutants=" + str({k: v[:60] for k, v in muts.items()}))
    sys.exit(0 if ok else 1)
else:
    units = run(["proof_mixed_units.py"])
    main = run(["proof_step.py", "--machine", "mixed", "--max-argc", "7", "--json", "results/rt2_proof_step_mixed.json"])
    ok = units.startswith("PROOF_RESULT: PROVEN") and main.startswith("PROOF_RESULT: PROVEN")
    if ok:
        print("PROOF_RESULT: PROVEN llmvm-mixed: " + main[len("PROOF_RESULT: PROVEN "):] + "; the MIX* lemmas: " +
              units[len("PROOF_RESULT: PROVEN "):])
    else:
        print("PROOF_RESULT: REFUTED units=" + units[:300] + " main=" + main[:300])
    sys.exit(0 if ok else 1)
