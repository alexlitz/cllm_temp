"""Queue wrapper for c4_min.run_v5_gate (TEST job): python gate_job.py OUT.json RUN_V5_GATE_ARGS...
Prints PROOF_RESULT: PROVEN TEST PASS iff every program is exact (and at least one ran)."""
import json, subprocess, sys
from pathlib import Path
out = Path(sys.argv[1]); args = sys.argv[2:]
r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'run_fast.py'), 'c4_min.run_v5_gate', *args, '--output', str(out)])
if r.returncode or not out.exists():
    print(f"PROOF_RESULT: INCONCLUSIVE run_v5_gate exit {r.returncode}, no output"); sys.exit(2)
d = json.loads(out.read_text())
bad = [x for x in d['rows'] if not x['exact']]
tok = sum(x['tokens'] for x in d['rows'])
s = f"{d['exact']}/{d['programs']} exact, {tok} tokens, weights {d['weights_sha256'][:8]}, args {' '.join(args)}"
if d['programs'] and not bad:
    print(f"PROOF_RESULT: PROVEN TEST PASS {s}"); sys.exit(0)
print(f"PROOF_RESULT: REFUTED {s}; first wrong {bad[0]['spec'] if bad else None} at token {bad[0]['first_bad_token'] if bad else None}"); sys.exit(1)
