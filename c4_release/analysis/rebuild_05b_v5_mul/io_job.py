"""Queue wrapper for c4_min.run_v5_io_gate (TEST): python io_job.py OUT.json RUN_V5_IO_GATE_ARGS...
PROVEN TEST PASS iff every program ran (none skipped), is token-exact and its stdout equals the reference
(and gcc where compared)."""
import json, subprocess, sys
from pathlib import Path
out = Path(sys.argv[1]); args = sys.argv[2:]
r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'run_fast.py'), 'c4_min.run_v5_io_gate', *args, '--output', str(out)])
if r.returncode or not out.exists():
    print(f"PROOF_RESULT: INCONCLUSIVE run_v5_io_gate exit {r.returncode}"); sys.exit(2)
d = json.loads(out.read_text())
ran = [x for x in d['rows'] if 'skipped' not in x]
gcc_bad = [x['name'] for x in ran if x.get('stdout_equals_gcc') is False]
s = (f"{d['exact']}/{d['programs']} token-exact, stdout == reference {d['stdout_ok']}/{d['programs']}, skipped {d['skipped']}, "
     f"gcc mismatches {gcc_bad}, {sum(x['tokens'] for x in ran)} tokens, args {' '.join(args)}")
ok = d['programs'] and d['exact'] == d['programs'] == d['stdout_ok'] and not d['skipped'] and not gcc_bad
print(("PROOF_RESULT: PROVEN TEST PASS " if ok else "PROOF_RESULT: REFUTED ") + s); sys.exit(0 if ok else 1)
