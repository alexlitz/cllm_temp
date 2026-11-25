"""TEST-job wrapper: run c4_min.run_vm_divmod_battery (genuine token loop, every emitted token vs
the reference VM) with the given args, then summarise its JSONL.  Prints
PROOF_RESULT: PROVEN (= TEST PASS) iff every program of the requested slice passed on the
expected weights, REFUTED with the first failure otherwise.

  python battery_test.py --expect-sha 54cb882d -- --set battery --n-uniform 2000 ... --out X.jsonl
"""
import json, os, subprocess, sys
from pathlib import Path
i = sys.argv.index('--')
mine, rest = sys.argv[1:i], sys.argv[i + 1:]
expect = mine[mine.index('--expect-sha') + 1]
out = Path(rest[rest.index('--out') + 1])
env = dict(os.environ, PYTHONHASHSEED='0')
root = Path(__file__).resolve().parents[2]
r = subprocess.run([sys.executable, '-m', 'c4_min.run_vm_divmod_battery'] + rest, cwd=root, env=env)
rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
hdr = [x for x in rows if x.get('kind') == 'header']
sh = {}
for x in rows:
    if x.get('kind') == 'shard':
        sh[x['shard_start']] = x
progs = sum(x['programs'] for x in sh.values()); passed = sum(x['passed'] for x in sh.values())
fails = [f for x in sh.values() for f in x['fails']]
shas = {h['state_dict_sha256'] for h in hdr}; divs = {h.get('divide') for h in hdr}
sl = hdr[-1]['slice'] if hdr else None
want_pairs = (sl[1] - sl[0]) if sl else -1
ok = (r.returncode == 0 and shas and all(s.startswith(expect) for s in shas) and not fails
      and progs == 2 * want_pairs)
desc = f"{passed}/{progs} programs (slice {sl}, set {hdr[-1]['set'] if hdr else '?'}, weights {sorted(shas)}, divide {sorted(divs)})"
if ok:
    print(f"PROOF_RESULT: PROVEN TEST PASS {desc}: every emitted token equals the reference VM")
    sys.exit(0)
print(f"PROOF_RESULT: REFUTED {desc}; first failure {fails[0] if fails else 'none'} rc={r.returncode}")
sys.exit(1)
