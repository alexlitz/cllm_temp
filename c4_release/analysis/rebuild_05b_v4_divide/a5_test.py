"""TEST wrapper: A5 summation-order measurement (proof_05b_step/p05b_coo_locate.py) on a given export;
PASS iff every order has 0 wrong teacher-forced positions on the 34-program divmod gate.
  python a5_test.py NPZ"""
import json, re, subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent
r = subprocess.run([sys.executable, str(here / "on_weights.py"), sys.argv[1], "proof_05b_step/p05b_coo_locate.py",
                    "--orders", "csr,coo,coo_rev", "--threads", "2"], capture_output=True, text=True)
print(r.stdout[-4000:]); print(r.stderr[-2000:], file=sys.stderr)
line = [l for l in r.stdout.splitlines() if l.startswith("PROOF_RESULT")][-1]
d = json.loads(line.split("wrong positions by order ", 1)[1])
sha = re.search(r"state-dict sha256 (\w+)", r.stdout).group(1)
if all(v[0] == 0 for v in d.values()):
    print(f"PROOF_RESULT: PROVEN TEST PASS A5 orders {sorted(d)}: 0 wrong teacher-forced positions on the 34-program divmod gate (weights {sha[:8]})")
    sys.exit(0)
print(f"PROOF_RESULT: REFUTED A5 orders wrong positions {d} (weights {sha[:8]})"); sys.exit(1)
