"""Run several p05b_units.py units in sequence; PROVEN only if every unit is PROVEN.

  python p05b_units_batch.py --contexts 1 carryk:imm:2 carryk:imm:3 ... reg:imm:1 ...
"""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
args = sys.argv[1:]
ctx = "1"
if args[:1] == ["--contexts"]:
    ctx, args = args[1], args[2:]
lines = []
for u in args:
    p = subprocess.run([sys.executable, str(HERE / "p05b_units.py"), "--unit", u,
                        "--contexts", ctx], capture_output=True, text=True)
    res = [l for l in p.stdout.splitlines() if l.startswith("PROOF_RESULT:")]
    line = res[-1] if res else "PROOF_RESULT: INCONCLUSIVE no result line (%s)" % p.stderr[-300:]
    print(u, "->", line, flush=True)
    lines.append((u, line))
    if "PROVEN" not in line.split()[1]:
        print("PROOF_RESULT: %s batch stopped at %s: %s" % (
            "REFUTED" if "REFUTED" in line else "INCONCLUSIVE", u, line[14:600]))
        sys.exit(1)
print("PROOF_RESULT: PROVEN batch of %d units (%s), each conditional on H_ROW/H_NOM, %s "
      "reference context(s)" % (len(lines), " ".join(u for u, _ in lines), ctx))
