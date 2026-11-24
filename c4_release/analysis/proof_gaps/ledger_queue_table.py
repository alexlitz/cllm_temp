#!/usr/bin/env python3
"""ledger_queue_table.py — print the proof-queue verdicts as a markdown table for
docs/PROOF_LEDGER_2026_11_23.md (one row per job; done/, running/, pending/).

    python analysis/proof_gaps/ledger_queue_table.py [--prefix gaps-] [--counts]
"""
import glob, json, os, sys
from collections import Counter

Q = os.path.expanduser("~/c4_runs/proof_queue")
pre = sys.argv[sys.argv.index("--prefix") + 1] if "--prefix" in sys.argv else ""
rows, cnt = [], Counter()
for state in ("done", "running", "pending"):
    for f in sorted(glob.glob(os.path.join(Q, state, pre + "*.json"))):
        try:
            d = json.load(open(f))
        except Exception:                                    # noqa: BLE001
            continue
        v = d.get("verdict", state.upper()) if state == "done" else state.upper()
        cnt[(d.get("target", "?"), v)] += 1
        det = (d.get("detail") or d.get("claim") or "").replace("|", "/").replace("\n", " ")
        rows.append(f"| `{d.get('id')}` | {d.get('target', '?')} | {d.get('method', '?')} | **{v}** | "
                    f"{d.get('wall_s', '')} | {det[:160]} |")
if "--counts" in sys.argv:
    for (t, v), n in sorted(cnt.items()):
        print(f"| {t} | {v} | {n} |")
else:
    print("| job id | target | method | verdict | wall s | detail / claim (truncated) |")
    print("|---|---|---|---|---|---|")
    print("\n".join(rows))
