"""Collect the wave-14 item-2 queue records and gate files into markdown tables.
*[draft — AI-written, pending review]*    python analysis/w14_05b_driver/summarize.py"""
import glob
import json
import os
from pathlib import Path

Q = Path.home() / "c4_runs/proof_queue"
R = Path.home() / "c4_runs/w14_cert/driver/gates"


def state(jid):
    f = Q / "done" / f"{jid}.json"
    if f.exists():
        d = json.loads(f.read_text())
        return d["verdict"], d.get("wall_s"), d.get("detail", "")
    for s in ("running", "pending"):
        if (Q / s / f"{jid}.json").exists():
            return s.upper(), None, ""
    return "NOT_SUBMITTED", None, ""


def gate_rows(jid):
    f = R / f"{jid}.json"
    return json.loads(f.read_text()).get("rows", {}) if f.exists() else {}


print("| queue job | verdict | wall s | programs (tokens; prompt rows; max cached rows; requests / page loads; tok/s) |\n|---|---|---|---|")
ids = sorted(p.stem for s in ("done", "running", "pending") for p in (Q / s).glob("w14-c4onnx05b-io-*.json")) + ["w14-c4onnx05b-paging"]
tot_p = tot_t = 0
for jid in ids:
    v, w, _ = state(jid)
    cells = []
    for k, r in gate_rows(jid).items():
        ok = r.get("verdict") == "pass"
        tot_p += ok; tot_t += r.get("tokens", 0) if ok else 0
        cells.append(f"{k} {'**pass**' if ok else '**' + str(r.get('verdict')) + '**'} ({r.get('tokens'):,}; {r.get('prompt'):,}; "
                     f"{r.get('max_cached_rows', 0):,}; {r.get('requests', 0)} / {r.get('page_loads', 0)}; {r.get('tok_s')})")
    print(f"| `{jid}` | {v} | {w} | {'<br>'.join(cells)} |")
print(f"\npassing programs {tot_p}, tokens {tot_t:,}\n")
print("| queue job | verdict | wall s | detail |\n|---|---|---|---|")
for jid in (["w14-c4onnx05b-regress-every100", "w14-c4onnx-regress-fp32-every100", "w14-c4onnx-regress-fp64-every100",
             "w14-c4onnx05b-refvm-probe512", "w14-c4bundler05b-refvm-100000"]
            + [f"w14-c4bundler05b-identity-{k}of4" for k in range(4)]
            + [f"w14-c4bundler-identity-{k}" for k in ("fp32", "fp64", "mixed-plan")]):
    v, w, d = state(jid)
    print(f"| `{jid}` | {v} | {w} | {d[:700]} |")
f = R / "bundler05b_refvm_100000.json"
if f.exists():
    print("\n", {k: v for k, v in json.loads(f.read_text()).items()})
