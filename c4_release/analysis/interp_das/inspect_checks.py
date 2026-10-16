#!/usr/bin/env python3
"""inspect_checks.py — list the Makelov-check false positives / misses by case."""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_report import load, cls  # noqa

RES = os.path.join(HERE, "results")
rows = load(os.path.join(RES, "das_runs.jsonl"))
fx = load(os.path.join(RES, "das_runs_xorfix.jsonl"))
keys = {(r["m"], r["var"]) for r in fx}
rows = [r for r in rows if (r["m"], r["var"]) not in keys] + fx
L = [r for r in rows if "error" not in r and r["kind"] in ("lm", "adam", "designed") and cls(r.get("gt_label")) in ("F", "I")]
for chk in ("C1_flag", "C2_flag", "C2c_flag"):
    fp = collections.Counter((r["m"], r["var"], f"{r['site'][0]}{r['site'][1]}", r["kind"]) for r in L
                             if cls(r["gt_label"]) == "F" and r.get(chk))
    fn = collections.Counter((r["m"], r["var"], f"{r['site'][0]}{r['site'][1]}", r["gt_label"]) for r in L
                             if cls(r["gt_label"]) == "I" and not r.get(chk))
    print(f"== {chk}: false positives (faithful flagged): {dict(fp)}")
    print(f"   misses (illusion unflagged): {dict(fn)}")
