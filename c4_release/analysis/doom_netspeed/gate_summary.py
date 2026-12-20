#!/usr/bin/env python3
"""summary of the round-4 gate result files (results4/gates).  *[draft -- AI-written, pending review]*"""
import collections
import glob
import json
import os

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results4", "gates")
tot = collections.Counter()
ctl = {}
for f in sorted(glob.glob(f"{here}/gate_v6_*.json")):
    j = json.load(open(f))
    rows = list(j["rows"].values())
    key = (j["kind"], j["dev"], "retry" in j["ev"])
    tot[key + ("progs",)] += len(rows)
    tot[key + ("pass",)] += sum(r.get("verdict") == "pass" for r in rows)
    tot[key + ("toks",)] += sum(r.get("tokens", 0) for r in rows)
    if "controls" in j:
        ctl[os.path.basename(f)] = {k: v["caught"] for k, v in j["controls"].items()}
for k in sorted(set(x[:3] for x in tot)):
    print(k, tot[k + ("pass",)], "/", tot[k + ("progs",)], "programs, tokens", tot[k + ("toks",)])
for k, v in ctl.items():
    print(k, v)
for f in sorted(glob.glob(f"{here}/merge_*.json")):
    j = json.load(open(f))
    rq = j["requests"]
    print(os.path.basename(f), "pass" if j.get("pass") else "fail", len(rq), "requests",
          [r.get("merge_violation") for r in rq if r.get("merge_violation")],
          "residual_equal", all(r.get("residual_equal") for r in rq if "residual_equal" in r))
