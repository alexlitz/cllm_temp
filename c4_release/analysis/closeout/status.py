"""Collect queue verdicts for the closeout job ids.  *[draft — AI-written, pending review]*"""
import json, os, glob
Q = os.path.expanduser("~/c4_runs/proof_queue")
IDS = ["close-c4onnx-fp64-sel-c1096-100734", "fmixed-stepcore-z3-plan-r3", "fmixed-stepcore-z3-allfp64-r3",
       "rp-fp64v2-ownforward-array-r2", "sdm-05b-l23-r2", "sdm-05b-gpu-corpus88-r3", "io05b-gpu-gate-neural",
       "io05b-gpu-gate-tool", "rmixed-e1m1-12frames", "v5mul-cif-c88-751", "v5mul-v5cc-cif-c88-751",
       "v5mul-v5cc-cif-c88-775"]
IDS += [f"{t}-recfib-lean-cpu-{p}" for t in ("ogmul", "v4") for p in (727, 730, 735, 741, 746, 749)]
IDS += [f"fmixed-stepcore-z3-{c}-r4-{x}" for c, h in (("plan", "div"), ("allfp64", "mod")) for x in ("no" + h, h + "-ffft", h + "-tf", h + "-tt")]
IDS += [f"onnx05b-v5c-c1096-{i}of12" for i in range(12)] + [f"onnx05b-v5c-c1096-{p}" for p in (728, 732, 734, 737, 743, 745, 747)]
for j in IDS:
    for st in ("done", "running", "pending"):
        p = f"{Q}/{st}/{j}.json"
        if os.path.exists(p):
            d = json.load(open(p))
            print(f"{j:40s} {st:8s} {d.get('verdict','')[:14]:14s} {d.get('wall_s','') or ''!s:8s} {d.get('detail','')[:220]}")
            break
    else:
        print(f"{j:40s} MISSING")
