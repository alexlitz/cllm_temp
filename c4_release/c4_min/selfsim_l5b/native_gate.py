"""native_gate.py -- S0 / S2 gates for the L5b forward, native (gcc) builds.
*[draft -- AI-written, pending review]*

For every corpus program: the reference token stream (0.5B reference VM + frame codec), the
NAMED forward on hardware floats (hw build = S0 reference) and on soft floats (soft build =
the c4 program's arithmetic) are run; checks
  S0: hw tokens == reference tokens (== the shipped evaluator's, which is gated == reference);
  S2: soft tokens == hw tokens and the fnv64 hash of EVERY sublayer residual of EVERY row is
      equal (bit for bit, all D lanes, all rows).

    python native_gate.py --kind fp64 --corpus 1096 --shard 0/2 --out results/x.json [--no-soft]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "c4_release"))
sys.path.insert(0, str(ROOT / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "c4_release/tests"))


def run_bin(exe, prompt, mx):
    inp = f"{len(prompt)} {mx}\n" + " ".join(str(t) for t in prompt) + "\n"
    out = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout
    lines = out.split("\n")
    e = [int(x) for x in lines[0].split()[1:]]
    return e[1:1 + e[0]], lines[1].split()[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--corpus", default="88")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--ids", default="")
    ap.add_argument("--no-soft", action="store_true")
    ap.add_argument("--cape", type=int, default=400000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as R
    from c4_min.minparam_frames.validate_corpus import programs
    from c4_min.selfsim_l5b import build_native as B
    hw = B.build(a.kind, "hw", cape=a.cape, outdir=f"/tmp/l5b_build_{a.kind}_{a.cape}")
    soft = None if a.no_soft else B.build(a.kind, "soft", cape=a.cape, outdir=f"/tmp/l5b_build_{a.kind}_{a.cape}")
    k, n = map(int, a.shard.split("/"))
    ids = set(int(x) for x in a.ids.split(",")) if a.ids else None
    res = dict(kind=a.kind, corpus=a.corpus, shard=a.shard, programs=[], tokens=0, s0_pass=0,
               s2_pass=0, skipped=0, soft=not a.no_soft)
    t0 = time.time()
    done = {}
    if a.out.exists():                       # resume
        old = json.loads(a.out.read_text())
        for p in old["programs"]:
            done[p["id"]] = p
    for i, (pid, desc, exp_exit, code, reasons) in enumerate(programs(a.corpus)):
        if i % n != k or (ids and pid not in ids):
            continue
        if code is None or reasons:
            res["skipped"] += 1
            continue
        if pid in done:
            rec = done[pid]
        else:
            ref, exp = R.reference_tokens(code, max_steps=200000)
            prompt = [t - C.VBASE for t in C.build_prompt(code)]
            explocal = [t - C.VBASE for t in exp]
            mx = len(explocal) + 35
            te = time.time()
            eh, hh = run_bin(hw, prompt, mx)
            rec = dict(id=pid, desc=desc, steps=ref["steps"], tokens=len(explocal),
                       s0=eh == explocal, hw_s=round(time.time() - te, 2))
            if soft is not None:
                te = time.time()
                es, hs = run_bin(soft, prompt, mx)
                rec.update(s2=(es == eh and hs == hh), hash=hh, soft_s=round(time.time() - te, 2))
        res["programs"].append(rec)
        res["tokens"] += rec["tokens"]
        res["s0_pass"] += rec["s0"]
        res["s2_pass"] += rec.get("s2", False)
        if len(res["programs"]) % 10 == 0:
            res["wall_s"] = round(time.time() - t0, 1)
            a.out.write_text(json.dumps(res, indent=0))
            print(json.dumps({k_: res[k_] for k_ in ("tokens", "s0_pass", "s2_pass", "skipped")}),
                  len(res["programs"]), flush=True)
    res["wall_s"] = round(time.time() - t0, 1)
    res["n"] = len(res["programs"])
    a.out.write_text(json.dumps(res, indent=0))
    print("DONE", json.dumps({k_: res[k_] for k_ in ("n", "tokens", "s0_pass", "s2_pass", "skipped", "wall_s")}))


if __name__ == "__main__":
    main()
