#!/usr/bin/env python3
"""heldout32.py — fresh random single steps (seeded state draws never used in training)
on the TRAINED fp32 twin machine vs the SHIPPED Fp32LimbFullISAVM step.  BATTERY (TEST).
*[draft — AI-written, pending review]*

    python heldout32.py --theta results/rung1fp32_masked_seed0.json --n 20000 --seed 5000
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin32 as T  # noqa: E402
import teacher32 as TE  # noqa: E402
from c4vm_minflop_fp32 import isa  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--theta", required=True)
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--seed", type=int, default=5000)
ap.add_argument("--chunk", type=int, default=4000)
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
rep = json.load(open(args.theta))
mask = json.load(open(os.path.join(HERE, "results", "route_mask32.json"))) \
    if rep.get("arm", "masked") == "masked" else None
VM = T.make_trained_vm_class({k: np.asarray(v) for k, v in rep["theta"].items()}, mask)
rng = np.random.default_rng(args.seed)
ok_n, tot, bad_ops = 0, 0, {}
for _ in range(0, args.n, args.chunk):
    S = TE.random_states(args.chunk, rng)
    ok = TE.compare(TE.run_one(VM, S), TE.teacher(S))
    ok_n += int(ok.sum()); tot += len(ok)
    for o in S["op"][~ok]:
        bad_ops[isa.NAMES.get(int(o))] = bad_ops.get(isa.NAMES.get(int(o)), 0) + 1
print(json.dumps(dict(exact=ok_n, total=tot, bad_ops=bad_ops)))
if ok_n == tot:
    print(f"PROOF_RESULT: PROVEN {ok_n}/{tot} held-out random single steps equal to the shipped fp32 step (BATTERY, seed {args.seed})")
    raise SystemExit(0)
print(f"PROOF_RESULT: REFUTED {ok_n}/{tot} exact; failing ops {bad_ops}")
raise SystemExit(1)
