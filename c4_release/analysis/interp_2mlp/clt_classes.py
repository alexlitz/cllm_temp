# clt_classes.py — finer CLT feature classification over the full CLT grid
# (same configs/seeds as sweep2.py): unit / group / operand (raw a, b, c
# passthrough atoms) / composed (cross-stage products: a*c, r1*c, ...).
# Writes results/clt_classes.json.
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_2mlp.machine2 import TwoMLPMachine, build_specs  # noqa: E402
from analysis.interp_2mlp.transcoders2 import (  # noqa: E402
    Transcoder, build_corpus, classify_features, corr_cols, ground_truth,
    io_for)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
torch.set_num_threads(4)

OPERANDS = {"a", "b", "c"}


def main():
    out = {}
    for key in build_specs():
        M = TwoMLPMachine(key)
        c = build_corpus(M)
        gt = ground_truth(M, c)
        tr = c["train"]
        Xtr, Ytr = io_for("CLT", tr)
        Xev, _ = io_for("CLT", c["eval"])
        fracs = defaultdict(list)
        tops = Counter()
        for norm in ("std", "raw"):
            for skip in (False, True):
                for K in (16, 64):
                    for kw in (dict(l1=0.3), dict(l1=1.0), dict(topk=2),
                               dict(topk=4)):
                        for s in (0, 1, 2):
                            tc = Transcoder(Xtr.shape[1], Ytr.shape[1], K,
                                            seed=s, norm=norm, skip=skip,
                                            steps=3000, **kw).fit(Xtr, Ytr)
                            z = tc.encode(Xev)
                            livef = z.max(0).values > 0
                            clsf = classify_features(z, gt)
                            cnt = Counter()
                            for f, dcl in enumerate(clsf):
                                if not livef[f]:
                                    continue
                                cl = dcl["cls"]
                                if cl == "merged":
                                    # split raw-operand atoms from composed
                                    if dcl["target"] in OPERANDS:
                                        cl = "operand"
                                    else:
                                        cl = "composed"
                                cnt[cl] += 1
                                tops[(cl, dcl["target"])] += 1
                            tot = max(sum(cnt.values()), 1)
                            for cl in ("unit", "group", "operand", "composed"):
                                fracs[cl].append(cnt.get(cl, 0) / tot)
        out[key] = dict(
            frac={cl: dict(mean=round(float(np.mean(v)), 4),
                           max=round(float(np.max(v)), 4)) for cl, v in
                  fracs.items()},
            top_targets=[[cl, t, n] for (cl, t), n in tops.most_common(10)])
        print(key, out[key]["frac"], flush=True)
    with open(os.path.join(RES, "clt_classes.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("saved")


if __name__ == "__main__":
    main()
