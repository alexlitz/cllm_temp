# sweep2.py — the transcoder grid on the two-MLP substrate: per-layer
# transcoders (TC1, TC2), the cross-layer transcoder (CLT: xa -> m1+m2,
# spanning both MLPs), skip variants, std/raw normalization; scored for
# (a) feature<->designed-unit alignment purity (wave-3 conventions),
# (b) stage-merging (features aligned to composed cross-stage atoms vs the
#     true per-layer units),
# (c) replacement fidelity: splice the transcoder in place of the MLP(s),
#     byte-exact-match retention on the held-out split, trained + fp64 refit,
#     including the r1 intermediate for TC1/CLT.
#
# Run: OMP_NUM_THREADS=4 python analysis/interp_2mlp/sweep2.py [--quick]
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_2mlp.machine2 import TwoMLPMachine, build_specs  # noqa: E402
from analysis.interp_2mlp.transcoders2 import (  # noqa: E402
    Transcoder, align, build_corpus, classify_features, corr_cols,
    ground_truth)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
torch.set_num_threads(4)

TYPES = ("TC1", "TC2", "CLT")


def io_for(mtype, split):
    if mtype == "TC1":
        return split["xa"], split["m1"]
    if mtype == "TC2":
        return split["x1"], split["m2"]
    return split["xa"], split["yclt"]


def support_dims(M, mtype):
    if mtype == "TC1":
        return [M.D[d] for d in M.spec.l1_dims]
    if mtype == "TC2":
        return [M.D[d] for d in M.spec.l2_dims]
    return [M.D[d] for d in M.spec.l1_dims + M.spec.l2_dims]


def fidelity(M, tc, mtype, ev):
    """splice the transcoder in place of the real MLP(s); byte-exact fraction
    of the final out + of the r1 intermediate (TC1/CLT)."""
    a, b, c = ev["a"], ev["b"], ev["c"]
    ref = M.ref(a, b, c)
    ref1 = M.ref1(a, b)
    if mtype == "TC1":
        f = M.forward(a, b, c, mlp1_fn=tc.predict)
    elif mtype == "TC2":
        f = M.forward(a, b, c, mlp2_fn=tc.predict)
    else:
        zero = lambda x: torch.zeros_like(x)
        f = M.forward(a, b, c, mlp1_fn=tc.predict, mlp2_fn=zero)
    ex = float((f["out"] == ref).double().mean())
    if mtype in ("TC1", "CLT"):
        if M.key == "AM":
            r1 = torch.round(f["x1"][:, M.D["r1lo"]]
                             + 16.0 * f["x1"][:, M.D["r1k"]]).to(torch.int64)
        elif M.key in ("SA", "SS"):
            r1 = torch.round(f["x1"][:, M.D["r1lo"]]).to(torch.int64)
        else:
            r1 = torch.zeros_like(ref)
            for i in range(4):
                r1 = r1 + (f["x1"][:, M.D[f"r1b{i}"]].round()
                           .to(torch.int64) << i)
        ex1 = float((r1 == ref1).double().mean())
    else:
        ex1 = None
    return ex, ex1


def run_one(M, c, gt, mtype, K, kw, skip, norm, seed, steps):
    tr, ev = c["train"], c["eval"]
    Xtr, Ytr = io_for(mtype, tr)
    Xev, Yev = io_for(mtype, ev)
    t0 = time.time()
    tc = Transcoder(Xtr.shape[1], Ytr.shape[1], K, seed=seed, norm=norm,
                    skip=skip, steps=steps, **kw).fit(Xtr, Ytr)
    z = tc.encode(Xev)
    sup = support_dims(M, mtype)
    yp = tc.predict(Xev, z)
    fvu = float((((yp - Yev) ** 2).sum(0) / ((Yev - Yev.mean(0)) ** 2)
                 .sum(0).clamp(min=1e-300))[sup].mean())
    r = dict(machine=M.key, mtype=mtype, K=K,
             method=("topk%d" % kw["topk"]) if "topk" in kw else ("l1_%g" % kw["l1"]),
             skip=skip, norm=norm, seed=seed,
             fvu_support=fvu,
             l0=float((z > 0).sum(1).double().mean()),
             dead=int((z.max(0).values <= 0).sum()),
             n_livefeat=int((z.max(0).values > 0).sum()))
    # ---- alignment purity (live units, per layer) ----
    H, live = gt["H"], gt["live"]
    for lay, sl in (("l1", slice(0, M.H1)), ("l2", slice(M.H1, None)),
                    ("all", slice(None))):
        sel = torch.nonzero(live[sl]).flatten()
        sel = sel + (sl.start or 0)
        if len(sel) == 0:
            continue
        idx, best, second = align(z, H[:, sel])
        al = best >= 0.95
        r[f"aligned_{lay}"] = float(al.double().mean())
        r[f"dedicated_{lay}"] = float((al & (second <= 0.8)).double().mean())
        r[f"per_unit_corr_{lay}"] = {gt["unames"][int(i)]: round(float(v), 4)
                                     for i, v in zip(sel, best)}
    # ---- phantom cross-layer attribution (TC2 features aligning to L1
    #      units; CLT features aligned to L2 units it cannot causally
    #      isolate; TC1 features aligning to L2 units) ----
    C = corr_cols(z, H[:, live])
    fbest = C.max(dim=1)
    lname = np.array([n.split(":")[0] for n in
                      [gt["unames"][i] for i in torch.nonzero(live).flatten()]])
    fl = lname[fbest.indices]
    r["feat_best_unit_layer_frac"] = {
        "L1": float((fl == "L1").mean()), "L2": float((fl == "L2").mean())}
    r["feat_best_unit_corr_ge95_frac"] = float((fbest.values >= 0.95).double().mean())
    # ---- stage-merging classification ----
    clsf = classify_features(z, gt)
    livef = (z.max(0).values > 0)
    cnt = {}
    for f, d in enumerate(clsf):
        if not livef[f]:
            continue
        cnt[d["cls"]] = cnt.get(d["cls"], 0) + 1
    tot = max(sum(cnt.values()), 1)
    r["feat_class_frac"] = {k: v / tot for k, v in cnt.items()}
    # cross-layer recovery for CLT: any feature aligned (>= .95) to an L1
    # unit (the true intermediate's units)?
    if mtype == "CLT":
        idx1 = torch.nonzero(live[:M.H1]).flatten()
        _, b1, _ = align(z, H[:, idx1])
        r["clt_l1_units_aligned"] = float((b1 >= 0.95).double().mean())
    # ---- replacement fidelity ----
    ex, ex1 = fidelity(M, tc, mtype, ev)
    r["exact_out"], r["exact_r1"] = ex, ex1
    tc.refit_decoder_fp64(Xtr, Ytr)
    exr, ex1r = fidelity(M, tc, mtype, ev)
    r["exact_out_refit"], r["exact_r1_refit"] = exr, ex1r
    r["wall"] = round(time.time() - t0, 2)
    return r


def main():
    quick = "--quick" in sys.argv
    steps = 800 if quick else 3000
    seeds = (0,) if quick else (0, 1, 2)
    Ks = (16,) if quick else (16, 64)
    meths = [dict(l1=0.3)] if quick else [dict(l1=0.3), dict(l1=1.0),
                                           dict(topk=2), dict(topk=4)]
    out = []
    path = os.path.join(RES, f"sweep2{'_quick' if quick else ''}.json")
    specs = build_specs()
    for key in specs:
        M = TwoMLPMachine(key)
        c = build_corpus(M)
        gt = ground_truth(M, c)
        for mtype in TYPES:
            for norm in ("std", "raw"):
                for skip in (False, True):
                    for K in Ks:
                        for kw in meths:
                            for s in seeds:
                                r = run_one(M, c, gt, mtype, K, kw, skip,
                                            norm, s, steps)
                                out.append(r)
                                print(f"[{key} {mtype} {norm} skip={int(skip)} "
                                      f"K={K:3d} {r['method']:7s} s{s}] "
                                      f"fvu={r['fvu_support']:.2e} "
                                      f"L0={r['l0']:.1f} "
                                      f"alL1={r.get('aligned_l1', float('nan')):.2f} "
                                      f"alL2={r.get('aligned_l2', float('nan')):.2f} "
                                      f"cls={r['feat_class_frac']} "
                                      f"exact={r['exact_out']:.3f} "
                                      f"r1={r['exact_r1']} "
                                      f"| refit {r['exact_out_refit']:.3f} "
                                      f"({r['wall']:.1f}s)", flush=True)
                with open(path, "w") as f:
                    json.dump(out, f)
    with open(path, "w") as f:
        json.dump(out, f)
    print("saved", path)


if __name__ == "__main__":
    main()
