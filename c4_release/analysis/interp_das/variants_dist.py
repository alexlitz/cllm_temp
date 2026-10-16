#!/usr/bin/env python3
"""variants_dist.py — experiments 3 (same-function algorithm variants) and
4 (distribution dependence), plus the data-only 'variance-restricted DAS' remedy.

3. DIV variant pair (both byte-exact, scrub-indistinguishable at function level):
     magic = §555 MAGIC floor, q0 = floor(a·recip), only the +1 correction fires
     fold  = C4_OPT_MAGIC_FOLD (default ON since 01fe25f6), q0 = round(a·recip),
             only the −1 correction fires.
   Each hypothesis H in {magic, fold} is aligned on each machine M (q0 @ r4,
   corr @ r6): designed slot + LM DAS (5 seeds).  The ADD (ripple vs whole) and
   MUL (half-products vs byte schoolbook) pairs come from run_das.py.
4. DIV ±1 correction / recip under uniform vs targeted-adversarial pairs: train
   under each distribution, test under every distribution; fixed reference
   subspaces (designed, dormant flag, null, random, wrong-live) scored likewise.
R. Variance-restricted DAS: U confined to the non-dormant span of the site's
   activations (data-only; excludes Makelov's dormant write channels).

    PYTHONHASHSEED=0 python analysis/interp_das/variants_dist.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch

import hlm
import das
from machines import DT

RES = os.path.join(HERE, "results")


def floor_of(te):
    return float((te.base_out == te.cf).double().mean())


def ev_short(ev):
    return {k: ev[k] for k in ("iia", "floor", "excess", "gt_label", "max_angle_deg", "C1_flag", "C2_flag",
                               "C2c_flag") if k in ev}


# --------------------------------------------------------------------------- #
def exp3_div(out):
    res = []
    for mn in ("DIV_magic", "DIV_fold"):
        m = hlm.MACHINES[mn]()
        for hyp in ("magic", "fold"):
            V = hlm.make_vars(fold=(hyp == "fold"))
            for var, site, k in (("q0", ("r", 4), 1), ("corr", ("r", 6), 2), ("corr", ("r", 6), 1)):
                for dist in ("uniform_b1", "div_targeted"):
                    t = time.time()
                    tr = das.SiteData(m, site, V[var], dist, 4096, 1)
                    te = das.SiteData(m, site, V[var], dist, 4096, 2)
                    g = das.site_g(m, site, "norm")
                    Q = das.designed_basis(m, site, var, k)
                    di = das.iia(m, site, te, Q.T, g)
                    runs = []
                    for s in range(5):
                        U, _ = das.train_das_lm(m, site, tr, k, s, "norm")
                        e = das.evaluate_subspace(m, site, te, U, "norm", var)
                        runs.append(ev_short(e))
                    rec = {"machine": mn, "hypothesis": hyp, "var": var, "site": site, "k": k, "dist": dist,
                           "floor": floor_of(te), "designed_iia": di,
                           "lm_iia": [r_["iia"] for r_ in runs], "lm_labels": [r_["gt_label"] for r_ in runs],
                           "lm_runs": runs}
                    res.append(rec)
                    print(f"[3] {mn:9s} H={hyp:5s} {var:4s} k={k} {dist:12s} floor={rec['floor']:.3f} "
                          f"designed={di:.4f} LM={[round(x, 3) for x in rec['lm_iia']]} ({time.time()-t:.0f}s)",
                          flush=True)
    out["exp3_div_variants"] = res


# --------------------------------------------------------------------------- #
def exp4(out):
    res = []
    cases = [
        ("DIV_magic", "corr", ("r", 6), 1, ("uniform_b1", "div_targeted", "div_corr_balanced_magic"),
         {"designed:inc": [("inc", 1)], "dormant:dec": [("dec", 1)], "null:a(spent)": [("a", 1)],
          "wrong-live:q0": [("q0", 1)]}),
        ("DIV_fold", "corr", ("r", 6), 1, ("uniform_b1", "div_targeted", "div_corr_balanced_fold"),
         {"designed:dec": [("dec", 1)], "dormant:inc": [("inc", 1)], "null:a(spent)": [("a", 1)],
          "wrong-live:q0": [("q0", 1)]}),
        ("DIV_magic", "recip", ("r", 2), 1, ("uniform_b1", "div_targeted", "div_same_a"),
         {"designed:recip": [("recip", 1)], "null:sink-lanes Σw": [(f"w[{j}]", 1) for j in range(8)],
          "wrong-live:a": [("a", 1)]}),
    ]
    for (mn, var, site, k, dists, refs) in cases:
        m = hlm.MACHINES[mn]()
        V = hlm.make_vars(fold=mn.endswith("fold"))
        g = das.site_g(m, site, "norm")
        tests = {d: das.SiteData(m, site, V[var], d, 4096, 2) for d in dists}
        trains = {d: das.SiteData(m, site, V[var], d, 4096, 1) for d in dists}
        rec = {"machine": mn, "var": var, "site": site, "dists": dists,
               "floor": {d: floor_of(tests[d]) for d in dists}, "refs": {}, "trained": []}
        gen = torch.Generator().manual_seed(123)
        rv = torch.randn(1, m.D, dtype=DT, generator=gen); rv = rv / rv.norm()
        allrefs = dict(refs); allrefs["random"] = None
        for nm, cw in allrefs.items():
            U = rv if cw is None else das.subspace_from_coords(m, site, [cw])
            rec["refs"][nm] = {d: das.iia(m, site, tests[d], U, g) for d in dists}
        for dtrain in dists:
            for opt in ("lm", "adam"):
                for s in range(5 if opt == "lm" else 3):
                    if opt == "lm":
                        U, _ = das.train_das_lm(m, site, trains[dtrain], k, s, "norm")
                    else:
                        U, _ = das.train_das(m, site, trains[dtrain], k, s, "norm")
                    evs = {d: das.evaluate_subspace(m, site, tests[d], U, "norm", var, light=True) for d in dists}
                    lab = das.evaluate_subspace(m, site, tests[dtrain], U, "norm", var)["gt_label"]
                    rec["trained"].append({"train": dtrain, "opt": opt, "seed": s, "label_on_train_dist": lab,
                                           "iia": {d: evs[d]["iia"] for d in dists},
                                           "max_angle_deg": evs[dtrain].get("max_angle_deg")})
        res.append(rec)
        print(f"[4] {mn} {var} {site}: floor={rec['floor']}", flush=True)
        for nm, v in rec["refs"].items():
            print(f"     ref {nm:22s} {({d: round(x, 4) for d, x in v.items()})}", flush=True)
        for t_ in rec["trained"]:
            print(f"     train={t_['train']:24s} {t_['opt']:4s} s{t_['seed']} {t_['label_on_train_dist'][:28]:28s} "
                  f"{({d: round(x, 4) for d, x in t_['iia'].items()})}", flush=True)
    out["exp4_distribution"] = res


# --------------------------------------------------------------------------- #
def exp_remedy(out):
    """variance-restricted DAS: confine U to the complement of the data-dormant
    functionals (das.dormant_functionals) — computable without ground truth."""
    res = []
    cases = [("ADD_ripple", "c1", "uniform", s_) for s_ in (("r", 1), ("r", 2), ("r", 5))] + \
            [("MUL_half_orig", "p_lh", "uniform", s_) for s_ in (("r", 2), ("r", 3), ("h", 1))] + \
            [("DIV_magic", "corr", "div_targeted", s_) for s_ in (("r", 6), ("r", 7))] + \
            [("XOR_orig", "r0", "uniform", s_) for s_ in (("r", 2), ("r", 3), ("r", 4))] + \
            [("CMP_EQ", "eq", "cmp", ("r", 3))]
    for (mn, var, dist, site) in cases:
        m = hlm.MACHINES[mn]()
        V = hlm.make_vars(fold=mn.endswith("fold"))
        tr = das.SiteData(m, site, V[var], dist, 4096, 1)
        te = das.SiteData(m, site, V[var], dist, 4096, 2)
        g = das.site_g(m, site, "norm")
        F = das.dormant_functionals(tr.Xb * g)
        d = g.shape[0]
        if F.shape[0]:
            P = torch.eye(d, dtype=DT) - F.T @ torch.linalg.pinv(F @ F.T) @ F
            Uu, S_, _ = torch.linalg.svd(P)
            B = Uu[:, S_ > 0.5]
        else:
            B = torch.eye(d, dtype=DT)
        runs = []
        for s in range(5):
            U, _ = das.train_das_lm(m, site, tr, 1, s, "norm", restrict=B)
            e = das.evaluate_subspace(m, site, te, U, "norm", var)
            runs.append(ev_short(e))
        rec = {"machine": mn, "var": var, "site": site, "n_dormant_functionals": int(F.shape[0]),
               "restricted_dim": int(B.shape[1]), "d": d, "runs": runs}
        res.append(rec)
        print(f"[R] {mn} {var} {site} d={d} keep={B.shape[1]}: "
              f"{[(round(r_['iia'], 3), r_['gt_label'][:30]) for r_ in runs]}", flush=True)
    out["remedy_variance_restricted"] = res


def main():
    torch.set_num_threads(int(os.environ.get("DAS_THREADS", "6")))
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = {}
    if which in ("all", "3"):
        exp3_div(out)
    if which in ("all", "4"):
        exp4(out)
    if which in ("all", "R"):
        exp_remedy(out)
    p = os.path.join(RES, f"variants_dist_{which}.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"[saved] {p}")


if __name__ == "__main__":
    main()
