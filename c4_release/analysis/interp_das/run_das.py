#!/usr/bin/env python3
"""run_das.py — experiment 1 (DAS recovery per variable x site) + 2b (does
unrestricted DAS converge to illusions?) + the linear-probe comparison.

For every (machine, variable, site): the DESIGNED subspace (ground truth) is
evaluated, then DAS is trained from random init with
  * LM   (Levenberg-Marquardt on the DAS least-squares objective), 5 seeds,
  * Adam (the standard DAS optimiser, log-decayed LR), 3 seeds,
  * LM in the 'whole' (natural-unit) geometry, 3 seeds, on a subset,
and every learned subspace is scored with the exact mechanism attribution and
the Makelov checks (das.evaluate_subspace).  A linear probe is fit at the same
site for the availability-vs-use comparison.

    PYTHONHASHSEED=0 python analysis/interp_das/run_das.py --workers 6
Writes results/das_runs.jsonl (one JSON per run) — summarised by make_report.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


def r_sites(n):
    return [("r", s) for s in range(n + 1)]


# (machine, var, dist, sites, ks, whole_geometry?)
def job_specs():
    J = []
    add = r_sites(5)
    J += [("ADD_ripple", "c1", "uniform", add, [1], True),
          ("ADD_ripple", "c2", "uniform", add, [1], False),
          ("ADD_whole", "c1", "uniform", r_sites(2), [1], True)]
    mh = r_sites(5) + [("h", 1)]
    J += [("MUL_half_orig", "p_lh", "uniform", mh, [1], True),
          ("MUL_half_orig", "cross", "uniform", mh, [1], False),
          ("MUL_half_lean", "p_lh", "uniform", [("r", 1), ("h", 1), ("r", 2), ("r", 3)], [1], False),
          ("MUL_half_orig", "pp01", "uniform", [("r", 1), ("h", 1), ("r", 2), ("r", 3)], [1], False),
          ("MUL_school_orig", "pp01", "uniform", [("r", 1), ("h", 1), ("r", 2), ("r", 3)], [1], False),
          ("MUL_school_orig", "p_lh", "uniform", [("r", 1), ("h", 1), ("r", 2), ("r", 3)], [1], False)]
    dv = r_sites(8)
    J += [("DIV_magic", "recip", "uniform_b1", dv, [1], False),
          ("DIV_magic", "q0", "uniform_b1", dv, [1], False),
          ("DIV_magic", "corr", "div_targeted", dv, [1, 2], True),
          ("DIV_fold", "corr", "uniform_b1", dv, [1, 2], False),
          ("DIV_fold", "q0", "uniform_b1", [("r", 3), ("r", 4), ("r", 5)], [1], False)]
    xs = r_sites(4) + [("h", 1)]
    J += [("XOR_orig", "p0", "uniform", xs, [1], True),
          ("XOR_orig", "r0", "uniform", xs, [1, 2], False),
          ("XOR_orig", "p13", "uniform", xs, [1], False),
          ("XOR_orig", "r13", "uniform", xs, [1], False),
          ("XOR_orig", "b_nib0", "uniform", xs, [4], False),
          ("XOR_lean", "p0", "uniform", [("h", 1), ("r", 2)], [1], False)]
    J += [("CMP_EQ", "eq", "cmp", r_sites(4) + [("h", 2)], [1], True)]
    return J


def expand(seeds_lm=5, seeds_adam=3, seeds_whole=3):
    jobs = []
    for (mn, var, dist, sites, ks, whole) in job_specs():
        for site in sites:
            for k in ks:
                jobs.append(dict(kind="designed", m=mn, var=var, dist=dist, site=site, k=k, geo="norm"))
                jobs.append(dict(kind="probe", m=mn, var=var, dist=dist, site=site, k=k, geo="norm"))
                for s in range(seeds_lm):
                    jobs.append(dict(kind="lm", m=mn, var=var, dist=dist, site=site, k=k, geo="norm", seed=s))
                for s in range(seeds_adam):
                    jobs.append(dict(kind="adam", m=mn, var=var, dist=dist, site=site, k=k, geo="norm", seed=s))
                if whole:
                    jobs.append(dict(kind="designed", m=mn, var=var, dist=dist, site=site, k=k, geo="whole"))
                    for s in range(seeds_whole):
                        jobs.append(dict(kind="lm", m=mn, var=var, dist=dist, site=site, k=k, geo="whole", seed=s))
    return jobs


_CACHE = {}


def _data(mn, var, dist, site):
    import hlm, das
    key = (mn, var, dist, site)
    if key not in _CACHE:
        m = hlm.MACHINES[mn]()
        V = hlm.make_vars(fold=mn.endswith("fold"))
        tr = das.SiteData(m, site, V[var], dist, 4096, 1)
        te = das.SiteData(m, site, V[var], dist, 4096, 2)
        _CACHE.clear()
        _CACHE[key] = (m, tr, te)
    return _CACHE[key]


def probe(m, site, tr, te, var_obj, geo):
    import numpy as np
    import torch
    from das import site_g
    from sklearn.linear_model import LogisticRegression, Ridge
    g = site_g(m, site, geo)
    Xtr = (tr.Xb * g).numpy(); Xte = (te.Xb * g).numpy()
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    ytr = tr.vb.numpy(); yte = te.vb.numpy()
    if var_obj.kind == "cat":
        if len(np.unique(ytr)) < 2:
            return {"probe": "logistic", "acc": 1.0, "note": "constant variable"}
        clf = LogisticRegression(max_iter=3000, C=1.0)
        clf.fit(Xtr, ytr)
        maj = float(np.mean(yte == np.bincount(ytr.astype(int) - ytr.min().astype(int)).argmax() + ytr.min()))
        return {"probe": "logistic", "acc": float(clf.score(Xte, yte)), "majority": maj}
    ytr = ytr.astype(np.float64); yte = yte.astype(np.float64)
    ym, ys = ytr.mean(), ytr.std() or 1.0
    reg = Ridge(alpha=1e-6).fit(Xtr, (ytr - ym) / ys)
    pred = reg.predict(Xte) * ys + ym
    r2 = 1.0 - float(((pred - yte) ** 2).sum() / ((yte - yte.mean()) ** 2).sum())
    return {"probe": "ridge", "r2": r2}


def run_job(job):
    import torch
    torch.set_num_threads(int(os.environ.get("DAS_THREADS", "2")))
    import hlm, das
    t = time.time()
    try:
        site = tuple(job["site"])
        m, tr, te = _data(job["m"], job["var"], job["dist"], site)
        out = dict(job)
        if job["kind"] == "probe":
            V = hlm.make_vars(fold=job["m"].endswith("fold"))
            out.update(probe(m, site, tr, te, V[job["var"]], job["geo"]))
        elif job["kind"] == "designed":
            Q = das.designed_basis(m, site, job["var"], job["k"])
            if Q is None:
                out["absent"] = True
                out["floor"] = float((te.base_out == te.cf).double().mean())
            else:
                out.update(das.evaluate_subspace(m, site, te, Q.T, job["geo"], job["var"]))
        else:
            uw = hlm.unwrap_target(m.name, job["var"]) if job.get("unwrap") else None
            if job["kind"] == "lm":
                U, hist = das.train_das_lm(m, site, tr, job["k"], job["seed"], job["geo"], unwrap=uw)
                out["train_cost"] = hist[-1]; out["iters"] = len(hist)
            else:
                U, hist = das.train_das(m, site, tr, job["k"], job["seed"], job["geo"], unwrap=uw)
            out.update(das.evaluate_subspace(m, site, te, U, job["geo"], job["var"]))
            out["U_top"] = _top(m, site, U)
        out["sec"] = time.time() - t
        return out
    except Exception as e:
        return dict(job, error=repr(e), tb=traceback.format_exc()[-1500:])


def _top(m, site, U, n=6):
    from das import site_names
    names = site_names(m, site)
    e = (U ** 2).sum(0)
    idx = sorted(range(len(names)), key=lambda i: -float(e[i]))[:n]
    return [(names[i], float(e[i]) / U.shape[0]) for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(RES, "das_runs.jsonl"))
    ap.add_argument("--filter", default="", help="comma-separated machine:var substrings")
    ap.add_argument("--unwrap", action="store_true",
                    help="MUL diagnostic: train on the unwrapped (pre-mask) target; IIA still on the masked output")
    a = ap.parse_args()
    jobs = expand()
    if a.filter:
        fs = a.filter.split(",")
        jobs = [j for j in jobs if any(f in j["m"] + ":" + j["var"] for f in fs)]
    if a.unwrap:
        jobs = [dict(j, unwrap=True) for j in jobs if j["kind"] in ("lm", "adam") and j["geo"] == "norm"]
    # group jobs by data key so each worker reuses its cache
    jobs.sort(key=lambda j: (j["m"], j["var"], j["dist"], j["site"]))
    print(f"{len(jobs)} jobs", flush=True)
    import multiprocessing as mp
    t0 = time.time()
    n = 0
    with mp.get_context("fork").Pool(a.workers) as pool, open(a.out, "w") as f:
        for res in pool.imap(run_job, jobs, chunksize=8):
            f.write(json.dumps(res, default=float) + "\n")
            f.flush()
            n += 1
            if n % 50 == 0:
                print(f"{n}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
            if "error" in res:
                print("ERR", res["m"], res["var"], res["site"], res["kind"], res["error"], flush=True)
    print(f"done {n} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
