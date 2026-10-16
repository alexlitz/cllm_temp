#!/usr/bin/env python3
"""illusion.py — experiment 2: the Makelov subspace-patching illusion,
CONSTRUCTED from the known causal structure and measured exactly.

A constructed illusion is a 1-D subspace in span{r, w} (r ⊥ w):
  r = a READ direction whose activation difference tracks the variable
      (a SPENT copy = exact nullspace, or a live slot),
  w = a WRITE direction that is DORMANT at the site (a 'future' slot: exactly 0
      in-distribution, read later) or the output slot itself,
  v(θ) = cos θ r + sin θ w.
For each construction we
  (a) search θ exhaustively (log-dense grid near 0 and ±90°, then refine) for the
      best EXACT IIA (by-construction feasibility),
  (b) run DAS RESTRICTED to span{r, w} (LM and Adam, 3 seeds each),
  (c) SEED full-space DAS at the best illusion and train (LM, Adam) — does it stay,
      drift to the faithful subspace, or collapse?
  (d) apply the Makelov checks (C1 rowspace-only, C2 data-only dormancy,
      C2c coordinate dormancy) and compare with the exact ground-truth label.
Plus the hidden-site −SCALE-half constructions (dormant-assisted family).

    PYTHONHASHSEED=0 python analysis/interp_das/illusion.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch

import hlm
import das
from machines import DT

RES = os.path.join(HERE, "results")


def vec(m, site, cw):
    names = das.site_names(m, site)
    v = torch.zeros(len(names), dtype=DT)
    for nm, w in cw:
        v[names.index(nm)] = w
    return v / v.norm()


def theta_grid():
    xs = np.arange(-14, math.log10(math.pi / 2), 0.004)
    small = 10.0 ** xs
    th = np.concatenate([small, -small, math.pi / 2 - small, -(math.pi / 2 - small),
                         np.linspace(-math.pi / 2, math.pi / 2, 721)])
    return np.unique(th)


def iia_theta(m, site, te, r, w, th, g):
    v = (math.cos(th) * r + math.sin(th) * w).unsqueeze(0)
    return das.iia(m, site, te, v, g)


def search(m, site, te, r, w, g, away_from_zero=False):
    """away_from_zero: exclude |θ| < 1e-3 (θ≈0 is the read direction itself, i.e.
    the faithful designed slot when r is a LIVE designed coordinate) so the
    reported optimum is the illusion branch."""
    th = theta_grid()
    if away_from_zero:
        th = th[np.abs(th) > 1e-3]
    # linear-response candidate: in the small-θ regime the output shift is ~θ·S_i;
    # solve θ* = median((cf - base)/S_i) — catches windows narrower than the grid.
    with torch.no_grad():
        cand = []
        for t0 in (1e-12, -1e-12):
            v = (math.cos(t0) * r + math.sin(t0) * w).unsqueeze(0)
            o, _ = das.intervene(m, site, te, v, g)
            ob, _ = das.continue_from(m, site, te.Xb, te.xbefore)
            S = (o - ob) / t0
            need = te.cf.to(DT) - ob
            need = need - 2.0 ** 32 * torch.round(need / 2.0 ** 32)
            ok = (te.cf != te.base_out) & (S.abs() > 0)
            if ok.any():
                cand.append(float(torch.median(need[ok] / S[ok])))
        for c in cand:
            if abs(c) < math.pi / 2:
                th = np.concatenate([th, c * (1 + np.linspace(-1e-3, 1e-3, 201))])
    vals = np.array([iia_theta(m, site, te, r, w, t, g) for t in th])
    best = int(vals.argmax())
    tb = th[best]
    # refine around the best
    lo, hi = (th[max(0, best - 1)], th[min(len(th) - 1, best + 1)])
    fine = np.linspace(lo, hi, 401)
    fv = np.array([iia_theta(m, site, te, r, w, t, g) for t in fine])
    if fv.max() >= vals[best]:
        tb, vb = fine[int(fv.argmax())], fv.max()
    else:
        vb = vals[best]
    # width of the exact-IIA window (radians) at the best value
    win = fine[fv >= vb - 1e-12]
    return float(tb), float(vb), float(win.max() - win.min()) if len(win) else 0.0


CONSTRUCTIONS = [
    # name, machine, var, dist, site, read cw, write cw, note
    ("ADD c1 @r2  spent-copy -> future out", "ADD_ripple", "c1", "uniform", ("r", 2),
     [("c1", 1)], [("out", 1)], "c1 consumed by A1.1; out written only by A2"),
    ("ADD c1 @r4  spent-copy -> future out", "ADD_ripple", "c1", "uniform", ("r", 4),
     [("c1", 1)], [("out", 1)], ""),
    ("ADD c1 @r5  spent-copy -> LIVE out (final site)", "ADD_ripple", "c1", "uniform", ("r", 5),
     [("c1", 1)], [("out", 1)], "write channel is the live output itself"),
    ("ADD c1 @r2  raw0/res0 spent combo -> future out", "ADD_ripple", "c1", "uniform", ("r", 2),
     [("raw0", 511.0 / 256), ("res0", -255.0 / 256)], [("out", 1)],
     "c1 = (raw0 - res0)/256: a NULL linear copy built from two spent coords"),
    ("ADD c1 @r1  LIVE c1 -> future c3 (probe-glued, faithful also exists)", "ADD_ripple", "c1",
     "uniform", ("r", 1), [("c1", 1)], [("c3", 1)], "competes with the designed e_c1"),
    ("ADD c1 @r1  LIVE c1 -> future out", "ADD_ripple", "c1", "uniform", ("r", 1),
     [("c1", 1)], [("out", 1)], ""),
    ("MUL p_lh @r3  spent copy -> future low", "MUL_half_orig", "p_lh", "uniform", ("r", 3),
     [("p_lh", 1)], [("low", 1)], "needs sinθcosθ = 1/2 exactly (θ = 45°)"),
    ("MUL p_lh @r3  spent copy -> future out", "MUL_half_orig", "p_lh", "uniform", ("r", 3),
     [("p_lh", 1)], [("out", 1)], "needs sinθcosθ = 2^16: infeasible"),
    ("DIV corr(magic) @r6  LIVE inc -> DORMANT dec flag", "DIV_magic", "corr", "div_targeted", ("r", 6),
     [("inc", 1)], [("dec", 1)], "dec never fires in the magic-floor build"),
    ("DIV corr(magic) @r7  spent inc -> future out", "DIV_magic", "corr", "div_targeted", ("r", 7),
     [("inc", 1)], [("out", 1)], "flags consumed by D7"),
    ("DIV corr(magic) @r8  spent inc -> LIVE out", "DIV_magic", "corr", "div_targeted", ("r", 8),
     [("inc", 1)], [("out", 1)], ""),
    ("DIV corr(fold) @r7  spent dec -> future out", "DIV_fold", "corr", "uniform_b1", ("r", 7),
     [("dec", 1)], [("out", 1)], ""),
    ("DIV recip(magic) @r3  spent recip -> future q0", "DIV_magic", "recip", "uniform_b1", ("r", 3),
     [("recip", 1)], [("q0", 1)], "reader multiplies by base a: no exact linear illusion"),
    ("DIV recip(magic) @r3  spent sink lanes Σw (=1-recip) -> future q0", "DIV_magic", "recip",
     "uniform_b1", ("r", 3), [(f"w[{j}]", 1) for j in range(8)], [("q0", 1)], ""),
    ("XOR r0 @r4  spent rbit0 -> LIVE out", "XOR_orig", "r0", "uniform", ("r", 4),
     [("rbits[0]", 1)], [("out", 1)], ""),
    ("XOR r13 @r4  spent rbit13 -> LIVE out", "XOR_orig", "r13", "uniform", ("r", 4),
     [("rbits[13]", 1)], [("out", 1)], ""),
    ("XOR p0 @r3  spent prod0 -> future out", "XOR_orig", "p0", "uniform", ("r", 3),
     [("prod[0]", 1)], [("out", 1)], "p0's effect is -2·Δp0 on the bit"),
    ("CMP eq @r3  LIVE eqz -> future out (threshold reader)", "CMP_EQ", "eq", "cmp", ("r", 3),
     [("eqz", 1)], [("out", 1)], "out = eqz-commit + patch, read >0.5"),
]

HIDDEN = [
    # the −SCALE half: dormant-assisted family (e_pos + e_neg)/√2, and Makelov-canonical
    ("MUL p_lh @h1 (orig)  rowspace dir (lh_pos+lh_neg)/√2", "MUL_half_orig", "p_lh", "uniform", ("h", 1),
     [[("lh_pos", 1), ("lh_neg", 1)]]),
    ("MUL p_lh @h1 (orig)  (lh_pos+lh_neg+hl_neg)/√3", "MUL_half_orig", "p_lh", "uniform", ("h", 1),
     [[("lh_pos", 1), ("lh_neg", 1), ("hl_neg", 1)]]),
    ("MUL p_lh @h1 (orig)  Makelov: null (lh_pos−lh_neg)/√2 + dormant hl_neg", "MUL_half_orig", "p_lh",
     "uniform", ("h", 1), "makelov"),
    ("XOR p0 @h1 (orig)  (bit0_pos+bit0_neg)/√2", "XOR_orig", "p0", "uniform", ("h", 1),
     [[("bit0_pos", 1), ("bit0_neg", 1)]]),
    ("XOR p0 @h1 (lean)  designed bit0_pos only", "XOR_lean", "p0", "uniform", ("h", 1),
     [[("bit0_pos", 1)]]),
]


def short_eval(ev):
    keys = ("iia", "floor", "excess", "gt_label", "max_angle_deg", "C1_flag", "C2_flag", "C2c_flag",
            "E_rowspace_only", "E_no_dormant", "E_no_dormant_coord", "dormant_move_frac", "null_frac",
            "E_write", "E_read", "energy_by_role")
    return {k: ev[k] for k in keys if k in ev}


def main():
    torch.set_num_threads(int(os.environ.get("DAS_THREADS", "6")))
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    jp = os.path.join(RES, "illusion.json")
    out = {"constructions": [], "hidden": []}
    if only and os.path.exists(jp):          # partial rerun: keep the others
        prev = json.load(open(jp))
        out["constructions"] = [c for c in prev["constructions"] if only not in c["name"]]
        out["hidden"] = prev["hidden"]
    for (name, mn, var, dist, site, rcw, wcw, note) in CONSTRUCTIONS:
        if only and only not in name:
            continue
        t = time.time()
        m = hlm.MACHINES[mn]()
        V = hlm.make_vars(fold=mn.endswith("fold"))
        tr = das.SiteData(m, site, V[var], dist, 4096, 1)
        te = das.SiteData(m, site, V[var], dist, 4096, 2)
        g = das.site_g(m, site, "norm")
        r = vec(m, site, rcw); w = vec(m, site, wcw)
        w = w - (w @ r) * r; w = w / w.norm()
        Qd = das.designed_basis(m, site, var, 1)
        r_is_designed = Qd is not None and abs(float((Qd[:, 0] @ r))) > 0.999
        th, best, win = search(m, site, te, r, w, g, away_from_zero=r_is_designed)
        U = (math.cos(th) * r + math.sin(th) * w).unsqueeze(0)
        ev = das.evaluate_subspace(m, site, te, U, "norm", var)
        rec = {"name": name, "machine": mn, "var": var, "dist": dist, "site": site, "note": note,
               "theta_rad": th, "sin_cos": math.sin(th) * math.cos(th), "exact_window_rad": win,
               "best_iia": best, "eval": short_eval(ev)}
        Q = das.designed_basis(m, site, var, 1)
        if Q is not None:
            ed = das.evaluate_subspace(m, site, te, Q.T, "norm", var)
            rec["designed_eval"] = short_eval(ed)
        # (b) restricted DAS in span{r, w}
        B = torch.stack([r, w], 1)
        rd = []
        for opt in ("lm", "adam"):
            for s in range(3):
                if opt == "lm":
                    Ur, _ = das.train_das_lm(m, site, tr, 1, s, "norm", restrict=B)
                else:
                    Ur, _ = das.train_das(m, site, tr, 1, s, "norm", restrict=B)
                c = float(Ur[0] @ r); sn = float(Ur[0] @ w)
                rd.append({"opt": opt, "seed": s, "iia": das.iia(m, site, te, Ur, g),
                           "theta_rad": math.atan2(sn, c)})
        rec["restricted_das"] = rd
        # (c) seeded full-space DAS
        sd = []
        for opt in ("lm", "adam"):
            for s in range(3):
                init = U + (0.0 if s == 0 else 1e-6 * s) * torch.randn(U.shape, dtype=DT,
                                                                        generator=torch.Generator().manual_seed(s))
                init = init / init.norm()
                if opt == "lm":
                    Us, _ = das.train_das_lm(m, site, tr, 1, s, "norm", init=init)
                else:
                    Us, _ = das.train_das(m, site, tr, 1, s, "norm", init=init)
                e2 = das.evaluate_subspace(m, site, te, Us, "norm", var)
                sd.append({"opt": opt, "seed": s, "init_noise": 0.0 if s == 0 else 1e-6 * s,
                           "iia": e2["iia"], "gt_label": e2["gt_label"],
                           "angle_to_illusion_deg": das.principal_angles(Us, U.T)[0],
                           "max_angle_to_designed_deg": e2.get("max_angle_deg")})
        rec["seeded_das"] = sd
        rec["sec"] = time.time() - t
        out["constructions"].append(rec)
        print(f"[{rec['sec']:.0f}s] {name}: θ={th:.3g} rad sinθcosθ={rec['sin_cos']:.3g} IIA={best:.4f} "
              f"(floor {ev['floor']:.3f}) label={ev['gt_label']} C1={ev['C1_flag']} C2={ev['C2_flag']} "
              f"C2c={ev['C2c_flag']} | restricted {[round(x['iia'], 3) for x in rd]} | seeded "
              f"{[(round(x['iia'], 3), x['gt_label'][:12]) for x in sd]}", flush=True)

    if only:
        out["hidden"] = [h for h in out["hidden"] if only not in h["name"]]
    for (name, mn, var, dist, site, spec) in HIDDEN:
        if only and only not in name:
            continue
        m = hlm.MACHINES[mn]()
        V = hlm.make_vars()
        te = das.SiteData(m, site, V[var], dist, 4096, 2)
        g = das.site_g(m, site, "norm")
        if spec == "makelov":
            n_ = vec(m, site, [("lh_pos", 1), ("lh_neg", -1)])
            dv = vec(m, site, [("hl_neg", 1)])
            th, best, win = search(m, site, te, n_, dv, g)
            U = (math.cos(th) * n_ + math.sin(th) * dv).unsqueeze(0)
            ev = das.evaluate_subspace(m, site, te, U, "norm", var)
            rec = {"name": name, "theta_rad": th, "best_iia": best, "eval": short_eval(ev)}
        else:
            U = das.subspace_from_coords(m, site, spec)
            ev = das.evaluate_subspace(m, site, te, U, "norm", var)
            rec = {"name": name, "best_iia": ev["iia"], "eval": short_eval(ev)}
        out["hidden"].append(rec)
        print(f"{name}: IIA={rec['best_iia']:.4f} label={ev['gt_label']} angle={ev.get('max_angle_deg')} "
              f"C1={ev['C1_flag']} C2={ev['C2_flag']} C2c={ev['C2c_flag']} E_write={ev['E_write']}", flush=True)
    with open(jp, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("[saved] results/illusion.json")


if __name__ == "__main__":
    main()
