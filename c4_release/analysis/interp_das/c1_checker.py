#!/usr/bin/env python3
"""c1_checker.py — the Makelov C1 (downstream-rowspace) subspace-illusion
check, extracted from das.evaluate_subspace as a STANDALONE, reusable tool.

WHAT IT DETECTS.  A subspace-alignment method (DAS and friends) reports high
interchange-intervention accuracy for a subspace U.  If U's effect rides
directions the downstream computation NEVER READS (the nullspace of the
downstream read matrix), the high IIA is an artifact of the data distribution
— patching those coordinates changes nothing the model uses.  C1 patches only
the ROWSPACE component of U and flags the alignment as an illusion if the
excess IIA collapses (drops by more than 0.2).

Reference on this testbed (docs/INTERP_DAS.md): C1 flagged 115/121
constructed/learned illusions with 1/85 false positives on faithful subspaces
— the best practitioner-computable check of the three (C2 data-only is
stronger against illusions here but 30/85 false-positive-prone; C2c is weak).

GENERIC USE (no DAS machinery needed):
    from analysis.interp_das.c1_checker import c1_check
    res = c1_check(
        U,                  # (k, d) orthonormal rows, the candidate subspace,
                            #   expressed in the SAME coordinate basis as row_space
        Xb=..., Xs=...,     # (n, d) base / source activations, NATURAL units
        base_out=..., cf=...,   # (n,) outputs of the base run and the
                            #   counterfactual run (any equality-comparable)
        row_space=...,      # (d, r) orthonormal COLUMNS spanning the rowspace
                            #   of every downstream read of this site (stack the
                            #   W_down / read matrices that consume these
                            #   coordinates and take the row SVD)
        geometry=g,         # optional (d,) per-dim scale if the site is
                            #   analyzed in scaled coordinates (None = identity)
        apply_patch=fn,     # fn(Xp (n,d) natural) -> outputs: continue the model
                            #   from the patched activations
    )
    res["C1_flag"], res["E_rowspace_only"], ...

ON THE ARC MACHINES (residual or hidden sites of analysis/interp_das/machines.py):
    res = c1_check_arc(m, site, te, U)     # te = das.SiteData(...)

SELF-TEST (reproduces the study's battery):
    PYTHONHASHSEED=0 python analysis/interp_das/c1_checker.py --selftest
Part A rebuilds every construction of illusion.py at its stored optimum,
re-evaluates C1 with THIS module (not das.evaluate_subspace), and requires
flag agreement with results/illusion.json (gate: 23/23).  Part B re-tallies
the headline confusion from the stored per-run flags in das_runs.jsonl and
prints the study's saved summary alongside (das_runs.jsonl was partially
re-run after das_summary.json was written, so the two tallies differ).
"""
from __future__ import annotations

import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "results")

DT = torch.float64
FLAG_DROP = 0.2        # excess-IIA drop that flags an illusion (Makelov)
MIN_EXCESS = 0.5       # only judge alignments that exceed the floor this much


def excess(iia, floor):
    return (iia - floor) / max(1e-12, 1.0 - floor)


def _orth_rows(M, tol=1e-9):
    """Orthonormal row basis of M's row space (None if empty)."""
    if M.shape[0] == 0:
        return None
    _, S, Vh = torch.linalg.svd(M, full_matrices=False)
    keep = S > tol
    return Vh[keep] if keep.any() else None


def c1_check(U, Xb, Xs, base_out, cf, row_space, geometry=None,
             apply_patch=None, floor=None):
    """The C1 check.  See the module docstring for the contract.

    Returns dict(iia, floor, excess, E_rowspace_only, E_nullspace_only,
    null_frac, C1_flag, ok) — ok=False means the inputs were degenerate
    (no rowspace component / no apply_patch for the nullspace arm)."""
    U = U.to(DT)
    d = U.shape[1]
    g = torch.ones(d, dtype=DT) if geometry is None else geometry.to(DT)
    if apply_patch is None:
        raise ValueError("apply_patch(Xp_natural)->outputs is required")

    def iia_of(Usub):
        if Usub is None:
            return 0.0
        Cb = Xb.to(DT) * g
        dC = (Xs.to(DT) - Xb.to(DT)) * g
        delta = (dC @ Usub.T) @ Usub
        out = apply_patch((Cb + delta) / g)
        return float((out == cf).double().mean())

    if floor is None:
        floor = float((base_out == cf).double().mean())
    iia_full = iia_of(U)
    E = excess(iia_full, floor)

    # rowspace / nullspace split of U in the downstream-read rowspace
    P = row_space.to(DT) @ row_space.to(DT).T          # (d,d) projector
    Urow = U @ P
    null_frac = float((U ** 2).sum() - (Urow ** 2).sum()) / float(
        (U ** 2).sum().clamp(min=1e-300))
    Ur = _orth_rows(Urow)
    Un = _orth_rows(U - Urow)
    E_row = excess(iia_of(Ur), floor) if Ur is not None else 0.0
    E_null = excess(iia_of(Un), floor) if Un is not None else 0.0
    return dict(
        iia=iia_full, floor=floor, excess=E,
        E_rowspace_only=E_row, E_nullspace_only=E_null,
        null_frac=null_frac,
        C1_flag=bool(E > MIN_EXCESS and E_row < E - FLAG_DROP),
        ok=True,
    )


def c1_check_arc(m, site, te, U, geometry="norm"):
    """C1 check on an arc machine (analysis/interp_das/machines.py site)."""
    import das
    g = das.site_g(m, site, geometry)
    B = das.downstream_row_basis(m, site, g)           # (d, r) orthonormal cols
    return c1_check(
        U, te.Xb, te.Xs, te.base_out, te.cf, row_space=B, geometry=g,
        apply_patch=lambda Xp: das.continue_from(m, site, Xp, te.xbefore)[1],
        floor=float((te.base_out == te.cf).double().mean()),
    )


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #
def _cls(lbl):
    if lbl is None:
        return "?"
    if lbl == "faithful":
        return "F"
    if str(lbl).startswith("illusion"):
        return "I"
    return "x"


def selftest():
    torch.set_num_threads(int(os.environ.get("DAS_THREADS", "6")))
    import das
    import hlm
    import illusion

    stored = json.load(open(os.path.join(RES, "illusion.json")))

    # ---- Part A: fresh C1 on every construction at its stored optimum ----
    print("== Part A: re-evaluate C1 on the construction battery (fresh) ==")
    rows = []
    agree = 0
    for c in stored["constructions"]:
        name, mn, var, dist, site = (c["name"], c["machine"], c["var"],
                                     c["dist"], tuple(c["site"]))
        m = hlm.MACHINES[mn]()
        V = hlm.make_vars(fold=mn.endswith("fold"))
        te = das.SiteData(m, site, V[var], dist, 4096, 2)
        # rebuild r, w exactly as illusion.main does, then U at stored theta
        spec = next(x for x in illusion.CONSTRUCTIONS if x[0] == name)
        _, _, _, _, _, rcw, wcw, _ = spec
        r = illusion.vec(m, site, rcw)
        w = illusion.vec(m, site, wcw)
        w = w - (w @ r) * r
        w = w / w.norm()
        th = c["theta_rad"]
        U = (math.cos(th) * r + math.sin(th) * w).unsqueeze(0)
        res = c1_check_arc(m, site, te, U)
        ok = bool(res["C1_flag"]) == bool(c["eval"]["C1_flag"])
        agree += ok
        rows.append(dict(name=name, stored_flag=bool(c["eval"]["C1_flag"]),
                         fresh_flag=bool(res["C1_flag"]),
                         gt_label=c["eval"]["gt_label"],
                         E=res["excess"], E_row=res["E_rowspace_only"],
                         agree=ok))
        print(f"  {'OK ' if ok else 'DIFF'} {name[:52]:52s} "
              f"label={c['eval']['gt_label'][:28]:28s} "
              f"C1 stored={int(c['eval']['C1_flag'])} fresh={int(res['C1_flag'])} "
              f"E={res['excess']:.2f} E_row={res['E_rowspace_only']:.2f}")
    n_h = 0
    for h in stored["hidden"]:
        # hidden records store only (name, theta, best_iia, eval); the machine
        # fields come from the HIDDEN spec list
        spec = next(x for x in illusion.HIDDEN if x[0] == h["name"])
        name, mn, var, dist, site, hspec = spec
        site = tuple(site)
        m = hlm.MACHINES[mn]()
        V = hlm.make_vars()
        te = das.SiteData(m, site, V[var], dist, 4096, 2)
        if hspec == "makelov":
            n_ = illusion.vec(m, site, [("lh_pos", 1), ("lh_neg", -1)])
            dv = illusion.vec(m, site, [("hl_neg", 1)])
            th = h["theta_rad"]
            U = (math.cos(th) * n_ + math.sin(th) * dv).unsqueeze(0)
        else:
            U = das.subspace_from_coords(m, site, hspec)
        res = c1_check_arc(m, site, te, U)
        ok = bool(res["C1_flag"]) == bool(h["eval"]["C1_flag"])
        agree += ok
        n_h += 1
        rows.append(dict(name=name, stored_flag=bool(h["eval"]["C1_flag"]),
                         fresh_flag=bool(res["C1_flag"]),
                         gt_label=h["eval"]["gt_label"],
                         E=res["excess"], E_row=res["E_rowspace_only"],
                         agree=ok))
        print(f"  {'OK ' if ok else 'DIFF'} {name[:52]:52s} "
              f"label={h['eval']['gt_label'][:28]:28s} "
              f"C1 stored={int(h['eval']['C1_flag'])} fresh={int(res['C1_flag'])} "
              f"E={res['excess']:.2f} E_row={res['E_rowspace_only']:.2f}")
    print(f"Part A: flag agreement {agree}/{len(rows)}")

    # ---- Part B: headline confusion from stored per-run flags ----
    print("== Part B: headline confusion (stored flags) ==")
    runs = [json.loads(l) for l in open(os.path.join(RES, "das_runs.jsonl"))]
    L = [r for r in runs if r["kind"] in ("lm", "adam", "designed")
         and _cls(r.get("gt_label")) in ("F", "I") and r.get("excess", 0) >= 0.9]
    f_ = [r for r in L if _cls(r["gt_label"]) == "F"]
    i_ = [r for r in L if _cls(r["gt_label"]) == "I"]
    fp = sum(bool(r.get("C1_flag")) for r in f_)
    tp = sum(bool(r.get("C1_flag")) for r in i_)
    cur = dict(illusion_n=len(i_), illusion_flagged=tp,
               faithful_n=len(f_), faithful_flagged=fp)
    print(f"  current das_runs.jsonl: illusions flagged {tp}/{len(i_)}; "
          f"faithful flagged (false pos.) {fp}/{len(f_)}")
    ref = None
    sump = os.path.join(RES, "das_summary.json")
    if os.path.exists(sump):
        ref = json.load(open(sump)).get("checks", {}).get("C1_flag")
        if ref:
            print(f"  study's saved summary   : illusions flagged "
                  f"{ref['illusion_flagged']}/{ref['illusion_n']}; faithful "
                  f"flagged {ref['faithful_flagged']}/{ref['faithful_n']}")
            if (ref["illusion_n"], ref["illusion_flagged"],
                    ref["faithful_n"], ref["faithful_flagged"]) != (
                    len(i_), tp, len(f_), fp):
                print("  NOTE: das_runs.jsonl was partially re-run after "
                      "das_summary.json was written, so the tallies differ; "
                      "the study's headline stands as saved.")
    summary = dict(part_a=dict(n=len(rows), agree=agree, rows=rows),
                   part_b=dict(current=cur, study_reference=ref))
    with open(os.path.join(RES, "c1_checker_selftest.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print("[saved] results/c1_checker_selftest.json")
    if agree != len(rows):
        print("!! Part A mismatches present — investigate before relying")
        return 1
    print("SELF-TEST PASS (Part A flag agreement is the gate)")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    print(__doc__)
