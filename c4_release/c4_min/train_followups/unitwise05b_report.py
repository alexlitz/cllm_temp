#!/usr/bin/env python3
r"""unitwise05b_report.py — per-layer table + failure classes of the unit-wise 0.5B run.

*[draft — AI-written, pending review]*

Failure classes of a constrained unit that did not reach its local exact check (computed
from the canonical unit and the domain only, for the report; nothing here feeds training):
  never_fired     the canonical gate is never >= 0 with a non-zero up value on the domain
                  (only silu(z<0) leaks are visible)
  gate_free>=2    on the rows where the unit fires, the gate inputs leave a >= 2-dim null
                  space (the weights are pinned only by OFF-row inequalities)
  gate_free=1 / gate_free=0, with up_reads>1 split out
  diverged        continuous loss > 1 in every attempt
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import unitwise05b as U  # noqa: E402
import unitwise05b_train as T  # noqa: E402


def classify(P, i, rec):
    if not rec.get("exercised"):
        return "never_fired"
    if all(h.get("cont_loss", 0) > 1 for h in rec.get("hist", [])) and rec.get("hist"):
        return "diverged"
    gm = P.gmask[i]
    X = P.gX[P.grp[i]].astype(np.float64)
    Y = P.teacher_unit(i, P.gX[P.grp[i]])
    on = np.abs(Y).max(1) > 1e-6 * np.abs(Y).max()
    k = T._null(X[on][:, P.gpos[i][gm]]).shape[1]
    ur = int(P.umask[i].sum())
    if k >= 2:
        return "gate_free>=2"
    return f"gate_free={k}" + (",up_reads>1" if ur > 1 else "")


def main():
    rows = []
    tot = collections.Counter()
    fcls = collections.Counter()
    for L in range(U.NL):
        f = U.RES / f"layer{L}.json"
        if not f.exists():
            continue
        d = json.load(open(f))
        s = d["summary"]
        P = T.LayerProblem(L)
        cls = collections.Counter()
        for i, r in enumerate(d["units"]):
            if r["exact"] or r.get("unconstrained"):
                continue
            cls[classify(P, i, r)] += 1
        fcls.update(cls)
        rows.append(dict(layer=L, units=s["units"], unconstrained=s["unconstrained"],
                         constrained=s["constrained"], exact=s["exact"],
                         identical=s["relation"].get("identical", 0),
                         different=s["relation"].get("different", 0),
                         exercised=s.get("exercised"), exercised_exact=s.get("exercised_exact"),
                         codebook=s["codebook"], failures=dict(cls), seconds=s["seconds"]))
        for k in ("units", "unconstrained", "constrained", "exact"):
            tot[k] += s[k]
        tot["identical"] += s["relation"].get("identical", 0)
        tot["different"] += s["relation"].get("different", 0)
    out = dict(layers=rows, total=dict(tot), failure_classes=dict(fcls))
    json.dump(out, open(U.RES / "report.json", "w"), indent=1)
    print("| layer | units | unconstrained | constrained | exact | identical | different-exact | failure classes |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        fc = ", ".join(f"{k} {v}" for k, v in sorted(r["failures"].items(), key=lambda x: -x[1]))
        print(f"| L{r['layer']} | {r['units']} | {r['unconstrained']} | {r['constrained']} | {r['exact']} "
              f"| {r['identical']} | {r['different']} | {fc} |")
    print(dict(tot), dict(fcls))


if __name__ == "__main__":
    main()
