# gold.py — the zero-patch ACDC GOLD circuit on the R1 machine (the arc's
# gold method: INTERP_ACDC zero-patch precision 1.000 everywhere).
#
# Same algorithm as analysis/interp_acdc/acdc.py Graph.acdc(mode="zero"):
# start all-live, sweep in reverse topological order, permanently zero-patch a
# component if the behaviour metric (exact integer match over the op's
# battery) stays 1.0, repeat to a fixpoint.  Two granularities:
#   NODE : input/attention residual dims of xa (64) + the 25 MLP units
#   EDGE : (input dim j -> unit u)   [W_up/W_gate nonzeros, up+gate jointly]
#          (unit u -> its output dim) [W_down nonzeros]
#          (input dim j -> readout)   [the direct residual path, 64]
# Per op, on battery(op, 256, seed=4242).  Cross-check vs INTERP_ACDC's
# published node sets where the substrates overlap (MUL: neg half pruned).
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_transcoder.substrate import (  # noqa: E402
    OPS, R1Machine, battery, ref_result)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
GOLD_PATH = os.path.join(RES, "gold_acdc.json")


def _exact(M, bat, **kw):
    ops, a, b, imm = bat
    f = M.forward(ops, a, b, imm, **kw)
    return float((f["out"] == ref_result(ops[0], a, b, imm)).double().mean())


def node_acdc(M, bat):
    H = M.H
    live_dims = set(range(64))
    live_units = set(range(H))

    def run(ld, lu):
        xm = torch.zeros(64, dtype=torch.float64); xm[list(ld)] = 1.0
        um = torch.zeros(H, dtype=torch.float64); um[list(lu)] = 1.0
        return _exact(M, bat, x0_mask=xm, masks=dict(unit_mask=um))

    assert run(live_dims, live_units) == 1.0
    order = [("u", i) for i in reversed(range(H))] + [("d", j) for j in reversed(range(64))]
    changed, sweeps = True, 0
    while changed:
        changed, sweeps = False, sweeps + 1
        for kind, i in order:
            if kind == "u" and i in live_units:
                if run(live_dims, live_units - {i}) >= 1.0:
                    live_units.discard(i); changed = True
            elif kind == "d" and i in live_dims:
                if run(live_dims - {i}, live_units) >= 1.0:
                    live_dims.discard(i); changed = True
    return sorted(live_dims), sorted(live_units), sweeps


def edge_list(M):
    E = []
    for u in range(M.H):
        js = sorted(set(torch.nonzero(M.W_up[u]).flatten().tolist())
                    | set(torch.nonzero(M.W_gate[u]).flatten().tolist()))
        for j in js:
            E.append(("in", j, u))
        for d in torch.nonzero(M.W_down[:, u]).flatten().tolist():
            E.append(("down", u, d))
    for j in range(64):
        E.append(("res", j, -1))
    return E


def edge_masks(M, live):
    mu = torch.zeros_like(M.W_up); mg = torch.zeros_like(M.W_gate)
    md = torch.zeros_like(M.W_down); mr = torch.zeros(64, dtype=torch.float64)
    for (k, s, t) in live:
        if k == "in":
            mu[t, s] = 1.0; mg[t, s] = 1.0
        elif k == "down":
            md[t, s] = 1.0
        else:
            mr[s] = 1.0
    return dict(mask_up=mu, mask_gate=mg, mask_down=md, mask_res=mr)


def edge_acdc(M, bat):
    E = edge_list(M)
    live = set(E)
    assert _exact(M, bat, masks=edge_masks(M, live)) == 1.0
    # reverse topological: readout-side edges first
    order = ([e for e in E if e[0] == "res"] + [e for e in E if e[0] == "down"]
             + [e for e in E if e[0] == "in"])
    changed, sweeps = True, 0
    while changed:
        changed, sweeps = False, sweeps + 1
        for e in order:
            if e in live and _exact(M, bat, masks=edge_masks(M, live - {e})) >= 1.0:
                live.discard(e); changed = True
    return sorted(live), sweeps


def main():
    M = R1Machine()
    out = {}
    for o in OPS:
        bat = battery(o, 256, seed=4242)
        dims, units, sw = node_acdc(M, bat)
        edges, sw2 = edge_acdc(M, bat)
        out[o] = dict(node_dims=dims, node_units=[M.unit_names[u] for u in units],
                      node_sweeps=sw, edges=[list(e) for e in edges], edge_sweeps=sw2,
                      n_edges=len(edges))
        print(f"{o:5s} dims={dims} units={[M.unit_names[u] for u in units]} "
              f"| edges={len(edges)} (sweeps {sw}/{sw2})", flush=True)
    out["_edge_universe"] = len(edge_list(M))
    out["_note"] = ("zero-patch ACDC, exact-match metric, battery(op,256,seed=4242); "
                    "edge kinds: in=(dim j->unit u), down=(unit u->dim d), res=(dim j->readout)")
    os.makedirs(RES, exist_ok=True)
    with open(GOLD_PATH, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", GOLD_PATH)


if __name__ == "__main__":
    main()
