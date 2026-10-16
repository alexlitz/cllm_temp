# mech_groups.py — alignment of SPD components with the DESIGNED MINIMAL-RANK
# groups (designed slices whose weight vectors are collinear merged into one
# rank-1 matrix: e.g. the +S/-S up rows of a SwiGLU pos/neg pair, the shared
# gate row of ll/hl, all W_down columns writing the same bus dim).  Uses the
# decomposition saved by mech.py (seed 0).  -> results/mech_groups_seed0.json
from __future__ import annotations

import json
import os
import sys

import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_spd.run_s1 import DEFAULT, build  # noqa: E402
from analysis.interp_spd.substrate import BusMachine  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def groups_for(W, kind):
    """kind 'row' (W_up/W_gate: unit j = row j) or 'col' (W_down)."""
    vecs = [(W[j] if kind == "row" else W[:, j]) for j in range(W.shape[0 if kind == "row" else 1])]
    G = []
    for j, v in enumerate(vecs):
        if v.norm() == 0:
            continue
        for g in G:
            u = vecs[g[0]]
            if abs(float(u @ v) / float(u.norm() * v.norm())) > 0.999:
                g.append(j); break
        else:
            G.append([j])
    mats = []
    for g in G:
        M = torch.zeros_like(W)
        for j in g:
            if kind == "row":
                M[j] = W[j]
            else:
                M[:, j] = W[:, j]
        mats.append((g, M))
    return mats


def main():
    seed = int(os.environ.get("SEED", "0"))
    init = os.environ.get("INIT", "svd")          # svd | rand | svd_untrained
    bm = BusMachine(drop=("zd1", "zd2", "zd3"))
    cfg = dict(DEFAULT, seed=seed, n_train=60000 if init == "svd_untrained" else 2000,
               init="rand" if init == "rand" else "svd")
    gen = torch.Generator().manual_seed(seed)
    spd, _ = build(cfg, bm, gen)
    tag = f"seed{seed}" + ("" if init == "svd" else "_" + init)
    if init != "svd_untrained":   # the untrained state = the blind SVD init itself
        sd = torch.load(f"/dev/shm/wave3_spd/mech_s1_seed{seed}{'' if init == 'svd' else '_' + init}.pt")
        for k, d in spd.D.items():
            d.load_state_dict(sd[k])
    out = {}
    for k, kind in (("up", "row"), ("gate", "row"), ("down", "col")):
        d = spd.D[k]
        comps = d.comp_mats()
        cn = comps.flatten(1).norm(dim=1)
        compsN = torch.einsum("oc,ci->coi", d.U.detach(), d.V.detach())   # normalised coords
        cnN = compsN.flatten(1).norm(dim=1)
        rows = []
        for g, M in groups_for(bm.W[k], kind):
            cos = (comps.flatten(1) @ M.flatten()).abs() / (cn.clamp(min=1e-300) * M.norm())
            MN = M * d.s_in[None, :] / d.s_out[:, None]
            cosN = (compsN.flatten(1) @ MN.flatten()).abs() / (cnN.clamp(min=1e-300) * MN.norm())
            rows.append(dict(units=[bm.unit_names[j] for j in g], best_cos=float(cos.max()),
                             best_cos_norm_coords=float(cosN.max())))
        out[k] = dict(n_groups=len(rows), groups=rows,
                      frac_ge_0_9=sum(r["best_cos"] >= 0.9 for r in rows) / len(rows),
                      frac_ge_0_9_norm_coords=sum(r["best_cos_norm_coords"] >= 0.9 for r in rows) / len(rows))
        # single-slice reference
        single = []
        for j in range(bm.H):
            M = torch.zeros_like(bm.W[k])
            if kind == "row":
                M[j] = bm.W[k][j]
            else:
                M[:, j] = bm.W[k][:, j]
            if M.norm() == 0:
                continue
            cos = (comps.flatten(1) @ M.flatten()).abs() / (cn.clamp(min=1e-300) * M.norm())
            single.append(float(cos.max()))
        out[k]["single_slice_frac_ge_0_9"] = sum(c >= 0.9 for c in single) / len(single)
        out[k]["n_single_slices"] = len(single)
    json.dump(out, open(os.path.join(RES, f"mech_groups_{tag}.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, "groups", v["n_groups"], "frac cos>=0.9", round(v["frac_ge_0_9"], 3), "normcoords", round(v["frac_ge_0_9_norm_coords"], 3),
              "| single slices", v["n_single_slices"], "frac", round(v["single_slice_frac_ge_0_9"], 3))
        for r in v["groups"]:
            print("   ", round(r["best_cos"], 3), round(r["best_cos_norm_coords"], 3), r["units"])


if __name__ == "__main__":
    main()
