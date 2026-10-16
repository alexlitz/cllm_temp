# mech.py — mechanism read-out of one SPD decomposition of S1-noZD (default
# config, seed 0): what the important components ARE, how designed units
# share them, and why the g>0.5 circuit is not even MSE-faithful.
#   python analysis/interp_spd/mech.py  -> results/mech_s1.json
from __future__ import annotations

import json
import os
import sys

import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_spd.run_s1 import DEFAULT, build, mlp_fwd  # noqa: E402
from analysis.interp_spd.spd import DT  # noqa: E402
from analysis.interp_spd.substrate import BusMachine, bus_battery  # noqa: E402

F = torch.nn.functional
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    cfg = dict(DEFAULT, seed=int(os.environ.get("SEED", "0")), init=os.environ.get("INIT", "svd"))
    bm = BusMachine(drop=("zd1", "zd2", "zd3"))
    gen = torch.Generator().manual_seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    spd, sampler = build(cfg, bm, gen)
    spd.faith_warmup(cfg["faith_warmup"], cfg["lr_warm"])
    spd.train(sampler, cfg["steps"], cfg["lr"], gen)
    spd.faith_warmup(cfg["polish"], cfg["lr_polish"])
    torch.save({k: d.state_dict() for k, d in spd.D.items()},
               "/dev/shm/wave3_spd/mech_s1_seed%d%s.pt" % (cfg["seed"], "" if cfg["init"] == "svd" else "_" + cfg["init"]))
    op, a, b, imm, opname = bus_battery(n_per_op=2048, seed=7, ops=bm.ops)
    xa = bm.embed_attn(op, a, b, imm)
    x1, h = bm.mlp(xa)
    out = {}
    with torch.no_grad():
        G = spd.g_eval({"up": xa, "gate": xa, "down": h})
        act = {k: (G[k] > 0.5).double().mean(0) for k in G}
        # (1) what each important component carries, in units of the designed
        #     slices: share of each unit's slice projected onto the component
        comps = {k: d.comp_mats() for k, d in spd.D.items()}
        desc = {}
        for k in spd.D:
            for c in range(spd.D[k].C):
                if act[k][c] < 0.5:
                    continue
                shares = {}
                for j, nm in enumerate(bm.unit_names):
                    Ws = bm.W[k][j, :] if k != "down" else bm.W[k][:, j]
                    if Ws.norm() == 0:
                        continue
                    cs = comps[k][c][j, :] if k != "down" else comps[k][c][:, j]
                    pr = float((cs @ Ws) / Ws.norm() ** 2)
                    if abs(pr) > 0.05:
                        shares[nm] = round(pr, 3)
                desc[f"{k}{c}"] = dict(active_frac=float(act[k][c]), carries=shares)
        out["important_components"] = desc
        # (2) per-token hard-mask (g>0.5) forward: which hidden units blow up
        hard = {k: (G[k] > 0.5).to(DT) for k in G}
        hu = spd.D["up"].apply(xa, hard["up"]) + bm.b_up
        hg = spd.D["gate"].apply(xa, hard["gate"]) + bm.b_gate
        hm = F.silu(hu) * hg
        out["hard_mask_hidden_rms"] = {nm: dict(clean=float(h[:, j].pow(2).mean().sqrt()),
                                                masked=float(hm[:, j].pow(2).mean().sqrt()))
                                       for j, nm in enumerate(bm.unit_names)}
        # (3) same, but up/gate clean and only W_down masked (isolates revival)
        ybus_down_only = spd.D["down"].apply(h, hard["down"])[:, bm.bus_dims]
        y0 = (h @ bm.W["down"].T)[:, bm.bus_dims]
        out["down_only_mask_relmse_per_bus"] = [
            float((((ybus_down_only[:, i] - y0[:, i]) / y0[:, i].pow(2).mean().sqrt()) ** 2).mean())
            for i in range(len(bm.bus_dims))]
        fwd = mlp_fwd(bm)
        for name, ks in (("up_only", ["up"]), ("gate_only", ["gate"]), ("up+gate", ["up", "gate"])):
            ap = {k: (lambda x, W=bm.W[k]: x @ W.T) for k in spd.D}
            for k in ks:
                ap[k] = (lambda x, d=spd.D[k], m=hard[k]: d.apply(x, m))
            y = fwd(xa, ap)
            out[f"{name}_mask_relmse_per_bus"] = [
                float((((y[:, i] - y0[:, i]) / y0[:, i].pow(2).mean().sqrt()) ** 2).mean())
                for i in range(len(bm.bus_dims))]
        out["bus_dims"] = bm.bus_dims
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, f"mech_s1_seed{cfg['seed']}{'' if cfg['init'] == 'svd' else '_' + cfg['init']}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
