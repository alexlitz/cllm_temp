# run_s1.py — SPD on S1 (the min-flop bus machine's designed SwiGLU MLP),
# scored against the zero-patch ACDC gold circuit and the per-unit registry.
#
#   python analysis/interp_spd/run_s1.py --norm std --p 1 --C 25 --seed 0
#   python analysis/interp_spd/run_s1.py --sweep          # the protocol sweep
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_common import corr_cols  # noqa: E402
from analysis.interp_sae.collect import sample_tokens  # noqa: E402
from analysis.interp_spd.spd import DT, SPD, Decomp, rms  # noqa: E402
from analysis.interp_spd.substrate import (BusMachine, bus_battery,  # noqa: E402
                                           gold_acdc)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SCR = "/dev/shm/wave3_spd"
os.makedirs(RES, exist_ok=True); os.makedirs(SCR, exist_ok=True)
F = torch.nn.functional
ULP_OF = {52: 2.0 ** -32, 53: 2.0 ** -32, 54: 2.0 ** -32, 57: 1.0, 59: 1.0}

# the 16 "tiny" units of INTERP_SAE §4(d) (|series|max < 1e-5 on its eval split)
TINY16 = (["mul_ll_neg", "mul_lh_neg", "mul_hl_neg", "bitp0_neg", "bitp1_neg",
           "bitp2_neg", "bitp3_neg"]
          + [f"contrib_{u}" for u in ("mul_ll_neg", "mul_lh_neg", "mul_hl_neg",
                                      "bitp0_neg", "bitp1_neg", "bitp2_neg",
                                      "bitp3_neg", "add_b0", "sub_b0")])


def mlp_fwd(bm):
    def fwd(x, ap):
        hu = ap["up"](x) + bm.b_up
        hg = ap["gate"](x) + bm.b_gate
        h = F.silu(hu) * hg
        return ap["down"](h)[:, bm.bus_dims]
    return fwd


def build(cfg, bm, gen):
    rng = np.random.default_rng(1000 + cfg["seed"])
    op, a, b, imm = sample_tokens(cfg["n_train"], rng)
    xa = bm.embed_attn(op, a, b, imm)
    _, h = bm.mlp(xa)
    hu = xa @ bm.W["up"].T + bm.b_up
    hg = xa @ bm.W["gate"].T + bm.b_gate
    ybus = (h @ bm.W["down"].T)[:, bm.bus_dims]
    ini = cfg.get("init", "rand")
    D = {"up": Decomp("up", bm.W["up"], xa, xa @ bm.W["up"].T, cfg["C"], cfg["norm"], gen, init=ini),
         "gate": Decomp("gate", bm.W["gate"], xa, xa @ bm.W["gate"].T, cfg["C"], cfg["norm"], gen, init=ini),
         "down": Decomp("down", bm.W["down"], h, h @ bm.W["down"].T, cfg["C"], cfg["norm"], gen, init=ini)}
    if cfg["norm"] == "std":
        oscale = rms(ybus)
    else:
        oscale = torch.full((len(bm.bus_dims),), float(rms(ybus).median()), dtype=DT)
    recon_fn = None
    if cfg.get("loss", "mse") == "lmse":       # log-compressed per-sample MSE
        def recon_fn(y, y0, batch):
            return torch.log1p((((y - y0) / oscale) ** 2).mean(-1)).mean()
    if cfg.get("loss", "mse") == "ulp":
        ulp = torch.tensor([ULP_OF[d] for d in bm.bus_dims], dtype=DT)

        def recon_fn(y, y0, batch):
            return torch.log1p(((y - y0) / (0.25 * ulp)) ** 2).mean()
    spd = SPD(D, mlp_fwd(bm), oscale, dict(cfg, recon_fn=recon_fn))
    N = xa.shape[0]

    def sampler():
        idx = torch.randint(0, N, (cfg["batch"],), generator=gen)
        return {"x": xa[idx], "y0": ybus[idx],
                "inner_inputs": {"up": xa[idx], "gate": xa[idx], "down": h[idx]}}
    return spd, sampler


# --------------------------------------------------------------------------- #
# scoring (corr_cols consolidated into analysis/interp_common.py 2026-10-28;
# the old local copy produced NaN on constant columns in fp32 — its 1e-300
# clamp underflows to 0.0 — the canonical copy masks them to 0)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def score(spd, bm, gold, battery):
    op, a, b, imm, opname = battery
    xa = bm.embed_attn(op, a, b, imm)
    x1, h = bm.mlp(xa)
    hu = xa @ bm.W["up"].T + bm.b_up
    hg = xa @ bm.W["gate"].T + bm.b_gate
    inner = {"up": xa, "gate": xa, "down": h}
    G = spd.g_eval(inner)                                   # name -> (N,C)
    comps = {k: d.comp_mats() for k, d in spd.D.items()}    # (C,o,i)
    Wf = {k: c.sum(0) for k, c in comps.items()}
    ref = bm.reference(a, b)
    OPS_ = bm.ops
    opm = {o: torch.from_numpy(opname == o) for o in OPS_}
    fwd = mlp_fwd(bm)

    from analysis.interp_spd.substrate import BUS_DIM as bm_busdim

    def exact_with(ap, per_op_rel=False):
        ybus = fwd(xa, ap)
        x1m = x1.clone(); x1m[:, bm.bus_dims] = ybus   # xa bus dims are 0
        got = bm.decode(x1m)
        ex = {o: float((got[o][opm[o]] == ref[o][opm[o]]).double().mean()) for o in OPS_}
        y0 = x1[:, bm.bus_dims]
        rel = float((((ybus - y0) / rms(y0)) ** 2).mean())
        if per_op_rel:   # op-selected bus dim, normalised by that dim's RMS
            dims = {o: bm.bus_dims.index(bm_busdim[o]) for o in OPS_}
            ex["relmse"] = {o: float((((ybus[opm[o], dims[o]] - y0[opm[o], dims[o]])
                                       / rms(y0[:, dims[o]])) ** 2).mean()) for o in OPS_}
        return ex, rel

    # (a) all components (pure SPD sum); (b) per-token g>0.5 masks;
    # (b') per-token g>0.5 masks + the faithfulness delta (W - W_full) always on
    ap_all = {k: (lambda x, W=Wf[k]: x @ W.T) for k in spd.D}
    hard = {k: (G[k] > 0.5).to(DT) for k in spd.D}

    def ap_masked(k, delta, mask_override=None):
        d = spd.D[k]
        m = hard[k] if mask_override is None else mask_override

        def f(x, d=d, m=m, k=k):
            y = d.apply(x, m if x.shape[0] == m.shape[0] else None)
            if delta:
                y = y + x @ (d.W - Wf[k]).T
            return y
        return f
    ex_all, rel_all = exact_with(ap_all)
    ex_g, rel_g = exact_with({k: ap_masked(k, False) for k in spd.D})
    ex_gd, rel_gd = exact_with({k: ap_masked(k, True) for k in spd.D})

    # per-component importance stats per op
    comp_stats = {}
    imp_sets = {o: {k: [] for k in spd.D} for o in OPS_ + ["UNION"]}
    for k in spd.D:
        act = (G[k] > 0.5).to(DT)
        for c in range(spd.D[k].C):
            st = {o: float(act[opm[o], c].mean()) for o in OPS_}
            st["mean_g"] = float(G[k][:, c].mean())
            st["norm"] = float(comps[k][c].norm())
            comp_stats[f"{k}{c}"] = st
            for o in OPS_:
                if st[o] >= 0.5:
                    imp_sets[o][k].append(c)
            if max(st[o] for o in OPS_) >= 0.5:
                imp_sets["UNION"][k].append(c)

    # component self-knockout (all comps + delta, minus component c), per op
    knock = {}
    for k in spd.D:
        for c in range(spd.D[k].C):
            m = torch.ones(xa.shape[0], spd.D[k].C, dtype=DT); m[:, c] = 0.0
            ap = {kk: (lambda x, W=bm.W[kk]: x @ W.T) for kk in spd.D}
            ap[k] = ap_masked(k, True, m)
            ex, _ = exact_with(ap, per_op_rel=True)
            knock[f"{k}{c}"] = ex
    # g-importance vs own-knockout agreement (per op, over all components)
    agree = {}
    for o in OPS_:
        pred = {f"{k}{c}" for k in spd.D for c in imp_sets[o][k]}
        true = {n for n, ex in knock.items() if ex[o] < 1.0}
        tp = len(pred & true)
        agree[o] = dict(n_pred=len(pred), n_true=len(true), tp=tp,
                        prec=tp / len(pred) if pred else None,
                        rec=tp / len(true) if true else None)
        for tol in (1e-8, 1e-4):   # MSE semantics: knockout moves the op's bus by > tol (rel MSE)
            tr = {n for n, ex in knock.items() if ex["relmse"][o] > tol}
            tq = len(pred & tr)
            agree[o][f"mse{tol:g}"] = dict(n_true=len(tr), tp=tq,
                                           prec=tq / len(pred) if pred else None,
                                           rec=tq / len(tr) if tr else None)

    # designed slices: faithfulness, cosine, importance mass
    sl = bm.slices()
    per_slice = {}
    for s in sl:
        mat, kind, j, nm = s
        Ws = bm.W[mat][j, :] if kind == "row" else bm.W[mat][:, j]
        cs = comps[mat][:, j, :] if kind == "row" else comps[mat][:, :, j]   # (C,len)
        nW = float(Ws.norm())
        full = cs.sum(0)
        cn = comps[mat].flatten(1).norm(dim=1).clamp(min=1e-300)
        cos = (cs @ Ws).abs() / (cn * nW)
        best = int(cos.argmax())
        # normalised-coordinate cosine (the coordinates SPD optimised in)
        d = spd.D[mat]
        Wt = d.Wt
        ct = torch.einsum("oc,ci->coi", d.U, d.V)
        Wts = Wt[j, :] if kind == "row" else Wt[:, j]
        cts = ct[:, j, :] if kind == "row" else ct[:, :, j]
        cos_t = (cts @ Wts).abs() / (ct.flatten(1).norm(dim=1).clamp(min=1e-300)
                                       * Wts.norm().clamp(min=1e-300))
        supp = Ws != 0
        rec = dict(faith_rel_err=float((full - Ws).norm() / nW),
                   # on the designed support only (is the unit's OWN weight there?)
                   faith_onsupp_rel_err=float((full[supp] - Ws[supp]).norm() / nW),
                   # off-support leakage of this slice (garbage in other rows/cols)
                   leak=float(full[~supp].norm() / nW),
                   proj_all=float((full @ Ws) / nW ** 2),
                   cos_best=float(cos.max()), cos_best_comp=best,
                   cos_best_norm_coords=float(cos_t.max()),
                   w_norm=nW)
        for o in OPS_ + ["UNION"]:
            ii = imp_sets[o][mat]
            # signed projection of the IMPORTANT components onto the designed
            # slice: 1 = they carry the unit's weight exactly, 0 = not at all
            rec[f"imp_mass_{o}"] = float((cs[ii].sum(0) @ Ws) / nW ** 2) if ii else 0.0
            rec[f"imp_norm_{o}"] = float(cs[ii].sum(0).norm() / nW) if ii else 0.0
        # g-importance of the best-cosine component
        rec["best_comp_active"] = {o: comp_stats[f"{mat}{best}"][o] for o in OPS_}
        per_slice[bm.slice_name(s)] = rec

    # precision / recall of SPD-predicted causal slices vs gold, per op
    pr = {}
    for o in OPS_ + ["UNION"]:
        pred = {n for n, r in per_slice.items() if r[f"imp_mass_{o}"] >= 0.5}
        true = set(gold[o]["circuit"])
        tp = len(pred & true)
        pr[o] = dict(n_pred=len(pred), n_gold=len(true), tp=tp,
                     prec=tp / len(pred) if pred else None,
                     rec=tp / len(true) if true else None,
                     false_pos=sorted(pred - true), false_neg=sorted(true - pred))

    # INTERP_SAE-style series alignment: units = 25 h columns (+ 25 contribs,
    # same series up to a constant), atoms = W_down components' inner acts;
    # plus W_up comps vs unit pre-acts and W_gate comps vs gate pre-acts.
    def series_align(Z, U):
        Cm = corr_cols(Z, U)
        best = Cm.max(0).values
        second = torch.topk(Cm, 2, dim=0).values[1] if Cm.shape[0] > 1 else torch.zeros_like(best)
        const = U.std(0) == 0
        best[const] = 0.0; second[const] = 0.0
        return best, second
    align = {}
    for k, U in (("down", h), ("up", hu), ("gate", hg)):
        Z = spd.D[k].inner(inner[k])
        best, second = series_align(Z, U)
        al = best >= 0.95
        ded = al & (second <= 0.8)
        align[k] = dict(frac_aligned=float(al.double().mean()),
                        frac_dedicated=float(ded.double().mean()),
                        per_unit={bm.unit_names[j]: dict(corr=float(best[j]), dedicated=bool(ded[j]))
                                  for j in range(bm.H)})
    # direction test at site h: |cos(v_c, e_j)| (W_down component read dir)
    Vd = spd.D["down"].V / spd.D["down"].s_in[None, :]
    Vd = Vd / Vd.norm(dim=1, keepdim=True).clamp(min=1e-300)
    dircos_h = Vd.abs().max(0).values
    align["down"]["dir_cos_h"] = {bm.unit_names[j]: float(dircos_h[j]) for j in range(bm.H)}

    # tiny-16 per-unit report
    tiny = {}
    for t in TINY16:
        unit = t[len("contrib_"):] if t.startswith("contrib_") else t
        mats = ["down"] if t.startswith("contrib_") else ["up", "gate", "down"]
        rows = {}
        for mat in mats:
            key = f"{mat}:{unit}"
            if key in per_slice:
                r = per_slice[key]
                rows[mat] = dict(faith_rel_err=r["faith_rel_err"],
                                 faith_onsupp_rel_err=r["faith_onsupp_rel_err"],
                                 leak=r["leak"], proj_all=r["proj_all"], cos=r["cos_best"],
                                 imp_mass_union=r["imp_mass_UNION"],
                                 best_comp_active=r["best_comp_active"],
                                 in_gold_union=key in gold["UNION"]["circuit"])
        tiny[t] = rows

    n_alive = {k: len(imp_sets["UNION"][k]) for k in spd.D}
    return dict(exact_all=ex_all, relmse_all=rel_all, exact_g=ex_g, relmse_g=rel_g,
                exact_g_delta=ex_gd, relmse_g_delta=rel_gd,
                n_important_union=n_alive, imp_sets={o: imp_sets[o] for o in imp_sets},
                pr=pr, g_vs_own_knockout=agree, per_slice=per_slice, align=align,
                tiny16=tiny, comp_stats=comp_stats, comp_knockout=knock)


def run(cfg):
    torch.set_num_threads(cfg.get("threads", 3))
    t0 = time.time()
    drop = ("zd1", "zd2", "zd3") if cfg.get("units", "all") == "nozd" else ()
    bm = BusMachine(drop=drop)
    gen = torch.Generator().manual_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    spd, sampler = build(cfg, bm, gen)
    hist = spd.faith_warmup(cfg["faith_warmup"], cfg["lr_warm"])
    hist += spd.train(sampler, cfg["steps"], cfg["lr"], gen, log_every=max(1, cfg["steps"] // 10))
    battery = bus_battery(n_per_op=cfg["n_eval_per_op"], seed=7, ops=bm.ops)
    gold_p = os.path.join(SCR, f"gold_{cfg.get('units', 'all')}.json")
    if os.path.exists(gold_p):
        gold = json.load(open(gold_p))
    else:
        gold = gold_acdc(bm, *battery)
        json.dump(gold, open(gold_p, "w"))
    sc = score(spd, bm, gold, battery)
    # post-hoc faithfulness polish (U,V only, importance fns frozen): restores
    # sum_c u_c v_c^T = W~ towards fp64 precision with minimal component
    # change, so byte-exactness can be scored separately from SPD's own
    # training residual.  Both pre- and post-polish scores are kept.
    sc_pre = {k: sc[k] for k in ("exact_all", "relmse_all", "exact_g", "relmse_g",
                                 "exact_g_delta", "relmse_g_delta", "n_important_union",
                                 "pr", "g_vs_own_knockout")}
    sc_pre["faith_rel_err"] = {k: v["faith_rel_err"] for k, v in sc["per_slice"].items()}
    sc_pre["per_slice"] = {k: {kk: v[kk] for kk in ("faith_rel_err", "faith_onsupp_rel_err", "leak",
                                                    "proj_all", "imp_mass_UNION", "cos_best")}
                           for k, v in sc["per_slice"].items()}
    sc_pre["tiny16"] = sc["tiny16"]
    if cfg["polish"] > 0:
        before = {k: d.comp_mats().clone() for k, d in spd.D.items()}
        hist += spd.faith_warmup(cfg["polish"], cfg["lr_polish"])
        drift = {k: float((d.comp_mats() - before[k]).flatten(1).norm(dim=1).sum()
                          / before[k].flatten(1).norm(dim=1).sum().clamp(min=1e-300))
                 for k, d in spd.D.items()}
        sc = score(spd, bm, gold, battery)
        sc["polish_rel_component_drift"] = drift   # sum_c ||dC_c|| / sum_c ||C_c||
    sc["pre_polish"] = sc_pre
    sc["cfg"] = {k: v for k, v in cfg.items() if k != "recon_fn"}
    sc["hist"] = hist
    sc["wall_s"] = time.time() - t0
    return sc


DEFAULT = dict(units="nozd", norm="std", p=1.0, C=25, seed=0, steps=4000, lr=3e-3, batch=1024,
               b_f=1e3, b_r=1.0, b_rl=1.0, b_i=1e-3, n_train=60000,
               faith_warmup=3000, lr_warm=1e-2, init="svd", polish=6000, lr_polish=1e-3,
               n_eval_per_op=2048, loss="lmse")


def tag_of(cfg):
    return f"s1{cfg['units']}_{cfg['norm']}_p{cfg['p']:g}_C{cfg['C']}_s{cfg['seed']}_{cfg['loss']}_{cfg['init']}_bi{cfg['b_i']:g}"


def _worker(cfg):
    out = os.path.join(SCR, "s1", tag_of(cfg) + ".json")
    if os.path.exists(out):
        return out
    try:
        r = run(cfg)
    except Exception as e:   # record failures honestly
        import traceback
        r = dict(cfg=cfg, error=repr(e), tb=traceback.format_exc())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(r, open(out, "w"), default=float)
    print(f"[done] {tag_of(cfg)}  wall={r.get('wall_s', 0):.0f}s "
          f"exact_all={r.get('exact_all')} ", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    for k, v in DEFAULT.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--variants", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    base = {k: getattr(args, k) for k in DEFAULT}
    if args.sweep or args.variants:
        cfgs = []
        if args.sweep:
            for norm, p, C, seed in itertools.product(("std", "raw"), (0.5, 1.0), (25, 50), (0, 1, 2)):
                cfgs.append(dict(base, norm=norm, p=p, C=C, seed=seed))
        if args.variants:
            for seed in (0, 1, 2):
                cfgs.append(dict(base, loss="ulp", seed=seed))     # byte-aware loss
                cfgs.append(dict(base, loss="mse", seed=seed))     # plain MSE (paper default)
                cfgs.append(dict(base, init="rand", seed=seed))    # random init (paper default)
                cfgs.append(dict(base, b_i=1e-4, seed=seed))       # weaker sparsity
                cfgs.append(dict(base, b_i=1e-2, seed=seed))       # stronger sparsity
                cfgs.append(dict(base, units="all", seed=seed))    # full MLP incl. the §574 zd triple
        cfgs.sort(key=lambda c: -c["C"])                            # long jobs first
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.procs) as pool:
            for _ in pool.imap_unordered(_worker, cfgs):
                pass
    else:
        base["threads"] = 12
        r = run(base)
        out = os.path.join(SCR, "s1_single_" + tag_of(base) + ".json")
        json.dump(r, open(out, "w"), default=float)
        print(json.dumps({k: r[k] for k in ("exact_all", "relmse_all", "exact_g", "exact_g_delta",
                                            "n_important_union", "wall_s")}, indent=1))
        for o, v in r["pr"].items():
            print(o, {k: v[k] for k in ("n_pred", "n_gold", "tp", "prec", "rec")})
        print("hist", r["hist"][-1])
        print("tiny16", json.dumps(r["tiny16"], indent=0)[:3000])


if __name__ == "__main__":
    main()
