# run_s2.py — SPD on S2, wave-1's READ head (RoPE position match + bos sink,
# W_q/W_k/W_v/W_o 40x40, fp64), scored against zero-patch ground truth.
#
# Question (task Q3): does SPD assign ~0 importance to the head that zero-patch
# ACDC prunes entirely (the residual x already carries every row's bits)?
# Two output divergences:  "mse"   — standard SPD (MSE on the head's output
#                                    out = x + attn_out),
#                          "hinge" — behaviour-aware: squared hinge on each
#                                    decoded bit's margin to the 0.5 threshold
#                                    (zero loss while every bit decodes with
#                                    margin >= 0.25).
#
#   python analysis/interp_spd/run_s2.py --sweep
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_spd.spd import DT, SPD, Decomp, rms  # noqa: E402
from analysis.interp_spd.substrate import ReadHeadSubstrate  # noqa: E402

SCR = "/dev/shm/wave3_spd"


def head_fwd(rh):
    def fwd(x, ap):
        n, L, d = x.shape
        xf = x.reshape(-1, d)
        Q = ap["q"](xf).reshape(n, L, d)
        K = ap["k"](xf).reshape(n, L, d)
        V = ap["v"](xf).reshape(n, L, d)
        sc = (Q @ K.transpose(1, 2)) * rh.scale + rh.bias
        w = torch.softmax(torch.cat([torch.zeros_like(sc[..., :1]), sc], -1), -1)
        mix = (w[..., 1:] @ V).reshape(-1, d)
        return x + ap["o"](mix).reshape(n, L, d)
    return fwd


def clean_mix(rh, x):
    n, L, d = x.shape
    Q = x @ rh.W["q"].T; K = x @ rh.W["k"].T; V = x @ rh.W["v"].T
    sc = (Q @ K.transpose(1, 2)) * rh.scale + rh.bias
    w = torch.softmax(torch.cat([torch.zeros_like(sc[..., :1]), sc], -1), -1)
    return (w[..., 1:] @ V)


def zero_acdc(rh):
    """zero-patch ACDC over the 80 designed nonzero entries (reverse order),
    plus the per-matrix knockout census."""
    ents = []
    for m in ("q", "k", "v", "o"):
        nz = (rh.W[m] != 0).nonzero().tolist()
        ents += [(m, i, j) for i, j in nz]

    def ok(dead):
        W = {k: v.clone() for k, v in rh.W.items()}
        for m, i, j in dead:
            W[m][i, j] = 0.0
        return bool(rh.decode_ok(rh.forward(W)).all())
    dead, changed, sweeps = [], True, 0
    while changed:
        changed = False; sweeps += 1
        for e in reversed(ents):
            if e in dead:
                continue
            if ok(dead + [e]):
                dead.append(e); changed = True
    live = [e for e in ents if e not in dead]
    # forward-order ACDC (q first) — order sensitivity check
    dead2, changed = [], True
    while changed:
        changed = False
        for e in ents:
            if e in dead2:
                continue
            if ok(dead2 + [e]):
                dead2.append(e); changed = True
    live2 = [e for e in ents if e not in dead2]
    single = {}
    for e in ents:
        single[f"{e[0]}[{e[1]},{e[2]}]"] = ok([e])
    return dict(n_entries=len(ents), circuit_reverse=[f"{m}[{i},{j}]" for m, i, j in live],
                circuit_forward=[f"{m}[{i},{j}]" for m, i, j in live2], sweeps=sweeps,
                single_entry_knockout_breaks=sorted(k for k, v in single.items() if not v),
                per_matrix=rh.gold())


def build(cfg, rh, gen):
    x = rh.x
    xf = x.reshape(-1, rh.dim)
    mix = clean_mix(rh, x).reshape(-1, rh.dim)
    D = {}
    for m in ("q", "k", "v"):
        D[m] = Decomp(m, rh.W[m], xf, xf @ rh.W[m].T, cfg["C"], cfg["norm"], gen, init=cfg["init"])
    D["o"] = Decomp("o", rh.W["o"], mix, mix @ rh.W["o"].T, cfg["C"], cfg["norm"], gen, init=cfg["init"])
    out0 = rh.forward()
    vd = slice(rh.d_pos, rh.d_pos + 8)
    if cfg["norm"] == "std":
        osc = rms(out0.reshape(-1, rh.dim))
        osc = torch.where(osc > 0, osc, torch.ones_like(osc))
    else:
        osc = torch.full((rh.dim,), float(rms(out0.reshape(-1, rh.dim))[vd].median()), dtype=DT)
    bits = rh.x[:, :, vd]                               # incl. BOS row (no bits)

    if cfg["loss"] == "hinge":
        def recon_fn(y, y0, batch):
            sgn = 2.0 * batch["bits"] - 1.0              # +1 bit set, -1 clear
            marg = (y[..., vd] - 0.5) * sgn
            return torch.relu(0.25 - marg).pow(2).mean() * 16.0
    else:
        def recon_fn(y, y0, batch):
            return (((y - y0) / osc) ** 2).mean()
    spd = SPD(D, head_fwd(rh), osc, dict(cfg, recon_fn=recon_fn))
    n = x.shape[0]

    def sampler():
        idx = torch.randint(0, n, (cfg["batch"],), generator=gen)
        xb = x[idx]
        return {"x": xb, "y0": out0[idx], "bits": bits[idx],
                "inner_inputs": {"q": xb.reshape(-1, rh.dim), "k": xb.reshape(-1, rh.dim),
                                 "v": xb.reshape(-1, rh.dim),
                                 "o": clean_mix(rh, xb).reshape(-1, rh.dim)}}
    return spd, sampler


@torch.no_grad()
def score(spd, rh, gold, rh_eval):
    x = rh_eval.x
    n, L, d = x.shape
    xf = x.reshape(-1, d)
    mix = clean_mix(rh_eval, x).reshape(-1, d)
    inner = {"q": xf, "k": xf, "v": xf, "o": mix}
    G = spd.g_eval(inner)
    fwd = head_fwd(rh_eval)
    comps = {k: dd.comp_mats() for k, dd in spd.D.items()}
    Wf = {k: c.sum(0) for k, c in comps.items()}
    out0 = rh_eval.forward()

    def evaluate(ap):
        y = fwd(x, ap)
        ok = rh_eval.decode_ok(y)
        rel = float((((y - out0)) ** 2).mean() / (out0 ** 2).mean())
        return float(ok.double().mean()), rel
    hard = {k: (G[k] > 0.5).to(DT) for k in spd.D}

    def ap_mask(k, delta, m=None):
        dd = spd.D[k]; m = hard[k] if m is None else m

        def f(z, dd=dd, m=m, k=k):
            y = dd.apply(z, m)
            if delta:
                y = y + z @ (dd.W - Wf[k]).T
            return y
        return f
    ex_all = evaluate({k: (lambda z, W=Wf[k]: z @ W.T) for k in spd.D})
    ex_g = evaluate({k: ap_mask(k, False) for k in spd.D})
    ex_gd = evaluate({k: ap_mask(k, True) for k in spd.D})
    # importance per matrix: fraction of tokens on which each comp is active
    act = {k: (G[k] > 0.5).double().mean(0) for k in spd.D}
    imp = {k: [c for c in range(spd.D[k].C) if act[k][c] >= 0.5] for k in spd.D}
    mass = {}
    for k in spd.D:
        W = rh.W[k]
        mass[k] = dict(
            n_important=len(imp[k]),
            imp_mass=float(comps[k][imp[k]].sum(0).norm() / W.norm()) if imp[k] else 0.0,
            mean_g=float(G[k].mean()),
            frac_tokens_any_active=float((G[k] > 0.5).any(1).double().mean()))
    # SPD-implied "important matrices" vs gold
    pred_mats = sorted(k for k in spd.D if mass[k]["imp_mass"] >= 0.5)
    # each matrix with ALL its components ablated (others full + delta): behaviour?
    abl = {}
    for k in spd.D:
        m0 = torch.zeros(xf.shape[0], spd.D[k].C, dtype=DT)
        ap = {kk: (lambda z, W=rh.W[kk]: z @ W.T) for kk in spd.D}
        ap[k] = ap_mask(k, True, m0)
        abl[k] = evaluate(ap)[0]
    # ablate exactly SPD's unimportant components (all matrices), keep important + delta
    ap = {}
    for k in spd.D:
        m = torch.zeros(xf.shape[0], spd.D[k].C, dtype=DT)
        m[:, imp[k]] = 1.0
        ap[k] = ap_mask(k, True, m)
    ex_imp_only = evaluate(ap)
    # alignment: designed diagonal entries -> best |cos| with a component
    al = {}
    for k in spd.D:
        nz = (rh.W[k] != 0).nonzero().tolist()
        cn = comps[k].flatten(1).norm(dim=1).clamp(min=1e-300)
        cs = [float((comps[k][:, i, j].abs() / cn).max()) for i, j in nz]
        al[k] = dict(mean_best_cos=sum(cs) / len(cs), frac_cos_ge_0_9=sum(c >= 0.9 for c in cs) / len(cs))
    return dict(exact_all=ex_all, exact_g=ex_g, exact_g_delta=ex_gd,
                exact_important_only_delta=ex_imp_only, matrix_importance=mass,
                spd_important_matrices=pred_mats, matrix_ablation_exact=abl,
                align=al)


def run(cfg):
    torch.set_num_threads(cfg.get("threads", 3))
    t0 = time.time()
    rh = ReadHeadSubstrate(n=256, nbytes=16, seed=5)
    rh_eval = ReadHeadSubstrate(n=256, nbytes=16, seed=6)       # held-out buffers
    gp = os.path.join(SCR, "gold_read.json")
    if os.path.exists(gp):
        gold = json.load(open(gp))
    else:
        gold = zero_acdc(rh_eval); json.dump(gold, open(gp, "w"))
    gen = torch.Generator().manual_seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    spd, sampler = build(cfg, rh, gen)
    hist = spd.faith_warmup(cfg["faith_warmup"], cfg["lr_warm"])
    hist += spd.train(sampler, cfg["steps"], cfg["lr"], gen, log_every=max(1, cfg["steps"] // 10))
    pre = score(spd, rh, gold, rh_eval)
    if cfg["polish"] > 0:   # same faith-only polish as S1 (importance fns frozen)
        hist += spd.faith_warmup(cfg["polish"], cfg["lr_polish"])
    sc = score(spd, rh, gold, rh_eval)
    sc["pre_polish"] = pre
    sc["gold"] = gold
    sc.update(cfg={k: v for k, v in cfg.items()}, hist=hist, wall_s=time.time() - t0)
    return sc


DEFAULT = dict(norm="std", loss="mse", p=1.0, C=40, seed=0, steps=3000, lr=3e-3, batch=32,
               b_f=1e3, b_r=1.0, b_rl=1.0, b_i=1e-3, faith_warmup=2000, lr_warm=1e-2,
               init="rand", polish=2000, lr_polish=1e-3)


def tag_of(c):
    return f"s2_{c['norm']}_{c['loss']}_p{c['p']:g}_C{c['C']}_s{c['seed']}_bi{c['b_i']:g}"


def _worker(cfg):
    out = os.path.join(SCR, "s2", tag_of(cfg) + ".json")
    if os.path.exists(out):
        return out
    try:
        r = run(cfg)
    except Exception as e:
        import traceback
        r = dict(cfg=cfg, error=repr(e), tb=traceback.format_exc())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(r, open(out, "w"), default=float)
    print(f"[done] {tag_of(cfg)} wall={r.get('wall_s', 0):.0f}s imp={r.get('spd_important_matrices')}",
          flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    for k, v in DEFAULT.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--grid_norm", default="std,raw")
    ap.add_argument("--grid_C", default="40,80")
    args = ap.parse_args()
    base = {k: getattr(args, k) for k in DEFAULT}
    if args.sweep:
        rh = ReadHeadSubstrate(n=256, nbytes=16, seed=6)
        gp = os.path.join(SCR, "gold_read.json")
        if not os.path.exists(gp):
            json.dump(zero_acdc(rh), open(gp, "w"))
        cfgs = [dict(base, norm=nm, loss=ls, p=p, C=C, seed=s)
                for nm, ls, p, C, s in itertools.product(args.grid_norm.split(","), ("mse", "hinge"),
                                                         (0.5, 1.0), [int(c) for c in args.grid_C.split(",")], (0, 1, 2))]
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.procs) as pool:
            for _ in pool.imap_unordered(_worker, cfgs):
                pass
    else:
        base["threads"] = 8
        r = run(base)
        print(json.dumps({k: r[k] for k in ("exact_all", "exact_g", "exact_g_delta",
                                            "exact_important_only_delta", "matrix_importance",
                                            "spd_important_matrices", "matrix_ablation_exact",
                                            "align", "wall_s")}, indent=1))
        print(r["hist"][-1])


if __name__ == "__main__":
    main()
