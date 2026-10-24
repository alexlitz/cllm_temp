# sweep_align.py — the SAE sweep + unit-alignment analysis + ablations.
#
#   sites: x1 (residual post-MLP, d=64) and h (MLP hidden, d=25)
#   sizes {2,4,8,16,32} x site-d  (128..2048 for x1; 50..800 for h)
#   methods: SAE-L1 (lam grid), SAE-TopK (k in {4,8,16}), NMF (K<=d only:
#            NMF cannot go overcomplete — a bake-off fact), AA
#   seeds {0,1,2} for SAEs;  RAW and STD (per-dim standardized) variants —
#   the STD variant separates "SAE fails because of dynamic range" (the
#   1e-9-scale sink dims) from genuine superposition.
#
# THE testbed metrics, per dictionary:
#   series alignment : per unit, best atom by |Pearson corr| of activation
#                      series (corr>=0.95 aligned; dedicated if the atom's
#                      2nd-best unit corr <= 0.8)
#   direction align  : max |cosine| between atom decoder direction and the
#                      unit's ground-truth direction (x1: W_down column /
#                      attn basis dim; h: hidden basis vector e_j)
#   dead atoms       : max eval activation < 1e-6
#   tiny-unit probe  : units with |series|max < 1e-5 (sink lanes, 1/b, the
#                      1/SCALE-weighted contributions) tracked separately
#
# Ablation scoring (see ablation_check): zero-atom vs zero-unit causality.
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from analysis.interp_sae import dictionaries as dd

OUT_DIR = "/dev/shm/sae_results"
CORPUS = "/dev/shm/sae_corpus.pt"


def corr_cols(A, B):
    A = A - A.mean(0, keepdim=True)
    B = B - B.mean(0, keepdim=True)
    A = A / A.norm(dim=0, keepdim=True).clamp(min=1e-30)
    B = B / B.norm(dim=0, keepdim=True).clamp(min=1e-30)
    return (A.T @ B).abs()


def unit_matrix(split):
    fams, series, names = [], [], []
    for grp, fam in (("unit_h", "mlp"), ("unit_attn", "attn_sink"),
                     ("unit_contrib", "contrib"), ("unit_l2", "layer2")):
        for nm, s in split[grp].items():
            names.append(nm); series.append(s); fams.append(fam)
    return torch.stack(series, dim=1), names, fams


def unit_directions(split, site, corpus):
    """ground-truth residual direction per unit (x1 site): MLP/contrib units
    -> W_down column; attn units -> basis dim; h site -> hidden basis vector."""
    from analysis.interp_sae.minflop_machine import MinFlopLayerMachine, D
    m = MinFlopLayerMachine()
    ev = split
    dirs = {}
    if site == "h":
        for nm in ev["unit_h"]:
            dirs[nm] = None            # e_j handled by caller (d matches)
        return dirs
    Wd = m.W_down                                       # (64,H)
    dim_of = {nm: (dim if (dim is not None) else None)
              for nm, dim in []}
    for j, nm in enumerate(m.unit_names):
        col = Wd[:, j]
        dirs[nm] = col if col.abs().max() > 0 else None
    for nm in ev["unit_attn"]:
        if nm.startswith("sink_w"):
            dirs[nm] = torch.eye(64)[D["sink"] + int(nm[-1])]
        elif nm == "sinkval_1/b":
            dirs[nm] = torch.eye(64)[D["sinkval"]]
        else:
            dirs[nm] = torch.eye(64)[D["qf"]]
    for nm in ev["unit_contrib"]:
        base = nm[len("contrib_"):].rsplit("_dim", 1)[0]
        if base in dirs and dirs[base] is not None:
            dirs[nm] = dirs[base]
        else:
            dirs[nm] = None
    return dirs


def align_metrics(z, U, W_dec, udirs):
    """returns (best_idx, best_corr, second_corr, best_dir_cos)."""
    C = corr_cols(z.double(), U.double())              # (K,U)
    best = C.max(dim=0)
    second = torch.topk(C, 2, dim=0).values[1]
    dircos = torch.zeros(U.shape[1])
    if W_dec is not None and udirs is not None:
        Wn = W_dec.double() / W_dec.double().norm(dim=0, keepdim=True).clamp(min=1e-30)
        for u, dvec in enumerate(udirs):
            if dvec is None:
                dircos[u] = float("nan")
            else:
                dv = (dvec.double() / dvec.double().norm().clamp(min=1e-30))
                dircos[u] = float((Wn.T @ dv).abs().max())
    return best.indices, best.values, second, dircos


def run_site(site, Xtr, Xev, U_ev, names, fams, udirs, sizes_mult=(2, 4, 8, 16, 32),
             quick=False, seeds=(0, 1, 2), norm=False):
    d = Xtr.shape[1]
    results = []
    scale = Xtr.std(dim=0).clamp(min=1e-12) if norm else torch.ones(d)
    Xtr, Xev = Xtr / scale, Xev / scale
    if norm:   # constant dims (e.g. the softmax1 sink-bias lane) carry no
        const = Xtr.std(0) < 1e-9   # variance — zero them, the bias absorbs them
        Xtr[:, const] = 0.0; Xev[:, const] = 0.0
    uscale = U_ev.abs().max(0).values.clamp(min=1e-30)
    # lambda RELATIVE to data scale (abs lambda is meaningless across sites):
    lamdas = [x * float(Xtr.std()) for x in ((1.0,) if quick else (0.3, 1.0, 3.0))]
    for mult in sizes_mult:
        K = mult * d
        runs = []
        for lam in lamdas:
            for seed in seeds:
                sae = dd.SAE(d, K, l1=lam, seed=seed,
                             steps=1200 if quick else 4000).fit(Xtr)
                runs.append((f"sae_l1_{lam:g}_s{seed}", sae))
        for k in (4, 8, 16):
            for seed in (seeds[0],):
                sae = dd.SAE(d, K, topk=k, seed=seed,
                             steps=1200 if quick else 4000).fit(Xtr)
                runs.append((f"sae_topk{k}", sae))
        if K <= d:
            runs.append(("nmf", dd.NMFDict(K).fit(Xtr)))
        if not quick:
            runs.append(("aa", dd.ArchetypalDict(K).fit(Xtr[:12000])))

        for tag, model in runs:
            z = model.encode(Xev)
            rec = model.recon(Xev)
            idxs, bests, seconds, dircos = align_metrics(
                z, U_ev, getattr(model, "W_dec", None), udirs)
            aligned = bests >= 0.95
            dedicated = aligned & (seconds <= 0.8)
            dead = int((z.max(0).values < 1e-6).sum())
            tiny = U_ev.abs().max(0).values < 1e-5
            r = dict(site=site, norm=norm, K=K, method=tag,
                     fvu=dd.fvu(Xev, rec), l0=dd.l0(z), dead_atoms=dead,
                     frac_aligned=float(aligned.float().mean()),
                     frac_dedicated=float(dedicated.float().mean()),
                     frac_diralign=float(torch.from_numpy(
                         np.asarray([np.isnan(c) for c in dircos.tolist()]))
                         .logical_not().logical_and(
                             torch.from_numpy(
                                 np.asarray([c >= 0.9 if not np.isnan(c) else False
                                             for c in dircos.tolist()]))).float().mean()),
                     n_tiny=int(tiny.sum()),
                     tiny_aligned=float(aligned[tiny].float().mean()) if tiny.any() else None,
                     tiny_dedicated=float(dedicated[tiny].float().mean()) if tiny.any() else None,
                     mean_dir=float(np.nanmean(dircos.numpy())) if len(dircos) else None,
                     )
            r["per_unit"] = {names[u]: dict(
                corr=float(bests[u]), dedicated=bool(dedicated[u]),
                dir_cos=(None if np.isnan(dircos[u]) else float(dircos[u])),
                atom=int(idxs[u]), family=fams[u], tiny=bool(tiny[u]),
                unit_scale=float(uscale[u]))
                for u in range(U_ev.shape[1])}
            results.append(r)
            print(f"  [{site}{'/std' if norm else ''} K={K:5d}] {tag:18s} "
                  f"fvu={r['fvu']:.4f} L0={r['l0']:6.1f} dead={dead:4d} "
                  f"al={r['frac_aligned']:.2f} ded={r['frac_dedicated']:.2f} "
                  f"dir={r['frac_diralign']:.2f}"
                  + (f" tiny_al={r['tiny_aligned']:.2f}" if r['tiny_aligned'] is not None else ""),
                  flush=True)
    return results


def ablation_check(corpus, site="x1"):
    """Zero-atom vs zero-unit causality for the best-matching atoms at K=16*d.
    (a) machine-side: zero the unit's hidden column -> residual write changes
        -> how much of the residual (x1) changes / would corrupt any reader;
    (b) sae-side: zero the atom -> variance removed from the SAE recon of the
        unit's residual contribution.
    (c) OUTPUT causality (added 2026-10-24, needs the stream-consuming
        readout): recompute `out` with the unit column zeroed (machine-side)
        and with x1 replaced by the atom-ablated SAE recon (sae-side) ->
        fraction of eval rows still byte-exact.  Before the readout fix no
        unit could move `out`, so this column was structurally 1.0.
    Flags 'aligned-but-ablates-nothing' atoms."""
    from analysis.interp_sae.minflop_machine import MinFlopLayerMachine
    m = MinFlopLayerMachine()
    ev = corpus["eval"]
    op, a, b, imm = ev["op"], ev["a"], ev["b"], ev["imm"]
    U, names, fams = unit_matrix(ev)
    Xtr, Xev = corpus["train"][site], ev[site]
    K = 16 * 64
    sae = dd.SAE(64, K, l1=3e-3, seed=0, steps=4000).fit(Xtr)
    z = sae.encode(Xev)
    idxs, bests, seconds, _ = align_metrics(z, U, sae.W_dec, None)
    base = m(op, a, b, imm)
    out_ref = base["out"].round().to(torch.int64)

    def out_exact(x1_hat, h_hat=None):
        o = m.readout(x1_hat.double(), a, b, imm, op,
                      base["h"] if h_hat is None else h_hat)[0]
        return float((o.round().to(torch.int64) == out_ref).float().mean())

    # control: output exactness under the UN-ablated SAE recon (the atom-ablated
    # number is only interpretable against this baseline)
    recon_full = sae.recon(Xev).double()
    out_exact_recon = out_exact(recon_full)

    # units to test: all MLP units with corr >= 0.5, else the top-5 by corr
    cand = [u for u in range(U.shape[1]) if fams[u] == "mlp"]
    sel = [u for u in cand if bests[u] >= 0.5]
    if not sel:
        sel = sorted(cand, key=lambda u: -bests[u])[:5]
    rows = []
    for u in sel:
        nm = names[u]
        j = int(idxs[u])
        hz = base["h"].clone(); hz[:, u] = 0.0
        x1z = base["xa"] + hz @ m.W_down.T
        resid_delta = float((x1z - base["x1"]).abs().max())
        zz = z.clone(); zz[:, j] = 0.0
        recz = zz @ sae.W_dec.T + sae.b_dec
        contrib = base["h"][:, u].unsqueeze(1) * m.W_down[:, u]  # (N,64)
        def resid_v(rec):
            r = rec.double() - base[site].double()
            cn = contrib / contrib.norm(dim=0, keepdim=True).clamp(min=1e-30)
            return float((r @ cn.T).diag().var())
        v_full = resid_v(sae.recon(Xev).float())
        v_abl = resid_v(recz.float())
        removed = 1.0 - v_abl / max(v_full, 1e-30)
        rows.append(dict(unit=nm, atom=j, corr=float(bests[u]),
                         machine_resid_delta=resid_delta,
                         sae_var_removed=removed,
                         out_exact_unit=out_exact(x1z, hz),
                         out_exact_atom=out_exact(recz.double()),
                         misleading=bool(bests[u] >= 0.95 and
                                         (resid_delta < 1e-9 or removed < 0.05)),
                         note="corr-threshold relaxed (no unit >= 0.95)" if bests[u] < 0.95 else ""))
    for r in rows:
        r["out_exact_recon_control"] = out_exact_recon
    return rows


def main():
    quick = "--quick" in sys.argv
    only_abl = "--ablate" in sys.argv
    os.makedirs(OUT_DIR, exist_ok=True)
    corpus = torch.load(CORPUS, weights_only=False)
    if not only_abl:
        all_results = []
        ev = corpus["eval"]
        U, names, fams = unit_matrix(ev)
        for site in ("x1", "h"):
            if site == "h":
                dh = corpus["train"]["h"].shape[1]
                # direction test at site h: hidden units are basis vectors
                # (mlp units occupy the first dh columns of U, same order)
                udirs = [torch.eye(dh)[:, u] if fams[u] == "mlp" else None
                         for u in range(U.shape[1])]
            else:
                dmap = unit_directions(ev, site, corpus)
                udirs = [dmap.get(nm) for nm in names]
            for norm in (False, True):
                print(f"=== SITE {site} {'std' if norm else 'raw'} ===", flush=True)
                res = run_site(site, corpus["train"][site], ev[site], U, names,
                               fams, udirs, quick=quick, norm=norm)
                all_results.extend(res)
    else:
        all_results = []
    print("=== ABLATIONS (x1, K=1024) ===", flush=True)
    abl = ablation_check(corpus, "x1")
    if only_abl:
        # preserve the sweep results from the full run; --ablate refreshes the
        # ablation block only (the original run clobbered the file twice)
        prev_p = os.path.join(OUT_DIR, "sweep.json")
        if os.path.exists(prev_p):
            try:
                all_results = json.load(open(prev_p)).get("results") or []
            except ValueError:
                pass
    for r in abl:
        print(f"  {r['unit']:18s} atom={r['atom']:4d} corr={r['corr']:.3f} "
              f"resid_delta={r['machine_resid_delta']:.2e} "
              f"var_removed={r['sae_var_removed']:.2f} "
              f"out_exact[unit]={r['out_exact_unit']:.4f} "
              f"out_exact[atom]={r['out_exact_atom']:.4f}"
              f"{'  <- MISLEADING' if r['misleading'] else ''}")
    with open(os.path.join(OUT_DIR, "sweep.json"), "w") as f:
        json.dump(dict(results=all_results, ablations=abl), f, indent=1)
    print(f"saved -> {OUT_DIR}/sweep.json")


if __name__ == "__main__":
    main()
