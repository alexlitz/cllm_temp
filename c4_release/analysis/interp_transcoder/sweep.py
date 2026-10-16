# sweep.py — Q1 (feature<->designed-unit alignment) + Q3 (replacement
# fidelity) over the transcoder grid, plus matched-code SAE baselines.
#
#   transcoders: K in {25,50,100,200,400,800} (1x..32x the 25 MLP units)
#                ReLU+L1 c in {0.3,1,3}  |  TopK k in {2,4,8}
#                plain | skip ; norm raw | std ; seeds {0,1,2}
#   SAE baselines (same class with X=Y): sites h and x1, K in {50,200,800},
#                L1 c in {0.3,1,3} | TopK k in {4,8}; raw|std; seeds {0,1,2}
#
# Metrics per run (INTERP_SAE conventions; eval split, 15k tokens):
#   fvu, L0, dead latents; frac aligned/dedicated over the SAME 63-unit
#   ground-truth matrix as INTERP_SAE (U63) + over the 25 MLP units, the 18
#   LIVE (non-constant) MLP units, and the 12 per-output-dim function groups;
#   tiny_aligned over the 16 units INTERP_SAE called tiny (|max|<1e-5);
#   per-unit best corr + encoder read-span fraction of the best feature.
#   Fidelity (transcoders only): splice TC in place of the MLP in R1 (fp64),
#   per-op byte-exact fraction on a held-out 12x256 battery, both with the
#   trained decoder and after a closed-form fp64 decoder(+skip) refit;
#   error-node magnitude per op in integer units (median |dT|).
#
# Run: CUDA_VISIBLE_DEVICES=0 python analysis/interp_transcoder/sweep.py [--quick] [--part tc|sae]
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_transcoder.transcoders import (  # noqa: E402
    Transcoder, align, build_corpus, function_groups)
from analysis.interp_transcoder.substrate import (  # noqa: E402
    OPS, MLP_OPS, R1Machine, mixed_battery, ref_result)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
torch.set_num_threads(6)


def ground_truth(c, M):
    ev = c["eval"]
    U63 = ev["U63"]
    names63, fams63 = ev["U63_names"], ev["U63_fams"]
    tiny63 = (U63.abs().max(0).values < 1e-5)
    H = ev["h"]
    live = H.abs().max(0).values > 0
    G = function_groups(ev["xa"], H, M.unit_names, M.W_down)
    Gm = torch.stack(list(G.values()), 1)
    return dict(U63=U63, names63=names63, fams63=fams63, tiny63=tiny63,
                H=H, live=live, G=Gm, gnames=list(G.keys()))


def read_span_frac(We_raw, M):
    """for each MLP unit: fraction of each feature's (raw-space) encoder norm
    lying in span(W_up row, W_gate row) of that unit -> (K,H)."""
    out = torch.zeros(We_raw.shape[0], M.H, dtype=torch.float64)
    En = We_raw / We_raw.norm(dim=1, keepdim=True).clamp(min=1e-300)
    for i in range(M.H):
        B = torch.stack([M.W_up[i], M.W_gate[i]], 1)
        B = B[:, B.norm(dim=0) > 0]
        Q, _ = torch.linalg.qr(B)
        out[:, i] = (En @ Q).norm(dim=1)
    return out


def score_align(z, gt, We_raw=None, M=None):
    r = {}
    idx63, b63, s63 = align(z, gt["U63"])
    al63 = b63 >= 0.95
    r["frac_aligned63"] = float(al63.double().mean())
    r["frac_dedicated63"] = float((al63 & (s63 <= 0.8)).double().mean())
    r["tiny_aligned63"] = float(al63[gt["tiny63"]].double().mean())
    idxh, bh, sh = align(z, gt["H"])
    alh = bh >= 0.95
    r["frac_aligned_mlp25"] = float(alh.double().mean())
    r["frac_aligned_live18"] = float(alh[gt["live"]].double().mean())
    r["frac_dedicated_live18"] = float((alh & (sh <= 0.8))[gt["live"]].double().mean())
    idxg, bg, sg = align(z, gt["G"])
    r["frac_aligned_groups12"] = float((bg >= 0.95).double().mean())
    r["per_unit_corr"] = {n: round(float(v), 4) for n, v in zip(names_h(M, gt), bh)}
    r["per_group_corr"] = {n: round(float(v), 4) for n, v in zip(gt["gnames"], bg)}
    if We_raw is not None:
        rs = read_span_frac(We_raw, M)
        r["per_unit_readspan"] = {n: round(float(rs[int(idxh[i]), i]), 4)
                                  for i, n in enumerate(M.unit_names)}
    return r


def names_h(M, gt):
    return M.unit_names


def fidelity(tc, M, bat, refit=False):
    ops, a, b, imm = bat
    f_true = M.forward(ops, a, b, imm)
    f = M.forward(ops, a, b, imm, mlp_fn=tc.predict)
    opn = np.asarray(ops)
    ex, err = {}, {}
    for o in OPS:
        sel = torch.from_numpy(np.nonzero(opn == o)[0])
        ref = ref_result(o, a[sel], b[sel], imm[sel])
        ex[o] = float((f["out"][sel] == ref).double().mean())
        tkey = {"DIV": "QF", "MOD": "QF", "SHL": None, "SHR": None}.get(o, o)
        if tkey:
            dT = (f["T"][tkey][sel] - f_true["T"][tkey][sel]).abs()
            err[o] = float(dT.median())
    e = (f_true["mlp_out"] - f["mlp_out"])
    return dict(exact=ex, err_med_dT=err,
                err_rms_offsupport=float(e[:, [j for j in range(64) if j not in (52, 53, 54, 57, 59)]].pow(2).mean().sqrt()),
                err_rms_support=float(e[:, [52, 53, 54, 57, 59]].pow(2).mean().sqrt()),
                mlp_ops_mean=float(np.mean([ex[o] for o in MLP_OPS])),
                inert_ops_mean=float(np.mean([ex[o] for o in OPS if o not in MLP_OPS])))


def run_tc(c, gt, M, bat, K, kw, skip, norm, seed, steps):
    tr, ev = c["train"], c["eval"]
    t0 = time.time()
    tc = Transcoder(64, 64, K, seed=seed, norm=norm, skip=skip, steps=steps, **kw)
    tc.fit(tr["xa"], tr["y"])
    z = tc.encode(ev["xa"])
    yp = tc.predict(ev["xa"], z)
    ye = ev["y"]
    sup = [52, 53, 54, 57, 59]
    fvu_d = (((yp - ye) ** 2).sum(0) / ((ye - ye.mean(0)) ** 2).sum(0).clamp(min=1e-300))[sup]
    r = dict(kind="transcoder", K=K, method=("topk%d" % kw["topk"]) if "topk" in kw else ("l1_%g" % kw["l1"]),
             skip=skip, norm=norm, seed=seed,
             fvu_support=float(fvu_d.mean()), fvu_per_dim=[float(v) for v in fvu_d],
             l0=float((z > 0).sum(1).double().mean()),
             dead=int((z.max(0).values <= 0).sum()))
    r.update(score_align(z, gt, tc.We_raw, M))
    r["fid"] = fidelity(tc, M, bat)
    tc.refit_decoder_fp64(tr["xa"], tr["y"])
    r["fid_refit"] = fidelity(tc, M, bat)
    r["wall"] = time.time() - t0
    return r


def run_sae(c, gt, M, site, K, kw, norm, seed, steps):
    tr, ev = c["train"], c["eval"]
    Xtr = tr["h"] if site == "h" else tr["xa"] + tr["y"]
    Xev = ev["h"] if site == "h" else ev["xa"] + ev["y"]
    t0 = time.time()
    sae = Transcoder(Xtr.shape[1], Xtr.shape[1], K, seed=seed, norm=norm, steps=steps, **kw)
    sae.fit(Xtr, Xtr)
    z = sae.encode(Xev)
    rec = sae.predict(Xev, z)
    fvu = float(((rec - Xev) ** 2).sum() / ((Xev - Xev.mean(0)) ** 2).sum())
    r = dict(kind="sae", site=site, K=K,
             method=("topk%d" % kw["topk"]) if "topk" in kw else ("l1_%g" % kw["l1"]),
             norm=norm, seed=seed, fvu=fvu, l0=float((z > 0).sum(1).double().mean()),
             dead=int((z.max(0).values <= 0).sum()))
    r.update(score_align(z, gt, None, M))
    r["wall"] = time.time() - t0
    return r


def main():
    quick = "--quick" in sys.argv
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "tc"
    c = build_corpus()
    M = R1Machine()
    gt = ground_truth(c, M)
    bat = mixed_battery(256, seed=999)
    steps = 1000 if quick else 3000
    seeds = (0,) if quick else (0, 1, 2)
    out = []
    path = os.path.join(RES, f"sweep_{part}{'_quick' if quick else ''}.json")
    if part == "tc":
        Ks = (25, 200) if quick else (25, 50, 100, 200, 400, 800)
        meths = [dict(l1=c_) for c_ in (0.3, 1.0, 3.0)] + [dict(topk=k) for k in (2, 4, 8)]
        for norm in ("std", "raw"):
            for skip in (False, True):
                for K in Ks:
                    for kw in meths:
                        for s in seeds:
                            r = run_tc(c, gt, M, bat, K, kw, skip, norm, s, steps)
                            out.append(r)
                            print(f"[tc {norm} skip={int(skip)} K={K:4d} {r['method']:7s} s{s}] "
                                  f"fvu={r['fvu_support']:.3e} L0={r['l0']:.1f} dead={r['dead']} "
                                  f"al63={r['frac_aligned63']:.3f} live18={r['frac_aligned_live18']:.3f} "
                                  f"grp={r['frac_aligned_groups12']:.3f} tiny={r['tiny_aligned63']:.2f} "
                                  f"fidMLP={r['fid']['mlp_ops_mean']:.3f} inert={r['fid']['inert_ops_mean']:.3f} "
                                  f"| refit MLP={r['fid_refit']['mlp_ops_mean']:.3f} inert={r['fid_refit']['inert_ops_mean']:.3f} "
                                  f"({r['wall']:.1f}s)", flush=True)
                        with open(path, "w") as f:
                            json.dump(out, f)
    else:
        Ks = (50, 200) if quick else (50, 200, 800)
        meths = [dict(l1=c_) for c_ in (0.3, 1.0, 3.0)] + [dict(topk=k) for k in (4, 8)]
        for site in ("h", "x1"):
            for norm in ("std", "raw"):
                for K in Ks:
                    for kw in meths:
                        for s in seeds:
                            r = run_sae(c, gt, M, site, K, kw, norm, s, steps)
                            out.append(r)
                            print(f"[sae {site} {norm} K={K:4d} {r['method']:7s} s{s}] fvu={r['fvu']:.3e} "
                                  f"L0={r['l0']:.1f} al63={r['frac_aligned63']:.3f} "
                                  f"live18={r['frac_aligned_live18']:.3f} grp={r['frac_aligned_groups12']:.3f} "
                                  f"tiny={r['tiny_aligned63']:.2f} ({r['wall']:.1f}s)", flush=True)
                    with open(path, "w") as f:
                        json.dump(out, f)
    with open(path, "w") as f:
        json.dump(out, f)
    print("saved", path)


if __name__ == "__main__":
    main()
