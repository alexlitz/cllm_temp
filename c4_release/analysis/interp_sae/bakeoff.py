# bakeoff.py — dictionary-vs-dictionary at matched compute, sizes where ALL
# methods can run (K = d and K = 2d; NMF cannot exceed d, so the >d grid in
# the main sweep is SAE/AA-only — a bake-off fact in itself).
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from analysis.interp_sae import dictionaries as dd
from analysis.interp_sae.sweep_align import (align_metrics, unit_directions,
                                             unit_matrix)

CORPUS = "/dev/shm/sae_corpus.pt"


def main():
    corpus = torch.load(CORPUS, weights_only=False)
    ev = corpus["eval"]
    U, names, fams = unit_matrix(ev)
    out = []
    for site in ("x1", "h"):
        d = corpus["train"][site].shape[1]
        if site == "h":
            udirs = [torch.eye(d)[:, u] if fams[u] == "mlp" else None
                     for u in range(U.shape[1])]
        else:
            dmap = unit_directions(ev, site, corpus)
            udirs = [dmap.get(nm) for nm in names]
        for norm in (False, True):
            Xtr, Xev = corpus["train"][site], ev[site]
            scale = Xtr.std(dim=0).clamp(min=1e-12) if norm else torch.ones(d)
            Xtr, Xev = Xtr / scale, Xev / scale
            if norm:
                const = Xtr.std(0) < 1e-9
                Xtr[:, const] = 0.0; Xev[:, const] = 0.0
            for mult in (1, 2):
                K = mult * d
                runs = []
                for c in (0.3, 1.0, 3.0):
                    runs.append((f"sae_l1_c{c}", dd.SAE(
                        d, K, l1=c * float(Xtr.std()), seed=0, steps=4000).fit(Xtr)))
                for k in (4, 8, 16):
                    runs.append((f"sae_topk{k}", dd.SAE(
                        d, K, topk=k, seed=0, steps=4000).fit(Xtr)))
                if K <= d:
                    runs.append(("nmf", dd.NMFDict(K).fit(Xtr)))
                runs.append(("aa", dd.ArchetypalDict(K).fit(Xtr[:12000])))
                for tag, model in runs:
                    z = model.encode(Xev)
                    idxs, bests, seconds, dircos = align_metrics(
                        z, U, getattr(model, "W_dec", None), udirs)
                    aligned = bests >= 0.95
                    dedicated = aligned & (seconds <= 0.8)
                    r = dict(site=site, norm=norm, K=K, method=tag,
                             fvu=dd.fvu(Xev, model.recon(Xev)), l0=dd.l0(z),
                             dead=int((z.max(0).values < 1e-6).sum()),
                             frac_aligned=float(aligned.float().mean()),
                             frac_dedicated=float(dedicated.float().mean()))
                    out.append(r)
                    print(f"  [{site}{'/std' if norm else ''} K={K:4d}] {tag:14s} "
                          f"fvu={r['fvu']:.4f} L0={r['l0']:6.1f} dead={r['dead']:4d} "
                          f"al={r['frac_aligned']:.2f} ded={r['frac_dedicated']:.2f}",
                          flush=True)
    with open("/dev/shm/sae_results/bakeoff.json", "w") as f:
        json.dump(out, f, indent=1)
    print("saved -> /dev/shm/sae_results/bakeoff.json")


if __name__ == "__main__":
    main()
