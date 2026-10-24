# probe.py — atom-space linear probes: is a designed unit's information
# PRESENT in the SAE code (superposed) even when NO single atom matches it?
# Ridge probe R^2 from atom activations z -> unit series, vs the single-atom
# best corr.  High probe-R2 + low single-atom corr = SUPERPOSITION (info
# present, not monosemantic); low both = info ABSENT (e.g. tiny-magnitude
# units under L1).
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from analysis.interp_sae import dictionaries as dd
from analysis.interp_sae.sweep_align import unit_matrix, corr_cols

CORPUS = "/dev/shm/sae_corpus.pt"


def probe_r2(Z, U, lam_rel=1e-6):
    """closed-form ridge R2 per unit column (train on first 80% rows);
    lambda scaled to the code's magnitude (raw-scale sites have |z|~1e6).

    Constant-target columns get R2 = NaN (with a `constant` mask) instead of
    the old 1 - 0/1e-30 = 1.0: the 2026-10-16 erratum traced the "14/16 tiny
    units are probeable" claim to exactly that 0/0 (dead constants scored
    R2 = 1.0)."""
    n = Z.shape[0]
    cut = int(n * 0.8)
    Ztr, Utr = Z[:cut].double(), U[:cut].double()
    Zev, Uev = Z[cut:].double(), U[cut:].double()
    lam = lam_rel * float(Ztr.pow(2).mean())
    A = torch.linalg.solve(Ztr.T @ Ztr + lam * torch.eye(Ztr.shape[1]),
                           Ztr.T @ Utr)
    pred = Zev @ A
    ss_res = ((pred - Uev) ** 2).sum(0)
    ss_tot = ((Uev - Uev.mean(0)) ** 2).sum(0)
    # degenerate iff the eval target is constant (dead units are all-0 series)
    const = ss_tot < 1e-24 * Uev.abs().max(0).values.clamp(min=1e-30) ** 2
    r2 = 1 - ss_res / ss_tot.clamp(min=1e-300)
    return torch.where(const, torch.full_like(r2, float("nan")), r2), const


def main():
    corpus = torch.load(CORPUS, weights_only=False)
    out = []
    for site in ("x1", "h"):
        ev = corpus["eval"]
        U, names, fams = unit_matrix(ev)
        Xtr, Xev = corpus["train"][site], ev[site]
        for K, c in ((512, 0.3), (512, 1.0), (1024, 1.0)):
            lam = c * float(Xtr.std())
            sae = dd.SAE(Xtr.shape[1], K, l1=lam, seed=0, steps=4000).fit(Xtr)
            z = sae.encode(Xev)
            C = corr_cols(z.double(), U.double())
            best = C.max(0).values
            r2, const = probe_r2(z, U.double())
            tiny = U.abs().max(0).values < 1e-5
            for u, nm in enumerate(names):
                out.append(dict(site=site, K=K, c=c, unit=nm, family=fams[u],
                                best_corr=float(best[u]), probe_r2=float(r2[u]),
                                constant=bool(const[u]), tiny=bool(tiny[u])))
            live = out[-len(names):]
            m = lambda sel: (sum((o["probe_r2"] > 0.9) and not o["constant"]
                                 for o in live if sel(o)),
                             sum(1 for o in live if sel(o) and not o["constant"]))
            n_r2, n_tot = m(lambda o: True)
            n_tiny_r2, n_tiny = m(lambda o: o["tiny"])
            print(f"[{site} K={K} c={c}] probe-R2>0.9: {n_r2}/{n_tot} live units "
                  f"(constant/dead: {sum(o['constant'] for o in live)}); "
                  f"tiny live: {n_tiny_r2}/{n_tiny}  "
                  f"(best-corr>0.95: {sum(o['best_corr']>0.95 for o in live)})",
                  flush=True)
    with open("/dev/shm/sae_results/probe.json", "w") as f:
        json.dump(out, f, indent=1)
    print("saved -> /dev/shm/sae_results/probe.json")


if __name__ == "__main__":
    main()
