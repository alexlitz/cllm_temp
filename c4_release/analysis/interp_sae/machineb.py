# machineb.py — dictionary learning on the REAL VM step traces (machine B).
#
# For each runtime (fp64 whole Fp64WholeFullISAVM / fp32 limb
# Fp32LimbFullISAVM, both running the deployed 39-op syscall program):
#   data   = 64-d per-step state vector (op one-hot, imm, AX, SP, PC, stack)
#   units  = per-op next-AX candidate series (the designed dispatch-delta
#            units actually computed each step by _step_candidates/_candidates)
# Question: do SAE atoms on the STEP STATE recover the per-op candidate units,
# or only the op one-hots / register values?  Sizes {64,128,256,512} x
# SAE-L1 (relative lambda) + NMF(<=64) + AA; leave-last-20%-out eval.
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from analysis.interp_sae import dictionaries as dd
from analysis.interp_sae.sweep_align import align_metrics, corr_cols

OUT = "/dev/shm/sae_results/machineb.json"


def analyze(name, x, units):
    n = x.shape[0]
    cut = int(n * 0.8)
    Xtr, Xev = x[:cut], x[cut:]
    Unames = sorted(units)
    U = torch.stack([units[k] for k in Unames], dim=1)      # (n,U)
    Utr, Uev = U[:cut], U[cut:]
    res = []
    # unit series that are CONSTANT on eval get corr nan -> exclude
    live = Uev.std(0) > 0
    print(f"[{name}] n={n} steps, units={U.shape[1]} (live on eval: {int(live.sum())})")
    for K in (64, 128, 256, 512):
        for c in (0.3, 1.0):
            lam = c * float(Xtr.std())
            sae = dd.SAE(64, K, l1=lam, seed=0, steps=3000).fit(Xtr)
            z = sae.encode(Xev)
            idxs, bests, seconds, dircos = align_metrics(z, Uev.double(), sae.W_dec, None)
            aligned = (bests >= 0.95) & live
            dedicated = aligned & (seconds <= 0.8)
            res.append(dict(runtime=name, K=K, method=f"sae_l1_c{c}",
                            fvu=dd.fvu(Xev, sae.recon(Xev)), l0=dd.l0(z),
                            dead=int((z.max(0).values < 1e-6).sum()),
                            frac_aligned=float(aligned.float().mean()),
                            frac_dedicated=float(dedicated.float().mean()),
                            n_live=int(live.sum())))
            print(f"  K={K:4d} sae(c={c}) fvu={res[-1]['fvu']:.4f} "
                  f"L0={res[-1]['l0']:.1f} dead={res[-1]['dead']} "
                  f"al={res[-1]['frac_aligned']:.2f} ded={res[-1]['frac_dedicated']:.2f}")
    # NMF at 64
    if n > 64:
        nmf = dd.NMFDict(64).fit(Xtr)
        z = nmf.encode(Xev)
        idxs, bests, seconds, _ = align_metrics(z, Uev.double(), nmf.W_dec, None)
        aligned = (bests >= 0.95) & live
        dedicated = aligned & (seconds <= 0.8)
        res.append(dict(runtime=name, K=64, method="nmf",
                        fvu=dd.fvu(Xev, nmf.recon(Xev)), l0=dd.l0(z),
                        dead=int((z.max(0).values < 1e-6).sum()),
                        frac_aligned=float(aligned.float().mean()),
                        frac_dedicated=float(dedicated.float().mean()),
                        n_live=int(live.sum())))
        print(f"  K=  64 nmf fvu={res[-1]['fvu']:.4f} L0={res[-1]['l0']:.1f} "
              f"dead={res[-1]['dead']} al={res[-1]['frac_aligned']:.2f} "
              f"ded={res[-1]['frac_dedicated']:.2f}")
    return res


def main():
    corpus = torch.load("/dev/shm/sae_corpus.pt", weights_only=False)
    out = []
    for key, label in (("machineB", "fp64_whole"), ("machineB_fp32limb", "fp32_limb")):
        if key in corpus:
            out.extend(analyze(label, corpus[key]["x"], corpus[key]["units"]))
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
