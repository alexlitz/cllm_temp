# interp_common_test.py — prove the consolidation changed nothing numerically.
#
# For each replaced local copy, fit/compute with OLD vs NEW on identical
# inputs (CPU, fixed seeds) and require bit-identical outputs.  Run:
#   CUDA_VISIBLE_DEVICES= python analysis/interp_common_test.py
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from analysis.interp_common import TinySAE, align, corr_cols


def _same(a, b, atol=0.0, name=""):
    ok = a.shape == b.shape and torch.allclose(a.double(), b.double(),
                                               atol=atol, rtol=0.0)
    print(f"  {'OK ' if ok else 'FAIL'} {name} maxdiff="
          f"{(a.double() - b.double()).abs().max().item():.3e}")
    return ok


def main():
    torch.manual_seed(0)
    ok = True
    n, dA, dB = 512, 48, 40
    A = torch.randn(n, dA)
    B = torch.randn(n, dB)
    A[:, 3] = 1.5          # constant column -> corr undefined -> 0
    B[:, 7] = -2.0
    B[:, 0] = 0.0

    print("== corr_cols: canonical vs each old copy")
    from analysis.interp_sae.sweep_align import corr_cols as cc_sae
    from analysis.interp_2mlp.transcoders2 import corr_cols as cc_2mlp
    from analysis.interp_transcoder.transcoders import corr_cols as cc_tc
    from analysis.interp_spd.run_s1 import corr_cols as cc_spd
    new = corr_cols(A, B)
    # interp_sae/spd copies clamp at 1e-30/1e-300 without explicit masking:
    # identical for every non-degenerate column; constant columns are 0 in
    # both (0-vector / clamped-norm), so allow atol at the 1e-30 scale.
    for nm, fn in (("sae", cc_sae), ("2mlp", cc_2mlp), ("tc", cc_tc)):
        ok &= _same(new, fn(A, B), atol=1e-28, name=f"corr_cols vs {nm}")
    # spd's old copy clamps at 1e-300 which UNDERFLOWS to 0.0 in fp32 ->
    # 0/0 = NaN on constant columns (latent bug the canonical version fixes);
    # compare on the non-degenerate columns only (norms AFTER centering,
    # like the functions themselves compute).
    Ac = A - A.mean(0, keepdim=True)
    Bc = B - B.mean(0, keepdim=True)
    keep = (Ac.norm(dim=0) > 0)[:, None] & (Bc.norm(dim=0) > 0)[None, :]
    ok &= _same(new[keep], cc_spd(A, B)[keep], atol=1e-28,
                name="corr_cols vs spd (non-degenerate)")

    print("== align: canonical vs transcoders2 copy")
    from analysis.interp_2mlp import transcoders2 as t2
    z = torch.rand(n, 64) * (torch.rand(n, 64) > 0.7)
    i1, b1, s1 = align(z, B)
    i2, b2, s2 = t2.align(z, B)
    ok &= _same(b1, b2, name="align best_corr") and _same(s1, s2, name="align second")
    ok &= (i1 == i2).all().item()

    print("== TinySAE vs the three old classes (300 steps, CPU, bit-identical)")
    X = torch.randn(2048, 32)
    X[:64] = 0.0
    steps = 300

    from analysis.interp_sae.dictionaries import SAE as SAEOld
    for kw, tag in ((dict(l1=0.01), "l1"), (dict(l1=0.01, topk=4), "topk4")):
        old = SAEOld(32, 64, steps=steps, seed=3, **kw).fit(X)
        new = TinySAE(32, 64, steps=steps, seed=3, l1_always=True, **kw).fit(X)
        for p in ("W_enc", "b_enc", "W_dec", "b_dec"):
            ok &= _same(getattr(new, p), getattr(old, p), name=f"dictionaries {tag} {p}")

    from analysis.already_clean.sae_width import SAE as SAEOldW
    oldw = SAEOldW(32, 64, steps=steps, seed=3, l1=0.01).fit(X)
    neww = TinySAE(32, 64, steps=steps, seed=3, l1=0.01, topk=None).fit(X)
    for p in ("We", "be", "Wd", "bd"):
        ok &= _same(getattr(neww, p), getattr(oldw, p), name=f"sae_width {p}")

    # sae_probe uses wave-3 script-style imports (`from common import ...`)
    # and already_clean has its own `common`; pop the cached one so the
    # package import resolves sae_probe's sibling, not already_clean's.
    sys.modules.pop("common", None)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "superposition_pressure"))
    from analysis.superposition_pressure.sae_probe import SAE as SAEOldP
    for kw, l1a, tf, tag in ((dict(l1=0.01, topk=0), True, False, "l1"),
                             (dict(l1=0.01, topk=4), False, True, "topk4")):
        oldp = SAEOldP(32, 64, steps=steps, seed=3, **kw).fit(X)
        newp = TinySAE(32, 64, steps=steps, seed=3, l1_always=l1a, tf32=tf,
                       **kw).fit(X)
        for p in ("We", "be", "Wd", "bd"):
            ok &= _same(getattr(newp, p), getattr(oldp, p),
                        name=f"sae_probe {tag} {p}")

    print("VERDICT:", "ALL BIT-IDENTICAL" if ok else "MISMATCHES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
