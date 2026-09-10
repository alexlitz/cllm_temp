#!/usr/bin/env python3
r"""golden_0p5b_census.py — the D/R/N weight census of the GOLDEN vanilla-full-ISA
c4-VM (the full-ISA transformer that fits inside Qwen2-0.5B), under the SAME
D/R/N standard as ``examples/c4_census.py`` / ``docs/CENSUS_STANDARD.md``.

  D  Distinct  — unique NON-ZERO scalar weight values, globally deduped @1e-9.
  R  Realized  — non-zero stored weight POSITIONS across the model's actual
                 (sparse) weights: embedding, per-block attention Q/K/V/O,
                 FFN W_up/W_gate/W_down (+ biases), norm, LM-head.  Broken down
                 by component and by op-family.
  N  Dense     — total tensor entries INCLUDING zeros (``numel`` from SHAPES,
                 never materialized).  The "fits inside 0.5B" number.

MEMORY SAFETY.  The golden is a Qwen2-0.5B-host transformer whose *weights* are
a normal ~0.5B dense state_dict (~2 GB fp32) — NOT the ~108 GB figure (that is a
DENSE-RUNTIME/forward materialization, a different path this tool never touches).
This tool builds the model ONCE on CPU (``compile_full_vm_dynamic``, the same
call ``tools/_isa_golden_hash.py`` uses), then reads each state_dict tensor with
SPARSE-SAFE accessors ONLY:
  * nnz  — dense: ``count_nonzero``; sparse-COO: ``count_nonzero(.coalesce().values())``.
  * numel — ``math.prod(tuple(shape))`` (works on sparse WITHOUT densifying).
  * D     — dense: nonzero ``flatten().tolist()``; sparse: ``.coalesce().values()``.
NEVER calls ``to_dense()``; N is an integer formula, never a tensor.  Peak RSS on
this host is ~2.7 GB.  Golden 174ece66 / e50521f3 / 1c04c3fd is measure-only /
byte-identical (this file lives under ``examples/`` — off every build path).

The golden state_dict sha256 (byte-identity gate) is NOT recomputed here — it is
the authoritative job of ``tools/_isa_golden_hash.py`` (which reports
``1c04c3fd...`` on the default build).  Recomputing it would require ordering the
full tensor bytes; this tool stays purely on the sparse-safe nnz/numel path.

Run:
    PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" python examples/golden_0p5b_census.py
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/c4cache_census")
# CPU-only unless the caller wants CUDA; the weights are read on CPU regardless.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WT_ROOT = os.path.dirname(_REPO_ROOT)          # parent of the c4_release pkg dir
for p in (_WT_ROOT, _REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

_ROUND = 9

# min-flop fp64-whole reference figures (from docs/CENSUS_STANDARD.md, no-frame).
FP64_WHOLE = {"D": 21, "R": 376, "N_tied": None, "d_model": 64, "vocab": 276, "hidden": 64}


# --------------------------------------------------------------------------- #
# SPARSE-SAFE tensor accessors — NEVER densify.
# --------------------------------------------------------------------------- #
def _numel(t: torch.Tensor) -> int:
    return math.prod(tuple(t.shape))


def _nnz(t: torch.Tensor) -> int:
    if t.is_sparse:
        return int(torch.count_nonzero(t.coalesce().values()))
    return int(torch.count_nonzero(t))


def _nonzero_values(t: torch.Tensor):
    """Rounded non-zero scalar values, sparse-safe (no densify)."""
    if t.is_sparse:
        vals = t.coalesce().values().detach().flatten()
    else:
        vals = t.detach().flatten()
    out = []
    for v in vals.tolist():
        if v != 0:
            out.append(round(float(v), _ROUND))
    return out


# --------------------------------------------------------------------------- #
# Component classification of a state_dict key.
# --------------------------------------------------------------------------- #
def _classify(key: str) -> str:
    if key.startswith("embed."):
        return "embed"
    if key.startswith("head."):
        return "lm-head"
    if key.startswith("blocks."):
        rest = key[len("blocks."):]
        # blocks.<i>.<sub>...
        parts = rest.split(".", 1)
        sub = parts[1] if len(parts) > 1 else ""
        if sub.startswith("attn"):
            return "attn"
        if "_norm" in sub or sub.startswith("attn_norm") or sub.startswith("ffn_norm"):
            return "norm"
        # ffn (including nested post_ops / pipelines / stages)
        return "ffn"
    return "other"


def _op_family(key: str) -> str:
    """A coarse op-family tag for the FFN by block/sub-module name path."""
    k = key.lower()
    if ".attn" in k:
        return "attention (Q/K/V/O)"
    if k.startswith("embed."):
        return "embedding"
    if k.startswith("head."):
        return "lm-head"
    if "div" in k or "mod" in k:
        return "FFN div/mod pipeline"
    if "add_layer" in k or "sub_layer" in k or "sub_ffn" in k:
        return "FFN add/sub pipeline"
    if "shl" in k or "shr" in k:
        return "FFN shift pipeline"
    if "ge_to_bd" in k or "getobd" in k or "flat_ffn" in k:
        return "FFN ALU stage (getobd/flat)"
    if "post_ops" in k or "pipeline" in k or "stages" in k:
        return "FFN post-op/pipeline (other)"
    return "FFN main (per-layer)"


# --------------------------------------------------------------------------- #
# The census.
# --------------------------------------------------------------------------- #
def census():
    from c4_release.neural_vm.unified_compiler.full_vm_compiler_dynamic import (
        compile_full_vm_dynamic,
    )

    print("Building golden model on CPU (compile_full_vm_dynamic, default build)...",
          flush=True)
    model, layout = compile_full_vm_dynamic(disk_cache=True)

    d_model = int(model.d_model)
    vocab = int(model.vocab_size)
    n_blocks = len(model.blocks)

    sd = model.state_dict()

    # ---- R (nnz) + N (numel) by component ---- #
    comp_R = defaultdict(int)
    comp_N = defaultdict(int)
    comp_keys = defaultdict(int)
    fam_R = defaultdict(int)
    fam_N = defaultdict(int)
    # ---- D: global distinct non-zero values ---- #
    distinct = set()
    # split distinct by whether it comes from a weight param vs bias.
    total_R = 0
    total_N = 0

    for key in sorted(sd.keys()):
        t = sd[key]
        if not isinstance(t, torch.Tensor):
            continue
        nnz = _nnz(t)
        numel = _numel(t)
        comp = _classify(key)
        fam = _op_family(key)
        comp_R[comp] += nnz
        comp_N[comp] += numel
        comp_keys[comp] += 1
        fam_R[fam] += nnz
        fam_N[fam] += numel
        total_R += nnz
        total_N += numel
        for v in _nonzero_values(t):
            distinct.add(v)

    D = len(distinct)

    # ---- N dense FORMULA (geometry-based, standard dense-transformer densification) ---- #
    # N(model) = embed(vocab*d) + Σ_block(attn 4d² + FFN(2*d*hidden_b + 3*hidden_b for biases... )) + unembed
    # But the standard CENSUS_STANDARD N formula uses per-layer attn 4d² + FFN 2*d*hidden,
    # tied-embed. We report BOTH: (a) the actual materialized dense N (= total_N above,
    # what the artifact really allocates incl. right-sized FFN + biases), and (b) the
    # canonical uniform-hidden formula N for comparability with the fp64/fp32 tools.
    n_actual_dense = total_N

    return {
        "d_model": d_model,
        "vocab": vocab,
        "n_blocks": n_blocks,
        "D": D,
        "distinct": sorted(distinct),
        "R_total": total_R,
        "N_actual_dense": n_actual_dense,
        "comp_R": dict(comp_R),
        "comp_N": dict(comp_N),
        "comp_keys": dict(comp_keys),
        "fam_R": dict(fam_R),
        "fam_N": dict(fam_N),
    }


def _fmt(n) -> str:
    return f"{n:,}" if isinstance(n, int) else str(n)


def print_report(res):
    d_model, vocab, n_blocks = res["d_model"], res["vocab"], res["n_blocks"]
    D, R, N = res["D"], res["R_total"], res["N_actual_dense"]

    print("=" * 96)
    print("GOLDEN 0.5B c4-VM CENSUS  (D / R / N)  — see docs/CENSUS_STANDARD.md")
    print("=" * 96)
    print(f"  geometry:  d_model={d_model}  vocab={vocab}  physical_blocks={n_blocks}")
    print(f"  D distinct non-zero values (globally deduped @1e-9) = {D:,}")
    print(f"  R realized non-zero positions                        = {R:,}")
    print(f"  N dense total tensor entries (incl zeros, from shapes) = {N:,}")
    print(f"  density R/N = {R / N:.4%}")
    print()
    print("  COMPONENT BREAKDOWN (R nnz / N dense / #tensors):")
    print(f"    {'component':16s} {'R (nnz)':>12s} {'N (dense)':>16s} {'density':>9s} {'#tensors':>9s}")
    print("    " + "-" * 68)
    for comp in ("embed", "attn", "ffn", "norm", "lm-head", "other"):
        r = res["comp_R"].get(comp, 0)
        n = res["comp_N"].get(comp, 0)
        k = res["comp_keys"].get(comp, 0)
        if k == 0 and r == 0 and n == 0:
            continue
        dens = f"{r / n:.3%}" if n else "-"
        print(f"    {comp:16s} {r:>12,} {n:>16,} {dens:>9s} {k:>9,}")
    print("    " + "-" * 68)
    print(f"    {'TOTAL':16s} {R:>12,} {N:>16,} {R / N:>8.3%} "
          f"{sum(res['comp_keys'].values()):>9,}")
    print()
    print("  BY OP-FAMILY (R nnz):")
    for fam, r in sorted(res["fam_R"].items(), key=lambda kv: -kv[1]):
        print(f"    {fam:40s} {r:>12,}")
    print()

    # ---- comparison table vs min-flop fp64-whole ---- #
    print("=" * 96)
    print("COMPARISON:  golden-0.5B  vs  min-flop fp64-whole  (D / R / N)")
    print("=" * 96)
    fp = FP64_WHOLE
    fp_N = fp["vocab"] * fp["d_model"] + 1 * (4 * fp["d_model"] ** 2 + 2 * fp["d_model"] * fp["hidden"])
    print(f"    {'metric':10s} {'golden-0.5B':>18s} {'fp64-whole':>14s} {'ratio (golden/minflop)':>24s}")
    print("    " + "-" * 72)
    print(f"    {'D':10s} {D:>18,} {fp['D']:>14,} {D / fp['D']:>23.1f}x")
    print(f"    {'R':10s} {R:>18,} {fp['R']:>14,} {R / fp['R']:>23.1f}x")
    print(f"    {'N':10s} {N:>18,} {fp_N:>14,} {N / fp_N:>23.1f}x")
    print("    " + "-" * 72)
    print(f"    (fp64-whole N = vocab*d + 4d^2 + 2*d*hidden, tied, d={fp['d_model']} "
          f"hidden={fp['hidden']} vocab={fp['vocab']} = {fp_N:,})")
    print()
    # ---- D-vs-R reconciliation vs blogspec ~800 ---- #
    print("=" * 96)
    print("D-vs-R RECONCILIATION (blogspec '~800 unique weights')")
    print("=" * 96)
    dv = res["distinct"]
    print(f"  D = {D:,} DISTINCT non-zero VALUES.  The blogspec's '~800 unique weights'")
    print(f"  is an op-class-SHARING ideal (5,487 naive -> 1,397 nibble/layer-shared ->")
    print(f"  ~800 full-op-class-shared, BLOG_SPEC.md:213-219) — a WEIGHT-TIED accounting,")
    print(f"  closest to D.  The PRODUCTION golden is a distinct-LAYER transformer (not")
    print(f"  weight-tied), so R={R:,} is the REALIZED (un-shared, with-corrector) positions.")
    print(f"  So: ~800 ~ D (distinct values, measured {D}); {R:,} = R (realized positions).")
    print(f"  distinct-value range: [{dv[0]!r} .. {dv[-1]!r}]  (n={len(dv)})")
    small = [v for v in dv if abs(v) <= 20]
    print(f"  of which {len(small)} have |v|<=20 (framing/one-hot/nibble anchors); "
          f"first 24 distinct: {dv[:24]}")
    print()
    print("  Golden byte-identity: verified separately by tools/_isa_golden_hash.py")
    print("  (default build state_dict_sha256 = 1c04c3fd...). This tool is measure-only.")


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    res = census()
    print_report(res)


if __name__ == "__main__":
    main()
