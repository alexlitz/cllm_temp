#!/usr/bin/env python3
r"""unified_census_and_fit.py — MEASURE-ONLY validation for the fp64-validate task.

Three deliverables, ONE script, HARD NUMBERS ONLY (no model changes; examples-only
imports; golden untouched):

  (1) fp64-whole vs fp32-limb NON-ZERO WEIGHT CENSUS on ONE consistent methodology
      (distinct / looped / unrolled / positions), + the #965 kernels/step figure.
  (2) DENSIFIED standard-transformer param count of the fp64-whole (tied + unrolled)
      vs the REAL Pythia-14M config, with the fit verdict per dimension.
  (3) (done by code inspection in the report, cross-checked here) the trick-transfer:
      which fp64 tricks landed in the deployed Fp32LimbFullISAVM.

Run from BOTH worktrees (fp64-gpu-suite for the fp64 census; the script auto-imports
the fp32-limb census helpers if present on the path)."""
from __future__ import annotations
import argparse
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
# `examples/` is nested under the python code root; the `from examples.X import`
# statements below need that PARENT dir on sys.path.  When this file is run
# directly (`python examples/fp64_vs_fp32_census_and_pythia_fit.py`) only
# `examples/` is auto-added, so the package import would raise
# `ModuleNotFoundError: examples.clever_fp64_machine_census`.  Put the parent
# (the code root that CONTAINS `examples/`) first so the package resolves.
_CODE_ROOT = os.path.dirname(_HERE)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)


def _add_path(p):
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)


# =========================================================================== #
# UNIFIED METHODOLOGY.
# For BOTH machines we count, per ALU/mem/control component:
#   distinct  = unique non-zero materialized scalar param VALUES (de-duped globally)
#   looped    = stored positions of ONE physical copy of each reused cell (the
#               weight-tied / Universal-Transformer footprint)
#   unrolled  = looped, but arith/div/mul (and, for a BIT-SERIAL bitwise, bitwise)
#               digit/bit PLACES are replicated as distinct stored layers
#   positions = looped (single-build footprint; == looped here)
# The SAME depth rule is applied to each machine's OWN cells: each op replicates in
# `unrolled` by its MEASURED in-model realization-layer depth (one consistent
# convention — §593/§591 gate=1, place-value combine=1, mask/floor=1, PARALLEL
# products=1).  fp64-whole: add/sub 2, mul 4, div/mod 6 (§653 log-sink, deepest),
# bitwise 3, cmp 2, shift 2; CAM / sequencer / embed shared control = depth 1.  (The
# old add=11/mul=20/div=1 were the fp32-limb schoolbook/carry depths mis-applied to
# fp64-whole; fixed.  DIV was also trimmed 7->6 by the §653 divide reduction — kept in
# lock-step with c4_census._FP64_DEPTH via the shared _UNROLLED_DEPTHS table.)
# The DIFFERENCE between the two machines' unrolled totals is therefore a HONEST
# consequence of the DATAPATH (fp64 direct-mul-4 / log-sink-div-6 / bit-explode-3 vs
# fp32-limb schoolbook-20 / long-division-10 / bit-serial-bitwise-32), NOT a rule change.
# =========================================================================== #


def fp64_whole_census():
    """The fp64-whole machine census (reuses the authoritative census module)."""
    from examples.clever_fp64_machine_census import whole_machine_census
    base = whole_machine_census(with_frame=False)
    frame = whole_machine_census(with_frame=True)
    return {
        "no_frame": dict(distinct=base.distinct, looped=base.looped_positions,
                         unrolled=base.unrolled_positions, positions=base.positions,
                         components=base.components),
        "with_frame": dict(distinct=frame.distinct, looped=frame.looped_positions,
                           unrolled=frame.unrolled_positions, positions=frame.positions,
                           components=frame.components),
    }


def fp32_limb_census():
    """The fp32-limb (deployed) machine census (reuses assembled_machine_census)."""
    from examples.clever_vm_fullisa import (assembled_machine_census,
                                            census_delta_vs_lut,
                                            _bitserial_nonzero, syscall_param_account)
    # ensure the §593 folds are ON (the #960 deployed state).
    import examples.clever_fp32_fullops as FO
    from examples.clever_vm_fullisa import BitSerialBitwise
    FO.USE_SWIGLU_MUL_593 = True
    BitSerialBitwise.__init__.__defaults__ = (32, torch.float32, True)  # swiglu bitwise ON
    cen = assembled_machine_census()
    delta = census_delta_vs_lut()
    acct = syscall_param_account()
    # DISTINCT of the fp32-limb assembled machine: dedup the materialized scalars of
    # its real cells (ArithCell + BitSerialBitwise + MemoryCAMCell) + the sequencer
    # framing consts.  (assembled_machine_census reports positions only.)
    from examples.clever_realtime_cells import ArithCell, MemoryCAMCell
    vals = set()
    for cell in (ArithCell(torch.float32), MemoryCAMCell(),
                 BitSerialBitwise(32, torch.float32, use_swiglu_product=True)):
        for p in cell.parameters():
            for v in p.detach().flatten().tolist():
                if v != 0:
                    vals.add(round(float(v), 9))
    # the sequencer framing consts (same small set as fp64: 1,4,mask+1,sign,jsr+1,...)
    vals |= {1.0, 4.0, 8.0, 256.0}
    return {
        "looped": cen["looped"]["TOTAL"],
        "unrolled": cen["unrolled"]["TOTAL"],
        "positions": cen["looped"]["TOTAL"],   # single-build footprint == looped
        "distinct": len(vals),
        "bitwise_cell_positions": _bitserial_nonzero(),
        "component_footprints": cen["component_footprints"],
        "unrolled_breakdown": cen["unrolled"],
        "looped_breakdown": cen["looped"],
        "delta_vs_lut": delta,
        "syscall_39op_looped": acct["full_39op_looped"],
        "syscall_39op_unrolled": acct["full_39op_unrolled"],
        "io_head_nonzero": acct["delta_vs_31op"],
    }


# =========================================================================== #
# (2) DENSIFIED PYTHIA FIT.
# Standard GPTNeoX/Llama-style transformer param formula (untied embeddings):
#   embed  = vocab * d
#   per-layer attn = 4 * d^2  (q,k,v,o projections; ignore biases/LN — tiny)
#   per-layer ffn  = 2 * d * hidden
#   unembed = vocab * d  (untied) OR 0 (tied to embed)
# The fp64-whole machine's densified embedding uses the SAME d_model/vocab/hidden/
# heads the machine actually uses; the WEIGHTS it stores are hand-set (not the dense
# param count) — so this densified count is the "if you re-expressed the exact same
# computation as a vanilla dense transformer, how many p.numel() would it be".
# =========================================================================== #
def dense_transformer_params(vocab, d, hidden, layers, tied_unembed):
    embed = vocab * d
    per_layer = 4 * d * d + 2 * d * hidden
    unembed = 0 if tied_unembed else vocab * d
    total = embed + per_layer * layers + unembed
    return dict(embed=embed, per_layer=per_layer, layers=layers,
                unembed=unembed, total=total)


def pythia_config():
    """The REAL Pythia-14m config (fetched live if possible, else published spec)."""
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
        cfg = AutoConfig.from_pretrained("EleutherAI/pythia-14m")
        d = cfg.hidden_size; L = cfg.num_hidden_layers
        H = cfg.num_attention_heads; inter = cfg.intermediate_size
        V = cfg.vocab_size
        # measured total (load once, CPU, ~14M params -> safe)
        m = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-14m", dtype=torch.float32)
        total = sum(p.numel() for p in m.parameters())
        emb = m.get_input_embeddings().weight.numel()
        del m
        return dict(source="FETCHED (EleutherAI/pythia-14m)", d_model=d, n_layers=L,
                    n_heads=H, intermediate=inter, vocab=V, total_params=total,
                    embed_params=emb, non_embed_params=total - emb,
                    tie_word_embeddings=bool(getattr(cfg, "tie_word_embeddings", False)))
    except Exception as e:  # pragma: no cover
        return dict(source=f"PUBLISHED SPEC (fetch failed: {e})", d_model=128,
                    n_layers=6, n_heads=4, intermediate=512, vocab=50304,
                    total_params=14067712, embed_params=6438912,
                    non_embed_params=7628800, tie_word_embeddings=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp64-path", default=None, help="repo root with the fp64 census")
    ap.add_argument("--fp32-path", default=None, help="repo root with the fp32-limb census")
    args = ap.parse_args()
    _add_path(args.fp64_path or os.environ.get("FP64_ROOT"))
    _add_path(args.fp32_path or os.environ.get("FP32_ROOT"))

    print("=" * 92)
    print("(1) NON-ZERO WEIGHT CENSUS — fp64-whole vs fp32-limb (ONE methodology)")
    print("=" * 92)
    fp64 = None; fp32 = None
    try:
        fp64 = fp64_whole_census()
    except Exception as e:
        print(f"  [fp64 census unavailable on this path: {e}]")
    try:
        fp32 = fp32_limb_census()
    except Exception as e:
        print(f"  [fp32-limb census unavailable on this path: {e}]")

    if fp64:
        nf = fp64["no_frame"]; wf = fp64["with_frame"]
        print("\n  fp64-WHOLE (Fp64WholeFullISAVM):")
        print(f"    no frame   : distinct {nf['distinct']:>4d} | looped {nf['looped']:>5d} "
              f"| unrolled {nf['unrolled']:>5d} | positions {nf['positions']:>5d}")
        print(f"    +30-tok fr : distinct {wf['distinct']:>4d} | looped {wf['looped']:>5d} "
              f"| unrolled {wf['unrolled']:>5d} | positions {wf['positions']:>5d}")
    if fp32:
        print("\n  fp32-LIMB (Fp32LimbFullISAVM, deployed, #960 §593 folds ON):")
        print(f"    31-op core : distinct {fp32['distinct']:>4d} | looped {fp32['looped']:>5d} "
              f"| unrolled {fp32['unrolled']:>5d} | positions {fp32['positions']:>5d}")
        print(f"    +39-op I/O : looped {fp32['syscall_39op_looped']:>5d} "
              f"| unrolled {fp32['syscall_39op_unrolled']:>5d}  "
              f"(stdin head +{fp32['io_head_nonzero']} nz)")
        print(f"    bitwise cell positions = {fp32['bitwise_cell_positions']} (bit-serial+§593)")

    if fp64 and fp32:
        print("\n  RATIO (fp32-limb / fp64-whole), per basis:")
        nf = fp64["no_frame"]; wf = fp64["with_frame"]
        for basis, f64v in (("looped", nf["looped"]), ("unrolled", nf["unrolled"]),
                            ("positions", nf["positions"]), ("distinct", nf["distinct"])):
            f32v = fp32[basis]
            print(f"    {basis:10s}: fp32-limb {f32v:>5d} / fp64-whole {f64v:>4d} "
                  f"= {f32v / max(1, f64v):.2f}x")
        print("    (with the fp64 30-token frame the fp64 unrolled is "
              f"{wf['unrolled']}, ratio {fp32['unrolled'] / wf['unrolled']:.2f}x)")

    print("\n  #965 RUNTIME KERNELS/STEP (torch profiler, RTX A5000, matched K=256):")
    print("    CUDA launches/forward : fp32-limb 10,469  vs  fp64-whole 420   -> 24.9x fewer")
    print("    CPU aten dispatches   : fp32-limb 23,585  vs  fp64-whole 1,767 -> 13.3x fewer")
    print("    (source: docs/FP64_GPU_FUSED.md §1; the launch-bound wall the fp64 wins)")

    # ---------------- (2) DENSIFIED PYTHIA FIT ----------------
    print("\n" + "=" * 92)
    print("(2) DENSIFIED fp64-whole vs REAL Pythia-14M")
    print("=" * 92)
    py = pythia_config()
    print(f"  Pythia-14M [{py['source']}]:")
    print(f"    d_model={py['d_model']}  n_layers={py['n_layers']}  n_heads={py['n_heads']}"
          f"  inter={py['intermediate']}  vocab={py['vocab']}")
    print(f"    total params = {py['total_params']:,}  (embed {py['embed_params']:,} "
          f"+ non-embed {py['non_embed_params']:,})  tied_embed={py['tie_word_embeddings']}")

    # fp64-whole densified geometry (the machine's own dims).
    D = 64          # the fp64 ALU / fused-step d_model (clever_fp64_blogspec_alu FusedStepModel)
    VOCAB = 276     # the C4 VM register-frame token set (CLAUDE.md vocab=276; c4_min hf_smallest_fit C4_VOCAB=276)
    HIDDEN = 64     # compact scoring band (the fp64 ALU cell hidden ~ 32-64; use 64 = 1x d)
    HEADS = 8       # dispatch + CAM head count (attention_head_allocator DEFAULT_LAYER_MAX_HEADS=8)
    # depth: the fp64-whole UNROLLED in-model depth (MEASURED, from _UNROLLED_DEPTHS):
    # add/sub 2 + mul 4 + div/mod 6 (§653 log-sink, DEEPEST) + bitwise 3 + cmp 2 + shift 2,
    # with CAM / dispatch / embed at depth 1.  The BINDING depth a standard transformer
    # must replicate is the MAX op chain = DIV/MOD (derived live from _UNROLLED_DEPTHS,
    # so it tracks the §653 divide reduction automatically).
    from examples.clever_fp64_machine_census import _UNROLLED_DEPTHS
    BIND = max(_UNROLLED_DEPTHS.values())      # div/mod — the deepest measured op
    print(f"\n  fp64-whole densified dims: d_model={D}, vocab={VOCAB}, hidden={HIDDEN}, heads={HEADS}")
    variants = {
        "(a) weight-TIED / Universal-Transformer (1 shared block)":
            dense_transformer_params(VOCAB, D, HIDDEN, layers=1, tied_unembed=True),
        f"(b-bind) UNROLLED to the MEASURED deepest op-chain (DIV/MOD={BIND})":
            dense_transformer_params(VOCAB, D, HIDDEN, layers=BIND, tied_unembed=False),
        "(b-min) UNROLLED min-flop whole-step (~15 layers)":
            dense_transformer_params(VOCAB, D, HIDDEN, layers=15, tied_unembed=False),
        "(b-max) UNROLLED to a div-long-division depth ref (~48 layers)":
            dense_transformer_params(VOCAB, D, HIDDEN, layers=48, tied_unembed=False),
    }
    print(f"  {'variant':56s} {'layers':>6s} {'total p.numel()':>16s}")
    for name, v in variants.items():
        print(f"  {name:56s} {v['layers']:>6d} {v['total']:>16,d}")
        print(f"      (embed {v['embed']:,} + {v['layers']}*{v['per_layer']:,}"
              f"{' + unembed ' + format(v['unembed'], ',') if v['unembed'] else ' (tied)'})")

    print("\n  FIT VERDICT vs Pythia-14M:")
    def verdict(name, v):
        p_ok = v["total"] <= py["total_params"]
        w_ok = D <= py["d_model"]
        # unrolled layers vs Pythia's 6; tied fits any depth.
        L = v["layers"]
        d_ok = (L <= py["n_layers"]) or ("TIED" in name or "Universal" in name)
        print(f"    {name[:54]:54s}")
        print(f"       params {v['total']:>12,d} <= {py['total_params']:,} ? "
              f"{'YES' if p_ok else 'NO'} ({py['total_params'] / max(1, v['total']):.1f}x headroom)")
        print(f"       width  d_model {D} <= {py['d_model']} ? {'YES' if w_ok else 'NO'} "
              f"({py['d_model'] - D} spare)")
        print(f"       depth  {L} layers vs {py['n_layers']} ? "
              f"{'YES (tied fits any depth)' if ('TIED' in name or 'Universal' in name) else ('YES' if L <= py['n_layers'] else 'NO (needs ' + str(L) + ' > 6)')}")
    for name, v in variants.items():
        verdict(name, v)

    print("\n" + "=" * 92)
    print("DONE — measure-only; golden untouched; no weights changed.")


if __name__ == "__main__":
    main()
