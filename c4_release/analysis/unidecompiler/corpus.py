#!/usr/bin/env python3
"""corpus.py — build + dump the identifiable weight-set corpus.

Each builder returns a dict of NEUTRAL-NAMED float64 tensors (``t000``, ``t001``,
... in a canonical order).  NO builder symbol names, no per-family structure
hints leak into the blob — that is the accommodation-free constraint: the
identifier/recoverer downstream sees only (name -> array of numbers).

Versions (each a subprocess so env flags don't bleed):
  fp64_whole     the §591/§593/§653 ALU cells + fabric (567 U unrolled)
  fp32_limb      the deployed fp32 half-limb cells (bit-serial §593 swiglu)
  fp32_limb_lut  fp32-limb with the 16x16 nibble-LUT bitwise floor (a
                 genuinely different stored weight set; the softmax1-legacy
                 READ-head variant shares weights and is NOT weight-ident.)
  fits_full      c4_min._e2e_inline_bake_916.build_sparse("full") — the
                 nibble-encoded fits-0.5B whole-ISA machine (BIG; dump once)
  fits_mul_direct  fits with C4_MUL_DIRECT=1
  fits_escape    fits with C4_MUL_HALFWORD=1 (the escape build)
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

OUT_DEFAULT = "/dev/shm/unidecomp_corpus"


# --------------------------------------------------------------------------- #
# the two CLEVER (cell) machines — small, built in-process
# --------------------------------------------------------------------------- #
def _cell_tensors(cells: dict) -> dict:
    """Neutral-name dict for a {component-name: cell} mapping.  Each cell's
    nn.Parameters are flattened per-parameter (one output tensor per Parameter,
    in the cell's own declared order) — structure comes only from shapes."""
    tensors = {}
    for cname in sorted(cells.keys()):
        cell = cells[cname]
        for pi, p in enumerate(cell.parameters()):
            tensors[f"{cname}::p{pi}"] = _p_to_np(p)
    # neutral re-name: t000.. sorted by original key (canonical order)
    keys = sorted(tensors.keys())
    return {f"t{i:03d}": tensors[k] for i, k in enumerate(keys)}


def _p_to_np(p):
    import torch
    return p.detach().to(torch.float64).cpu().numpy()


def _w_to_np(w):
    import torch
    w = w.detach().cpu()
    if w.layout == torch.strided:
        return w.numpy().astype(np.float64)
    return w.to_dense().numpy().astype(np.float64)


def build_fp64_whole() -> dict:
    import torch  # noqa: F401
    from examples.clever_fp64_blogspec_alu import (
        AddSubCell, MulCell, DivModCell, BitExplodeBitwiseCell, CmpCell, ShiftCell)
    from examples.clever_realtime_cells import MemoryCAMCell
    cells = {
        "addsub": AddSubCell(torch.float64),
        "mul": MulCell(torch.float64),
        "divmod": DivModCell(torch.float64),
        "or": BitExplodeBitwiseCell("OR", torch.float64),
        "and": BitExplodeBitwiseCell("AND", torch.float64),
        "xor": BitExplodeBitwiseCell("XOR", torch.float64),
        "cmp": CmpCell(torch.float64),
        "shift": ShiftCell(torch.float64),
        "cam": MemoryCAMCell(torch.float64),
    }
    t = _cell_tensors(cells)
    # the shared structural fabric: the one-hot decode entries (1.0 x n_ops) +
    # the framing scalars (digit anchors, stack stride, fold base, sign base).
    from examples.c4_census import _fabric_framing_constants
    from examples.clever_vm_fullisa import NUM_DISPATCH_OPS
    fabric = [1.0] * NUM_DISPATCH_OPS
    fabric += [v for v in _fabric_framing_constants((1 << 32) - 1).values() if v != 0]
    t["fabric"] = np.asarray(sorted(fabric), dtype=np.float64)
    return t


def build_fp32_limb(variant: str = "bitser") -> dict:
    """variant: 'bitser' (the deployed §593 swiglu-product bit-serial fold ON)
    or 'lut' (the 16x16 nibble-LUT BitwiseCell bitwise floor — a genuinely
    different stored weight set).  NOTE the softmax1-legacy READ-head variant
    is a CODE-PATH variant sharing the same stored weights -> documented as
    NOT weight-identifiable (see docs/UNIVERSAL_DECOMPILER.md)."""
    import torch
    from examples.clever_realtime_cells import ArithCell, MemoryCAMCell
    cells = {"arith": ArithCell(torch.float64),
             "cam": MemoryCAMCell(torch.float32)}
    if variant == "lut":
        from examples.clever_realtime_cells import BitwiseCell
        for op in ("AND", "OR", "XOR"):
            cells[f"lut_{op.lower()}"] = BitwiseCell(op, torch.float32)
    else:
        import examples.clever_fp32_fullops as FO
        FO.USE_SWIGLU_MUL_593 = True
        from examples.clever_vm_fullisa import BitSerialBitwise
        cells["bitser"] = BitSerialBitwise(32, torch.float32,
                                           use_swiglu_product=True)
    t = _cell_tensors(cells)
    from examples.c4_census import _fabric_framing_constants
    from examples.clever_vm_fullisa import NUM_DISPATCH_OPS
    fabric = [1.0] * NUM_DISPATCH_OPS
    fabric += [v for v in _fabric_framing_constants((1 << 32) - 1).values() if v != 0]
    t["fabric"] = np.asarray(sorted(fabric), dtype=np.float64)
    return t


def build_fits(variant: str) -> dict:
    """The fits-0.5B sparse machine.  variant in {full, mul_direct, escape}."""
    if variant == "mul_direct":
        os.environ["C4_MUL_DIRECT"] = "1"
        os.environ.pop("C4_MUL_HALFWORD", None)
    elif variant == "escape":
        # the smallest flag-produced identifiable variant: direct mul OFF
        # (nibble schoolbook off-path replaced by the direct product being
        # mandatory on logsink) -> use C4_MUL_HALFWORD=1 (the escape build)
        os.environ["C4_MUL_HALFWORD"] = "1"
        os.environ.pop("C4_MUL_DIRECT", None)
    else:
        os.environ.pop("C4_MUL_DIRECT", None)
        os.environ.pop("C4_MUL_HALFWORD", None)
    from c4_min._e2e_inline_bake_916 import build_sparse
    vm, info = build_sparse("full")
    tensors = {}
    tensors["embed"] = _w_to_np(vm.embed)
    tensors["fnorm"] = _w_to_np(vm.final_norm)
    for li, lay in enumerate(vm.layers):
        for kind in ("ln1", "ln2"):
            g = getattr(lay, kind, None)
            if g is not None:
                tensors[f"L{li:02d}_{kind}"] = _w_to_np(g)
        for kind in ("gate_csr", "up_csr", "down_csr"):
            w = getattr(lay, kind, None)
            if w is not None:
                tensors[f"L{li:02d}_{kind}"] = _w_to_np(w)
        if getattr(lay, "has_attn", False):
            for kind in ("q_w", "k_w", "v_w", "o_w", "q_b", "k_b", "v_b"):
                w = getattr(lay, kind, None)
                if w is not None:
                    tensors[f"L{li:02d}_{kind}"] = _w_to_np(w)
    # neutral re-name in canonical (sorted) order
    keys = sorted(tensors.keys())
    return {f"t{i:03d}": tensors[k] for i, k in enumerate(keys)}


BUILDERS = {
    "fp64_whole": lambda: build_fp64_whole(),
    "fp32_limb": lambda: build_fp32_limb("bitser"),
    "fp32_limb_lut": lambda: build_fp32_limb("lut"),
    "fits_full": lambda: build_fits("full"),
    "fits_mul_direct": lambda: build_fits("mul_direct"),
    "fits_escape": lambda: build_fits("escape"),
}


def main():
    import argparse
    from . import wset
    ap = argparse.ArgumentParser()
    ap.add_argument("version")
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t = BUILDERS[args.version]()
    path = os.path.join(args.out, f"{args.version}.npz")
    wset.dump_weight_set(path, t, label=args.version,
                         notes=f"corpus dump of {args.version}")
    nnz = sum(int(np.count_nonzero(v)) for v in t.values())
    print(f"{args.version}: {len(t)} tensors, {nnz} nnz -> {path}")


if __name__ == "__main__":
    main()
