#!/usr/bin/env python3
r"""weight_decompiler.py — the WEIGHT DECOMPILER: model weights -> construction
source, for the fp64-whole min-flop machine's ALU (the hand-authored weight set
of ``examples/clever_fp64_blogspec_alu.py`` — AddSubCell / MulCell / DivModCell /
BitExplodeBitwiseCell / ShiftCell / CmpCell, the inverse of the builders).

TWO ATTRIBUTION MODES
=====================
1. SYMBOLS-ON (decompiler with debugging symbols — fair per the task): every
   nonzero weight position is attributed to its documented construction (§591
   direct add up-weight, §593 product gate node, §653 log-sink lane, §574 zero
   detector, ...) via the provenance table transcribed from the builders'
   docstrings, and emitted as a readable DSL listing:

       cell AddSubCell {
         w_add_a      = +1e6        # §591 direct add: up-weight on operand a
         w_add_b      = +1e6        # §591 direct add: up-weight on operand b
         ...
       }

   GROUND-TRUTH CHECK: the DSL is fed through the ACTUAL builders (instantiate
   the cell, overwrite every named parameter from the listing) and the
   regenerated weights are compared to the original — must be byte-identical
   (exact float equality of every position).

2. SYMBOLS-FREE: the same weight set with ALL construction knowledge removed —
   cluster the nonzero values exactly (the census's D metric), then try to
   attribute structure from value/position regularity alone.  We report how
   far it gets (value families + multiplicities recovered; construction ROLES
   not recoverable when a value is shared across different constructions).

Run:
    PYTHONHASHSEED=0 python analysis/decompiler/weight_decompiler.py          # both
    PYTHONHASHSEED=0 python analysis/decompiler/weight_decompiler.py --dsl   # listing
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import textwrap
from collections import Counter, defaultdict

_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (_R, os.path.join(_R, "src"), os.path.join(_R, "examples")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import examples.clever_fp64_blogspec_alu as ALU  # noqa: E402

# --------------------------------------------------------------------------- #
# the provenance table (symbols-ON): (class, param) -> (method, role).
# Transcribed from the builders' own docstrings — this is the "debugging
# symbols" the decompiler is allowed to use.
# --------------------------------------------------------------------------- #
PROVENANCE = {
    ("AddSubCell", "w_add_a"): ("§591", "direct add: up-weight SCALE on operand a_k"),
    ("AddSubCell", "w_add_b"): ("§591", "direct add: up-weight SCALE on operand b_k"),
    ("AddSubCell", "w_add_carry"): ("§591", "direct add: up-weight SCALE on carry-in"),
    ("AddSubCell", "w_add_down"): ("§591", "direct add: down-projection 1/SCALE"),
    ("AddSubCell", "b_gate"): ("§591", "direct add: gate bias 1 (gate~1 via SiLU)"),
    ("AddSubCell", "carry_thresh"): ("§574/§600", "carry step threshold 256 (byte column)"),
    ("AddSubCell", "mod_base"): ("§591", "mod base 256 (raw mod BYTE place value)"),
    ("MulCell", "w_up_pos"): ("§593", "product gate node1: up=+SCALE on a-chunk"),
    ("MulCell", "w_up_neg"): ("§593", "product gate node2: up=-SCALE on a-chunk"),
    ("MulCell", "w_gate"): ("§593", "product gate: gate=1 on b-chunk (both nodes)"),
    ("MulCell", "w_down"): ("§593", "product gate: down=1/SCALE (both nodes)"),
}


def build_model():
    """The ALU weight set: one instance of each hand-authored cell."""
    return {
        "AddSubCell": ALU.AddSubCell(),
        "MulCell": ALU.MulCell(),
        "DivModCell": ALU.DivModCell(),
        "BitExplodeBitwiseCell.OR": ALU.BitExplodeBitwiseCell("OR"),
        "BitExplodeBitwiseCell.AND": ALU.BitExplodeBitwiseCell("AND"),
        "BitExplodeBitwiseCell.XOR": ALU.BitExplodeBitwiseCell("XOR"),
        "ShiftCell": ALU.ShiftCell(),
        "CmpCell": ALU.CmpCell(),
    }


def collect_nonzeros(model):
    """[(cell_key, param_name, flat_index, value)] for every NONZERO weight."""
    out = []
    for ck, cell in model.items():
        cls = type(cell).__name__
        for name, param in cell.named_parameters():
            flat = param.detach().flatten()
            for i, v in enumerate(flat.tolist()):
                if v != 0.0:
                    out.append((ck, cls, name, i, v))
    return out


# --------------------------------------------------------------------------- #
# SYMBOLS-ON decompile: emit the DSL listing
# --------------------------------------------------------------------------- #
def decompile_dsl(model) -> str:
    lines = ["# weight-decompiler listing (symbols-ON): model -> construction source",
             "# regenerating: see regenerate() — feeds these through the REAL builders"]
    for ck, cell in model.items():
        cls = type(cell).__name__
        lines.append(f"cell {ck} : {cls} {{")
        for name, param in cell.named_parameters():
            flat = param.detach().flatten()
            nz = [(i, v) for i, v in enumerate(flat.tolist()) if v != 0.0]
            for i, v in nz:
                prov = PROVENANCE.get((cls, name), ("builder", "positional weight"))
                lines.append(f"    {name}[{i}] = {v!r}   # {prov[0]}: {prov[1]}")
        lines.append("}")
    return "\n".join(lines) + "\n"


def regenerate(dsl_text, model):
    """The GROUND-TRUTH check: parse the DSL listing and write every declared
    weight back into a FRESH instance of the ACTUAL builders; return the fresh
    model."""
    fresh = {}
    for ck, cell in model.items():
        fresh[ck] = type(cell)() if type(cell).__name__ != "BitExplodeBitwiseCell" \
            else type(cell)(cell.op if hasattr(cell, "op") else "OR")
    cur = None
    for ln in dsl_text.splitlines():
        ln = ln.split("#")[0].strip()
        if ln.startswith("cell "):
            cur = ln.split()[1]
        elif ln and cur and "=" in ln and "[" in ln:
            lhs, rhs = ln.split("=", 1)
            name = lhs.split("[")[0].strip()
            v = float(rhs.strip())
            p = dict(fresh[cur].named_parameters())[name]
            with torch.no_grad():
                p.fill_(v)
    return fresh


def byte_identical(model_a, model_b) -> bool:
    for ck in model_a:
        pa = dict(model_a[ck].named_parameters())
        pb = dict(model_b[ck].named_parameters())
        if set(pa) != set(pb):
            return False
        for n in pa:
            ta, tb = pa[n].detach(), pb[n].detach()
            if ta.shape != tb.shape or ta.dtype != tb.dtype:
                return False
            if not torch.equal(ta, tb):
                return False
    return True


# --------------------------------------------------------------------------- #
# SYMBOLS-FREE attribution: values + positions only
# --------------------------------------------------------------------------- #
def symbols_free(model):
    res = {}
    nonzeros = collect_nonzeros(model)
    # cluster by EXACT value (the census D metric)
    by_value = defaultdict(list)
    for ck, cls, name, i, v in nonzeros:
        by_value[v].append((ck, name, i))
    # how many distinct constructions share each value (ambiguity)
    amb = 0
    value_families = []
    for v, sites in sorted(by_value.items(), key=lambda kv: -len(kv[1])):
        cells = {ck for ck, _, _ in sites}
        params = {(ck, n) for ck, n, _ in sites}
        value_families.append({
            "value": v, "positions": len(sites), "cells": sorted(cells),
            "distinct (cell,param) slots": len(params),
        })
        if len(params) > 1:
            amb += len(sites)
    res["n_nonzero"] = len(nonzeros)
    res["D_distinct_values"] = len(by_value)
    res["value_families"] = value_families
    res["ambiguous_positions"] = amb          # value shared across >1 slot
    res["ambiguous_pct"] = 100.0 * amb / max(len(nonzeros), 1)
    # structural regularity WITHOUT symbols: multiplicity of each value hints at
    # the shared-cell reuse (e.g. SCALE x 3 = add's three up-weights) but the
    # METHOD (§591 vs §593) is not recoverable from values alone when the same
    # scale constant is used by both.
    scale_like = [v for v in by_value if abs(abs(v) - 1e6) < 1e-3]
    res["scale_family"] = {
        "values": scale_like,
        "total_positions": sum(len(by_value[v]) for v in scale_like),
        "note": "the SiLU identity SCALE is shared by §591 add, §593 mul and the "
                "§574 zero detector — value clustering CANNOT tell them apart",
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsl", action="store_true")
    a = ap.parse_args()
    model = build_model()
    dsl = decompile_dsl(model)
    if a.dsl:
        print(dsl)
    print("=" * 88)
    print("WEIGHT DECOMPILER (symbols-ON): DSL regeneration through the real builders")
    print("=" * 88)
    fresh = regenerate(dsl, model)
    ok = byte_identical(model, fresh)
    nz = len(collect_nonzeros(model))
    print(f"  nonzero weight positions : {nz}")
    print(f"  regenerate(dsl(builders)) == builders : "
          f"{'BYTE-IDENTICAL' if ok else 'MISMATCH'}")
    print()
    print("=" * 88)
    print("WEIGHT DECOMPILER (symbols-FREE): value/position clustering only")
    print("=" * 88)
    sf = symbols_free(model)
    print(f"  nonzero positions: {sf['n_nonzero']}   D (distinct exact values): "
          f"{sf['D_distinct_values']}")
    for fam in sf["value_families"]:
        print(f"    value {fam['value']!r:>24} : {fam['positions']:3d} positions "
              f"across {len(fam['cells'])} cells / "
              f"{fam['distinct (cell,param) slots']} slots")
    print(f"  positions whose value is shared across >1 (cell,param) slot "
          f"(role ambiguous without symbols): {sf['ambiguous_positions']} "
          f"({sf['ambiguous_pct']:.1f}%)")
    print(f"  {sf['scale_family']['note']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
