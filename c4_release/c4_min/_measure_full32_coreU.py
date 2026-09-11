"""Measure the whole-ISA core U (FFN hidden UNITS) per op-group, with the full-32-bit
default ON (or C4_FULL32_K=0 for the golden 8-bit-fold build).

Core U = Σ over base (non-divmod-attention) blocks of the FFN hidden-unit count
(``gate_csr.shape[0]`` = W_up rows, dedup of zero-padding via the spec), grouped by
which op family the block serves.  Reports the per-op split the report table needs.

Run:  PYTHONPATH=<c4_release> C4_LOGSINK_DIV=1 [C4_FULL32_K=0] \
      python -u -m c4_min._measure_full32_coreU
"""
import os

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/connectome/c4cache")
os.environ.setdefault("C4_LOGSINK_DIV", "1")

import torch

from . import qwen_full_vm as Q


def _units_of_spec(spec) -> int:
    """The block's core U = the count of non-zero FFN weights (nnz over
    W_up/W_gate/W_down + biases), matching docs/FITS05B_FULL32_LEAN_REPORT.md's
    per-op U ledger (correctness-first: it grows when a method gets wider)."""
    total = 0
    for k in ("W_up", "b_up", "W_gate", "b_gate", "W_down", "b_down"):
        t = spec.get(k)
        if t is not None and torch.is_tensor(t):
            total += int((t != 0).sum())
    return total


def _group_of(name: str) -> str:
    if name.startswith("ls"):
        return "divide"
    if name.startswith("alu-mul") or name.startswith("alu-muld"):
        return "MUL"
    if name.startswith("alu-add") or name.startswith("alu-sub"):
        return "add/sub"
    if name.startswith("bw-tshift") or name.startswith("bw-shift") or name.startswith("alu-shift"):
        return "shift"
    if name.startswith("cmp"):
        return "cmp"
    if name.startswith("bw-"):
        return "bitwise"
    if name.startswith("alu-"):
        return "alu-other"
    return "base"


def measure():
    from . import isa
    subset = Q.SUBSET_FULL
    code_size = 24
    QL = Q.QwenFullLayout(code_size, subset, efficient_alu=True,
                          recurrent_divmod=False, code_from_memory=True,
                          shift_via_mul=True, div_logsink=True)
    L = QL.L
    block_specs = Q._block_specs(L, code_size, subset, efficient_alu=True,
                                 recurrent_divmod=False, code_from_memory=True,
                                 shift_via_mul=QL.shift_via_mul,
                                 div_logsink=QL.div_logsink)
    groups = {}
    per_name = {}
    total = 0
    for name, spec in block_specs:
        u = _units_of_spec(spec)
        g = _group_of(name)
        groups[g] = groups.get(g, 0) + u
        per_name[name] = per_name.get(name, 0) + u
        total += u

    print("=" * 70)
    print(f"WHOLE-ISA CORE U (FFN units)  full32={Q.full32_enabled()}  "
          f"shift_via_mul={QL.shift_via_mul}  K={Q.norm_k():.0e}")
    print("=" * 70)
    order = ["divide", "MUL", "bitwise", "shift", "add/sub", "cmp",
             "alu-other", "base"]
    for g in order:
        if g in groups:
            print(f"  {g:<12}: {groups[g]:>8,d} U")
    for g in groups:
        if g not in order:
            print(f"  {g:<12}: {groups[g]:>8,d} U")
    print("-" * 70)
    print(f"  {'CORE U':<12}: {total:>8,d} U   ({len(block_specs)} blocks)")
    print("=" * 70)
    return total, groups, per_name


if __name__ == "__main__":
    measure()
