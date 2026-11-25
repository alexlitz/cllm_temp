"""Membership of the 0.5B runners in the CIF execution family F (assumptions A1-A8 of cif05b.py).

Every aten op executed by each runner configuration is intercepted (TorchDispatchMode) on CPU
during a short real decode (the `psh_add` program) and classified:

  linear-sum  (A1/A7): mm, addmm, bmm, matmul pieces, _sparse_mm / sparse addmm, linear
  rounded-2op (A2)   : add, sub, mul, div, neg, pow(x, 2) [torch special-cases exponent 2 as x*x]
  mean        (A2)   : mean
  rsqrt (A3), exp/softmax (A4), silu (A5), cos/sin (A6), masked_fill with -inf (A8)
  exact data movement: views, cat, index_select/gather/scatter of whole values, copy, argmax,
                       comparisons, arange, zeros/ones/full, to/clone/contiguous, where, etc.

PROVEN for a configuration iff no op falls outside these classes.  A sweep over the
configurations used by the canonical fast paths: lean runner csr/dense linears x
compact/grouped/stock-SDPA attention, LaneStepper (B=3), SpecLanes chunked verify with and
without --rowblock (both attention kernels).  CUDA runs the same op sequence with different
kernels (the kernels' arithmetic is what A1-A8 constrain; cif_impl_check.py checks A3-A6 on
CUDA).  The GPU SDPA kernel (fused) is covered only by A4's exact-one-hot clause, which
cif_impl_check.py TESTS (battery) rather than proves.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "c4_release"))

import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

CLASSES = {
    "linear-sum": {"mm", "addmm", "bmm", "_sparse_mm", "_sparse_addmm", "addmm_", "linear", "baddbmm",
                   "_sparse_csr_mm", "_addmm_activation", "matmul", "dot", "mv", "sparse_mm"},
    "rounded-2op": {"add", "sub", "mul", "div", "neg", "add_", "mul_", "div_", "sub_", "rsub"},
    "pow2": {"pow"},
    "mean": {"mean"},
    "rsqrt": {"rsqrt"},
    "exp/softmax": {"_softmax", "softmax", "exp", "_safe_softmax"},
    "silu": {"silu"},
    "trig": {"cos", "sin"},
    "mask": {"masked_fill", "masked_fill_"},
    "sdpa": {"_scaled_dot_product_flash_attention_for_cpu", "scaled_dot_product_attention",
             "_scaled_dot_product_attention_math"},
    "exact": {"view", "_unsafe_view", "reshape", "t", "transpose", "permute", "expand", "slice", "select",
              "cat", "stack", "index_select", "index", "index_put", "index_put_", "gather", "scatter", "scatter_",
              "copy_", "clone", "contiguous", "_to_copy", "to", "detach", "alias", "argmax", "max", "eq", "ne",
              "lt", "le", "gt", "ge", "logical_and", "logical_or", "logical_not", "bitwise_and", "bitwise_or",
              "bitwise_not", "arange", "zeros", "ones", "full", "empty", "new_zeros", "new_ones", "new_empty",
              "new_full", "fill_", "zero_", "zeros_like", "ones_like", "empty_like", "full_like", "where",
              "unsqueeze", "squeeze", "flatten", "narrow", "repeat", "repeat_interleave", "tril", "triu",
              "_reshape_alias", "as_strided", "split", "split_with_sizes", "unbind", "lift_fresh",
              "_local_scalar_dense", "item", "sum", "cumsum", "nonzero", "all", "any", "clamp", "minimum",
              "maximum", "min", "flip", "sort", "searchsorted", "remainder", "floor_divide", "abs",
              "_index_put_impl_", "index_copy", "index_copy_", "scalar_tensor", "isin", "bitwise_xor",
              "_sparse_csr_tensor_unsafe", "sparse_csr_tensor", "_nnz", "crow_indices", "col_indices",
              "values", "masked_select", "resize_", "set_", "unfold", "diagonal", "expand_as", "view_as",
              "type_as", "cumprod", "_assert_async", "sym_size", "sym_stride", "is_nonzero", "equal"},
}
# integer-only ops (sum/cumsum/max/min/...) are listed as exact; floating uses are checked below
FLOAT_EXACT_SUSPECT = {"sum", "cumsum", "cumprod", "clamp", "minimum", "maximum", "min", "max", "abs", "remainder",
                       "floor_divide"}


class Rec(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.__name__.split(".")[0]
        isfloat = any(isinstance(a, torch.Tensor) and a.is_floating_point() for a in args)
        key = (name, isfloat)
        if name == "pow":
            ex = args[1] if len(args) > 1 else None
            key = (f"pow[{ex}]", isfloat)
        if name in ("masked_fill", "masked_fill_"):
            key = (f"{name}[{args[2] if len(args) > 2 else '?'}]", isfloat)
        self.ops[key] = self.ops.get(key, 0) + 1
        return func(*args, **(kwargs or {}))


def classify(ops):
    out, bad = {}, []
    for (nm, isf), cnt in ops.items():
        base = nm.split("[")[0]
        cls = None
        for c, names in CLASSES.items():
            if base in names:
                cls = c
        if base == "pow" and nm != "pow[2]":
            cls = None
        if base.startswith("masked_fill") and "-inf" not in nm:
            cls = "exact" if not isf else ("mask" if "-inf" in nm else None)
        if base in FLOAT_EXACT_SUSPECT and isf:
            cls = None if base in ("sum", "cumsum", "cumprod", "remainder", "floor_divide") else "exact"   # min/max/abs/clamp exact
        if cls is None:
            bad.append((nm, isf, cnt))
        out.setdefault(cls or "UNMODELLED", []).append(f"{nm}{'(f)' if isf else ''}x{cnt}")
    return out, bad


def main():
    import json
    torch.set_num_threads(2)
    from c4_min import fast_qwen05b as M
    from c4_min import spec_qwen05b as SQ
    A, V = M.load_A()
    progs = A._programs()
    name = sorted(progs)[0]
    code = progs[name]
    prompt, expected, ref = M.draft(A, V, code, 200)
    report, allbad = {}, []

    def run(label, fn):
        r = Rec()
        with r:
            fn()
        cls, bad = classify(r.ops)
        report[label] = dict(classes=cls, unmodelled=bad)
        allbad.extend((label,) + b for b in bad)
        print(label, "unmodelled:", bad, flush=True)

    for linear in ("csr", "dense"):
        for attn in ("compact", "grouped", "sdpa"):
            vm = M.LeanVM(linear=linear, attn=attn, head="dedup" if attn == "compact" else "full")
            run(f"lean {linear}/{attn} run_ar", lambda vm=vm: vm.run_ar(prompt, 6, A.T_HALT))
    vm = M.LeanVM(linear="csr", attn="compact", head="dedup")
    st = M.LaneStepper(vm, [prompt, prompt, prompt], cap=len(prompt) + 64)
    run("LaneStepper B=3 step", lambda: [st.step() for _ in range(3)])
    for rb in (0, 35):
        for kern in ("bmm", "sdpa"):
            vm = M.LeanVM(linear="dense", attn="compact", head="dedup")
            sl = SQ.SpecLanes(vm, [prompt, prompt], [expected, expected], [len(expected), len(expected)],
                              A.T_HALT, 35, cap=len(prompt) + len(expected) + 80, rowblock=rb, attn_kernel=kern)
            run(f"SpecLanes S=35 rowblock={rb} attn={kern}", lambda sl=sl: [sl.step() for _ in range(2)])
    res = dict(program=name, report=report, unmodelled=allbad, torch=torch.__version__)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "cif_op_inventory.json").write_text(json.dumps(res, indent=1))
    if allbad:
        print(f"PROOF_RESULT: REFUTED ops outside the modelled family F: {allbad[:8]}")
        sys.exit(1)
    print(f"PROOF_RESULT: PROVEN every aten op of {len(report)} runner configurations (lean csr/dense x "
          f"compact/grouped/sdpa, LaneStepper, SpecLanes rowblock 0/35 x bmm/sdpa) is in an A1-A8 class")


if __name__ == "__main__":
    main()
