#!/usr/bin/env python3
"""L5b feasibility inventory, MEASURED on the real frame networks (c4_min/minparam_frames,
fp64 and fp32 base builds): what a literal-forward C simulator would have to evaluate per
token -- non-zero weights read (multiply-adds), elementwise nonlinearity evaluations, and
how many exp() evaluations are NON-TRIVIAL (result not exactly 0.0 or 1.0, i.e. where the
platform exp's last bits reach the residual stream and a bit-exact simulator must
reproduce numpy's exp implementation bit for bit).

Runs the `fast` evaluator (the one the gates use) on a short real program, with np.exp
wrapped inside core.py's namespace only, and the Runner's matmuls counted by the non-zeros
of the matrices it multiplies.

    python3 analysis/selfhost_levels/l5b_inventory.py --kind fp64 --tokens 1500
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64", choices=["fp64", "fp32"])
    ap.add_argument("--tokens", type=int, default=1500)
    a = ap.parse_args()
    from c4_min.minparam_frames import core, run as R
    from c4_min import isa  # noqa: F401
    stats = dict(exp_calls=0, exp_elems=0, exp_nontrivial=0, exp_underflow0=0, exp_one=0)
    real_exp = np.exp

    def exp(z, *args, **kw):
        y = real_exp(z, *args, **kw)
        arr = np.asarray(y)
        stats["exp_calls"] += 1
        stats["exp_elems"] += arr.size
        z0 = int((arr == 0).sum())
        one = int((arr == 1).sum())
        stats["exp_underflow0"] += z0
        stats["exp_one"] += one
        stats["exp_nontrivial"] += arr.size - z0 - one
        return y

    class NPProxy:
        def __getattr__(self, k):
            return exp if k == "exp" else getattr(np, k)
    core.np = NPProxy()
    spec, comp = R.get_net(a.kind)
    # literal-forward weight reads per token: non-zeros of every matrix the dense forward uses
    nnz = 0
    for kind, layer in comp.layers:
        for k, v in layer.items():
            if isinstance(v, np.ndarray) and v.ndim == 2:
                nnz += int(np.count_nonzero(v))
            if k == "all" and isinstance(v, dict):
                for kk, vv in v.items():
                    if isinstance(vv, np.ndarray) and vv.ndim == 2:
                        nnz += int(np.count_nonzero(vv))
    nnz += int(np.count_nonzero(comp.U))
    from c4_min.minparam_frames import battery as BT
    progs = BT.micro()
    code = progs["call"]
    out = R.generate(code, kind=a.kind, max_tokens=a.tokens)
    n = out["forwards"]
    rec = dict(kind=a.kind, forwards=n, emitted=len(out["emitted"]),
               dense_matrix_nonzeros_per_forward=nnz,
               exp_elems_per_forward=stats["exp_elems"] / n,
               exp_nontrivial_per_forward=stats["exp_nontrivial"] / n,
               exp_nontrivial_total=stats["exp_nontrivial"], **stats,
               dtype=str(spec.dtype), numpy=np.__version__)
    print(json.dumps(rec, indent=1))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(rec, open(os.path.join(HERE, "results", f"l5b_inventory_{a.kind}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
