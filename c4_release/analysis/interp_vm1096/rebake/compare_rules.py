"""Rebake: run compare_symbolic_to_lowered_ffn on changed rule families.

    REBAKE_ROOT=<scratch> C4_REBAKE_X=1 python compare_rules.py \
        --rules neural_vm.unified_compiler.ops.l14_ops:_layer14_clear_output_corruption_rules \
        [--rules mod:fn ...] --out results/<name>.json

Each ``mod:fn`` is called as ``fn(100.0)`` (S) and must return an iterable of
FFNRule.  Every rule is checked in isolation (the helper's synthetic state:
declaration semantics, lowering contract, symbolic-vs-lowered output) against
the dim_positions of the build selected by the env.
"""

import argparse
import importlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, layout, info = V.build()
    del model
    from neural_vm.unified_compiler.ir import compare_symbolic_to_lowered_ffn
    dp = layout.dim_positions
    rep = {"build": info,
           "flags": {k: v for k, v in os.environ.items()
                     if k.startswith("C4_REBAKE")},
           "families": {}}
    for spec in a.rules:
        mod, fn = spec.split(":")
        rules = list(getattr(importlib.import_module(mod), fn)(100.0))
        rows = []
        for r in rules:
            rpt = compare_symbolic_to_lowered_ffn(r, dp, S=100.0)
            rows.append({"rule": r.name, "ok": bool(rpt.ok),
                         "issues": [str(i) for i in rpt.issues][:4]})
        rep["families"][spec] = {
            "n_rules": len(rows),
            "n_ok": sum(1 for x in rows if x["ok"]),
            "failures": [x for x in rows if not x["ok"]],
        }
        print(f"{spec}: {rep['families'][spec]['n_ok']}/{len(rows)} ok")
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1, default=str)


if __name__ == "__main__":
    main()
