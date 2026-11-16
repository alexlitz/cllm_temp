"""IMM-A (defect 3): compare_symbolic_to_lowered_ffn on the two new rules
(fresh-lowered AND against the baked block-13 units of the flag-ON build),
plus a per-rule symbolic fire/no-fire table on the measured witness states.

REBAKE_ROOT=<scratch> C4_REBAKE_IMM_SIGNEXT=1 python imma_compare.py OUT.json
"""

import json
import os
import sys

ROOT = os.environ["REBAKE_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "c4_release"))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import validate as V  # noqa: E402
import proof_tranche1 as t1  # noqa: E402


def main():
    assert os.environ.get("C4_REBAKE_IMM_SIGNEXT", "0") != "0"
    from neural_vm.unified_compiler.ir import compare_symbolic_to_lowered_ffn
    from neural_vm.unified_compiler.ops.l8_ops import (
        make_layer8_imm_signext_ir, _layer8_imm_signext_rules,
    )
    model, layout, info = V.build()
    dp = layout.dim_positions
    ir = make_layer8_imm_signext_ir()
    rep = compare_symbolic_to_lowered_ffn(ir, dp, S=100.0)
    out = {"build": info, "fresh_lowering": {"ok": bool(rep.ok),
                                             "report": str(rep)[:2000]}}
    # baked-unit containment: each rule's exact fingerprint must be a unit of
    # the L8-hosting block (block 13) — and of NO other block
    rules = _layer8_imm_signext_rules(100.0)
    found = {}
    for r in rules:
        fp = t1.rule_fingerprint(r, dp)
        hits = []
        for bi, b in enumerate(model.blocks):
            f = t1.ffn_of_block(b)
            if f is None:
                continue
            for u in range(f.W_up.shape[0]):
                if t1.unit_fingerprint(f, u) == fp:
                    hits.append((bi, u))
        found[r.name] = hits
    out["baked_units"] = found
    print(json.dumps(out, indent=1, default=str))
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
