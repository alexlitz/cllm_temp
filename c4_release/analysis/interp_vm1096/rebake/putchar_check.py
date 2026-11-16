"""Rebake defect 2 (PUTCHAR collision) — the weights-side check.

On the build selected by the env (REBAKE_ROOT + C4_REBAKE_* flags), locate
every declared io_putchar_routing rule AND every declared
l6_psh_stack0_marker_override rule in the L6 primary FFN by EXACT
fingerprint equality (t1.rule_fingerprint == t1.unit_fingerprint: every
W_up/W_gate/W_down term and both biases).  On the golden bake the 33 io
rows are superposed onto override rows (P4-c), so neither family closes
exactly; after the repin both families must close 33/33 + 96/96 with
distinct units.  Writes the result JSON given by argv[1].
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate as V  # noqa: E402  (sets up sys.path / env / phase modules)

t1 = V.t1


def main(out):
    import torch
    model, layout, info = V.build()
    dp = layout.dim_positions
    from neural_vm.unified_compiler.ops.model_ops import (
        _io_putchar_routing_rules,
    )
    from neural_vm.unified_compiler.ops.l6_ops import (
        _layer6_psh_stack0_marker_override_rules,
    )
    blk = next(b for b in model.blocks
               if getattr(b, "_logical_layer", None) == 6
               and not getattr(b, "_is_post_op_expansion", False))
    ffn = t1.ffn_of_block(blk)
    H = ffn.W_up.shape[0]
    baked = {}
    for u in range(H):
        fp = t1.unit_fingerprint(ffn, u)
        baked.setdefault(fp, []).append(u)

    def close(rules):
        rows = []
        for r in rules:
            fp = t1.rule_fingerprint(r, dp)
            rows.append({"rule": r.name, "units": baked.get(fp, [])})
        return rows

    io_rows = close(_io_putchar_routing_rules(100.0))
    mo_rows = close(_layer6_psh_stack0_marker_override_rules(100.0))
    io_units = [u for r in io_rows for u in r["units"]]
    mo_units = [u for r in mo_rows for u in r["units"]]
    res = {
        "build": info,
        "flags": {k: v for k, v in os.environ.items()
                  if k.startswith("C4_REBAKE")},
        "l6_hidden_units": H,
        "io_rules_exact": sum(1 for r in io_rows if r["units"]),
        "io_rules_total": len(io_rows),
        "override_rules_exact": sum(1 for r in mo_rows if r["units"]),
        "override_rules_total": len(mo_rows),
        "io_override_unit_intersection": sorted(set(io_units) & set(mo_units)),
        "io_rows": io_rows,
        "override_missing": [r["rule"] for r in mo_rows if not r["units"]],
    }
    res["PASS"] = (res["io_rules_exact"] == res["io_rules_total"]
                   and res["override_rules_exact"] == res["override_rules_total"]
                   and not res["io_override_unit_intersection"])
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("io_rows",)}, default=str)[:2000])
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
