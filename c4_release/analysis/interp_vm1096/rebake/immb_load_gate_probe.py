"""IMM-B iteration probe: where does the OB1 byte-1 relay fire, and what do
the load-op lanes (OP_LI / OP_LC) read there?

The combined-build differential found ONE new wrong byte attributable to
C4_REBAKE_IMMB_OB1_CARRY alone (p2 rand_01: the LC producing step re-emits
the previous step's byte-1 token 0xFF as AX byte 1; oracle 0).  The relay
carries the previous step's byte 1 — correct on CARRIED steps, wrong on a
load step (LI/LC rewrite AX).  This probe measures, on the relay block's
input residual, at every row where any relay unit is ON (silu(up) > 0.5),
the OP_LI / OP_LC lane values, split by the executing step's opcode — the
numbers that size a load-op NOT-blocker.  Output JSON = argv[1].
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate as V  # noqa: E402

t1, p2, p3 = V.t1, V.p2, V.p3


def main(out):
    import torch
    import torch.nn.functional as F
    from neural_vm.verification.faithful_interpreter import ModelExactForward
    from neural_vm.vm_step import Token
    model, layout, info = V.build()
    dp = layout.dim_positions
    ob1 = dp["OB1_LO_PREV_STEP"]
    blk_idx, units = None, None
    for i, b in enumerate(model.blocks):
        f = t1.ffn_of_block(b)
        if f is None or f.W_gate.shape[1] <= ob1:
            continue
        u = torch.nonzero(f.W_gate.data[:, ob1:ob1 + 32].abs().sum(1)).flatten()
        if len(u):
            blk_idx, units = i, u.tolist()
            break
    assert blk_idx is not None
    f = t1.ffn_of_block(model.blocks[blk_idx])
    cap = {}
    h = model.blocks[blk_idx].register_forward_hook(
        lambda m, inp, o: cap.__setitem__("x", inp[0].detach()[0].double()))
    real = ModelExactForward(model)
    lanes = {n: dp[n] for n in ("OP_LI", "OP_LC", "OP_LI_RELAY", "OP_LC_RELAY", "OP_SI", "OP_SC", "OP_IMM",
                                "OP_NOP", "OP_PSH", "OP_LEA")}
    progs = (p2.phase2_programs() + p2.random_programs()
             + V.fx8_programs() + p3.random_programs())
    STEP = Token.STEP_TOKENS
    rows = []
    for p in progs:
        tape, _vm, plen = t1._tape(p["bytecode"], p.get("data", b""))
        with torch.no_grad():
            real.forward(tape)
        x = cap["x"]
        up = F.linear(x, f.W_up.data.double()[units]) + f.b_up.data.double()[units]
        on = (F.silu(up) > 0.5).any(1)
        ops = p3._replay_ops(p["bytecode"], p.get("data", b""))
        for r in torch.nonzero(on).flatten().tolist():
            step = (r - plen) // STEP if r >= plen else None
            op = None
            if step is not None and step < len(ops):
                op = p3._opname(ops[step]) if not isinstance(ops[step], str) else ops[step]
            rows.append({"prog": p["name"], "row": r, "step": step,
                         "up_max_over_S": round(float(up[r].max()) / 100.0, 3),
                         "off": (r - plen) % STEP if step is not None else None,
                         "op": op,
                         **{k: round(float(x[r, v]), 4) for k, v in lanes.items()}})
    h.remove()
    by_op = {}
    for r in rows:
        d = by_op.setdefault(str(r["op"]), {"n": 0, "OP_LI_min": 1e9,
                                             "OP_LI_max": -1e9,
                                             "OP_LC_min": 1e9,
                                             "OP_LC_max": -1e9})
        d["n"] += 1
        for k in ("OP_LI", "OP_LC"):
            d[k + "_min"] = min(d[k + "_min"], r[k])
            d[k + "_max"] = max(d[k + "_max"], r[k])
    res = {"build": info, "flags": {k: v for k, v in os.environ.items()
                                    if k.startswith("C4_REBAKE")},
           "relay_block": blk_idx, "relay_units": units,
           "n_on_rows": len(rows), "by_step_op": by_op, "rows": rows}
    print(json.dumps({"relay_block": blk_idx, "n_on_rows": len(rows),
                      "by_step_op": by_op}, indent=1))
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
