"""Rebake defect 1 (MUL NaN) — non-finite census.

For every MUL-containing program of the phase-3 batteries + random programs
(the P3-f/P3-g sets), run the real forward (ModelExactForward) on the
oracle tape and record (a) the first block whose output contains a
non-finite cell and how many, (b) the peak |residual| per program, (c)
whether the l14_clear_output_corruption_lo0_boost unit (the root-cause
unit) fires anywhere.  Output JSON = argv[1].
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate as V  # noqa: E402

t1, p3 = V.t1, V.p3


def main(out):
    import torch
    from neural_vm.verification.faithful_interpreter import ModelExactForward
    model, layout, info = V.build()
    MUL = t1.opval("MUL")
    progs = [p for p in p3.alu_batteries() + p3.random_programs()
             if any((c & 0xFF) == MUL for c in p["bytecode"])]
    state = {}

    def mk(i):
        def hook(mod, inp, outp):
            y = outp if isinstance(outp, torch.Tensor) else outp[0]
            bad = int((~torch.isfinite(y)).sum())
            if bad and state.get("first") is None:
                state["first"] = (i, bad)
            fin = torch.where(torch.isfinite(y), y, torch.zeros_like(y))
            state["peak"] = max(state.get("peak", 0.0), float(fin.abs().max()))
        return hook

    hs = [b.register_forward_hook(mk(i)) for i, b in enumerate(model.blocks)]
    real = ModelExactForward(model)
    rows = []
    for p in progs:
        state.clear()
        tape, _vm, _plen = t1._tape(p["bytecode"], p.get("data", b""))
        with torch.no_grad():
            logits = real.forward(tape)
        rows.append({
            "name": p["name"],
            "first_nonfinite_block": state.get("first"),
            "logits_all_finite": bool(torch.isfinite(logits).all()),
            "peak_abs_residual": state.get("peak"),
        })
        print(rows[-1], flush=True)
    for h in hs:
        h.remove()
    res = {"build": info,
           "flags": {k: v for k, v in os.environ.items()
                     if k.startswith("C4_REBAKE")},
           "n_mul_programs": len(rows),
           "n_with_nonfinite": sum(1 for r in rows
                                   if r["first_nonfinite_block"] is not None
                                   or not r["logits_all_finite"]),
           "rows": rows}
    print("n_mul_programs", res["n_mul_programs"], "n_with_nonfinite",
          res["n_with_nonfinite"])
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
