"""IMM-A (defect 3) instruments.

  attr  — per-block OUTPUT_LO/HI write attribution at the producing-step AX
          byte-1/byte-2 rows (rows predicting AX bytes 2/3) for the 24-bit
          packed witness, the native -1 packing, and the 0x7FFFFF control.
  prod  — production full_trace (FaithfulAutoregressiveRunner) on the IMM-A
          witness battery + controls.

REBAKE_ROOT=<scratch> [C4_REBAKE_IMM_SIGNEXT=1] python imma_probe.py attr|prod OUT.json
"""

import contextlib
import io
import json
import os
import sys

ROOT = os.environ.get("REBAKE_ROOT",
                      "/home/alexlitz/.claude/jobs/89327063/tmp/rebake_scratch_imma")
os.environ["VM1096_GOLDEN_ROOT"] = ROOT
sys.path.insert(0, os.path.join(ROOT, "c4_release"))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("C4_SKIP_DIM_INTEGRITY", "1")
os.environ.setdefault("C4_SKIP_GATE_CHECK", "1")
os.environ.setdefault("C4_TEST_SPEC_K", "0")

import validate as V  # noqa: E402  (build + hash + oracle_steps)
import proof_tranche1 as t1  # noqa: E402


def native(op, imm):
    return t1.opval(op) | (imm << 8)


def battery():
    P = t1.packed
    return [
        ("immA_fork_24bit_0xffffff", [P("IMM", 0xFFFFFF), P("NOP"), P("EXIT")]),
        ("immA_fork_24bit_0x800000", [P("IMM", 0x800000), P("NOP"), P("EXIT")]),
        ("immA_exit_0xffffff", [P("IMM", 0xFFFFFF), P("EXIT")]),
        ("immA_exit_0x800000", [P("IMM", 0x800000), P("EXIT")]),
        ("immA_exit_0x8a1234", [P("IMM", 0x8A1234), P("EXIT")]),
        ("immA_exit_0xfffff0", [P("IMM", 0xFFFFF0), P("EXIT")]),
        ("ctrl_exit_0x7fffff", [P("IMM", 0x7FFFFF), P("EXIT")]),
        ("ctrl_exit_0x7f0000", [P("IMM", 0x7F0000), P("EXIT")]),
        ("ctrl_exit_0x123456", [P("IMM", 0x123456), P("EXIT")]),
        ("ctrl_native_neg1", [native("IMM", -1), P("EXIT")]),
        ("ctrl_native_neg2", [native("IMM", -2), P("EXIT")]),
        ("ctrl_native_neg100000", [native("IMM", -100000), P("EXIT")]),
        ("ctrl_native_neg8388608", [native("IMM", -8388608), P("EXIT")]),
        ("ctrl_exit_255", [P("IMM", 255), P("EXIT")]),
        ("ctrl_exit_0", [P("IMM", 0), P("EXIT")]),
        ("immA_psh_add", [P("IMM", 0xFFFFFF), P("PSH"), P("IMM", 1),
                          P("ADD"), P("EXIT")]),
    ]


def attr(model, layout):
    import torch
    dp = layout.dim_positions

    def base(n):
        v = dp[n]
        return v[0] if isinstance(v, (list, tuple)) else int(v)
    OL = list(range(base("OUTPUT_LO"), base("OUTPUT_LO") + 16))
    OH = list(range(base("OUTPUT_HI"), base("OUTPUT_HI") + 16))
    P = t1.packed
    cases = {"pk_ffffff": [P("IMM", 0xFFFFFF), P("NOP"), P("EXIT")],
             "native_m1": [native("IMM", -1), P("NOP"), P("EXIT")],
             "pk_7fffff": [P("IMM", 0x7FFFFF), P("NOP"), P("EXIT")]}
    out = {}
    for name, bc in cases.items():
        tape, _vm, pl = t1._tape(bc, b"")
        for off in (7, 8):
            row = pl + off
            key = f"{name}@off{off}"
            rec = {"cur_tok": tape[row], "next_tok": tape[row + 1], "blocks": []}
            with torch.no_grad():
                x = model.embed(torch.tensor([list(tape)]))
                for bi, b in enumerate(model.blocks):
                    x2 = b(x, kv_cache=None, x_is_new_only=False)
                    d = (x2 - x)[0, row]
                    lo, hi = d[OL], d[OH]
                    if lo.abs().max() > 0.05 or hi.abs().max() > 0.05:
                        rec["blocks"].append({
                            "blk": bi, "L": getattr(b, "_logical_layer", None),
                            "wrapper": bool(getattr(b, "_is_post_op_expansion", False)),
                            "lo": [round(v, 2) for v in lo.tolist()],
                            "hi": [round(v, 2) for v in hi.tolist()]})
                    x = x2
                fin = x[0, row]
                rec["final_lo_argmax"] = int(fin[OL].argmax())
                rec["final_hi_argmax"] = int(fin[OH].argmax())
            out[key] = rec
            print("==", key, rec["cur_tok"], "->", rec["next_tok"],
                  "final", rec["final_hi_argmax"], rec["final_lo_argmax"])
            for b in rec["blocks"]:
                print("   ", b)
    return out


def units(model, layout, blk=13, cases=None):
    """Unit-level attribution in block `blk` (attn vs ffn split; FFN units
    writing OUTPUT at the producing-step byte-2 row, with rule names)."""
    import torch
    dp = layout.dim_positions
    inv = t1.layer_rule_inventory(layout)
    b = model.blocks[blk]
    ll = getattr(b, "_logical_layer", None)
    ffn = t1.ffn_of_block(b)
    names = {}
    fps = {}
    for op_n, r in inv.get(ll, []):
        fp = t1.rule_fingerprint(r, dp)
        if fp is not None:
            fps.setdefault(fp, []).append(f"{op_n}:{r.name}")
    for u in range(ffn.W_up.shape[0]):
        fp = t1.unit_fingerprint(ffn, u)
        if fp in fps:
            names[u] = fps[fp]
    inv_dim = {}
    for n, v in dp.items():
        base = v[0] if isinstance(v, (list, tuple)) else v
        try:
            base = int(base)
        except Exception:
            continue
        inv_dim.setdefault(base, n)

    def dname(c):
        best = None
        for bse, n in inv_dim.items():
            if bse <= c and (best is None or bse > best[0]):
                best = (bse, n)
        return f"{best[1]}+{c-best[0]}" if best else str(c)

    def base(n):
        v = dp[n]
        return v[0] if isinstance(v, (list, tuple)) else int(v)
    OUT = (list(range(base("OUTPUT_LO"), base("OUTPUT_LO") + 16))
           + list(range(base("OUTPUT_HI"), base("OUTPUT_HI") + 16)))
    P = t1.packed
    cases = cases or {"pk_ffffff": [P("IMM", 0xFFFFFF), P("NOP"), P("EXIT")],
                      "native_m1": [native("IMM", -1), P("NOP"), P("EXIT")]}
    out = {}
    for name, bc in cases.items():
        tape, _vm, pl = t1._tape(bc, b"")
        row = pl + 8
        with torch.no_grad():
            x = model.embed(torch.tensor([list(tape)]))
            for blk_i in range(blk):
                x = model.blocks[blk_i](x, kv_cache=None, x_is_new_only=False)
            xa = b.attn(x, kv_cache=None, x_is_new_only=False)
            da = (xa - x)[0, row][OUT]
            xr = xa[0, row]
            up = ffn.W_up.data @ xr + ffn.b_up.data
            gate = ffn.W_gate.data @ xr + ffn.b_gate.data
            act = torch.nn.functional.silu(up) * gate
            contrib = ffn.W_down.data[OUT] * act[None, :]  # [32, H]
            score = contrib.abs().sum(0)
            top = torch.argsort(score, descending=True)[:12].tolist()
        rec = {"attn_delta_out": [round(v, 2) for v in da.tolist()],
               "units": []}
        for u in top:
            if score[u] < 0.05:
                break
            conds = [(dname(int(c)), round(float(ffn.W_up.data[u, c]), 2))
                     for c in torch.nonzero(ffn.W_up.data[u]).flatten().tolist()]
            gts = [(dname(int(c)), round(float(ffn.W_gate.data[u, c]), 2))
                   for c in torch.nonzero(ffn.W_gate.data[u]).flatten().tolist()]
            wr = [(dname(OUT[i]), round(float(contrib[i, u]), 2))
                  for i in range(32) if abs(float(contrib[i, u])) > 0.05]
            rec["units"].append({"u": u, "rule": names.get(u), "up": round(float(up[u]), 2),
                                 "gate": round(float(gate[u]), 3),
                                 "b_up": round(float(ffn.b_up.data[u]), 2),
                                 "conds": conds, "gate_terms": gts, "writes": wr})
        out[name] = rec
        print("==", name, "attn", rec["attn_delta_out"])
        for r in rec["units"]:
            print("   ", r)
    return out


def dims_at(model, layout, blk=13):
    """Block-`blk` FFN-input (post-attention) values of the dims the sign-extension rules read,
    at AX byte rows (slice offsets 5..9) of steps 0..2."""
    import torch
    dp = layout.dim_positions

    def pos(n):
        nm, _, off = n.partition("+")
        v = dp[nm]
        b0 = v[0] if isinstance(v, (list, tuple)) else int(v)
        return b0 + (int(off) if off else 0)
    from neural_vm.unified_compiler.ops.l8_ops import marker_bank_index
    AX_I = marker_bank_index("AX")
    want = (["IS_BYTE", f"H1+{AX_I}", "OP_IMM", "MARK_AX", "BYTE_INDEX_0",
             "BYTE_INDEX_1", "BYTE_INDEX_2", "BYTE_INDEX_3", "CONST"]
            + [f"CLEAN_EMBED_HI+{k}" for k in (0, 7, 8, 15)]
            + [f"AX_CARRY_LO+{k}" for k in (0, 1, 15)]
            + [f"AX_CARRY_HI+{k}" for k in (0, 1, 15)])
    P = t1.packed
    cases = {"pk_ffffff": [P("IMM", 0xFFFFFF), P("NOP"), P("EXIT")],
             "native_m1": [native("IMM", -1), P("NOP"), P("EXIT")],
             "pk_7fffff": [P("IMM", 0x7FFFFF), P("NOP"), P("EXIT")],
             "nat_0x01800000": [native("IMM", 0x01800000), P("NOP"), P("EXIT")],
             "psh_add": [P("IMM", 0xFFFFFF), P("PSH"), P("IMM", 1), P("ADD"), P("EXIT")]}
    out = {}
    from neural_vm.vm_step import Token
    ST = Token.STEP_TOKENS
    for name, bc in cases.items():
        tape, _vm, pl = t1._tape(bc, b"")
        with torch.no_grad():
            x = model.embed(torch.tensor([list(tape)]))
            for blk_i in range(blk):
                x = model.blocks[blk_i](x, kv_cache=None, x_is_new_only=False)
            # post-attention residual = the FFN input of block `blk`
            x = model.blocks[blk].attn(x, kv_cache=None, x_is_new_only=False)
        for st in range(min(3, (len(tape) - pl) // ST)):
            for off in (5, 6, 7, 8, 9):
                row = pl + st * ST + off
                vals = {n: round(float(x[0, row, pos(n)]), 2) for n in want}
                out[f"{name}@s{st}o{off}"] = vals
                print(f"{name}@s{st}o{off} tok={tape[row]}", vals)
    return out


def prod(model, layout):
    from neural_vm.verification.faithful_autoregressive import (
        FaithfulAutoregressiveRunner,
    )
    bat = battery()
    runner = FaithfulAutoregressiveRunner(model=model, layout=layout,
                                          disk_cache=False)
    verdicts = runner.run_batch_fail_fast(
        [b[1] for b in bat], data_list=[b"" for _ in bat],
        expected_steps_list=[V.oracle_steps(b[1]) for b in bat],
        max_steps=None, criterion="full_trace")
    rows = []
    for b, v in zip(bat, verdicts):
        r = {"name": b[0], "status": v.get("status"),
             "divergence_step": v.get("divergence_step"),
             "exit_code": v.get("exit_code")}
        rows.append(r)
        print(r)
    return rows


def main():
    mode, outp = sys.argv[1], sys.argv[2]
    model, layout, info = V.build()
    print("[build]", info)
    res = {"build": info, "flags": {k: v for k, v in os.environ.items()
                                    if k.startswith("C4_REBAKE")}}
    if mode == "attr":
        res["attr"] = attr(model, layout)
    elif mode == "units":
        res["units"] = units(model, layout, blk=int(os.environ.get("IMMA_BLK", "13")))
    elif mode == "dims":
        res["dims"] = dims_at(model, layout, blk=int(os.environ.get("IMMA_BLK", "13")))
    elif mode == "prod":
        res["prod"] = prod(model, layout)
    with open(outp, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
