"""Rebake defect 5 (JMP AX preserve) probe: trace the residual at the taken-JMP
step's AX-marker row (the row that emits AX byte 0) across every physical
block, for the JMP byte-form battery and the BNZ-taken control.

Prints, per block (input side), the OUTPUT_LO/HI, AX_CARRY_LO/HI nibble
vectors (argmax + max value) and the key gating scalars, then the final
logits' argmax at that row.  REBAKE_ROOT selects the scratch tree; the
C4_REBAKE_* env flags select the fixes.
"""

import contextlib
import io
import json
import os
import sys

ROOT = os.environ.get("REBAKE_ROOT",
                      "/home/alexlitz/.claude/jobs/89327063/tmp/rebake_scratch")
os.environ["VM1096_GOLDEN_ROOT"] = ROOT
sys.path.insert(0, os.path.join(ROOT, "c4_release"))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("C4_SKIP_DIM_INTEGRITY", "1")
os.environ.setdefault("C4_SKIP_GATE_CHECK", "1")

import torch  # noqa: E402

import proof_tranche1 as t1  # noqa: E402


def main():
    from neural_vm.unified_compiler.full_vm_compiler_dynamic import (
        compile_full_vm_dynamic,
    )
    from neural_vm.vm_step import Token
    with contextlib.redirect_stdout(io.StringIO()):
        model, layout = compile_full_vm_dynamic(disk_cache=False)
    model = model.cpu().eval()
    dp = layout.dim_positions
    STEP = Token.STEP_TOKENS
    P = t1.packed
    cases = [
        ("jmp_byteform", [P("IMM", 1), P("JMP", 26), P("IMM", 99),
                          P("EXIT"), P("IMM", 5), P("EXIT")], 1),
        ("jmp_byteform_ax5", [P("IMM", 5), P("JMP", 26), P("IMM", 99),
                              P("EXIT"), P("IMM", 5), P("EXIT")], 1),
        ("bnz_control", [P("IMM", 3), P("BNZ", 3), P("IMM", 99), P("EXIT"),
                         P("IMM", 5), P("EXIT")], 1),
    ]
    bands = ["OUTPUT_LO", "OUTPUT_HI", "AX_CARRY_LO", "AX_CARRY_HI"]
    scal = ["OP_JMP", "OP_BNZ", "MARK_AX", "HAS_SE", "IS_BYTE", "MARK_PC"]
    only = os.environ.get("JMP_PROBE_CASES")
    for name, bc, st in cases:
        if only and name not in only.split(","):
            continue
        tape, vm, plen = t1._tape(bc, b"")
        row = plen + st * STEP + 5
        print(f"== {name}: row {row} tok={tape[row]} next(oracle AX b0)={tape[row+1]}")
        with torch.no_grad():
            x = model.embed(torch.tensor([list(tape)], dtype=torch.long))
            for bi, block in enumerate(model.blocks):
                v = x[0, row]
                parts = []
                for b in bands:
                    s = dp[b]
                    vec = v[s:s + 16]
                    parts.append(f"{b}={int(vec.argmax())}:{float(vec.max()):.2f}")
                for c in scal:
                    if c in dp:
                        parts.append(f"{c}={float(v[dp[c]]):.2f}")
                ll = getattr(block, "_logical_layer", None)
                w = "w" if getattr(block, "_is_post_op_expansion", False) else " "
                print(f" in#{bi:2d} L{ll}{w} " + " ".join(parts))
                x = block(x, kv_cache=None, x_is_new_only=False)
            logits = model.head(model.ln_f(x)) if hasattr(model, "ln_f") else None
        try:
            from neural_vm.verification.faithful_interpreter import ModelExactForward
            lr = ModelExactForward(model).forward(tape)
            top = torch.topk(torch.as_tensor(lr[row]), 4)
            print(f" final argmax={int(torch.as_tensor(lr[row]).argmax())} "
                  f"top={list(zip(top.indices.tolist(), [round(x,2) for x in top.values.tolist()]))}")
        except Exception as e:  # noqa: BLE001
            print(" final: n/a", e)


if __name__ == "__main__":
    main()


def unit_attr(block_ids=(43,), case=0, topn=12):
    """Per-unit attribution of OUTPUT writes at the JMP AX-marker row for the
    given physical blocks (W_up/W_gate/W_down row extraction only)."""
    from neural_vm.unified_compiler.full_vm_compiler_dynamic import (
        compile_full_vm_dynamic,
    )
    from neural_vm.vm_step import Token
    with contextlib.redirect_stdout(io.StringIO()):
        model, layout = compile_full_vm_dynamic(disk_cache=False)
    model = model.cpu().eval()
    dp = layout.dim_positions
    inv = {v: k for k, v in dp.items()}
    STEP = Token.STEP_TOKENS
    P = t1.packed
    bc = [P("IMM", 1), P("JMP", 26), P("IMM", 99), P("EXIT"), P("IMM", 5), P("EXIT")]
    tape, vm, plen = t1._tape(bc, b"")
    row = plen + 1 * STEP + 5
    with torch.no_grad():
        x = model.embed(torch.tensor([list(tape)], dtype=torch.long))
        for bi, block in enumerate(model.blocks):
            if bi in block_ids:
                xin = x.clone()
                # attention first
                ffn = t1.ffn_of_block(block)
                print(f"== block {bi} L{getattr(block,'_logical_layer',None)} type={type(block).__name__} ffn={type(ffn).__name__}")
                for n, m in block.named_modules():
                    if hasattr(m, "W_up") and hasattr(m, "W_down"):
                        print("   module", n, type(m).__name__, tuple(m.W_up.shape))
            x = block(x, kv_cache=None, x_is_new_only=False)
            if bi in block_ids:
                d = (x - xin)[0, row]
                top = torch.topk(d.abs(), 8)
                print("   delta top dims:", [(inv.get(int(i), int(i)), round(float(d[i]), 3)) for i in top.indices])
                for n, m in block.named_modules():
                    if not (hasattr(m, "W_up") and hasattr(m, "W_down")):
                        continue
                    W_up = m.W_up
                    # residual seen by this module: assume pre-block x (wrappers are FFN-only)
                    xr = xin[0, row]
                    up = W_up @ xr + m.b_up
                    gate = m.W_gate @ xr + m.b_gate
                    h = torch.nn.functional.silu(up) * gate
                    contrib = m.W_down * h.unsqueeze(0)  # (d, H)
                    tgt = [dp["OUTPUT_LO"] + 2, dp["OUTPUT_HI"]]
                    for tdim in tgt:
                        c = contrib[tdim]
                        tt = torch.topk(c.abs(), min(topn, c.numel()))
                        print(f"   {n} -> {inv.get(tdim, tdim)} total={float(c.sum()):.4g}")
                        for u in tt.indices.tolist()[:6]:
                            if abs(float(c[u])) < 1e-6:
                                continue
                            nz = (W_up[u].abs() > 1e-9).nonzero().flatten().tolist()
                            terms = sorted([(inv.get(i, i), float(W_up[u, i]), float(xr[i])) for i in nz], key=lambda z: -abs(z[1] * z[2]))[:10]
                            print(f"     u{u} up={float(up[u]):.4g} b_up={float(m.b_up[u]):.4g} gate={float(gate[u]):.4g} contrib={float(c[u]):.4g}")
                            print(f"        top up terms (dim, w, x): {[(a, round(b,3), round(c_,3)) for a,b,c_ in terms]}")
                            gz = (m.W_gate[u].abs() > 1e-9).nonzero().flatten().tolist()
                            print(f"        gate terms: {[(inv.get(i,i), round(float(m.W_gate[u,i]),3), round(float(xr[i]),3)) for i in gz][:8]} b_gate={float(m.b_gate[u]):.4g}")
