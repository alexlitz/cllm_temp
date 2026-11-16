"""IMM-B rebake probe: per-block residual readout at the AX byte-1 predictor
rows of a carried-AX tape (which bands hold the full byte-1 value, and where).

  REBAKE_ROOT=<scratch> [C4_REBAKE_IMMB_OB1_CARRY=1] python immb_probe.py [mode]

mode "dims"   : list the layout bands of interest
mode "trace"  : per-block OUTPUT_LO/HI (+ OB1 bands if present) argmax at the
                byte-1 predictor rows of every step of [IMM v; NOP; NOP; EXIT]
mode "margins": the AX_CARRY band-pass kill quantities (sum AX_CARRY,
                AX_CARRY_HI+2, ADDR_B1_HI+8, AX_CARRY_OVERFLOW) at every AX
                byte-1 predictor row over a widened-value battery
"""

import contextlib
import io
import json
import os
import sys

ROOT = os.environ.get("REBAKE_ROOT",
                      "/home/alexlitz/.claude/jobs/89327063/tmp/rebake_scratch_immb")
os.environ["VM1096_GOLDEN_ROOT"] = ROOT
sys.path.insert(0, os.path.join(ROOT, "c4_release"))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch  # noqa: E402

import proof_tranche1 as t1  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "trace"


def build():
    from neural_vm.unified_compiler.full_vm_compiler_dynamic import (
        compile_full_vm_dynamic,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        model, layout = compile_full_vm_dynamic(disk_cache=False)
    return model.eval(), layout


def residuals(model, tape):
    outs = []
    with torch.no_grad():
        ids = torch.tensor([list(tape)], dtype=torch.long)
        x = model.embed(ids)
        outs.append(x[0].clone())
        for block in model.blocks:
            x = block(x, kv_cache=None, x_is_new_only=False)
            outs.append(x[0].clone())
    return outs


def main():
    model, layout = build()
    dp = layout.dim_positions
    if MODE == "dims":
        keys = sorted(k for k in dp if any(s in k for s in (
            "EMBED", "BYTE", "OUTPUT", "CARRY", "PREV", "DUMP", "OB1")))
        print(json.dumps({k: dp[k] for k in keys}))
        return
    from neural_vm.vm_step import Token
    STEP = Token.STEP_TOKENS
    if MODE == "blocks":
        for i, b in enumerate(model.blocks):
            print(i, getattr(b, "_logical_layer", None),
                  bool(getattr(b, "_is_post_op_expansion", False)),
                  type(getattr(b, "attn", None)).__name__,
                  getattr(getattr(b, "attn", None), "num_heads", None))
        for band in ("H1_PREV_STEP", "H3_PREV_STEP", "OB1_LO_PREV_STEP"):
            if band not in dp:
                continue
            for i, b in enumerate(model.blocks):
                a = getattr(b, "attn", None)
                if a is None:
                    continue
                Wo = a.W_o.data[dp[band]:dp[band] + 7]
                if Wo.abs().sum() > 0:
                    HD = a.W_q.shape[0] // a.num_heads
                    cols = (Wo.abs().sum(0) > 0).nonzero().flatten().tolist()
                    print(band, "written by block", i, "head(s)",
                          sorted({c // HD for c in cols}), "HD", HD)
        return
    if MODE == "rows":
        # row-signature dims at every slice offset of one step (block input
        # IMMB_BLK), + the free attention heads per block
        bi = int(os.environ.get("IMMB_BLK", "20"))
        P = t1.packed
        tape, vm, plen = t1._tape([P("IMM", 0x270F), P("NOP"), P("NOP"),
                                   P("EXIT")])
        res = residuals(model, tape)
        names = os.environ.get(
            "IMMB_DIMS", "ADDR_B0_LO,ADDR_B1_HI,BYTE_INDEX_0,BYTE_INDEX_1,"
            "IS_BYTE,MARK_AX,SE_REG_AX_PRESENT,CLEAN_EMBED_LO,CLEAN_EMBED_HI,"
            "H1,H2,H3").split(",")
        for off in range(0, STEP):
            row = plen + 1 * STEP + off
            parts = []
            for nm in names:
                if nm not in dp:
                    continue
                w = 16 if nm in ("ADDR_B0_LO", "ADDR_B1_HI", "CLEAN_EMBED_LO",
                                 "CLEAN_EMBED_HI") else (7 if nm in ("H1", "H2", "H3") else 1)
                seg = res[bi][row][dp[nm]:dp[nm] + w]
                if w == 1:
                    parts.append(f"{nm}={float(seg[0]):.2f}")
                else:
                    nz = [(j, round(float(seg[j]), 2)) for j in range(w)
                          if abs(float(seg[j])) > 0.05]
                    parts.append(f"{nm}={nz}")
            print(f"off {off:2d} tok {tape[row]:3d} :: " + " ".join(parts))
        for i, b in enumerate(model.blocks):
            a = b.attn
            HD = a.W_q.shape[0] // a.num_heads
            used = [h for h in range(a.num_heads)
                    if a.W_q.data[h * HD:(h + 1) * HD].abs().sum() > 0
                    or a.W_o.data[:, h * HD:(h + 1) * HD].abs().sum() > 0]
            print(f"block {i} heads used {used} of {a.num_heads}")
        return
    if MODE == "l13":
        # full OUTPUT_LO/HI vectors at the producing step's byte-1 predictor
        # row, at every block input, for IMM and ALU producers
        P = t1.packed
        progs = {
            "imm_0x270F": [P("IMM", 0x270F), P("NOP"), P("EXIT")],
            "add_0x1234p1": [P("IMM", 0x1234), P("PSH"), P("IMM", 1),
                             P("ADD"), P("NOP"), P("EXIT")],
            "sub_0m1": [P("IMM", 0), P("PSH"), P("IMM", 1), P("SUB"),
                        P("NOP"), P("EXIT")],
            "mul_ff_ff": [P("IMM", 0xFF), P("PSH"), P("IMM", 0xFF),
                          P("MUL"), P("NOP"), P("EXIT")],
            "shl_ff_4": [P("IMM", 0xFF), P("PSH"), P("IMM", 4), P("SHL"),
                         P("NOP"), P("EXIT")],
            "div_ffff_3": [P("IMM", 0xFFFF), P("PSH"), P("IMM", 3),
                           P("DIV"), P("NOP"), P("EXIT")],
        }
        blks = [int(b) for b in os.environ.get(
            "IMMB_BLKS", "16,18,20,22,24,26,30,34,40,50,60").split(",")]
        for nm, bc in progs.items():
            tape, vm, plen = t1._tape(bc)
            res = residuals(model, tape)
            n_steps = (len(tape) - plen) // STEP
            prod = n_steps - 3  # producing step = the op before NOP/EXIT
            row = plen + prod * STEP + 7 - 1
            print(f"=== {nm} producing step {prod} exp byte1 {tape[row+1]:#x}")
            for bi in blks:
                lo = res[bi][row][dp["OUTPUT_LO"]:dp["OUTPUT_LO"] + 16]
                hi = res[bi][row][dp["OUTPUT_HI"]:dp["OUTPUT_HI"] + 16]
                print(f"  blk {bi:2d} LO " + " ".join(f"{float(v):6.2f}" for v in lo))
                print(f"         HI " + " ".join(f"{float(v):6.2f}" for v in hi))
        return
    bands = [b for b in ("OUTPUT_LO", "OUTPUT_HI", "CLEAN_EMBED_LO", "CLEAN_EMBED_HI", "OB1_LO_PREV_STEP",
                         "OB1_HI_PREV_STEP", "AX_CARRY_LO", "AX_CARRY_HI")
             if b in dp]
    vals = [int(v, 0) for v in os.environ.get(
        "IMMB_VALS", "0x270F,0x1234,0xFF,0x7,0xFFFF").split(",")]
    progs = [[t1.packed("IMM", v), t1.packed("NOP"), t1.packed("NOP"),
              t1.packed("EXIT")] for v in vals]
    if os.environ.get("IMMB_PROG") == "add1234":
        P = t1.packed
        progs = [[P("IMM", 0x1234), P("PSH"), P("IMM", 1), P("ADD"),
                  P("NOP"), P("NOP"), P("EXIT")]]
        vals = [0x1235]
    for v, bc in zip(vals, progs):
        tape, vm, plen = t1._tape(bc)
        res = residuals(model, tape)
        logits = model.head(res[-1]) if hasattr(model, "head") else None
        n_steps = (len(tape) - plen) // STEP
        print(f"=== v={v:#x} steps={n_steps}")
        for s in range(n_steps):
            row = plen + s * STEP + 7 - 1  # predicts AX byte 1
            exp = tape[row + 1]
            line = f" step {s} exp {exp}"
            if MODE == "trace":
                for bi in sorted(set([0, 10, 16, 20, 30, 40, 45, 50, 55,
                                      len(res) - 1])):
                    r = res[bi][row]
                    parts = []
                    for b in bands:
                        seg = r[dp[b]:dp[b] + 16]
                        parts.append(f"{b}={int(seg.argmax())}:{float(seg.max()):.2f}")
                    print(f"  step {s} blk {bi:2d} " + " ".join(parts))
            if logits is not None:
                line += f" emitted {int(logits[row].argmax())}"
            if MODE == "attr" and logits is not None:
                inv = sorted(((p, k) for k, p in dp.items() if ".*." not in k))
                def name(d):
                    best = None
                    for p, k in inv:
                        if p <= d:
                            best = (k, d - p)
                    return f"{best[0]}+{best[1]}" if best else str(d)
                W = model.head.weight.data
                x = res[-1][row]
                em = int(logits[row].argmax())
                for tok in sorted(set([exp, em])):
                    c = W[tok] * x
                    top = c.abs().argsort(descending=True)[:8]
                    print(f"   tok {tok} logit {float(logits[row][tok]):.1f} :: " + ", ".join(
                        f"{name(int(d))}={float(c[d]):.1f}" for d in top))
            print(line)


if __name__ == "__main__":
    main()
