"""Rebake defect 6 (JSR RA) probe: the return-address band at the JSR step.

Builds the VM from $REBAKE_ROOT (env flags select fixes), teacher-forces
the oracle tape for a JSR-at-step-0 program and a JSR-at-step-k (k>0)
program, and decodes per block the one-hot bands at the JSR step's
AX-marker row (EMBED_LO/HI = the L4-relayed "current PC", LOOKAHEAD_PC_LO/HI
= current PC + 8, which L15 head 15 (savedra) copies into PC at the LEV
step), plus the LEV step's emitted PC byte 0 vs the oracle.
"""

import contextlib
import io
import json
import os
import sys

ROOT = os.environ.get("REBAKE_ROOT",
                      "/home/alexlitz/.claude/jobs/89327063/tmp/rebake_scratch_jsr")
os.environ["VM1096_GOLDEN_ROOT"] = ROOT
sys.path.insert(0, os.path.join(ROOT, "c4_release"))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
for k, v in (("CUDA_VISIBLE_DEVICES", ""), ("OMP_NUM_THREADS", "2"),
             ("C4_SKIP_DIM_INTEGRITY", "1"), ("C4_SKIP_GATE_CHECK", "1")):
    os.environ.setdefault(k, v)

import torch  # noqa: E402

import proof_tranche1 as t1  # noqa: E402

P = t1.packed
PROGS = {
    # JSR at step 0 (the defect witness: RA must be idx 1 = pc 10)
    "jsr_ent_lev_simple": [P("JSR", 2), P("EXIT"), P("ENT", 0), P("LEV"),
                           P("NOP"), P("EXIT")],
    # JSR at step 1 (control: RA = idx 2 = pc 18)
    "imm_jsr_ent_lev": [P("IMM", 5), P("JSR", 3), P("EXIT"), P("ENT", 0),
                        P("LEV"), P("NOP"), P("EXIT")],
    # JSR at step 0 with a far target (RA must still be pc 10)
    "jsr_far_ent_lev": [P("JSR", 5), P("EXIT"), P("NOP"), P("NOP"), P("NOP"),
                        P("ENT", 0), P("LEV"), P("NOP"), P("EXIT")],
}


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
    out = {"flags": {k: v for k, v in os.environ.items()
                     if k.startswith("C4_REBAKE")}, "programs": {}}

    def dec(x, band, n=16):
        if band not in dp:
            return None
        b = int(dp[band])
        seg = x[b:b + n]
        return (int(seg.argmax()), round(float(seg.max()), 3))

    for name, code in PROGS.items():
        tape, vm, plen = t1._tape(code)
        ops = []
        from neural_vm.speculative import DraftVM
        d = DraftVM(list(code))
        while not d.halted and len(ops) < 40:
            ops.append(code[d.idx] & 0xFF if d.idx < len(code) else None)
            if not d.step():
                break
        jsr_step = ops.index(t1.opval("JSR"))
        lev_step = ops.index(t1.opval("LEV"))
        ax_row = plen + jsr_step * STEP + 5
        pc_row = plen + jsr_step * STEP + 0
        ids = torch.tensor([list(tape)], dtype=torch.long)
        rec = []
        with torch.no_grad():
            x = model.embed(ids)
            for bi, blk in enumerate(model.blocks):
                x = blk(x, kv_cache=None, x_is_new_only=False)
                r = x[0, ax_row]
                rp = x[0, pc_row]
                rec.append({
                    "block": bi, "L": getattr(blk, "_logical_layer", None),
                    "ax_EMBED": (dec(r, "EMBED_LO"), dec(r, "EMBED_HI")),
                    "ax_LOOKAHEAD_PC": (dec(r, "LOOKAHEAD_PC_LO"),
                                        dec(r, "LOOKAHEAD_PC_HI")),
                    "pc_EMBED": (dec(rp, "EMBED_LO"), dec(rp, "EMBED_HI")),
                })
            logits = model.head(x) if hasattr(model, "head") else None
        # LEV step PC byte0 prediction: position of PC byte0 token minus 1
        lev_pc0 = plen + lev_step * STEP + 1
        real = int(logits[0, lev_pc0 - 1].argmax()) if logits is not None else None
        # find first block where LOOKAHEAD_PC becomes nonzero
        la = [r for r in rec if r["ax_LOOKAHEAD_PC"][0] and r["ax_LOOKAHEAD_PC"][0][1] > 0.3]
        out["programs"][name] = {
            "jsr_step": jsr_step, "lev_step": lev_step,
            "oracle_lev_pc_byte0": tape[lev_pc0],
            "real_lev_pc_byte0": real,
            "jsr_step_emitted_pc_byte0": tape[plen + jsr_step * STEP + 1],
            "first_lookahead_block": la[0] if la else None,
            "last_block": rec[-1],
            "l4_blocks": [r for r in rec if r["L"] in (3, 4, 5)],
        }
        print(name, json.dumps(out["programs"][name]["first_lookahead_block"]),
              "lev pc0 real", real, "oracle", tape[lev_pc0], flush=True)
    path = os.environ.get("JSR_PROBE_OUT")
    if path:
        with open(path, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
