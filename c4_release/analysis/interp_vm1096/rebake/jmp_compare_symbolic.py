"""Rebake defect 5: compare_symbolic_to_lowered_{ffn,attn} on every rule /
head the C4_REBAKE_JMP_AX_PRESERVE flag changes (L6 JMP AX route rules,
L6 head 2 spec), plus a check that the retired L16 jmp_ax_preserve family is
absent from the flag-ON rule bank.  Run with REBAKE_ROOT=<jmp scratch> and
the flag set; writes results/jmp_compare_symbolic_<on|off>.json."""

import contextlib
import io
import json
import os
import sys

ROOT = os.environ.get("REBAKE_ROOT",
                      "/home/alexlitz/.claude/jobs/89327063/tmp/rebake_scratch_jmp")
sys.path.insert(0, os.path.join(ROOT, "c4_release"))
sys.path.insert(0, ROOT)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("C4_SKIP_DIM_INTEGRITY", "1")
os.environ.setdefault("C4_SKIP_GATE_CHECK", "1")
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    from neural_vm.unified_compiler.full_vm_compiler_dynamic import (
        compile_full_vm_dynamic,
    )
    from neural_vm.unified_compiler.ir import (
        CompilerIR, compare_symbolic_to_lowered_attn,
        compare_symbolic_to_lowered_ffn,
    )
    from neural_vm.unified_compiler.ops import l6_ops, l16_ops
    from neural_vm.unified_compiler.primitives import Primitives

    with contextlib.redirect_stdout(io.StringIO()):
        model, layout = compile_full_vm_dynamic(disk_cache=False)
    dp = layout.dim_positions
    flag = os.environ.get("C4_REBAKE_JMP_AX_PRESERVE", "0") != "0"
    out = {"flag_on": flag}

    rules = l6_ops._layer6_jmp_ax_route_rules(100.0)
    ir = CompilerIR()
    ir.layer(0).ffn.rules.extend(rules)
    rep = compare_symbolic_to_lowered_ffn(ir, dp, S=100.0)
    out["l6_jmp_ax_route"] = {"n_rules": len(rules), "ok": rep.ok,
                              "issues": [str(i) for i in rep.issues][:10]}

    BD = Primitives.dim_positions_from_bd  # noqa: F841  (doc pointer)
    attn = model.blocks[8].attn
    HD = attn.W_q.shape[0] // attn.num_heads

    class _BD:
        pass

    bd = _BD()
    for k, v in dp.items():
        if "." not in k and "+" not in k:
            setattr(bd, k, v)
    specs = l6_ops._layer6_attn_head_specs(bd)
    h2 = [s for s in specs if s.head_idx == 2][0]
    arep = compare_symbolic_to_lowered_attn(h2, HD, num_heads=attn.num_heads,
                                            dim=int(model.d_model))
    out["l6_head2"] = {"ok": arep.ok,
                       "issues": [str(i) for i in arep.issues][:10],
                       "q_mark_ax_weight": [float(p.weight) if hasattr(p, "weight") else str(p)
                                            for p in h2.q if getattr(p, "dim", None) == dp["MARK_AX"]]}
    # the baked head-2 Q cell at MARK_AX equals the spec
    base = 2 * HD
    out["l6_head2"]["baked_Wq_slot0"] = {
        k: float(attn.W_q.data[base, dp[k]])
        for k in ("MARK_PC", "MARK_AX", "HAS_SE", "OP_JMP", "CONST")}
    out["l6_head2"]["baked_Wq_slot1_CONST"] = float(attn.W_q.data[base + 1, dp["CONST"]])
    out["l6_head2"]["baked_Wk_slot1_CONST"] = float(attn.W_k.data[base + 1, dp["CONST"]])

    lev = l16_ops._layer16_lev_routing_rules(100.0)
    names = [r.name for r in lev]
    out["l16_lev_routing"] = {
        "n_rules": len(names),
        "unit_total": l16_ops._layer16_lev_routing_unit_total(),
        "n_jmp_ax_preserve": sum(1 for n in names if "jmp_ax_preserve" in n),
    }
    tag = "on" if flag else "off"
    path = os.path.join(HERE, "results", f"jmp_compare_symbolic_{tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
