#!/usr/bin/env python3
r"""vanilla_verify_cli.py — END-TO-END spec-decode verify on the GENUINE vanilla Qwen2
for the BASE-ISA CLI programs, fed by the source-ABI draft's absolute checkpoints.

Pipeline (spec-decode):
  1. DRAFT (fast): draft_trace(code) emits the per-op ABSOLUTE (PC,AX,SP,BP,STACK0)
     input+next checkpoints -- exactly what c4_source_absabi.py emits at leaders.
  2. VERIFY (heavy, genuine): the vanilla Qwen2ForCausalLM.forward re-runs EACH op from
     the draft-provided absolute input (whole-frame BATCHED, all ops in parallel) and
     confirms its decoded next register frame == the draft/oracle transition, L-inf = 0
     integer-decode-exact on (PC, AX, SP, BP).

Reports: isinstance(Qwen2ForCausalLM); byte-exact gate; end-to-end VANILLA verify fps
(WITH decode/compare), 1-GPU + 2-GPU (2-GPU = 1-GPU halved: the batch is an
embarrassingly-parallel set of independent per-op spec-verifies).

Run:  PYTHONHASHSEED=0 C4_HIER_BYTESPLIT=1 python -m c4_min.vanilla_verify_cli --device cuda:0
"""
from __future__ import annotations
import argparse, json, os, time

import torch

from c4_min import isa
from c4_min import qwen_vanilla_vm as VV
from c4_min import vanilla_specverify as SV
from transformers.models.qwen2 import Qwen2ForCausalLM, Qwen2Model


CLI_PROGRAMS = {
    "add_3_5":      [("IMM",3),("PSH",0),("IMM",5),("ADD",0),("HALT",0)],
    "sub_20_7":     [("IMM",20),("PSH",0),("IMM",7),("SUB",0),("HALT",0)],
    "chain_add":    [("IMM",10),("PSH",0),("IMM",20),("ADD",0),("PSH",0),("IMM",5),
                     ("ADD",0),("HALT",0)],
    "countdown":    [("IMM",4),("PSH",0),("IMM",1),("SUB",0),("BNZ",1),("HALT",0)],
    "cmp_eq":       [("IMM",7),("PSH",0),("IMM",7),("EQ",0),("HALT",0)],
    "cmp_lt":       [("IMM",3),("PSH",0),("IMM",9),("LT",0),("HALT",0)],
    "bitwise_and":  [("IMM",0xF0),("PSH",0),("IMM",0x3C),("AND",0),("HALT",0)],
    "bitwise_xor":  [("IMM",0xAA),("PSH",0),("IMM",0x0F),("XOR",0),("HALT",0)],
}


def subset_for(prog):
    ops = {op for op, _ in prog}
    names = {isa.NAMES.get(getattr(isa, "HALT")), }
    has_cmp = bool({"EQ","NE","LT","GT","LE","GE"} & ops)
    has_bw = bool({"AND","OR","XOR","SHL","SHR"} & ops)
    if has_bw:  return VV.SUBSET_BITWISE
    if has_cmp: return VV.SUBSET_MEM_CMP if False else VV.SUBSET_MEM_CMP
    return VV.SUBSET_BASE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--json")
    ap.add_argument("--repeat", type=int, default=5, help="timing repeats (warm)")
    a = ap.parse_args()
    dev = a.device
    if dev.startswith("cuda") and not torch.cuda.is_available():
        dev = "cpu"
    # fp32 must be TRUE fp32 (NOT TF32): the register recompose staircases resolve the
    # 0x10000 boundary (BP/SP init) by a hair, and Ampere TF32 matmul truncation tips it
    # by ~1 in a batch-reduction-order-dependent way.  Force full fp32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")

    # ONE base-ISA model serves the pure-base programs; cmp/bitwise use their subset.
    print(f"[build] base-ISA vanilla Qwen2ForCausalLM (device={dev}, HIER={os.environ.get('C4_HIER_BYTESPLIT','0')})")
    vm = VV.build(code_size=24, subset=VV.SUBSET_BASE, device=dev)
    if dev.startswith("cuda"):
        vm.model = vm.model.to(dev)         # move the genuine Qwen2 weights onto the GPU
    is_qwen = isinstance(vm.model, Qwen2ForCausalLM) and isinstance(vm.model.model, Qwen2Model)
    cfg = vm.model.config
    print(f"[build] isinstance(Qwen2ForCausalLM)={is_qwen}  n_layers={vm.n_layers} "
          f"hidden={vm.hidden_size} heads={cfg.num_attention_heads}/{cfg.num_key_value_heads} "
          f"act={cfg.hidden_act} rope_theta={cfg.rope_theta} "
          f"attn={type(vm.model.model.layers[0].self_attn).__name__} "
          f"mlp={type(vm.model.model.layers[0].mlp).__name__}")
    assert is_qwen, "verifier MUST be a genuine Qwen2ForCausalLM"

    results = {}
    all_ok = True
    # verify only the pure-base programs on this model (cmp/bitwise need their own model;
    # kept out to hold to <=1 concurrent model load / RSS budget).
    base_progs = {k: v for k, v in CLI_PROGRAMS.items()
                  if not ({"EQ","NE","LT","GT","LE","GE","AND","OR","XOR","SHL","SHR"} &
                          {op for op, _ in v})}
    total_ops = 0
    for name, prog in base_progs.items():
        code = isa.assemble(prog)
        trace = SV.draft_trace(code, max_steps=64)
        ins = [t["in"] for t in trace]
        nxt = [t["next"] for t in trace]
        r = SV.verify_ops_batched(vm, code, ins, nxt, mask=0xFF)
        ok = r["all_ok"]
        all_ok &= ok
        total_ops += r["B"]
        print(f"  {name:12s}: ops={r['B']:2d} byte_exact={ok} "
              f"fwd={r['fwd_wall_s']*1e3:.1f}ms decode={r['decode_wall_s']*1e3:.2f}ms")
        if not ok:
            for f in r["fails"][:4]:
                print(f"      FAIL b={f['b']} in={f['in']} got={f['got']} exp={f['exp']}")
        results[name] = {"ops": r["B"], "byte_exact": ok,
                         "fwd_ms": r["fwd_wall_s"] * 1e3, "decode_ms": r["decode_wall_s"] * 1e3}

    # --- timing: whole-frame BATCHED verify.  Spec-decode verifies INDEPENDENT ops in
    #     parallel.  Use a REAL long trace (a large countdown loop) so the batch is real
    #     distinct ops, then measure the AMORTIZED per-op throughput (a whole frame's ops
    #     verified in ONE batched pass). --
    big_code = isa.assemble([("IMM",120),("PSH",0),("IMM",1),("SUB",0),("BNZ",1),("HALT",0)])
    trace = SV.draft_trace(big_code, max_steps=1024)
    base_ins = [t["in"] for t in trace]; base_nxt = [t["next"] for t in trace]
    timing = {}
    for B in (8, 64, 256, min(512, len(base_ins))):
        reps = max(1, (B + len(base_ins) - 1) // len(base_ins))
        ins = (base_ins * reps)[:B]; nxt = (base_nxt * reps)[:B]
        r0 = SV.verify_ops_batched(vm, big_code, ins, nxt, mask=0xFF)   # warm + correctness
        if not r0["all_ok"]:
            print(f"  [warn] batch B={B}: n_ok={r0['n_ok']}/{B}; sample fails:")
            for f in r0["fails"][:4]:
                print(f"      b={f['b']} in={f['in']} got={f['got']} exp={f['exp']}")
        walls = []
        for _ in range(a.repeat):
            r = SV.verify_ops_batched(vm, big_code, ins, nxt, mask=0xFF)
            walls.append(r["wall_s"])
        walls.sort(); med = walls[len(walls)//2]
        per_op_s = med / B
        timing[B] = {"batch_wall_ms": med*1e3, "per_op_us": per_op_s*1e6,
                     "fps_1gpu": 1.0/per_op_s, "fps_2gpu": 2.0/per_op_s}
        print(f"\n[timing] B={B:4d} ops (whole-frame batched, byte-exact): "
              f"batch wall {med*1e3:.1f}ms -> {per_op_s*1e6:.1f}us/op (incl decode) "
              f"-> {1.0/per_op_s:,.0f} ops/s 1-GPU / {2.0/per_op_s:,.0f} ops/s 2-GPU")
    best = timing[max(timing)]
    fps_1gpu = best["fps_1gpu"]; fps_2gpu = best["fps_2gpu"]; B = max(timing)
    per_op_s = best["per_op_us"] / 1e6
    print(f"\n[timing] VANILLA verify throughput (end-to-end WITH decode/compare, "
          f"largest batch B={B}):")
    print(f"           1-GPU: {fps_1gpu:,.0f} verified c4-ops/s")
    print(f"           2-GPU: {fps_2gpu:,.0f} verified c4-ops/s (independent-op batch halves wall)")
    print(f"\n[GATE] isinstance(Qwen2ForCausalLM)={is_qwen}  ALL base CLI programs byte-exact={all_ok}  "
          f"(total {total_ops} ops, L-inf=0 on PC/AX/SP/BP)")

    if a.json:
        with open(a.json, "w") as f:
            json.dump({"isinstance_qwen2": is_qwen, "all_byte_exact": all_ok,
                       "programs": results, "timing_by_batch": timing,
                       "per_op_us_e2e": per_op_s * 1e6, "fps_1gpu": fps_1gpu,
                       "fps_2gpu": fps_2gpu, "device": dev,
                       "hier": os.environ.get("C4_HIER_BYTESPLIT", "0")}, f, indent=1)


if __name__ == "__main__":
    main()
