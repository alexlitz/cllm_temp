"""(a) CAM runtime anatomy — instrument the baked attention CAMs during REAL runs.

For each CAM layer (register / code-fetch / memory on the #923 lean machine, plus
recip-sink on the fp64 log-sink machine) we record, on the STEP_END query row of
every step of a real program run:
  * softmax entropy over positions (designed intent: one-hot, entropy ~ 0)
  * top-1 probability and prob gap to runner-up
  * logit gap (top1 - runner-up, and top1 - sink)
  * probability mass split: intended target / BOS sink / near-miss rows / other

Programs exercise: plain arithmetic (register+fetch CAMs every step), a
store/load round-trip (memory CAM exact match), same-address re-write
(latest-write-wins margin), hamming-1 near-miss addresses, and a never-stored
address (ZFOD, sink-only).
"""
from __future__ import annotations

import json
import math
import os
import sys

import torch

from common import build_lean, build_logsink_fp64, AttnCapture

from c4_min import isa
from c4_min import qwen_full_vm as Q


def entropy(p):
    p = p[p > 1e-12]
    return float(-(p * p.log()).sum().item())


def analyze_run(vm, info, prog, n_steps=40):
    """Run one program with the CAM capture; return per-step CAM stats."""
    names = info["block_names"]
    attn_layers = info["attn_layers"]
    cam_by_layer = {li: names[li] for li in attn_layers}
    cap = AttnCapture(vm)
    code = isa.assemble(prog)

    reg_state = {"PC": 0, "AX": 0, "SP": Q.SP_INIT, "BP": Q.SP_INIT, "STACK0": 0}
    store_log = []
    stack_kv = []
    _POP = {isa.ADD, isa.SUB, isa.MUL, isa.DIV, isa.MOD, isa.AND, isa.OR,
            isa.XOR, isa.SHL, isa.SHR, isa.EQ, isa.NE, isa.LT, isa.GT,
            isa.LE, isa.GE}
    cur_pc = 0
    out = []

    for step in range(n_steps):
        op = code[cur_pc].op if 0 <= cur_pc < len(code) else None
        prev = dict(reg_state)
        load_addr = prev["AX"] & 0xFF if op in (isa.LI, isa.LC) else None
        x = Q._build_stream_and_overlay(vm, code, reg_state, store_log, load_addr)
        S = x.shape[1]
        n_store, n_code = len(store_log), len(code)
        reg0 = 1 + n_store + n_code          # lean build: no logsink rows
        cap.records.clear()

        # forward with capture (all layers; capture keyed by has_attn count)
        import c4_min._e2e_inline_bake_916 as E
        import torch.nn.functional as F
        B, S_, H = x.shape
        q_pos = torch.arange(S_).unsqueeze(0).expand(B, S_)
        h = x
        for li, layer in enumerate(vm.layers):
            xn = vm._rmsnorm(h, layer.ln1)
            if layer.has_attn:
                cap.layer_idx = li
                h = h + vm._attn(layer, xn, q_pos)
            xn2 = vm._rmsnorm(h, layer.ln2)
            xn2f = xn2.reshape(B * S_, H)
            g = E._spmm(layer.gate_csr, xn2f)
            u = E._spmm(layer.up_csr, xn2f)
            act = F.silu(g) * u
            d = E._spmm(layer.down_csr, act).reshape(B, S_, H)
            h = h + d
        h_last = vm._rmsnorm(h, vm.final_norm)[0, -1]

        # record stats per CAM layer
        step_stats = {"op": isa.NAMES.get(op, op), "pc": cur_pc, "cams": {}}
        for rec in cap.records:
            nm = cam_by_layer.get(rec["layer"])
            if nm is None:
                continue
            scores = rec["scores"]            # [nh, S] (-inf masked)
            attn = rec["attn"]                # [nh, S]
            nh = scores.shape[0]
            heads = {}
            for h_i in range(nh):
                p = attn[h_i]
                s = scores[h_i]
                s_fin = s[~torch.isinf(s)]
                order = torch.argsort(p, descending=True)
                top1 = int(order[0].item())
                p1 = float(p[top1].item())
                p2 = float(p[order[1]].item()) if len(order) > 1 else 0.0
                # sink = position 0 (BOS)
                ent = entropy(p)
                heads[h_i] = {"top1_pos": top1, "p1": p1, "p2": p2,
                              "gap_p": p1 - p2, "ent": ent,
                              "sink_p": float(p[0].item()),
                              "logit_top1": float(s_fin.max().item()) if len(s_fin) else None}
            step_stats["cams"][nm] = heads

        out.append(step_stats)

        # driver step update (mirror E.run_program semantics)
        from c4_min.nibble_pure_forward_complete import _decode_reg_from_nibbles
        L = vm.QL.L
        pc = int(round(float(h_last[L.PC_VAL])))
        ax = _decode_reg_from_nibbles(h_last, L, L.AX) & 0xFF
        sp = int(round(float(h_last[L.SP_VAL])))
        bp = int(round(float(h_last[L.BP_VAL])))
        halted = float(h_last[L.HALTED]) > 0.5
        if op == isa.PSH:
            stack_kv.append((sp & 0xFF, prev["AX"] & 0xFF))
        elif op in _POP and stack_kv:
            stack_kv.pop()
        # SI/SC: maintain the store log like qwen_full_vm.run_program does, so the
        # memory CAM has real frames (latest-write-wins compaction).
        if op in (isa.SI, isa.SC):
            store_addr = stack_kv[-1][1] if stack_kv else 0
            if stack_kv:
                stack_kv.pop()
            store_log = [s_ for s_ in store_log if (s_["addr"] & 0xFF) != store_addr]
            store_log.append({"addr": store_addr, "val": prev["AX"] & 0xFF})
        reg_state = {"PC": pc, "AX": ax, "SP": sp, "BP": bp,
                     "STACK0": stack_kv[-1][1] if stack_kv else 0}
        cur_pc = pc
        if halted or cur_pc < 0 or cur_pc >= len(code):
            break
    cap.close()
    return out


def summarize(runs):
    """Aggregate per-CAM per-head stats over all steps of all runs."""
    agg = {}
    for run in runs:
        for st in run:
            for nm, heads in st["cams"].items():
                for h_i, d in heads.items():
                    key = f"{nm}/h{h_i}"
                    a = agg.setdefault(key, {"ents": [], "p1": [], "gap_p": [],
                                             "sink_p": [], "logit_top1": []})
                    a["ents"].append(d["ent"])
                    a["p1"].append(d["p1"])
                    a["gap_p"].append(d["gap_p"])
                    a["sink_p"].append(d["sink_p"])
                    if d["logit_top1"] is not None:
                        a["logit_top1"].append(d["logit_top1"])
    summary = {}
    for key, a in agg.items():
        n = len(a["ents"])
        summary[key] = {
            "n_obs": n,
            "entropy_mean": sum(a["ents"]) / n,
            "entropy_p10": sorted(a["ents"])[n // 10],
            "entropy_max": max(a["ents"]),
            "p1_min": min(a["p1"]),
            "p1_mean": sum(a["p1"]) / n,
            "gap_p_min": min(a["gap_p"]),
            "gap_p_mean": sum(a["gap_p"]) / n,
            "sink_p_max": max(a["sink_p"]),
            "logit_top1_min": min(a["logit_top1"]) if a["logit_top1"] else None,
        }
    return summary


def main():
    vm, info = build_lean()
    print("lean build:", info["n_layers"], "layers; attn:", info["attn_layers"],
          [info["block_names"][i] for i in info["attn_layers"]])

    progs = {
        "arith": [("IMM", 3), ("PSH", 0), ("IMM", 4), ("ADD", 0), ("HALT", 0)],
        "store_load": [("IMM", 77), ("PSH", 0), ("IMM", 5), ("SI", 0),
                       ("IMM", 5), ("LI", 0), ("HALT", 0)],
        # same-address RE-WRITE: store 9@3 then 42@3 (latest-wins), then load
        "rewrite": [("IMM", 3), ("PSH", 0), ("IMM", 9), ("SI", 0),
                    ("IMM", 3), ("PSH", 0), ("IMM", 42), ("SI", 0),
                    ("IMM", 3), ("LI", 0), ("HALT", 0)],
        # hamming-1 near-miss: stores at 5 (0b101) and 7 (0b111); load 5
        "nearmiss": [("IMM", 5), ("PSH", 0), ("IMM", 11), ("SI", 0),
                     ("IMM", 7), ("PSH", 0), ("IMM", 22), ("SI", 0),
                     ("IMM", 5), ("LI", 0), ("HALT", 0)],
        # ZFOD: load an address never stored
        "zfod": [("IMM", 200), ("LI", 0), ("HALT", 0)],
    }
    runs = {}
    for nm, p in progs.items():
        try:
            runs[nm] = analyze_run(vm, info, p)
            print(f"  {nm}: {len(runs[nm])} steps captured")
        except Exception as e:
            print(f"  {nm}: ERROR {e!r}")

    summary = summarize(runs.values())
    print("\n=== CAM anatomy (query-row softmax) ===")
    for key, s in sorted(summary.items()):
        print(f"{key:>24}  n={s['n_obs']:>3}  H={s['entropy_mean']:.3e} "
              f"(max {s['entropy_max']:.2e})  p1[min]={s['p1_min']:.6f} "
              f"gap_p[min]={s['gap_p_min']:.2e}  sink_p[max]={s['sink_p_max']:.2e} "
              f"logit_top1[min]={s['logit_top1_min']}")

    json.dump({"summary": summary,
               "per_run": {k: [{kk: (vv if kk != 'cams' else
                                     {c: {str(h): d for h, d in hd.items()}
                                      for c, hd in vv.items()})
                                for kk, vv in st.items()} for st in v]
                           for k, v in runs.items()}},
              open("/dev/shm/fits05b_cam_anatomy.json", "w"), indent=1)
    print("\nwrote /dev/shm/fits05b_cam_anatomy.json")


if __name__ == "__main__":
    main()
