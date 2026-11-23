#!/usr/bin/env python3
r"""_agent_d3200_doom_spotgate — register spot-gate of the d3200 fused FFN megakernel
on REAL Doom step states (checklist D2).

What is fed: operand states sampled from the real id-Doom bytecode executing on the
translated-ABI replica oracle (c4_min/doom_minparam: 4-byte slots, the same oracle the
shipped fp64/fp32 Doom runs are gated against) -- for each sampled step the REAL
(op, imm, AX, SP, BP, STACK0=mem[SP]).

What is NOT real: the PC.  The d3200 megakernel's band carries the program as
CODE_OP/CODE_IMM dims for a 24-instruction window, so the sampled instruction is
RELOCATED to code slot 0 (pc=0).  PC outputs are therefore checked only as
"fall-through == 1" / "taken == imm", never against Doom's real pc.

Two gates per sampled step:
  (K) kernel gate   : fused megakernel decoded integers == dense-compact reference
                      decoded integers (the Sep decode-exact gate, on real operands).
  (O) oracle gate   : megakernel decoded AX/SP/BP == the 32-bit replica oracle's next
                      state, for ops whose result does not depend on a memory read the
                      FFN band does not carry (LI/LC/LEV excluded; syscalls excluded).

    CUDA_VISIBLE_DEVICES=1 python -m c4_min._agent_d3200_doom_spotgate --steps 60000
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys
import time

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "doom_minparam"))

MASK = 0xFFFFFFFF
NAMES = {0: "LEA", 1: "IMM", 2: "JMP", 3: "JSR", 4: "BZ", 5: "BNZ", 6: "ENT", 7: "ADJ",
         8: "LEV", 9: "LI", 10: "LC", 11: "SI", 12: "SC", 13: "PSH", 14: "OR", 15: "XOR",
         16: "AND", 17: "EQ", 18: "NE", 19: "LT", 20: "GT", 21: "LE", 22: "GE",
         23: "SHL", 24: "SHR", 25: "ADD", 26: "SUB", 27: "MUL", 28: "DIV", 29: "MOD"}
MEM_READ_OPS = {8, 9, 10}          # LEV / LI / LC: result needs a memory read


def sample_real_doom(pkl, steps, per_op, stack_top):
    """Run the replica oracle `steps` steps; keep up to `per_op` states per opcode,
    spread over the run (reservoir-free: every k-th occurrence)."""
    from translate import translate_doom
    import m3_translate_check as M3
    d = pickle.load(open(pkl, "rb"))
    tcode, _src = translate_doom(d["code"], d["argc_at"])
    m3 = M3.MachineABIReplica(tcode, bytes(d["data"]), stack_top=stack_top)
    min_sp = stack_top
    seen = collections.Counter()
    keep = collections.defaultdict(list)
    hist = collections.Counter()
    for _ in range(steps):
        if m3.halted:
            break
        op, imm = tcode[m3.pc]
        pre = dict(op=op, imm=imm, pc=m3.pc, ax=m3.ax, sp=m3.sp, bp=m3.bp,
                   stack0=m3.rw(m3.sp) & MASK)
        m3.step(None)
        min_sp = min(min_sp, m3.sp)
        hist[op] += 1
        if op not in NAMES:
            continue
        seen[op] += 1
        # geometric thinning: keep occurrences 1,2,4,8,... plus fill until per_op
        n = seen[op]
        if len(keep[op]) < per_op and (n & (n - 1) == 0 or n % 37 == 0):
            pre.update(n_ax=m3.ax, n_sp=m3.sp, n_bp=m3.bp, n_pc=m3.pc)
            keep[op].append(pre)
    return keep, hist, len(tcode), min_sp


def run(device, pkl, steps, per_op, json_out, stack_top):
    import c4_min.qwen_vanilla_vm as VV
    from c4_min._agent_sparsevm_bagoftricks import PackedVM
    from c4_min._agent_sparsevm_semantic import (
        _dense_layer_mats, _op_band_full, _compact, _decode_live_idx,
        _byte_exact_min_layers, _fwd)
    import c4_min._agent_sparsevm_emit as EMIT
    from c4_min._agent_decode_exact_gate import _decode_regs_from_outnib, _build_slot_map

    t0 = time.time()
    keep, hist, ncode, min_sp = sample_real_doom(pkl, steps, per_op, stack_top)
    print(f"[oracle] stack_top=0x{stack_top:X} min SP seen=0x{min_sp:X}")
    n_samples = sum(len(v) for v in keep.values())
    print(f"[oracle] {steps} real Doom steps on the translated-ABI replica "
          f"({ncode} code words), {n_samples} sampled states over {len(keep)} opcodes "
          f"({time.time() - t0:.1f}s)")

    VL = VV.VanillaLayout(24, VV.SUBSET_FULL)
    pvm = PackedVM(VV.SUBSET_FULL, 24, device)
    mats = _dense_layer_mats(pvm, device)
    dec = _decode_live_idx(VL, pvm)
    slot_map = _build_slot_map(VL, pvm)
    W = VL.REG_WIDTH
    live_nibs = collections.Counter(r for r, _ in slot_map)
    reg_names = ["PC", "AX", "SP", "BP", "STACK0"]
    live_out = {reg_names[r]: live_nibs[r] for r in range(5)}
    # input representability: which INPUT nibble dims of each register are live
    f2l = pvm.full2live
    L = VL.L
    live_in = {}
    for nm, base in (("STACK0", L.STACK0), ("AX", L.AX), ("SP", L.SP), ("BP", L.BP),
                     ("PC", L.PC)):
        live_in[nm] = [j for j in range(W) if int(f2l[base + j]) >= 0]
    print(f"[model] d={pvm.hidden} L={pvm.n_layers} NLIVE={pvm.NLIVE} W={W} nibbles; "
          f"live OUT nibbles per reg {live_out}; live IN nibbles {live_in}")

    def representable(val, nm):
        return all(((val >> (4 * j)) & 0xF) == 0 for j in range(8) if j not in live_in[nm])

    rows = []
    stats = collections.defaultdict(lambda: collections.Counter())
    for op in sorted(keep):
        for s in keep[op]:
            name = NAMES[op]
            rep = (representable(s["ax"], "AX") and representable(s["sp"], "SP")
                   and representable(s["bp"], "BP") and representable(s["stack0"], "STACK0"))
            bf = _op_band_full(VL, op, s["imm"], s["stack0"], s["ax"], s["sp"], s["bp"], 0)
            b0 = _compact(bf, pvm).to(device)
            req, _, _ = _byte_exact_min_layers(b0, mats, dec)
            comp = EMIT._compact_required(b0, mats, req, act_gather=True)
            ref = _fwd(b0, mats)[0, dec]
            fused = EMIT._fused_forward_compact(b0.clone(), comp)[0, dec]
            fp = float((ref - fused).abs().max())
            rr = _decode_regs_from_outnib(ref, VL, slot_map)
            fr = _decode_regs_from_outnib(fused, VL, slot_map)
            k_ok = rr == fr
            st = stats[name]
            st["n"] += 1
            st["kernel_ok"] += int(k_ok)
            st["inputs_representable"] += int(rep)
            o_ax = o_sp = o_bp = None
            if op not in MEM_READ_OPS:
                o_ax = fr["AX"] == (s["n_ax"] & MASK)
                o_sp = fr["SP"] == (s["n_sp"] & MASK)
                o_bp = fr["BP"] == (s["n_bp"] & MASK)
                st["oracle_n"] += 1
                st["oracle_ax"] += int(o_ax)
                st["oracle_sp"] += int(o_sp)
                st["oracle_bp"] += int(o_bp)
                st["oracle_all"] += int(o_ax and o_sp and o_bp)
            rows.append(dict(op=name, imm=s["imm"], doom_pc=s["pc"], ax=s["ax"], sp=s["sp"],
                             bp=s["bp"], stack0=s["stack0"], fp_linf=fp, kernel_ok=k_ok,
                             representable=rep, fused=fr, ref=rr,
                             oracle=dict(ax=s["n_ax"], sp=s["n_sp"], bp=s["n_bp"]),
                             oracle_ax=o_ax, oracle_sp=o_sp, oracle_bp=o_bp))

    print("-" * 100)
    print(f"{'op':>5} {'n':>4} {'K:fused==ref':>13} {'inputs repr.':>13} "
          f"{'O:AX':>9} {'O:SP':>9} {'O:BP':>9} {'O:all':>9}")
    tot = collections.Counter()
    for name in sorted(stats, key=lambda n: -stats[n]["n"]):
        st = stats[name]
        on = st["oracle_n"]
        f = lambda k: f"{st[k]}/{on}" if on else "n/a(mem)"
        print(f"{name:>5} {st['n']:>4} {st['kernel_ok']:>6}/{st['n']:<6} "
              f"{st['inputs_representable']:>6}/{st['n']:<6} "
              f"{f('oracle_ax'):>9} {f('oracle_sp'):>9} {f('oracle_bp'):>9} {f('oracle_all'):>9}")
        tot.update(st)
    print("-" * 100)
    worst_fp = max(r["fp_linf"] for r in rows)
    print(f"[K] kernel gate  : fused megakernel == dense-compact reference on "
          f"{tot['kernel_ok']}/{tot['n']} real-Doom-operand states (worst fp L-inf "
          f"{worst_fp:.3e})")
    print(f"[O] oracle gate  : megakernel == 32-bit replica oracle on "
          f"{tot['oracle_all']}/{tot['oracle_n']} states (AX {tot['oracle_ax']}, "
          f"SP {tot['oracle_sp']}, BP {tot['oracle_bp']} of {tot['oracle_n']})")
    print(f"[R] inputs representable in the live band: "
          f"{tot['inputs_representable']}/{tot['n']}")
    out = dict(stack_top=stack_top, min_sp=min_sp, steps=steps, n_samples=tot["n"], kernel_ok=tot["kernel_ok"],
               oracle_n=tot["oracle_n"], oracle_all=tot["oracle_all"],
               oracle_ax=tot["oracle_ax"], oracle_sp=tot["oracle_sp"],
               oracle_bp=tot["oracle_bp"], inputs_representable=tot["inputs_representable"],
               worst_fp_linf=worst_fp, live_in=live_in, live_out=live_out, W=W,
               hidden=pvm.hidden, n_layers=pvm.n_layers, nlive=pvm.NLIVE,
               per_op={k: dict(v) for k, v in stats.items()},
               doom_op_hist={NAMES.get(k, str(k)): v for k, v in hist.items()},
               rows=rows)
    if json_out:
        os.makedirs(os.path.dirname(json_out), exist_ok=True)
        json.dump(out, open(json_out, "w"), indent=1, default=str)
        print(f"[json] {json_out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--per-op", type=int, default=20)
    ap.add_argument("--pkl", default="/home/alexlitz/Documents/misc/c4_release/c4_release/"
                                     "c4_min/doom_nameeq_work/_doom_bytecode.pkl")
    ap.add_argument("--json-out", default=os.path.join(
        HERE, "results_d3200", "doom_spotgate.json"))
    ap.add_argument("--stack-top", type=lambda x: int(x, 0), default=0x800000)
    a = ap.parse_args()
    run(a.device, a.pkl, a.steps, a.per_op, a.json_out, a.stack_top)
