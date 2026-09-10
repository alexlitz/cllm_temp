#!/usr/bin/env python3
r"""_agent_decode_exact_narrow — the REGISTER decode-exact gate for the OUTPUT-NARROW
down-add FFN (LEVER B).  Same as _agent_decode_exact_gate but exercises the narrow-down
fused forward, proving the DECODED integer registers (PC/AX/SP/BP/STACK0) are
BYTE-IDENTICAL to the dense-compact reference over a battery of ops that INCLUDES
BP=SP=0x10000 (the boundary register the raw spmm tips) — i.e. NO BP-tip and no wrong
register from the narrow-down's slightly-different fp accumulation (the 1.22e-4 residue
must not flip any nibble)."""
from __future__ import annotations
import os, json, argparse
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")
import torch
from c4_min._agent_decode_exact_gate import _decode_regs_from_outnib, _build_slot_map


def run(device="cuda:0", subset_name="FULL"):
    import c4_min.qwen_vanilla_vm as VV
    from c4_min._agent_sparsevm_bagoftricks import PackedVM
    from c4_min._agent_sparsevm_semantic import (
        _dense_layer_mats, _op_band_full, _compact, _decode_live_idx,
        _byte_exact_min_layers, _op_cases, _fwd,
    )
    import c4_min._agent_sparsevm_emit as EMIT

    SUB = {"BASE": (VV.SUBSET_BASE, 12), "FULL": (VV.SUBSET_FULL, 24)}
    subset_ops, cs = SUB[subset_name]
    VL = VV.VanillaLayout(cs, subset_ops)
    pvm = PackedVM(subset_ops, cs, device)
    mats = _dense_layer_mats(pvm, device)
    cases, reg = _op_cases(VL)
    dec = _decode_live_idx(VL, pvm)
    slot_map = _build_slot_map(VL, pvm)

    print("=" * 90)
    print(f"DECODE-EXACT GATE (FFN OUTPUT-NARROW down) — {subset_name}, "
          f"BP=SP=0x{VV.SP_INIT:X} in the battery")
    print("=" * 90)
    print(f"{'op':>6} {'dense->int (PC,AX,SP,BP,STK0)':>44} {'narrow->int':>44} "
          f"{'fp L-inf':>10} {'int match':>10}")
    all_int_exact = True
    n_ops = 0
    results = []
    for name in ("PSH", "LI", "SI", "LEA", "IMM", "ADD", "SUB", "MUL", "DIV", "MOD",
                 "AND", "OR", "JMP", "BZ", "BNZ", "ENT", "LEV", "EQ", "LT"):
        if name not in cases:
            continue
        op, imm, s0, ax = cases[name]
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        b0 = _compact(bf, pvm).to(device)
        req, _, _ = _byte_exact_min_layers(b0, mats, dec)
        comp = EMIT._compact_required(b0, mats, req, act_gather=True)
        narrow = EMIT._narrow_comp(comp)
        ref = _fwd(b0, mats)[0, dec]
        got = EMIT._fused_forward_narrow(b0.clone(), narrow)[0, dec]
        fp_linf = float((ref - got).abs().max())
        ref_regs = _decode_regs_from_outnib(ref, VL, slot_map)
        got_regs = _decode_regs_from_outnib(got, VL, slot_map)
        int_ok = (ref_regs == got_regs)
        all_int_exact &= int_ok
        n_ops += 1
        rt = tuple(ref_regs[k] for k in ("PC", "AX", "SP", "BP", "STACK0"))
        ft = tuple(got_regs[k] for k in ("PC", "AX", "SP", "BP", "STACK0"))
        bp_note = "" if ref_regs["BP"] == got_regs["BP"] else "  <-- BP TIP!"
        print(f"{name:>6} {str(rt):>44} {str(ft):>44} {fp_linf:10.2e} "
              f"{'OK' if int_ok else 'MISMATCH':>10}{bp_note}")
        results.append(dict(op=name, ref=rt, got=ft, fp_linf=fp_linf, int_ok=int_ok,
                            bp_ref=ref_regs["BP"], bp_got=got_regs["BP"]))
    print("-" * 90)
    print(f"[GATE] FFN narrow-down DECODE-EXACT over {n_ops} ops (incl BP=SP=0x{VV.SP_INIT:X}): "
          f"{'ALL INTEGER-EXACT (no BP-tip) ✓' if all_int_exact else 'MISMATCH ✗'}")
    return dict(n_ops=n_ops, all_int_exact=all_int_exact, results=results,
                sp_init=VV.SP_INIT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subset", default="FULL")
    ap.add_argument("--json-out", default="/dev/shm/wholestep/decode_exact_narrow.json")
    a = ap.parse_args()
    r = run(device=a.device, subset_name=a.subset)
    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(r, fh, indent=2, default=str)
    print(f"[json] wrote {a.json_out}")
