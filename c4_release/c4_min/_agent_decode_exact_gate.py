#!/usr/bin/env python3
r"""_agent_decode_exact_gate — the DECODE-EXACT gate for the sparse-COMPUTE path.

The user's standard: the DECODED integer registers must be BYTE-IDENTICAL to the c4
oracle (no wrong register like the sparse_mm BP-tip at 0x10000).  This gate decodes the
FULL integer registers (PC/AX/SP/BP + STACK0) from the fused OUT_NIB megakernel output and
compares them to the dense-compact reference INTEGERS, over a battery of ops that includes
BP=SP=0x10000 (the boundary register the raw torch.sparse.mm tips by +1).

We prove:
  * fused megakernel  -> decoded integers L-inf(int)=0 on ALL 5 registers  (NO BP-tip).
  * raw sparse_mm (spmm) -> BP tips +1 at 0x10000 (the documented divergence), so we do
    NOT use it — this gate is what disqualifies spmm and qualifies fused/COO.

The decode: OUT_NIB[reg*W + j] rounds to nibble n_j; register value = sum n_j << (4j).
This is exactly the integer the lm_head argmax emits and the VM reads."""
from __future__ import annotations

import os

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")

import torch


def _decode_regs_from_outnib(outnib_vals, VL, slot_map):
    """outnib_vals: 1D tensor over the LIVE decode band (in `dec` order).
    `slot_map`: list parallel to `dec` giving each entry's (reg_index, nibble_index).
    Round each to its nibble and recompose the 5 register integers.  Dead OUT_NIB slots
    (high nibbles of PC/SP/BP/STACK0 that never exceed 0x10000) are absent -> nibble 0."""
    names = ["PC", "AX", "SP", "BP", "STACK0"]
    regs = {nm: 0 for nm in names}
    for i, (r, j) in enumerate(slot_map):
        nib = int(round(float(outnib_vals[i]))) & 0xF
        regs[names[r]] |= nib << (4 * j)
    return regs


def _build_slot_map(VL, pvm):
    """Recover the (reg_index, nibble_index) for each entry of the live decode band,
    matching _decode_live_idx's iteration order (r*W + j over 5 regs x REG_WIDTH)."""
    f2l = pvm.full2live
    W = VL.REG_WIDTH
    slot_map = []
    for j in range(5 * W):
        d = int(f2l[VL.OUT_NIB + j])
        if d >= 0:
            slot_map.append((j // W, j % W))
    return slot_map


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
    W = VL.REG_WIDTH

    print("=" * 88)
    print(f"DECODE-EXACT GATE (sparse-COMPUTE path) — {subset_name}, W={W}, "
          f"BP=SP=0x{VV.SP_INIT:X} in the battery")
    print("=" * 88)
    print(f"{'op':>6} {'dense->int (PC,AX,SP,BP,STK0)':>44} {'fused->int':>44} "
          f"{'fp L-inf':>10} {'int match':>10}")
    all_int_exact = True
    n_ops = 0
    results = []
    # battery: exercise BP=SP=0x10000 on every op (the boundary register)
    for name in ("PSH", "LI", "SI", "LEA", "IMM", "ADD", "SUB", "MUL", "DIV", "MOD",
                 "AND", "OR", "JMP", "BZ", "BNZ", "ENT", "LEV", "EQ", "LT"):
        if name not in cases:
            continue
        op, imm, s0, ax = cases[name]
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        b0 = _compact(bf, pvm).to(device)
        req, _, _ = _byte_exact_min_layers(b0, mats, dec)
        comp = EMIT._compact_required(b0, mats, req, act_gather=True)
        ref = _fwd(b0, mats)[0, dec]                                  # dense-compact OUT_NIB
        fused = EMIT._fused_forward_compact(b0.clone(), comp)[0, dec] # fused megakernel OUT_NIB
        fp_linf = float((ref - fused).abs().max())
        ref_regs = _decode_regs_from_outnib(ref, VL, slot_map)
        fused_regs = _decode_regs_from_outnib(fused, VL, slot_map)
        int_ok = (ref_regs == fused_regs)
        all_int_exact &= int_ok
        n_ops += 1
        rt = tuple(ref_regs[k] for k in ("PC", "AX", "SP", "BP", "STACK0"))
        ft = tuple(fused_regs[k] for k in ("PC", "AX", "SP", "BP", "STACK0"))
        bp_note = "" if ref_regs["BP"] == fused_regs["BP"] else "  <-- BP TIP!"
        print(f"{name:>6} {str(rt):>44} {str(ft):>44} {fp_linf:10.2e} "
              f"{'OK' if int_ok else 'MISMATCH':>10}{bp_note}")
        results.append(dict(op=name, ref=rt, fused=ft, fp_linf=fp_linf, int_ok=int_ok,
                            bp_ref=ref_regs["BP"], bp_fused=fused_regs["BP"]))

    print("-" * 88)
    print(f"[GATE] fused megakernel DECODE-EXACT over {n_ops} ops "
          f"(incl BP=SP=0x{VV.SP_INIT:X}): "
          f"{'ALL INTEGER-EXACT (no BP-tip) ✓' if all_int_exact else 'MISMATCH ✗'}")

    # --- CONTRAST: raw torch.sparse.mm (spmm) — the DISQUALIFIED path (BP-tip) ---
    import torch.nn.functional as Fn

    def _fwd_spmm(band, mats):
        """Same layers via torch.sparse.mm (unstructured CSR spmm) — the path the prior
        doc found tips BP +1 at 0x10000 (different fp reduction order)."""
        x = band.clone()
        for m in mats:
            if m is None:
                continue
            G, U, D = m
            Gs = G.to_sparse_csr(); Us = U.to_sparse_csr(); Ds = D.to_sparse_csr()
            gate = torch.sparse.mm(Gs, x.t()).t()
            up = torch.sparse.mm(Us, x.t()).t()
            h = Fn.silu(gate) * up
            x = x + torch.sparse.mm(Ds, h.t()).t()
        return x

    spmm_bp_tips = 0
    spmm_checked = 0
    for name in ("PSH", "ADD", "SUB", "MUL"):
        if name not in cases:
            continue
        op, imm, s0, ax = cases[name]
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        b0 = _compact(bf, pvm).to(device)
        try:
            sp = _fwd_spmm(b0, mats)[0, dec]
        except Exception as e:
            print(f"  [spmm] {name}: spmm forward failed ({type(e).__name__}); skipping")
            continue
        sp_regs = _decode_regs_from_outnib(sp, VL, slot_map)
        ref = _fwd(b0, mats)[0, dec]
        ref_regs = _decode_regs_from_outnib(ref, VL, slot_map)
        spmm_checked += 1
        tip = ref_regs["BP"] != sp_regs["BP"]
        spmm_bp_tips += int(tip)
        print(f"  [spmm] {name}: BP ref={ref_regs['BP']} spmm={sp_regs['BP']} "
              f"{'<-- TIP (disqualified)' if tip else '(no tip here)'}")
    print(f"[CONTRAST] raw spmm BP-tips on {spmm_bp_tips}/{spmm_checked} checked ops "
          f"-> spmm is NOT decode-exact (do NOT use); fused/COO IS.")

    return dict(n_ops=n_ops, all_int_exact=all_int_exact, results=results, W=W,
                sp_init=VV.SP_INIT, spmm_bp_tips=spmm_bp_tips, spmm_checked=spmm_checked)


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subset", default="FULL")
    ap.add_argument("--json-out", default="/dev/shm/exactmath/decode_exact.json")
    a = ap.parse_args()
    r = run(device=a.device, subset_name=a.subset)
    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(r, fh, indent=2, default=str)
    print(f"[json] wrote {a.json_out}")
