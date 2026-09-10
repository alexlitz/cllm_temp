#!/usr/bin/env python3
r"""_agent_ffn_downnarrow — test whether narrowing the down-add OUTPUT to only the nonzero
rows is BYTE-EXACT (the doc claims narrowing breaks it, but the reduction is over the
CONTRACTION dim nH — narrowing which OUTPUT ROWS get written does NOT change the per-output
reduction order at all).

Down-add:  x = x + h @ Dc.t()   where Dc:[NLIVE, nH], Dc.t():[nH, NLIVE].
Output col j (a residual dim) = x[:,j] + sum_k h[:,k]*Dc[j,k].  For a structurally-zero
output row j (Dc[j,:]==0), the added term is exactly 0 -> x[:,j] unchanged.  So writing
ONLY the nonzero-Dc rows (out_rows) and leaving the rest as the input residual is
BYTE-IDENTICAL (L-inf=0), and cuts the down GEMM output width 1181 -> out_rows.

CRITICAL: the per-output reduction sum_k h[:,k]*Dc[j,k] is over the SAME k in the SAME
order for a given output row whether or not other rows are present.  cuBLAS may tile
differently for a narrow output, so we verify L-inf=0 (bit-identical) vs the full down-add,
NOT just <0.5-nibble.  If bit-identical, this is a free byte-exact speedup.

We also test the DECODE band specifically (the OUT_NIB rows the register decode reads):
they must be bit-identical."""
from __future__ import annotations
import os, time, json, argparse
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as Fn

FL_A5000_TFLOPS = 27.8e12


def _time_graph(fn, dev="cuda:0", N=40):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(N):
        fn()
    us = None
    t0 = time.time()
    for _ in range(N):
        g.replay()
    torch.cuda.synchronize()
    return (time.time() - t0) / N * 1e6, g


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--B", type=int, default=16384)
    ap.add_argument("--subset", default="FULL")
    ap.add_argument("--json-out", default="/dev/shm/wholestep/ffn_downnarrow.json")
    a = ap.parse_args()
    dev = a.device
    import c4_min.qwen_vanilla_vm as VV
    import c4_min._agent_sparsevm_emit as EMIT
    from c4_min._agent_sparsevm_bagoftricks import PackedVM
    from c4_min._agent_sparsevm_semantic import (
        _dense_layer_mats, _op_band_full, _compact, _decode_live_idx,
        _byte_exact_min_layers, _op_cases, _fwd,
    )
    SUB = {"BASE": (VV.SUBSET_BASE, 12), "FULL": (VV.SUBSET_FULL, 24)}
    subset_ops, cs = SUB[a.subset]
    VL = VV.VanillaLayout(cs, subset_ops)
    pvm = PackedVM(subset_ops, cs, dev)
    mats = _dense_layer_mats(pvm, dev)
    cases, reg = _op_cases(VL)
    dec = _decode_live_idx(VL, pvm)
    FL = pvm.FL
    NLIVE = pvm.NLIVE
    B = a.B

    print("=" * 96)
    print(f"FFN DOWN-NARROW byte-exactness + speed  d{pvm.hidden}/{pvm.n_layers}L NLIVE={NLIVE} B={B}")
    print("=" * 96)

    # Build compact for a battery of ops; verify narrow-down bit-identity on the decode band.
    max_linf_decode = 0.0
    max_linf_full = 0.0
    for name in ("PSH", "LI", "LEA", "ADD", "SUB", "MUL", "DIV", "MOD", "JMP", "ENT", "SI"):
        if name not in cases:
            continue
        op, imm, s0, ax = cases[name]
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        band0 = _compact(bf, pvm).to(dev)
        req, _, _ = _byte_exact_min_layers(band0, mats, dec)
        comp = EMIT._compact_required(band0, mats, req, act_gather=True)
        # full down-add forward
        x_full = band0.clone()
        for c in comp:
            xin = x_full[:, c["in_cols"]]
            h = Fn.silu(xin @ c["Gc"].t()) * (xin @ c["Uc"].t())
            x_full = x_full + h @ c["Dc"].t()
        # narrow down-add: write only nonzero output rows via index_add-free scatter
        x_narrow = band0.clone()
        for c in comp:
            xin = x_narrow[:, c["in_cols"]]
            h = Fn.silu(xin @ c["Gc"].t()) * (xin @ c["Uc"].t())
            Dc = c["Dc"]                                  # [NLIVE, nH]
            out_rows = (Dc != 0).any(dim=1).nonzero().flatten()
            Dn = Dc[out_rows]                             # [out_rows, nH]
            add = h @ Dn.t()                              # [B, out_rows]  (contraction over nH: SAME order)
            x_narrow[:, out_rows] = x_narrow[:, out_rows] + add
        linf_full = float((x_full - x_narrow).abs().max())
        linf_dec = float((x_full[0, dec] - x_narrow[0, dec]).abs().max())
        max_linf_full = max(max_linf_full, linf_full)
        max_linf_decode = max(max_linf_decode, linf_dec)
        print(f"  {name:<5} req={len(req):>3}L  narrow-vs-full L-inf: full-band={linf_full:.2e} "
              f"decode-band={linf_dec:.2e}  {'BIT-IDENTICAL' if linf_full==0 else ('byte-exact' if linf_full<0.5 else 'FAIL')}")
    print(f"\n  MAX L-inf full-band = {max_linf_full:.2e}  decode-band = {max_linf_decode:.2e}")
    print(f"  narrow-down is {'BIT-IDENTICAL (L-inf=0) ✓' if max_linf_full==0 else ('BYTE-EXACT (<0.5-nibble) ✓' if max_linf_full<0.5 else 'NOT byte-exact ✗')}")

    # Speed: full vs narrow down chain (PSH archetype)
    op, imm, s0, ax = cases["PSH"]
    bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
    band0 = _compact(bf, pvm).to(dev)
    req, _, _ = _byte_exact_min_layers(band0, mats, dec)
    comp = EMIT._compact_required(band0, mats, req, act_gather=True)
    # precompute narrow tensors
    narrow = []
    for c in comp:
        Dc = c["Dc"]
        out_rows = (Dc != 0).any(dim=1).nonzero().flatten()
        narrow.append(dict(in_cols=c["in_cols"], Gc=c["Gc"], Uc=c["Uc"],
                           Dn=Dc[out_rows].contiguous(), out_rows=out_rows))
    static_in = torch.randn(B, NLIVE, device=dev)

    def full_chain():
        x = static_in.clone()
        for c in comp:
            xin = x[:, c["in_cols"]]
            h = Fn.silu(xin @ c["Gc"].t()) * (xin @ c["Uc"].t())
            x = x + h @ c["Dc"].t()
        return x
    def narrow_chain():
        x = static_in.clone()
        for c in narrow:
            xin = x[:, c["in_cols"]]
            h = Fn.silu(xin @ c["Gc"].t()) * (xin @ c["Uc"].t())
            add = h @ c["Dn"].t()
            x[:, c["out_rows"]] = x[:, c["out_rows"]] + add
        return x
    us_full, _g = _time_graph(full_chain, dev=dev)
    us_narrow, _g2 = _time_graph(narrow_chain, dev=dev)
    us_full = us_full / B * FL
    us_narrow = us_narrow / B * FL
    print(f"\n  full-down chain   = {us_full:8.4f} us/step")
    print(f"  narrow-down chain = {us_narrow:8.4f} us/step  ({us_full/us_narrow:.2f}x faster)")

    out = dict(NLIVE=NLIVE, FL=FL, B=B, max_linf_full=max_linf_full,
               max_linf_decode=max_linf_decode, us_full=us_full, us_narrow=us_narrow,
               speedup=us_full / us_narrow, bit_identical=(max_linf_full == 0))
    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[json] wrote {a.json_out}")


if __name__ == "__main__":
    main()
