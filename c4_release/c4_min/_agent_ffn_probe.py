#!/usr/bin/env python3
r"""_agent_ffn_probe — decompose the fused-FFN megakernel per-step to find its binder and
whether a whole-FFN Triton fusion (residual band on-chip across the 11 required layers)
beats the 11-sequential-tiny-GEMM CUDA-graph chain.

Extracts the real per-layer compact tensors (in_cols, Gc, Uc, Dc) for the PSH archetype at
d3200/136L, prints each layer's gate/up/down shapes + the HBM traffic, and times:
  (a) the current fused chain (torch, per-layer 3 matmuls) — the 18.67us baseline
  (b) gate+up only (no down) vs down only — which half is the binder
  (c) the down GEMM as [B,nH]@[nH,NLIVE] — is it output-width (1181) HBM-bound?

Also reports the total HBM bytes moved per step (residual band read/written 11x = the
membound cost) so we can see if fusing the band on-chip (never round-tripping the
1181-wide residual to HBM between layers) is the win.
"""
from __future__ import annotations
import os, time, json, argparse
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as Fn

A5000_FP32_TFLOPS = 27.8e12
A5000_HBM_GBS = 768e9   # A5000 ~768 GB/s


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
        g.replay()
    torch.cuda.synchronize()
    return (time.time() - t0) / N * 1e6, g


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--B", type=int, default=16384)
    ap.add_argument("--subset", default="FULL")
    ap.add_argument("--json-out", default="/dev/shm/wholestep/ffn_probe.json")
    a = ap.parse_args()
    dev = a.device
    import c4_min.qwen_vanilla_vm as VV
    import c4_min._agent_sparsevm_emit as EMIT
    from c4_min._agent_sparsevm_bagoftricks import PackedVM
    from c4_min._agent_sparsevm_semantic import (
        _dense_layer_mats, _op_band_full, _compact, _decode_live_idx,
        _byte_exact_min_layers, _op_cases,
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

    op, imm, s0, ax = cases["PSH"]
    bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
    band0 = _compact(bf, pvm).to(dev)
    req, _, _ = _byte_exact_min_layers(band0, mats, dec)
    comp = EMIT._compact_required(band0, mats, req, act_gather=True)

    print("=" * 96)
    print(f"FFN PROBE  d{pvm.hidden}/{pvm.n_layers}L  NLIVE={NLIVE} FL={FL} B={B}  "
          f"PSH req={len(req)} layers")
    print("=" * 96)
    # per-layer shapes + HBM traffic
    tot_in = tot_hid = tot_out = 0
    band_bytes = 0
    for c in comp:
        n_in = c["in_cols"].numel()
        nH = c["Gc"].shape[0]
        Dc = c["Dc"]
        out_rows = int((Dc != 0).any(dim=1).sum())
        print(f"  layer {c['layer']:>3}: in_cols={n_in:>4} nH={nH:>4} down=[{Dc.shape[0]}x{Dc.shape[1]}] "
              f"out_rows={out_rows:>4}")
        tot_in += n_in; tot_hid += nH; tot_out += Dc.shape[0]
    # HBM: each layer reads the NLIVE-wide residual (gather) + writes NLIVE-wide (down add)
    resid_bytes = 2 * B * NLIVE * 4 * len(comp)   # read+write residual band, per layer
    print(f"\n  totals: in_cols={tot_in} hidden={tot_hid} (sum nH)  down-add width NLIVE={NLIVE}")
    print(f"  residual-band HBM traffic/step (11 layers x read+write {NLIVE}-wide) = "
          f"{resid_bytes/1e9:.2f} GB @ B={B} -> {resid_bytes/A5000_HBM_GBS*1e6/B*FL:.4f} us/step (HBM floor)")

    # (a) current fused chain
    static_in = torch.randn(B, NLIVE, device=dev)
    def fused_all():
        x = static_in
        for c in comp:
            xin = x[:, c["in_cols"]]
            g = xin @ c["Gc"].t()
            u = xin @ c["Uc"].t()
            h = Fn.silu(g) * u
            x = x + h @ c["Dc"].t()
        return x
    us_a, _g = _time_graph(fused_all, dev=dev)
    us_a = us_a / B * FL
    print(f"\n(a) fused chain (11 layers, torch)          {us_a:8.4f} us/step")

    # (b) gate+up only (no down-add) — the upstream half
    def gu_only():
        x = static_in
        acc = 0.0
        for c in comp:
            xin = x[:, c["in_cols"]]
            g = xin @ c["Gc"].t()
            u = xin @ c["Uc"].t()
            h = Fn.silu(g) * u
            acc = acc + h.sum()
        return acc
    us_b, _g2 = _time_graph(gu_only, dev=dev)
    us_b = us_b / B * FL
    print(f"(b) gate+up+silu only (no down-add)         {us_b:8.4f} us/step")

    # (c) down-add only (feed a dummy hidden per layer)
    hiddens = [torch.randn(B, c["Gc"].shape[0], device=dev) for c in comp]
    def down_only():
        x = static_in
        for c, h in zip(comp, hiddens):
            x = x + h @ c["Dc"].t()
        return x
    us_c, _g3 = _time_graph(down_only, dev=dev)
    us_c = us_c / B * FL
    print(f"(c) down-add only (11 x [B,nH]@[nH,{NLIVE}])  {us_c:8.4f} us/step")

    out = dict(NLIVE=NLIVE, FL=FL, B=B, n_layers_req=len(comp),
               us_fused=us_a, us_gu=us_b, us_down=us_c,
               resid_hbm_us=resid_bytes / A5000_HBM_GBS * 1e6 / B * FL,
               per_layer=[dict(layer=c["layer"], n_in=int(c["in_cols"].numel()),
                               nH=int(c["Gc"].shape[0]), down_w=int(c["Dc"].shape[0]),
                               out_rows=int((c["Dc"] != 0).any(dim=1).sum())) for c in comp])
    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[json] wrote {a.json_out}")


if __name__ == "__main__":
    main()
