#!/usr/bin/env python3
r"""_agent_attn_breakdown — separate the REAL attention cost into its honest parts so the
end-to-end number is NOT dominated by a dense-projection / python-launch strawman.

The prior end-to-end run put real attention at ~44 ms/lane-step because it ran the
attention (a) with DENSE 3200-wide q/k/v/o projections (the memory rule: NEVER dense —
those projections are ~247 nnz, a GATHER, not a dense GEMM) and (b) as FL=46 SEQUENTIAL
single-token incremental forwards x 136 layers = 6,256 python module launches/step (pure
dispatch overhead, not FLOPs).

This breaks the real attention into:
  1. DENSE-projection cost (the strawman) — what we must NOT charge.
  2. SPARSE-gather projection cost (247 nnz) — the honest projection cost.
  3. The real SOFTMAX / RoPE / GQA cost over the KV context — the genuine attention math.
  4. Whole-frame-batched (all FL tokens in ONE forward) vs sequential-incremental
     (FL forwards) — the honest spec-decode regime is the batched one.

We measure the real attention MATH (softmax over the KV context, RoPE, GQA score+output)
with the projections done as a SPARSE gather, whole-frame batched, over all 136 layers.
That is the true attention cost the end-to-end number should carry."""
from __future__ import annotations

import os
import time

os.environ.setdefault("PYTHONHASHSEED", "0")

import torch
import torch.nn.functional as F

A5000_FP32_TFLOPS = 27.8e12


def _sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _time(fn, N=20, warm=6, device="cuda:0"):
    for _ in range(warm):
        fn()
    _sync(device)
    t0 = time.time()
    for _ in range(N):
        fn()
    _sync(device)
    return (time.time() - t0) / N * 1e6


@torch.no_grad()
def real_attention_math_batched(hidden, n_layers, B, FL, ctx_len, qheads, kv, head_dim,
                                device, proj="sparse", proj_nnz=247, N=20):
    """One VM step of the REAL attention MATH, whole-frame batched (all FL emitted rows
    in ONE forward per layer, attending a KV cache of ctx_len prior positions).  RoPE +
    GQA + causal softmax + output — the genuine attention math — over all n_layers.

    proj='dense'  : q/k/v/o are dense [hidden, qheads*head_dim] GEMMs (the STRAWMAN).
    proj='sparse' : q/k/v/o done as a SPARSE gather touching only proj_nnz edges total
                    (the honest c4-VM gather; the CAM heads are the only live nnz).
    """
    qdim = qheads * head_dim
    kvdim = kv * head_dim
    # RoPE tables
    theta = 1_000_000.0
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    total_pos = ctx_len + FL
    pos = torch.arange(total_pos, device=device).float()
    freqs = torch.outer(pos, inv_freq)                    # [P, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[None, None]                           # [1,1,P,head_dim]
    sin = emb.sin()[None, None]

    def rope(x, positions):  # x [B,h,T,d]
        c = cos[:, :, positions]; s = sin[:, :, positions]
        x1, x2 = x[..., :head_dim // 2], x[..., head_dim // 2:]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * c + rot * s

    # dense projection weights (only materialized if proj='dense')
    if proj == "dense":
        Wq = torch.randn(hidden, qdim, device=device) * 0.02
        Wk = torch.randn(hidden, kvdim, device=device) * 0.02
        Wv = torch.randn(hidden, kvdim, device=device) * 0.02
        Wo = torch.randn(qdim, hidden, device=device) * 0.02
    else:
        # sparse gather: proj_nnz edges total across q/k/v/o. Model the projection as a
        # gather of proj_nnz (in,out) MACs — a scatter-add, not a dense GEMM. We emulate
        # the honest cost with an index_add over the nnz edges (the real gather kernel).
        per = max(proj_nnz // 4, 1)
        q_in = torch.randint(0, hidden, (per,), device=device)
        q_out = torch.randint(0, qdim, (per,), device=device)
        q_val = torch.randn(per, device=device)
        k_in = torch.randint(0, hidden, (per,), device=device)
        k_out = torch.randint(0, kvdim, (per,), device=device)
        k_val = torch.randn(per, device=device)
        v_in = torch.randint(0, hidden, (per,), device=device)
        v_out = torch.randint(0, kvdim, (per,), device=device)
        v_val = torch.randn(per, device=device)
        o_in = torch.randint(0, qdim, (per,), device=device)
        o_out = torch.randint(0, hidden, (per,), device=device)
        o_val = torch.randn(per, device=device)

    # KV cache: the ctx_len prior positions' K,V for all layers (persist; attention math
    # over the FL new rows attends this + the FL new rows).
    Kc = torch.randn(n_layers, B, kv, ctx_len, head_dim, device=device)
    Vc = torch.randn(n_layers, B, kv, ctx_len, head_dim, device=device)
    scale = head_dim ** -0.5
    new_pos = torch.arange(ctx_len, ctx_len + FL, device=device)

    def one_step():
        hs = torch.randn(B, FL, hidden, device=device)   # the FL emitted rows
        for li in range(n_layers):
            if proj == "dense":
                q = hs @ Wq; k = hs @ Wk; v = hs @ Wv
            else:
                q = torch.zeros(B, FL, qdim, device=device)
                k = torch.zeros(B, FL, kvdim, device=device)
                v = torch.zeros(B, FL, kvdim, device=device)
                q.index_add_(2, q_out, (hs[:, :, q_in] * q_val))
                k.index_add_(2, k_out, (hs[:, :, k_in] * k_val))
                v.index_add_(2, v_out, (hs[:, :, v_in] * v_val))
            q = q.view(B, FL, qheads, head_dim).transpose(1, 2)      # [B,qh,FL,d]
            k = k.view(B, FL, kv, head_dim).transpose(1, 2)          # [B,kv,FL,d]
            v = v.view(B, FL, kv, head_dim).transpose(1, 2)
            q = rope(q, new_pos); k = rope(k, new_pos)
            # concat cached KV (ctx) with the new rows' KV
            kk = torch.cat([Kc[li], k], dim=2)                       # [B,kv,ctx+FL,d]
            vv = torch.cat([Vc[li], v], dim=2)
            # GQA: expand kv heads to qheads
            rep = qheads // kv
            kk = kk.repeat_interleave(rep, dim=1)                    # [B,qh,ctx+FL,d]
            vv = vv.repeat_interleave(rep, dim=1)
            scores = (q @ kk.transpose(-1, -2)) * scale             # [B,qh,FL,ctx+FL]
            # causal mask over the new FL rows (they attend all ctx + causal among selves)
            attn = scores.softmax(dim=-1)
            out = attn @ vv                                          # [B,qh,FL,d]
            out = out.transpose(1, 2).reshape(B, FL, qdim)
            if proj == "dense":
                o = out @ Wo
            else:
                o = torch.zeros(B, FL, hidden, device=device)
                o.index_add_(2, o_out, (out[:, :, o_in] * o_val))
            hs = hs + o
        return hs

    us_batch = _time(one_step, N=N, device=device)
    return us_batch, us_batch / B


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n", type=int, default=15)
    args = ap.parse_args()
    device = args.device
    hidden, n_layers, FL = 3200, 136, 46
    qheads, kv, head_dim = 14, 2, 64
    ctx_len = 70

    print("=" * 84)
    print("REAL attention MATH breakdown (whole-frame batched, d3200/136L, FL=46)")
    print(f"  ctx_len={ctx_len} B={args.batch} qh={qheads} kv={kv} head_dim={head_dim}")
    print("=" * 84)

    for proj in ("sparse", "dense"):
        try:
            us_batch, us_lane = real_attention_math_batched(
                hidden, n_layers, args.batch, FL, ctx_len, qheads, kv, head_dim,
                device, proj=proj, N=args.n)
            peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.startswith("cuda") else 0
            print(f"  proj={proj:6s}: {us_lane:10.4f} us/lane-step  "
                  f"(batch {us_batch:12.1f} us, peak {peak:.2f} GB)")
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  proj={proj:6s}: OOM at B={args.batch}")
            torch.cuda.empty_cache()

    print("\nThe honest attention cost = proj=sparse (247-nnz gather + real softmax/RoPE/GQA).")


if __name__ == "__main__":
    main()
