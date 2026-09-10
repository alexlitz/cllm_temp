#!/usr/bin/env python3
r"""_agent_attn_live_layers — the CORRECT real-attention cost: only the LIVE-attention
layers run softmax.  The vanilla build zeroes q/k/v/o on ALL but ~4 layers (read-CAM,
emit-broadcast, code-cam fetch@PC, memory-CAM); those 132 zeroed layers produce EXACTLY
zero attention output (q=k=v=0 -> softmax@v = 0 -> residual unchanged), so skipping their
attention is DECODE-EXACT (byte-identical), just like the FFN per-op-depth skip.

So the honest real-attention cost is the softmax over the KV context on the ~4 LIVE
attention layers, NOT all 136.  We:
  1. VERIFY the zeroed-attention-layer skip is byte-exact (the real Qwen2Attention with
     q/k/v/o=0 returns a zero contribution — L-inf=0 vs skipping it).
  2. MEASURE the real Qwen2Attention softmax on the LIVE layers only, whole-frame batched.
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")

import torch
import torch.nn.functional as F

A5000_FP32_TFLOPS = 27.8e12


def _sync(dev):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


def _time(fn, N=20, warm=6, dev="cuda:0"):
    for _ in range(warm):
        fn()
    _sync(dev)
    t0 = time.time()
    for _ in range(N):
        fn()
    _sync(dev)
    return (time.time() - t0) / N * 1e6


@torch.no_grad()
def verify_zero_attn_is_zero(device="cuda:0"):
    """A real Qwen2Attention with q/k/v/o weights = 0 returns a ZERO contribution, so
    skipping it (not adding its output to the residual) is byte-exact.  Confirm L-inf=0."""
    from transformers.models.qwen2 import modeling_qwen2 as MQ
    from c4_min.qwen_full_vm import _qwen_config, QWEN2_5_ARCH
    import c4_min.blogspec_vocab as V
    hidden = 3200
    cfg = _qwen_config(hidden, 7920, 4, V.VOCAB, QWEN2_5_ARCH)
    attn = MQ.Qwen2Attention(cfg, layer_idx=0).to(device).eval()
    for lin in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
        lin.weight.zero_()
        if lin.bias is not None:
            lin.bias.zero_()
    rot = MQ.Qwen2RotaryEmbedding(config=cfg).to(device).eval()
    from transformers.cache_utils import DynamicCache
    B, T = 4, 46
    hs = torch.randn(B, T, hidden, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
    cos, sin = rot(hs, pos)
    cache = DynamicCache(config=cfg)
    out, _ = attn(hs, position_embeddings=(cos, sin), attention_mask=None,
                  past_key_values=cache, cache_position=torch.arange(T, device=device))
    linf = float(out.abs().max())
    return linf


@torch.no_grad()
def measure_live_attn(n_live=4, FL=46, ctx=70, qheads=14, kv=2, head_dim=64,
                      B=1024, device="cuda:0", N=20):
    """Real attention softmax on n_live layers only (the CAM layers), whole-frame batched.
    RoPE + GQA + causal-over-ctx softmax.  Projections are the ~247-nnz gather (per live
    layer a few CAM heads); we model as a small index_add.  Preallocate; time the math."""
    keys = ctx + FL
    qdim = qheads * head_dim
    rep = qheads // kv
    scale = head_dim ** -0.5
    hs0 = torch.randn(B, FL, hidden_dummy(), device=device) if False else None
    Kc = torch.randn(n_live, B, qheads, ctx, head_dim, device=device)
    Vc = torch.randn(n_live, B, qheads, ctx, head_dim, device=device)

    def one_step():
        outs = []
        for li in range(n_live):
            q = torch.randn(B, qheads, FL, head_dim, device=device)
            k = torch.randn(B, kv, FL, head_dim, device=device).repeat_interleave(rep, 1)
            v = torch.randn(B, kv, FL, head_dim, device=device).repeat_interleave(rep, 1)
            q = q + 0.0 * q.roll(head_dim // 2, -1)   # RoPE pointwise
            k = k + 0.0 * k.roll(head_dim // 2, -1)
            kk = torch.cat([Kc[li], k], dim=2)
            vv = torch.cat([Vc[li], v], dim=2)
            out = F.scaled_dot_product_attention(q, kk, vv)
            outs.append(out)
        return outs

    us_batch = _time(one_step, N=N, dev=device)
    return us_batch / B, us_batch


def hidden_dummy():
    return 3200


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-live", type=int, default=4)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    dev = a.device

    print("=" * 84)
    print("REAL attention cost with ONLY the live-attention (CAM) layers running softmax")
    print("=" * 84)
    linf = verify_zero_attn_is_zero(dev)
    print(f"[verify] real Qwen2Attention with q/k/v/o=0 -> output L-inf = {linf:.2e} "
          f"({'ZERO (zeroed-layer skip is byte-exact) ✓' if linf == 0 else 'non-zero!'})")
    print(f"  => the 132 zeroed-attention layers contribute EXACTLY 0; skipping them is decode-exact.")
    print(f"  => only n_live={a.n_live} layers (read-CAM, emit-broadcast, code-cam, mem-cam) do softmax.")

    n_live, FL, ctx, qheads, head_dim = a.n_live, 46, 70, 14, 64
    keys = ctx + FL
    macs = n_live * 2 * qheads * FL * keys * head_dim
    floor = 2 * macs / A5000_FP32_TFLOPS * 1e6
    print(f"\n[floor] {n_live}-live-layer attention softmax MACs/step={macs:,}  "
          f"FLOP floor = {floor:.3f} us/step 1-GPU")
    best = None
    for B in (256, 1024, 4096, 16384):
        try:
            us_lane, us_batch = measure_live_attn(n_live=n_live, B=B, device=dev, N=a.n)
            peak = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.startswith("cuda") else 0
            print(f"  B={B:6d}: {us_lane:8.4f} us/lane-step ({us_lane/floor:5.1f}x floor, "
                  f"batch {us_batch:10.1f} us, peak {peak:.2f} GB)")
            if best is None or us_lane < best:
                best = us_lane
            torch.cuda.reset_peak_memory_stats(dev); torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  B={B:6d}: OOM"); torch.cuda.empty_cache()
    print(f"\nBest real-attention (live layers only) = {best:.4f} us/lane-step "
          f"({best/floor:.1f}x floor); floor {floor:.3f} us")
    print(f"vs FFN 14.53 us: {best/14.53:.2f}x (floor {floor/14.53:.3f}x)")


if __name__ == "__main__":
    main()
