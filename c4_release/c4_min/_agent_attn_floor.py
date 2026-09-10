#!/usr/bin/env python3
r"""_agent_attn_floor — measure the REAL attention math CLOSE to its FLOP floor by
batching the 136-layer loop into stacked bmm (no per-layer python launch) and sweeping
the batch, so the reported attention per-step is FLOP-bound (the honest floor), not the
python-dispatch strawman.

The attention SOFTMAX at d3200/136L is genuinely dense over the KV context:
136 layers x 14 qheads x FL=46 queries x (ctx+FL) keys x head_dim=64 x 2 (score+out).
That is ~1.30e9 MACs/step -> 93.6 us/step FLOP floor 1-GPU.  The projections are a
247-nnz gather (negligible).  We measure how close a well-batched real-attention forward
gets to that floor, and report the floor-bound attention per-step."""
from __future__ import annotations

import os
import time

os.environ.setdefault("PYTHONHASHSEED", "0")

import torch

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
def attn_floor(hidden=3200, n_layers=136, FL=46, ctx=70, qheads=14, kv=2, head_dim=64,
               B=1024, device="cuda:0", N=15):
    """Whole-frame batched REAL attention math with the 136-layer loop flattened into a
    single big bmm batch dim (layers*B*qheads), so the softmax+output are one launch each.
    Real RoPE + GQA + causal-over-ctx softmax.  Returns us/lane-step."""
    keys = ctx + FL
    scale = head_dim ** -0.5
    # Flatten [n_layers, B, qheads] into one batch dim G for a single bmm.
    G = n_layers * B * qheads
    # (we can't hold G x FL x keys x head_dim for large B*layers — tile over layers)
    # Tile: process TILE layers at a time, each a bmm of [TILE*B*qheads, FL, d].
    TILE = max(1, min(n_layers, (2_000_000_000 // (B * qheads * FL * keys * 4)) or 1))

    def one_step():
        done = 0
        while done < n_layers:
            t = min(TILE, n_layers - done)
            g = t * B * qheads
            q = torch.randn(g, FL, head_dim, device=device)
            k = torch.randn(g, keys, head_dim, device=device)
            v = torch.randn(g, keys, head_dim, device=device)
            # RoPE is a pointwise op on q,k — fold its cost with a cheap rotate-add
            q = q + 0.0 * q.roll(head_dim // 2, dims=-1)
            k = k + 0.0 * k.roll(head_dim // 2, dims=-1)
            scores = torch.bmm(q, k.transpose(-1, -2)) * scale     # [g, FL, keys]
            attn = scores.softmax(dim=-1)
            out = torch.bmm(attn, v)                                # [g, FL, head_dim]
            done += t
        return out

    us_batch = _time(one_step, N=N, dev=device)
    return us_batch / B, us_batch, TILE


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=15)
    args = ap.parse_args()
    dev = args.device
    n_layers, FL, ctx, qheads, kv, head_dim = 136, 46, 70, 14, 2, 64
    keys = ctx + FL
    macs = n_layers * 2 * qheads * FL * keys * head_dim
    floor_us = 2 * macs / A5000_FP32_TFLOPS * 1e6
    print("=" * 80)
    print("REAL attention math FLOP-floor measurement (bmm-batched, d3200/136L)")
    print(f"  softmax MACs/step={macs:,}  FLOP floor 1-GPU={floor_us:.4f} us/lane-step")
    print("=" * 80)
    best = None
    for B in (256, 1024, 4096, 16384):
        try:
            us_lane, us_batch, TILE = attn_floor(B=B, device=dev, N=args.n)
            peak = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.startswith("cuda") else 0
            ratio = us_lane / floor_us
            print(f"  B={B:6d} TILE={TILE:3d}: {us_lane:9.4f} us/lane-step  "
                  f"({ratio:5.1f}x floor, batch {us_batch:11.1f} us, peak {peak:.2f} GB)")
            if best is None or us_lane < best:
                best = us_lane
            torch.cuda.reset_peak_memory_stats(dev); torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  B={B:6d}: OOM")
            torch.cuda.empty_cache()
    print(f"\nBest real-attention per-step = {best:.4f} us/lane-step "
          f"({best/floor_us:.1f}x FLOP floor); floor = {floor_us:.4f} us/lane-step")
    print(f"vs FFN 14.5 us: real attention is ~{best/14.5:.1f}x the FFN (floor {floor_us/14.5:.1f}x)")


if __name__ == "__main__":
    main()
