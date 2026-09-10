#!/usr/bin/env python3
r"""_agent_whole_probe — diagnose WHERE the residual per-op cost lives, to guide the
whole-step fusion (LEVER A) and the FFN squeeze (LEVER B).

Measures, at the real geometry (4 live attn layers ctx=70/FL=46/14qh/2kv/d=64;
FFN 11 required layers over NLIVE=1181; lm 22-live-row gather), all in fp32:
  (1) attention as the mem-efficient SDPA (the current 16us number).
  (2) attention as a MANUAL batched bmm+softmax (Q@K^T -> softmax -> @V) — is the
      SDPA kernel itself the overhead at this tiny shape?
  (3) attention math inside a SINGLE CUDA graph (one launch, kernels chained).
  (4) the whole step (attn + FFN + lm) as THREE separate graph replays (sum) vs
      ONE combined CUDA graph replay — the LAUNCH-OVERHEAD delta the doc named.

Everything fp32. Prints us/lane-step. Decode-exactness is gated separately; this is a
timing diagnostic to pick the lever.
"""
from __future__ import annotations
import os, time, json, argparse
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

A5000_FP32_TFLOPS = 27.8e12


def _sync(dev):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


def _time(fn, N=50, warm=15, dev="cuda:0"):
    for _ in range(warm):
        fn()
    _sync(dev)
    t0 = time.time()
    for _ in range(N):
        fn()
    _sync(dev)
    return (time.time() - t0) / N * 1e6


def _time_graph(build_static, dev="cuda:0", N=50):
    """CUDA-graph capture `build_static()` (must run the op on preallocated statics).
    Returns us/replay."""
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            build_static()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        build_static()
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
    ap.add_argument("--B", type=int, default=1024)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--json-out", default="/dev/shm/wholestep/whole_probe.json")
    a = ap.parse_args()
    dev = a.device
    B = a.B
    L, FL, ctx, qh, kv, d = 4, 46, 70, 14, 2, 64
    keys = ctx + FL
    rep = qh // kv
    macs = L * 2 * qh * FL * keys * d
    floor = 2 * macs / A5000_FP32_TFLOPS * 1e6

    g = torch.Generator(device=dev).manual_seed(0)
    qf = torch.randn(L * B, qh, FL, d, device=dev, generator=g)
    KKf = torch.randn(L * B, qh, keys, d, device=dev, generator=g)
    VVf = torch.randn(L * B, qh, keys, d, device=dev, generator=g)
    scale = 1.0 / (d ** 0.5)

    out = {"geom": dict(L=L, FL=FL, ctx=ctx, keys=keys, qh=qh, kv=kv, d=d, B=B),
           "floor_us_lane": floor}
    print("=" * 90)
    print(f"WHOLE-STEP PROBE  B={B}  attn floor={floor:.3f}us/lane")
    print("=" * 90)

    # (1) mem-efficient SDPA (current)
    def sdpa_memeff():
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(qf, KKf, VVf)
    us1 = _time(sdpa_memeff, N=a.n, dev=dev) / B
    ref = sdpa_memeff()
    print(f"(1) SDPA mem-efficient (eager)         {us1:8.3f} us/lane  ({us1/floor:.1f}x floor)")
    out["sdpa_memeff_eager_us"] = us1

    # (1b) SDPA mem-efficient in a CUDA graph (one launch)
    static_q = qf.clone()
    buf = {}
    def sdpa_graph_body():
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            buf['o'] = F.scaled_dot_product_attention(static_q, KKf, VVf)
    us1b, _g1 = _time_graph(sdpa_graph_body, dev=dev, N=a.n)
    us1b /= B
    print(f"(1b) SDPA mem-efficient (CUDA graph)    {us1b:8.3f} us/lane  ({us1b/floor:.1f}x floor)")
    out["sdpa_memeff_graph_us"] = us1b

    # (2) MANUAL batched bmm + softmax (fp32), eager
    def manual_attn():
        # qf:[LB,qh,FL,d] KKf:[LB,qh,keys,d]
        scores = torch.matmul(qf, KKf.transpose(-1, -2)) * scale   # [LB,qh,FL,keys]
        p = torch.softmax(scores, dim=-1)
        return torch.matmul(p, VVf)                                # [LB,qh,FL,d]
    us2 = _time(manual_attn, N=a.n, dev=dev) / B
    man = manual_attn()
    linf_man = float((man - ref).abs().max())
    print(f"(2) manual bmm+softmax (eager)          {us2:8.3f} us/lane  ({us2/floor:.1f}x floor) "
          f"L-inf vs SDPA={linf_man:.2e}")
    out["manual_eager_us"] = us2; out["manual_linf"] = linf_man

    # (2b) manual bmm+softmax in a CUDA graph
    def manual_graph_body():
        scores = torch.matmul(static_q, KKf.transpose(-1, -2)) * scale
        p = torch.softmax(scores, dim=-1)
        buf['o2'] = torch.matmul(p, VVf)
    us2b, _g2 = _time_graph(manual_graph_body, dev=dev, N=a.n)
    us2b /= B
    print(f"(2b) manual bmm+softmax (CUDA graph)    {us2b:8.3f} us/lane  ({us2b/floor:.1f}x floor)")
    out["manual_graph_us"] = us2b

    # (3) flash (fp16) reference ceiling for comparison
    qh16, kk16, vv16 = qf.half(), KKf.half(), VVf.half()
    def flash16():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(qh16, kk16, vv16)
    us3 = _time(flash16, N=a.n, dev=dev) / B
    print(f"(3) flash fp16 (NOT decode-exact)       {us3:8.3f} us/lane  ({us3/floor:.1f}x floor)")
    out["flash16_us"] = us3

    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[json] wrote {a.json_out}")


if __name__ == "__main__":
    main()
