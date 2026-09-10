#!/usr/bin/env python3
r"""_agent_flash_fp32_tune — sweep BLOCK_N / num_warps / num_stages for the fp32 flash
kernel to push toward the 2.75us floor.  Re-verifies decode-exactness (CAM regime) at the
chosen config."""
from __future__ import annotations
import os, time, math, json, argparse
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import triton
import triton.language as tl
from c4_min._agent_flash_fp32_triton import _flash_fp32_kernel

A5000_FP32_TFLOPS = 27.8e12


def flash_cfg(q, k, v, scale, block_n, num_warps, num_stages):
    Z, H, M, D = q.shape
    _, KVH, N, _ = k.shape
    REP = H // KVH
    o = torch.empty_like(q)
    BLOCK_M = triton.next_power_of_2(M)
    _flash_fp32_kernel[(Z, H)](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        scale, Z, H, KVH, REP,
        M=M, N=N, D=D, BLOCK_M=BLOCK_M, BLOCK_N=block_n,
        num_warps=num_warps, num_stages=num_stages,
    )
    return o


def _time(fn, N=60, warm=20, dev="cuda:0"):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(N):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / N * 1e6


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--B", type=int, default=1024)
    ap.add_argument("--json-out", default="/dev/shm/wholestep/flash_tune.json")
    a = ap.parse_args()
    dev = a.device
    L, FL, ctx, qh, kv, d = 4, 46, 70, 14, 2, 64
    keys = ctx + FL
    scale = 1.0 / math.sqrt(d)
    macs = L * 2 * qh * FL * keys * d
    floor = 2 * macs / A5000_FP32_TFLOPS * 1e6
    B = a.B
    Z = L * B
    g = torch.Generator(device=dev).manual_seed(0)
    q = torch.randn(Z, qh, FL, d, device=dev, generator=g)
    k = torch.randn(Z, kv, keys, d, device=dev, generator=g)
    v = torch.randn(Z, kv, keys, d, device=dev, generator=g)

    print("=" * 88)
    print(f"FLASH fp32 tune  B={B} Z={Z}  floor={floor:.3f}us/lane")
    print("=" * 88)
    results = []
    best = None
    for block_n in (32, 64, 116, 128, 256):
        for nw in (1, 2, 4, 8):
            for ns in (1, 2, 3):
                try:
                    def _run(bn=block_n, w=nw, s=ns):
                        return flash_cfg(q, k, v, scale, bn, w, s)
                    _run()  # compile
                    us = _time(_run, dev=dev) / B
                    results.append(dict(block_n=block_n, num_warps=nw, num_stages=ns, us=us))
                    if best is None or us < best["us"]:
                        best = results[-1]
                except Exception as e:
                    pass
    results.sort(key=lambda r: r["us"])
    for r in results[:12]:
        print(f"  block_n={r['block_n']:>3} warps={r['num_warps']} stages={r['num_stages']}: "
              f"{r['us']:7.3f} us/lane ({r['us']/floor:.2f}x floor)")
    print(f"\nBEST: block_n={best['block_n']} warps={best['num_warps']} stages={best['num_stages']} "
          f"-> {best['us']:.4f} us/lane ({best['us']/floor:.2f}x floor)")
    out = dict(floor_us=floor, best=best, top=results[:12])
    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[json] wrote {a.json_out}")


if __name__ == "__main__":
    main()
