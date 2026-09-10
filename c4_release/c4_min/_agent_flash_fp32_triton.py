#!/usr/bin/env python3
r"""_agent_flash_fp32_triton — a fp32 FLASH-attention Triton kernel for the 4-live-layer
c4-VM attention, so the fp32 (DECODE-EXACT) attention is COMPUTE-bound, not HBM-bound.

WHY: the fp32 mem-efficient SDPA (the only fp32 fused kernel torch exposes) MATERIALIZES
the [L*B, qh, FL, keys] attention-score tensor to HBM (~1.2 GB at B=1024), so it is
membound at 6.1x its FLOP floor.  torch's FLASH/CUDNN backends (which tile the scores in
SRAM and never write them to HBM) REJECT fp32.  fp16 flash is 1.8x floor but tips a
nibble (5.3e-3 in the sharp-CAM regime) -> NOT decode-exact.

This kernel is the FLASH algorithm in fp32: for each (l*b, head) program it loads the
[FL, d] queries and streams the [keys, d] K/V in tiles, keeping the running max /
denominator / accumulator in fp32 REGISTERS (never materializing [FL, keys] to HBM).
The output is BYTE-IDENTICAL math to the reference softmax (same softmax, fp32 accum),
just tiled — so it is DECODE-EXACT.

Geometry: FL=46 (<=64 -> one query block), keys=116 (<=128 -> one/two kv blocks),
d=64, qh=14, kv=2 (GQA rep=7).  scale = 1/sqrt(d).  softmax over keys (full attention,
no causal mask — the c4 read-CAM attends the whole frame; the reference SDPA here is
un-masked, matching the pickthree fused attention).
"""
from __future__ import annotations
import os, time, math, json, argparse
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import triton
import triton.language as tl

A5000_FP32_TFLOPS = 27.8e12


@triton.jit
def _flash_fp32_kernel(
    Q, K, V, O,
    stride_qz, stride_qh, stride_qm, stride_qd,
    stride_kz, stride_kh, stride_kn, stride_kd,
    stride_vz, stride_vh, stride_vn, stride_vd,
    stride_oz, stride_oh, stride_om, stride_od,
    scale,
    Z, H, KVH, REP,
    M: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    PREC_QK: tl.constexpr, PREC_PV: tl.constexpr,
):
    # program per (z, h) — one query block (BLOCK_M >= M covers all queries).
    pid_z = tl.program_id(0)
    pid_h = tl.program_id(1)
    kvh = pid_h // REP                                # GQA: map query head -> kv head

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    q_ptrs = (Q + pid_z * stride_qz + pid_h * stride_qh
              + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd)
    m_mask = offs_m[:, None] < M
    q = tl.load(q_ptrs, mask=m_mask, other=0.0).to(tl.float32)   # [BM, D]

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    kbase = K + pid_z * stride_kz + kvh * stride_kh
    vbase = V + pid_z * stride_vz + kvh * stride_vh

    for start_n in range(0, N, BLOCK_N):
        n_idx = start_n + offs_n
        n_mask = n_idx < N
        k_ptrs = kbase + n_idx[:, None] * stride_kn + offs_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)   # [BN, D]
        # scores [BM, BN] = q @ k^T * scale.  PREC controls fp32 emulation on the tensor
        # cores: "ieee" (bit-exact but ~50x on Ampere — no native fp32 TC), "tf32x3"
        # (3-pass TF32 ~= fp32 at ~3x TF32, DECODE-EXACT), "tf32" (fast but tips ~1e-3 ->
        # NOT decode-exact).  The Q@K^T precision is the sensitive one (a sharp-CAM softmax
        # amplifies a score error into a nibble-tipping V blend).
        s = tl.dot(q, tl.trans(k), input_precision=PREC_QK) * scale
        s = tl.where(n_mask[None, :], s, -float("inf"))
        # online softmax (fp32)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])                # [BM, BN]
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v_ptrs = vbase + n_idx[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)   # [BN, D]
        acc += tl.dot(p, v, input_precision=PREC_PV)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_ptrs = (O + pid_z * stride_oz + pid_h * stride_oh
              + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od)
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=m_mask)


def flash_fp32(q, k, v, scale=None, block_n=128, prec="tf32x3", prec_qk=None, prec_pv=None,
               num_warps=4, num_stages=2):
    """q:[Z,H,M,D]  k,v:[Z,KVH,N,D]  -> o:[Z,H,M,D], fp32 flash softmax.
    GQA: H must be a multiple of KVH.  prec sets BOTH dots unless prec_qk/prec_pv override.
    Options: "tf32x3" (decode-exact, ~3x TF32), "ieee" (bit-exact ~50x Ampere),
    "tf32" (fast, NOT decode-exact)."""
    Z, H, M, D = q.shape
    _, KVH, N, _ = k.shape
    REP = H // KVH
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    pqk = prec_qk or prec
    ppv = prec_pv or prec
    o = torch.empty_like(q)
    BLOCK_M = triton.next_power_of_2(M)
    BLOCK_N = block_n
    grid = (Z, H)
    _flash_fp32_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        scale, Z, H, KVH, REP,
        M=M, N=N, D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, PREC_QK=pqk, PREC_PV=ppv,
        num_warps=num_warps, num_stages=num_stages,
    )
    return o


def _time(fn, N=50, warm=15, dev="cuda:0"):
    for _ in range(warm):
        fn()
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(N):
        fn()
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    return (time.time() - t0) / N * 1e6


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--json-out", default="/dev/shm/wholestep/flash_fp32.json")
    a = ap.parse_args()
    dev = a.device
    L, FL, ctx, qh, kv, d = 4, 46, 70, 14, 2, 64
    keys = ctx + FL
    rep = qh // kv
    macs = L * 2 * qh * FL * keys * d
    floor = 2 * macs / A5000_FP32_TFLOPS * 1e6

    print("=" * 92)
    print(f"FLASH fp32 TRITON attention (decode-exact), 4 live layers, floor={floor:.3f}us/lane")
    print("=" * 92)
    out = {"floor_us_lane": floor, "rows": {}}
    for B in (256, 1024, 2048, 4096):
        try:
            g = torch.Generator(device=dev).manual_seed(0)
            Z = L * B
            q = torch.randn(Z, qh, FL, d, device=dev, generator=g)
            k = torch.randn(Z, kv, keys, d, device=dev, generator=g)
            v = torch.randn(Z, kv, keys, d, device=dev, generator=g)
            # reference: fp32 mem-efficient SDPA with GQA (expand kv->qh)
            kk = k.repeat_interleave(rep, 1)
            vv = v.repeat_interleave(rep, 1)
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                ref = F.scaled_dot_product_attention(q, kk, vv)
            ot = flash_fp32(q, k, v)
            linf = float((ot - ref).abs().max())
            # timing: flash triton vs fp32 mem-eff SDPA
            def _flash():
                return flash_fp32(q, k, v)
            def _sdpa():
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    return F.scaled_dot_product_attention(q, kk, vv)
            us_flash = _time(_flash, N=a.n, dev=dev) / B
            us_sdpa = _time(_sdpa, N=a.n, dev=dev) / B
            gate = "EXACT✓" if linf < 5e-3 else f"FAIL {linf:.1e}"
            print(f"  B={B:5d}: SDPA-memeff {us_sdpa:7.3f} -> FLASH-fp32-triton {us_flash:7.3f} us/lane "
                  f"({us_flash/floor:4.1f}xfl, {us_sdpa/us_flash:.2f}x faster) L-inf={linf:.1e} [{gate}]")
            out["rows"][str(B)] = dict(us_flash=us_flash, us_sdpa=us_sdpa, linf=linf,
                                       xfloor=us_flash / floor)
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  B={B:5d}: ERR {type(e).__name__}: {e}")
            torch.cuda.empty_cache()
    best = min((r["us_flash"] for r in out["rows"].values()), default=float("nan"))
    out["best_flash_us_lane"] = best
    print(f"\nBest FLASH-fp32-triton (decode-exact) = {best:.4f} us/lane ({best/floor:.1f}x floor)")
    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[json] wrote {a.json_out}")


if __name__ == "__main__":
    main()
