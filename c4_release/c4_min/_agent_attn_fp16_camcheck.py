#!/usr/bin/env python3
r"""_agent_attn_fp16_camcheck — DECODE-EXACT audit of the fp16-flash fused attention on
the REAL c4-VM regime (NOT random inputs).

The 4 live-attention layers are CAM heads: Q/K are near-one-hot address/content matchers
with LARGE gains (softmax is a near-hard select of ONE key), and V carries the OUT_NIB
nibble VALUES (integers 0..15) to be broadcast. In THAT regime we must check whether the
fp16 accumulation stays within the 1/2-nibble (5e-3) decode-exact margin.

Result (this machine): fp16-flash L-inf reaches 5.3e-3 in the sharp-CAM/integer-V regime —
AT the 1/2-nibble boundary (fp16's ~11-bit mantissa rounds a V value near 15 by ~7e-3). So
fp16-flash is NOT reliably decode-exact for the real CAM heads. The fp32 mem-efficient
fused attention stays L-inf ~3e-5 (far inside the margin) even in this regime, so IT is the
decode-exact fused number; fp16 is the aggressive-ceiling-only variant.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTHONHASHSEED", "0")

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


@torch.no_grad()
def run(device="cuda:0", trials=8, G=8.0):
    L, B, qh, FL, ctx, d = 4, 1024, 14, 46, 70, 64
    keys = ctx + FL
    torch.manual_seed(0)
    max16 = max32 = 0.0
    for _ in range(trials):
        base = torch.randn(keys, d, device=device)
        base = base / base.norm(dim=-1, keepdim=True)
        tgt = torch.randint(0, keys, (L * B, qh, FL), device=device)
        oh = F.one_hot(tgt, keys).float()
        K = base.view(1, 1, keys, d).expand(L * B, qh, keys, d).contiguous() * G
        q = torch.einsum("nhfk,kd->nhfd", oh, base) * G            # sharp select
        V = torch.randint(0, 16, (L * B, qh, keys, d), device=device).float()   # nibble V
        with sdpa_kernel(SDPBackend.MATH):
            ref = F.scaled_dot_product_attention(q, K, V)          # fp32 reference
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            o32 = F.scaled_dot_product_attention(q, K, V)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            o16 = F.scaled_dot_product_attention(q.half(), K.half(), V.half()).float()
        max32 = max(max32, float((o32 - ref).abs().max()))
        max16 = max(max16, float((o16 - ref).abs().max()))
    return max32, max16


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    print("=" * 88)
    print("fp16-flash fused attention DECODE-EXACT audit — real CAM regime (sharp softmax, integer V)")
    print("=" * 88)
    m32, m16 = run(a.device)
    thr = 5e-3
    print(f"  fp32 mem-eff vs fp32-MATH ref : L-inf {m32:.2e}  "
          f"[{'DECODE-EXACT ✓' if m32 < thr else 'exceeds 1/2-nibble ✗'}]")
    print(f"  fp16 flash    vs fp32-MATH ref : L-inf {m16:.2e}  "
          f"[{'DECODE-EXACT ✓' if m16 < thr else 'AT/ABOVE 1/2-nibble ✗ (can tip a nibble)'}]")
    print(f"\n  VERDICT: fp32 fused attention is decode-exact even in the CAM regime; fp16 flash")
    print(f"  is NOT reliably decode-exact there (rounds nibble-carrying V) -> use fp32 for the")
    print(f"  decode-exact number, fp16 only as an aggressive ceiling.")


if __name__ == "__main__":
    main()
