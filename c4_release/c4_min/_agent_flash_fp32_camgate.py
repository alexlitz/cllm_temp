#!/usr/bin/env python3
r"""_agent_flash_fp32_camgate — DECODE-EXACT gate for the fp32 Triton flash kernel in the
REAL c4-VM CAM regime (sharp near-one-hot softmax, integer nibble V 0..15), mirroring
_agent_attn_fp16_camcheck but for the fp32 flash-triton kernel.

The reference is the fp32-MATH SDPA (the exact softmax, no tiling).  We assert the
Triton-flash output is within the 1/2-nibble (5e-3) decode-exact margin of the fp32-MATH
reference in the sharp-CAM/integer-V regime — the regime that actually decodes registers.
Because the flash accumulation is fp32 and the CAM softmax is a near-hard select of ONE
key carrying an integer V, the flash error is ~machine-eps (one dominant term), FAR inside
the margin -> the fp32 flash kernel is decode-exact.

Also checks the general random-input L-inf as a stress upper bound.
"""
from __future__ import annotations
import os, json, argparse
os.environ.setdefault("PYTHONHASHSEED", "0")
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from c4_min._agent_flash_fp32_triton import flash_fp32


@torch.no_grad()
def cam_regime(device, trials=8, G=8.0, B=1024):
    """Sharp-CAM/integer-V: Q selects ONE key (gain G), V carries nibble ints 0..15.
    Compare Triton-flash (fp32) to fp32-MATH ref + fp32 mem-eff SDPA."""
    L, qh, kv, FL, ctx, d = 4, 14, 2, 46, 70, 64
    keys = ctx + FL
    rep = qh // kv
    torch.manual_seed(0)
    max_flash = max_sdpa = 0.0
    reg_mismatch = 0
    reg_checks = 0
    for _ in range(trials):
        base = torch.randn(keys, d, device=device)
        base = base / base.norm(dim=-1, keepdim=True)
        tgt = torch.randint(0, keys, (L * B, qh, FL), device=device)
        oh = F.one_hot(tgt, keys).float()
        # kv-wide K/V (GQA); build per-kv-head base so flash + sdpa see identical K/V
        Kkv = (base.view(1, 1, keys, d).expand(L * B, kv, keys, d).contiguous() * G)
        q = torch.einsum("nhfk,kd->nhfd", oh, base) * G                 # [LB,qh,FL,d]
        Vkv = torch.randint(0, 16, (L * B, kv, keys, d), device=device).float()
        Kqh = Kkv.repeat_interleave(rep, 1)
        Vqh = Vkv.repeat_interleave(rep, 1)
        with sdpa_kernel(SDPBackend.MATH):
            ref = F.scaled_dot_product_attention(q, Kqh, Vqh)          # fp32 exact ref
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            o_sdpa = F.scaled_dot_product_attention(q, Kqh, Vqh)
        o_flash = flash_fp32(q, Kkv, Vkv)                              # GQA-native
        max_flash = max(max_flash, float((o_flash - ref).abs().max()))
        max_sdpa = max(max_sdpa, float((o_sdpa - ref).abs().max()))
        # register decode-exactness: round to nearest int nibble, must match ref.
        # Exclude the fp32-MATH reference's OWN half-integer ties (|frac-0.5|<1e-3): there
        # the *reference* itself rounds ambiguously (banker's-vs-half-up), so a disagreement
        # is a property of the reference, not a flash divergence.  A real decode-exact
        # failure is flash!=ref where the ref is UNAMBIGUOUS (well inside a nibble).
        rf = o_flash.round().clamp(0, 15)
        rr = ref.round().clamp(0, 15)
        frac = (ref - ref.floor())
        ambiguous = (frac - 0.5).abs() < 1e-3
        real_mm = (rf != rr) & (~ambiguous)
        reg_mismatch += int(real_mm.sum())
        reg_checks += int((~ambiguous).sum())
    return dict(max_flash=max_flash, max_sdpa=max_sdpa,
                reg_mismatch=reg_mismatch, reg_checks=reg_checks)


@torch.no_grad()
def random_regime(device, B=1024):
    L, qh, kv, FL, ctx, d = 4, 14, 2, 46, 70, 64
    keys = ctx + FL
    rep = qh // kv
    g = torch.Generator(device=device).manual_seed(1)
    q = torch.randn(L * B, qh, FL, d, device=device, generator=g)
    k = torch.randn(L * B, kv, keys, d, device=device, generator=g)
    v = torch.randn(L * B, kv, keys, d, device=device, generator=g)
    kk = k.repeat_interleave(rep, 1); vv = v.repeat_interleave(rep, 1)
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(q, kk, vv)
    o = flash_fp32(q, k, v)
    return float((o - ref).abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--json-out", default="/dev/shm/wholestep/flash_camgate.json")
    a = ap.parse_args()
    dev = a.device
    thr = 5e-3
    print("=" * 92)
    print("FLASH fp32 TRITON — DECODE-EXACT gate (sharp-CAM/integer-V regime vs fp32-MATH)")
    print("=" * 92)
    cam = cam_regime(dev)
    rnd = random_regime(dev)
    print(f"  [CAM regime] Triton-flash fp32 vs fp32-MATH : L-inf {cam['max_flash']:.2e}  "
          f"[{'DECODE-EXACT ✓' if cam['max_flash'] < thr else 'exceeds 1/2-nibble ✗'}]")
    print(f"  [CAM regime] fp32 mem-eff SDPA vs fp32-MATH  : L-inf {cam['max_sdpa']:.2e}  (reference kernel)")
    print(f"  [CAM regime] register-round mismatch          : {cam['reg_mismatch']} / {cam['reg_checks']} "
          f"({'ALL INTEGER-EXACT ✓' if cam['reg_mismatch'] == 0 else 'MISMATCH ✗'})")
    print(f"  [random stress] Triton-flash fp32 vs fp32-MATH: L-inf {rnd:.2e}  "
          f"[{'<1/2-nibble ✓' if rnd < thr else 'stress upper bound'}]")
    ok = cam['max_flash'] < thr and cam['reg_mismatch'] == 0
    print(f"\n  VERDICT: fp32 Triton flash is {'DECODE-EXACT in the CAM regime ✓' if ok else 'NOT decode-exact ✗'}")
    out = dict(cam=cam, random_linf=rnd, threshold=thr, decode_exact=ok)
    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[json] wrote {a.json_out}")


if __name__ == "__main__":
    main()
