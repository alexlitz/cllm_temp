#!/usr/bin/env python3
r"""_agent_flash_prec_sweep — speed + CAM-regime decode-exactness for the flash kernel
across precisions: ieee (bit-exact, slow), tf32x3 (fp32-emulated 3-pass), tf32 (fast).
Finds the FASTEST precision that is DECODE-EXACT (CAM regime L-inf < 5e-3, 0 register
mismatches).  A5000 has no native fp32 tensor path -> ieee is ~50x; tf32x3 is the
decode-exact sweet spot if it clears the CAM gate."""
from __future__ import annotations
import os, time, math, json, argparse
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from c4_min._agent_flash_fp32_triton import flash_fp32

A5000_FP32_TFLOPS = 27.8e12


def _time(fn, N=50, warm=15):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(N):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / N * 1e6


@torch.no_grad()
def cam_gate(dev, prec_qk, prec_pv, trials=8, G=8.0, B=1024):
    L, qh, kv, FL, ctx, d = 4, 14, 2, 46, 70, 64
    keys = ctx + FL; rep = qh // kv
    torch.manual_seed(0)
    max_flash = 0.0; reg_mm = 0; reg_ck = 0
    for _ in range(trials):
        base = torch.randn(keys, d, device=dev); base = base / base.norm(dim=-1, keepdim=True)
        tgt = torch.randint(0, keys, (L * B, qh, FL), device=dev)
        oh = F.one_hot(tgt, keys).float()
        Kkv = base.view(1, 1, keys, d).expand(L * B, kv, keys, d).contiguous() * G
        q = torch.einsum("nhfk,kd->nhfd", oh, base) * G
        Vkv = torch.randint(0, 16, (L * B, kv, keys, d), device=dev).float()
        Kqh = Kkv.repeat_interleave(rep, 1); Vqh = Vkv.repeat_interleave(rep, 1)
        with sdpa_kernel(SDPBackend.MATH):
            ref = F.scaled_dot_product_attention(q, Kqh, Vqh)
        of = flash_fp32(q, Kkv, Vkv, prec_qk=prec_qk, prec_pv=prec_pv)
        max_flash = max(max_flash, float((of - ref).abs().max()))
        rf = of.round().clamp(0, 15); rr = ref.round().clamp(0, 15)
        frac = ref - ref.floor(); amb = (frac - 0.5).abs() < 1e-3
        reg_mm += int(((rf != rr) & (~amb)).sum()); reg_ck += int((~amb).sum())
    return max_flash, reg_mm, reg_ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--json-out", default="/dev/shm/wholestep/flash_prec_sweep.json")
    a = ap.parse_args()
    dev = a.device
    L, FL, ctx, qh, kv, d = 4, 46, 70, 14, 2, 64
    keys = ctx + FL
    macs = L * 2 * qh * FL * keys * d
    floor = 2 * macs / A5000_FP32_TFLOPS * 1e6
    thr = 5e-3
    print("=" * 96)
    print(f"FLASH precision sweep  floor={floor:.3f}us/lane  (decode-exact gate: CAM L-inf<{thr}, 0 reg-mm)")
    print("=" * 96)
    out = {"floor_us": floor, "precisions": {}}
    # (qk, pv) combos: which dot needs the precision?
    combos = [("tf32", "tf32"), ("tf32x3", "tf32"), ("tf32", "tf32x3"),
              ("tf32x3", "tf32x3"), ("ieee", "ieee")]
    for prec_qk, prec_pv in combos:
        tag = f"qk={prec_qk},pv={prec_pv}"
        B = 1024; Z = L * B
        g = torch.Generator(device=dev).manual_seed(0)
        q = torch.randn(Z, qh, FL, d, device=dev, generator=g)
        k = torch.randn(Z, kv, keys, d, device=dev, generator=g)
        v = torch.randn(Z, kv, keys, d, device=dev, generator=g)
        with torch.no_grad():
            us = _time(lambda: flash_fp32(q, k, v, prec_qk=prec_qk, prec_pv=prec_pv)) / B
        linf, reg_mm, reg_ck = cam_gate(dev, prec_qk, prec_pv)
        de = (linf < thr) and (reg_mm == 0)
        print(f"  {tag:<25} {us:8.3f} us/lane ({us/floor:5.1f}xfl)  CAM L-inf={linf:.2e}  "
              f"reg-mm={reg_mm}/{reg_ck}  -> {'DECODE-EXACT ✓' if de else 'NOT decode-exact ✗'}")
        out["precisions"][tag] = dict(us=us, xfloor=us / floor, cam_linf=linf,
                                      reg_mm=reg_mm, reg_ck=reg_ck, decode_exact=de)
        torch.cuda.empty_cache()
    # pick fastest decode-exact
    de_precs = [(p, v["us"]) for p, v in out["precisions"].items() if v["decode_exact"]]
    if de_precs:
        best = min(de_precs, key=lambda x: x[1])
        print(f"\n  FASTEST decode-exact precision: {best[0]} @ {best[1]:.3f} us/lane "
              f"({best[1]/floor:.1f}x floor)")
        out["best_decode_exact"] = dict(prec=best[0], us=best[1])
    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[json] wrote {a.json_out}")


if __name__ == "__main__":
    main()
