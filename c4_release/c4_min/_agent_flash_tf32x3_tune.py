#!/usr/bin/env python3
r"""_agent_flash_tf32x3_tune — tune the DECODE-EXACT flash config (qk=tf32x3, pv=tf32)
across block_n / num_warps / num_stages / B to find the fastest decode-exact attention.
Re-verifies the CAM gate at the winner."""
from __future__ import annotations
import os, time, math, json, argparse
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from c4_min._agent_flash_fp32_triton import flash_fp32

A5000_FP32_TFLOPS = 27.8e12


def _time(fn, N=60, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(N):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / N * 1e6


@torch.no_grad()
def cam_check(dev, block_n, nw, ns, trials=6, G=8.0, B=512):
    L, qh, kv, FL, ctx, d = 4, 14, 2, 46, 70, 64
    keys = ctx + FL; rep = qh // kv
    torch.manual_seed(0)
    mx = 0.0; mm = 0; ck = 0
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
        of = flash_fp32(q, Kkv, Vkv, block_n=block_n, prec_qk="tf32x3", prec_pv="tf32",
                        num_warps=nw, num_stages=ns)
        mx = max(mx, float((of - ref).abs().max()))
        rf = of.round().clamp(0, 15); rr = ref.round().clamp(0, 15)
        frac = ref - ref.floor(); amb = (frac - 0.5).abs() < 1e-3
        mm += int(((rf != rr) & (~amb)).sum()); ck += int((~amb).sum())
    return mx, mm, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--json-out", default="/dev/shm/wholestep/flash_tf32x3_tune.json")
    a = ap.parse_args()
    dev = a.device
    L, FL, ctx, qh, kv, d = 4, 46, 70, 14, 2, 64
    keys = ctx + FL
    macs = L * 2 * qh * FL * keys * d
    floor = 2 * macs / A5000_FP32_TFLOPS * 1e6
    print("=" * 90)
    print(f"FLASH tf32x3-QK/tf32-PV tune (decode-exact)  floor={floor:.3f}us/lane")
    print("=" * 90)
    results = []
    for B in (512, 1024, 2048):
        Z = L * B
        g = torch.Generator(device=dev).manual_seed(0)
        q = torch.randn(Z, qh, FL, d, device=dev, generator=g)
        k = torch.randn(Z, kv, keys, d, device=dev, generator=g)
        v = torch.randn(Z, kv, keys, d, device=dev, generator=g)
        for block_n in (64, 116, 128, 256):
            for nw in (2, 4, 8):
                for ns in (1, 2, 3):
                    try:
                        def _run(bn=block_n, w=nw, s=ns):
                            return flash_fp32(q, k, v, block_n=bn, prec_qk="tf32x3",
                                              prec_pv="tf32", num_warps=w, num_stages=s)
                        with torch.no_grad():
                            _run()
                            us = _time(_run) / B
                        results.append(dict(B=B, block_n=block_n, nw=nw, ns=ns, us=us))
                    except Exception:
                        pass
        torch.cuda.empty_cache()
    results.sort(key=lambda r: r["us"])
    print("  top 10 configs:")
    for r in results[:10]:
        print(f"    B={r['B']:>5} block_n={r['block_n']:>3} warps={r['nw']} stages={r['ns']}: "
              f"{r['us']:7.3f} us/lane ({r['us']/floor:.2f}x floor)")
    best = results[0]
    # verify CAM gate at best
    mx, mm, ck = cam_check(dev, best["block_n"], best["nw"], best["ns"])
    de = (mx < 5e-3) and (mm == 0)
    print(f"\n  BEST: B={best['B']} block_n={best['block_n']} warps={best['nw']} stages={best['ns']} "
          f"-> {best['us']:.4f} us/lane ({best['us']/floor:.2f}x floor)")
    print(f"  CAM gate at best: L-inf={mx:.2e} reg-mm={mm}/{ck} -> "
          f"{'DECODE-EXACT ✓' if de else 'NOT decode-exact ✗'}")
    out = dict(floor_us=floor, best=best, best_decode_exact=de, best_cam_linf=mx,
               best_reg_mm=mm, top=results[:10])
    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[json] wrote {a.json_out}")


if __name__ == "__main__":
    main()
