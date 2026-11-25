"""Exhaustive check of the CIF elementwise-implementation assumptions (A3 rsqrt, A4 exp,
A5 silu, A6 cos/sin) for torch on one device, over EVERY float32 input in the stated range
(all 2^32 bit patterns are enumerated in chunks; NaN/inf patterns skipped), and the
angle table actually used (pos 0..32767 x 32 frequencies).

  python3 cif_impl_check.py --device cpu|cuda [--fn rsqrt,exp,silu,trig,softmax]

Reference values are float64 numpy (error << 2^-40 relative, far below the checked bounds).
The `softmax` item is a TEST of A4's exact-one-hot property on hard rows (random battery),
reported separately; it does not affect the exhaustive verdict of the other items.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cif05b as C  # noqa: E402


def chunks(step=1 << 24):
    for s in range(0, 1 << 32, step):
        b = torch.arange(s, s + step, dtype=torch.int64)
        b = torch.where(b >= 1 << 31, b - (1 << 32), b).to(torch.int32)
        x = b.view(torch.float32)
        x = x[torch.isfinite(x)]
        yield s, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fn", default="rsqrt,exp,silu,trig,softmax")
    ap.add_argument("--quick", action="store_true", help="one chunk in 64 (smoke only; prints INCONCLUSIVE)")
    ap.add_argument("--shard", default="0/1", help="i/n: input chunks k (2^24 bit patterns each) with k % n == i")
    a = ap.parse_args()
    torch.set_num_threads(2)
    dev = a.device
    fns = a.fn.split(",")
    res = {f: dict(checked=0, bad=0, first=None, worst=0.0) for f in fns}
    t0 = time.time()

    def rec(f, mask, x, got, want, err):
        n = int(mask.sum())
        res[f]["bad"] += n
        if n and res[f]["first"] is None:
            i = int(np.nonzero(mask)[0][0])
            res[f]["first"] = dict(x=float(x[i]), got=float(got[i]), want=float(want[i]))
        if len(err):
            res[f]["worst"] = max(res[f]["worst"], float(np.max(err)))

    for k, (s, xt_cpu) in enumerate(chunks()):
        if a.quick and k % 64:
            continue
        si, sn = map(int, a.shard.split("/"))
        if k % sn != si:
            continue
        xt = xt_cpu.to(dev)
        x64 = xt_cpu.double()
        if "rsqrt" in fns:
            m = xt_cpu > 0
            got = torch.rsqrt(xt[m.to(dev)]).cpu().double()
            xx = x64[m]
            want = 1.0 / torch.sqrt(xx)
            ok_fin = want < 3.4e38
            rel = (got - want).abs() / want
            bad = ok_fin & ~(rel <= C.EPS_RS)
            e = torch.log2(xx)
            pow4 = (e == e.round()) & (e.round() % 2 == 0)
            bad |= pow4 & (got != want)
            rec("rsqrt", bad.numpy(), xx.numpy(), got.numpy(), want.numpy(), rel[ok_fin].numpy())
            res["rsqrt"]["checked"] += int(m.sum())
        if "exp" in fns:
            got = torch.exp(xt).cpu().double()
            want = torch.exp(x64)
            normal = (want >= 2.0 ** -126) & (want <= 3.4e38)
            sub = want < 2.0 ** -126
            err_rel = torch.where(normal, (got - want).abs() / torch.where(want > 0, want, torch.ones_like(want)), torch.zeros_like(want))
            bad = (normal & ~(err_rel <= C.EPS_EXP)) | (sub & ~((got - want).abs() <= 2.0 ** -149 + C.EPS_EXP * want))
            bad |= (x64 == 0) & (got != 1.0)
            rec("exp", bad.numpy(), x64.numpy(), got.numpy(), want.numpy(), err_rel[normal].numpy())
            res["exp"]["checked"] += len(x64)
        if "silu" in fns:
            got = torch.nn.functional.silu(xt).cpu().double()
            want = x64 / (1.0 + torch.exp(-x64))
            want = torch.nan_to_num(want, nan=0.0)
            big = x64 >= 32
            neg = x64 <= -80          # A5 (widened): any value in [want(1+eps) - 2^-149, 0]
            mid = ~big & ~neg
            err = (got - want).abs()
            bad = (big & (got != x64)) | (neg & ~((got <= 0) & (got >= want * (1 + C.EPS_SILU) - 2.0 ** -149)))
            bad |= mid & ~(err <= C.EPS_SILU * want.abs() + 2.0 ** -149)
            sel = mid & (want.abs() > 1e-30)
            rec("silu", bad.numpy(), x64.numpy(), got.numpy(), want.numpy(), (err[sel] / want[sel].abs()).numpy())
            res["silu"]["checked"] += len(x64)
    if "trig" in fns and a.shard.split("/")[0] == "0":
        cif_inv = C.CIF._hf_inv_freq()
        tinv = (1.0 / (1e6 ** (torch.arange(0, 64, 2, dtype=torch.int64).to(torch.float) / 64))).to(dev)
        assert np.array_equal(tinv.cpu().numpy().astype(np.float64), cif_inv), "inv_freq table differs on this device"
        pos = torch.arange(0, 32768, dtype=torch.float32, device=dev)
        ang = pos[:, None] * tinv[None, :]
        ang_np = (np.arange(32768, dtype=np.float32)[:, None] * cif_inv.astype(np.float32)[None, :]).astype(np.float32)
        assert np.array_equal(ang.cpu().numpy(), ang_np), "angle table differs (A6)"
        a64 = ang_np.astype(np.float64)
        for nm, f, g in (("cos", torch.cos, np.cos), ("sin", torch.sin, np.sin)):
            got = f(ang).cpu().numpy().astype(np.float64)
            err = np.abs(got - g(a64))
            res.setdefault("trig", dict(checked=0, bad=0, first=None, worst=0.0))
            rec("trig", err > C.EPS_TRIG, a64.ravel(), got.ravel(), g(a64).ravel(), err.ravel())
            res["trig"]["checked"] += err.size
    soft = None
    if "softmax" in fns and a.shard.split("/")[0] == "0":
        g = torch.Generator().manual_seed(0)
        bad = 0
        n = 0
        for T in (2, 7, 64, 513, 4096):
            for _ in range(200):
                sc = torch.randn(T, generator=g, dtype=torch.float32) * 1e6
                j = int(torch.randint(0, T, (1,), generator=g))
                sc[j] = sc.max() + 104.0 + float(torch.rand(1, generator=g)) * 1e5
                v = torch.randn(T, 64, generator=g)
                w = torch.softmax(sc.to(dev), -1)
                o = torch.nn.functional.scaled_dot_product_attention(
                    torch.ones(1, 1, 1, 1, device=dev), torch.ones(1, 1, T, 1, device=dev),
                    v.to(dev)[None, None], attn_mask=sc.to(dev)[None, None, None]).cpu()[0, 0, 0]
                n += 1
                bad += int(not (float(w[j]) == 1.0 and torch.equal(o, v[j])))
        soft = dict(test="battery (not exhaustive): hard rows give softmax weight exactly 1 and SDPA output exactly v_target",
                    cases=n, bad=bad)
        res.pop("softmax", None)
    out = dict(device=dev, torch=torch.__version__, seconds=round(time.time() - t0, 1), results=res, softmax_test=soft,
               eps=dict(EPS_RS=C.EPS_RS, EPS_EXP=C.EPS_EXP, EPS_SILU=C.EPS_SILU, EPS_TRIG=C.EPS_TRIG))
    import json
    p = HERE / "results" / f"cif_impl_{dev.replace(':', '')}{'_quick' if a.quick else ''}_{a.shard.replace('/', 'of')}.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    nbad = sum(r["bad"] for r in res.values())
    if nbad:
        print(f"PROOF_RESULT: REFUTED implementation assumption violated on {dev}: "
              + "; ".join(f"{k}: {r['bad']} (first {r['first']})" for k, r in res.items() if r["bad"]))
        sys.exit(1)
    if a.quick:
        print("PROOF_RESULT: INCONCLUSIVE quick mode (1/64 of the inputs)")
        sys.exit(2)
    print(f"PROOF_RESULT: PROVEN [shard {a.shard} of the 256 input chunks; trig/softmax only in shard 0] torch {torch.__version__} on {dev}: A3 rsqrt (all {res.get('rsqrt', {}).get('checked')} positive finite fp32), "
          f"A4 exp, A5 silu (all finite fp32), A6 cos/sin (all 32768x32 angles) within the CIF bounds"
          + (f"; softmax one-hot TEST {soft['cases'] - soft['bad']}/{soft['cases']}" if soft else ""))


if __name__ == "__main__":
    main()
