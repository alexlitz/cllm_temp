"""(round 13, GPU TEST) the summation order of v2's sink cell on this box.  *[draft -- AI-written, pending review]*

gpu_frames2._ffn evaluates a sink cell as  h = exp(-m) / (exp(-m) + torch.exp(lg - m).sum(dim=0))  with lg of shape
(8 keys, n step rows of the chunk) on the device.  gen11's inline sink cell must add the 8 terms in the same order.
This test compares torch's CUDA result with three candidate orders, per n:
  seq   ((((((x0 + x1) + x2) + x3) + x4) + x5) + x6) + x7
  vt4   four running sums over j mod 4, each started at 0, combined left to right:
        (((0 + x0) + x4) + ((0 + x1) + x5)) + ((0 + x2) + x6)) + ((0 + x3) + x7)
        (aten/src/ATen/native/cuda/Reduce.cuh thread_reduce_impl with vt0 = 4)
  pair  ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
Finding (torch 2.10, CUDA, RTX A5000; float64): vt4 for every n >= 2; for n == 1 (one step row in the chunk) torch
takes another path and NONE of the three matches on every trial -- v2's own bits of the sink lanes therefore depend on
whether a chunk holds one step row or more (the rounded quotient does not: proofs/check_recip.py, any order).  gen11
generates vt4; netspeed_gate11.compare references the sink-order lanes of a single-step-row chunk to v2 with a
multi-step chunk.

    python sink_order.py [--dev cuda:0] [--out x.json]
"""
import argparse
import json

import torch


def cands(x):
    z = torch.zeros(x.shape[1], dtype=x.dtype)
    s = z.clone()
    for j in range(8):
        s = s + x[j]
    v = [z.clone() for _ in range(4)]
    for j in range(8):
        v[j % 4] = v[j % 4] + x[j]
    return dict(seq=s, vt4=((v[0] + v[1]) + v[2]) + v[3],
                pair=((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    rec = {}
    for dt in (torch.float64, torch.float32):
        for n in (1, 2, 3, 8, 31, 240, 4096, 480000):
            trials = 3000 if n == 1 else (200 if n < 100 else 5)
            mism = dict(seq=0, vt4=0, pair=0)
            tot = 0
            for _ in range(trials):
                lg = torch.rand(8, n, dtype=dt) * 40 - 30
                m = torch.clamp(lg.max(dim=0).values, min=0.0)
                e = torch.exp((lg - m.unsqueeze(0)).to(a.dev))        # (the device's exp, as v2)
                g = e.sum(dim=0).cpu()
                c = cands(e.cpu())
                tot += n
                for k, v in c.items():
                    mism[k] += int((v != g).sum())
            rec[f"{str(dt).split('.')[-1]} n={n}"] = dict(values=tot, mismatches=mism)
            print(str(dt).split(".")[-1], "n", n, "values", tot, "mismatches", mism, flush=True)
    ok = all(v["mismatches"]["vt4"] == 0 for k, v in rec.items() if k.startswith("float64") and not k.endswith("n=1"))
    one = rec["float64 n=1"]["mismatches"]
    if a.out:
        json.dump(rec, open(a.out, "w"), indent=1)
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + "(TEST, sampled) torch's CUDA sum over 8 float64 keys == "
          "the vt4 order on every sampled value for n in {2, 3, 8, 31, 240, 4096, 480000} step rows; for n = 1 it is another "
          f"order (mismatches over 3000 trials: vt4 {one['vt4']}, seq {one['seq']}, pair {one['pair']})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
