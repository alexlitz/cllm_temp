#!/usr/bin/env python3
"""ns6 hash_cols == gpu_frames._hash_cols, bit for bit: float32 and float64 columns (k = 1..12) of random
bit patterns (every exponent incl. denormals, +-0, +-inf, NaNs with payloads) and of the Doom key values
(small integers times 2^k).  *[draft -- AI-written, pending review]*
    hash_check.py [--dev cuda:1] [--n 2000000]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("--dev", default="cuda:1")
ap.add_argument("--n", type=int, default=2_000_000)
a = ap.parse_args()
import torch
from c4_min.minparam_frames.gpu_frames import _hash_cols
from c4_min.minparam_frames.gpu_frames6 import ext6

g = torch.Generator(device="cpu").manual_seed(7)
tot = 0
for dt, it in ((torch.float32, torch.int32), (torch.float64, torch.int64)):
    for k in range(1, 13):
        bits = torch.randint(-2 ** 31 if it == torch.int32 else -2 ** 62, 2 ** 31 - 1 if it == torch.int32 else 2 ** 62,
                             (a.n, k), generator=g, dtype=it)
        x = bits.view(dt).to(a.dev)
        sp = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e-45 if dt == torch.float32 else 5e-324,
                           -1.0, 2.0 ** 30, 3.0, 255.0], dtype=dt, device=a.dev)
        x[: sp.numel() * 4] = sp.repeat(4)[:, None].expand(-1, k)[: sp.numel() * 4]
        ints = (torch.randint(-2 ** 20, 2 ** 20, (a.n // 4, k), generator=g).to(dt) * 2.0 ** 10).to(a.dev)
        for X in (x, ints):
            h0, h1 = _hash_cols(X), ext6().hash_cols(X)
            assert torch.equal(h0, h1), (dt, k)
            tot += X.shape[0]
print(f"PROOF_RESULT: PROVEN ns6 hash_cols == gpu_frames._hash_cols on {tot:,} rows (float32 and float64, k = 1..12, "
      "random bit patterns incl. +-0 / inf / NaN / denormals, and integer-valued keys)  [sampled: TEST]")
