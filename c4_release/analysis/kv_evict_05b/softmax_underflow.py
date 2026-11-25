#!/usr/bin/env python3
"""Exhaustive check of the softmax underflow threshold used by the eviction proof.

Claim: for every finite float32 x in [-FLT_MAX, -T] (T = THRESH nats, down to -FLT_MAX), torch.softmax over a
row whose maximum is 0 gives the x entry weight exactly +0.0, for row lengths 2 and 37
(scalar tail and vectorised body of the CPU kernel), on this device.  The row in which an
evicted entry sits always contains its dominator (score >= x + T), so after the kernel
subtracts the row max, the evicted entry's argument is <= -T and its weight is exactly 0.
Every float32 in the range is tested (no sampling): the bit patterns are enumerated.

Also checks torch.exp itself on the same set.
    python3 softmax_underflow.py [--device cpu|cuda] [--thresh 104]
"""
import argparse, sys
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--thresh', type=float, default=104.0)
    ap.add_argument('--chunk', type=int, default=1 << 22)
    a = ap.parse_args()
    torch.set_num_threads(2)
    lo_bits = np.float32(-a.thresh).view(np.uint32)          # negative floats: larger |x| = larger bits
    hi_bits = np.uint32(0xFF7FFFFF)                          # -FLT_MAX
    assert hi_bits > lo_bits
    n = int(hi_bits - lo_bits + 1)
    bad = 0
    checked = 0
    for s in range(int(lo_bits), int(hi_bits) + 1, a.chunk):
        e = min(int(hi_bits) + 1, s + a.chunk)
        x = torch.from_numpy(np.arange(s, e, dtype=np.uint64).astype(np.uint32).view(np.float32)).to(a.device)
        assert float(x.max()) <= -a.thresh
        if (torch.exp(x) != 0).any():
            bad += int((torch.exp(x) != 0).sum())
        # length-2 rows [0, x]
        r2 = torch.stack([torch.zeros_like(x), x], 1)
        w2 = torch.softmax(r2, dim=1)
        bad += int((w2[:, 1] != 0).sum()) + int((w2[:, 0] != 1).sum())
        # length-37 rows: the max (0) first, x in every other slot, so both the vectorised
        # body and the scalar tail of the kernel see it
        m = x.numel() // 36 * 36
        if m:
            r = x[:m].view(-1, 36)
            r37 = torch.cat([torch.zeros(r.shape[0], 1, device=x.device), r], 1)
            w37 = torch.softmax(r37, dim=1)
            bad += int((w37[:, 1:] != 0).sum()) + int((w37[:, 0] != 1).sum())
            # and along dim 0 (the lean runner's softmax is over dim=1 of [B,T,m])
            w37t = torch.softmax(r37.t().contiguous(), dim=0)
            bad += int((w37t[1:] != 0).sum())
        checked += e - s
    assert checked == n
    if bad:
        print(f'PROOF_RESULT: REFUTED {bad} float32 values x <= -{a.thresh} get non-zero softmax weight on {a.device}')
        return 1
    print(f'PROOF_RESULT: PROVEN every float32 x in [-FLT_MAX, -{a.thresh}] ({n} values) gets weight exactly 0 '
          f'from torch.softmax (rows of 2 and 37, both dims) and exp(x) == 0 on {a.device}, torch {torch.__version__}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
