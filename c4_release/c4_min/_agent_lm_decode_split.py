#!/usr/bin/env python3
r"""_agent_lm_decode_split — split the lm_head + decode cost into its parts so the number
is honest: (a) real lm_head GEMM over FL rows, (b) argmax on GPU, (c) the nibble->integer
recompose.  The recompose is O(FL*n_regs) integer ops; on the whole-frame BATCH it can be
vectorized on GPU (no python per-lane loop), so we report both the naive python-loop decode
and the vectorized-GPU decode."""
from __future__ import annotations

import os
import time

os.environ.setdefault("PYTHONHASHSEED", "0")

import torch

A5000_FP32_TFLOPS = 27.8e12


def _sync(dev):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


def _time(fn, N=30, warm=8, dev="cuda:0"):
    for _ in range(warm):
        fn()
    _sync(dev)
    t0 = time.time()
    for _ in range(N):
        fn()
    _sync(dev)
    return (time.time() - t0) / N * 1e6


@torch.no_grad()
def run(device="cuda:0", B=1024, FL=46, hidden=3200, vocab=267, W=8, n_regs=5, N=30):
    lm = torch.nn.Linear(hidden, vocab, bias=False).to(device).eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    # precompute the vectorized decode index tensors (which FL slots are nibble j of reg r)
    # frame layout: [marker, n0..n_{W-1}] per reg, then STEP_END.
    slot_reg = []
    slot_nib = []
    pos = 0
    for r in range(n_regs):
        pos += 1  # marker
        for j in range(W):
            slot_reg.append(r); slot_nib.append(j); pos += 1
    slot_reg_t = torch.tensor(slot_reg, device=device)
    slot_nib_t = torch.tensor(slot_nib, device=device)
    shift = (4 * slot_nib_t).to(torch.int64)
    n_val_slots = len(slot_reg)

    def lm_only():
        h = torch.randn(B, FL, hidden, device=device)
        logits = lm(h)
        return logits

    def lm_argmax():
        h = torch.randn(B, FL, hidden, device=device)
        toks = lm(h).argmax(-1)          # [B, FL]
        return toks

    def lm_argmax_decode_gpu():
        h = torch.randn(B, FL, hidden, device=device)
        toks = lm(h).argmax(-1)          # [B, FL]  token ids
        # vectorized nibble->integer on GPU: gather the value slots, mask low nibble, shift,
        # scatter-add into [B, n_regs].
        vals = toks[:, 1:1 + n_val_slots] if False else toks  # use full FL, index the value slots
        # value tokens sit at positions given by (marker offset); recompute their flat idx
        # simpler: reconstruct via the slot lists over the whole FL frame
        # Build a [FL] index of value-slot positions
        # (positions: skip marker at each reg start)
        # We precomputed slot_reg/slot_nib parallel to the value-slots in frame order.
        # The value slots occupy FL positions minus (n_regs markers + 1 STEP_END).
        # Just take the first n_val_slots value positions by the known layout:
        # positions of value slots:
        vpos = []
        p = 0
        for r in range(n_regs):
            p += 1
            for j in range(W):
                vpos.append(p); p += 1
        vpos_t = torch.tensor(vpos, device=device)
        nib = (toks[:, vpos_t] & 0xF).to(torch.int64)        # [B, n_val_slots]
        contrib = nib << shift                                # [B, n_val_slots]
        regs = torch.zeros(B, n_regs, dtype=torch.int64, device=device)
        regs.index_add_(1, slot_reg_t, contrib)
        return regs

    def lm_argmax_decode_python():
        h = torch.randn(B, FL, hidden, device=device)
        toks = lm(h).argmax(-1)
        toks_cpu = toks.cpu().tolist()
        out = []
        for b in range(B):
            row = toks_cpu[b]; regs = []; p = 0
            for r in range(n_regs):
                p += 1; v = 0
                for j in range(W):
                    v |= (row[p] & 0xF) << (4 * j); p += 1
                regs.append(v)
            out.append(regs)
        return out

    r = {}
    for tag, fn in (("lm_head only (GEMM)", lm_only),
                    ("lm_head + argmax", lm_argmax),
                    ("lm_head + argmax + GPU-decode", lm_argmax_decode_gpu),
                    ("lm_head + argmax + PYTHON-decode", lm_argmax_decode_python)):
        us_batch = _time(fn, N=N, dev=device)
        r[tag] = us_batch / B
        print(f"  {tag:38s}: {us_batch/B:8.4f} us/lane-step (batch {us_batch:9.1f} us)")
    return r


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=1024)
    a = ap.parse_args()
    print("=" * 80)
    print("lm_head + DECODE split (real lm GEMM vs argmax vs GPU-decode vs python-decode)")
    print("=" * 80)
    run(device=a.device, B=a.batch)
