#!/usr/bin/env python3
"""Round 8: the GPU's measured cost of the primitive operations the per-step floor is made of (one A5000):
random 8-byte gathers from a 2.1M-entry table (the memory cache's size), a sorted-array search (torch.searchsorted)
of N queries into it, and a streaming read+write of a row's bytes.  *[draft -- AI-written, pending review]*
    floor_bench.py --dev cuda:1"""
import argparse
import json

import torch


def timed(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:1")
    a = ap.parse_args()
    torch.cuda.set_device(a.dev)
    dev = a.dev
    out = {}
    n_tab, n_q = 2_142_752, 64_000_000
    tab = torch.randint(0, 1 << 40, (n_tab,), dtype=torch.int64, device=dev)
    idx = torch.randint(0, n_tab, (n_q,), dtype=torch.int64, device=dev)
    ms = timed(lambda: tab[idx])
    out["random_gather_ns"] = ms * 1e6 / n_q
    srt = torch.sort(tab).values
    q = torch.randint(0, 1 << 40, (8_000_000,), dtype=torch.int64, device=dev)
    ms = timed(lambda: torch.searchsorted(srt, q))
    out["sorted_search_2.1M_ns"] = ms * 1e6 / q.numel()
    big = torch.empty((8_400_000 * 16,), dtype=torch.float32, device=dev)
    ms = timed(lambda: big.mul_(1.0))
    out["stream_rw_GBps"] = 2 * big.numel() * 4 / (ms * 1e-3) / 1e9
    print(json.dumps({k: round(v, 3) for k, v in out.items()}))


if __name__ == "__main__":
    main()
