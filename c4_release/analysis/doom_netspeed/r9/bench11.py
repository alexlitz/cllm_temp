"""(round 9) GPU-side bench of an evaluator on K chunks of the Doom stream from a seeded checkpoint: wall per chunk with
the predictions compared ON THE DEVICE (fdx.mismatch, as loop v4), per-kernel CUDA-event times for v11 (NS11_EVENTS=1).
*[draft -- AI-written, pending review]*

    bench11.py --seed $S/seed_e_fp32 --ev v11 --chunks 5 --chunk 8400000 --dev cuda:1 --repeat 3 [--torchprof]
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--ev", default="v11")
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=8_400_000)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--torchprof", action="store_true")
    a = ap.parse_args()
    import numpy as np
    import torch
    from c4_min.minparam_frames.doom_gpu import load_caches, make_runner
    from c4_min.minparam_frames.doom_run import build_net
    from c4_min.minparam_frames.fast_verify4 import fdx
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    toks = np.load(a.seed / f"tokens_{a.chunks}x{a.chunk}.npy").astype(np.uint16)
    spec, net = build_net("fp32")
    G = make_runner(net, a.dev, ev=a.ev)
    dev = G.dev
    ex = fdx()
    out = []
    for rep in range(a.repeat):
        load_caches(G, st["caches"])
        G.next_pos, G.n = st["next_pos"], st["n"]
        G._smax = {}
        if hasattr(G, "_ctx"):
            G._ctx = None
            G._anchor = None
        last = st["S"]["last"]
        n = 0
        k = 0
        mms = []
        torch.cuda.synchronize(dev)
        t0 = time.time()
        walls = []
        while n + a.chunk <= len(toks):
            tc = time.time()
            d = torch.from_numpy(toks[n:n + a.chunk].view(np.int16)).to(dev, non_blocking=True)
            inp = torch.empty(a.chunk, dtype=torch.int16, device=dev)
            inp[:1].fill_(last)
            inp[1:] = d[:-1]
            if a.torchprof and rep == a.repeat - 1 and k == 2:
                from torch.profiler import profile, ProfilerActivity
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
                    p = G.feed_chunk(inp, commit=False)
                    mm = torch.full((1,), a.chunk, dtype=torch.int64, device=dev)
                    ex.mismatch(p.contiguous(), d, mm)
                    G.commit_pending()
                    torch.cuda.synchronize(dev)
                (a.seed / f"torchprof11_{a.ev}.txt").write_text(pr.key_averages().table(sort_by="cuda_time_total", row_limit=60))
                pr.export_chrome_trace(str(a.seed / f"trace11_{a.ev}.json"))
            else:
                p = G.feed_chunk(inp, commit=False)
                mm = torch.full((1,), a.chunk, dtype=torch.int64, device=dev)
                ex.mismatch(p.contiguous(), d, mm)
                G.commit_pending()
            mms.append(mm)
            if k == 0 and getattr(G, "_prof11", None) is not None:
                torch.cuda.synchronize(dev)
                G._prof11.clear()            # (the first chunk runs v10's path: not profiled)
            last = int(toks[n + a.chunk - 1])
            n += a.chunk
            k += 1
            torch.cuda.synchronize(dev)
            walls.append(round(time.time() - tc, 4))
        torch.cuda.synchronize(dev)
        dt = time.time() - t0
        bad = [int(x.item()) for x in mms]
        r = dict(ev=a.ev, rep=rep, chunks=k, tokens=n, s=round(dt, 4), tok_s=round(n / dt), walls=walls,
                 mismatch=[b for b in bad if b != a.chunk], ns_per_step=round(dt / (n / 35) * 1e9, 1),
                 stats={kk: v for kk, v in G.stats.items() if kk.startswith(("v11", "safe", "v10_step"))},
                 peak_gib=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2))
        pf = getattr(G, "_prof11", None)
        if pf:
            r["prof11_ms_per_chunk"] = {kk: round(v * 1000 / max(k - 1, 1), 3) for kk, v in pf.items()}
            pf.clear()
        print(json.dumps(r), flush=True)
        out.append(r)


if __name__ == "__main__":
    main()
