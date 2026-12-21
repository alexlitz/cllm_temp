#!/usr/bin/env python3
"""Round 8 development check: the same Doom chunks through v9 and v10 (fresh runners from the same seed); every
prediction compared with the draft and with v9's, every cache's canonical entries compared after every commit.
*[draft -- AI-written, pending review]*

    ab10.py --seed $S/seed_e_fp32 --chunks 2 --chunk 8400000 --dev cuda:1 [--time]
"""
import argparse
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def caches_equal(A, B):
    from c4_min.minparam_frames.doom_gpu import unique_caches
    import torch
    bad = []
    for ca, cb in zip(unique_caches(A), unique_caches(B)):
        for f in ("pos", "K", "V"):
            x, y = getattr(ca, f), getattr(cb, f)
            if x.shape != y.shape or not bool(torch.equal(x, y)):
                bad.append((f, tuple(x.shape), tuple(y.shape)))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=8_400_000)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--time", action="store_true", help="v10 alone, timed (no v9)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--ev", default="v10")
    a = ap.parse_args()
    import numpy as np
    import torch
    from c4_min.minparam_frames.doom_gpu import load_caches, make_runner
    from c4_min.minparam_frames.doom_run import build_net
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    tokf = a.seed / f"tokens_5x{a.chunk}.npy"
    toks = np.load(tokf).astype(np.uint16)
    spec, net = build_net(a.kind)
    t0 = time.time()
    R10 = make_runner(net, a.dev, ev=a.ev)
    print("v10 runner", round(time.time() - t0, 1), "s", {k: v for k, v in R10.stats.items() if "v10" in k}, flush=True)
    runners = [("v10", R10)]
    if not a.time:
        runners.append(("v9", make_runner(net, a.dev, ev="v9")))
    for rep in range(a.reps if a.time else 1):
        for name, R in runners:
            load_caches(R, st["caches"])
            R.next_pos, R.n = st["next_pos"], st["n"]
        last = st["S"]["last"]
        n = 0
        for k in range(a.chunks):
            d = toks[n:n + a.chunk - 1]
            inp = np.concatenate([np.asarray([last], toks.dtype), d])
            want = toks[n:n + a.chunk].astype(np.int64)
            P = {}
            for name, R in runners:
                torch.cuda.synchronize(R.dev)
                t = time.time()
                p = R.feed_chunk(inp, commit=False)
                R.commit_pending()
                torch.cuda.synchronize(R.dev)
                dt = time.time() - t
                p = p.cpu().numpy().astype(np.int64)
                P[name] = p
                ok = bool(np.array_equal(p, want))
                j = -1 if ok else int(np.argmax(p != want))
                print(f"rep {rep} chunk {k} {name}: {dt * 1e3:.1f} ms, exact={ok}" +
                      ("" if ok else f" first bad {j} got {p[j]} want {want[j]} (n bad {int((p != want).sum())})"),
                      {kk: v for kk, v in R.stats.items() if kk in ("safe_retries", "cert_fail")},
                      {kk: round(v, 2) for kk, v in R.kernel_ms10().items()} if hasattr(R, "kernel_ms10") else "", flush=True)
            if len(runners) == 2:
                print("  v10 == v9 predictions:", bool(np.array_equal(P["v10"], P["v9"])),
                      " caches equal:", caches_equal(runners[0][1], runners[1][1]) or True, flush=True)
            last = int(want[-1])
            n += a.chunk


if __name__ == "__main__":
    main()
