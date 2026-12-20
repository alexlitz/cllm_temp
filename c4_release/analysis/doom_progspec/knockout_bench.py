#!/usr/bin/env python3
"""TIMING-ONLY ceiling for program-specialised evaluation (NOT an evaluator; predictions are discarded).
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.18

Runs v8 over the same e8d9b910 chunks as bench_chunks.py and removes, per --skip, the work a program-
specialised kernel could at most remove from the step rows: the step FFN runs (all 1,283 step cells: decode,
dispatch, PC arithmetic, immediates -- and also the ALU, which specialisation can NOT remove, so this is an
over-estimate of the saving) and the fetch sublayer (L6).  The safe retry is disabled (a skipped writer leaves
lanes unwritten; the certificate would otherwise send the chunk to safe mode and time something else).  What
is printed is the wall per chunk with that work gone: a ceiling on what specialising those parts can gain.

    knockout_bench.py --seed DIR --skip none|stepffn|stepffn,fetch [--chunks 5 --chunk 8400000 --repeat 4]
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=8_400_000)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--skip", default="none")
    a = ap.parse_args()
    import torch
    from c4_min.minparam_frames.doom_gpu import load_caches, make_runner
    from c4_min.minparam_frames.doom_run import build_net
    from c4_min.minparam_frames import gpu_frames6 as G6, gpu_frames8 as G8
    skip = set() if a.skip == "none" else set(a.skip.split(","))
    toks = np.load(a.seed / f"tokens_{a.chunks}x{a.chunk}.npy").astype(np.int64)
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    spec, net = build_net(a.kind)
    G = make_runner(net, a.dev, ev="v8")
    n_skipped = {"stepffn": 0, "fetch": 0}
    if "stepffn" in skip:
        orig_ffn = G6.V6Runner._ffn

        def _ffn(self, L, X):
            li = self._lid.get(id(L))
            if li in self._sfused and self._srun_first.get(li) is not None:
                # keep the non-step run of this sublayer (all dense rows), drop the step run
                saved = self._srun_first[li]
                self._srun_first[li] = None
                try:
                    orig_ffn(self, L, X)
                finally:
                    self._srun_first[li] = saved
                n_skipped["stepffn"] += 1
                return
            return orig_ffn(self, L, X)
        G6.V6Runner._ffn = _ffn
    if "fetch" in skip:
        orig_attn = G8.V8Runner._attn

        def _attn(self, L, X, pos, pend):
            if self._li == 6:
                n_skipped["fetch"] += 1
                return
            return orig_attn(self, L, X, pos, pend)
        G8.V8Runner._attn = _attn
    # timing only: no safe retry
    G.force_retry = False

    def nofail(*_a, **_k):
        return None
    res = []
    for rep in range(a.repeat):
        load_caches(G, st["caches"])
        G.next_pos, G.n = st["next_pos"], st["n"]
        G._smax = {}
        last = st["S"]["last"]
        torch.cuda.synchronize(G.dev)
        t0 = time.time()
        n = ntok = nbad = 0
        while n + a.chunk <= len(toks):
            inp = np.concatenate([[last], toks[n:n + a.chunk - 1]])
            # bypass the retry: call the fast _feed and finish directly
            G._adv = 0; G._mtab = None; G._pmin = G.next_pos
            G._fail = torch.zeros(1, dtype=torch.int32, device=G.dev)
            with G._hp:
                preds = G._feed(inp, None, False)
                p = G._finish(preds, False)
            p = p.cpu().numpy()
            try:
                G.commit_pending()
            except AssertionError:
                pass
            want = toks[n:n + a.chunk]
            nbad += int((p != want).sum())
            last = int(want[-1])
            n += a.chunk
            ntok += a.chunk
        torch.cuda.synchronize(G.dev)
        dt = time.time() - t0
        r = dict(skip=sorted(skip), rep=rep, tokens=ntok, s=round(dt, 3), tok_s=round(ntok / dt),
                 ms_per_chunk=round(1000 * dt / (ntok / a.chunk), 2), wrong_predictions=nbad,
                 skipped=dict(n_skipped), safe_retries=G.stats.get("safe_retries", 0))
        print(json.dumps(r), flush=True)
        res.append(r)


if __name__ == "__main__":
    main()
