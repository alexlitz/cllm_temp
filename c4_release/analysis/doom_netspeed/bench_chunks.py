#!/usr/bin/env python3
"""Microbenchmark: K teacher-forced chunks of the faithful E1M1 stream (from a seeded Verifier
checkpoint) through a GPU frame evaluator, every prediction compared with the draft.
*[draft — AI-written, pending review]*

    bench_chunks.py --kind fp32 --seed ~/c4_runs/wave8_netspeed/seed_fid_fp32 --ev v3 --chunks 8 [--prof]
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--ev", default="v3")
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=2_100_000)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--prof", action="store_true")
    ap.add_argument("--torchprof", action="store_true")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--syncdebug", action="store_true", help="count host-syncing ops by source line (chunk 4)")
    ap.add_argument("--img", default=None, help="E1M1 image (default: the faithful image)")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--planar", action="store_true")
    ap.add_argument("--wordhex", action="store_true", help="word-hex frame line image (DOOM_STEPS_OPT.md §8)")
    ap.add_argument("--cprof", action="store_true", help="cProfile of the host side of chunk 4 (python functions)")
    ap.add_argument("--devs", default=None, help="two devices: the two-process row split (fast_verify2)")
    ap.add_argument("--tamper", type=int, default=0, help="(--devs) corrupt the k-th a->b transfer in rep 0")
    ap.add_argument("--tamper-cache", action="store_true", help="(--devs) corrupt b's cache after the first commit of rep 0")
    a = ap.parse_args()
    if a.wordhex:
        a.planar = "word"
    import numpy as np
    import torch
    from c4_min.minparam_frames import codec as C, e1m1_faithful as EF
    from c4_min.minparam_frames.doom_gpu import load_caches, make_runner
    from c4_min.minparam_frames.doom_run import build_net
    from c4_min.minparam_frames.frref import FastRef, FastStream
    tokf = a.seed / f"tokens_{a.chunks}x{a.chunk}.npy"
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    if not tokf.exists():
        prog = EF.load_program(a.img, None, a.compact) if a.img else EF.load_program()
        fr = FastRef(prog, EF.make_tool("script", a.planar, EF.E.read_wad()))
        s = FastStream(fr)
        s.load(st["stream"])
        n = st["S"]["n_em"]
        toks = np.asarray(s(n, a.chunks * a.chunk + 1), np.int64)
        stop = np.nonzero((toks == C.L_TOOL) | (toks == C.L_HALT))[0]
        if len(stop):
            toks = toks[:stop[0]]
        np.save(tokf, toks.astype(np.int16))
    toks = np.load(tokf).astype(np.int64)
    if a.ev in ("v6", "v7", "v8", "v9", "v10", "v11"):
        toks = toks.astype(np.uint16)        # (the round-4 loop's draft dtype: no int64 copies on the host)
    spec, net = build_net(a.kind)
    if a.devs:
        from c4_min.minparam_frames.fast_verify2 import make_two_gpu
        G = make_two_gpu(net, a.kind, a.devs.split(","), ev=a.ev)
    else:
        G = make_runner(net, a.dev, ev=a.ev)
    if a.prof:
        G.prof = {}
        cp = G.commit_pending

        def commit_pending():
            torch.cuda.synchronize(G.dev)
            t = time.time()
            cp()
            torch.cuda.synchronize(G.dev)
            G.prof["commit_evict"] = G.prof.get("commit_evict", 0.0) + time.time() - t
        G.commit_pending = commit_pending
    res = []
    for rep in range(a.repeat):
        load_caches(G, st["caches"])
        G.next_pos, G.n = st["next_pos"], st["n"]
        if a.devs:
            G.sync_to_worker()
            if a.tamper:
                G.tamper_next(a.tamper if rep == 0 else 0)
            if a.tamper_cache and rep == 0:
                G.tamper_cache_next()
        else:
            G._smax = {}
        last = st["S"]["last"]
        torch.cuda.synchronize(G.dev)
        t0 = time.time()
        ntok, bad, n, k = 0, None, 0, 0
        while n + a.chunk <= len(toks):
            d = toks[n:n + a.chunk - 1]
            inp = np.concatenate([np.asarray([last], toks.dtype), d])
            if a.syncdebug and k == 3:
                import collections, traceback, warnings
                cnt = collections.Counter()

                def sw(message, category, filename, lineno, file=None, line=None):
                    fr = [f for f in traceback.extract_stack() if "minparam_frames" in f.filename]
                    cnt[(str(message)[:60], fr[-1].filename.split("/")[-1] + ":" + str(fr[-1].lineno) if fr else "?")] += 1
                old = warnings.showwarning
                warnings.showwarning = sw
                warnings.simplefilter("always")
                torch.cuda.set_sync_debug_mode("warn")
                p = G.feed_chunk(inp, commit=False).cpu().numpy()
                G.commit_pending()
                torch.cuda.set_sync_debug_mode(0)
                warnings.showwarning = old
                for (m, loc), v in cnt.most_common(40):
                    print(f"SYNC {v:4d} {loc} {m}")
                print("SYNC total", sum(cnt.values()))
            elif a.cprof and k == 3 and not a.devs:
                import cProfile, pstats, io
                torch.cuda.synchronize(G.dev)
                pr = cProfile.Profile()
                tc = time.time()
                pr.enable()
                p = G.feed_chunk(inp, commit=False).cpu().numpy()
                G.commit_pending()
                torch.cuda.synchronize(G.dev)
                pr.disable()
                tc = time.time() - tc
                sio = io.StringIO()
                ps = pstats.Stats(pr, stream=sio)
                ps.sort_stats("tottime").print_stats(45)
                ps.sort_stats("cumulative").print_stats(45)
                Path(a.seed / f"cprof_{a.ev}.txt").write_text(f"chunk wall {tc:.4f} s\n" + sio.getvalue())
            elif a.torchprof and k == 3 and not a.devs:
                from torch.profiler import profile, ProfilerActivity
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True) as pr:
                    p = G.feed_chunk(inp, commit=False).cpu().numpy()
                    G.commit_pending()
                    torch.cuda.synchronize(G.dev)
                pr.export_chrome_trace(str(a.seed / f"trace_{a.ev}.json"))
                Path(a.seed / f"torchprof_{a.ev}.txt").write_text(
                    pr.key_averages().table(sort_by="cuda_time_total", row_limit=90) + "\n" +
                    pr.key_averages(group_by_stack_n=5).table(sort_by="self_cpu_time_total", row_limit=30) + "\n" +
                    pr.key_averages(group_by_stack_n=6).table(sort_by="self_cuda_time_total", row_limit=60))
            else:
                p = G.feed_chunk(inp, commit=False).cpu().numpy()
                try:
                    G.commit_pending()
                except AssertionError as ex:
                    bad = dict(index=n, kind="state_check", msg=str(ex)[:200])
                    break
            want = toks[n:n + a.chunk]
            if not np.array_equal(p, want):
                j = int(np.argmax(p != want))
                bad = dict(index=n + j, got=int(p[j]), expected=int(want[j]))
                break
            last = int(want[-1])
            n += a.chunk
            k += 1
            ntok += a.chunk
        torch.cuda.synchronize(G.dev)
        dt = time.time() - t0
        r = dict(ev=a.ev, kind=a.kind, rep=rep, tokens=ntok, s=round(dt, 3), tok_s=round(ntok / dt), bad=bad,
                 stats={k: (round(v, 3) if isinstance(v, float) else v) for k, v in G.stats.items()
                        if isinstance(v, (int, float))},
                 peak_gib=round(torch.cuda.max_memory_allocated(G.dev) / 2 ** 30, 2))
        if a.devs:
            r["b_stats"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in G.worker_stats()[0].items()}
        if a.prof:
            r["prof"] = {k: round(v, 3) for k, v in sorted(G.prof.items(), key=lambda kv: -kv[1])}
            G.prof = {}
        print(json.dumps(r), flush=True)
        res.append(r)


if __name__ == "__main__":
    main()
