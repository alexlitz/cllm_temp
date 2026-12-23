"""(round 12) GPU-side bench of an evaluator on RECORDS chunks (the loop's mode: loop v4 feeds 32-byte records, the
kernels compute every token from them) of the Doom stream from a seeded checkpoint.  The records are rebuilt from the
bench token file (the inverse of fastdraft's expansion; checked: expand(records) == tokens).
*[draft -- AI-written, pending review]*

    [NS11_PROF=2] bench14.py --seed $S/seed_e_fp32 --ev v14 --chunks 5 --chunk 16800000 --dev cuda:1 --repeat 3

Prints per repeat: synced section times per chunk (NS11_PROF=2) or, without it, the wall of the chunks launched back to
back through feed_records_lazy (no flag read between chunks: the loop's lazy mode), every chunk's first mismatch
(must be the chunk length) and premise flag.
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


def records_of(toks):
    """the 32-byte records whose expansion is `toks` (35 tokens per record; plain stream rows)"""
    import numpy as np
    from c4_min.minparam_frames import codec as C
    t = toks.reshape(-1, 35).astype(np.uint32)
    r = np.zeros((t.shape[0], 8), np.uint32)
    for f in range(5):
        r[:, f] = t[:, 5 * f + 1] | (t[:, 5 * f + 2] << 8) | (t[:, 5 * f + 3] << 16) | (t[:, 5 * f + 4] << 24)
    mst = t[:, 25] == C.L_MST
    the = t[:, 25] == C.L_THEND
    r[:, 5] = np.where(mst, t[:, 26] | (t[:, 27] << 8) | (t[:, 28] << 16) | (t[:, 29] << 24), 0)
    r[:, 6] = np.where(mst, t[:, 30] | (t[:, 31] << 8) | (t[:, 32] << 16) | (t[:, 33] << 24), 0)
    r[:, 7] = mst.astype(np.uint32) | (the.astype(np.uint32) << 1) | ((t[:, 34] == C.L_TOOL).astype(np.uint32) << 2) \
        | np.where(the, t[:, 26] << 8, 0)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--ev", default="v14")
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=16_800_000)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--build-only", action="store_true", help="build / load the runner's kernels and exit")
    ap.add_argument("--kind", default="fp32", choices=["fp32", "fp64", "mixed-plan"])
    a = ap.parse_args()
    import numpy as np
    import torch
    from c4_min.minparam_frames.doom_gpu import load_caches, make_runner
    from c4_min.minparam_frames.doom_run import build_net
    from c4_min.minparam_frames.fastdraft import expand_host
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    toks = np.load(a.seed / f"tokens_{a.chunks}x{a.chunk}.npy").astype(np.uint16)
    assert a.chunk % 35 == 0
    recs = records_of(toks[:a.chunks * a.chunk])
    chk = expand_host(recs[:200000], np.empty(35 * 200000 + 64, np.uint16))[:35 * 200000]
    assert np.array_equal(chk, toks[:35 * 200000]), "records_of is not the inverse of the expansion"
    spec, net = build_net(a.kind)
    G = make_runner(net, a.dev, ev=a.ev)
    dev = G.dev
    if a.build_only:
        print("built", flush=True)
        return
    nrec = a.chunk // 35
    out = []
    sync = os.environ.get("NS11_PROF") == "2"
    for rep in range(a.repeat):
        load_caches(G, st["caches"])
        G.next_pos, G.n = st["next_pos"], st["n"]
        G._smax = {}
        G._ctx = None
        G._anchor = None
        last = st["S"]["last"]
        # chunk 0 as tokens (the loop's first chunk), then records chunks
        d = torch.from_numpy(toks[:a.chunk].view(np.int16)).to(dev)
        inp = torch.empty(a.chunk, dtype=torch.int16, device=dev)
        inp[:1].fill_(last)
        inp[1:] = d[:-1]
        p = G.feed_chunk(inp, commit=True)
        assert bool((p.to(torch.int16) == d).all()), "chunk 0 predictions differ"
        rds = [torch.from_numpy(recs[k * nrec:(k + 1) * nrec].view(np.int32)).to(dev) for k in range(a.chunks)]
        torch.cuda.synchronize(dev)
        if getattr(G, "_prof11", None) is not None:
            G._prof11.clear()
        res = []
        t0 = time.time()
        for k in range(1, a.chunks):
            prc = rds[k - 1][-1].clone()
            lz = G.feed_records_lazy(rds[k], prc, nrec, False) if (hasattr(G, "feed_records_lazy") and not sync) else None
            if lz is not None:
                preds, mm, tok = lz
                G.commit_pending()
                res.append((mm, tok))
            else:
                preds, mm = G.feed_records(rds[k], prc, nrec, False, commit=False)
                G.commit_pending()
                res.append((mm, None))
        torch.cuda.synchronize(dev)
        dt = time.time() - t0
        mms = [int(m.item()) if m is not None else None for m, _ in res]
        oks = [G.resolve13(t) if t is not None else True for _, t in res]
        r = dict(ev=a.ev, rep=rep, rec_chunks=a.chunks - 1, s=round(dt, 4),
                 ms_per_chunk=round(dt * 1000 / (a.chunks - 1), 3), ns_per_step=round(dt / ((a.chunks - 1) * nrec) * 1e9, 2),
                 mismatch=[m for m in mms if m != a.chunk], premises_ok=oks, synced=sync,
                 kopt=os.environ.get("NS14_KOPT"),
                 stats={kk: v for kk, v in G.stats.items() if kk.startswith(("v11_chunks", "safe", "v13", "v14"))},
                 peak_gib=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2))
        pf = getattr(G, "_prof11", None)
        if pf:
            r["prof_ms_per_chunk"] = {kk: round(v * 1000 / (a.chunks - 1), 3) for kk, v in pf.items()}
            r["prof_sum_ms"] = round(sum(pf.values()) * 1000 / (a.chunks - 1), 3)
            pf.clear()
        print(json.dumps(r), flush=True)
        out.append(r)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
