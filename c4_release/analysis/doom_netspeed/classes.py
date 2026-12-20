#!/usr/bin/env python3
"""Round 3 analysis: how many DISTINCT residual columns are there per sublayer?
*[draft — AI-written, pending review]*  (docs/FRAMES_DOOM_FAITHFUL.md §3.13)

Runs one teacher-forced chunk of the seeded stream through v4 (CompactRunner) and, after every
sublayer, counts the distinct columns of Xa (all-row lanes) over all rows, over non-step rows (the positional lane excluded),
and the distinct (Xa at step rows ++ Xs) columns over step rows.  Columns are compared by a 64-bit
hash of their raw bits (the counts are for sizing only; nothing here is used for a result).

    classes.py --kind fp32 --seed DIR --chunk 700000 --img IMG
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def colhash(M):
    import torch
    b = M.contiguous().view(torch.int32).to(torch.int64) if M.dtype == torch.float32 else M.contiguous().view(torch.int64)
    g = torch.Generator(device="cpu").manual_seed(1)
    r = torch.randint(1, 2 ** 62, (b.shape[0], 1), generator=g, dtype=torch.int64).to(M.device) | 1
    r2 = torch.randint(1, 2 ** 62, (b.shape[0], 1), generator=g, dtype=torch.int64).to(M.device) | 1
    h = torch.zeros(b.shape[1], dtype=torch.int64, device=M.device)
    for i in range(b.shape[0]):
        h = (h * r2[i]) ^ (b[i] * r[i])
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--chunk", type=int, default=700_000)
    ap.add_argument("--skip", type=int, default=1, help="chunks to run first (warm the caches)")
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--img", default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    import numpy as np
    import torch
    from c4_min.minparam_frames import codec as C, e1m1_faithful as EF
    from c4_min.minparam_frames.doom_gpu import load_caches, make_runner
    from c4_min.minparam_frames.doom_run import build_net
    from c4_min.minparam_frames.frref import FastRef, FastStream
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    n_ch = a.skip + 1
    prog = EF.load_program(a.img, None, True) if a.img else EF.load_program()
    fr = FastRef(prog, EF.make_tool("script", True, EF.E.read_wad()))
    s = FastStream(fr)
    s.load(st["stream"])
    toks = np.asarray(s(st["S"]["n_em"], n_ch * a.chunk + 1), np.int64)
    spec, net = build_net(a.kind)
    G = make_runner(net, a.dev, ev="v4")
    load_caches(G, st["caches"])
    G.next_pos, G.n = st["next_pos"], st["n"]
    G._smax = {}
    last = st["S"]["last"]
    for k in range(a.skip):
        d = toks[k * a.chunk:(k + 1) * a.chunk - 1]
        p = G.feed_chunk(np.concatenate([[last], d]), commit=False).cpu().numpy()
        G.commit_pending()
        assert np.array_equal(p, toks[k * a.chunk:(k + 1) * a.chunk])
        last = int(toks[(k + 1) * a.chunk - 1])
    rows = []
    names = {}
    for li, L in enumerate(G.L):
        if L is not None:
            if L["kind"] == "attn":
                names[li] = "attn:" + ",".join(sorted({hd["h"].role for hd in L["heads"]}))
            else:
                p = L["parts"][0][0]
                names[li] = "ffn:" + ("ns" if p["ns"] is not None else "") + ("+step" if p["all"] is not None else "")
    oa, of = G._attn, G._ffn
    # lanes read on a NON-step row by some sublayer > li (or the unembedding): only those can
    # still influence a non-step row's later values, its prediction, or a cache entry it makes
    from c4_min.minparam_frames.core import Head
    nsub = len(spec.sub)
    reads = [set() for _ in range(nsub + 1)]
    for i, L in enumerate(spec.sub):
        for c in L:
            if isinstance(c, Head):
                for lin, _ in c.k:
                    reads[i].update(l for l, _ in lin)
                for lin in c.v:
                    reads[i].update(l for l, _ in lin)
                if not c.step:
                    for lin, _ in c.q:
                        reads[i].update(l for l, _ in lin)
            elif not c.step:
                reads[i].update(l for l, _ in c.w)
                reads[i].update(l for l, _ in c.gw)
                for kw, _ in c.keys:
                    reads[i].update(l for l, _ in kw)
    for t, (lin, b) in spec.unembed.items():
        reads[nsub].update(l for l, _ in lin)
    live_after = [None] * nsub
    acc = set(reads[nsub])
    for i in range(nsub - 1, -1, -1):
        live_after[i] = sorted(G._idx[spec.lanes[l]] for l in acc if G._isA[spec.lanes[l]])
        acc |= reads[i]

    def count(li):
        X = G._cur
        stp = X[G.step_idx4] != 0
        keep = torch.ones(X.shape[0], dtype=torch.bool, device=X.device)
        if G._xpos is not None:
            keep[G._xpos] = False                 # the positional lane (absolute row) excluded
        h = colhash(X[keep])
        lv = torch.as_tensor(live_after[li], dtype=torch.int64, device=X.device)
        hl = colhash(X[lv])
        r = dict(li=li, what=names[li], all=int(torch.unique(h).numel()),
                 nonstep=int(torch.unique(h[~stp]).numel()) if bool((~stp).any()) else 0,
                 live_lanes=len(live_after[li]), live_nonstep=int(torch.unique(hl[~stp]).numel()))
        if G.Xs is not None and G.st is not None and G.st[2]:
            hs = colhash(torch.cat([X[keep][:, G.st[1]], G.Xs]))
            r["step"] = int(torch.unique(hs).numel())
            r["nstep"] = G.st[2]
        rows.append(r)

    def attn(L, X, pos, pend):
        G._cur = X
        oa(L, X, pos, pend)
        count(G._li)

    def ffn(L, X):
        G._cur = X
        of(L, X)
        count(G._lid[id(L)])
    G._attn, G._ffn = attn, ffn
    d = toks[a.skip * a.chunk:(a.skip + 1) * a.chunk - 1]
    p = G.feed_chunk(np.concatenate([[last], d]), commit=False).cpu().numpy()
    assert np.array_equal(p, toks[a.skip * a.chunk:(a.skip + 1) * a.chunk])
    # tokens, pos-lane value per row
    tk = torch.as_tensor(np.concatenate([[last], d]), device=G.dev)
    res = dict(kind=a.kind, chunk=a.chunk, lanes_A=G.nA, lanes_B=G.nB, pos_mod=G.pos_mod,
               distinct_tokens=int(torch.unique(tk).numel()), per_sublayer=rows)
    for r in rows:
        print(json.dumps(r))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
