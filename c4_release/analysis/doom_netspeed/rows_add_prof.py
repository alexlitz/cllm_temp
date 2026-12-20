#!/usr/bin/env python3
"""time every lookup_rows_add call of one chunk (CUDA events), with its group shape.  *[draft -- AI-written, pending review]*
    rows_add_prof.py --seed DIR --chunk N [--ev v6]"""
import argparse, pickle, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=Path); ap.add_argument("--chunk", type=int, default=4200000)
ap.add_argument("--ev", default="v6"); ap.add_argument("--dev", default="cuda:1"); ap.add_argument("--kind", default="fp32")
a = ap.parse_args()
import numpy as np, torch
from c4_min.minparam_frames.doom_gpu import load_caches, make_runner
from c4_min.minparam_frames.doom_run import build_net
from c4_min.minparam_frames import gpu_frames5 as G5
st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
toks = np.load(next(a.seed.glob(f"tokens_*x{a.chunk}.npy"))).astype(np.int64)
spec, net = build_net(a.kind)
G = make_runner(net, a.dev, ev=a.ev)
load_caches(G, st["caches"]); G.next_pos, G.n = st["next_pos"], st["n"]
from c4_min.minparam_frames import gpu_frames6 as G6
e6 = G6.ext6(); orig6 = e6.lookup_rows_add6
e = G5.ext5(); orig = e.lookup_rows_add; rec = []
class W:
    def __getattr__(self, k): return getattr(e, k)
    def lookup_rows_add(self, *args):
        s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(G.dev):
            s0.record(); orig(*args); s1.record()
        rec.append((s0, s1, int(args[3].shape[0]), None if args[7] is None else int(args[7].shape[0]), int(args[2].shape[1]), int(args[1].shape[1]), int(args[0].shape[0]), G._li))
        return None
G5._EXT5 = W()
class W6:
    def __getattr__(self, k): return getattr(e6, k)
    def lookup_rows_add6(self, *args):
        s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(G.dev):
            s0.record(); orig6(*args); s1.record()
        rec.append((s0, s1, int(args[3].shape[0]), None if args[7] is None else int(args[7].shape[0]), int(args[2].shape[1]), int(args[1].shape[1]), int(args[0].shape[0]), G._li))
G6._EXT6 = W6()
last = st["S"]["last"]; n = 0
for k in range(3):
    rec.clear()
    d = toks[n:n + a.chunk - 1]
    p = G.feed_chunk(np.concatenate([[last], d]), commit=False).cpu().numpy(); G.commit_pending()
    torch.cuda.synchronize()
    last = int(toks[n + a.chunk - 1]); n += a.chunk
    if k == 2:
        for s0, s1, ng, nr, dv, dk, ns, li in rec:
            print(json.dumps(dict(sublayer=li, groups=ng, step_rows=nr, dv=dv, dk=dk, entries=ns, ms=round(s0.elapsed_time(s1), 3))))
