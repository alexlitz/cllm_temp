#!/usr/bin/env python3
"""Per-part timing of GpuFrameRunner.feed_chunk on Doom title chunks (synchronised timers).
usage: profile_gpu.py CKPT N [dev]   *[draft -- AI-written, pending review]*"""
import json, pickle, sys, time, collections
from pathlib import Path
import torch
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from c4_min.minparam_frames import doom_frames as D
from c4_min.minparam_frames.doom_run import build_net, RefStream, STOPS
from c4_min.minparam_frames.batch_u import EvictBatchRunner
from c4_min.minparam_frames import gpu_frames as GF

ck, N = sys.argv[1], int(sys.argv[2])
dev = sys.argv[3] if len(sys.argv) > 3 else "cuda:1"
st = pickle.load(open(ck, "rb"))
import os
KIND = os.environ.get("RV_KIND", "fp64")
spec, net = build_net(KIND)
R = EvictBatchRunner(net); R.load(st["runner"])
ref = D.make_ref(D.load_program(), tool=D.DoomTool(files={"doom1.wad": D.read_wad()}, stdin=b""))
stream = RefStream(ref); stream.load(st["stream"])
if "--v2" in sys.argv:
    from c4_min.minparam_frames.gpu_frames2 import GpuFrameRunner2
    G = GpuFrameRunner2(net, dev=dev, check=False)
else:
    G = GF.GpuFrameRunner(net, dev=dev, check=False)
if "--layers" in sys.argv:
    G.prof = {}
PROF = "--layers" in sys.argv
G.load_cpu_runner(R); del R
T = collections.Counter()
def timed(name, f):
    def w(*a, **k):
        torch.cuda.synchronize(dev); t = time.time()
        r = f(*a, **k)
        torch.cuda.synchronize(dev); T[name] += time.time() - t
        return r
    return w
if "--v2" not in sys.argv:
    G._attn = timed("attn (incl. lookup)", G._attn)
    G._ffn = timed("ffn", G._ffn)
G._lookup = timed("lookup (sort/search/gather/softmax)", G._lookup)
orig_comb = GF.Cache.combined
GF.Cache.combined = timed("combined sort", orig_comb)
GF.Cache.evict_merge = timed("evict_merge", GF.Cache.evict_merge)
a = st["S"]["n_em"] - 1
out = []
for seg in range(3):
    inp = stream(a, N)
    T.clear()
    if PROF:
        G.prof = {}
    torch.cuda.synchronize(dev); t = time.time()
    G.feed_chunk(inp)
    torch.cuda.synchronize(dev); tot = time.time() - t
    a += len(inp)
    r = dict(seg=seg, tokens=len(inp), total_s=round(tot, 3), tok_s=round(len(inp) / tot), parts={k: round(v, 3) for k, v in T.items()},
             layers={li: round(v, 3) for li, v in sorted((getattr(G, "prof", None) or {}).items(), key=lambda x: -x[1])[:12]})
    print(json.dumps(r), flush=True)
    out.append(r)
(Path(__file__).resolve().parent / "results" / f"profile_gpu_{N}{'_v2' if '--v2' in sys.argv else ''}_{KIND}.json").write_text(json.dumps(out, indent=1))
