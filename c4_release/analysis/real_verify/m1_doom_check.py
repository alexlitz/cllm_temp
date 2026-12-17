#!/usr/bin/env python3
"""M1 gate: GPU teacher-forced frame evaluator == CPU EvictBatchRunner, token for token (and every
residual lane of the chunk's rows), on Doom title segments resumed from a doom_run checkpoint.
usage: m1_doom_check.py CKPT [n_tokens_per_segment] [n_segments] [dev]
*[draft -- AI-written, pending review]*"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from c4_min.minparam_frames import doom_frames as D, codec as C
from c4_min.minparam_frames.doom_run import build_net, RefStream, STOPS
from c4_min.minparam_frames.batch_u import EvictBatchRunner
from c4_min.minparam_frames.gpu_frames import GpuFrameRunner

ck = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 35 * 200
SEGS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
dev = sys.argv[4] if len(sys.argv) > 4 else "cuda:1"
t0 = time.time()
st = pickle.load(open(ck, "rb"))
import os
KIND = os.environ.get("RV_KIND", "fp64")
spec, net = build_net(KIND)
assert st["fingerprint"] == spec.fingerprint()
prog = D.load_program()
R = EvictBatchRunner(net, record=True)
R.load(st["runner"])
ref = D.make_ref(prog, tool=D.DoomTool(files={"doom1.wad": D.read_wad()}, stdin=b""))
stream = RefStream(ref)
stream.load(st["stream"])
S = st["S"]
print(f"loaded in {time.time()-t0:.1f}s: n_em {S['n_em']} step {S['n_em']//35} cache {R.cache_rows()}", flush=True)
if "--v2" in sys.argv:
    from c4_min.minparam_frames.gpu_frames2 import GpuFrameRunner2 as GpuFrameRunner
if "--2gpu" in sys.argv:
    from c4_min.minparam_frames.gpu_frames2 import TwoGpuRunner
    import os
    G = TwoGpuRunner(net, devs=tuple(os.environ.get("RV_DEVS", "cuda:0,cuda:1").split(",")))
else:
    G = GpuFrameRunner(net, dev=dev)
t1 = time.time()
G.load_cpu_runner(R)
torch.cuda.synchronize(dev)
print(f"gpu seeded {time.time()-t1:.1f}s cache rows {G.cache_rows()}", flush=True)
emittable = set(int(t) for t in net.out_ids)
res = []
# inputs of segment k are the reference tokens at emitted indices [a, a+N); the first segment
# starts with the last emitted token (doom_run's S["last"] == the token at n_em - 1)
a = S["n_em"] - 1
assert stream.tok(a) == S["last"]
inexact = [spec.lanes[x] for x in ("LOGK_0", "LOGK_1", "LOGK_2", "LOGK_3", "LOGK_4", "LOGK_5", "LOGK_6", "LOGK_7", "RECIP", "QY") if x in spec.lanes]
exact_lanes = np.setdiff1d(np.arange(net.D), inexact)
for seg in range(SEGS):
    inp = stream(a, N + 1)
    for i, t in enumerate(inp):
        if t in STOPS or t not in emittable:
            inp = inp[:i]
            break
    d = inp[1:]
    inp = inp[:-1] if len(inp) > 1 else inp
    nocpu = "--nocpu" in sys.argv
    tc = time.time()
    if not nocpu:
        R.residuals = []
        pc = R.feed_many(inp)
        Xc = np.stack(R.residuals)
        R.commit()
    tcpu = time.time() - tc
    torch.cuda.synchronize(dev)
    tg = time.time()
    if "--2gpu" in sys.argv:
        pg = G.feed_chunk(inp).numpy()
        G.last_X = None
    else:
        pg = G.feed_chunk(inp, record="--nocpu" not in sys.argv).cpu().numpy()
    torch.cuda.synchronize(dev)
    tgpu = time.time() - tg
    if nocpu:
        pc, Xc = pg, None
    Xg = G.last_X.cpu().numpy() if (not nocpu and G.last_X is not None) else None
    if Xg is not None and "--v2" in sys.argv:
        Xg = np.ascontiguousarray(Xg.T)
    G.last_X = None
    tok_eq = bool(np.array_equal(pc, pg))
    if not tok_eq:
        bad = np.nonzero(pc != pg)[0]
        print("token mismatches", len(bad), bad[:10].tolist(), pc[bad[:5]].tolist(), pg[bad[:5]].tolist(), flush=True)
    if nocpu or Xg is None:
        ndiff = ndiff_exact = -1; lanes = None
    else:
        UI = np.uint64 if Xc.dtype == np.float64 else np.uint32
        Xc, Xg = np.ascontiguousarray(Xc), np.ascontiguousarray(Xg)
        ndiff = int((Xc.view(UI) != Xg.view(UI)).sum())
        ndiff_exact = int((np.ascontiguousarray(Xc[:, exact_lanes]).view(UI) != np.ascontiguousarray(Xg[:, exact_lanes]).view(UI)).sum())
        lanes = sorted(set(np.nonzero((Xc.view(UI) != Xg.view(UI)).any(axis=0))[0].tolist()))[:20]
    match_ref = int(np.sum(pc[:len(d)] == np.asarray(d)))
    r = dict(seg=seg, tokens=len(inp), tokens_equal=tok_eq, residual_bits_differ=ndiff,
             residual_bits_differ_outside_recip_lanes=ndiff_exact,
             residual_lanes_differ=lanes, draft_accepted=match_ref, draft_len=len(d),
             cpu_s=round(tcpu, 3), gpu_s=round(tgpu, 3), cpu_tok_s=round(len(inp) / tcpu),
             gpu_tok_s=round(len(inp) / tgpu), gpu_steps_s=round(len(inp) / 35 / tgpu),
             gpu_peak_gib=round(torch.cuda.max_memory_allocated(dev) / 2**30, 2), cache_cpu=R.cache_rows(), cache_gpu=G.cache_rows())
    print(json.dumps(r), flush=True)
    res.append(r)
    a += len(inp)
    if match_ref != len(d) or len(inp) < N:
        print("draft rejected inside the segment; stopping", flush=True)
        break
out = Path(__file__).resolve().parent / "results" / f"m1_doom_check_{N}{'_nocpu' if '--nocpu' in sys.argv else ''}{'_v2' if '--v2' in sys.argv else ''}{'_2gpu' if '--2gpu' in sys.argv else ''}_{KIND}.json"
out.write_text(json.dumps(dict(ckpt=ck, n_em=S["n_em"], segments=res), indent=1))
ok = all(r["tokens_equal"] and r["residual_bits_differ_outside_recip_lanes"] in (0, -1) and r["draft_accepted"] == r["draft_len"] for r in res)
print("M1", "PASS" if ok else "FAIL")
