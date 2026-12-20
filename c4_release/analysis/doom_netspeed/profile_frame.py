#!/usr/bin/env python3
"""Profile faithful E1M1 frames through the GPU frame evaluator, end to end.
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.11

Resumes a seeded Verifier checkpoint (a copy of SEED/ckpt.pkl in OUT, made by
`e1m1_faithful gpu ... --frames 0`) and runs FRAMES more frames with synchronised per-part timers
(DOOM_GPU_PROF=1: a cuda synchronize at every tick, so the profiled wall is a little longer than
an unprofiled run; the unprofiled rate is measured separately by bench runs).

    profile_frame.py --kind fp32 --seed ~/c4_runs/wave8_netspeed/seed_fid_fp32 --out DIR --frames 1 [--eval v2|v3]
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--ckpt", default=os.path.expanduser("~/c4_runs/frames_doom_faithful/refck/frame00_read.pkl"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=2_100_000)
    ap.add_argument("--prof", type=int, default=1)
    ap.add_argument("--extra", default="", help="extra e1m1_faithful.gpu kwargs as JSON")
    ap.add_argument("--torchprof", type=int, default=0, help="torch.profiler over chunks 5..5+N, table to OUT/torchprof.txt")
    a = ap.parse_args()
    if a.prof:
        os.environ["DOOM_GPU_PROF"] = "1"
    import torch
    from c4_min.minparam_frames import doom_gpu, e1m1_faithful as EF
    if a.out.exists():
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)
    shutil.copy(a.seed / "ckpt.pkl", a.out / "ckpt.pkl")
    seen = {}
    mk = doom_gpu.make_runner

    def make_runner(net, dev, check=False, ev=None):
        G = mk(net, dev, check, ev)
        cp = G.commit_pending

        def commit_pending():
            t = time.time()
            cp()
            if G.prof is not None:
                torch.cuda.synchronize(G.dev)
                G.prof["commit_evict"] = G.prof.get("commit_evict", 0.0) + time.time() - t
        G.commit_pending = commit_pending
        seen["G"] = G
        if a.torchprof:
            fc = G.feed_chunk
            cnt = [0]

            def feed_chunk(*x, **k):
                cnt[0] += 1
                if not 5 <= cnt[0] < 5 + a.torchprof:
                    return fc(*x, **k)
                from torch.profiler import profile, ProfilerActivity
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True) as pr:
                    r = fc(*x, **k)
                    torch.cuda.synchronize(G.dev)
                with open(a.out / "torchprof.txt", "a") as f:
                    f.write(pr.key_averages().table(sort_by="cuda_time_total", row_limit=45) + "\n")
                    f.write(pr.key_averages(group_by_stack_n=4).table(sort_by="cuda_time_total", row_limit=25) + "\n")
                return r
            G.feed_chunk = feed_chunk
        return G
    doom_gpu.make_runner = make_runner
    kw = json.loads(a.extra) if a.extra else {}
    kw.setdefault("want", EF.script_ref_frames())
    nf0 = 0
    import pickle
    nf0 = len(pickle.load(open(a.out / "ckpt.pkl", "rb"))["S"]["frames"])
    t0 = time.time()
    res = EF.gpu(a.kind, a.ckpt, a.out, frames=nf0 + a.frames, chunk=a.chunk, dev=a.dev, need_gib=0.0,
                 ckpt_every=1e12, **kw)
    wall = time.time() - t0
    G = seen["G"]
    prof = dict(sorted((G.prof or {}).items(), key=lambda kv: -kv[1]))
    out = dict(kind=a.kind, frames=a.frames, wall_incl_setup_s=round(wall, 1),
               exact=res["exact"], first_bad=res["first_bad"], frames_verified=res["frames_verified"][nf0:],
               tokens=res["tokens"], stream_sha256=res["stream_sha256"],
               gpu_s=res["gpu_s"], ref_s=res["ref_s"], host_s=res["host_s"], ckpt_s=res["ckpt_s"],
               seg_tok_s=res["seg_tok_s"], stats=dict(G.stats), prof={k: round(v, 3) for k, v in prof.items()})
    (a.out / "profile.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "prof"}))


if __name__ == "__main__":
    main()
