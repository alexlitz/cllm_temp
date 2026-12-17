"""E1M1 gameplay verified by the frame network on the GPU (teacher-forced long chunks).
*[draft — AI-written, pending review]*  docs/DOOM_REAL_VERIFY.md

Start: the program prefix (CPU prefix cache of e1m1_lanes) loaded into the GPU caches, then the
frame-0 checkpoint seeded exactly as e1m1_lanes.run_lane does (memory store frames + bridge frame +
frame S, all as TOKENS the network reads), evaluated on the GPU.  Then the gameplay: chunks of
reference tokens as the draft, every row's argmax compared with the draft (the network's own
prediction must equal it), mid-run input rows at their reserved positions, the host's memory and
tool state updated from the network's own tokens (vectorised per chunk), frames hashed by the
tool and compared with the committed c4vm32 hashes.

    python -m c4_min.minparam_frames.e1m1_gpu --frames 3 --chunk 2100000 --out x.json [--dev cuda:1]
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from . import codec as C
from . import doom_e1m1 as E
from . import doom_frames as D
from .batch_u import EvictBatchRunner
from .doom_run import Host, RefStream, build_net
from .e1m1_lanes import frame_ids, memory_words
from .gpu_frames2 import GpuFrameRunner2

F = C.FRAME
STOPS = (C.L_HALT, C.L_TOOL)


def host_frames(host: Host, toks: np.ndarray):
    """Host.token for a run of tokens, vectorised over whole frames; returns the request of the
    last frame if it ends in TOOL_CALL."""
    buf = np.concatenate([np.asarray(host.frame, np.int64), toks]) if host.frame else toks
    k = len(buf) // F
    fr = buf[:k * F].reshape(k, F)
    host.frame = buf[k * F:].tolist()
    if k == 0:
        return None
    w = lambda o: fr[:, o] | (fr[:, o + 1] << 8) | (fr[:, o + 2] << 16) | (fr[:, o + 3] << 24)
    pcs = w(1)
    prev = np.concatenate([[host.prev_pc], pcs[:-1]])
    code = host.code
    mst = np.nonzero(fr[:, 25] == C.L_MST)[0]
    if len(mst):
        a, v = w(26)[mst], w(30)[mst]
        for i, aa, vv in zip(mst.tolist(), a.tolist(), v.tolist()):
            if code[int(prev[i])].op == D.SC:
                host.mem.wb(aa, vv)
            else:
                host.mem.ww(aa, vv)
    th = np.nonzero(fr[:, 25] == C.L_THEND)[0]
    if len(th):
        host.stdout.extend(bytes(fr[th, 26].astype(np.uint8).tolist()))
    req = None
    if fr[-1, 34] == C.L_TOOL:
        op = code[int(prev[-1])].op
        imm = code[int(prev[-1])].imm
        req = ("req", op, imm, int(w(11)[-1]))
    host.prev_pc = int(pcs[-1])
    return req


def run(frames, chunk, out, dev="cuda:1", prefix_cache=None, ckpt=None, log_every=30.0):
    out = Path(out)
    logs = []

    def log(m):
        print(json.dumps(m), flush=True)
        logs.append(m)

    t_all = time.time()
    prog = E.load_program()
    spec, net = build_net("fp64")
    lay = D.prompt_layout(prog)
    pin = D.entry_len_rows(prog)
    wad = E.read_wad()
    ref = E.make_ref(prog, wad)
    committed = E.committed_frames()
    # ---- prefix (CPU cache of e1m1_lanes) -> GPU
    R = EvictBatchRunner(net)
    st = pickle.load(open(prefix_cache, "rb"))
    assert st["translation"] == prog["translation_sha256"] and st["fingerprint"] == spec.fingerprint()
    R.load(st["runner"])
    G = GpuFrameRunner2(net, dev=dev, check=False)
    G.load_cpu_runner(R)
    del R, st
    log(dict(event="prefix_on_gpu", rows=G.n, cache=G.cache_rows(), s=round(time.time() - t_all, 1)))
    # ---- seed the frame-0 checkpoint as tokens (e1m1_lanes.run_lane, on the GPU)
    t0 = time.time()
    stc = pickle.load(open(ckpt, "rb"))
    ref.load(stc["ref"])
    while True:
        pc_prev = ref.pc
        f, ev = ref.step()
        if ev is None:
            break
    S0 = ref.steps
    words = memory_words(ref, prog)
    regs = dict(ax=ref.ax, sp=ref.sp, bp=ref.bp, stk=ref.mem.rw(ref.sp))
    last_pos = lay["seed_pos"] + 36 + F * (S0 - 1)
    toks = []
    for a, wv in words:
        toks += frame_ids(0, mrow=(a, wv), **regs)
    toks += frame_ids(pc_prev, **regs)
    G.next_pos = last_pos - len(toks)
    for i in range(0, len(toks), chunk):
        G.feed_chunk(toks[i:i + chunk])
    assert G.next_pos == last_pos
    G.feed_chunk(f[:-1])
    last = f[-1]
    host_tool = E.E1M1Tool(wad)
    host_tool.slot = ref.tool.slot
    host = Host(prog, host_tool)
    host.mem.pages = {k: bytearray(p) for k, p in ref.mem.pages.items()}
    host.n_input = ref.n_input
    host.tool.load(ref.tool.state())
    host.stdout = host.tool.stdout            # (tool.load replaces the stdout buffer)
    host.prev_pc = ref.pc
    torch.cuda.synchronize(G.dev)
    log(dict(event="seeded", start_step=S0, memory_frames=len(words), seed_tokens=len(toks) + F,
             seed_s=round(time.time() - t0, 1), cache=G.cache_rows(), frames_before=len(host.tool.frames)))
    stream = RefStream(ref)
    emittable = np.zeros(1024, bool)
    emittable[np.asarray(net.out_ids)] = True
    f0 = len(host.tool.frames)
    n_em, bad, reqs = 0, None, 0
    t_dec = time.time()
    fr_times = []
    last_log = time.time()
    stats = dict(gpu_s=0.0, host_s=0.0, ref_s=0.0, verified_tokens=0)
    while bad is None and len(host.tool.frames) - f0 < frames:
        tr = time.time()
        d = np.asarray(stream(n_em, chunk - 1), np.int64)
        stops = np.nonzero(~emittable[d] | (d == C.L_HALT) | (d == C.L_TOOL))[0]
        if len(stops):
            d = d[:stops[0]]
        stats["ref_s"] += time.time() - tr
        tg = time.time()
        preds = G.feed_chunk(np.concatenate([[last], d]), commit=False).cpu().numpy()
        j = int(np.argmax(preds[:len(d)] != d)) if len(d) and np.any(preds[:len(d)] != d) else len(d)
        if j < len(d):
            bad = dict(index=n_em + j, step=S0 + (n_em + j) // F, offset=(n_em + j) % F,
                       got=int(preds[j]), expected=int(d[j]))
            break
        G.commit_pending()
        torch.cuda.synchronize(G.dev)
        stats["gpu_s"] += time.time() - tg
        th = time.time()
        new = np.concatenate([d, [preds[len(d)]]])
        exp = np.asarray(stream(n_em, len(new)), np.int64)
        if not np.array_equal(new, exp):
            k = int(np.argmax(new != exp))
            bad = dict(index=n_em + k, step=S0 + (n_em + k) // F, offset=(n_em + k) % F,
                       got=int(new[k]), expected=int(exp[k]))
            break
        n_em += len(new)
        stats["verified_tokens"] += len(new)
        nf = len(host.tool.frames)
        req = host_frames(host, new)
        last = int(new[-1])
        if req is not None:
            _, op, imm, sp = req
            add = host.tool.handle(op, imm, sp, host.mem)
            want = stream.events.get(n_em - 1)
            if want is None or bytes(want) != bytes(add):
                bad = dict(index=n_em - 1, kind="tool_result", op=op)
                break
            i0 = host.n_input
            if len(add):
                G.feed_chunk([C.L_IS0 + b for b in add], positions=[pin + 1 + i0 + k for k in range(len(add))])
            for k, b in enumerate(add):
                host.mem.wb(C.STDIN_BASE + i0 + k, b)
            host.n_input += len(add)
            reqs += 1
        for k in range(nf, len(host.tool.frames)):
            fr_times.append(time.time())
            sha = host.tool.frames[k]
            log(dict(event="frame", k=k, sha256=sha[:16], committed=committed.get(k) == sha,
                     wall_s=round(time.time() - t_dec, 2), tokens=n_em))
        stats["host_s"] += time.time() - th
        stream.drop(n_em)
        if time.time() - last_log > log_every:
            last_log = time.time()
            log(dict(event="progress", requests=reqs, tokens=n_em, tok_s=round(n_em / (time.time() - t_dec)), cache=G.cache_rows(),
                     **{k: round(v, 1) if isinstance(v, float) else v for k, v in stats.items()}))
    wall = time.time() - t_dec
    fr = [l for l in logs if l["event"] == "frame"]
    fps = (len(fr_times) - 1) / (fr_times[-1] - fr_times[0]) if len(fr_times) >= 2 else None
    res = dict(event="end", start_step=S0, exact=bad is None, first_bad=bad, tokens=n_em, steps=n_em // F,
               decode_s=round(wall, 2), tok_s=round(n_em / wall), steps_s=round(n_em / F / wall),
               frames=fr, frames_equal_committed=sum(1 for x in fr if x["committed"]), verified_fps=fps,
               requests=reqs, chunk=chunk, dev=dev, stats=stats, cache=G.cache_rows(),
               total_s=round(time.time() - t_all, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(result=res, log=logs), indent=1))
    log(res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=2100000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--prefix-cache", default=str(Path.home() / "c4_runs/frames_e1m1/prefix_fp64.pkl"))
    ap.add_argument("--ckpt", default=str(Path.home() / "c4_runs/frames_e1m1/refck/frame00_read.pkl"))
    a = ap.parse_args()
    r = run(a.frames, a.chunk, a.out, a.dev, a.prefix_cache, a.ckpt)
    raise SystemExit(0 if r["exact"] else 1)


if __name__ == "__main__":
    main()
