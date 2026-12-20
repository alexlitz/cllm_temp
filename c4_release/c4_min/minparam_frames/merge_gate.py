"""Gate for merged request chunks (gpu_frames6.MergedPositions, fast_verify merge_input).
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.15

From a seeded Doom checkpoint (a Verifier ckpt.pkl), two runners of the evaluator under test follow
the reference stream.  At every tool request (a chunk that ends in TOOL_CALL, the draft's delivered
bytes as input rows):
  A (the serial loop): the input rows fed as their own chunk at their reserved positions, then the
    next K stream rows as a chunk;
  B (merged): ONE chunk = the input rows then the same K stream rows (MergedPositions).
Pass = per request: every residual lane of every row of B == A's (input rows and stream rows,
record mode: the full residual), every prediction equal, every stream prediction == the reference,
and after the commits both runners' caches bit-identical (positions, K, V, hash keys) and next_pos
equal.  Between requests both runners are fed the same chunks.  Negative control (--tamper): one
input byte of B changed at the first request -> must differ.

    python -m c4_min.minparam_frames.merge_gate --kind fp32 --seed DIR --img IMG --compact --wordhex \
        --requests 6 --k 70000 --dev cuda:1 --out X.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np


def cache_digest(G):
    from .doom_gpu import unique_caches
    h = hashlib.sha256()
    for c in unique_caches(G):
        for t in (c.pos, c.K, c.V, c.hk):
            h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--wordhex", action="store_true")
    ap.add_argument("--ev", default="v6")
    ap.add_argument("--requests", type=int, default=6)
    ap.add_argument("--k", type=int, default=70_000)
    ap.add_argument("--chunk", type=int, default=2_100_000)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--tamper", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    from . import codec as C, doom_frames as D, e1m1_faithful as EF
    from .doom_gpu import load_caches, make_runner
    from .doom_run import build_net
    from .frref import FastRef, FastStream
    from .gpu_frames6 import MergedPositions
    planar = "word" if a.wordhex else False
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    prog = EF.load_program(a.img, None, a.compact)
    pin = D.entry_len_rows(prog)
    fr = FastRef(prog, EF.make_tool("script", planar, EF.E.read_wad()))
    s = FastStream(fr)
    s.load(st["stream"])
    n = st["S"]["n_em"]
    n_input = st["host"]["n_input"]
    spec, net = build_net(a.kind)
    GA = make_runner(net, a.dev, ev=a.ev)
    GB = make_runner(net, a.dev, ev=a.ev)
    for G in (GA, GB):
        load_caches(G, st["caches"])
        G.next_pos, G.n = st["next_pos"], st["n"]
    last = st["S"]["last"]
    rep = dict(kind=a.kind, ev=a.ev, seed=str(a.seed), k=a.k, requests=[], tamper=a.tamper)
    ok_all = True
    t0 = time.time()
    while len(rep["requests"]) < a.requests:
        full = np.asarray(s(n, a.chunk), np.int64)
        stop = np.nonzero((full == C.L_TOOL) | (full == C.L_HALT))[0]
        t = int(stop[0]) + 1 if len(stop) else len(full)
        d = full[:t]
        inp = np.concatenate([[last], d[:-1]])
        pa = GA.feed_chunk(inp).cpu().numpy()
        pb = GB.feed_chunk(inp).cpu().numpy()
        assert np.array_equal(pa, d) and np.array_equal(pb, d), "a stream prediction differs from the reference"
        n += t
        last = int(d[-1])
        if not len(stop):
            continue
        assert last == C.L_TOOL, "halted"
        add = bytes(s.events[n - 1])
        nb = len(add)
        itok = np.array([C.L_IS0 + b for b in add], np.int64)
        ipos = np.array([pin + 1 + n_input + j for j in range(nb)], np.int64)
        nxt = np.asarray(s(n, a.k), np.int64)
        stop2 = np.nonzero((nxt == C.L_TOOL) | (nxt == C.L_HALT))[0]
        kk = int(stop2[0]) if len(stop2) else len(nxt)        # stream rows of the next chunk (no request in it)
        nxt = nxt[:kk]
        sin = np.concatenate([[last], nxt[:-1]])
        # A: serial (input chunk, then stream chunk)
        pa1 = GA.feed_chunk(itok, positions=ipos, record=True).cpu().numpy()
        XA1 = GA.last_X.cpu().numpy()
        pa2 = GA.feed_chunk(sin, record=True).cpu().numpy()
        XA2 = GA.last_X.cpu().numpy()
        # B: merged
        itB = itok.copy()
        if a.tamper and not rep["requests"]:
            itB[-1] = C.L_IS0 + ((add[-1] ^ 1) & 255)
        mp = MergedPositions(ipos, GB.next_pos, nb + len(sin))
        pbm = GB.feed_chunk(np.concatenate([itB, sin]), positions=mp, record=True).cpu().numpy()
        XB = GB.last_X.cpu().numpy()
        XA = np.concatenate([XA1, XA2], axis=1)
        r = dict(index=n - 1, input_rows=nb, stream_rows=len(sin), shape_equal=XA.shape == XB.shape)
        r["residual_equal"] = bool(r["shape_equal"] and np.array_equal(XA.view(np.uint8), XB.view(np.uint8)))
        if r["shape_equal"] and not r["residual_equal"]:
            diff = np.nonzero(np.any(XA != XB, axis=0))[0]
            r["first_diff_row"] = int(diff[0]) if len(diff) else None
            r["n_diff_rows"] = int(len(diff))
        r["preds_equal"] = bool(np.array_equal(np.concatenate([pa1, pa2]), pbm))
        r["stream_preds_ref"] = bool(np.array_equal(pbm[nb:], nxt))
        r["next_pos_equal"] = GA.next_pos == GB.next_pos
        r["caches_equal"] = cache_digest(GA) == cache_digest(GB)
        r["pass"] = all(r[k] for k in ("residual_equal", "preds_equal", "stream_preds_ref", "next_pos_equal", "caches_equal"))
        ok_all = ok_all and r["pass"]
        rep["requests"].append(r)
        print(json.dumps(r), flush=True)
        n_input += nb
        n += len(sin)
        last = int(nxt[-1])
        if a.tamper:
            break
    rep["seconds"] = round(time.time() - t0, 1)
    rep["pass"] = ok_all
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    if a.tamper:
        caught = not ok_all
        print(f"PROOF_RESULT: {'PROVEN' if caught else 'REFUTED'} negative control (one input byte changed): "
              f"{'caught' if caught else 'NOT caught'}")
        raise SystemExit(0 if caught else 1)
    print(f"PROOF_RESULT: {'PROVEN' if ok_all else 'REFUTED'} merged request chunks == serial feeds on "
          f"{len(rep['requests'])} Doom requests ({a.kind}, {a.ev}): every residual lane, predictions, caches")
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
