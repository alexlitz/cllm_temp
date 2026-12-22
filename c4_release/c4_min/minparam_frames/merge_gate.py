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
import os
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


def v10_lanes(XA, XB, r):
    """(round 8, MERGE_V10_LANES=1, evaluator v10) A = the serial feeds, whose plain chunks ran v10's step kernels: on step
    rows they record only the lanes v10 holds (NaN elsewhere, by design); B = the merged chunk, which runs v9's path
    and records every lane.  Pass = every position bit-identical, or NaN in A only (a lane v10 does not hold); NaN in B
    only fails.  Counts recorded."""
    if os.environ.get("MERGE_V10_LANES") != "1":
        return
    na, nb_ = np.isnan(XA), np.isnan(XB)
    both = ~na & ~nb_
    same = bool(np.array_equal(XA[both].view(np.uint8), XB[both].view(np.uint8)))
    r["v10_a_only_nan"] = int((na & ~nb_).sum())
    r["v10_b_only_nan"] = int((~na & nb_).sum())
    r["v10_common_equal"] = same
    r["residual_equal"] = bool(same and r["v10_b_only_nan"] == 0)


def v14_in(XA, XB, PA, PB, nb, r):
    """(round 12, MERGE_V14_IN=1, evaluator v14) B's first nb rows are the merged chunk's INPUT rows, evaluated by the
    input-row kernel k14_in: it records the lanes it holds with their final values (NaN elsewhere, by design: no later
    row reads anything of an input row but its memory entry -- proofs/check_in14.py I2 -- and that entry is compared
    through the caches) and computes no prediction (-1).  On those rows: every lane B records must be bit-identical to
    A's (the serial feed's dense rows, every lane), and B must record at least the memory entry's lanes; NaN in A only
    fails.  Returns (XA, XB, PA, PB) with the input rows' unrecorded lanes and predictions taken from A, so that the
    gate's own comparisons then cover the stream rows and the recorded input lanes."""
    if os.environ.get("MERGE_V14_IN") != "1" or XA.shape != XB.shape:
        return XA, XB, PA, PB
    xa, xb = XA[:, :nb], XB[:, :nb]
    na, nb_ = np.isnan(xa), np.isnan(xb)
    rec = ~nb_
    r["v14_in_recorded"] = int(rec.sum())
    r["v14_in_recorded_lanes"] = int(rec.any(axis=1).sum())
    r["v14_in_a_nan_b_not"] = int((na & rec).sum())
    r["v14_in_equal"] = bool(np.array_equal(xa[rec].view(np.uint8), xb[rec].view(np.uint8)))
    r["v14_in_preds_none"] = bool((PB[:nb] == -1).all())
    r["v14_in_ok"] = bool(r["v14_in_equal"] and r["v14_in_recorded"] > 0 and r["v14_in_a_nan_b_not"] == 0
                          and r["v14_in_preds_none"])
    XB = XB.copy()
    PB = PB.copy()
    if r["v14_in_ok"]:
        XB[:, :nb] = np.where(nb_, xa, xb)
        PB[:nb] = PA[:nb]
    return XA, XB, PA, PB


def cross_case(a, GA, GB, inp, d, s, n, pin, n_input, C, MergedPositions, rep):
    """A: the chunk up to the request, its input rows, the next stream rows (serial); B: ONE chunk = the input
    rows + all those stream rows, with the request's boundary declared.  Every residual lane and prediction
    equal; then one more chunk on both (the caches after the merged commit serve the same values)."""
    from .gpu_frames6 import MergeViolation
    nb_tool = n + len(d) - 1                         # stream index of the TOOL_CALL
    add = bytes(s.events[nb_tool])
    nb = len(add)
    itok = np.array([C.L_IS0 + b for b in add], np.int64)
    ipos = np.array([pin + 1 + n_input + j for j in range(nb)], np.int64)
    nxt = np.asarray(s(n + len(d), a.k), np.int64)
    stop2 = np.nonzero((nxt == C.L_TOOL) | (nxt == C.L_HALT))[0]
    nxt = nxt[:int(stop2[0]) if len(stop2) else len(nxt)]
    sin = np.concatenate([[int(d[-1])], nxt[:-1]])
    pa0 = GA.feed_chunk(inp, record=True).cpu().numpy()
    XA0 = GA.last_X.cpu().numpy()
    pa1 = GA.feed_chunk(itok, positions=ipos, record=True).cpu().numpy()
    XA1 = GA.last_X.cpu().numpy()
    pa2 = GA.feed_chunk(sin, record=True).cpu().numpy()
    XA2 = GA.last_X.cpu().numpy()
    b = nb + len(inp)                                # the row whose input token is the TOOL_CALL
    if a.tamper_boundary:
        b = nb + len(inp) + len(sin)
    mp = MergedPositions(ipos, GB.next_pos, nb + len(inp) + len(sin), reqs=[(ipos[0], ipos[-1] + 1, b)], n_ready=0)
    try:
        pb = GB.feed_chunk(np.concatenate([itok, inp, sin]), positions=mp, record=True).cpu().numpy()
    except MergeViolation as ex:
        r = dict(index=nb_tool, merge_violation=str(ex), input_rows=nb, stream_rows_after=len(sin),
                 last=int(nxt[-1]), tamper_boundary=a.tamper_boundary, stats=dict(GB.stats), passed=False)
        r["pass"] = False
        rep["requests"].append({k: v for k, v in r.items() if k != "stats"})
        print(json.dumps({k: v for k, v in r.items() if k != "stats"}), flush=True)
        return r
    XB = GB.last_X.cpu().numpy()
    XA = np.concatenate([XA1, XA0, XA2], axis=1)     # B's row order: input rows, then the stream rows
    PA = np.concatenate([pa1, pa0, pa2])
    r_in = {}
    XA, XB, PA, pb = v14_in(XA, XB, PA, pb, nb, r_in)
    r = dict(index=nb_tool, input_rows=nb, rows_before=len(inp), stream_rows_after=len(sin),
             residual_equal=bool(XA.shape == XB.shape and np.array_equal(XA.view(np.uint8), XB.view(np.uint8))),
             preds_equal=bool(np.array_equal(PA, pb)),
             stream_preds_ref=bool(np.array_equal(pb[nb:nb + len(inp)], d) and np.array_equal(pb[nb + len(inp):], nxt)),
             next_pos_equal=GA.next_pos == GB.next_pos, caches_equal_info=cache_digest(GA) == cache_digest(GB))
    r.update(r_in)
    if XA.shape == XB.shape and not r["residual_equal"]:
        v10_lanes(XA, XB, r)
    if XA.shape == XB.shape and not r["residual_equal"]:
        diff = np.nonzero(np.any(XA != XB, axis=0))[0]
        r["first_diff_row"], r["n_diff_rows"] = int(diff[0]), int(len(diff))
    m2 = np.asarray(s(n + len(d) + len(sin), a.k), np.int64)      # one more chunk on both after the commits
    st3 = np.nonzero((m2 == C.L_TOOL) | (m2 == C.L_HALT))[0]
    m2 = m2[:int(st3[0]) if len(st3) else len(m2)]
    i2 = np.concatenate([[int(nxt[-1])], m2[:-1]])
    qa = GA.feed_chunk(i2, record=True).cpu().numpy()
    Xa = GA.last_X.cpu().numpy()
    qb = GB.feed_chunk(i2, record=True).cpu().numpy()
    Xb = GB.last_X.cpu().numpy()
    ra = dict(residual_equal=bool(np.array_equal(Xa.view(np.uint8), Xb.view(np.uint8))))
    if not ra["residual_equal"]:
        v10_lanes(Xa, Xb, ra)
    r["after_equal"] = bool(np.array_equal(qa, qb) and ra["residual_equal"])
    r["stream_rows_after"] += len(i2)
    r["last"] = int(m2[-1])
    r["pass"] = all(r[k] for k in ("residual_equal", "preds_equal", "stream_preds_ref", "next_pos_equal", "after_equal"))
    rep["requests"].append(r)
    print(json.dumps(r), flush=True)
    return r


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
    ap.add_argument("--cross", action="store_true", help="merge ACROSS the request: one chunk = the input rows + the "
                    "stream rows before and after the TOOL_CALL (MergedPositions.reqs, device visibility check)")
    ap.add_argument("--pre", type=int, default=70_000, help="--cross: stream rows before the request in the chunk")
    ap.add_argument("--tamper-boundary", action="store_true", help="--cross control: boundary at the chunk end -> "
                    "the rows after the request that read its answer must raise MergeViolation")
    ap.add_argument("--expect-fail", action="store_true", help="(round 12) a negative control set through the "
                    "environment (NS14_IN_CTL: the input-row kernel with a head dropped / a weight halved / a cell "
                    "removed): the merged chunk must DIFFER from the serial feeds")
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
        if a.cross and len(stop) and t > a.pre:          # feed up to `pre` rows before the request normally
            d0 = d[:t - a.pre]
            inp0 = np.concatenate([[last], d0[:-1]])
            for G in (GA, GB):
                assert np.array_equal(G.feed_chunk(inp0).cpu().numpy(), d0)
            n += len(d0)
            last = int(d0[-1])
            d = d[t - a.pre:]
            t = len(d)
        inp = np.concatenate([[last], d[:-1]])
        if a.cross and len(stop):
            r = cross_case(a, GA, GB, inp, d, s, n, pin, n_input, C, MergedPositions, rep)
            ok_all = ok_all and r["pass"]
            n_input += r["input_rows"]
            n += len(d) + r["stream_rows_after"]
            last = r["last"]
            if a.tamper_boundary or "merge_violation" in r:
                break
            continue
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
        PA_ = np.concatenate([pa1, pa2])
        XA, XB, PA_, pbm = v14_in(XA, XB, PA_, pbm, nb, r)
        r["residual_equal"] = bool(r["shape_equal"] and np.array_equal(XA.view(np.uint8), XB.view(np.uint8)))
        if r["shape_equal"] and not r["residual_equal"]:
            v10_lanes(XA, XB, r)
        if r["shape_equal"] and not r["residual_equal"]:
            diff = np.nonzero(np.any(XA.view(np.uint8).reshape(XA.shape[0], XA.shape[1], -1) !=
                                     XB.view(np.uint8).reshape(XB.shape[0], XB.shape[1], -1), axis=(0, 2)))[0]
            r["first_diff_row"] = int(diff[0]) if len(diff) else None
            r["n_diff_rows"] = int(len(diff))
        r["preds_equal"] = bool(np.array_equal(PA_, pbm))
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
    if a.tamper_boundary:
        caught = bool(rep["requests"]) and "merge_violation" in rep["requests"][-1]
        print(f"PROOF_RESULT: {'PROVEN' if caught else 'REFUTED'} negative control (boundary moved past the rows that "
              f"read the answer): {'MergeViolation raised' if caught else 'NOT caught'}")
        raise SystemExit(0 if caught else 1)
    if a.expect_fail:
        caught = not ok_all
        print(f"PROOF_RESULT: {'PROVEN' if caught else 'REFUTED'} negative control ({os.environ.get('NS14_IN_CTL')}): "
              f"{'caught' if caught else 'NOT caught'} "
              f"{[{k: v for k, v in r.items() if k.startswith(('v14', 'caches', 'residual'))} for r in rep['requests'][:1]]}")
        raise SystemExit(0 if caught else 1)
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
