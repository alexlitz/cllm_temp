"""(round 12, GPU TEST) evaluator v14's RECORD-mode paths against v13's token-mode path on the Doom stream (fp32, from a
seeded checkpoint; the netspeed gate feeds tokens, so the record branch of the `tok` kernel option, the lazy records
chunk without a prediction array and the merged request chunk as a lazy records chunk are compared here):

  A (reference)  V13Runner (v12's kernels, no option), eager, token chunks; a request's input rows fed serially at their
                 reserved positions (the dense path), as the serial loop does;
  B (under test) V14Runner: every plain chunk through feed_records_lazy (records rebuilt from the same tokens; checked:
                 expand(records) == tokens), every request through feed_records_merged_lazy -- alternately a chunk
                 ACROSS the request (reqs: rows before the boundary must not see the answer) and a chunk with the
                 answer as READY rows at its head.
Pass, per chunk: B's premise flags clear (resolve13), B's in-kernel comparison finds no mismatch against the reference
tokens (and A's predictions == the reference tokens), and after the commit every cache of B is byte-identical to A's
(positions, K, V, hash keys: the memory store's canonical state and the 30 structural caches) and next_pos equal.
With --preds B also keeps its prediction array (NS14_NOPRED=0) and it must equal A's on every stream row.
Controls (each must be caught): --ctl tok_bad (one static record field shifted in the kernels: a mismatch or a
failed premise), --ctl byte (one answer byte changed in B: the caches differ), --ctl boundary (the request's boundary
declared at the chunk end: the visibility check fails the premise), --ctl in_w / in_drop (the input-row kernel with a
head's weight halved / a head dropped: the caches differ).
*[draft -- AI-written, pending review]*
    cmp14.py --seed DIR --img IMG --out X.json [--requests 6] [--chunk 2100000] [--ctl NAME] [--preds]
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "r13"))


def digest(G):
    from c4_min.minparam_frames.doom_gpu import unique_caches
    h = hashlib.sha256()
    for c in unique_caches(G):
        for t in (c.pos, c.K, c.V, c.hk):
            h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--requests", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=2_100_000)
    ap.add_argument("--pre", type=int, default=70_000, help="stream rows before a request inside its chunk (multiple of 35)")
    ap.add_argument("--post", type=int, default=70_000)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--ctl", default=None, choices=[None, "tok_bad", "byte", "boundary", "in_w", "in_drop"])
    ap.add_argument("--preds", action="store_true")
    ap.add_argument("--kind", default="fp32", choices=["fp32", "fp64", "mixed-plan"])
    a = ap.parse_args()
    assert a.chunk % 35 == 0 and a.pre % 35 == 0 and a.post % 35 == 0
    if a.preds:
        os.environ["NS14_NOPRED"] = "0"
    from names13 import in_names
    ins = in_names(a.kind)["instart"]                   # (fp32: instart#158)
    if a.ctl == "in_w":
        os.environ["NS14_IN_CTL"] = "in_w=" + ins
    if a.ctl == "in_drop":
        os.environ["NS14_IN_CTL"] = "in_drophead=" + ins
    import numpy as np
    import torch
    from bench14 import records_of
    from c4_min.minparam_frames import codec as C, doom_frames as D, e1m1_faithful as EF
    from c4_min.minparam_frames.doom_gpu import load_caches, make_runner
    from c4_min.minparam_frames.doom_run import build_net
    from c4_min.minparam_frames.fastdraft import expand_host
    from c4_min.minparam_frames.frref import FastRef, FastStream
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    prog = EF.load_program(a.img, None, True)
    pin = D.entry_len_rows(prog)
    fr = FastRef(prog, EF.make_tool("script", "word", EF.E.read_wad()))
    s = FastStream(fr)
    s.load(st["stream"])
    n = st["S"]["n_em"]
    n_input = st["host"]["n_input"]
    spec, net = build_net(a.kind)
    GA = make_runner(net, a.dev, ev="v13")
    GB = make_runner(net, a.dev, ev="v14")
    if a.ctl == "tok_bad":
        GB.ctl11 = dict(tok_bad=2)
    dev = GB.dev
    for G in (GA, GB):
        load_caches(G, st["caches"])
        G.next_pos, G.n = st["next_pos"], st["n"]
    last = int(st["S"]["last"])
    rep = dict(kind=a.kind, seed=str(a.seed), chunk=a.chunk, ctl=a.ctl, preds=a.preds, chunks=[], kopt=os.environ.get("NS14_KOPT"))
    ok_all = True
    caught = None
    prc = None
    nreq = 0
    t0 = time.time()

    def recs_dev(d):
        r = records_of(np.asarray(d, np.uint16))
        chk = expand_host(r[:4096], np.empty(35 * 4096 + 64, np.uint16))[:35 * min(4096, len(r))]
        assert np.array_equal(chk, np.asarray(d[:len(chk)], np.uint16)), "records_of is not the inverse of the expansion"
        return torch.from_numpy(r.view(np.int32)).to(dev)

    def tok_dev(x):
        return torch.from_numpy(np.asarray(x, np.uint16).view(np.int16)).to(dev)

    def finish(kind, d, lz, pa, extra=None):
        """B's lazy chunk: commit, flags, mismatch; then the comparison with A"""
        nonlocal ok_all, caught
        r = dict(kind=kind, rows=len(d))
        r.update(extra or {})
        if lz is None:
            r.update(lazy=False)
            ok_all = False
            rep["chunks"].append(r)
            print(json.dumps(r), flush=True)
            return False
        preds, mm, tok = lz
        GB.commit_pending()
        acc = GB.resolve13(tok) if tok is not None else True
        mmv = int(mm.item()) if mm is not None else None
        r.update(lazy=tok is not None, premise_ok=bool(acc), mismatch=None if mmv == len(d) else mmv,
                 a_preds_ref=bool(np.array_equal(pa, np.asarray(d, np.int64))))
        if a.preds and preds is not None:
            r["preds_equal"] = bool(np.array_equal(preds.cpu().numpy().astype(np.int64), pa))
        if not acc:
            GB.rollback13(tok)
            r["rolled_back"] = True
        else:
            r["caches_equal"] = digest(GA) == digest(GB)
            r["next_pos_equal"] = GA.next_pos == GB.next_pos
        r["pass"] = bool(acc and r["mismatch"] is None and r["a_preds_ref"] and r.get("caches_equal") and
                         r.get("next_pos_equal") and r.get("preds_equal", True))
        ok_all = ok_all and r["pass"]
        rep["chunks"].append(r)
        print(json.dumps(r), flush=True)
        return r["pass"]

    first = True
    while nreq < a.requests and ok_all:
        full = np.asarray(s(n, a.chunk), np.int64)
        stop = np.nonzero((full == C.L_TOOL) | (full == C.L_HALT))[0]
        t = int(stop[0]) + 1 if len(stop) else len(full)
        assert t % 35 == 0, "the stream is not frame-aligned here"
        is_req = bool(len(stop)) and int(full[t - 1]) == C.L_TOOL
        pre = min(a.pre, t) if is_req else 0
        d = full[:t - pre]                       # plain rows before the request's chunk
        if len(d):
            inp = np.concatenate([[last], d[:-1]])
            pa = GA.feed_chunk(inp).cpu().numpy()
            if first:                            # the loop's first chunk: tokens on both
                pb = GB.feed_chunk(inp).cpu().numpy()
                r = dict(kind="first(tokens)", rows=len(d), a_preds_ref=bool(np.array_equal(pa, d)),
                         preds_equal=bool(np.array_equal(pa, pb)), caches_equal=digest(GA) == digest(GB))
                r["pass"] = all(r[k] for k in ("a_preds_ref", "preds_equal", "caches_equal"))
                ok_all = ok_all and r["pass"]
                rep["chunks"].append(r)
                print(json.dumps(r), flush=True)
                first = False
            else:
                rd = recs_dev(d)
                lz = GB.feed_records_lazy(rd, prc, len(d) // 35, False)
                finish("records", d, lz, pa)
            prc = recs_dev(d[-35:])[-1].clone()
            n += len(d)
            last = int(d[-1])
        if not is_req or not ok_all:
            continue
        # ---- the request: `pre` rows up to and including the TOOL_CALL, its answer, then `post` rows
        dq = full[t - pre:t]
        add = bytes(s.events[n + pre - 1])
        nb = len(add)
        itok = np.array([C.L_IS0 + b for b in add], np.int64)
        ipos = np.array([pin + 1 + n_input + j for j in range(nb)], np.int64)
        nxt = np.asarray(s(n + pre, a.post), np.int64)
        stop2 = np.nonzero((nxt == C.L_TOOL) | (nxt == C.L_HALT))[0]
        kk = (int(stop2[0]) // 35) * 35 if len(stop2) else len(nxt)       # whole frames before the next request
        nxt = nxt[:kk]
        across = nreq % 2 == 0
        itB = itok.copy()
        if a.ctl == "byte":
            itB[-1] = C.L_IS0 + ((add[-1] ^ 1) & 255)
        if across and len(nxt):
            # A: rows up to the request, the answer at its positions, the rows after (serial)
            pa0 = GA.feed_chunk(np.concatenate([[last], dq[:-1]])).cpu().numpy()
            GA.feed_chunk(itok, positions=ipos)
            pa1 = GA.feed_chunk(np.concatenate([[int(dq[-1])], nxt[:-1]])).cpu().numpy()
            dd = np.concatenate([dq, nxt])
            b = nb + len(dq)                     # the boundary row (merged-row index): its input token is the TOOL_CALL
            if a.ctl == "boundary":
                b = nb + len(dd)
            lz = GB.feed_records_merged_lazy(recs_dev(dd), prc, len(dd) // 35, False, tok_dev(itB), ipos,
                                             [(int(ipos[0]), int(ipos[-1]) + 1, b)], 0)
            good = finish("merged(across)", dd, lz, np.concatenate([pa0, pa1]), dict(input_rows=nb, before=len(dq)))
            n += len(dd)
            last = int(dd[-1])
            prc = recs_dev(dd[-35:])[-1].clone()
        else:
            # the rows up to the request as a plain chunk on both; then the answer as READY rows + the rows after
            if len(dq):
                pa0 = GA.feed_chunk(np.concatenate([[last], dq[:-1]])).cpu().numpy()
                lz = GB.feed_records_lazy(recs_dev(dq), prc, len(dq) // 35, False)
                finish("records", dq, lz, pa0)
                prc = recs_dev(dq[-35:])[-1].clone()
                n += len(dq)
                last = int(dq[-1])
            if not len(nxt):
                break
            GA.feed_chunk(itok, positions=ipos)
            pa1 = GA.feed_chunk(np.concatenate([[last], nxt[:-1]])).cpu().numpy()
            lz = GB.feed_records_merged_lazy(recs_dev(nxt), prc, len(nxt) // 35, False, tok_dev(itB), ipos, [], nb)
            good = finish("merged(ready)", nxt, lz, pa1, dict(input_rows=nb))
            n += len(nxt)
            last = int(nxt[-1])
            prc = recs_dev(nxt[-35:])[-1].clone()
        n_input += nb
        nreq += 1
        if a.ctl in ("byte", "boundary", "in_w", "in_drop") and not good:
            caught = rep["chunks"][-1]
            break
    rep["seconds"] = round(time.time() - t0, 1)
    rep["requests"] = nreq
    rep["stats"] = {k: v for k, v in GB.stats.items() if k.startswith(("v14", "v13", "safe", "v12_merge"))}
    rep["pass"] = ok_all
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    nrec_ch = sum(1 for r in rep["chunks"] if r["kind"] == "records")
    nmer = sum(1 for r in rep["chunks"] if r["kind"].startswith("merged"))
    rows = sum(r["rows"] for r in rep["chunks"])
    if a.ctl:
        got = not ok_all
        why = next((r for r in rep["chunks"] if not r.get("pass")), None)
        print(f"PROOF_RESULT: {'PROVEN' if got else 'REFUTED'} negative control {a.ctl}: {'caught' if got else 'NOT caught'} "
              f"{json.dumps({k: v for k, v in (why or {}).items() if k != 'rows'})}")
        raise SystemExit(0 if got else 1)
    print(f"PROOF_RESULT: {'PROVEN' if ok_all else 'REFUTED'} v14 record-mode paths == v13 token-mode serial feeds on the "
          f"Doom stream ({rows} rows: {nrec_ch} lazy records chunks, {nmer} merged request chunks as lazy records chunks over "
          f"{nreq} requests{', prediction arrays compared' if a.preds else ''}): premises clear, no mismatch against the "
          f"reference tokens, every cache byte-identical after every commit; {json.dumps(rep['stats'])}")
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
