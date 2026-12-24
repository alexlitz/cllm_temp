"""(round 11) evaluator v13's lazy acceptance on the real store, directly (GPU TEST):
  A  reference: chunks 1, 2, 3 of the Doom stream from the frame-0 seed, eager (v12's path), committed; the store's table
     and every structural cache recorded after each chunk;
  B  chunk 1 eager; chunk 2 evaluated and its commit launched as a LAZY chunk with its premise flag forced to 1 (the
     sticky abort set on the device before the guarded write) -> the store's table bit-identical to after chunk 1 (an
     aborted chunk writes nothing); the rollback restores the host state (next_pos, n, the structural caches' entries,
     the frame anchor/context) == after chunk 1; then chunks 2, 3 eager -> predictions, table and caches == A's;
  C  the same as B with the premise clear (abort 0): the lazy commit == the eager commit (table == A after chunk 2);
  control  B with the guard removed (NS13_CTL noguard): the table after the aborted commit differs (caught).
*[draft -- AI-written, pending review]*
    guard13_test.py --seed DIR --out X.json [--dev cuda:1] [--chunk 2100000]
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--chunk", type=int, default=2_100_000)
    ap.add_argument("--kind", default="fp32", choices=["fp32", "fp64", "mixed-plan"])
    a = ap.parse_args()
    import numpy as np
    import torch
    from c4_min.minparam_frames.doom_gpu import load_caches, make_runner
    from c4_min.minparam_frames.doom_run import build_net
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    tf = sorted(a.seed.glob("tokens_*x*.npy"))[0]
    toks = np.load(tf).astype(np.uint16)
    assert len(toks) >= 4 * a.chunk + 1
    spec, net = build_net(a.kind)
    G = make_runner(net, a.dev, ev=os.environ.get("GUARD_EV", "v13"))     # (round 12: GUARD_EV=v14)
    dev = G.dev
    assert getattr(G, "_v13", False)

    def reset():
        load_caches(G, st["caches"])
        G.next_pos, G.n = st["next_pos"], st["n"]
        G._smax = {}
        G._ctx = None
        G._anchor = None
        G._abort13.zero_()
        G._lazy_tok = None

    def inp(k):
        last = int(st["S"]["last"]) if k == 0 else int(toks[k * a.chunk - 1])
        x = np.empty(a.chunk, np.uint16)
        x[0] = last
        x[1:] = toks[k * a.chunk:(k + 1) * a.chunk - 1]
        return torch.from_numpy(x.view(np.int16)).to(dev)

    def table():
        """the store's canonical state (every slot's entries sorted by (hash, position): htstore.table_state, the
        gate's mapping; the raw slot layout depends on the order concurrent claims land in)"""
        from c4_min.minparam_frames.htstore import table_state
        torch.cuda.synchronize(dev)
        return [x.clone() for x in table_state(G._p11.memcache)]

    def caches():
        out = []
        P = G._p11
        for n in P.sheads:
            hd = P.heads[n][1]
            if hd["own"]:
                c = hd["cache"]
                out += [c.pos.clone(), c.K.clone(), c.V.clone()]
        return out + [torch.tensor([G.next_pos, G.n])]

    def same(x, y):
        return len(x) == len(y) and all(u.shape == v.shape and bool(torch.equal(u.view(torch.uint8) if u.is_floating_point()
                                                                               else u, v.view(torch.uint8)
                                                                               if v.is_floating_point() else v))
                                        for u, v in zip(x, y))

    def eager(k):
        p = G.feed_chunk(inp(k), commit=False)
        G.commit_pending()
        torch.cuda.synchronize(dev)
        return p.clone()

    def lazy(k, abort):
        snap = G._snap13()
        p = G.feed_chunk(inp(k), commit=False)          # (the store path: its commit pending, _ht_pend set)
        assert G._ht_pend is not None, "chunk did not run the store path"
        tok = dict(snap=snap, pin=torch.zeros(2, dtype=torch.int32).pin_memory(), ev=None, i=k)
        G._lazy_tok = tok
        if abort:
            G._fail.fill_(1)                              # (the chunk's premise flag: set on the device)
        G.commit_pending()
        torch.cuda.synchronize(dev)
        return p.clone(), tok

    res = {}
    # A: chunks 0..3 eager (chunk 0 runs v10's path and builds the context; the store's table is current from chunk 1)
    reset()
    pA, tA, cA = [], [], []
    for k in range(4):
        pA.append(eager(k))
        tA.append(table() if k >= 1 else None)
        cA.append(caches())
    # B: chunk 2 lazy with its premise flag set -> nothing written; rollback; chunks 2, 3 eager == A
    reset()
    eager(0)
    eager(1)
    pB2, tok = lazy(2, abort=True)
    res["B_flag_read"] = not G.resolve13(tok)
    res["B_table_unchanged_by_aborted_commit"] = same(table(), tA[1])
    G.rollback13(tok)
    res["B_host_state_restored"] = same(caches(), cA[1])
    p2 = eager(2)
    p3 = eager(3)
    res["B_redo_preds_equal"] = bool(torch.equal(p2, pA[2]) and torch.equal(p3, pA[3]))
    res["B_redo_tables_equal"] = same(table(), tA[3])
    res["B_redo_caches_equal"] = same(caches(), cA[3])
    # C: chunk 2 lazy with its premise clear == eager
    reset()
    eager(0)
    eager(1)
    pC2, tok = lazy(2, abort=False)
    res["C_accepted"] = bool(G.resolve13(tok))
    res["C_table_equal"] = same(table(), tA[2])
    res["C_caches_equal"] = same(caches(), cA[2])
    res["C_preds_equal"] = bool(torch.equal(pC2, pA[2]))
    p3 = eager(3)
    res["C_next_equal"] = bool(torch.equal(p3, pA[3])) and same(table(), tA[3])
    # control: the guard removed -> the aborted chunk's entries reach the table (caught: the table differs)
    reset()
    eager(0)
    eager(1)
    G._ctl13["noguard"] = 2
    snap = G._snap13()
    G.feed_chunk(inp(2), commit=False)
    tok = dict(snap=snap, pin=torch.zeros(2, dtype=torch.int32).pin_memory(), ev=None, i=2)
    G._lazy_tok = tok
    G._fail.fill_(1)
    G.commit_pending()
    torch.cuda.synchronize(dev)
    res["control_noguard_caught"] = not same(table(), tA[1])
    G._ctl13.pop("noguard", None)
    ok = all(res.values())
    Path(a.out).write_text(json.dumps(dict(checks=res, chunk=a.chunk, seed=str(a.seed)), indent=1))
    print("PROOF_RESULT:", "PROVEN" if ok else "REFUTED", json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
