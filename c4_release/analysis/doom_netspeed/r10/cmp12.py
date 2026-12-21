"""(round 10) v12 vs a reference evaluator (v11 / v2) on K chunks of the Doom stream from the seeded checkpoint: every
prediction and the canonical state of every cache after every chunk (sha256 of pos / K / V bytes) compared.
*[draft -- AI-written, pending review]*

    cmp12.py --seed $S/seed_e_fp32 --chunks 5 --chunk 8400000 --dev cuda:1 [--ref v11] [--sub 4]
"""
import argparse
import hashlib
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
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=8_400_000)
    ap.add_argument("--sub", type=int, default=1, help="feed each chunk as this many sub-chunks (more commits)")
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--ref", default="v11")
    ap.add_argument("--ev", default="v12")
    a = ap.parse_args()
    import numpy as np
    import torch
    from c4_min.minparam_frames.doom_gpu import load_caches, make_runner, unique_caches
    from c4_min.minparam_frames.doom_run import build_net
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    toks = np.load(a.seed / f"tokens_{a.chunks}x{a.chunk}.npy").astype(np.uint16)
    spec, net = build_net("fp32")

    def run(ev):
        G = make_runner(net, a.dev, ev=ev)
        load_caches(G, st["caches"])
        G.next_pos, G.n = st["next_pos"], st["n"]
        last = st["S"]["last"]
        out = []
        n = 0
        step = a.chunk // a.sub
        while n + step <= len(toks):
            d = torch.from_numpy(toks[n:n + step].view(np.int16)).to(G.dev)
            inp = torch.empty(step, dtype=torch.int16, device=G.dev)
            inp[:1].fill_(last)
            inp[1:] = d[:-1]
            p = G.feed_chunk(inp, commit=True).cpu().numpy()
            hs = []
            for c in unique_caches(G):
                h = hashlib.sha256()
                for t in (c.pos, c.K, c.V):
                    h.update(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes())
                hs.append(h.hexdigest()[:16])
            out.append(dict(pred=hashlib.sha256(p.tobytes()).hexdigest()[:16],
                            pred_ok=bool(np.array_equal(p.astype(np.int64), toks[n:n + step].astype(np.int64))),
                            caches=hs))
            last = int(toks[n + step - 1])
            n += step
        stats = {k: v for k, v in G.stats.items() if isinstance(v, (int, float)) and k.startswith(("v1", "safe"))}
        mc = getattr(G, "_p11", None)
        if mc is not None and hasattr(mc.memcache, "stats_ht"):
            stats["ht"] = mc.memcache.stats_ht
        del G
        torch.cuda.empty_cache()
        return out, stats

    r_ref, s_ref = run(a.ref)
    r_ev, s_ev = run(a.ev)
    same = [x == y for x, y in zip(r_ref, r_ev)]
    print(json.dumps(dict(ref=a.ref, ev=a.ev, chunks=len(same), equal=sum(same), all_equal=all(same) and len(r_ref) == len(r_ev),
                          preds_ok=[x["pred_ok"] for x in r_ev], stats_ref=s_ref, stats_ev=s_ev,
                          diff=[(i, x, y) for i, (x, y) in enumerate(zip(r_ref, r_ev)) if x != y][:3])), flush=True)


if __name__ == "__main__":
    main()
