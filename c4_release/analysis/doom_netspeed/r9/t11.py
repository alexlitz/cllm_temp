"""(round 9 development check) v11 vs v2 on a few corpus / battery programs: predictions, caches, recorded lanes.
*[draft -- AI-written, pending review]*"""
import os
import sys
import time

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tests"))
import numpy as np  # noqa: E402

from c4_min.minparam_frames import codec as C, run as RR  # noqa: E402
from c4_min.minparam_frames import netspeed_gate9 as G9M  # noqa: E402
from c4_min.minparam_frames.batch_u_check import get  # noqa: E402
from c4_min.minparam_frames.doom_gpu import make_runner  # noqa: E402
from c4_min.minparam_frames.netspeed_gate import cases  # noqa: E402

dev = os.environ.get("DEV", "cuda:1")
lim = int(os.environ.get("LIM", "2"))
chunk = int(os.environ.get("CHUNK", "280"))
spec, net = get("fp32", "doom")
t = time.time()
G2 = make_runner(net, dev, check=True, ev="v2")
G11 = make_runner(net, dev, ev="v11")
print("runners", round(time.time() - t, 1), G11.stats.get("v11"), flush=True)
todo = cases(os.environ.get("WHAT", "both"), os.environ.get("SHARD", "0/4"), 2)[:lim]
inv = {v: k for k, v in spec.lanes.items()}
for name, code in todo:
    ref, want = RR.reference_tokens(code)
    if ref["status"] != "halted":
        continue
    want = [x - C.VBASE for x in want]
    prompt = [x - C.VBASE for x in C.build_prompt(code, fetch24=True)]
    seq = prompt + want[:-1]
    bounds = [0, len(prompt)] + list(range(len(prompt) + chunk, len(seq), chunk)) + [len(seq)]
    res = {}
    for tag, G in (("v2", G2), ("v11", G11)):
        G.reset()
        preds, X, cst, v11 = [], [], [], []
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b <= a:
                continue
            G.last_v11 = None
            p = G.feed_chunk(np.asarray(seq[a:b], np.int64), record=True)
            preds.append(p.cpu().numpy().astype(np.int64))
            X.append(G.last_X.T.cpu().numpy())
            cst.append(G9M.caches_state(G))
            v11.append(getattr(G, "last_v11", None) is not None)
        res[tag] = (np.concatenate(preds), np.concatenate(X), cst, v11)
    p2, X2, c2, _ = res["v2"]
    p11, X11, c11, used = res["v11"]
    got = p11[len(prompt) - 1:]
    okp = np.array_equal(p11, p2)
    okw = len(got) == len(want) and np.array_equal(got, np.array(want))
    nbad = int((p11 != p2).sum())
    first = int(np.nonzero(p11 != p2)[0][0]) if nbad else -1
    cbad = [i for i, (x, y) in enumerate(zip(c2, c11))
            if not all(u.shape == v.shape and np.array_equal(u.view(np.uint8), v.view(np.uint8)) for s, t_ in zip(x, y) for u, v in zip(s, t_))]
    # lanes: every non-NaN v11 lane bit-identical to v2
    m = ~np.isnan(X11)
    diff = m & (X11.view(np.uint32) != X2.view(np.uint32))
    lanes_bad = sorted({inv[j] for j in np.nonzero(diff.any(axis=0))[0]})
    rows_bad = np.nonzero(diff.any(axis=1))[0]
    print(name, "rows", len(seq), "v11 chunks", sum(used), "/", len(used), "preds==v2", okp, "nbad", nbad, "first", first,
          "(prompt", len(prompt), ") ==want", okw, "cache diffs", cbad[:5], "lanes compared", int(m.sum()),
          "lane diffs", int(diff.sum()), lanes_bad[:12], "rows", rows_bad[:8].tolist(), "stats", {k: v for k, v in G11.stats.items() if k.startswith(("v11", "safe"))},
          flush=True)
    if nbad:
        for i in np.nonzero(p11 != p2)[0][:8]:
            print("  row", i, "local", (i - len(prompt) + 1) % 35, "v2", p2[i], "v11", p11[i])
