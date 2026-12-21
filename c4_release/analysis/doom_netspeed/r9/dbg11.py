"""(round 9 development) v11 vs v2 on one program: the first differing (row, lane) values with their writers.
*[draft -- AI-written, pending review]*"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tests"))
import numpy as np  # noqa: E402

from c4_min.minparam_frames import codec as C, run as RR  # noqa: E402
from c4_min.minparam_frames.batch_u_check import get  # noqa: E402
from c4_min.minparam_frames.doom_gpu import make_runner  # noqa: E402
from c4_min.minparam_frames.netspeed_gate import cases  # noqa: E402

dev = os.environ.get("DEV", "cuda:1")
chunk = int(os.environ.get("CHUNK", "280"))
spec, net = get("fp32", "doom")
G2 = make_runner(net, dev, check=True, ev="v2")
G11 = make_runner(net, dev, ev="v11")
P = G11._p11
todo = cases(os.environ.get("WHAT", "both"), os.environ.get("SHARD", "0/4"), 2)
name, code = todo[int(os.environ.get("PROG", "0"))]
ref, want = RR.reference_tokens(code)
want = [x - C.VBASE for x in want]
prompt = [x - C.VBASE for x in C.build_prompt(code, fetch24=True)]
seq = prompt + want[:-1]
bounds = [0, len(prompt)] + list(range(len(prompt) + chunk, len(seq), chunk)) + [len(seq)]
inv = {v: k for k, v in spec.lanes.items()}
writers = {}
for li, L in enumerate(P.cells):
    for x in L:
        for l in x["writes"]:
            writers.setdefault(l, []).append((li, x["name"]))
G2.reset()
G11.reset()
nshow = int(os.environ.get("NSHOW", "12"))
for a, b in zip(bounds[:-1], bounds[1:]):
    p2 = G2.feed_chunk(np.asarray(seq[a:b], np.int64), record=True).cpu().numpy()
    X2 = G2.last_X.T.cpu().numpy()
    G11.last_v11 = None
    p11 = G11.feed_chunk(np.asarray(seq[a:b], np.int64), record=True).cpu().numpy()
    v = G11.last_v11
    if v is None:
        print("chunk", a, b, "not v11", "safe", G11.stats.get("safe_retries"))
        continue
    recP = v["recP"].T.cpu().numpy()
    recM = v["recM"].T.cpu().numpy()
    cls = v["cls"].cpu().numpy()
    c0 = v["c0"]
    shown = 0
    for nm_, rec in (("P", recP), ("M", recM)):
        m = ~np.isnan(rec)
        diff = m & (rec.view(np.uint32) != X2.view(np.uint32))
        for r in np.nonzero(diff.any(axis=1))[0]:
            L = (r - c0) % 35
            k = (r - c0) // 35
            oc = int(cls[k]) if 0 <= k < len(cls) else -1
            ocn = P.classes10[oc]["name"] if 0 <= oc < len(P.classes10) else str(oc)
            lanes = np.nonzero(diff[r])[0]
            info = []
            for g in lanes[:6]:
                n = inv[g]
                st = P.MT_step.get(oc) if L == 0 else None
                ws = writers.get(n, [])
                if L == 0 and st is not None:
                    wtxt = [(li, w, ("M" if w in st["incM"] else "") + ("T" if w in st["incT"] else "") + ("P" if w in P.P_step["inc"] else "")) for li, w in ws][:6]
                else:
                    wtxt = [(li, w, ("M" if w in P.M_rows[L]["inc"] else "") + ("P" if w in P.P_rows[L]["inc"] else "")) for li, w in ws][:6]
                info.append((n, float(X2[r, g]), float(rec[r, g]), wtxt))
            print(nm_, "chunk", a, "row", a + r, "local", L, P.lay[L], "opc", ocn, "ndiff", len(lanes), info)
            shown += 1
            if shown >= nshow:
                break
    bad = np.nonzero(p11 != p2)[0]
    print("chunk", a, b, "c0", c0, "pred diffs", len(bad), [(int(a + i), int((i - c0) % 35), int(p2[i]), int(p11[i])) for i in bad[:6]])
    if shown or len(bad):
        break
