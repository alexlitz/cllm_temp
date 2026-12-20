#!/usr/bin/env python3
"""Print the v6 evaluator's per-chunk schedule for a build: sublayers, heads (all-row / step / fused /
content), FFN parts (units, terms, outputs), the unembedding and embedding sizes.
*[draft -- AI-written, pending review]*
    schedule5.py [fp32|fp64|mixed-plan] [DEV]"""
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    from c4_min.minparam_frames.doom_gpu import make_runner
    from c4_min.minparam_frames.doom_run import build_net
    kind = sys.argv[1] if len(sys.argv) > 1 else "fp32"
    dev = sys.argv[2] if len(sys.argv) > 2 else "cuda:1"
    spec, net = build_net(kind)
    G = make_runner(net, dev, ev="v6")
    print("D", G.D, "nA", G.nA, "nB", G.nB, "step_ready", G._step_ready)
    U = G.U4
    ul, uw = U.lane.cpu().numpy(), U.w.cpu().numpy()
    print("unembed out", U.out, "P", U.P, "nnz", int((uw != 0).sum()), "distinct lanes",
          len(np.unique(ul[uw != 0])), "bias", U.b is not None)
    print("embed lanes", G.elanes.numel(), "pos lane", G.pos_lane)
    for li, L in enumerate(G.L):
        if L is None:
            continue
        if L["kind"] == "attn":
            hs = L["heads"]
            print(f"L{li} attn heads={len(hs)} step={sum(h['step'] for h in hs)} own={sum(bool(h['own']) for h in hs)} "
                  f"fusedq={sum('odesc5' in h for h in hs)} cam={sum(h['cache'].cam for h in hs)}",
                  sorted(collections.Counter(h["h"].name.split("#")[0] for h in hs).items()))
        else:
            s = []
            for d, C, cast in L["parts"]:
                for w in ("ns", "all"):
                    g = d[w]
                    if g is None:
                        continue
                    s.append(f"{w}:H={int(g['H'])},P={g['Win4'].P},out={g['Wo'].out}{',f32' if cast is not None else ''}")
            if s:
                print(f"L{li} ffn", " ".join(s), "NSRUN" if li in G._fused else "", "STRUN" if li in G._sfused else "")


if __name__ == "__main__":
    main()
