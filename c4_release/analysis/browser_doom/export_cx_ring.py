#!/usr/bin/env python3
"""export_cx_ring.py -- export the fly's CX ring-attractor topology (the REAL
FlyWire v783 connectome ring) to web/cx_ring.json so the browser compass
(web/cx_compass.js) can run the SAME ring-attractor dynamics as
analysis/videos/cx_ring_attractor.py without shipping the 850 MB connectome.

It reuses cx_ring_attractor.extract_cx_subgraph + build_ring (real connectome
extraction: 47 EPG heading cells, ring order recovered by spectral embedding of
shared-partner similarity, EPG-EPG excitation kernel, 42 Delta7 + 42 PEN cells).
The recurrent-excitation kernel is ROW-NORMALISED here (the browser multiplies by
g_exc at runtime, exactly like simulate_bump).

Needs the connectome (or its /tmp cache):
  C4_FLYWIRE_ANNO / C4_FLYWIRE_CONN  (see cx_ring_attractor.py defaults)

Output: web/cx_ring.json  (~48 KB; committed so the page runs standalone).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEOS = os.path.join(HERE, "..", "videos")
sys.path.insert(0, VIDEOS)
from cx_ring_attractor import extract_cx_subgraph, build_ring  # noqa: E402


def main():
    neu, edg = extract_cx_subgraph()
    ring = build_ring(neu, edg)
    W = ring["W_exc"].astype(float)
    Wn = W / (W.sum(1, keepdims=True) + 1e-9)   # row-normalised (JS scales by g_exc)
    out = {
        "n": int(ring["n"]),
        "ring_theta": [float(x) for x in ring["ring_theta"]],
        "order": [int(x) for x in ring["order"]],
        "W_exc_norm": [[float(v) for v in row] for row in Wn],
        "n_delta7": int(ring["n_delta7"]),
        "n_pen": int(ring["n_pen"]),
        "n_total": int(ring["n_total"]),
        "n_edges": int(ring["n_edges"]),
    }
    dst = os.path.join(HERE, "web", "cx_ring.json")
    with open(dst, "w") as f:
        json.dump(out, f)
    print(f"wrote {dst}: {out['n']} EPG heading cells, {out['n_delta7']} Delta7, "
          f"{out['n_pen']} PEN, {out['n_total']} neurons, {out['n_edges']:,} synapses "
          f"(real FlyWire connectome)")


if __name__ == "__main__":
    main()
