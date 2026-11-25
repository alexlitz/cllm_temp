#!/usr/bin/env python3
r"""unitwise05b_divproof.py — CEGIS against the existing v4 divide proof: write the divide
units of a COMPOSED (unit-wise trained) sparse export in the units-file format of
analysis/proof_05b_radix16/extract.py, so that analysis/rebuild_05b_v4_divide/order_free.py
(the order-free exactness proof of every DIV/MOD accumulator, all 32-bit a, b, every fp32
summation order incl. FMA) runs unchanged on the trained weights.

*[draft — AI-written, pending review]*

The template is ~/c4_runs/v4_divide/units_v4b.json (the extraction whose divide units are
the v4 divide units; checked here entry by entry against the canonical v4 npz before any
substitution).  Every divide unit's gate / up / down dictionary is replaced by the
composed export's values (a unit the composed model removed becomes empty).  Layout,
flags and census fields are the template's (they describe channels, not values).

  python unitwise05b_divproof.py --npz ~/c4_runs/train_followups/u05b/composed_trained.sparse.npz \
      --out ~/c4_runs/train_followups/u05b/units_trained.json
  RADIX16_UNITS=<out> python analysis/rebuild_05b_v4_divide/order_free.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import unitwise05b as U  # noqa: E402

TEMPLATE = Path.home() / "c4_runs" / "v4_divide" / "units_v4b.json"


def unit_dicts(z, info, L):
    p = f"model.layers.{L}.mlp."
    out = {}
    for name in ("gate_proj", "up_proj", "down_proj"):
        r, c, v = U.coo(z, info, p + name + ".weight")
        out[name] = (r, c, v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T = json.load(open(TEMPLATE))
    zc, ic = U.load_npz()
    zt = np.load(a.npz)
    it = json.loads(bytes(zt["meta"]).decode())
    changed = removed = same = 0
    for Ls, (s, e) in T["range"].items():
        L = int(Ls)
        if e <= s:
            continue
        dc, dt = unit_dicts(zc, ic, L), unit_dicts(zt, it, L)

        def get(d, h):
            gr, gc, gv = d["gate_proj"]; ur, uc, uv = d["up_proj"]; dr, dcol, dv = d["down_proj"]
            return [{int(c): float(v) for c, v in zip(gc[gr == h], gv[gr == h])},
                    {int(c): float(v) for c, v in zip(uc[ur == h], uv[ur == h])},
                    {int(r): float(v) for r, v in zip(dr[dcol == h], dv[dcol == h])}]
        for k, h in enumerate(range(s, e)):
            tmpl = [{int(c): v for c, v in x.items()} for x in T["units"][Ls][k]]
            assert get(dc, h) == tmpl, (L, h)        # template == canonical v4 npz
            new = get(dt, h)
            if new == tmpl:
                same += 1
            elif not any(new):
                removed += 1
            else:
                changed += 1
            T["units"][Ls][k] = [{str(c): v for c, v in x.items()} for x in new]
    T["state_dict_sha256"] = it.get("state_dict_sha256", "?")
    T["composed_from"] = str(a.npz)
    blob = json.dumps(T, sort_keys=True)
    open(a.out, "w").write(blob)
    print(dict(identical=same, changed=changed, removed=removed,
               sha=hashlib.sha256(blob.encode()).hexdigest()))


if __name__ == "__main__":
    main()
