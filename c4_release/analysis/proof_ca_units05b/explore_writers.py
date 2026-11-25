"""Exploration: who writes given bands (attention o_proj / FFN down_proj, per layer),
and which lanes those FFN units read (gate / up)."""
import sys, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from explore_heads import PM, B, nm, short  # noqa: E402

raw = PM._raw()


def M(key):
    i, v, (o, inn) = raw[key]
    return i // inn, i % inn, v


def main(names):
    dims = []
    for n in names:
        s, w = getattr(B, n)
        dims += list(range(s, s + w))
    dims = set(dims)
    for L in range(24):
        orr, oc, ov = M(f"model.layers.{L}.self_attn.o_proj.weight")
        sel = np.isin(orr, list(dims))
        if sel.any():
            print(f"L{L} attn heads", sorted(set(oc[sel] // 64)), "->", short(set(orr[sel])))
        dr, dc, dv = M(f"model.layers.{L}.mlp.down_proj.weight")
        sel = np.isin(dr, list(dims))
        if not sel.any():
            continue
        units = sorted(set(dc[sel]))
        gr, gc, gv = M(f"model.layers.{L}.mlp.gate_proj.weight")
        ur, uc, uv = M(f"model.layers.{L}.mlp.up_proj.weight")
        reads_g = collections.Counter()
        reads_u = collections.Counter()
        for u in units:
            for c in gc[gr == u]:
                reads_g[nm(int(c)).split('[')[0]] += 1
            for c in uc[ur == u]:
                reads_u[nm(int(c)).split('[')[0]] += 1
        print(f"L{L} ffn {len(units)} units -> {short(set(dr[sel]))}\n   gate reads {dict(reads_g)}\n   up reads {dict(reads_u)}")


if __name__ == "__main__":
    main(sys.argv[1:])
