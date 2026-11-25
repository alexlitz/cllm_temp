"""Exploration: list, per attention head of the 0.5B weights, the residual bands its
Q/K pairs read, the V sources and o_proj destinations (from the npz)."""
import sys, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "proof_05b_step"))
import p05b_model as PM  # noqa: E402
from c4_min import autonomous_qwen05b_divmod_endpark as E  # noqa: E402

B = E.Bands()
BANDS = sorted([(k, v) for k, v in vars(B).items() if isinstance(v, tuple) and len(v) == 2
                and all(isinstance(x, int) for x in v)], key=lambda kv: (kv[1][0], -kv[1][1]))


def nm(d):
    c = [(n, k, s) for k, (s, n) in BANDS if s <= d < s + n]
    if not c:
        return f"d{d}"
    n, k, s = min(c)
    return f"{k}[{d - s}]" if n > 1 else k


def short(dims):
    g = collections.OrderedDict()
    for d in sorted(dims):
        n = nm(int(d))
        g.setdefault(n.split('[')[0], []).append(n)
    return ", ".join(f"{b}x{len(v)}" if len(v) > 1 else v[0] for b, v in g.items())


def main():
    raw = PM._raw()

    def M(key):
        i, v, (o, inn) = raw[key]
        return i // inn, i % inn, v

    for L in range(24):
        r, c, v = M(f"model.layers.{L}.self_attn.q_proj.weight")
        if len(v) == 0:
            continue
        kr, kc, _ = M(f"model.layers.{L}.self_attn.k_proj.weight")
        vr, vc, _ = M(f"model.layers.{L}.self_attn.v_proj.weight")
        orr, oc, _ = M(f"model.layers.{L}.self_attn.o_proj.weight")
        print("=== L", L)
        for g in range(2):
            pk = {}
            for j in range(32):
                sel = np.isin(kr, [g * 64 + j, g * 64 + j + 32])
                if sel.any():
                    pk[j] = short(set(kc[sel]))
            print(" kv", g, "K:", pk)
        for h in range(14):
            g = h // 7
            pq = {}
            for j in range(32):
                sel = np.isin(r, [h * 64 + j, h * 64 + j + 32])
                if sel.any():
                    pq[j] = short(set(c[sel]))
            osel = (oc >= h * 64) & (oc < h * 64 + 64)
            if not osel.any() and not pq:
                continue
            vd = set(oc[osel] % 64)
            vsel = np.isin(vr, [g * 64 + d for d in vd])
            print("  h", h, "Q", pq, "| V<-", short(set(vc[vsel])), "| O->", short(set(orr[osel])))


if __name__ == "__main__":
    main()
