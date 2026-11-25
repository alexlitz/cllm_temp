"""BATTERY (not proof): the whole DIV/MOD div-unit chain L2..L23 in fp32 under adversarial
summation orders, compared value-for-value with exact arithmetic.

Every dot product (gate, up) and every down_proj row is summed sequentially in fp32 in the given
order: 'seq' (ascending index), 'posfirst' (all positive products first, then the negative ones),
'negfirst', 'absdesc' (largest magnitude first), 'absasc'; 'fma' = ascending with fused adds.
The reference is the same chain in float64 with exact SiLU regimes (SES; float64 is exact for
these dyadic values).  Reports the first layer/channel where any fp32 value differs from the
exact one, and the decoded q / r.

  RADIX16_UNITS=~/c4_runs/v4_divide/units_v4.json python chain_orders.py --n 4000 --orders posfirst,negfirst
"""
import argparse, os, sys, json, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "proof_05b_radix16"))
from core import U, UNITS_FILE, units, ONE, OD, OM, QB, VBIT  # noqa: E402
import torch  # noqa: E402

f32 = np.float32
AZB, CMP, MID = U["AZB"], U["CMP_STK"], U["mid_ax"]
LAYERS = list(range(2, 24))
D = 896


def silu32(g):
    return torch.nn.functional.silu(torch.from_numpy(np.ascontiguousarray(g, dtype=f32))).numpy()


def ordered_sum(P, order):
    """P: [N, n] float32 products; returns fp32 sequential sum per row in the given order."""
    N, n = P.shape
    if n == 0:
        return np.zeros(N, f32)
    if order in ("seq", "fma"):
        Q = P
    else:
        if order == "posfirst":
            key = np.where(P > 0, 0, 1)
        elif order == "negfirst":
            key = np.where(P < 0, 0, 1)
        elif order == "absdesc":
            key = -np.abs(P)
        elif order == "absasc":
            key = np.abs(P)
        idx = np.argsort(key, axis=1, kind="stable")
        Q = np.take_along_axis(P, idx, 1)
    acc = np.zeros(N, f32)
    for j in range(n):
        acc = (acc + Q[:, j]).astype(f32)
    return acc


def run(x0, order, exact):
    """x0: [N, D] float64 exact start.  exact=True: float64 SES; else fp32 in `order`."""
    x = x0.copy() if exact else x0.astype(f32)
    trace = []
    for L in LAYERS:
        us = units(L)
        H = np.zeros((len(x), len(us)), np.float64 if exact else f32)
        for j, (g, u, d) in enumerate(us):
            if exact:
                gv = sum(x[:, c] * w for c, w in g.items()) + np.zeros(len(x))
                uv = sum(x[:, c] * w for c, w in u.items()) + np.zeros(len(x))
                zone = (gv > -104) & (gv < 32) & (gv != 0) & (uv != 0)
                assert not zone.any(), (L, j, gv[zone][:3])
                H[:, j] = np.where(gv >= 32, gv, 0.0) * uv
            else:
                cg = sorted(g); cu = sorted(u)
                Pg = x[:, cg] * np.array([g[c] for c in cg], f32) if cg else np.zeros((len(x), 0), f32)
                Pu = x[:, cu] * np.array([u[c] for c in cu], f32) if cu else np.zeros((len(x), 0), f32)
                if order == "fma":
                    gv = np.zeros(len(x), np.float64); uv = np.zeros(len(x), np.float64)
                    for k, c in enumerate(cg):
                        gv = (gv + x[:, c].astype(np.float64) * np.float64(f32(g[c]))).astype(f32).astype(np.float64)
                    for k, c in enumerate(cu):
                        uv = (uv + x[:, c].astype(np.float64) * np.float64(f32(u[c]))).astype(f32).astype(np.float64)
                    gv = gv.astype(f32); uv = uv.astype(f32)
                else:
                    gv = ordered_sum(Pg.astype(f32), order); uv = ordered_sum(Pu.astype(f32), order)
                H[:, j] = (silu32(gv) * uv).astype(f32)
        rows = {}
        for j, (g, u, d) in enumerate(us):
            for c, w in d.items():
                rows.setdefault(c, []).append((j, w))
        for c, lst in rows.items():
            js = [j for j, _ in lst]; ws = np.array([w for _, w in lst])
            if exact:
                x[:, c] = x[:, c] + (H[:, js] * ws).sum(1)
            else:
                P = (H[:, js] * ws.astype(f32)).astype(f32)
                x[:, c] = (x[:, c] + ordered_sum(P, "seq" if order == "fma" else order)).astype(f32)
        trace.append(x.copy())
    return trace


def start(pairs, od):
    N = len(pairs)
    x = np.zeros((N, D))
    x[:, ONE] = 1; x[:, OD if od else OM] = 1; x[:, MID] = 1
    a = np.array([p[0] for p in pairs], np.uint64); b = np.array([p[1] for p in pairs], np.uint64)
    for j in range(32):
        x[:, AZB + j] = np.where((b >> np.uint64(j)) & np.uint64(1), 1.5, -1.5)
        x[:, CMP + j] = np.where((a >> np.uint64(j)) & np.uint64(1), 1.5, -1.5)
    return x


def decode(x, pairs, od):
    bits = (x[:, QB:QB + 32] > 0.5).astype(np.uint64)
    v = (bits << np.arange(32, dtype=np.uint64)).sum(1)
    a = np.array([p[0] for p in pairs], np.uint64); b = np.array([p[1] for p in pairs], np.uint64)
    want = np.where(b == 0, 0, (a // np.maximum(b, 1)) if od else (a % np.maximum(b, 1)))
    return v, want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--orders", default="seq,posfirst,negfirst,absdesc,absasc,fma")
    ap.add_argument("--json")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    edges = [(0, 1), (1, 1), (0xFFFFFFFF, 1), (0xFFFFFFFF, 255), (0xFFFFFFFF, 256), (0xFFFFFFFF, 257),
             (0xFFFFFFFF, 65535), (0xFFFFFFFF, 65536), (0xFFFFFFFF, 0xFFFFFFFF), (0x80000000, 256),
             (0xFFFFFFFE, 0xFFFFFFFF), (0x12345678, 0x10101), (5, 0), (0xFFFFFFFF, 0x8000FFFF),
             (0xFFFF0000, 0xFFFF), (0xFFFFFFFF, 0x10000FFF), (254, 255), (0xFFFFFFFF, 0x1FFFF)]
    n = a.n
    au = rng.integers(0, 1 << 32, n, dtype=np.uint64)
    e = rng.integers(0, 33, n); bu = (rng.integers(0, 1 << 32, n, dtype=np.uint64) >> np.uint64(32)) | \
        np.array([int(rng.integers(0, 1 << int(k))) if k else 0 for k in e], np.uint64)
    pairs = edges + list(zip(au.tolist(), bu.tolist()))
    res = {"units": UNITS_FILE, "divide": U.get("divide", "v2"), "sha": U.get("state_dict_sha256", "?"),
           "pairs": len(pairs), "orders": {}}
    for od in (1, 0):
        x0 = start(pairs, od)
        ref = run(x0, None, True)
        v, want = decode(ref[-1], pairs, od)
        assert (v == want).all(), ("exact chain wrong", np.nonzero(v != want)[0][:5])
        for order in a.orders.split(","):
            tr = run(x0, order, False)
            first = None; worst = 0.0; nbad = 0
            for li, (X, R) in enumerate(zip(tr, ref)):
                diff = np.abs(X.astype(np.float64) - R)
                m = diff.max()
                if m > 0 and first is None:
                    r_, c_ = np.unravel_index(diff.argmax(), diff.shape)
                    first = dict(layer=LAYERS[li], channel=int(c_), pair=[int(p) for p in pairs[r_]],
                                 got=float(X[r_, c_]), exact=float(R[r_, c_]))
                worst = max(worst, float(m))
            vq, _ = decode(tr[-1].astype(np.float64), pairs, od)
            nbad = int((vq != want).sum())
            key = f"{'DIV' if od else 'MOD'}:{order}"
            res["orders"][key] = dict(value_exact=first is None, max_abs_dev=worst, first_dev=first,
                                      wrong_results=nbad)
            print(key, json.dumps(res["orders"][key]), flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    allex = all(r["value_exact"] for r in res["orders"].values())
    print(f"PROOF_RESULT: INCONCLUSIVE BATTERY {len(pairs)} pairs x DIV/MOD x {a.orders}: every channel of every "
          f"layer equal to exact arithmetic: {allex}; wrong q/r: {sum(r['wrong_results'] for r in res['orders'].values())}")


if __name__ == "__main__":
    main()
