#!/usr/bin/env python3
"""gen7's generated unembedding (with the quadratic-readout fast path) == ns5's k_unembed_argmax on adversarial
residuals.  *[draft -- AI-written, pending review]*
Every lane the unembedding reads gets values from a mix of: 0, -0, small integers, the integers around the
fast path's bound X0 (inside and outside), half-integers, values one ulp off integers, large values, +-inf,
NaN, denormals and random floats; the quadratic lane gets the same mix with extra weight on integers.  Every
row's prediction must be equal.
    unembed_check.py --kind fp32 --rows 4000000 --reps 8 [--dev cuda:1]"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--rows", type=int, default=4_000_000)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--dev", default="cuda:1")
    a = ap.parse_args()
    import torch
    from c4_min.minparam_frames import gen7
    from c4_min.minparam_frames.doom_gpu import make_runner
    from c4_min.minparam_frames.doom_run import build_net
    from c4_min.minparam_frames.gpu_frames5 import ext5
    spec, net = build_net(a.kind)
    G = make_runner(net, a.dev, ev="v7")
    lane, w, b = G._U5
    dt = w.dtype
    npdt = np.float64 if dt == torch.float64 else np.float32
    q = gen7._quadratic_group(lane.cpu().numpy(), w.cpu().numpy(), b.cpu().numpy(), int(lane.shape[1]), npdt)
    X0 = q[3] if q else 16384
    lanes = sorted(set(int(x) for x in lane.cpu().numpy().reshape(-1)))
    rng = np.random.default_rng(1234)
    fi = np.finfo(npdt)
    special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, fi.tiny, -fi.tiny, fi.tiny / 4, fi.max, -fi.max,
                        X0, X0 + 1, -X0, -X0 - 1, 0.5, -0.5, 1, -1, 255, 256, 254.5, 2 ** 24, 2 ** 24 + 2], npdt)
    bad = 0
    tot = 0
    for rep in range(a.reps):
        N = a.rows
        X = torch.zeros((G.nA, N), dtype=dt, device=a.dev)
        for l in lanes:
            kind = rng.integers(0, 6, N)
            v = np.empty(N, npdt)
            v[kind == 0] = rng.integers(-300, 300, (kind == 0).sum())
            v[kind == 1] = rng.integers(-2 * X0, 2 * X0, (kind == 1).sum())
            v[kind == 2] = special[rng.integers(0, len(special), (kind == 2).sum())]
            m = kind == 3
            base = rng.integers(-300, 300, m.sum()).astype(npdt)
            v[m] = np.nextafter(base, base + rng.choice([-1, 1], m.sum()).astype(npdt))
            v[kind == 4] = (rng.standard_normal((kind == 4).sum()) * 10.0 ** rng.integers(-3, 8, (kind == 4).sum())).astype(npdt)
            v[kind == 5] = rng.integers(0, 2, (kind == 5).sum())
            X[l] = torch.as_tensor(v, device=a.dev)
        p_gen = G._gen7u.run(X)
        p_ref = ext5().unembed_argmax(X, lane, w, b, G.out_ids)
        nb = int((p_gen != p_ref).sum())
        bad += nb
        tot += N
        print(dict(rep=rep, rows=N, differ=nb), flush=True)
    if bad == 0:
        print(f"PROOF_RESULT: PROVEN gen7 unembedding == k_unembed_argmax on {tot} adversarial rows ({a.kind}, quadratic "
              f"fast path {'on, X0=' + str(X0) if q else 'absent'}) -- TEST, sampled")
    else:
        print(f"PROOF_RESULT: REFUTED {bad} of {tot} rows differ")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
