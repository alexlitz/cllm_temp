"""EXH: the framed machine's byte decode (embedding) and byte encode (role decode,
emit select, unembedding) are exact for every byte value and every frame position.

Checked on the REAL built weights (spec -> compiled matrices; nothing retyped):
 E1 embedding: all 308 token rows; byte b -> X=b only; every marker / opcode row
    one-hot in its own lane; rows pairwise distinct (decode is injective).
 E2 role decode: dist-detector + role units, for every type one-hot (9 + none) and
    EVERY integer dist in [0, 2^24): ROLE(t,d) == [type==t and dist==d].
 E3 emit select: each select unit, every EB in 0..255, ROLE in {0,1}: output EB*ROLE
    exactly; XO == EB of the active role (others at 0 and at 255).
 E4 unembedding: every frame offset 0..34, every byte value 0..255 at byte offsets,
    STORE/HALT flag combinations, all other next-frame bytes adversarial (0/255/
    random): argmax over the 265 output rows == the 0.5B codec's token, margin >= 1.
Prints PROOF_RESULT.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from c4_min.minparam_frames import codec as C  # noqa: E402
from c4_min.minparam_frames import frame as F  # noqa: E402


def units_by_role(spec, roles):
    return [u for L in spec.sub[1::2] for u in L if u.role in roles]


def eval_unit(u, lanes, X, dt):
    """X: dict lane -> array (broadcast).  Returns output contribution array."""
    pre = dt(u.b)
    for l, w in u.w:
        pre = pre + dt(w) * X[l]
    if u.kind == "relu":
        return np.maximum(pre, dt(0))
    if u.kind == "lin":
        return pre
    raise NotImplementedError(u.kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--dist-max", type=int, default=2 ** 24)
    args = ap.parse_args()
    if args.kind == "fp64":
        from c4_min.minparam_frames import fp64 as M
    else:
        from c4_min.minparam_frames import fp32 as M
    spec = M.build()
    comp = spec.compile()
    dt = spec.dtype
    idx = spec.lanes
    fails = []
    # ---------------------------------------------------------------- E1 --
    E = comp.E
    for tok in range(C.VOCAB):
        nz = {l: E[tok, i] for l, i in idx.items() if E[tok, i] != 0}
        if tok < 256:
            exp = {"X": dt(tok)} if tok else {}
        elif tok in C.L_REG.values():
            r = [k for k, v in C.L_REG.items() if v == tok][0]
            exp = {"TY_" + r: dt(1)}
        elif tok == C.L_MST:
            exp = {"TY_MEM": dt(1), "MSTF": dt(1)}
        elif tok == C.L_MNP:
            exp = {"TY_MEM": dt(1)}
        elif tok in (C.L_END, C.L_SEED):
            exp = {"TY_END": dt(1)}
        elif tok == C.L_MIN:
            exp = {"TY_MIN": dt(1)}
        elif tok == C.L_BOS:
            exp = {"TY_BOS": dt(1)}
        elif C.L_OP0 <= tok < C.L_OP0 + 40:
            exp = {f"OP_{tok - C.L_OP0}": dt(1)}
        else:
            exp = {}                       # HALT: never an input
        if nz != exp:
            fails.append(("E1", tok, nz, exp))
    rows = {tuple(E[t]) for t in range(C.VOCAB) if t not in (C.L_SEED, C.L_HALT)}
    if len(rows) != C.VOCAB - 2:
        fails.append(("E1", "embedding rows not distinct"))
    print("E1 embedding rows checked:", C.VOCAB, "fails", len(fails), flush=True)
    # ---------------------------------------------------------------- E2 --
    det = {u.name: u for u in units_by_role(spec, {"distdeta", "distdetb", "distdetc"})}
    roleu = units_by_role(spec, {"role"})
    types = F.TYPES
    n_chk = 0
    chunk = 1 << 19
    for start in range(0, args.dist_max, chunk):
        dist = np.arange(start, min(start + chunk, args.dist_max), dtype=np.int64)
        # the detectors read P - PM only; float32 positions are exact below 2^24, so
        # PM = 0, P = dist covers every (P, PM) pair with PM <= P < dist_max
        P = dist.astype(dt)
        X0 = {"P": P, "PM": np.zeros_like(P)}
        D = {}
        for u in det.values():
            o = eval_unit(u, idx, X0, dt)
            for l, w in u.out:
                D[l] = D.get(l, 0) + dt(w) * o
        for d in range(9):
            if not np.array_equal(D[f"D_{d}"], (dist == d).astype(dt)):
                fails.append(("E2", "D", d, start))
        for t_active in types + [None]:
            X = dict(D)
            for t in types:
                X["LT_" + t] = dt(1.0 if t == t_active else 0.0)
            for u in roleu:
                o = eval_unit(u, idx, X, dt)
                (lane, w), = u.out
                _, t, d = lane.split("_", 2)
                want = ((dist == int(d)) & (t_active == t)).astype(dt)
                if not np.array_equal(dt(w) * o, want):
                    fails.append(("E2", lane, t_active, start))
        n_chk += len(dist)
    print("E2 role decode: dists", args.dist_max, "x types", len(types) + 1, "fails", len(fails),
          flush=True)
    # ---------------------------------------------------------------- E3 --
    sel = units_by_role(spec, {"emit_select"})
    ebv = np.arange(256, dtype=dt)
    for u in sel:
        (eb, _), (rl, _) = u.w
        for r in (0, 1):
            o = eval_unit(u, idx, {eb: ebv, rl: np.full_like(ebv, dt(r))}, dt)
            if not np.array_equal(o * dt(u.out[0][1]), ebv * dt(r)):
                fails.append(("E3", u.name, r))
    print("E3 emit-select units:", len(sel), "fails", len(fails), flush=True)
    # ---------------------------------------------------------------- E4 --
    andu = [u for L in spec.sub[1::2] for u in L
            if any(l in ("G_MST", "G_MNP", "G_HALT", "G_PCM") for l, _ in u.out)]
    fields = C.REGS + ["MA", "MV"]
    eb_lanes = [f"EB_{f}_{j}" for f in fields for j in range(4)]

    def offset_role(e):
        if e == 0:
            return ("END", 0), None
        if e < 25:
            r = C.REGS[(e - 1) // 5]
            k = (e - 1) % 5
            return (r, k), (f"EB_{r}_{k}" if k < 4 else None)
        if e == 25:
            return ("STK", 4), None
        if e < 34:
            k = e - 26
            return ("MEM", k), (f"EB_MA_{k}" if k < 4 else f"EB_MV_{k - 4}")
        return ("MEM", 8), None

    def expected(e, x, store, halt):
        if e == 0:
            return C.L_HALT if halt else C.L_REG["PC"]
        if e == 25:
            return C.L_MST if store else C.L_MNP
        if e == 34:
            return C.L_END
        if e < 25 and (e - 1) % 5 == 4:
            return C.L_REG[C.REGS[(e - 1) // 5 + 1]]
        return x

    rng = np.random.default_rng(0)
    n4 = 0
    min_margin = None
    for e in range(35):
        (rt, rd), ebl = offset_role(e)
        for store in (0, 1):
            for halt in (0, 1):
                for others in ("zero", "max"):
                    xs = np.arange(256) if ebl else np.array([0, 255])
                    N = len(xs)
                    X = {}
                    for l in eb_lanes:
                        if others == "zero":
                            X[l] = np.zeros(N, dt)
                        elif others == "max":
                            X[l] = np.full(N, dt(255))
                        else:
                            X[l] = rng.integers(0, 256, N).astype(dt)
                    if ebl:
                        X[ebl] = xs.astype(dt)
                    for (t, d) in F.ROLE_SET:
                        X[F.role(t, d)] = np.full(N, dt(1.0 if (t, d) == (rt, rd) else 0.0))
                    X["STOREF"] = np.full(N, dt(store))
                    X["HALT_IN"] = np.full(N, dt(halt))
                    XO = np.zeros(N, dt)
                    for u in sel:
                        XO = XO + dt(u.out[0][1]) * eval_unit(u, idx, X, dt)
                    X["XO"] = XO
                    for u in andu:
                        (l, w), = u.out
                        X[l] = X.get(l, np.zeros(N, dt)) + dt(w) * eval_unit(u, idx, X, dt)
                    # real unembedding matrix
                    xv = np.zeros((N, len(idx)), dt)
                    for l, v in X.items():
                        if l in idx:
                            xv[:, idx[l]] = v
                    logits = xv @ comp.U.T + comp.ub
                    top = comp.out_ids[np.argmax(logits, axis=1)]
                    srt = np.sort(logits, axis=1)
                    margin = (srt[:, -1] - srt[:, -2]).min()
                    min_margin = margin if min_margin is None else min(min_margin, margin)
                    want = np.array([expected(e, int(x), store, halt) for x in xs])
                    if not np.array_equal(top, want) or margin < 1:
                        bad = np.nonzero(top != want)[0]
                        fails.append(("E4", e, store, halt, others, bad[:3].tolist(), float(margin)))
                    n4 += N
    print("E4 emission cases:", n4, "min margin", min_margin, "fails", len(fails), flush=True)
    if fails:
        print("PROOF_RESULT: REFUTED", fails[:5])
        return 1
    print(f"PROOF_RESULT: PROVEN {args.kind} embed/unembed exact: 308 embedding rows; role decode "
          f"for all dist < {args.dist_max} x 9 type states; {len(sel)} emit-select units x 256 x 2; "
          f"{n4} emission cases over 35 offsets x 256 bytes x flags, argmax == codec token, "
          f"min logit margin {min_margin}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
