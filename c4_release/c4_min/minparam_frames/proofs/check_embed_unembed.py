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
    ap.add_argument("--io", default=None, choices=[None, "neural", "tool"])
    ap.add_argument("--in-rows", type=int, default=0, help="E5: input-section rows checked")
    ap.add_argument("--unbounded", action="store_true",
                    help="the unbounded build (periodic position lane, capped memory distance)")
    ap.add_argument("--doom", action="store_true",
                    help="the Doom variant (FRAMES_DOOM.md): io=tool, signed, unbounded, fetch24, "
                         "ext_io.  E1 adds the 4 ext opcode rows, E4 the PUTCHAR output frames, "
                         "E5 the wrapped input index (i = (P - PIN - 1) mod 2^22, both placements)")
    ap.add_argument("--in-wrap", action="store_true",
                    help="with --io --unbounded: the opt-in input-row index wrap (in_wrap=True)")
    args = ap.parse_args()
    if args.kind == "fp64":
        from c4_min.minparam_frames import fp64 as M
    elif args.kind == "mixed":
        from c4_min.minparam_frames import mixed as M
    else:
        from c4_min.minparam_frames import fp32 as M
    if args.doom:
        args.io = "tool"
        spec = M.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)
    else:
        spec = M.build(io=args.io, unbounded=args.unbounded, in_wrap=True if args.in_wrap else None)
        print("build", spec.fingerprint()[:8], "in_wrap" if args.in_wrap else "", flush=True)
    DOOM[0] = args.doom
    WRAP[0] = "NEGX" in spec.lanes     # INIDX mod 2^22 (Doom builds, opt-in in_wrap builds)
    comp = spec.compile()
    dt = spec.dtype
    idx = spec.lanes
    fails = []
    # ---------------------------------------------------------------- E1 --
    E = comp.E
    io_rows = {}
    if args.io:
        for v in range(256):
            io_rows[C.L_IB0 + v] = dict(({"X": dt(v)} if v else {}), INROW=dt(1), KB_IB=dt(1))
            io_rows[C.L_IS0 + v] = dict(({"X": dt(v)} if v else {}), INROW=dt(1), KB_IS=dt(1))
        io_rows[C.L_IE] = dict(X=dt(1), INROW=dt(1), KB_F=dt(1))
        io_rows[C.L_IEOF] = dict(X=dt(2), INROW=dt(1), KB_F=dt(1))
        io_rows[C.L_THEND] = dict(TY_MEM=dt(1))
        io_rows[C.L_THSTART] = {}
        io_rows[C.L_TOOL] = dict(TY_END=dt(1))
    if args.doom:
        for o, t in C.L_OPX.items():
            io_rows[t] = {f"OP_{o}": dt(1)}
    for tok in range(spec.vocab):
        nz = {l: E[tok, i] for l, i in idx.items() if E[tok, i] != 0}
        if tok in io_rows:
            exp = io_rows[tok]
        elif tok < 256:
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
            exp = {}                       # HALT and unused ids: never inputs
        if nz != exp:
            fails.append(("E1", tok, nz, exp))
    used = [t for t in range(spec.vocab) if t < 308 or t in io_rows]
    same_as = {C.L_SEED: C.L_END, C.L_TOOL: C.L_END, C.L_THEND: C.L_MNP}   # equal by design
    rows = {tuple(E[t]) for t in used if t not in same_as and t not in (C.L_HALT, C.L_THSTART)}
    if len(rows) != len([t for t in used if t not in same_as and t not in (C.L_HALT, C.L_THSTART)]):
        fails.append(("E1", "embedding rows not distinct"))
    for a, b in same_as.items():
        if a in used and not np.array_equal(E[a], E[b]):
            fails.append(("E1", "alias", a, b))
    print("E1 embedding rows checked:", spec.vocab, "fails", len(fails), flush=True)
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
            if any(l in ("G_MST", "G_MNP", "G_HALT", "G_PCM", "G_THEND", "G_THSTART", "G_END",
                         "G_TOOL") for l, _ in u.out)]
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

    def expected(e, x, store, halt, prt=0, req=0):
        if e == 0:
            return C.L_HALT if halt else C.L_REG["PC"]
        if e == 25:
            return C.L_THEND if prt else (C.L_MST if store else C.L_MNP)
        if e == 27 and prt:
            return C.L_THSTART
        if e == 34:
            return C.L_TOOL if req else C.L_END
        if e < 25 and (e - 1) % 5 == 4:
            return C.L_REG[C.REGS[(e - 1) // 5 + 1]]
        return x

    rng = np.random.default_rng(0)
    n4 = 0
    min_margin = None
    # flag combinations the step can produce: an output frame stores nothing
    combos = [(st, ha, 0, 0) for st in (0, 1) for ha in (0, 1)]
    if args.io:
        combos += [(0, ha, 1, 0) for ha in (0, 1)] + [(0, ha, 0, 1) for ha in (0, 1)]
        if args.io == "tool" and not args.doom:
            combos = [c_ for c_ in combos if not c_[2]]
    for e in range(35):
        (rt, rd), ebl = offset_role(e)
        for (store, halt, prt, req) in combos:
            if True:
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
                    X["PRTF_F"] = np.full(N, dt(prt))
                    X["REQ_F"] = np.full(N, dt(req))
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
                    want = np.array([expected(e, int(x), store, halt, prt, req) for x in xs])
                    if not np.array_equal(top, want) or margin < 1:
                        bad = np.nonzero(top != want)[0]
                        fails.append(("E4", e, store, halt, prt, req, others, bad[:3].tolist(),
                                      float(margin)))
                    n4 += N
    print("E4 emission cases:", n4, "min margin", min_margin, "fails", len(fails), flush=True)
    n5 = 0
    if args.io and args.in_rows:
        n5 = check_input_keys(spec, dt, args.in_rows, fails)
        print("E5 input-row keys:", n5, "fails", len(fails), flush=True)
    if fails:
        print("PROOF_RESULT: REFUTED", fails[:5])
        return 1
    print(f"PROOF_RESULT: PROVEN {args.kind}{' in_wrap build ' + spec.fingerprint()[:8] if args.in_wrap else ''} embed/unembed exact: {spec.vocab} embedding rows; role decode "
          f"for all dist < {args.dist_max} x 9 type states; {len(sel)} emit-select units x 256 x 2; "
          f"{n4} emission cases over 35 offsets x 256 bytes x flags, argmax == codec token, "
          f"min logit margin {min_margin}"
          + (f"; I/O ({args.io}): think/tool/input rows, output/request frames, input-row memory keys "
             f"for {n5} rows (3 kinds x every index < {args.in_rows})" if args.io else ""))
    return 0


def eval_slice(units, X, dt, C_round):
    """numeric evaluation of a unit slice (lin/relu/round/swiglu) on array inputs."""
    acc = {}

    def get(l):
        if l in X:
            return X[l]
        return acc[l]
    for u in units:
        pre = dt(u.b)
        for l, w in u.w:
            pre = pre + dt(w) * get(l)
        if u.kind == "lin":
            h = pre
        elif u.kind == "relu":
            h = np.maximum(pre, dt(0))
        elif u.kind == "round":
            h = (pre + dt(C_round)) - dt(C_round)
        elif u.kind == "swiglu":
            g = dt(u.gb)
            for l, w in u.gw:
                g = g + dt(w) * get(l)
            with np.errstate(over="ignore"):
                h = (g / (dt(1) + np.exp(-g))) * pre
        else:
            raise NotImplementedError(u.kind)
        for l, w in u.out:
            acc[l] = acc.get(l, dt(0)) + dt(w) * h
    return acc


DOOM = [False]
WRAP = [False]


def check_input_keys(spec, dt, n, fails):
    """E5 (EXH): an input-section row of each kind at every index i < n gets memory key
    flag 1 and key address bytes == bytes of (kind base + i)."""
    from c4_min.minparam_frames.proofs import symbolic as S
    targets = [f"MK_b{j}" for j in range(4)] + ["MKFLAG"]
    stop = {"P", "PIN", "INROW", "KB_IB", "KB_IS", "KB_F", "STORE_PREV", "BYTEF_E"} | \
        {f"GA_b{j}" for j in range(4)} | {F.role("MEM", d) for d in range(9)}
    units, free = S.slice_units(spec, targets, stop=stop)
    assert set(free) <= stop, free
    total = 0
    chunk = 1 << 19
    # wrap builds (Doom variant, opt-in in_wrap): P and PIN are rows mod 2^22; every cell input is an integer below 2^23 in
    # magnitude, so each cell is evaluated exactly in any order and depends on (P, PIN) only
    # through x = P - PIN - 1: the two placements (no wrap: PIN = 0, P = i + 1; wrap:
    # PIN = 2^22 - 1, P = i) cover x = i and x = i - 2^22, i.e. every pair with
    # (P - PIN - 1) mod 2^22 == i
    places = [(lambda i: (i + 1, 0))] + ([lambda i: (i, 2 ** 22 - 1)] if WRAP[0] else [])
    for (kind, base), place in [(kb, pl) for kb in (("KB_IB", C.IN_BASE), ("KB_IS", C.STDIN_BASE),
                                                     ("KB_F", C.FLAG_BASE)) for pl in places]:
        for start in range(0, n, chunk):
            i = np.arange(start, min(n, start + chunk), dtype=np.int64)
            N = len(i)
            X = {l: np.zeros(N, dt) for l in stop}
            P_, PIN_ = place(i)
            X["P"] = np.asarray(P_).astype(dt) * np.ones(N, dt)
            X["PIN"] = np.asarray(PIN_).astype(dt) * np.ones(N, dt)
            X["INROW"][:] = 1
            X[kind][:] = 1
            acc = eval_slice(units, X, dt, spec.round_c)
            addr = base + i
            for j in range(4):
                if not np.array_equal(acc[f"MK_b{j}"], ((addr >> (8 * j)) & 255).astype(dt)):
                    fails.append(("E5", kind, j, start))
            if not np.all(acc["MKFLAG"] == 1):
                fails.append(("E5", kind, "flag", start))
            total += N
    return total


if __name__ == "__main__":
    raise SystemExit(main())
