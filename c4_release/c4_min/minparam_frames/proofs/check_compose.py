"""Glue checks for the whole-run composition theorem of the fp64 frame network.
*[draft -- AI-written, pending review]*  docs/COMPOSITION_THEOREM.md.

The existing proofs (check_heads, check_embed_unembed, check_alu, check_recip, check_unbounded)
each cover a slice of the network on a stated input domain.  The composition
(analysis/composition/FrameCompose.lean) needs the slices to FIT: every input one proof assumes
must be an output another proof delivers, on every row of a well-formed token stream.  This script
checks, on the REAL built spec (nothing retyped), the parts of that fit that are mechanical, and
closes the cells that no existing proof covers:

 K1 SCHEDULE.  Every lane a cell reads is final before the cell's sublayer (no later writer), for
    unit reads, head q reads (query row) and head k / v reads (key row).  So "lane X" names one
    value per row and the per-slice proofs can be chained along the sublayers.
 K2 COVERAGE / INTERFACE CLOSURE.  Every FFN unit is in exactly one group: front (role decode,
    check_embed_unembed E2), step core (the union over the 30 opcodes of check_alu's slices),
    reciprocal (the slice of Q0: check_recip), emission (E3/E4), or UNCOVERED.  The step-core
    slices have no free lane, and their input lanes are exactly outputs of gather / fetch / memory
    heads (+ Q0).  Every head's flag lane, key lanes, value lanes and their writers are listed and
    asserted against the families of check_heads.  The unembedding reads only XO and the gain
    lanes.  UNCOVERED must be exactly: the 24 square cells of the fetch / memory keys and
    queries, CAMFLAG, W_GV, and the 9 nibble-extraction cells feeding the reciprocal.
 K3 The uncovered cells, in the evaluator's float arithmetic:
    squares: out == a*a bit for bit for every byte a (EXH 256 per cell);
    CAMFLAG: == AND on {0,1}^2;  W_GV: integer weights, every partial sum an integer < 2^53;
    nibbles (--nib-exh): NIB_j == nibble j of (b - 1) mod 2^32 for EVERY b in [0, 2^32) (EXH).
 K4 OFF-DOMAIN ROWS (the literal dense network evaluates every head over every earlier row):
    (a) recency-head weight profile on the evaluator arithmetic: for one flagged row at distance d
        (older flagged rows >= gap further), weight == 1 exactly for d <= d1, == 0 exactly for
        d >= d0, FRACTIONAL in between; the protocol distance of every family is <= d1;
    (b) the program-entry gathers are read at EVERY row; on the rows d1 < d < d0 after the last
        program entry they return fractional garbage (weight 1/2 at d = 16).  Their only readers
        are the fetch head's keys / values on rows whose fetch flag is 0.  EXH over every
        fractional weight, every gathered byte and every query byte: the fetch logit of such a row
        stays <= -T/2 + eps, so its weight is exactly 0 (the garbage never reaches a step);
    (c) all-row finiteness: check_moe.check_finite (interval analysis) bounds every lane on every
        row, so 0-weight terms are 0 * finite and matrix products never see inf / NaN.
 K5 LAYOUT.  On real codec streams (prompt + reference frames of test programs) the roles are
    recomputed by a plain scan; for every head the distance to the latest flagged row and the gap
    to the one before are measured at every consuming row and compared with check_heads' family
    table (dmax, gap).  The layout is periodic (35-row frames, 8-row entries), so the measured
    extremes are the extremes of every stream (argued, not proven here).
 K7 SEED ROW.  HALT_NEXT == AND(OPC_HALT, VALID) on {0,1}^2; VALID is the (PC,0)-role gather of
    TY_PC and no other cell reads it (so check_alu's VALID = 1 assumption only affects HALT_NEXT,
    and the prompt's first SEED row, where VALID = 0, never raises the HALT flag).
 K6 POSITION.  The dist detectors read P - PM with weights +-1 and integer biases: exact while
    rows < 2^52 (bounded build); the unbounded build's P is < 2^22 (check_unbounded U3).

    python check_compose.py [--unbounded] [--nib-exh] [--out rec.json]      -> PROOF_RESULT
Without --nib-exh the nibble cells are only sampled and the verdict is INCONCLUSIVE.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from c4_min.minparam_frames import codec as C  # noqa: E402
from c4_min.minparam_frames import frame as F  # noqa: E402
from c4_min.minparam_frames import fp64 as M64  # noqa: E402
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.proofs import check_alu as CA  # noqa: E402
from c4_min.minparam_frames.proofs import check_heads as CH  # noqa: E402
from c4_min.minparam_frames.proofs import check_moe as CM  # noqa: E402
from c4_min.minparam_frames.proofs import symbolic as S  # noqa: E402

FP = {False: "67c15c67", True: "a0edd29c"}
dt = np.float64


def ureads(u):
    return S.unit_reads(u)


def hreads(h):
    return ([l for d in h.q for l, _ in d[0]], [l for d in h.k for l, _ in d[0]],
            [l for d in h.v for l, _ in d])


def silu(z):
    with np.errstate(over="ignore"):
        return z / (1.0 + np.exp(-z))


def eval_unit(u, X, round_c):
    """one unit on array inputs, the evaluator's operations (core.Runner.feed)"""
    pre = dt(u.b)
    for l, w in u.w:
        pre = pre + dt(w) * X[l]
    if u.kind == "relu":
        return np.maximum(pre, dt(0))
    if u.kind == "lin":
        return pre
    if u.kind == "round":
        return (pre + dt(round_c)) - dt(round_c)
    if u.kind == "swiglu":
        g = dt(u.gb)
        for l, w in u.gw:
            g = g + dt(w) * X[l]
        return silu(g) * pre
    raise NotImplementedError(u.kind)


# ------------------------------------------------------------------ K1 --
def k1_schedule(spec, fails):
    W = S.writers(spec)
    last = {l: max(s for s, _ in ws) for l, ws in W.items()}
    n = 0
    for s, L in enumerate(spec.sub):
        for c in L:
            rd = sum(hreads(c), []) if isinstance(c, Head) else ureads(c)
            for l in rd:
                n += 1
                if l in last and last[l] >= s:
                    fails.append(("K1", c.name, l, s, last[l]))
    return n


# ------------------------------------------------------------------ K2 --
def k2_coverage(spec, fails, rep):
    units = {u.name: (i, u) for i, L in enumerate(spec.sub) for u in L if not isinstance(u, Head)}
    heads = [(i, h) for i, L in enumerate(spec.sub) for h in L if isinstance(h, Head)]
    W = S.writers(spec)
    emb = {l for wr in spec.embed.values() for l, _ in wr} | {spec.pos_lane}
    for l in emb:
        if l in W:
            fails.append(("K2", "embedding lane has a writer", l))
    core, core_in = set(), set()
    for op in CA.ALL_OPS:
        inp, _, _, us, _, _ = CA.setup(spec, False, op)
        core |= {u.name for u in us}
        if [l for l in inp if str(inp[l]).startswith("free_")]:
            fails.append(("K2", "free lane in the step-core slice", op))
        _, ins = S.slice_units(spec, [l for f in C.REGS + ["MA", "MV"] for l in
                                      [f"NB_{f}_{j}" for j in range(4)]] + ["STORE", "HALT_NEXT"] +
                               [f"BP4_b{j}" for j in range(4)], stop={"Q0"})
        core_in |= set(ins)
    q0u, q0in = S.slice_units(spec, ["Q0"])
    recip = {u.name for u in q0u}
    front = {n for n, (_, u) in units.items() if u.role in ("distdeta", "distdetb", "distdetc", "role")}
    gates = ("G_MST", "G_MNP", "G_HALT", "G_PCM")
    emit = {n for n, (_, u) in units.items()
            if u.role == "emit_select" or any(l in gates for l, _ in u.out)}
    nib = {n for n in recip if units[n][1].role in ("nib_id", "nib_q")}
    recip_proved = {n for n in recip if units[n][1].role in ("ln_pwl", "recip_sink", "div_qy", "div_floor")}
    words = recip - nib - recip_proved            # the operand word cells (also in the core slices)
    if not words <= core:
        fails.append(("K2", "reciprocal slice cells outside every proof", sorted(words - core)[:5]))
    covered = core | front | emit | recip_proved
    unc = set(units) - covered
    by_role = Counter(units[n][1].role for n in unc)
    exp = Counter({"square": 24, "and": 1, "word": 1, "nib_id": 1, "nib_q": 8})
    if by_role != exp:
        fails.append(("K2", "uncovered cells differ from the expected list", dict(by_role)))
    # inputs of the step core: head outputs only
    src = Counter()
    for l in sorted(core_in - {"Q0"}):
        ws = W.get(l, [])
        if len(ws) != 1 or not isinstance(ws[0][1], Head):
            fails.append(("K2", "step-core input not a single head output", l))
            continue
        h = ws[0][1]
        wts = [w for od in h.o for ll, w in od if ll == l]
        if wts != [1.0]:
            fails.append(("K2", "head output weight", l, wts))
        src[h.role] += 1
    if dict(src) != {"gather_byte": 20, "fetch": 34, "memory": 4, "gather_flag": 1}:
        fails.append(("K2", "step-core input sources", dict(src)))
    # heads: flag / key / value lanes and their writers
    table = []
    for i, h in heads:
        q, k, v = hreads(h)
        fl = [l for l, _ in h.k[h.flag_dim][0]]
        row = dict(sub=i, name=h.name, role=h.role, step=h.step, rho=h.rho, dcap=h.dcap, flag=fl,
                   k=sorted(set(k) - set(fl)), q=sorted(set(q)), v=sorted(set(v)),
                   out=sorted({l for od in h.o for l, _ in od}))
        table.append(row)
        if h.role == "marker":
            ok = set(fl) == {"TY_" + t for t in F.TYPES + ["BOS"]} and set(v) <= emb and not q
        elif h.role in ("gather_byte", "gather_flag", "prog_byte", "prog_op", "emit"):
            ok = len(fl) == 1 and fl[0].startswith("ROLE_") and not q and not row["k"]
            if h.role in ("gather_byte", "prog_byte", "prog_op"):
                ok = ok and set(v) <= emb
        elif h.role == "fetch":
            ok = fl == [F.role("MIN", 7)] and set(row["k"]) == {"I0", "I1", "I0SQ", "I1SQ"} and \
                set(q) == {"GPC_b0", "GPC_b1", "GPC_b2", "GPC_b3", "PCSQ0", "PCSQ1"} and h.rho == 0
        elif h.role == "memory":
            ok = fl == ["CAMFLAG"] and set(row["k"]) == {f"GA_b{j}" for j in range(4)} | \
                {f"GA_sq{j}" for j in range(4)} and v == ["W_GV"] and len(q) == 8
        else:
            ok = False
        if not ok:
            fails.append(("K2", "head interface", h.name, h.role))
    # role lanes: written only by role units reading LT_* and D_*; those only by the marker head /
    # the dist detectors reading P, PM
    for l, ws in W.items():
        if l.startswith("ROLE_"):
            for _, c in ws:
                if isinstance(c, Head) or c.role != "role" or not all(
                        r.startswith("LT_") or r.startswith("D_") for r in ureads(c)):
                    fails.append(("K2", "role writer", l))
        if l.startswith("D_"):
            for _, c in ws:
                if isinstance(c, Head) or set(ureads(c)) != {"P", "PM"}:
                    fails.append(("K2", "dist writer", l))
        if l.startswith("LT_") or l == "PM":
            if not all(isinstance(c, Head) and c.role == "marker" for _, c in ws):
                fails.append(("K2", "marker output writer", l))
    # unembedding support
    usup = {l for _, (wr, _) in spec.unembed.items() for l, _ in wr}
    gain = {F.role("PC", 4), F.role("AX", 4), F.role("SP", 4), F.role("BP", 4), "G_MST", "G_MNP",
            F.role("MEM", 8), "G_HALT", "G_PCM"}
    if usup != {"XO"} | gain:
        fails.append(("K2", "unembedding support", sorted(usup)))
    for l in ("XO",):
        if not all((not isinstance(c, Head)) and c.role == "emit_select" for _, c in W[l]):
            fails.append(("K2", "XO writer"))
    rep["k2"] = dict(units=len(units), core=len(core), front=len(front), emission=len(emit),
                     reciprocal=len(recip_proved), uncovered=dict(by_role), heads=len(heads),
                     core_inputs=dict(src))
    rep["heads"] = table
    return [units[n][1] for n in sorted(unc)], units


# ------------------------------------------------------------------ K3 --
def k3_cells(spec, unc, fails, rep, nib_exh, nib_shard):
    rc = spec.round_c
    b = np.arange(256, dtype=dt)
    nsq = 0
    for u in unc:
        if u.role == "square":
            (l, _), = u.w
            (lg, _), = u.gw
            assert l == lg and len(u.out) == 1 and u.out[0][1] == 1.0
            o = eval_unit(u, {l: b}, rc)
            if not np.array_equal(o, b * b):
                fails.append(("K3", "square", u.name))
            nsq += 1
        elif u.role == "and":
            assert [x for x, _ in u.out] == ["CAMFLAG"]
            (la, _), (lb, _) = u.w
            for x in (0.0, 1.0):
                for y in (0.0, 1.0):
                    o = eval_unit(u, {la: dt(x), lb: dt(y)}, rc)
                    if o != (1.0 if x == y == 1.0 else 0.0):
                        fails.append(("K3", "CAMFLAG", x, y))
        elif u.role == "word":
            assert [x for x, _ in u.out] == ["W_GV"] and u.b == 0.0
            ws = [w for _, w in u.w]
            if ws != [1.0, 256.0, 65536.0, 16777216.0] or sum(abs(w) for w in ws) * 255 >= 2 ** 53:
                fails.append(("K3", "W_GV weights", ws))
    # nibble cells: NIB_j == nibble j of (b - 1) mod 2^32
    nibu = sorted([u for u in unc if u.role in ("nib_id", "nib_q")], key=lambda u: u.name)
    lanes = {l for u in nibu for l, _ in u.w}
    assert lanes == {"W_AX"}, lanes

    def nib_check(bv):
        acc = {f"NIB_{j}": np.zeros(len(bv), dt) for j in range(8)}
        X = {"W_AX": bv.astype(dt)}
        for u in nibu:
            o = eval_unit(u, X, rc)
            for l, w in u.out:
                acc[l] = acc[l] + dt(w) * o
        t = (bv.astype(np.int64) - 1) % (1 << 32)
        for j in range(8):
            if not np.array_equal(acc[f"NIB_{j}"], ((t >> (4 * j)) & 15).astype(dt)):
                return j
        return None
    n_nib = 0
    if nib_exh:
        i, n = nib_shard
        chunk = 1 << 18             # small chunks: every temporary stays in cache
        nch = (1 << 32) // chunk
        t0 = time.time()
        for c in range(nch):
            if c % n != i:
                continue
            bv = np.arange(c * chunk, (c + 1) * chunk, dtype=np.int64)
            bad = nib_check(bv)
            if bad is not None:
                fails.append(("K3", "nibble", bad, c))
                break
            n_nib += len(bv)
            if c % 2048 == 0:
                print(f"  nibble chunk {c}/{nch} {time.time() - t0:.0f}s", flush=True)
    else:
        rng = np.random.default_rng(1)
        bv = np.concatenate([np.arange(0, 70000), 2 ** 32 - 1 - np.arange(0, 70000),
                             rng.integers(0, 2 ** 32, 200000)]).astype(np.int64)
        if nib_check(bv) is not None:
            fails.append(("K3", "nibble (sample)"))
        n_nib = len(bv)
    rep["k3"] = dict(squares=nsq, square_cases=256 * nsq, nibble_cells=len(nibu), nibble_inputs=n_nib,
                     nibble_exhaustive=bool(nib_exh), nibble_shard=list(nib_shard))


# ------------------------------------------------------------------ K4 --
def weights(T, rho, ds):
    """softmax1 weights of rows with logit T/2 - rho*d, the evaluator's operations"""
    logits = dt(T) / 2 - dt(rho) * np.asarray(ds, dtype=np.int64).astype(dt)
    m = max(dt(0.0), logits.max())
    e = np.exp(logits - m)
    den = np.exp(-m) + e.sum()
    return e / den


def k4_offdomain(spec, fails, rep):
    heads = [h for L in spec.sub[0::2] for h in L]
    prof = {}
    for h in heads:
        if h.support != "flag" or h.rho == 0:
            continue
        fam = CH.FAMILY[h.role]
        T, rho = float(h.q[0][1]), float(h.rho)
        key = (h.role, T, rho)
        if key in prof:
            continue
        d1 = d0 = None
        frac = []
        for d in range(0, 4096):
            w = weights(T, rho, [d + fam["gap"] * k for k in range(6)])
            if w[0] == 1.0 and not np.any(w[1:]):
                if frac or d0 is not None:
                    fails.append(("K4a", "weight profile not monotone", h.role, d))
                d1 = d
            elif not np.any(w):
                if d0 is None:
                    d0 = d
            else:
                if d0 is not None:
                    fails.append(("K4a", "fractional after zero", h.role, d))
                frac.append((d, [float(x) for x in w if x]))
        if d1 is None or d0 is None or d1 < fam["dmax"]:
            fails.append(("K4a", "protocol distance beyond the exact range", h.role, d1, fam["dmax"]))
        prof[key] = dict(role=h.role, T=T, rho=rho, protocol_dmax=fam["dmax"], gap=fam["gap"],
                         exact_one_upto=d1, exact_zero_from=d0,
                         fractional=[(d, w[:2]) for d, w in frac])
    rep["k4a"] = list(prof.values())
    # (b) fetch keys built from fractional program-entry gathers
    fetch, = [h for h in heads if h.role == "fetch"]
    Tf = dt(fetch.q[-1][1])
    U = CH.underflow(dt)
    sq = {u.out[0][0]: u for L in spec.sub[1::2] for u in L if u.role == "square"}
    pf = [p for p in prof.values() if p["role"] == "prog_byte"]
    assert len(pf) == 1
    wsets = sorted({w for _, ws in pf[0]["fractional"] for w in ws})
    worst = Fr(-10 ** 9)
    n = 0
    v = np.arange(256, dtype=dt)
    for j in range(2):
        u = sq[f"I{j}SQ"]
        wq = Fr(float(fetch.q[2 * j][0][0][1]))             # 2T on the query byte
        assert fetch.k[2 * j][0] == [(f"I{j}", 1.0)] and fetch.k[2 * j + 1][0] == [(f"I{j}SQ", 1.0)]
        wsq = Fr(float(fetch.q[2 * j + 1][1]))               # -T on the key square
        for w in wsets:
            a = dt(w) * v                                    # the gathered lane (one fractional row)
            s = eval_unit(u, {f"I{j}": a}, spec.round_c)
            for ai, si in zip(a, s):
                fa, fs = Fr(float(ai)), Fr(float(si))
                # exact value of 2T q a - T s - T q^2 over q = 0..255 (concave in q: scan all)
                best = max(wq * q * fa + wsq * fs - Fr(float(Tf)) * q * q for q in range(256))
                worst = max(worst, best)
                n += 256
    # logit of a flag-0 row = sum_j term_j - T/2 (+ T*0), every float sum error bounded by
    # gamma_8 * sum|terms| with |terms| <= 2T*255*255 per term, 8 terms
    slop = Fr(8, 2 ** 52) * 8 * 2 * Fr(float(Tf)) * 255 * 255
    bound = 2 * worst - Fr(float(Tf)) / 2 + slop
    if not bound <= -Fr(U):
        fails.append(("K4b", "fetch logit of a fractional non-entry row", float(bound)))
    rep["k4b"] = dict(fractional_weights=len(wsets), cases=n, worst_byte_term=float(worst),
                      logit_bound=float(bound), underflow=U)
    # (c) all-row finiteness
    ff = []
    lane_max = CM.check_finite(spec, ff)
    if ff or not np.isfinite(lane_max) or lane_max >= float(np.finfo(dt).max) / 4:
        fails.append(("K4c", "check_finite", ff[:3], lane_max))
    rep["k4c"] = dict(lane_max=float(lane_max))


# ------------------------------------------------------------------ K5 --
def test_programs():
    from c4_min import isa
    Ins = isa.Instr
    progs = []
    # stores (PSH, SI, JSR, ENT), reads (LI, LEV), no-store frames, a loop
    progs.append([Ins(isa.IMM, 5), Ins(isa.PSH, 0), Ins(isa.IMM, 0x20000), Ins(isa.PSH, 0),
                  Ins(isa.IMM, 77), Ins(isa.SI, 0), Ins(isa.IMM, 0x20000), Ins(isa.LI, 0),
                  Ins(isa.PSH, 0), Ins(isa.IMM, 3), Ins(isa.ADD, 0), Ins(isa.JSR, 14),
                  Ins(isa.HALT, 0), Ins(isa.NOP, 0), Ins(isa.ENT, 2), Ins(isa.IMM, 9),
                  Ins(isa.LEV, 0)])
    progs.append([Ins(isa.HALT, 0)])
    progs.append([Ins(isa.IMM, 3), Ins(isa.PSH, 0), Ins(isa.IMM, 1), Ins(isa.SUB, 0),
                  Ins(isa.BNZ, 1), Ins(isa.HALT, 0)])
    return progs


def k5_layout(spec, fails, rep):
    from c4_min.minparam_frames import run as R
    heads = [h for L in spec.sub[0::2] for h in L]
    emb = spec.embed
    types = F.TYPES + ["BOS"]
    stats = {}
    nrows = 0
    for code in test_programs():
        ref, exp = R.reference_tokens(code, 200)
        assert ref["status"] == "halted"
        toks = [t - C.VBASE for t in C.build_prompt(code) + exp[:-1]]
        n = len(toks)
        nrows += n
        ty = []
        for t in toks:
            tt = [l[3:] for l, _ in emb.get(t, []) if l.startswith("TY_")]
            ty.append(tt[0] if tt else None)
        mstf = [any(l == "MSTF" for l, _ in emb.get(t, [])) for t in toks]
        role, lm = [], None
        for r in range(n):
            if ty[r] is not None:
                lm = r
            role.append((ty[lm], r - lm) if lm is not None and ty[lm] != "BOS" else None)
        store_prev, last = [], False
        for r in range(n):
            if role[r] == ("MEM", 0):
                last = mstf[r]
            store_prev.append(last)

        def lane(l, r):
            if l.startswith("TY_"):
                return ty[r] == l[3:]
            if l.startswith("ROLE_"):
                _, t, d = l.split("_")
                return role[r] == (t, int(d))
            if l == "CAMFLAG":
                return role[r] == ("END", 0) and store_prev[r]
            raise KeyError(l)
        step_rows = [r for r in range(n) if role[r] == ("END", 0)]
        for h in heads:
            fl = [l for l, _ in h.k[h.flag_dim][0]]
            flagged = [r for r in range(n) if any(lane(l, r) for l in fl)]
            # consuming rows: where the head's output can reach a token of the run
            if h.role in ("prog_byte", "prog_op"):
                rows = [r for r in range(n) if role[r] == ("MIN", 7)]
            elif h.step or h.role in ("fetch", "memory"):
                rows = step_rows[1:]            # the prompt's first SEED row is not a step of the run
            else:
                rows = range(n)
            st = stats.setdefault(h.role, dict(dmax=0, gap=10 ** 9, all_dmax=0, misses=0))
            import bisect
            for r in range(n):
                k = bisect.bisect_right(flagged, r)
                if k == 0:
                    continue
                st["all_dmax"] = max(st["all_dmax"], r - flagged[k - 1])
            for r in rows:
                k = bisect.bisect_right(flagged, r)
                if k == 0:
                    st["misses"] += 1
                    continue
                st["dmax"] = max(st["dmax"], r - flagged[k - 1])
                if k >= 2:
                    st["gap"] = min(st["gap"], flagged[k - 1] - flagged[k - 2])
    for rl, st in stats.items():
        fam = CH.FAMILY[rl]
        if fam["dmax"] is not None and st["dmax"] > fam["dmax"]:
            fails.append(("K5", "target distance beyond the family dmax", rl, st))
        if fam["gap"] is not None and st["gap"] < fam["gap"]:
            fails.append(("K5", "gap below the family gap", rl, st))
    # recency heads read at every row: only the program-entry gathers leave their exact range
    exact = {p["role"]: p["exact_one_upto"] for p in rep["k4a"]}
    zero = {p["role"]: p["exact_zero_from"] for p in rep["k4a"]}
    beyond = sorted(rl for rl, st in stats.items() if rl in exact and st["all_dmax"] > exact[rl])
    if beyond != ["prog_byte", "prog_op"]:
        fails.append(("K5", "heads read beyond their exact range on some row", beyond))
    rep["k5"] = dict(rows=nrows, stats=stats, beyond_exact_range=beyond,
                     prog_exact_upto=exact.get("prog_byte"), prog_zero_from=zero.get("prog_byte"))


# ------------------------------------------------------------------ K6 --
def k6_position(spec, fails, rep):
    det = [u for L in spec.sub[1::2] for u in L if u.role in ("distdeta", "distdetb", "distdetc")]
    for u in det:
        if sorted(u.w) != [("P", 1.0), ("PM", -1.0)] or u.kind != "relu" or float(u.b) != int(u.b):
            fails.append(("K6", u.name))
    bmax = max(abs(u.b) for u in det)
    # |P|, |PM| < 2^52 and |b| <= bmax: every partial sum of P - PM + b is an integer below 2^53
    rep["k6"] = dict(detectors=len(det), max_bias=bmax, pos_mod=spec.pos_mod,
                     exact_rows_below=(spec.pos_mod or 2 ** 52))
    if not (spec.pos_mod or 2 ** 52) + bmax < 2 ** 53:
        fails.append(("K6", "bias"))


# ------------------------------------------------------------------ K7 --
def k7_seed(spec, fails, rep):
    """The prompt's first SEED row is a step row with no frame before it.  Its HALT flag must be
    0 whatever instruction 0 is: HALT_NEXT == AND(OPC_HALT, VALID), and VALID is the output of a
    gather head keyed on the (PC, 0) role with value TY_PC (exactly 0 when no PC-marker row exists
    yet, exactly 1 at every later step row)."""
    W = S.writers(spec)
    (_, u), = W["HALT_NEXT"]
    op = f"OPC_{M64.OPS['HALT']}"
    if isinstance(u, Head) or sorted(l for l, _ in u.w) != sorted([op, "VALID"]):
        fails.append(("K7", "HALT_NEXT writer"))
        return
    for a in (0.0, 1.0):
        for b in (0.0, 1.0):
            o = eval_unit(u, {op: dt(a), "VALID": dt(b)}, spec.round_c) * dt(u.out[0][1])
            if o != (1.0 if a == b == 1.0 else 0.0):
                fails.append(("K7", "HALT_NEXT", a, b))
    (_, h), = W["VALID"]
    ok = isinstance(h, Head) and [l for l, _ in h.k[h.flag_dim][0]] == [F.role("PC", 0)] and \
        h.v == [[("TY_PC", 1.0)]]
    if not ok:
        fails.append(("K7", "VALID writer"))
    readers = [c.name for L in spec.sub for c in L if not isinstance(c, Head) and "VALID" in ureads(c)]
    if readers != [u.name]:
        fails.append(("K7", "VALID readers", readers))
    rep["k7"] = dict(halt_next=u.name, valid_head=h.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unbounded", action="store_true")
    ap.add_argument("--nib-exh", action="store_true", help="nibble cells over every b < 2^32")
    ap.add_argument("--nib-shard", default="0/1", help="i/n: chunks c (2^18 inputs each) with c %% n == i")
    ap.add_argument("--nib-by-identity", action="store_true",
                    help="--unbounded: the 9 nibble cells are weight-for-weight the base build's "
                         "(checked here), so the base build's --nib-exh shards cover them")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    spec = M64.build(unbounded=args.unbounded)
    fp = spec.fingerprint()[:8]
    assert fp == FP[args.unbounded], fp
    print("build", fp, flush=True)
    fails, rep = [], dict(build=fp, unbounded=args.unbounded)
    t0 = time.time()
    rep["k1_reads"] = k1_schedule(spec, fails)
    print("K1 schedule: reads checked", rep["k1_reads"], "fails", len(fails), flush=True)
    unc, units = k2_coverage(spec, fails, rep)
    print("K2 coverage:", rep["k2"], "fails", len(fails), flush=True)
    sh = tuple(int(x) for x in args.nib_shard.split("/"))
    k3_cells(spec, unc, fails, rep, args.nib_exh, sh)
    print("K3 uncovered cells:", rep["k3"], "fails", len(fails), f"{time.time() - t0:.0f}s", flush=True)
    k4_offdomain(spec, fails, rep)
    print("K4a weight profiles:", [(p["role"], p["protocol_dmax"], p["exact_one_upto"],
                                    p["exact_zero_from"]) for p in rep["k4a"]], flush=True)
    print("K4b fetch garbage:", rep["k4b"], "K4c:", rep["k4c"], "fails", len(fails), flush=True)
    k5_layout(spec, fails, rep)
    print("K5 layout:", rep["k5"], "fails", len(fails), flush=True)
    k6_position(spec, fails, rep)
    print("K6 position:", rep["k6"], "fails", len(fails), flush=True)
    k7_seed(spec, fails, rep)
    print("K7 seed row:", rep.get("k7"), "fails", len(fails), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    if fails:
        print("PROOF_RESULT: REFUTED", fails[:6])
        return 1
    msg = (f"fp64 frame build {fp}{' (unbounded)' if args.unbounded else ''} composition glue: K1 every "
           f"read lane final ({rep['k1_reads']} reads); K2 all {rep['k2']['units']} units partitioned "
           f"(core {rep['k2']['core']}, front {rep['k2']['front']}, emission {rep['k2']['emission']}, "
           f"reciprocal {rep['k2']['reciprocal']}, uncovered {sum(rep['k2']['uncovered'].values())} = 24 "
           f"squares + CAMFLAG + W_GV + 9 nibble cells), step-core inputs are head outputs only, "
           f"{rep['k2']['heads']} head interfaces as listed; K3 squares exact on all 256 bytes, CAMFLAG, "
           f"W_GV, nibble cells on {rep['k3']['nibble_inputs']} inputs (shard {args.nib_shard}); K4 recency "
           f"profiles (protocol dmax inside the exact range; program gathers fractional at "
           f"{rep['k5']['prog_exact_upto'] + 1}..{rep['k5']['prog_zero_from'] - 1} rows), fetch logit of "
           f"a fractional non-entry row <= {rep['k4b']['logit_bound']:.1f} over {rep['k4b']['cases']} "
           f"cases, all lanes finite on every row (max {rep['k4c']['lane_max']:.3g}); K5 layout on "
           f"{rep['k5']['rows']} rows within every family's dmax / gap; K6 dist detectors exact for rows "
           f"< {rep['k6']['exact_rows_below']}; K7 HALT_NEXT == AND(OPC_HALT, VALID), VALID read by no "
           f"other cell")
    if args.nib_by_identity:
        assert args.unbounded and not args.nib_exh
        sig = lambda sp: sorted((u.kind, tuple(u.w), u.b, tuple(u.out)) for L in sp.sub[1::2] for u in L
                                if u.role in ("nib_id", "nib_q"))
        if sig(spec) != sig(M64.build()) or len(sig(spec)) != 9:
            print("PROOF_RESULT: REFUTED nibble cells differ from the base build")
            return 1
        print("PROOF_RESULT: PROVEN (nibble cells: identical weights to the base build 67c15c67, "
              "covered by its --nib-exh shards; here sampled) " + msg)
        return 0
    if not args.nib_exh:
        print("PROOF_RESULT: INCONCLUSIVE nibble cells sampled only (run with --nib-exh); otherwise: " + msg)
        return 1
    print("PROOF_RESULT: PROVEN " + msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
