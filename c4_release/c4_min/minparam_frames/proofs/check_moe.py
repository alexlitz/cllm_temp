"""EXH: the MoE organisation of the Doom frame build (moe.py) is exact.  *[draft — AI-written,
pending review]*  docs/FRAMES_E1M1_MOE.md.

On the REAL built weights (fp64 or fp32 Doom variant, `moe.moe_spec(build(...))`):

 S  same network: the MoE spec holds exactly the base spec's cells (every head and unit, compared
    field by field: kind, reads, weights, biases, outputs, step scope), the same embedding,
    unembedding, lanes and depth; only sublayer placement may differ and only for expert cells
    (each still after all writers of what it reads: the scheduler's assertion).
 G  gate exact: for every MoE layer and every opcode o of the build (and o = none: a step row
    whose fetch matched nothing), the router logits at an exact one-hot OPC = e_o are computed
    exactly (rationals) and in the evaluators' float arithmetic (the compiled router matrix times
    the one-hot vector plus bias: one non-zero product), the top-1 expert is unique with margin
    >= 1/2, and it is family(o).  The router reads only OPC lanes.  (That OPC is an exact one-hot
    at step rows is the fetch head's proven one-hot selection, fdoom-*-heads.)
 R  routed == all-cells, every opcode: liveness is recomputed on the MoE spec; for every opcode
    o and every MoE layer, every step cell outside the routed set (shared + expert family(o)) is
    DEAD at o: it writes no lane that any live consumer reads (roots: every head's q/k/v reads,
    the unembedding, every non-step cell), or its output is exactly 0 at o whatever its other
    (finite) inputs (a swiglu gate / relu / lin / round whose affine read of OPC lanes is exactly
    0 resp. <= 0 at e_o).  Hence the routed evaluation gives every live lane the same value as the
    all-cells evaluation (live cells read only live lanes, by construction of the live set; the
    dropped terms are exact zeros), so the logits -- and every emitted token -- are identical.
 F  finiteness (the "finite inputs" premise of R): an interval bound on every lane and every
    pre-activation of the network, for every row (induction over rows and sublayers; heads output
    a sub-convex combination of cached values), is finite.
 P  (--kind mixed-plan only: llmvm-mixed evaluated under its dtype plan, mixed.cell_plan, fp32 cells
    in float32 -- docs/LLMVM_MIXED.md section 5.5)  (P1) every fp32 cell skipped at an opcode o whose
    deadness rests on "its output is exactly 0 at o" (it writes a lane live at o) is exactly 0 in
    float32 too: its OPC weights and bias are float32 numbers and the float32 value of the affine
    read at e_o is 0 (<= 0 for relu), as in rationals; (P2) F is run plan-aware (fp32 cells:
    float32 epsilon, exact-integer range 2^24, round range 2^22 with C = 1.5*2^23, every lane read
    cast to float32, the fp32 pack's output sum inflated at float32 before it is added to the
    residual), and every lane an fp32 cell reads, every fp32 pre-activation and gate, every fp32 unit
    output and every fp32 pack output sum is bounded below the float32 maximum / 4 -- so the cast of
    the float64 residual to float32 and the float32 evaluation stay finite and the dense plan
    evaluation never forms 0 * inf.

Float details the argument relies on, from the existing evaluator proofs: exact-weight layers are
exact in any summation order (BatchRunner docstring); inexact layers are evaluated by the routed
evaluators with the full matrices and the non-routed units' outputs set to 0 (core.Runner,
BatchRunner._ffn_routed), so the matvec is the same; adding +-0 terms never changes a float sum.

    python c4_min/minparam_frames/proofs/check_moe.py --kind fp64
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from c4_min.minparam_frames import moe as MO  # noqa: E402
from c4_min.minparam_frames.core import Head  # noqa: E402


def build(kind):
    from c4_min.minparam_frames import fp32, fp64
    if kind in ("mixed", "mixed-plan"):  # llmvm-mixed (docs/LLMVM_MIXED.md)
        from c4_min.minparam_frames import mixed as M
    elif kind in ("fp64", "fp32"):
        M = fp64 if kind == "fp64" else fp32
    else:
        raise KeyError(kind)
    base = M.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)
    return base, MO.moe_spec(base)


def cell_sig(c):
    d = dict(c.__dict__)
    d.pop("name", None)
    return json.dumps(d, sort_keys=True, default=str)


def check_same(base, m, fails):
    a = {c.name: cell_sig(c) for L in base.sub for c in L}
    b = {c.name: cell_sig(c) for L in m.sub for c in L}
    if a != b:
        fails.append("S: cell sets differ")
    if base.lanes != m.lanes or base.embed != m.embed or base.unembed != m.unembed or \
            base.out_ids != m.out_ids or len(base.sub) != len(m.sub):
        fails.append("S: lanes/embedding/unembedding/depth differ")
    asg = m.moe["assign"]
    pos_b = {c.name: s for s, L in enumerate(base.sub) for c in L}
    moved = [c.name for s, L in enumerate(m.sub) for c in L if pos_b[c.name] != s]
    if any(not asg.get(n) for n in moved):
        fails.append(f"S: non-expert cells moved: {[n for n in moved if not asg.get(n)][:5]}")
    return len(moved)


def check_gate(m, fails):
    net = m.compile()
    ops = list(m.oplist)
    idx = m.lanes
    n = 0
    for s, r in m.moe["routers"].items():
        for e, rd in r["W"].items():
            if any(not l.startswith("OPC_") for l, _ in rd):
                fails.append(f"G: router {s} reads a non-OPC lane")
        _, layer = net.layers[s]
        R = layer["route"]
        for o in ops + [None]:
            lg = MO.router_logits(r, lambda l: 1 if (o is not None and l == f"OPC_{o}") else 0)
            want = MO.family(o)
            best = sorted(lg.items(), key=lambda kv: -kv[1])
            if best[0][0] != want or best[0][1] - best[1][1] < Fraction(1, 2):
                fails.append(f"G: layer {s} op {o}: top {best[:2]} want {want}")
            x = np.zeros(net.D, dtype=m.dtype)
            if o is not None:
                x[idx[f"OPC_{o}"]] = 1
            fl = R["Wr"] @ x + R["br"]
            if R["experts"][int(np.argmax(fl))] != want or \
                    any(fl[k] != float(lg[e]) for k, e in enumerate(R["experts"])):
                fails.append(f"G: layer {s} op {o}: float router differs from exact")
            n += 1
    return n


def check_routed(m, fails):
    ls, _ = MO.liveness(m)
    asg = m.moe["assign"]
    ops = list(m.oplist)
    n_dead = 0
    per_op = {}
    for o in ops + [None]:
        fam = MO.family(o)
        skipped = 0
        for s, r in m.moe["routers"].items():
            for u in m.sub[s]:
                if isinstance(u, Head) or not u.step:
                    continue
                e = asg.get(u.name)
                routed = e is None or e == fam
                if not routed:
                    skipped += 1
                    if o in ls[u.name]:
                        fails.append(f"R: op {o}: unit {u.name} ({e}) skipped but live")
        # step cells outside MoE layers are never skipped; expert cells must all be in MoE layers
        for s, L in enumerate(m.sub):
            if s in m.moe["routers"]:
                continue
            for u in L:
                if not isinstance(u, Head) and u.step and asg.get(u.name):
                    fails.append(f"R: expert unit {u.name} in a layer without a router")
        per_op[str(o)] = skipped
        n_dead += skipped
    # the assignment equals the one recomputed from the MoE spec's own weights
    asg2, _ = MO.assign(m)
    for n in m.moe.get("demoted", []):  # moe_spec's depth-keeping fallback: these stay shared
        asg2[n] = None
    if asg2 != asg:
        fails.append("R: assignment recomputed on the MoE spec differs")
    return n_dead, per_op


def _aff(rd, b, iv):
    lo = hi = float(b)
    for l, w in rd:
        a, c = iv[l]
        if w >= 0:
            lo += w * a; hi += w * c
        else:
            lo += w * c; hi += w * a
    return lo, hi


def _relu_groups(units):
    """relu units of one sublayer that read the same affine form z = w.x (identical reads and
    weights) and write one common lane: their summed output is a piecewise-linear function of z
    alone.  Returns {(lane, w-key): [(bias, out weight), ...]} for groups of >= 2 units."""
    g = {}
    for u in units:
        if isinstance(u, Head) or u.kind != "relu" or len(u.out) != 1:
            continue
        key = (u.out[0][0], tuple(u.w))
        g.setdefault(key, []).append((u.b, u.out[0][1], u))
    return {k: v for k, v in g.items() if len(v) >= 2}


def _pwl_range(terms):
    """range over ALL real z of sum_i s_i relu(z + b_i) if bounded (sum s_i == 0), else None."""
    if sum(s for _, s, _ in terms) != 0:
        return None
    pts = [-b for b, _, _ in terms]
    vals = [sum(s * max(0.0, z + b) for b, s, _ in terms) for z in pts]
    vals.append(0.0)                                    # z -> -inf
    vals.append(sum(s * b for b, s, _ in terms))        # z -> +inf (slope 0 there)
    return min(vals), max(vals)


def _is_intw(v):
    return float(v).is_integer()


def check_plan_zero(m, plan, fails):
    """P1 (module docstring): fp32 cells whose skip rests on zero_at are exactly 0 in float32."""
    ls, live = MO.liveness(m)
    asg = m.moe["assign"]
    ops = list(m.oplist)
    ops_lanes = {MO.opc_lane(o) for o in ops}
    f32 = np.float32
    n = 0
    for o in ops + [None]:
        fam = MO.family(o)
        for s in m.moe["routers"]:
            for u in m.sub[s]:
                if isinstance(u, Head) or not u.step or plan.get(u.name) != "fp32":
                    continue
                e = asg.get(u.name)
                if e is None or e == fam:
                    continue
                if not any(l in live[o] for l, _ in u.out):
                    continue                # writes no live lane at o: dtype-independent
                n += 1
                cands = []
                if u.kind == "swiglu":
                    cands = [(u.gw, u.gb, "eq"), (u.w, u.b, "eq")]
                elif u.kind in ("lin", "round"):
                    cands = [(u.w, u.b, "eq")]
                elif u.kind == "relu":
                    cands = [(u.w, u.b, "le")]
                ok = False
                for rd, b, how in cands:
                    v = MO._affine_at(rd, b, ops_lanes, o)
                    if v is None or not (v == 0 if how == "eq" else v <= 0):
                        continue
                    ws = [w for _, w in rd] + [b]
                    if any(float(f32(w)) != float(w) for w in ws):
                        continue
                    acc = f32(0.0)
                    for l, w in rd:
                        xv = 1.0 if (o is not None and l == MO.opc_lane(o)) else 0.0
                        acc = f32(acc + f32(w) * f32(xv))
                    acc = f32(acc + f32(b))
                    if (acc == 0) if how == "eq" else (acc <= 0):
                        ok = True
                        break
                if u.kind == "round" and ok:   # (0 + C32) - C32 == 0 in float32
                    C32 = f32(1.5 * 2 ** 23)
                    ok = f32(f32(f32(0.0) + C32) - C32) == 0
                if not ok:
                    fails.append(f"P1: op {o}: fp32 unit {u.name} skipped, not exactly 0 in float32")
    return n


def check_finite(m, fails, plan=None, pstat=None, trace=None, lemmas=None, skip=None, tokens=None, drop=None,
                 heads_out=None, snap=None):
    """Abstract interpretation (interval + integrality) of every lane at every row, sound for the
    float evaluation.  Facts used: (i) every head selects exactly one cached row (weight exactly 1)
    or none (output exactly 0) -- the proven head one-hot property (fdoom-*-heads), so a head's
    output lane takes a value of its V read at some row, or 0; (ii) integer arithmetic below 2^24
    (fp32) / 2^53 (fp64) is exact; outside that the interval is inflated by 64 eps relative.
    Units: relu/lin keep integrality of an integer affine read (integer weights and bias); a round
    unit's output is an integer within 0.5 + rounding slack of its input; a swiglu gate whose gate
    read is an integer in [0, 1] (i.e. 0 or 1) outputs exactly 0 or exactly its value read
    (silu(64) == 64 in float, the read is dyadic/64); a COMPLEMENTARY pair of such gates on the
    same 0/1 lane g (gate g and gate 1 - g) writing the same lane contributes exactly one of the
    two value reads; relu groups forming a bounded piecewise-linear function of one integer affine
    form (the ge / is_eq detectors) take only the values of that function at integers.  Anything
    else falls back to plain interval arithmetic.

    Opt-in extensions (default off: every existing call unchanged; docs/LLMVM_MIXED.md section 5.10):
      skip:   cell -> key or None.  Cells with a key may be SKIPPED by an evaluator (the fast
              evaluator skips step cells on non-step rows; the routed MoE evaluator skips the
              non-routed experts' cells on step rows); cells with the same key are skipped
              together.  Every such cell's contribution is hulled with 0, and a relational group
              (floor lane, relu group, complementary pair) is used only if all its members share
              one key (then its result is hulled with 0); otherwise its members fall back to plain
              intervals.  The result is then sound for the dense, fast and routed evaluations at once.
      lemmas: {lane: (lo, hi, integral, after_sublayer)}: a PROVEN fact about the lane's whole value
              on every row (and under every skip pattern), applied after `after_sublayer` (the last
              sublayer writing the lane; the caller asserts nothing reads it earlier).
      tokens: the embedding hull is taken over these token ids only (a row class whose token set is
              checked at run time; check_roles.py); ids without an embedding row are all-zero rows.
      drop:   cell -> True if the cell is NOT evaluated on the rows analysed (contributes nothing; the
              fast evaluator's step cells on a non-step row class).  Relational groups with a dropped
              member are not used (their other members fall back to plain intervals).
      heads_out: (head, v dim) -> (lo, hi, integral) or None: the bound of that head's output dim on
              the rows analysed (e.g. a runtime-checked bound of the value at every support row, hulled
              with 0); None: the default (the head's v read under the current state, hulled with 0).
      snap:   a list that receives, for every sublayer s, the state (lane -> (lo, hi, integral))
              BEFORE sublayer s, and finally the state after the last sublayer.
    pstat (when given) also receives lane_max (the largest |bound| of any residual lane after any
    sublayer: the plan casts the WHOLE residual to float32 for every fp32 pack) and read32 (per lane,
    the largest |bound| at which an fp32 cell reads it)."""
    skip = skip or (lambda u: None)
    lemmas = lemmas or {}
    drop = drop or (lambda c: False)
    dt = m.dtype
    import numpy as _np
    eps = float(_np.finfo(dt).eps)
    LIM = float(_np.finfo(dt).max) / 4
    EXACT = 2.0 ** (24 if dt == _np.float32 else 53)
    C = float(m.round_c)
    G = None
    # plan-aware (P2): per-cell precision; fp32 cells evaluate in float32
    plan = plan or {}
    EPS32, EXACT32, C32, RMAX32 = float(_np.finfo(_np.float32).eps), 2.0 ** 24, 1.5 * 2 ** 23, 2.0 ** 22
    LIM32 = float(_np.finfo(_np.float32).max) / 4
    P32 = [False]                   # the cell being evaluated is an fp32 cell
    w32 = [0.0]                     # worst bound seen on an fp32 read / pre-activation / output
    w32_at = [None]                 # (cell, lane, bound) of the worst fp32 read
    over32 = set()                  # (fp32 cell, lane) reads whose interval exceeds LIM32
    read32 = {}                     # lane -> largest |bound| of an fp32 read of it
    lane_max = [0.0, None]          # largest |bound| of any lane after any sublayer, and where
    CUR = [None]

    def hull0(t, key):
        """contribution (lo, hi, int, ...) of a cell that may be skipped: hull with exact 0"""
        if key is None:
            return t
        return (min(0.0, t[0]), max(0.0, t[1])) + tuple(t[2:])

    def gkey(us):
        """the common skip key of a group, or False if members differ"""
        ks = {skip(u) for u in us}
        return ks.pop() if len(ks) == 1 else False

    def is32(u):
        return (not isinstance(u, Head)) and plan.get(u.name) == "fp32"

    def infl(lo, hi, integral=False, f32=None):
        f32 = P32[0] if f32 is None else f32
        ex, ep = (EXACT32, EPS32) if f32 else (EXACT, eps)
        if integral and max(abs(lo), abs(hi)) < ex:
            return lo, hi
        r = (max(abs(lo), abs(hi)) + 1.0) * 64 * ep
        return lo - r, hi + r

    # state: lane -> (lo, hi, int)
    st = {l: [0.0, 0.0, True] for l in m.lanes}
    for tok, wr in m.embed.items():
        if tokens is not None and tok not in tokens:
            continue
        for l, w in wr:
            st[l][0] = min(st[l][0], w); st[l][1] = max(st[l][1], w); st[l][2] &= _is_intw(w)
    if m.pos_lane:
        st[m.pos_lane][1] += float((m.pos_mod or 2 ** 53) - 1)
    st = {l: tuple(v) for l, v in st.items()}
    emb_lanes = {l for wr in m.embed.values() for l, _ in wr} | ({m.pos_lane} if m.pos_lane else set())

    def aff(rd, b):
        lo = hi = float(b)
        integ = _is_intw(b)
        for l, w in rd:
            a, c, it = st[l]
            if P32[0]:                  # the float64 lane cast to float32 (exact for integers < 2^24)
                if max(abs(a), abs(c)) > w32[0]:
                    w32_at[0] = (CUR[0], l, max(abs(a), abs(c)))
                if not max(abs(a), abs(c)) <= LIM32:
                    over32.add((CUR[0], l))
                read32[l] = max(read32.get(l, 0.0), abs(a), abs(c))
                w32[0] = max(w32[0], abs(a), abs(c))
                if not (it and max(abs(a), abs(c)) < EXACT32):
                    r = (max(abs(a), abs(c)) + 1.0) * EPS32
                    a, c = a - r, c + r
            if w >= 0:
                lo += w * a; hi += w * c
            else:
                lo += w * c; hi += w * a
            integ = integ and it and _is_intw(w)
        lo, hi = infl(lo, hi, integ)
        if P32[0]:
            w32[0] = max(w32[0], abs(lo), abs(hi))
        return lo, hi, integ

    def is01(l):
        lo, hi, it = st[l]
        return it and lo >= 0 and hi <= 1

    RMAX = 2.0 ** (22 if dt == _np.float32 else 51)   # magic rounding exact below this

    # Floor-difference lanes: every writer of the lane (over all sublayers) is a lin unit
    # s*(v + b) or a round unit s*R(v/d + beta) of the SAME integer form v (d a power of two,
    # beta = (xb - (d-1)/2)/d with xb integer, so R = floor((v + xb)/d) exactly while
    # |v/d + beta| < RMAX).  With zero drift (sum_lin s + sum_round s/d == 0) the lane is
    # const - sum s_j frac_j, frac_j in [0, (d_j-1)/d_j] (bit / byte / wrap extraction): bounded
    # whatever v is; integral when every coefficient is.
    writers = {}
    for si, L in enumerate(m.sub):
        for u in L:
            if isinstance(u, Head):
                for od in u.o:
                    for l, _ in od:
                        writers.setdefault(l, []).append((si, None))
            else:
                for l, _ in u.out:
                    writers.setdefault(l, []).append((si, u))
    fgroups = {}
    for lane, ws in writers.items():
        us = [u for _, u in ws]
        if any(u is None or u.kind not in ("lin", "round") or not u.w
               for u in us) or not any(u.kind == "round" for u in us):
            continue
        keys = {tuple((l, w / u.w[0][1]) for l, w in u.w) for u in us}
        if len(keys) != 1:
            continue
        fgroups[lane] = (max(si for si, _ in ws), us, keys.pop())
    fdone = {id(u) for _, us, _ in fgroups.values() for u in us}
    last_of = {}
    for lane, (si, us, key) in fgroups.items():
        if any(drop(u) for u in us):
            continue
        last_of.setdefault(si, []).append(lane)

    def floor_lane(lane):
        _, us, key = fgroups[lane]
        sk = gkey(us)
        if sk is False:                 # members skipped independently: no relational bound
            return None
        g = 1.0                         # v = key . x (first weight 1); unit reads w0 * v

        def wout(u):
            return sum(w for l, w in u.out if l == lane)
        g32 = any(is32(u) for u in us)
        P32[0] = g32
        vlo, vhi, vint = aff([(l, g * k) for l, k in key], 0.0)
        P32[0] = False
        if not vint:
            return None
        rmax = RMAX32 if g32 else RMAX
        if g32 and max(abs(vlo), abs(vhi)) + max(abs(u.b) for u in us) >= EXACT32 / 4:
            return None
        drift, const, lo_, hi_ = 0.0, 0.0, 0.0, 0.0
        for u in us:
            sc = u.w[0][1] / g
            so = wout(u)
            if u.kind == "lin":
                if sc not in (1.0, -1.0):
                    return None
                drift += so * sc
                const += so * u.b
                continue
            if sc <= 0:
                return None
            d = 1.0 / sc
            if not float(d).is_integer() or (int(d) & (int(d) - 1)):
                return None
            xb = u.b * d + (d - 1) / 2
            if not float(xb).is_integer() or max(abs(vlo), abs(vhi)) / d + abs(u.b) >= rmax:
                return None
            drift += so / d
            const += so * xb / d
            fr = (d - 1) / d
            lo_ += min(0.0, -so * fr)
            hi_ += max(0.0, -so * fr)
        if drift != 0:
            return None
        integ = all(float(wout(u)).is_integer() for u in us) and \
            all(u.kind == "round" or float(u.b).is_integer() for u in us)
        lo, hi = const + lo_, const + hi_
        if integ:
            lo, hi = math.ceil(lo - 1e-9), math.floor(hi + 1e-9)
        return hull0((lo, hi, integ), sk)

    worst = 0.0
    for s, L in enumerate(m.sub):
        if snap is not None:
            snap.append(dict(st))
        L = [c for c in L if not drop(c)]
        add = {}                      # lane -> list of (lo, hi, int) contributions
        done = set()
        override = {}
        for lane in last_of.get(s, []):
            r = floor_lane(lane)
            if r is not None:
                override[lane] = r          # the lane's whole value (it starts at 0: no embedding)
        # bounded relu groups on an integer form
        for (lane, _), terms in _relu_groups(L).items():
            u0 = terms[0][2]
            g32 = any(is32(u) for _, _, u in terms)
            if g32 and not all(is32(u) for _, _, u in terms):
                continue
            P32[0] = g32
            zl, zh, zi = aff(u0.w, 0.0)
            P32[0] = False
            if g32 and not (zi and max(abs(zl), abs(zh)) + max(abs(b) for b, _, _ in terms) < EXACT32 / 4):
                continue
            if not zi or sum(sv for _, sv, _ in terms) != 0 or zh - zl > 1e6 and False:
                continue
            if not all(_is_intw(b) for b, _, _ in terms):
                continue
            sk = gkey([u for _, _, u in terms])
            if sk is False:
                continue
            r = hull0(_pwl_range(terms), sk)
            vals_int = all(_is_intw(sv) for _, sv, _ in terms)
            if g32:
                w32[0] = max(w32[0], abs(r[0]), abs(r[1]))
            add.setdefault(lane, []).append((r[0], r[1], vals_int, g32))
            for _, _, u in terms:
                done.add(id(u))
            worst = max(worst, abs(zl), abs(zh))
        # complementary select pairs on a 0/1 lane
        sw = [u for u in L if not isinstance(u, Head) and u.kind == "swiglu" and len(u.gw) == 1
              and len(u.out) == 1 and id(u) not in done]
        by = {}
        for u in sw:
            g, w = u.gw[0]
            by.setdefault((u.out[0][0], g), []).append(u)
        for (lane, g), us in by.items():
            if not is01(g):
                continue
            pos = [u for u in us if u.gw[0][1] > 0 and u.gb == 0]
            neg = [u for u in us if u.gw[0][1] < 0 and u.gb == -u.gw[0][1]]
            if len(pos) == 1 and len(neg) == 1 and pos[0].gw[0][1] == -neg[0].gw[0][1] and \
                    is32(pos[0]) == is32(neg[0]) and gkey([pos[0], neg[0]]) is not False:
                outs = []
                g32 = is32(pos[0])
                for u in (pos[0], neg[0]):
                    k = u.out[0][1] * abs(u.gw[0][1])   # output = out_w * G * read
                    P32[0] = g32
                    lo, hi, it = aff([(l, w * k) for l, w in u.w], u.b * k)
                    P32[0] = False
                    outs.append((lo, hi, it))
                add.setdefault(lane, []).append((min(o[0] for o in outs + [(0, 0, 1)]),
                                                 max(o[1] for o in outs + [(0, 0, 1)]),
                                                 all(o[2] for o in outs), g32))
                done.add(id(pos[0])); done.add(id(neg[0]))
        for c in L:
            if id(c) in done:
                continue
            if isinstance(c, Head):
                for j, od in enumerate(c.o):
                    ho = heads_out(c, j) if heads_out is not None else None
                    if ho is not None:
                        lo, hi, it = ho
                    else:
                        lo, hi, it = aff(c.v[j], 0.0)
                    lo, hi = min(0.0, lo), max(0.0, hi)
                    for l, w in od:
                        add.setdefault(l, []).append((min(w * lo, w * hi), max(w * lo, w * hi),
                                                      it and _is_intw(w), False))
                continue
            P32[0] = is32(c)
            CUR[0] = c.name
            cC, cE, cEX = (C32, EPS32, EXACT32) if P32[0] else (C, eps, EXACT)
            lo, hi, it = aff(c.w, c.b)
            worst = max(worst, abs(lo), abs(hi))
            if c.kind == "relu":
                h = (max(0.0, lo), max(0.0, hi), it)
            elif c.kind == "lin":
                h = (lo, hi, it)
            elif c.kind == "round":
                sl = 0.5 + (0.0 if max(abs(lo), abs(hi)) < cEX / 4 else 2 * cC * cE + 2 * cE * max(abs(lo), abs(hi)))
                h = (math.floor(lo - sl), math.ceil(hi + sl), True)
            elif c.kind == "sink":
                for kw, kb in c.keys:
                    a, b, _ = aff(kw, kb)
                    worst = max(worst, abs(a), abs(b))
                h = (0.0, 1.0, False)
            else:
                glo, ghi, git = aff(c.gw, c.gb)
                worst = max(worst, abs(glo), abs(ghi))
                Gw = abs(c.gw[0][1]) if len(c.gw) == 1 else None
                if len(c.gw) == 1 and git and Gw and glo >= 0 and ghi <= Gw and \
                        is01(c.gw[0][0]):
                    # gate exactly 0 or G (silu(G) == G): output 0 or G*read exactly
                    rlo, rhi, rit = aff([(l, w * Gw) for l, w in c.w], c.b * Gw)
                    h = (min(0.0, rlo, rhi), max(0.0, rlo, rhi), rit)
                else:
                    sl = (-0.2785, max(0.0, ghi) * (1 + 4 * cE))
                    cand = [sl[0] * lo, sl[0] * hi, sl[1] * lo, sl[1] * hi]
                    h = (min(cand), max(cand), False)
            if P32[0]:
                w32[0] = max(w32[0], abs(h[0]), abs(h[1]))
            h = hull0(h, skip(c))
            for l, w in c.out:
                add.setdefault(l, []).append((min(w * h[0], w * h[1]), max(w * h[0], w * h[1]),
                                              h[2] and _is_intw(w), P32[0]))
            P32[0] = False
        for l, cs in add.items():
            lo, hi, it = st[l]
            # the fp32 pack's output for lane l is summed in float32, then added: (x + d64) + d32
            a32 = [cc for cc in cs if cc[3]]
            if a32:
                l3 = sum(cc[0] for cc in a32)
                h3 = sum(cc[1] for cc in a32)
                i3 = all(cc[2] for cc in a32)
                l3, h3 = infl(l3, h3, i3, f32=True)
                w32[0] = max(w32[0], abs(l3), abs(h3))
                cs = [cc for cc in cs if not cc[3]] + [(l3, h3, i3, False)]
            for a, b, ci, _ in cs:
                lo += a; hi += b; it = it and ci
            lo, hi = infl(lo, hi, it, f32=False)
            st[l] = (lo, hi, it)
        for l, r in override.items():
            if l not in emb_lanes:
                st[l] = r
        for l, (llo, lhi, lint, after) in lemmas.items():
            if after == s:
                st[l] = (float(llo), float(lhi), bool(lint))
        for l, (a, b, _) in st.items():
            if max(abs(a), abs(b)) > lane_max[0]:
                lane_max[0], lane_max[1] = max(abs(a), abs(b)), (s, l)
        if trace is not None:
            for l in add.keys() | override.keys():
                trace.setdefault(l, []).append((s, st[l]))
        worst = max(worst, max(max(abs(a), abs(b)) for a, b, _ in st.values()))
        if not math.isfinite(worst) or worst > LIM:
            big = max(st.items(), key=lambda kv: max(abs(kv[1][0]), abs(kv[1][1])))
            fails.append(f"F-bound: interval exceeds {LIM:.3g} at sublayer {s} (lane {big[0]})")
            break
    if snap is not None:
        snap.append(dict(st))
    if pstat is not None:
        pstat["fp32_bound"] = w32[0]
        pstat["fp32_worst_read"] = w32_at[0]
        pstat["fp32_reads_over"] = sorted(over32)
        pstat["fp32_lim"] = LIM32
        pstat["lane_max"] = lane_max[0]
        pstat["lane_max_at"] = lane_max[1]
        pstat["read32"] = read32
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("fp64", "fp32", "mixed", "mixed-plan"), default="fp64")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--premise-h", action="store_true",
                    help="mixed-plan: discharge premise (H) here (check_premise_h lemmas L_RV, L_QV proven in "
                         "this run; skip-aware intervals, sound for the routed evaluation)")
    a = ap.parse_args()
    assert not a.premise_h or a.kind == "mixed-plan"
    base, m = build(a.kind)
    fails = []
    moved = check_same(base, m, fails)
    n_gate = check_gate(m, fails)
    n_dead, per_op = check_routed(m, fails)
    plan, n_p1, pst = None, 0, {}
    lemmas, skip, hrep = None, None, None
    if a.kind == "mixed-plan":
        from c4_min.minparam_frames import mixed as MX
        plan = MX.cell_plan(m)
        n_p1 = check_plan_zero(m, plan, fails)
    if a.premise_h:
        from c4_min.minparam_frames.proofs import check_premise_h as PH
        hf = []
        skip, _ = PH.skip_fn(m)
        lemmas, hrep = {}, {}
        for lane in ("RV", "QV"):
            info, last = PH.structure(m, lane, hf)
            lemmas[lane] = (0, 2 ** 32, True, last)
        PH.byte_bounds(m, plan, skip, hf)
        hrep["recip"] = PH.recip("moe", hf)
        PH.same_cells(base, m, ["RV", "QV"], hf)
        PH.configure(m, PH.BUILDS["moe"][0])
        for lane in ("RV", "QV"):
            r = PH.exactness(m, lane, 3600)
            if r["verdict"] != "proven":
                hf.append(f"exactness {lane}: {r}")
            r = PH.rational_lemma(m, lane, ["FF", "FT", "TF", "TT"], 3600)
            hrep[f"lemma_{lane}"] = r
            if any(v != "proven" for v in r.values()):
                hf.append(f"lemma {lane}: {r}")
        hrep["fails"] = hf
        if hf:
            print("PROOF_RESULT: INCONCLUSIVE premise (H) lemmas not established:", hf[:3])
            return 2
    worst = check_finite(m, fails, plan=plan, pstat=pst, lemmas=lemmas, skip=skip)
    if a.premise_h and not (pst["lane_max"] <= pst["fp32_lim"] and pst["fp32_bound"] <= pst["fp32_lim"]
                            and not pst["fp32_reads_over"]):
        fails.append(f"F-bound: with the (H) lemmas a lane / fp32 read reaches {pst['lane_max']:.3g} / "
                     f"{pst['fp32_bound']:.3g} > float32 max / 4")
    cen = m.census()
    rep = dict(kind=a.kind, base_fingerprint=base.fingerprint()[:16], moe_fingerprint=m.fingerprint()[:16],
               moved_expert_cells=moved, gate_cases=n_gate, skipped_cells_per_op=per_op,
               finite_bound=worst, moe_census=cen.get("moe"), fails=fails[:20],
               demoted=len(m.moe.get("demoted", [])),
               plan=None if plan is None else dict(fp32_cells=sum(v == "fp32" for v in plan.values()),
                                                   p1_zero_at_fp32_pairs=n_p1, fp32_bound=pst.get("fp32_bound")))
    if a.premise_h:
        rep["premise_H"] = dict(
            statement="discharged in this run: lemmas L_RV, L_QV (check_premise_h: structure, check_recip, plan "
                      "exactness at MOD/DIV, Z3 per operand-sign case); skip-aware intervals (dense, fast, routed)",
            lane_max=pst["lane_max"], lane_max_at=pst["lane_max_at"], fp32_bound=pst["fp32_bound"],
            read_MOD_lo=pst["read32"].get("MOD_lo"), read_AXN_lo=pst["read32"].get("AXN_lo"), lemmas=hrep)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "skipped_cells_per_op"}, indent=1))
    hard = [f for f in fails if not f.startswith("F-bound")]
    if hard:
        print("PROOF_RESULT: REFUTED", hard[:5])
        return 1
    cond = ""
    if plan is not None and not fails and not (pst["fp32_bound"] <= pst["fp32_lim"]):
        lanes = sorted({l for _, l in pst["fp32_reads_over"]})
        rep["plan"]["premise_H"] = dict(
            statement="every residual lane at every row stays below float32 max / 4 (the plan evaluation's own "
                      "standing premise, docs/LLMVM_MIXED.md section 5.6; not proven here)",
            interval_bound_fp32_reads=pst["fp32_bound"], reads_over=len(pst["fp32_reads_over"]),
            lanes_over=lanes, worst=pst["fp32_worst_read"])
        if a.out:
            a.out.write_text(json.dumps(rep, indent=1))
        cond = (f" GIVEN (H) every residual lane stays below float32 max / 4 (the plan's standing premise; plain "
                f"intervals bound every fp32 read except {len(pst['fp32_reads_over'])} reads of {len(lanes)} lanes "
                f"downstream of the DIV/MOD islands, e.g. {lanes[:4]}, worst {pst['fp32_worst_read'][2]:.3g})")
    if fails:   # only the finiteness bound failed: no counterexample, the bound is too loose
        print("PROOF_RESULT: INCONCLUSIVE S/G/R hold; finiteness bound not established:", fails[:3])
        return 2
    print(f"PROOF_RESULT: PROVEN MoE Doom {a.kind} {m.fingerprint()[:8]} (base {base.fingerprint()[:8]}): "
          f"same cells ({moved} expert cells re-placed, depth {len(m.sub)}); router exact top-1 = family(op) "
          f"for {len(m.oplist)}+1 opcodes x {len(m.moe['routers'])} MoE layers ({n_gate} cases, margin >= 1/2); "
          f"every skipped cell dead at its opcode ({n_dead} (op, cell) pairs); all lanes finite (bound {worst:.3g})"
          + (f"; under the dtype plan: {n_p1} (op, fp32 cell) zero-at pairs exactly 0 in float32"
             + (cond if cond else f", every fp32 read / pre-activation / output bounded by "
                f"{pst.get('fp32_bound'):.3g} < float32 max / 4")
             if plan is not None else "")
          + (f"; premise (H) DISCHARGED (lemmas L_RV, L_QV proven in this run): every residual lane after every "
             f"sublayer bounded by {pst['lane_max']:.3g}, MOD_lo reads <= {pst['read32'].get('MOD_lo'):.6g}, AXN_lo "
             f"reads <= {pst['read32'].get('AXN_lo'):.4g}, skip-aware (dense, fast and routed evaluations)"
             if a.premise_h else ""))
    if a.out and a.premise_h:
        a.out.write_text(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
