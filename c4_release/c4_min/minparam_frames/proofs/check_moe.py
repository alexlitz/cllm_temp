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
    M = fp64 if kind == "fp64" else fp32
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


def check_finite(m, fails):
    INF = 1e300
    pad = lambda lo, hi: (lo - abs(lo) * 1e-9 - 1e-300, hi + abs(hi) * 1e-9 + 1e-300)
    iv = {l: [0.0, 0.0] for l in m.lanes}
    for tok, wr in m.embed.items():
        for l, w in wr:
            iv[l][0] = min(iv[l][0], w); iv[l][1] = max(iv[l][1], w)
    if m.pos_lane:
        iv[m.pos_lane][1] += float((m.pos_mod or 2 ** 53) - 1)
    iv = {l: tuple(v) for l, v in iv.items()}
    worst = 0.0
    for s, L in enumerate(m.sub):
        add = {}
        for c in L:
            if isinstance(c, Head):
                vr = [_aff(rd, 0.0, iv) for rd in c.v]
                for j, od in enumerate(c.o):
                    lo, hi = min(0.0, vr[j][0]), max(0.0, vr[j][1])
                    for l, w in od:
                        a, b = add.get(l, (0.0, 0.0))
                        add[l] = (a + min(w * lo, w * hi), b + max(w * lo, w * hi))
                continue
            lo, hi = _aff(c.w, c.b, iv)
            worst = max(worst, abs(lo), abs(hi))
            if c.kind == "relu":
                h = (max(0.0, lo), max(0.0, hi))
            elif c.kind == "lin":
                h = (lo, hi)
            elif c.kind == "round":
                h = (lo - 1, hi + 1)
            elif c.kind == "sink":
                for kw, kb in c.keys:
                    a, b = _aff(kw, kb, iv)
                    worst = max(worst, abs(a), abs(b))
                h = (0.0, 1.0)
            else:   # swiglu: silu(g) in [-0.2785, max(0, g_hi)]
                glo, ghi = _aff(c.gw, c.gb, iv)
                worst = max(worst, abs(glo), abs(ghi))
                sl = (-0.2785, max(0.0, ghi))
                cand = [sl[0] * lo, sl[0] * hi, sl[1] * lo, sl[1] * hi]
                h = (min(cand), max(cand))
            for l, w in c.out:
                a, b = add.get(l, (0.0, 0.0))
                add[l] = (a + min(w * h[0], w * h[1]), b + max(w * h[0], w * h[1]))
        for l, (a, b) in add.items():
            iv[l] = pad(iv[l][0] + a, iv[l][1] + b)
        worst = max(worst, max(max(abs(a), abs(b)) for a, b in iv.values()))
        if not math.isfinite(worst) or worst > INF:
            fails.append(f"F: unbounded at sublayer {s}")
            break
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("fp64", "fp32"), default="fp64")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    base, m = build(a.kind)
    fails = []
    moved = check_same(base, m, fails)
    n_gate = check_gate(m, fails)
    n_dead, per_op = check_routed(m, fails)
    worst = check_finite(m, fails)
    cen = m.census()
    rep = dict(kind=a.kind, base_fingerprint=base.fingerprint()[:16], moe_fingerprint=m.fingerprint()[:16],
               moved_expert_cells=moved, gate_cases=n_gate, skipped_cells_per_op=per_op,
               finite_bound=worst, moe_census=cen.get("moe"), fails=fails[:20])
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "skipped_cells_per_op"}, indent=1))
    if fails:
        print("PROOF_RESULT: REFUTED", fails[:5])
        return 1
    print(f"PROOF_RESULT: PROVEN MoE Doom {a.kind} {m.fingerprint()[:8]} (base {base.fingerprint()[:8]}): "
          f"same cells ({moved} expert cells re-placed, depth {len(m.sub)}); router exact top-1 = family(op) "
          f"for {len(m.oplist)}+1 opcodes x {len(m.moe['routers'])} MoE layers ({n_gate} cases, margin >= 1/2); "
          f"every skipped cell dead at its opcode ({n_dead} (op, cell) pairs); all lanes finite (bound {worst:.3g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
