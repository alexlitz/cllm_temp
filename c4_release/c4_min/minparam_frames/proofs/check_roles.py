"""Role-specialised rows: per row class, which cells can be non-zero, which lanes can be non-zero, and
which lanes any later reader reads -- derived statically from the REAL built weights.  *[draft --
AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.17.

A step frame has 35 rows with fixed roles: (PC,0..4) (AX,0..4) (SP,0..4) (BP,0..4) (STK,0..4)
(MEM,0..8) (END,0).  The network itself decodes a row's role (marker head -> latest marker type and
position -> dist detectors -> ROLE_t_d one-hots, all written by sublayer 3).  A ROW CLASS k is
    (role lanes == the one-hot of role k, exactly)  AND  (the row's token is in the class's token set T_k),
a predicate an evaluator CHECKS at run time on the network's own values (and the token it was fed) and
falls back to the full computation when it does not hold.  Under that premise this script proves, by
abstract interpretation (proofs/check_moe.check_finite: intervals + integrality, sound for the float
evaluation) restricted to the class:

  (a) CELLS: every cell that is not evaluated on the class's rows by the fast evaluator (step cells on a
      non-step class) or whose output is provably exactly +-0 there (relu with pre-activation <= 0; lin /
      round / swiglu whose relevant read is exactly 0) -- adding +-0 to a residual lane never changes it
      (no lane is ever -0: lanes start at +0 and x + y == -0 needs x == y == -0);
  (b) NON-ZERO LANES: every lane whose interval on the class is [0, 0] at every point (before every
      sublayer and at the end) is exactly 0 on every row of the class;
  (c) READERS: the lanes any reader needs on the class.  Sinks: the unembedding restricted to the
      tokens that can be the argmax on the class (item 2 below), the K / V / flag reads of every head
      whose support flag can be non-zero on the class (those rows enter the head's cache and are read by
      later rows through keys and values), and the role lanes (the class check itself).  Backward
      closure: a cell is NEEDED iff it is evaluated, not provably zero, and writes a live lane; a lane is
      LIVE iff a sink or a needed cell reads it and it is not provably 0 (a provably-0 lane is read as
      the literal 0).  Flow-insensitive, hence conservative: every writer of a live lane that can be
      non-zero is needed, so a live lane has v2's value at every point it is read (induction over
      sublayers), and a lane that is not live is never read on the class.
  (u) UNEMBEDDING: per class the logit interval of every output token; token t is dropped when its
      upper bound is below the largest lower bound of any token (then it is never the argmax and never
      ties it; intervals are finite, so no NaN).  The restricted scan over the remaining tokens in index
      order returns the full scan's argmax (first maximal index).

Premises (stated, each discharged elsewhere):
  * head one-hot (check_heads, the fdoom-*-heads records): a head's output on any row is exactly the V
    read at one support row, or exactly 0;
  * value bounds at support rows of the all-row heads: the general (all-row, skip-aware) analysis bounds
    every V read of a non-step head except the emission head's next-frame values; for those the bound
    used here (bytes in [0, 255], flags in {0, 1}, integers) is a RUNTIME-CHECKED premise: the evaluator
    checks it on every new cache entry of that head (and falls back otherwise).  Listed in the record
    (`entry_checks`).

The record (`--out`) is the per-class mask an evaluator consumes: needed cells, live lanes, zero lanes,
the class token set, the unembedding candidates.  `--verify MASK` re-checks a given mask independently
(every read of a computed cell or a sink is a stored lane or a proven-zero lane; every skipped cell is
not evaluated, provably zero, or writes no lane that a computed cell or a sink reads); the negative
control (`--negative`) removes one needed lane from one class's mask and must be REFUTED.

    python check_roles.py --kind fp32 [--out rec.json] [--negative]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from c4_min.minparam_frames import codec as C  # noqa: E402
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.proofs import check_moe as CM  # noqa: E402

FPS = {"fp32": "8b5d4fe1", "fp64": "cc937c27", "mixed-plan": "1b63ba67"}
TYPES = ["PC", "AX", "SP", "BP", "STK", "MEM", "END", "MIN", "BOS"]
FRAME_ROLES = [(r, d) for r in C.REGS for d in range(5)] + [("MEM", d) for d in range(9)] + [("END", 0)]


def build(kind):
    from c4_min.minparam_frames.doom_run import build_net
    from c4_min.minparam_frames import mixed as MX
    spec, _ = build_net("mixed" if kind == "mixed-plan" else kind)
    fp = spec.fingerprint()[:8]
    assert fp == FPS[kind], (kind, fp)
    plan = MX.cell_plan(spec) if kind == "mixed-plan" else None
    return spec, plan


def reads(c):
    if isinstance(c, Head):
        return [l for d in c.q for l, _ in d[0]] + [l for d in c.k for l, _ in d[0]] + [l for d in c.v for l, _ in d]
    return [l for l, _ in c.w] + [l for l, _ in c.gw] + [l for kw, _ in c.keys for l, _ in kw]


def q_reads(h):
    return [l for d in h.q for l, _ in d[0]]


def kv_reads(h):
    return [l for d in h.k for l, _ in d[0]] + [l for d in h.v for l, _ in d]


def writes(c):
    if isinstance(c, Head):
        return [l for od in c.o for l, _ in od]
    return [l for l, _ in c.out]


def role_lanes(spec):
    return sorted(l for l in spec.lanes if l.startswith("ROLE_"))


def token_sets(spec):
    """class -> token ids: (t, 0): tokens whose embedding sets the type lane TY_t (and no other type lane);
    (t, d > 0): tokens whose embedding writes no lane other than X (bytes, and the all-zero rows)."""
    emb = {t: dict(spec.embed.get(t, [])) for t in range(spec.vocab)}
    out = {}
    for (t, d) in FRAME_ROLES:
        if d == 0:
            out[(t, d)] = sorted(k for k, e in emb.items()
                                 if e.get("TY_" + t) == 1.0 and not any(f"TY_{u}" in e for u in TYPES if u != t))
        else:
            out[(t, d)] = sorted(k for k, e in emb.items() if set(e) <= {"X"})
    return out


def _f(x):
    return float(x)


def pre_iv(rd, b, st, f32, dt):
    """sound interval of the affine read sum w*x + b in the cell's precision (check_finite.aff's rules)"""
    eps = float(np.finfo(np.float32 if f32 else dt).eps)
    ex = 2.0 ** (24 if (f32 or dt == np.float32) else 53)
    lo = hi = float(b)
    integ = float(b).is_integer()
    for l, w in rd:
        a, c, it = st[l]
        if f32 and not (it and max(abs(a), abs(c)) < 2.0 ** 24):
            r = (max(abs(a), abs(c)) + 1.0) * float(np.finfo(np.float32).eps)
            a, c = a - r, c + r
        if w >= 0:
            lo += w * a; hi += w * c
        else:
            lo += w * c; hi += w * a
        integ = integ and it and float(w).is_integer()
    if not (integ and max(abs(lo), abs(hi)) < ex):
        r = (max(abs(lo), abs(hi)) + 1.0) * 64 * eps
        lo, hi = lo - r, hi + r
    return lo, hi, integ


def is_zero_iv(iv):
    return iv[0] == 0.0 and iv[1] == 0.0


def cell_zero(c, st, f32, dt):
    """the cell's output is exactly +-0 on every row with lane values inside st (None: not provable)"""
    if isinstance(c, Head):
        return False
    if c.kind == "relu":
        return pre_iv(c.w, c.b, st, f32, dt)[1] <= 0.0
    if c.kind == "lin":
        lo, hi, it = pre_iv(c.w, c.b, st, f32, dt)
        return lo == 0.0 and hi == 0.0 and it
    if c.kind == "round":
        lo, hi, _ = pre_iv(c.w, c.b, st, f32, dt)
        return -0.5 < lo and hi < 0.5
    if c.kind == "swiglu":
        g = pre_iv(c.gw, c.gb, st, f32, dt)
        u = pre_iv(c.w, c.b, st, f32, dt)
        return (g[0] == 0.0 and g[1] == 0.0 and g[2]) or (u[0] == 0.0 and u[1] == 0.0 and u[2])
    return False


def head_bounds(spec, plan, skip, fails):
    """general (all rows, skip-aware) bound of every non-step head's V reads at its sublayer; the emission
    head's next-frame values get the runtime-checked premise instead"""
    snap = []
    CM.check_finite(spec, fails, plan=plan, skip=skip, snap=snap)
    dt = spec.dtype
    out, checks = {}, []
    for s, L in enumerate(spec.sub):
        for c in L:
            if not isinstance(c, Head):
                continue
            for j, vd in enumerate(c.v):
                lo, hi, it = pre_iv(vd, 0.0, snap[s], False, dt)
                names = [l for l, _ in vd]
                bd = None
                if not c.step and c.role == "emit" and len(names) == 1 and vd[0][1] == 1.0:
                    if names[0].startswith("NB_"):
                        bd = (0.0, 255.0, True)          # the next frame's byte values
                    elif names[0] in ("STORE", "HALT_NEXT", "PRT", "REQ"):
                        bd = (0.0, 1.0, True)            # the next frame's flags
                if bd is None:
                    out[(c.name, j)] = (lo, hi, it)       # the all-row bound (sound for any support row)
                    continue
                out[(c.name, j)] = bd
                checks.append(dict(head=c.name, sublayer=s, vdim=j, lane=names[0], lo=bd[0], hi=bd[1],
                                   integral=bd[2], general=[lo, hi, it]))
    return out, checks, snap


def analyse_class(spec, plan, k, toks, hb, fails):
    """forward state of class k, its zero cells / zero lanes, and the backward closure"""
    dt = spec.dtype
    rl = role_lanes(spec)
    rname = f"ROLE_{k[0]}_{k[1]}"
    step_class = rname == spec.step_lane
    W = {}
    for s, L in enumerate(spec.sub):
        for c in L:
            for l in writes(c):
                W.setdefault(l, []).append(s)
    last_role = max(s for l in rl for s in W[l])
    assert all(s <= last_role for l in rl for s in W[l])
    pins = {l: ((1.0 if l == rname else 0.0), (1.0 if l == rname else 0.0), True, last_role) for l in rl}

    def drop(c):
        return (not step_class) and getattr(c, "step", False)

    def hout(c, j):
        return hb[(c.name, j)]
    snap = []
    f = []
    CM.check_finite(spec, f, plan=plan, lemmas=pins, tokens=set(toks), drop=drop, heads_out=hout, snap=snap)
    if f:
        fails.append(f"class {k}: {f[:2]}")
    # zero lanes: [0, 0] at every point
    zl = {l for l in spec.lanes if all(is_zero_iv(st[l]) for st in snap)}
    # per cell: dropped / zero
    is32 = lambda c: plan is not None and not isinstance(c, Head) and plan.get(c.name) == "fp32"
    status = {}
    for s, L in enumerate(spec.sub):
        for c in L:
            if drop(c):
                status[c.name] = "dropped"
            elif isinstance(c, Head):
                status[c.name] = "eval"
            elif cell_zero(c, snap[s], is32(c), dt):
                status[c.name] = "zero"
            else:
                status[c.name] = "eval"
    # unembedding restriction
    fin = snap[-1]
    logit = {}
    for t in spec.out_ids:
        rd, b = spec.unembed[t]
        logit[t] = pre_iv(rd, b, fin, False, dt)
    best_lo = max(v[0] for v in logit.values())
    cand = [t for t in spec.out_ids if logit[t][1] >= best_lo]
    sinks = set(rl)
    for t in cand:
        sinks.update(l for l, _ in spec.unembed[t][0])
    support = []
    for s, L in enumerate(spec.sub):
        for c in L:
            if isinstance(c, Head):
                fl = [l for l, _ in c.k[c.flag_dim][0]]
                fiv = pre_iv(c.k[c.flag_dim][0], c.k[c.flag_dim][1], snap[s], False, dt)
                if not (fiv[0] == 0.0 and fiv[1] == 0.0):
                    support.append(c.name)
                    sinks.update(kv_reads(c))
    live = {l for l in sinks if l not in zl}
    cells = [(s, c) for s, L in enumerate(spec.sub) for c in L]
    needed = set()
    changed = True
    while changed:
        changed = False
        for s, c in reversed(cells):
            if c.name in needed or status[c.name] != "eval":
                continue
            if any(l in live for l in writes(c)):
                needed.add(c.name)
                rs = q_reads(c) if isinstance(c, Head) else reads(c)
                new = {l for l in rs if l not in zl} - live
                if new:
                    live |= new
                    changed = True
    nonzero_lanes = sorted(set(spec.lanes) - zl)
    stats = dict(cells_total=len(cells), dropped=sum(v == "dropped" for v in status.values()),
                 zero=sum(v == "zero" for v in status.values()),
                 evaluated_nonzero=sum(v == "eval" for v in status.values()), needed=len(needed),
                 needed_heads=sum(1 for s, c in cells if c.name in needed and isinstance(c, Head)),
                 needed_units=sum(1 for s, c in cells if c.name in needed and not isinstance(c, Head)),
                 lanes_nonzero=len(nonzero_lanes), lanes_live=len(live), support_heads=len(support),
                 unembed_candidates=len(cand))
    ul = sorted({l for t in spec.out_ids for l, _ in spec.unembed[t][0]})
    return dict(cls=f"{k[0]}_{k[1]}", role_lane=rname, step=step_class, tokens=toks, stats=stats,
                uiv={l: list(fin[l]) for l in ul},
                needed=sorted(needed), live=sorted(live), zero_lanes=sorted(zl), support=support,
                unembed_candidates=[int(t) for t in cand],
                status={n: v for n, v in status.items() if v != "eval"})


def verify(spec, rec):
    """independent check of a per-class mask: returns a list of violations"""
    bad = []
    cells = {c.name: (s, c) for s, L in enumerate(spec.sub) for c in L}
    for m in rec["classes"]:
        stored = set(m["live"])
        zl = set(m["zero_lanes"])
        need = set(m["needed"])
        st = m["status"]
        # every read of a computed cell is stored or proven zero
        for n in need:
            s, c = cells[n]
            rs = q_reads(c) if isinstance(c, Head) else reads(c)
            for l in rs:
                if l not in stored and l not in zl:
                    bad.append(f"{m['cls']}: needed cell {n} reads {l}, neither stored nor zero")
        # sinks
        sinks = set(role_lanes(spec))
        for t in m["unembed_candidates"]:
            sinks.update(l for l, _ in spec.unembed[t][0])
        for n in m["support"]:
            sinks.update(kv_reads(cells[n][1]))
        for l in sinks:
            if l not in stored and l not in zl:
                bad.append(f"{m['cls']}: sink lane {l} neither stored nor zero")
        # every skipped cell is dropped / zero / writes nothing stored
        for n, (s, c) in cells.items():
            if n in need:
                continue
            if st.get(n) in ("dropped", "zero"):
                continue
            if any(l in stored for l in writes(c)):
                bad.append(f"{m['cls']}: skipped cell {n} writes stored lane(s) {[l for l in writes(c) if l in stored][:3]}")
    return bad


def adversarial(spec, classes, n, fails, seed=6):
    """sampled TEST of the unembedding restriction (the proof is the interval argument in analyse_class)"""
    dt = spec.dtype
    rng = np.random.default_rng(seed)
    lanes = sorted({l for t in spec.out_ids for l, _ in spec.unembed[t][0]})
    li = {l: i for i, l in enumerate(lanes)}
    U = np.zeros((len(spec.out_ids), len(lanes)), dt)
    ub = np.zeros(len(spec.out_ids), dt)
    for j, t in enumerate(spec.out_ids):
        rd, b = spec.unembed[t]
        for l, w in rd:
            U[j, li[l]] += w
        ub[j] = b
    out = {}
    tot = dict(rows=0, bad=0)
    for c in classes:
        X = np.zeros((n, len(lanes)), dt)
        zero = set(c["zero_lanes"])
        for l in lanes:
            if l == c["role_lane"]:
                X[:, li[l]] = 1
                continue
            if l in zero:
                continue
            lo, hi, it = c["uiv"][l]
            cand = [lo, hi] + ([float(np.floor((lo + hi) / 2))] if it else [(lo + hi) / 2])
            v = rng.uniform(lo, hi, n)
            if it:
                v = np.floor(v)
            k = min(len(cand), n)
            v[:k] = cand[:k]
            X[:, li[l]] = np.clip(v, lo, hi).astype(dt)
        lg = X @ U.T + ub
        full = np.argmax(lg, axis=1)
        cj = [j for j, t in enumerate(spec.out_ids) if t in set(c["unembed_candidates"])]
        restr = np.asarray(cj)[np.argmax(lg[:, cj], axis=1)]
        bad = int(np.sum(full != restr))
        out[c["cls"]] = dict(rows=n, bad=bad)
        tot["rows"] += n
        tot["bad"] += bad
        if bad:
            fails.append(f"adversarial {c['cls']}: {bad} rows whose full argmax differs from the restricted one")
    return dict(per_class=out, totals=tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=sorted(FPS), required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--adversarial", type=int, default=0,
                    help="TEST: per class N residual rows inside the class's proven final intervals (end points, "
                         "integers, random values) -- the full argmax is a candidate and equals the restricted one")
    a = ap.parse_args()
    t0 = time.time()
    spec, plan = build(a.kind)
    from c4_min.minparam_frames.proofs import check_premise_h as PH
    skip, _ = PH.skip_fn(spec)
    fails = []
    hb, checks, gsnap = head_bounds(spec, plan, skip, fails)
    ts = token_sets(spec)
    classes = []
    for k in FRAME_ROLES:
        r = analyse_class(spec, plan, k, ts[k], hb, fails)
        classes.append(r)
        print(r["cls"], json.dumps(r["stats"]), flush=True)
    rec = dict(kind=a.kind, fingerprint=spec.fingerprint()[:16], lanes=len(spec.lanes), sublayers=len(spec.sub),
               entry_checks=checks, classes=classes)
    bad = verify(spec, rec)
    rec["verify"] = bad[:20]
    if bad:
        fails.append(f"verify: {bad[:3]}")
    neg = {}
    if a.negative:
        # N1: one needed lane removed from one class's stored set -> the verifier must refute the mask
        m2 = copy.deepcopy(rec)
        tgt = next(m for m in m2["classes"] if m["needed"])
        lane = next(l for l in tgt["live"] if l != "X" and not l.startswith("ROLE_")) if len(tgt["live"]) > 1 \
            else tgt["live"][0]
        tgt["live"].remove(lane)
        b2 = verify(spec, m2)
        neg[f"N1 lane {lane} removed from class {tgt['cls']}: refuted"] = bool(b2)
        # N2: a needed cell dropped from a class's computed set -> refuted
        m3 = copy.deepcopy(rec)
        tgt = next(m for m in m3["classes"] if m["needed"])
        cell = tgt["needed"][-1]
        tgt["needed"].remove(cell)
        b3 = verify(spec, m3)
        neg[f"N2 cell {cell} removed from class {tgt['cls']}: refuted"] = bool(b3)
        rec["negative"] = neg
        print("negative controls", neg, flush=True)
        if not all(neg.values()):
            fails.append(f"negative controls: {neg}")
    if a.adversarial:
        rec["adversarial"] = adversarial(spec, classes, a.adversarial, fails)
        print("adversarial", json.dumps(rec["adversarial"]["totals"]), flush=True)
    rec["fails"] = fails
    rec["wall_s"] = round(time.time() - t0, 1)
    tot = dict(needed=sum(m["stats"]["needed"] for m in classes), live=sum(m["stats"]["lanes_live"] for m in classes))
    rec["summary"] = tot
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1, default=str))
    if fails:
        print("PROOF_RESULT: " + ("REFUTED " if any("verify" in f for f in fails) else "INCONCLUSIVE ") + str(fails[:3]))
        return 1
    nonstep = [m for m in classes if not m["step"]]
    print(f"PROOF_RESULT: PROVEN role classes on {a.kind} {spec.fingerprint()[:8]}: 35 frame classes; non-step classes "
          f"need {min(m['stats']['needed'] for m in nonstep)}-{max(m['stats']['needed'] for m in nonstep)} of "
          f"{classes[0]['stats']['cells_total']} cells and store {min(m['stats']['lanes_live'] for m in nonstep)}-"
          f"{max(m['stats']['lanes_live'] for m in nonstep)} of {len(spec.lanes)} lanes; unembedding candidates "
          f"{min(m['stats']['unembed_candidates'] for m in classes)}-{max(m['stats']['unembed_candidates'] for m in classes)}"
          f" of {len(spec.out_ids)}; {len(checks)} runtime-checked entry premises; mask verified"
          + ("; negative controls: " + ", ".join(k for k, v in neg.items() if v) if neg else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
