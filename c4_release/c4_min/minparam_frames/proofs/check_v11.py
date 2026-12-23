"""Evaluator v11's static claims (gen11.Plan11), re-verified independently on the REAL built weights.
*[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.23.

v11 evaluates a chunk with one thread per VM step: the step row s and the 34 byte rows after it (locals L = 0..34), in
three kernels (P: fronts, checks, BYTEF / memory entries; M: the step row up to the emission head, every byte row's
prediction; T: the step row's tail).  Its exactness rests on these claims, each checked here from the spec and the
round-6/8 class records (check_roles.analyse_class, check_steps / gpu_frames10.step_classes10):

  S1 SUPPORT: for every structural head h (a constant-query flag head) and every frame-layout class c, h's support flag
     is provably exactly 1 on every row of c if c lists h as a support head, and provably exactly 0 otherwise (the flag
     row read on c: the class's role lane = 1, any other role lane = 0 and proven-zero lanes = 0 under the run-time
     class check, embedding lanes constant over c's token set with no needed writer before h).
  S2 WINNERS: with the layout repeating every 35 rows, the latest and second-latest support rows of h at or before
     local L are the plan's (brute force over three frames, independent of the plan's scan).
  S3 COMMIT: every structural head with chunk entries keeps exactly its last support row after v2's eviction (D):
     dominance_gap(h) <= the smallest distance between consecutive support rows of h (cyclic, 35-periodic).
  S4 TOKEN RECOMPUTATION: a winner V that a kernel recomputes from the winner row's token (the step row's previous-
     frame gathers) reads only embedding / position lanes with no needed writer before the head on the winner's class.
  S5 READS / WRITERS (per kernel, row type, class; check_v10's R / W rule on v11's evaluated sets):
     (R) every lane read with a non-zero weight by an evaluated cell, a content head's q map, an evaluated K / V map,
         the unembedding candidates or the checks is held: live or proven zero on the class (END after F: C-live), a
         front lane in P (every front cell evaluated), an OPC lane, or a literal (role / zero lanes in M / T: the P
         check);
     (W) every writer of such a lane is evaluated in the same kernel, or provably +-0 on the class (check_roles status
         zero / dropped; END after F: Z_C), or -- for T -- evaluated in M and carried;
     (C) a K / V captured later than its head's sublayer has no evaluated writer in between.
Negative controls (--negative), each must be refuted: N1 a cell removed from an M byte row (W), N2 a cell removed from
an M step class (W), N3 a memory head pruned on the LI class (W), N4 a support flag claimed on a non-support class
(S1), N5 a shifted winner (S2), N6 a token-recomputation claim for the emission head (S4), N7 a carried lane dropped (W).

    python check_v11.py --kind fp32 [--negative] [--out rec.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.proofs import check_roles as CR  # noqa: E402
from c4_min.minparam_frames.proofs import check_steps as CS  # noqa: E402


def flag_on_class(spec, c, h, li):
    """S1: h's flag on every row of class c (a number), or None if not provably constant"""
    rd, b = h.k[h.flag_dim]
    val = float(b)
    zero = set(c["zero_lanes"])
    needed = set(c["needed"])
    for lane, w in rd:
        if float(w) == 0.0:
            continue
        if lane == c["role_lane"]:
            val += float(w)
        elif lane.startswith("ROLE_") or lane in zero:
            continue
        else:
            for s in range(li):
                for x in spec.sub[s]:
                    if x.name in needed and lane in CR.writes(x):
                        return None
            vs = {sum(float(w2) for l2, w2 in spec.embed.get(int(t), []) if l2 == lane) for t in c["tokens"]}
            if len(vs) != 1:
                return None
            val += float(w) * vs.pop()
    return val


def run(spec, plan_obj, cl, cm, F, per, neg=None):
    """all checks; neg: a negative-control mutation (name, args) applied to the plan before checking"""
    from c4_min.minparam_frames.evict import dominance_gap
    import numpy as np
    P = copy.deepcopy(plan_obj) if neg else plan_obj
    bad = []
    lay = P.lay
    lcls = P.lcls
    heads = {x.name: (s, x) for s, L in enumerate(spec.sub) for x in L if isinstance(x, Head)}
    cells = {x.name: (s, x) for s, L in enumerate(spec.sub) for x in L}
    support = [set(c["support"]) for c in lcls]
    if neg and neg[0] == "N4":
        L, n = neg[1]
        support[L] = support[L] | {n}
    # ---- S1
    for n in P.sheads:
        li, h = heads[n]
        for L, c in enumerate(lcls):
            v = flag_on_class(spec, c, h, li)
            want = 1.0 if n in support[L] else 0.0
            if v != want:
                bad.append(f"S1 {n} on {c['role_lane']} (local {L}): flag {v}, layout says {want}")
    # ---- S2
    def brute(n, L):
        out = []
        for back in range(0, 105):
            p = L - back
            if n in support[p % 35]:
                out.append(p)
            if len(out) == 2:
                return out
        return out
    for n in P.sheads:
        for L in range(35):
            got = P.winners(n, L) if not (neg and neg[0] == "N5" and neg[1] == (n, L)) else [P.winners(n, L)[0] - 1,
                                                                                            P.winners(n, L)[1]]
            if got != brute(n, L):
                bad.append(f"S2 {n} at local {L}: plan {got}, brute force {brute(n, L)}")
    # ---- S3
    for n in P.sheads:
        locs = sorted(L for L in range(35) if n in support[L])
        if not locs:
            continue
        gaps = [(locs[(i + 1) % len(locs)] - locs[i]) % 35 or 35 for i in range(len(locs))]
        g = dominance_gap(heads[n][1], np.float64 if spec.dtype == np.float64 else np.float32)
        if g > min(gaps):
            bad.append(f"S3 {n}: dominance gap {g} > support spacing {min(gaps)}: more than one entry survives")
    # ---- S4: the step row's previous-frame winners (P and M recompute their V from the token)
    emb = set()
    for t, wr in spec.embed.items():
        for l, w in wr:
            emb.add(l)
    emb.add(spec.pos_lane)
    tok_claims = []
    for n in P.sheads:
        if P.heads[n][0] < P.Be and (n in P.P_step["inc"] or any(n in st["incM"] for st in P.MT_step.values())):
            Lw, _ = P.winners(n, 0)
            if Lw < 0:
                tok_claims.append((n, Lw))
    if neg and neg[0] == "N6":
        tok_claims.append((neg[1], -1))
    for n, Lw in tok_claims:
        li, h = heads[n]
        rds = {l for rd in h.v for l, w in rd if float(w) != 0.0}
        c = lcls[Lw % 35]
        if not rds <= emb:
            bad.append(f"S4 {n}: V reads non-embedding lanes {sorted(rds - emb)[:3]}")
            continue
        needed = set(c["needed"])
        for s in range(li):
            for x in spec.sub[s]:
                if x.name in needed and (set(CR.writes(x)) & rds):
                    bad.append(f"S4 {n}: {x.name} (sublayer {s}) writes a V lane on {c['role_lane']} before the head")
    # ---- S5
    role = set(CR.role_lanes(spec))
    opc = set(CS.opc_lanes(spec))
    fe = max(s for s, L in enumerate(spec.sub) for x in L for l in CR.writes(x) if l in role)
    front_lanes = {l for s in range(fe + 1) for x in spec.sub[s] if not getattr(x, "step", False) for l in CR.writes(x)}

    def reads_of(name, inc_head_q=True):
        s, x = cells[name]
        if isinstance(x, Head):
            if name in P.hslot:
                return []                       # structural: its value comes from the winner row
            return CR.q_reads(x)
        return CR.reads(x)

    def check(tag, c, inc, lo, hi, sinks, held_ok, zero_ok, carried=frozenset(), mcells=frozenset(), consts=frozenset(),
              captures=()):
        """R / W / C on one (kernel, row type, class)"""
        reads = {}
        for s in range(lo, hi):
            for x in spec.sub[s]:
                if x.name in inc:
                    for l in reads_of(x.name):
                        reads.setdefault(l, s)
        for l in sinks:
            reads.setdefault(l, hi)
        out = []
        for l, s in reads.items():
            if l in consts:
                continue
            if not held_ok(l, s):
                out.append(f"{tag}: lane {l} read at sublayer {s} is not held")
        for s in range(0, hi):
            for x in spec.sub[s]:
                ws = [l for l in CR.writes(x) if l in reads and l not in consts]
                if not ws:
                    continue
                if s >= lo:
                    if x.name in inc or zero_ok(x.name, s):
                        continue
                    out.append(f"{tag}: {x.name} (sublayer {s}) not evaluated, not provably 0, writes {ws[:3]}")
                else:
                    if zero_ok(x.name, s):
                        continue
                    if x.name in mcells and all(l in carried for l in ws):
                        continue
                    if x.name in mcells:
                        out.append(f"{tag}: {x.name} (sublayer {s}, previous kernel) writes {ws[:3]}, not carried")
                    elif not (x.name in mcells):
                        out.append(f"{tag}: {x.name} (sublayer {s}, before the kernel) writes {ws[:3]}, not evaluated")
        for (n, li, cap) in captures:          # C: a K / V captured at sublayer cap > li
            rds = set(P.kv_reads(n, "K4")) | set(P.kv_reads(n, "V4"))
            for s in range(li, cap):
                for x in spec.sub[s]:
                    if x.name in inc and (set(CR.writes(x)) & rds):
                        out.append(f"{tag}: {n} captured at {cap} but {x.name} (sublayer {s}) writes its K/V lanes")
        return out

    ez, el = set(P.end["zero_lanes"]), set(P.end["live"])
    status_end = P.end["status"]
    # P byte rows
    for L in range(1, 35):
        c = lcls[L]
        pr = P.P_rows[L]
        inc = set(pr["inc"])
        live, zero, st = set(c["live"]), set(c["zero_lanes"]), c["status"]
        sinks = set(role)
        caps = []
        for n in support[L]:
            if n in P.hslot:
                sinks |= P.kv_reads(n, "K4")
                if P.heads[n][0] <= 8:
                    sinks |= P.kv_reads(n, "V4")
                    caps.append((n, P.heads[n][0], pr["hi"]))
            elif n == P.memown:
                sinks |= P.kv_reads(n, "K4") | P.kv_reads(n, "V4")
        if P.front_mode == "full":
            for x in (x for s in range(fe + 1) for x in spec.sub[s] if not getattr(x, "step", False)):
                if x.name not in inc:
                    bad.append(f"P local {L}: front cell {x.name} not evaluated (the class check needs every front cell)")
            bad += check(f"P local {L} {c['role_lane']}", c, inc, 0, pr["hi"], sinks,
                         lambda l, s, live=live, zero=zero: l in live or l in zero or l in front_lanes,
                         lambda n, s, st=st: st.get(n) in ("zero", "dropped"), captures=caps)
        else:
            # reduced role check (check_front11.py): the marker lookup + P - PM; role / zero lanes literals
            if P.marker not in inc:
                bad.append(f"P local {L}: the marker head is not evaluated (the reduced role check reads PM, LT)")
            t_ = c["role_lane"].split("_")[1]
            bad += check(f"P local {L} {c['role_lane']}", c, inc, 0, pr["hi"], (sinks - role) | {"P", "PM", "LT_" + t_},
                         lambda l, s, live=live, zero=zero: l in live or l in zero,
                         lambda n, s, st=st: st.get(n) in ("zero", "dropped"), captures=caps, consts=role | zero)
    # P step row
    ps = set(P.P_step["inc"])
    sinks = set(opc) | set(role) | P.kv_reads(P.bytef, "V4")
    for n in P.end["support"]:
        sinks |= P.kv_reads(n, "K4")
    if P.front_mode == "full":
        bad += check("P step", P.end, ps, 0, P.F + 1, sinks,
                     lambda l, s: l in el or l in ez or l in opc or l in front_lanes,
                     lambda n, s: status_end.get(n) in ("zero", "dropped"))
    else:
        if P.marker not in ps:
            bad.append("P step: the marker head is not evaluated")
        bad += check("P step", P.end, ps, 0, P.F + 1, (sinks - role) | {"P", "PM", "LT_END"},
                     lambda l, s: l in el or l in ez or l in opc,
                     lambda n, s: status_end.get(n) in ("zero", "dropped"), consts=role | ez)
    # M byte rows
    for L in range(1, 35):
        c = lcls[L]
        mr = P.M_rows[L]
        inc = set(mr["inc"])
        if neg and neg[0] == "N1" and neg[1][0] == L:
            inc.discard(neg[1][1])
        live, zero, st = set(c["live"]), set(c["zero_lanes"]), c["status"]
        consts = set(role) | zero
        sinks = set(P.unemb_reads[c["role_lane"]])
        if P.halt in support[L]:
            sinks |= P.kv_reads(P.halt, "V4")
        bad += check(f"M local {L} {c['role_lane']}", c, inc, 0, P.nsub, sinks,
                     lambda l, s, live=live, zero=zero: l in live or l in zero,
                     lambda n, s, st=st: st.get(n) in ("zero", "dropped"), consts=consts)
    # M / T step rows per opcode class
    allc = list(cm) + [None]
    for oc in allc:
        oid = 255 if oc is None else oc["id"]
        nm = "GENERIC" if oc is None else oc["name"]
        stp = P.MT_step[oid]
        Z = set() if oc is None else set.intersection(*[set(per[o]["zero"]) for o in oc["ops"]])
        clive = None if oc is None else set(oc["live"])
        consts = set(role) | ez
        incM = set(stp["incM"])
        incT = set(stp["incT"])
        carry = set(stp["carry"])
        if neg and neg[0] == "N2" and neg[1][0] == nm:
            incM.discard(neg[1][1])
        if neg and neg[0] == "N3" and neg[1][0] == nm:
            incM.discard(neg[1][1])
        if neg and neg[0] == "N7" and neg[1][0] == nm:
            carry.discard(neg[1][1])

        def held_ok(l, s, clive=clive):
            if l in opc:
                return True
            if not (l in el or l in ez):
                return False
            return s <= P.F or clive is None or l in clive or l in ez

        def zero_ok(n, s, Z=Z):
            if status_end.get(n) in ("zero", "dropped"):
                return True
            x = cells[n][1]
            return (not isinstance(x, Head)) and x.step and s > P.F and n in Z

        sinksM = set(carry) | P.kv_reads(P.emis, "V4")
        bad += check(f"M step {nm}", P.end, incM, 0, P.Be, sinksM, held_ok, zero_ok, consts=consts)
        bad += check(f"T step {nm}", P.end, incT, P.Be, P.nsub, set(P.unemb_reads[spec.step_lane]), held_ok, zero_ok,
                     carried=carry, mcells=incM, consts=consts)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=sorted(CR.FPS), default="fp32")
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    t0 = time.time()
    spec, plan = CR.build(a.kind)
    from c4_min.minparam_frames.gen11 import Plan11
    from c4_min.minparam_frames.gpu_frames8 import role_classes
    from c4_min.minparam_frames.gpu_frames10 import step_classes10
    from c4_min.minparam_frames.proofs import check_premise_h as PH
    cl, _ = role_classes(spec, plan)
    # fp64 / mixed (round 13): the opcode classes with no forced sublayer (gen11 emits sink cells and any pack size);
    # class_mask / verify_class ran inside step_classes10 with that same empty list
    cm, F, forced = step_classes10(spec, plan, noforce=(a.kind != "fp32"))
    assert not forced
    P = Plan11(spec_info=(spec, cl, cm, F, plan))
    fails = []
    hb, _, _ = CR.head_bounds(spec, plan, PH.skip_fn(spec)[0], fails)
    toks = CR.token_sets(spec)[("END", 0)]
    ol = CS.opc_lanes(spec)
    per = {o: CS.analyse_op(spec, plan, o, ol, F, toks, hb, fails)[0] for o in ol}
    bad = run(spec, P, cl, cm, F, per)
    rec = dict(kind=a.kind, fingerprint=spec.fingerprint()[:16], fetch_sublayer=F, emission_sublayer=P.Be,
               structural_heads=len(P.sheads), carry=P.ncarry,
               p_cells={L: len(P.P_rows[L]["inc"]) for L in range(1, 35)}, p_step_cells=len(P.P_step["inc"]),
               m_cells={L: len(P.M_rows[L]["inc"]) for L in range(1, 35)},
               step_cells={("GENERIC" if k == 255 else next(c["name"] for c in cm if c["id"] == k)):
                           dict(M=len(v["incM"]), T=len(v["incT"]), carry=len(v["carry"])) for k, v in P.MT_step.items()},
               bad=bad[:30], fails=fails[:5])
    neg = {}
    if a.negative:
        L1 = 2                                       # (PC, 1): its emission select cell
        sel = next(n for n in sorted(P.M_rows[L1]["inc"]) if n.startswith("emit_select"))
        li_cls = next(c for c in cm if c["name"] == "LI")
        stp = P.MT_step[li_cls["id"]]
        cellsd = {x.name: (s, x) for s, L in enumerate(spec.sub) for x in L}
        victim = next(n for n in sorted(stp["incM"]) if not isinstance(cellsd[n][1], Head) and cellsd[n][1].step
                      and cellsd[n][0] > F)
        mh = next(n for n in sorted(stp["incM"]) if n.startswith("memory"))
        car = stp["carry"][0] if stp["carry"] else None
        bytec = next(L for L in range(1, 35) if not P.lcls[L]["role_lane"].endswith("_0"))
        controls = [("N1", (L1, sel)), ("N2", ("LI", victim)), ("N3", ("LI", mh)), ("N4", (bytec, "marker#1")),
                    ("N5", ("marker#1", 3)), ("N6", P.emis)]
        if car:
            controls.append(("N7", ("LI", car)))
        for ctl in controls:
            b = run(spec, P, cl, cm, F, per, neg=ctl)
            neg[f"{ctl[0]} {ctl[1]}"] = bool(b)
            print("negative control", ctl, "refuted" if b else "NOT REFUTED", b[:1], flush=True)
        rec["negative"] = neg
    rec["wall_s"] = round(time.time() - t0, 1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1, default=str))
    ok = not bad and not fails and all(neg.values())
    print(json.dumps({k: rec[k] for k in ("structural_heads", "carry", "p_step_cells", "step_cells")}))
    print(("PROOF_RESULT: PROVEN" if ok else "PROOF_RESULT: REFUTED") +
          f" v11 static claims on {a.kind} {spec.fingerprint()[:8]} (role check: {P.front_mode}): S1 support flags ({len(P.sheads)} structural heads x 35 "
          f"layout classes), S2 winners, S3 single surviving entry, S4 token recomputation, S5 R/W/C for P (34 byte rows + "
          f"step), M (34 byte rows + {len(P.MT_step)} step classes), T ({len(P.MT_step)} classes, carries)"
          + ("; negative controls refuted: " + ", ".join(k for k, v in neg.items() if v) if neg else "")
          + (f"; {bad[:3]} {fails[:2]}" if not ok else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
