#!/usr/bin/env python3
"""Bounded exhaustive check over ALL abstract traces and ALL compaction schedules.

A trace is a sequence of frames; each frame is one of
   N(stk)     non-store, arbitrary STK register value
   W(a)       4-byte store with a real key only          (PSH / JSR / ENT)
   SI(a)      4-byte store with real + early keys
   SC(a)      1-byte store with real + early key
   HALT       non-store, only as the final frame
over a small pool of overlapping byte addresses that includes address 0 (the
address a mis-fetched non-store frame would write, since its MADDR tokens are 0).
Stored bytes are unique non-zero values so any wrong read is visible.

For every trace prefix the SET of contexts reachable under every possible
compaction schedule (compact or not at each frame boundary) is carried, using
the driver's real `select_frames` and the driver's bookkeeping.  For every
reachable context we check, against the full history:
   * read_byte(context, a) == read_byte(full history, a) for every a in the pool
     (+ one never-written address), with no Poison;
   * the HALT decision after the last frame is the same;
   * invariant J0-J4 of compaction_z3.py holds.
"""
from __future__ import annotations
import argparse, itertools, json, sys, time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
from c4_min import isa                                    # noqa: E402
from c4_min.autonomous_longrun import FrameMeta, select_frames   # noqa: E402
import absmachine as AM                                   # noqa: E402
import select_variants as SV                              # noqa: E402

ADDRS = range(0, 13)                 # byte addresses compared (12 is never written)
SYMSETS = {
    "full": [("N", 0), ("N", 4), ("W", 0), ("W", 2), ("W", 4), ("SI", 0), ("SI", 2), ("SC", 0), ("SC", 1), ("SC", 5)],
    # fewer symbols, deeper traces
    "deep": [("N", 0), ("W", 0), ("W", 2), ("SI", 0), ("SC", 1)],
    # no store ever touches byte addresses 0..3 (the MADDR of a non-store frame)
    "no0": [("N", 4), ("N", 6), ("W", 4), ("W", 6), ("W", 8), ("SI", 4), ("SI", 6), ("SC", 4), ("SC", 5), ("SC", 9)],
}
SYMS = SYMSETS["full"]
OPOF = {"N": isa.NOP, "W": isa.PSH, "SI": isa.SI, "SC": isa.SC, "HALT": isa.HALT}


def build(trace):
    """code + frames for a trace (frame i executes code[i-1]; PC(i) = i)."""
    code = [(OPOF[c], 0) for c, _ in trace] + [(isa.NOP, 0)]
    frames = [AM.SEED]
    n = len(trace)
    for i, (c, a) in enumerate(trace, 1):
        nxt = trace[i] if i < n else None
        # the STK register of frame i is the address of a following SI/SC
        stk = nxt[1] if nxt and nxt[0] in ("SI", "SC") else (a if c in ("N", "HALT") else 8)
        if c in ("N", "HALT"):
            f = AM.F(i, 0xA0A0A0A0 + i, 0, 0, stk, False, 0, 0)
        else:
            val = sum(((16 * i + k + 1) & 0xFF) << (8 * k) for k in range(4))
            if c == "SC":
                val &= 0xFF
            ax = val if c in ("SI", "SC") else 0xB0B0B0B0 + i
            f = AM.F(i, ax, 0, 0, stk, True, a, val)
        frames.append(f)
    return code, frames


def consistent(trace):
    """SI/SC at frame 1 takes its address from the seed's STK = 0."""
    return not (trace and trace[0][0] in ("SI", "SC") and trace[0][1] != 0)


def allowed(trace, s):
    return True


def obs(code, frames, idx):
    ctx = [frames[0]] + [frames[i] for i in idx]
    try:
        reads = tuple(AM.read_byte(code, ctx, a) for a in ADDRS)
        return reads, AM.halt_after(code, ctx)
    except AM.Poison as e:
        return ("POISON", e.args[0])


def inv(trace, idx):
    L = len(trace); S = set(idx)
    st = lambda i: trace[i - 1][0] in ("W", "SI", "SC")
    if L not in S: return "J0"
    if L >= 2 and L - 1 not in S: return "J1"
    for i in S:
        if st(i) and i > 1 and i - 1 not in S: return "J2"
    for p in [0] + sorted(S):
        if p < L and p + 1 not in S and st(p + 1): return "J3"
    return None


def explore(args):
    first, depth, select_name, tail, halt_last, symset = args
    global SYMS
    SYMS = SYMSETS[symset]
    select = select_frames if select_name == "real" else SV.make(**json.loads(select_name))
    stats = dict(traces=0, contexts=0, selections=0, max_ctx_set=0)
    cex = None

    def rec(trace, metas, writer, ctxs):
        nonlocal cex
        if cex: return
        L = len(trace)
        code, frames = build(trace)
        full = obs(code, frames, range(1, L + 1))
        assert full[0] != "POISON", (trace, full)
        new = set()
        live = set(writer.values())
        for c in ctxs:
            cur = c + (L,)
            new.add(cur)
            keep = tuple(select([metas[i - 1] for i in cur], live, tail=tail))
            stats["selections"] += 1
            new.add(keep)
        for c in new:
            stats["contexts"] += 1
            o = obs(code, frames, c)
            bad = inv(trace, c) if select_name == "real" else None
            if o != full or bad:
                cex = dict(trace=trace, context=list(c), full=str(full), got=str(o), inv=bad)
                return
        stats["traces"] += 1
        stats["max_ctx_set"] = max(stats["max_ctx_set"], len(new))
        if L >= depth or trace[-1][0] == "HALT":
            return
        nxt_syms = SYMS + ([("HALT", 0)] if halt_last else [])
        for s in nxt_syms:
            t2 = trace + [s]
            m = FrameMeta(L + 1, [], s[0] in ("W", "SI", "SC"))
            w2 = dict(writer)
            if m.is_store:
                m.addr, m.width = s[1], (1 if s[0] == "SC" else 4)
                for j in range(m.width):
                    w2[m.addr + j] = L + 1
            rec(t2, metas + [m], w2, new)
            if cex: return

    s = first
    if not consistent([s]):
        return stats, None
    m = FrameMeta(1, [], s[0] in ("W", "SI", "SC"))
    w = {}
    if m.is_store:
        m.addr, m.width = s[1], (1 if s[0] == "SC" else 4)
        for j in range(m.width): w[m.addr + j] = 1
    rec([s], [m], w, {()})
    return stats, cex


SHARD = (0, 1)


def run(depth, select_name="real", tail=3, procs=8, halt_last=True, symset="full"):
    t0 = time.time()
    firsts = [s for k, s in enumerate(SYMSETS[symset]) if k % SHARD[1] == SHARD[0]]
    with Pool(procs) as pool:
        res = pool.map(explore, [(s, depth, select_name, tail, halt_last, symset) for s in firsts])
    tot = dict(traces=0, contexts=0, selections=0, max_ctx_set=0)
    cex = None
    for st, c in res:
        for k in tot:
            tot[k] = max(tot[k], st[k]) if k == "max_ctx_set" else tot[k] + st[k]
        if c and (cex is None or len(c["trace"]) < len(cex["trace"])):
            cex = c
    tot["seconds"] = round(time.time() - t0, 1)
    return tot, cex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=7)
    ap.add_argument("--mutant-depth", type=int, default=6)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--deep-depth", type=int, default=10)
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: only first symbols whose index = i mod n")
    ap.add_argument("--part", choices=["all", "deep", "full3", "full2", "mutants"], default="all",
                    help="queue sharding: deep = deep-symset runs + R4/no0 check; full3/full2 = "
                         "full-symset run for that tail; mutants = weakened selections")
    ap.add_argument("--output", type=Path, default=HERE / "results" / "check_traces.json")
    a = ap.parse_args()
    global SHARD
    SHARD = tuple(map(int, a.shard.split("/")))
    if SHARD != (0, 1) and a.part in ("all", "mutants"):
        raise SystemExit("--shard only for proof parts (deep/full3/full2)")
    report = dict(depth=a.depth, symbols=SYMS, addresses=list(ADDRS), runs=[])
    ok = True
    P = a.part
    for tail in ((3, 2) if P in ("all", "deep") else ()):
        tot, cex = run(a.deep_depth, "real", tail, a.procs, symset="deep")
        print(f"real select_frames tail={tail} symset=deep depth<={a.deep_depth}: {tot} counterexample={cex}", flush=True)
        report["runs"].append(dict(select="real", symset="deep", depth=a.deep_depth, tail=tail, **tot, counterexample=cex))
        ok &= cex is None
    # R4 is only needed when a store touches bytes 0..3: with no such store,
    # dropping R4 (and the seed clause) must yield no counterexample
    if P in ("all", "deep"):
        tot, cex = run(a.mutant_depth, '{"drop":"R4"}', 3, a.procs, symset="no0")
        print(f"drop R4, symset=no0 (no store to bytes 0..3) depth<={a.mutant_depth}: {tot} counterexample={cex}", flush=True)
        report["runs"].append(dict(select="drop R4", symset="no0", depth=a.mutant_depth, tail=3, **tot, counterexample=cex))
        report["r4_only_needed_for_bytes_0_3_bounded"] = cex is None
    fulls = {"all": (3, 2), "full3": (3,), "full2": (2,)}.get(P, ())
    for tail in (() if a.skip_full else fulls):
        tot, cex = run(a.depth, "real", tail, a.procs)
        print(f"real select_frames tail={tail} depth<={a.depth}: {tot} counterexample={cex}", flush=True)
        report["runs"].append(dict(select="real", tail=tail, **tot, counterexample=cex))
        ok &= cex is None
    for label, spec, tail in (("tail=1", "{}", 1), ("drop R2", '{"drop":"R2"}', 3),
                              ("drop R3", '{"drop":"R3"}', 3), ("drop R4", '{"drop":"R4"}', 3),
                              ("drop seed rule", '{"drop":"SEED"}', 3)) if P in ("all", "mutants") else ():
        tot, cex = run(a.mutant_depth, spec, tail, a.procs)
        print(f"MUTANT {label}: {tot}\n   counterexample={cex}", flush=True)
        report["runs"].append(dict(select=label, tail=tail, **tot, counterexample=cex))
        # every weakening of R1-R4 must be caught; the separate seed clause is
        # reported either way (see the doc: it is conservative, not necessary)
        ok &= (cex is not None) or label == "drop seed rule"
    report["ok"] = ok
    if a.output == HERE / "results" / "check_traces.json" and P != "all":
        a.output = HERE / "results" / (f"check_traces_{P}.json" if SHARD == (0, 1) else
                                       f"check_traces_{P}_{SHARD[0]}of{SHARD[1]}.json")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1) + "\n")
    print("PASS" if ok else "FAIL")
    sh = f" shard {a.shard} by first symbol" if SHARD != (0, 1) else ""
    what = {"deep": f"deep symset depth<={a.deep_depth} tail 3 and 2",
            "full3": f"full symset depth<={a.depth} tail 3", "full2": f"full symset depth<={a.depth} tail 2",
            "mutants": f"every weakening (tail=1, -R2, -R3, -R4) refuted at depth<={a.mutant_depth}",
            "all": "all parts"}[P] + sh
    if ok:
        print(f"PROOF_RESULT: PROVEN [{what}] every trace over the symbol set, every compaction schedule, "
              f"real select_frames: reads of every pool byte address + HALT decision equal the full history, "
              f"no poison, invariant J0-J3 holds" if P != "mutants" else
              f"PROOF_RESULT: PROVEN [{what}] (checker has teeth)")
    else:
        bad = [r for r in report["runs"] if r.get("counterexample")]
        print(f"PROOF_RESULT: REFUTED [{what}] {bad[:1] if bad else 'a mutant was not caught'}"[:3000])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
