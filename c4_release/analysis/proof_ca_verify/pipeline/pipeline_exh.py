#!/usr/bin/env python3
"""Exhaustive draft-perturbation check of the REAL pipelined verifier code path
(pipelined_tier2.Packer + Verifier -> tier2_core.SegmentPack / verify_pack, real fp64
lanes = the shipped datapath) against the stock serial machine (B=1 step()).

Program: a 40-iteration loop with a global (compile_c of the fp64 package).  K=2, B=3
(SB=2 full segments + a 1-step tail per chunk), two chunks drafted from the honest
reference.  Every subset of the following 14 lies is tried (2^14 drafts):
  chunk 0: AX+1 in each of its 5 rows; AX+1 in checkpoint 1 / 2 registers; +1 on the
           stack cell STACK_TOP-4 in checkpoint 1 / 2 memory
  chunk 1: AX+1 in checkpoint 0 registers; +1 on the cell in checkpoint 0 memory;
           AX+1 in rows 0 / 1; the draft's chunk LABEL 1 -> 0
Lies combine, so "consistent" lies (a checkpoint and the row C2 compares it with, or a
chunk-0 tail and the chunk-1 start C0' compares it with) are included.
Gate for every draft: (i) every accepted row equals the serial row at its global step
(Theorem pipeline_sound of PipelineSound.lean, here on the code); (ii) accepted <= the
number of drafted steps; (iii) the honest draft is accepted in full (2*SB*K steps).
Domain: exactly these 16,384 drafts (finite; EXH on this family, not all drafts).
"""
import argparse
import copy
import itertools
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis", "specdecode"))
sys.path.insert(0, os.path.join(ROOT, "analysis", "proof_fastpath"))
sys.path.insert(0, os.path.join(ROOT, "analysis", "speculation_all"))
M = 0xFFFFFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N drafts only")
    a = ap.parse_args()
    si, sn = (int(x) for x in a.shard.split("/"))
    import torch
    torch.set_num_threads(2)
    sys.argv = [sys.argv[0], "--machine", "fp64"]
    import spec_adversarial as SA
    import pipelined_tier2 as P
    api = SA.api
    SRC = ("int g; int main() { int i; int s; g = 7; s = 0; i = 0; while (i < 40) "
           "{ s = s + g; i = i + 1; } return s; }")
    instrs, mem = api.compile_c(SRC)
    mem = dict(mem or {})
    code = [(int(i.op), int(i.imm)) for i in instrs]
    K, B = 2, 3
    SB = B - 1
    SBK = SB * K
    ch = []
    for raw in P.draft_chunks(code, mem, K, SB, 0, api.STACK_TOP):
        ch.append(raw)
        if len(ch) == 2:
            break
    assert len(ch) == 2 and not ch[1]["last"]
    gaddr = (api.STACK_TOP - 4) & M        # a stack cell (the lie adds/increments it)
    serial, _ = SA.stock_trace(instrs, mem, 2 * SBK + 2)
    V = P.Verifier("fp64", instrs, B, K, 64, "cpu", "eager")

    def regs_plus(cp):
        return (cp[0], (cp[1] + 1) & M, cp[2], cp[3], cp[4])

    def mem_plus(cp):
        m = dict(cp[4])
        m[gaddr] = (m.get(gaddr, 0) + 1) & M
        return (cp[0], cp[1], cp[2], cp[3], m)

    LIES = ([("c0_row", t) for t in range(SBK + 1)] + [("c0_cpreg", 1), ("c0_cpreg", 2),
            ("c0_cpmem", 1), ("c0_cpmem", 2), ("c1_cpreg", 0), ("c1_cpmem", 0),
            ("c1_row", 0), ("c1_row", 1), ("c1_label", 0)])
    nL = len(LIES)
    tot = bad = 0
    worst = None
    honest_ok = None
    t0 = time.time()
    for mask in range(1 << nL):
        if mask % sn != si:
            continue
        if a.limit and tot >= a.limit:
            break
        raws = [copy.deepcopy(ch[0]), copy.deepcopy(ch[1])]
        for b, (kind, x) in enumerate(LIES):
            if not (mask >> b) & 1:
                continue
            c = 0 if kind.startswith("c0") else 1
            r = raws[c]
            if kind.endswith("row"):
                r["states"] = r["states"].copy()
                r["states"][x, 1] = (r["states"][x, 1] + 1) & M
            elif kind.endswith("cpreg"):
                r["cps"] = list(r["cps"])
                r["cps"][x] = regs_plus(r["cps"][x])
            elif kind.endswith("cpmem"):
                r["cps"] = list(r["cps"])
                r["cps"][x] = mem_plus(r["cps"][x])
            elif kind.endswith("label"):
                r["c"] = 0
        Pk = P.Packer(code, K, SB, (0, api.STACK_TOP, dict(mem)))
        V.accepted, V.stopped, V.chunks, V.fails = 0, None, 0, {}
        claimed = []
        for r in raws:
            V.verify(Pk.pack(r))
            claimed.extend(tuple(int(v) for v in s) for s in r["states"][:SBK])
            if V.stopped is not None:
                break
        acc = V.accepted
        ok = acc <= len(claimed) and claimed[:acc] == serial[:acc]
        if mask == 0:
            honest_ok = acc == 2 * SBK and claimed[:acc] == serial[:acc]
            ok = ok and honest_ok
        tot += 1
        if not ok:
            bad += 1
            if worst is None:
                worst = dict(mask=mask, lies=[LIES[b] for b in range(nL) if (mask >> b) & 1],
                             accepted=acc, stopped=V.stopped)
    wall = time.time() - t0
    out = dict(shard=a.shard, drafts=tot, bad=bad, first_bad=worst, honest_ok=honest_ok,
               lies=LIES, wall_s=wall)
    json.dump(out, open(os.path.join(HERE, f"results_pipeline_exh_{si}of{sn}.json"), "w"),
              indent=1, default=str)
    expect = len([m for m in range(1 << nL) if m % sn == si])
    if bad:
        print(f"PROOF_RESULT: REFUTED {bad}/{tot} drafts accept a non-serial row; first {worst}")
        return 1
    if a.limit or tot != expect or (si == 0 and not honest_ok):
        print(f"PROOF_RESULT: INCONCLUSIVE smoke/partial: {tot}/{expect} drafts, 0 bad")
        return 2
    print(f"PROOF_RESULT: PROVEN shard {a.shard}: all {tot} drafts of the 2^{nL} lie family "
          f"(rows, checkpoint regs/memory, chunk label; K=2 B=3, 2 chunks) -> every accepted "
          f"row == stock serial row, accepted <= drafted; honest accepted in full"
          f"{'' if si else ' (checked in this shard)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
