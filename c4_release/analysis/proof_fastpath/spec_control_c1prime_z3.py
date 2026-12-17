#!/usr/bin/env python3
"""Rule C1' (segment-granular; opt-in) as a transition system, checked with Z3.
*[draft -- AI-written, pending review]*

Port of spec_control_z3.py (queue job fastpath-control-z3, PROVEN) to the variant rule in
which the draft proposes NO per-step registers, only checkpoints.

Objects:
  state      = (reg, mem)                    reg = (pc, AX, SP, BP)
  F          = the machine step, ANY deterministic function (uninterpreted)
  serial     s_0 = boot,  s_{t+1} = F(s_t)
  draft      cp_i = (creg_i, cmem_i), i = 0..S       UNTRUSTED (checkpoints only)
  lane i     l_{i,0} = cp_i,  l_{i,j+1} = F(l_{i,j})   (the verifier's trusted step)
  checks     C0  cp_0 = boot
             C1' reg(l_{i,K}) = creg_{i+1}          (end registers == next checkpoint)
             C3  mem(l_{i,K}) = cmem_{i+1}          (end memory == next checkpoint)
  (C2 is the chaining: lane i+1 is seeded with cp_{i+1}; C1' + C3 tie cp_{i+1} to lane i.)
  property   P': l_{i,j} = s_{iK+j} for every accepted segment i and every j <= K
             (every step the verifier accepts is the serial machine's step)

Part 1 (bounded model check, all F on 64 states, all checkpoint drafts, K<=4, S<=4):
       C0+C1'+C3 -> unsat (no accepted-but-wrong run); every proper subset -> sat.
Part 2 (unbounded induction, F uninterpreted over an uninterpreted state sort):
       Lemma A (a lane step preserves lane == serial), Lemma B' (seam: lane end == serial and
       C1' + C3 => next lane seed == serial; without C1' or without C3: sat), base C0.
Part 3 (prefix form): checks on segments < m only => the first m segments' lanes are serial.
"""
import itertools
import json
import os
import time

import z3

HERE = os.path.dirname(os.path.abspath(__file__))
W = 3   # bits per component in the bounded model (8 regs x 8 mems = 64 states)


def bounded(K, S, checks, upto=None):
    """sat <=> some (F, checkpoints) pass `checks` on segments < upto while some lane state
    of those segments differs from the serial state."""
    upto = S if upto is None else upto
    BV = z3.BitVecSort(W)
    FR = z3.Function("FR", BV, BV, BV)
    FM = z3.Function("FM", BV, BV, BV)
    step = lambda s: (FR(s[0], s[1]), FM(s[0], s[1]))
    boot = (z3.BitVec("boot_r", W), z3.BitVec("boot_m", W))
    cp = [(z3.BitVec(f"cr{i}", W), z3.BitVec(f"cm{i}", W)) for i in range(S + 1)]
    sv = z3.Solver()
    s = [boot]
    for t in range(K * S):
        s.append(step(s[-1]))
    bad = []
    for i in range(upto):
        l = [cp[i]]
        for j in range(K):
            l.append(step(l[-1]))
        if "C0" in checks and i == 0:
            sv.add(cp[0][0] == boot[0], cp[0][1] == boot[1])
        if "C1p" in checks:
            sv.add(l[K][0] == cp[i + 1][0])
        if "C3" in checks:
            sv.add(l[K][1] == cp[i + 1][1])
        for j in range(K + 1):
            bad.append(z3.Or(l[j][0] != s[i * K + j][0], l[j][1] != s[i * K + j][1]))
    sv.add(z3.Or(*bad))
    return str(sv.check())


def induction():
    St = z3.DeclareSort("State")
    Rg = z3.DeclareSort("Reg")
    Mm = z3.DeclareSort("Mem")
    F = z3.Function("F", St, St)
    reg = z3.Function("reg", St, Rg)
    mem = z3.Function("mem", St, Mm)
    mk = z3.Function("mk", Rg, Mm, St)
    a = z3.Const("a", St)
    r, m = z3.Const("r", Rg), z3.Const("m", Mm)
    J = [z3.ForAll([r, m], z3.And(reg(mk(r, m)) == r, mem(mk(r, m)) == m)),
         z3.ForAll([a], mk(reg(a), mem(a)) == a)]
    out = {}
    l, s = z3.Consts("l s", St)
    sv = z3.Solver(); sv.add(*J)
    sv.add(l == s, F(l) != F(s))
    out["lemma_A_step_preserves_lane_eq_serial"] = str(sv.check())
    # Lemma B': lane end == serial, C1' (cr == reg(lK)), C3 (cm == mem(lK)) => seed == serial
    lK, sK = z3.Consts("lK sK", St)
    cr = z3.Const("cr", Rg)
    cm = z3.Const("cm", Mm)
    sv = z3.Solver(); sv.add(*J)
    sv.add(lK == sK, cr == reg(lK), cm == mem(lK), mk(cr, cm) != sK)
    out["lemma_Bp_seam_C1p_C3"] = str(sv.check())
    sv = z3.Solver(); sv.add(*J)
    sv.add(lK == sK, cr == reg(lK), mk(cr, cm) != sK)
    out["lemma_Bp_without_C3"] = str(sv.check())
    sv = z3.Solver(); sv.add(*J)
    sv.add(lK == sK, cm == mem(lK), mk(cr, cm) != sK)
    out["lemma_Bp_without_C1p"] = str(sv.check())
    c0, boot = z3.Consts("c0 boot", St)
    sv = z3.Solver(); sv.add(*J)
    sv.add(reg(c0) == reg(boot), mem(c0) == mem(boot), c0 != boot)
    out["base_C0"] = str(sv.check())
    return out


def main():
    import sys
    smoke = "--smoke" in sys.argv
    t0 = time.time()
    res = {"bounded": [], "prefix": []}
    extra = ["C0", "C1p", "C3"]
    bounds = [(1, 2), (2, 2)] if smoke else [(1, 2), (2, 2), (2, 3), (3, 3), (4, 3), (3, 4)]
    for k in range(len(extra) + 1):
        for sub in itertools.combinations(extra, k):
            row = {"checks": "+".join(sub) or "none"}
            for K, S in bounds:
                row[f"K{K}S{S}"] = bounded(K, S, sub)
            res["bounded"].append(row)
            print(row, flush=True)
    for K, S in ([(2, 2)] if smoke else [(2, 3), (3, 4)]):
        for mm in range(1, S + 1):
            rr = bounded(K, S, ("C0", "C1p", "C3"), upto=mm)
            res["prefix"].append(dict(K=K, S=S, segments_checked=mm, result=rr))
            print("prefix", K, S, mm, rr, flush=True)
    res["induction"] = induction()
    print(json.dumps(res["induction"], indent=1))
    full = [r for r in res["bounded"] if r["checks"] == "C0+C1p+C3"][0]
    ok = (all(v == "unsat" for k, v in full.items() if k != "checks")
          and all(any(v == "sat" for k, v in r.items() if k != "checks")
                  for r in res["bounded"] if r["checks"] != "C0+C1p+C3")
          and all(p["result"] == "unsat" for p in res["prefix"])
          and res["induction"] == {
              "lemma_A_step_preserves_lane_eq_serial": "unsat",
              "lemma_Bp_seam_C1p_C3": "unsat", "lemma_Bp_without_C3": "sat",
              "lemma_Bp_without_C1p": "sat", "base_C0": "unsat"})
    res["verdict"] = "PASS" if ok else "FAIL"
    res["wall_s"] = time.time() - t0
    if not smoke:
        json.dump(res, open(os.path.join(HERE, "results_spec_control_c1prime_z3.json"), "w"), indent=1)
    print("CONTROL-LOGIC C1':", res["verdict"], f"({res['wall_s']:.1f}s)")
    if ok and not smoke:
        print("PROOF_RESULT: PROVEN rule C1' (checkpoint-only drafts; C0 + end-registers C1' + end-memory C3, "
              "lanes seeded from checkpoints) accepts only lane trajectories equal to the serial trace: "
              "unbounded induction (F uninterpreted, any K, S, state space) + bounded model check K<=4, S<=4 "
              "over all F on 64 states + prefix form; every proper subset of {C0, C1', C3} is SAT (unsound)")
    elif smoke:
        print("PROOF_RESULT: INCONCLUSIVE smoke run only")
    else:
        print("PROOF_RESULT: REFUTED see results_spec_control_c1prime_z3.json")
    return 0 if (ok and not smoke) else 1


if __name__ == "__main__":
    raise SystemExit(main())
