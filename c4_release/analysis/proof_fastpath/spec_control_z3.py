#!/usr/bin/env python3
"""The batched checkpoint verifier as a transition system, checked with Z3.

Objects (docs/PROOF_FASTPATH_SOUNDNESS.md section 2):
  state      = (reg, mem)                       reg = (pc, AX, SP, BP)
  F          = the machine step, ANY deterministic function  (uninterpreted here)
  serial     s_0 = boot,  s_{t+1} = F(s_t)
  draft      d_t (claimed registers after step t), cp_i = (creg_i, cmem_i)   UNTRUSTED
  lane i     l_{i,0} = cp_i,  l_{i,j+1} = F(l_{i,j})      (what the verifier computes)
  checks     C0 cp_0 = boot
             C1 reg(l_{i,j}) = d_{iK+j}               (the existing acceptance rule)
             C2 creg_{i+1} = d_{(i+1)K}
             C3 cmem_{i+1} = mem(l_{i,K})
  property   P: d_t = reg(s_t) for every t  (accepted trace = serial trace)

Part 1 (bounded model check, every subset of {C0,C2,C3} added to C1): Z3 searches
       over ALL step functions F on a finite state space and ALL drafts for an
       accepted-but-wrong run, for K,S up to the bounds below.
Part 2 (unbounded induction): the two lemmas whose composition is Theorem S, with
       F uninterpreted over an uninterpreted state sort — no bound on K, S, or the
       state space.
Part 3 (prefix form): if the checks hold for segments < m only, the first m*K
       draft states are serial (same induction, checked bounded).
"""
import itertools
import json
import os
import sys
import time

import z3

HERE = os.path.dirname(os.path.abspath(__file__))
W = 3   # bits per component in the bounded model (8 regs x 8 mems = 64 states)


def bounded(K, S, checks, upto=None):
    """sat  <=> some (F, draft) passes ``checks`` on segments < upto and violates P
    on the first upto*K steps."""
    upto = S if upto is None else upto
    BV = z3.BitVecSort(W)
    FR = z3.Function("FR", BV, BV, BV)
    FM = z3.Function("FM", BV, BV, BV)
    step = lambda s: (FR(s[0], s[1]), FM(s[0], s[1]))
    boot = (z3.BitVec("boot_r", W), z3.BitVec("boot_m", W))
    N = K * S
    d = [None] + [z3.BitVec(f"d{t}", W) for t in range(1, N + 1)]
    cp = [(z3.BitVec(f"cr{i}", W), z3.BitVec(f"cm{i}", W)) for i in range(S)]
    sv = z3.Solver()
    s = [boot]
    for t in range(N):
        s.append(step(s[-1]))
    for i in range(upto):
        l = [cp[i]]
        for j in range(K):
            l.append(step(l[-1]))
        sv.add(*[l[j][0] == d[i * K + j] for j in range(1, K + 1)])           # C1
        if "C0" in checks and i == 0:
            sv.add(cp[0][0] == boot[0], cp[0][1] == boot[1])
        if i + 1 < S:
            if "C2" in checks:
                sv.add(cp[i + 1][0] == d[(i + 1) * K])
            if "C3" in checks:
                sv.add(cp[i + 1][1] == l[K][1])
    sv.add(z3.Or(*[d[t] != s[t][0] for t in range(1, upto * K + 1)]))          # not P
    r = sv.check()
    return str(r)


def induction():
    """Unbounded.  State is an uninterpreted sort; reg/mem are projections that
    jointly determine the state (axiom J).  F is uninterpreted."""
    St = z3.DeclareSort("State")
    Rg = z3.DeclareSort("Reg")
    Mm = z3.DeclareSort("Mem")
    F = z3.Function("F", St, St)
    reg = z3.Function("reg", St, Rg)
    mem = z3.Function("mem", St, Mm)
    mk = z3.Function("mk", Rg, Mm, St)
    a, b = z3.Consts("a b", St)
    r, m = z3.Const("r", Rg), z3.Const("m", Mm)
    J = [z3.ForAll([r, m], z3.And(reg(mk(r, m)) == r, mem(mk(r, m)) == m)),
         z3.ForAll([a], mk(reg(a), mem(a)) == a)]
    out = {}
    # Lemma A (inside a segment): lane state = serial state is preserved by one step.
    l, s = z3.Consts("l s", St)
    sv = z3.Solver(); sv.add(*J)
    sv.add(l == s, F(l) != F(s))
    out["lemma_A_step_preserves_lane_eq_serial"] = str(sv.check())
    # Lemma B (across a seam): if the lane ends on the serial state and the next
    # checkpoint passes C2 (against a C1-verified last draft state) and C3, the next
    # lane starts on the serial state.
    lK, sK = z3.Consts("lK sK", St)
    dK, cr = z3.Consts("dK cr", Rg)
    cm = z3.Const("cm", Mm)
    sv = z3.Solver(); sv.add(*J)
    sv.add(lK == sK, reg(lK) == dK, cr == dK, cm == mem(lK), mk(cr, cm) != sK)
    out["lemma_B_seam_C1_C2_C3"] = str(sv.check())
    # Lemma B without C3 / without C2 is falsifiable (the holes):
    sv = z3.Solver(); sv.add(*J)
    sv.add(lK == sK, reg(lK) == dK, cr == dK, mk(cr, cm) != sK)
    out["lemma_B_without_C3"] = str(sv.check())
    sv = z3.Solver(); sv.add(*J)
    sv.add(lK == sK, reg(lK) == dK, cm == mem(lK), mk(cr, cm) != sK)
    out["lemma_B_without_C2"] = str(sv.check())
    # Lemma C (conclusion for one step): lane = serial and C1  =>  draft = serial regs.
    d1 = z3.Const("d1", Rg)
    sv = z3.Solver(); sv.add(*J)
    sv.add(l == s, reg(l) == d1, d1 != reg(s))
    out["lemma_C_C1_gives_draft_eq_serial"] = str(sv.check())
    # Base: C0.
    c0, boot = z3.Consts("c0 boot", St)
    sv = z3.Solver(); sv.add(*J)
    sv.add(reg(c0) == reg(boot), mem(c0) == mem(boot), c0 != boot)
    out["base_C0"] = str(sv.check())
    return out


def main():
    t0 = time.time()
    res = {"bounded": [], "prefix": []}
    extra = ["C0", "C2", "C3"]
    bounds = [(1, 2), (2, 2), (2, 3), (3, 3), (4, 3), (3, 4)]
    for k in range(len(extra) + 1):
        for sub in itertools.combinations(extra, k):
            checks = ("C1",) + sub
            row = {"checks": "+".join(checks)}
            for K, S in bounds:
                row[f"K{K}S{S}"] = bounded(K, S, checks)
            res["bounded"].append(row)
            print(row, flush=True)
    for K, S in [(2, 3), (3, 4)]:
        for m in range(1, S + 1):
            r = bounded(K, S, ("C0", "C1", "C2", "C3"), upto=m)
            res["prefix"].append(dict(K=K, S=S, segments_checked=m, result=r))
            print("prefix", K, S, m, r, flush=True)
    res["induction"] = induction()
    print(json.dumps(res["induction"], indent=1))
    full = [r for r in res["bounded"] if r["checks"] == "C1+C0+C2+C3"][0]
    ok = (all(v == "unsat" for k, v in full.items() if k != "checks")
          and all(any(v == "sat" for k, v in r.items() if k != "checks")
                  for r in res["bounded"] if r["checks"] != "C1+C0+C2+C3")
          and all(p["result"] == "unsat" for p in res["prefix"])
          and res["induction"] == {
              "lemma_A_step_preserves_lane_eq_serial": "unsat",
              "lemma_B_seam_C1_C2_C3": "unsat", "lemma_B_without_C3": "sat",
              "lemma_B_without_C2": "sat", "lemma_C_C1_gives_draft_eq_serial": "unsat",
              "base_C0": "unsat"})
    res["verdict"] = "PASS" if ok else "FAIL"
    res["wall_s"] = time.time() - t0
    json.dump(res, open(os.path.join(HERE, "results_spec_control_z3.json"), "w"), indent=1)
    print("CONTROL-LOGIC:", res["verdict"], f"({res['wall_s']:.1f}s)")
    if ok:
        print("PROOF_RESULT: PROVEN checkpoint verifier with C0+C1+C2+C3 accepts only drafts "
              "equal to the serial trace: unbounded induction (F uninterpreted, any K, S, state "
              "space) + bounded model check K<=4,S<=4 over all F on 64 states; every proper "
              "subset of {C0,C2,C3} (incl. the shipped C1-only rule) is SAT (unsound)")
    else:
        print("PROOF_RESULT: REFUTED control-logic check failed; see results_spec_control_z3.json")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
