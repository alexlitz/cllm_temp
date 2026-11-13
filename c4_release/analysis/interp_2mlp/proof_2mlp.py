#!/usr/bin/env python3
"""proof_2mlp.py — NAMED LEMMAS + Z3 for the four two-MLP machines (W-A2 of
docs/INTERP_PROOF_COVERAGE.md, section A2).

Subject: analysis/interp_2mlp/machine2.py (AM=add->mul, SA=sub->add,
XA=xor->and, SS=sub->shl on 4-bit operands).  machine2.validate() already
enumerates the COMPLETE input domain (AM/SA/XA: 16^3 = 4096 + 1000 extra
random draws, i.e. its reported n=5096 is the full domain plus redundancy;
SS: 16^2*2 = 512 = the full domain with c in {0,1}, + 1000 draws) with 0
out-mismatches and all 45 unit-ablation predicates exact.  This module
UPGRADES that to the house proof format (docs/INTERP_PROOF.md style):

  Part E — named full-domain-exhaustion lemmas against an INDEPENDENT
    pure-Python schematic (the documented op1/op2 formulas rewritten from
    the BLOG_SPEC construction docs, NOT machine2's spec lambdas):
      E1  out == schematic out for ALL domain inputs (N, 0 violations);
      E2  every layer-1 residual dim == its schematic value (incl. the
          r1 intermediate and the spent r1bus), dust measured == 0.0;
      E3  every layer-2 dim == its schematic value;
      E4  cross-layer edges: the registry's edge set == the set implied by
          the weight matrices (static, exact), and an edge carries
          information IFF both endpoints are live units — every such edge
          has a full-domain witness (u1's write to the dim is nonzero AND
          removing exactly that write moves u2's activation).  Edges
          touching a dead -SCALE half are inert by construction (E6:
          h == 0 identically) — the naive "every edge is live" is FALSE
          and this lemma says so;
      E5  the 45 hand-derived unit-ablation predicates == the real
          zero-ablation census over the full domain (restated per unit);
      E6  dead-by-construction units are identically 0, live units are not;
      E7  fp64 exactness: /15 embed lanes and /SCALE down weights round-trip
          exactly (static), every bus value is an EXACT integer (measured
          max dust over the full domain).

  Part Z — Z3 (SMT) lemmas, VALIDITY BY UNSAT (the analysis/interp_z3.py
    t1() method: free constants + domain constraints, prove Not(claim)
    unsat):
      Z0  shared construction lemmas over UNCONDITIONAL bitvector domains
          (wider than the machine's operating range): the §600 two-ramp
          nibble-wrap algebra, the §593 per-bit XOR/AND recombination, the
          §597 place-value shift;
      Z1  per machine: the §-unit composition (BV4 operands, BV8/BV16
          scratch, exact-integer ramp semantics) == the documented
          op1->op2 formula for ALL inputs; SS proven for BOTH shift-flag
          values (c=0, c=1) and for the flag as a symbolic c in {0,1};
      Z2  fp64 lemmas in Z3's IEEE-754 theory: the only non-dyadic fp step
          in the machines is the /15 embed division — fl(fl(c/15)*15)==c
          and fl(fl(c/15)*S)==c*S for all c in [0,15]; integer-bus adds,
          the SwiGLU product and the down-projection round-trip are exact
          for every deployed constant.

  The one stated-not-proven link (the transcendental boundary of
  docs/INTERP_PROOF_COVERAGE.md): silu saturation — silu(S*k)==S*k exactly
  for integer k>=1, silu(S*k)==-0.0 for k<=-1, silu(0)==0 — is AXIOM P1,
  exhausted in analysis/interp_proof.py L1 (sigma(1e6)==1.0).  Every Z1/Z2
  lemma that depends on it names it.  Z1's ramp(v,t) := if v>t then v-t
  else 0 IS that axiom applied to integer pre-activations.

  Together: Z2 (lanes exact) + axiom P1 (silu saturates) + Z2 (products
  exact) give that every unit contributes its exact designed integer, so
  the residual buses are exact integers and the machine realization IS
  the integer algebra; Z1 proves the algebra == the documented formulas
  for ALL inputs; Part E confirms the implementation is that realization
  over the complete domain.  Nothing is sampled.

  (interp_common.py's shared helpers — corr_cols/align/TinySAE — are
  estimation utilities; a proof layer shares nothing with them, so
  nothing is imported from there.)

Artifacts: analysis/interp_2mlp/results/proof_2mlp.json +
docs/INTERP_2MLP_PROOF.md.  Analysis-only: machine2.py / transcoders2.py
untouched.  CPU-only, RSS << 2 GB.

Run:  PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interp_2mlp/proof_2mlp.py
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import torch

from analysis.interp_2mlp.machine2 import NB, SCALE, TwoMLPMachine

try:
    import z3
except ImportError as e:  # pragma: no cover
    raise SystemExit(f"z3 required for Part Z: {e}")

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT = {"meta": {}, "machines": {}, "z3": {}}
T0 = time.time()


# --------------------------------------------------------------------------- #
# the INDEPENDENT pure-Python schematics (plain ints, no torch, no machine2
# lambdas).  Written from the documented construction (machine2.py header +
# unit roles): op1 then op2, with the designed dim wiring made explicit.
# --------------------------------------------------------------------------- #
def schem_am(a: int, b: int, c: int) -> dict:
    """AM: ADD then MUL (§591 nibble sum + §600 two-ramp carry -> §593
    half products).  r1 = a+b; out = r1*c; the L1 wiring splits r1 into
    the low nibble r1lo and the carry r1k, and L2 multiplies each half by
    c (p_lo, p_hi) with the readout weighting p_lo + 16*p_hi."""
    s = a + b
    k = 1 if s >= 16 else 0
    r1lo = s - 16 * k
    return {"r1bus": s, "r1lo": r1lo, "r1k": k, "r1": s,
            "p_lo": r1lo * c, "p_hi": k * c, "out": (a + b) * c}


def schem_sa(a: int, b: int, c: int) -> dict:
    """SA: SUB then ADD (§591 two's complement + §600 borrow -> §591+§600
    wrap).  r1 = (a-b) mod 16; out = (r1+c) mod 16; the spent bus carries
    the two's-complement sum a+15-b, r1k is the no-borrow flag [a>=b],
    k2 the stage-2 wrap bit."""
    r1 = (a - b) % 16
    v = r1 + c
    k2 = 1 if v >= 16 else 0
    return {"r1bus": a + 15 - b, "r1lo": r1, "r1k": 1 if a >= b else 0,
            "r1": r1, "r2bus": v - 16 * k2, "k2": k2,
            "out": ((a - b) % 16 + c) % 16}


def schem_xa(a: int, b: int, c: int) -> dict:
    """XA: XOR then AND (§593 per-bit product pairs + passthroughs ->
    §593 per-bit products).  r1 = a^b computed per bit
    (r1b_i = a_i + b_i - 2*a_i*b_i); out = r1 & c per bit."""
    d = {"r1bus": a ^ b, "r1": a ^ b,
         "r2bus": (a ^ b) & c, "out": (a ^ b) & c}
    for i in range(NB):
        d[f"r1b{i}"] = ((a >> i) & 1) ^ ((b >> i) & 1)
    return d


def schem_ss(a: int, b: int, c: int) -> dict:
    """SS: SUB then SHL (§591/§600 sub -> §597 place-value nibble shift as
    a §593 product gated by the shift flag bit c in {0,1}).  r1 = (a-b)
    mod 16; out = r1*(1+15c): r1 when c=0, r1<<4 when c=1."""
    r1 = (a - b) % 16
    r2 = r1 * (1 + 15 * c)
    return {"r1bus": a + 15 - b, "r1lo": r1, "r1k": 1 if a >= b else 0,
            "r1": r1, "r2bus": r2, "out": r2}


SCHEM = {"AM": schem_am, "SA": schem_sa, "XA": schem_xa, "SS": schem_ss}
SCHEM_DOC = {
    "AM": "r1=a+b; out=(a+b)*c; r1lo=(a+b)%16, r1k=[a+b>=16], "
          "r1bus=a+b, p_lo=r1lo*c, p_hi=r1k*c, T=p_lo+16*p_hi",
    "SA": "r1=(a-b)%16; out=(r1+c)%16; r1bus=a+15-b, r1lo=r1, "
          "r1k=[a>=b], r2bus=(r1+c)%16, k2=[r1+c>=16], T=r2bus",
    "XA": "r1=a^b; out=(a^b)&c; r1b_i=a_i^b_i, r1bus=a^b, "
          "r2bus=sum_i 2^i*r1b_i*c_i, T=r2bus",
    "SS": "r1=(a-b)%16; out=r1*(1+15c) (c in {0,1}); r1bus=a+15-b, "
          "r1lo=r1, r1k=[a>=b], r2bus=r1+15*r1*c, T=r2bus",
}
L1_DIMS = {"AM": ["r1bus", "r1lo", "r1k"], "SA": ["r1bus", "r1lo", "r1k"],
           "SS": ["r1bus", "r1lo", "r1k"],
           "XA": ["r1bus"] + [f"r1b{i}" for i in range(NB)]}
L2_DIMS = {"AM": ["p_lo", "p_hi"], "SA": ["r2bus", "k2"], "SS": ["r2bus"],
           "XA": ["r2bus"]}


# --------------------------------------------------------------------------- #
# Part E — full-domain exhaustion, named lemmas
# --------------------------------------------------------------------------- #
def manual_forward(M, a, b, c, ko_l2_dim=None, unit_mask1=None):
    """Replica of TwoMLPMachine.forward (public attributes only), with (a)
    an optional zero-patch of ONE layer-2-read dim at the MLP2 input, and
    (b) an optional layer-1 unit mask.  Cross-checked against
    M.forward() in lemma E0."""
    x0 = M.embed(a, b, c)
    h1 = M._mlp(x0, M.W1_up, M.W1_gate, M.b1_up, M.b1_gate, unit_mask1)
    x1 = x0 + h1 @ M.W1_down.T
    if ko_l2_dim is not None:
        x1 = x1.clone()
        x1[:, M.D[ko_l2_dim]] = 0.0
    h2 = M._mlp(x1, M.W2_up, M.W2_gate, M.b2_up, M.b2_gate)
    x2 = x1 + h2 @ M.W2_down.T
    out = torch.round(torch.nan_to_num(x2 @ M.rvec, nan=-1.0)).to(torch.int64)
    return h2, out


def lemma_E_all(key: str) -> dict:
    M = TwoMLPMachine(key)
    a, b, c = M.exhaustive()
    N = int(a.shape[0])
    lemmas = {}

    f = M.forward(a, b, c)
    ref = M.ref(a, b, c)
    sch = [SCHEM[key](int(x), int(y), int(z))
           for x, y, z in zip(a.tolist(), b.tolist(), c.tolist())]
    out_s = torch.tensor([s["out"] for s in sch], dtype=torch.int64)

    # E0: the manual forward replica == the machine's own forward (the
    # zero-patch lever below must act on the same computation)
    _, out_m = manual_forward(M, a, b, c)
    lemmas["E0-manual-forward==forward"] = {
        "status": "PROVEN" if bool((out_m == f["out"]).all()) else "FAILED",
        "N": N, "violations": int((out_m != f["out"]).sum()),
        "method": "full-domain enumeration"}

    # E1: out == INDEPENDENT schematic (and, as a separate cross-check,
    # schematic == the spec's own ref lambda — a misread spec would fail E1b)
    lemmas["E1-out==schematic"] = {
        "status": "PROVEN" if bool((f["out"] == out_s).all()) else "FAILED",
        "N": N, "violations": int((f["out"] != out_s).sum()),
        "method": "full-domain enumeration",
        "statement": f"out == schematic for ALL domain inputs, N={N}"}
    lemmas["E1b-out==spec-ref"] = {
        "status": "PROVEN" if bool((out_s == ref).all()) else "FAILED",
        "violations": int((out_s != ref).sum()),
        "method": "full-domain enumeration (cross-check)"}

    # E2/E3: every designed residual dim == schematic, with measured dust
    dim_rows, max_dust = [], 0.0
    for layer, dims, xv in ((1, L1_DIMS[key], f["x1"]),
                            (2, L2_DIMS[key], f["x2"])):
        for d in dims:
            val = xv[:, M.D[d]]
            exp = torch.tensor([s[d] for s in sch], dtype=torch.float64)
            dust = float((val - exp).abs().max())
            max_dust = max(max_dust, dust)
            dim_rows.append([f"L{layer}:{d}", "exact" if dust == 0.0
                             else f"dust={dust!r}"])
    lemmas["E2+E3-dims==schematic"] = {
        "status": "PROVEN" if max_dust == 0.0 else "FAILED",
        "rows": dim_rows, "max_dust": max_dust,
        "method": "full-domain enumeration",
        "statement": "every L1/L2 residual dim == its schematic integer "
                     "value exactly (dust 0.0)"}

    # r1 intermediate (the documented per-machine r1 recipe), vs the
    # independent schematic's op1 AND vs machine2's OP1_REFS lambda
    if key == "AM":
        r1 = torch.round(f["x1"][:, M.D["r1lo"]]
                         + 16.0 * f["x1"][:, M.D["r1k"]]).to(torch.int64)
    elif key in ("SA", "SS"):
        r1 = torch.round(f["x1"][:, M.D["r1lo"]]).to(torch.int64)
    else:
        r1 = torch.zeros_like(ref)
        for i in range(NB):
            r1 = r1 + (f["x1"][:, M.D[f"r1b{i}"]].round().to(torch.int64)
                       << i)
    r1_s = torch.tensor([s["r1"] for s in sch], dtype=torch.int64)
    r1_ref = M.ref1(a, b)
    lemmas["E2b-r1==op1-schematic"] = {
        "status": "PROVEN" if bool((r1 == r1_s).all()) else "FAILED",
        "violations": int((r1 != r1_s).sum()),
        "method": "full-domain enumeration"}
    lemmas["E2c-r1==spec-op1"] = {
        "status": "PROVEN" if bool((r1_s == r1_ref).all()) else "FAILED",
        "violations": int((r1_s != r1_ref).sum()),
        "method": "full-domain enumeration (cross-check)"}

    # E4: cross-layer edges — completeness (static weight support) and
    # liveness.  NOTE (honest scope, found by this lemma): the naive claim
    # "every registry edge is live" is FALSE — edges touching a dead
    # -SCALE half (h == 0 identically, E6) are structurally present in the
    # weight support but can never carry information.  The lemma below is
    # the correct sharp form: an edge carries information IFF both
    # endpoints are live units; every such edge has a full-domain witness.
    sup = set()
    for u1 in M.spec.units1:
        wrote = {nm for nm, _ in u1.writes}
        for u2 in M.spec.units2:
            for nm in wrote & (set(u2.up) | set(u2.gate)):
                sup.add((f"L1:{u1.name}", nm, f"L2:{u2.name}"))
    reg = {tuple(e) for e in M.registry["cross_edges"]}
    lemmas["E4-edges==weight-support"] = {
        "status": "PROVEN" if sup == reg else "FAILED",
        "n_registry": len(reg), "n_weight_support": len(sup),
        "only_registry": sorted(reg - sup), "only_support": sorted(sup - reg),
        "method": "static (exact, no enumeration)"}
    base_x1, base_h2, base_h1, base_out = (f["x1"], f["h2"], f["h1"],
                                           f["out"])
    j2_of = {u.name: j for j, u in enumerate(M.spec.units2)}
    j1_of = {u.name: j for j, u in enumerate(M.spec.units1)}
    # the edge-level causal perturbation: remove EXACTLY u1's write to the
    # dim (h1[j1] * W1_down[dim, j1], its natural-value contribution) at
    # the MLP2 input, leaving every other write intact.  (A zero-patch of
    # the dim is the wrong instrument here: e.g. XA's xp{i} contributes
    # -2*a_i*b_i to r1b{i}, nonzero only where the CORRECT dim value is
    # 0, so zero-patching is a no-op exactly on xp{i}'s support.)
    u1_dead = {u.name: bool(u.dead) for u in M.spec.units1}
    u2_dead = {u.name: bool(u.dead) for u in M.spec.units2}
    rm_cache = {}   # (unit, dim) -> (moved_h2_per_unit tensor, moved_out)
    for (e1, nm, e2) in sorted(reg):
        b1 = e1.split(":", 1)[1]
        if (b1, nm) not in rm_cache:
            x1r = base_x1.clone()
            x1r[:, M.D[nm]] -= (base_h1[:, j1_of[b1]]
                                * M.W1_down[M.D[nm], j1_of[b1]])
            h2r = M._mlp(x1r, M.W2_up, M.W2_gate, M.b2_up, M.b2_gate)
            x2r = x1r + h2r @ M.W2_down.T
            outr = torch.round(torch.nan_to_num(x2r @ M.rvec,
                                                nan=-1.0)).to(torch.int64)
            rm_cache[(b1, nm)] = (h2r, outr)
    rows, n_live, n_both_live = [], 0, 0
    min_w = None
    for (e1, nm, e2) in sorted(reg):
        b1, b2 = e1.split(":", 1)[1], e2.split(":", 1)[1]
        if u1_dead[b1] or u2_dead[b2]:
            why = ("u1-dead" if u1_dead[b1] else "") + \
                  ("u2-dead" if u2_dead[b2] else "")
            rows.append([e1, nm, e2, "inert(dead-endpoint)", why])
            continue
        n_both_live += 1
        h2r, outr = rm_cache[(b1, nm)]
        wrote = (base_h1[:, j1_of[b1]]
                 * M.W1_down[M.D[nm], j1_of[b1]]) != 0.0
        moved_u2 = h2r[:, j2_of[b2]] != base_h2[:, j2_of[b2]]
        w = int((wrote & moved_u2).sum())
        rows.append([e1, nm, e2, "live" if w > 0 else "DEAD-EDGE", w,
                     int((wrote & (outr != base_out)).sum())])
        if w > 0:
            n_live += 1
            min_w = w if min_w is None else min(min_w, w)
    lemmas["E4b-edges-live<=>both-endpoints-live"] = {
        "status": "PROVEN" if n_live == n_both_live else "FAILED",
        "n_edges": len(reg), "n_both_endpoints_live": n_both_live,
        "n_live_with_witness": n_live, "n_inert_dead_endpoint":
            len(reg) - n_both_live, "min_witness_inputs": min_w,
        "rows": rows,
        "statement": "every cross edge whose L1 writer AND L2 reader are "
                     "live units carries information (a domain input "
                     "exists where u1's write to the dim is nonzero AND "
                     "removing exactly that write moves u2's activation); "
                     "edges touching a dead -SCALE half are inert BY "
                     "CONSTRUCTION (E6: h == 0 identically)",
        "method": "full-domain enumeration"}

    # E5: the hand-derived unit-ablation predicates, restated per unit
    ae = M.unit_ablation_effects(a, b, c)
    uidx = {f"L{u.layer}:{u.name}": u for u in M.units}
    pred_rows, n_exact = [], 0
    for nm, eff in ae.items():
        u = uidx[nm]
        mism = None if u.pred is None else int((u.pred(a, b, c) != eff).sum())
        ok = mism == 0
        n_exact += ok
        pred_rows.append([nm, "exact" if ok else
                          ("NO_PREDICATE" if mism is None else "MISMATCH"),
                          mism])
    lemmas["E5-ablation-predicates"] = {
        "status": "PROVEN" if n_exact == len(ae) else "FAILED",
        "n_units": len(ae), "n_exact": n_exact, "rows": pred_rows,
        "method": "full-domain enumeration"}

    # E6: dead-by-construction census
    H = torch.cat([f["h1"], f["h2"]], 1)
    dead_obs = H.abs().max(0).values == 0
    dead_claim = torch.tensor([u.dead for u in M.units])
    lemmas["E6-dead/live-census"] = {
        "status": "PROVEN" if bool((dead_obs == dead_claim).all())
        else "FAILED",
        "n_dead": int(dead_obs.sum()), "n_live": int((~dead_obs).sum()),
        "method": "full-domain enumeration"}

    # E7: fp64 exactness — measured dust + static lane/down round-trips.
    # The up lane is weight 15*S = 15e6 on x = fl(c/15): the round-trip is
    # fl(fl(c/15) * 15e6) == c*1e6; the gate lane is weight 15:
    # fl(fl(c/15) * 15) == c.
    t_dust = float((f["T"] - f["out"].double()).abs().max())
    lanes15 = all(15.0 * (cv / 15.0) == float(cv) for cv in range(16))
    lanesS = all((cv / 15.0) * (15.0 * SCALE) == float(cv) * SCALE
                 for cv in range(16))
    w_ok = True
    for Wd in (M.W1_down, M.W2_down):
        for d in Wd[Wd != 0].unique().tolist():
            w_ok &= (d * SCALE == float(round(d * SCALE)))
    lemmas["E7-fp64-exactness"] = {
        "status": "PROVEN" if (t_dust == 0.0 and max_dust == 0.0
                               and lanes15 and lanesS and w_ok) else "FAILED",
        "max_T_dust": t_dust, "max_dim_dust": max_dust,
        "lane_roundtrip_15": lanes15, "lane_roundtrip_SCALE": lanesS,
        "down_weights_integral": bool(w_ok),
        "method": "full-domain measurement + static 16-case / "
                  "weight-entry checks"}

    return {"domain": {"a": 16, "b": 16, "c": len(M.spec.c_domain),
                       "c_domain": M.spec.c_domain, "N": N,
                       "complete": True},
            "schematic": SCHEM_DOC[key], "units": M.H,
            "cross_edges": len(M.registry["cross_edges"]),
            "lemmas": lemmas}


def part_e():
    print("== Part E: full-domain exhaustion lemmas (complete domains, "
          "nothing sampled)", flush=True)
    for key in ("AM", "SA", "XA", "SS"):
        OUT["machines"][key] = lemma_E_all(key)
        sts = {k: v["status"] for k, v in OUT["machines"][key]["lemmas"].items()}
        n_bad = sum(1 for s in sts.values() if s != "PROVEN")
        print(f"[{key}] N={OUT['machines'][key]['domain']['N']} "
              f"{len(sts) - n_bad}/{len(sts)} lemmas PROVEN"
              + ("" if n_bad == 0 else "  FAILED: "
                 + str([k for k, s in sts.items() if s != "PROVEN"])),
              flush=True)


# --------------------------------------------------------------------------- #
# Part Z — Z3 lemmas (validity by unsat, analysis/interp_z3.py style)
# --------------------------------------------------------------------------- #
ZL = []


def zprove(name, claim, tier, axioms=None, timeout=120_000):
    s = z3.Solver()
    s.set("timeout", timeout)
    for ax in (axioms or []):
        s.add(ax)
    s.add(z3.Not(claim))
    t0 = time.time()
    r = s.check()
    dt = time.time() - t0
    ok = r == z3.unsat
    ZL.append({"name": name, "tier": tier, "status": str(r),
               "seconds": round(dt, 2), "proven": bool(ok)})
    print(("PROVEN " if ok else str(r).upper() + " ")
          + f"[{tier}] {name}  ({dt:.1f}s)", flush=True)
    return ok


def ramp(v, t):
    """Exact-integer semantics of silu(S*(v-t))/S for integer v (AXIOM P1,
    interp_proof L1: silu saturates at |arg|>=36 << S=1e6): the positive
    part (v-t)_+ = if v > t then v-t else 0."""
    return z3.If(z3.UGT(v, t), v - t, z3.BitVecVal(0, v.size()))


def bv16(x):
    return z3.ZeroExt(12, x) if x.size() == 4 else x


def bvsum(terms, width):
    acc = z3.BitVecVal(0, width)
    for t in terms:
        acc = acc + t
    return acc


def wrap16(v):
    """The machine's two-ramp nibble wrap (§600): value + wrap bit."""
    r15, r16 = ramp(v, z3.BitVecVal(15, 16)), ramp(v, z3.BitVecVal(16, 16))
    return v - 16 * r15 + 16 * r16, r15 - r16


def part_z():
    print("== Z0: shared construction lemmas (unconditional BV domains)",
          flush=True)
    V = z3.BitVec("V", 16)
    lo, k = wrap16(V)
    zprove("Z0.600-two-ramp[BV16]: k == [V>=16] and lo+16k == V, ALL V",
           z3.And(k == z3.If(z3.UGT(V, z3.BitVecVal(15, 16)),
                             z3.BitVecVal(1, 16), z3.BitVecVal(0, 16)),
                  lo + 16 * k == V), "Z0")
    zprove("Z0.600-nibble[BV16]: lo == V&15 and k == V>>4 for all V<=31 "
           "(single-wrap bus range)",
           z3.And(lo == z3.ZeroExt(12, z3.Extract(3, 0, V)),
                  k == z3.ZeroExt(15, z3.Extract(4, 4, V))),
           "Z0", [z3.ULE(V, z3.BitVecVal(31, 16))])
    A4, B4, C4 = z3.BitVecs("A4 B4 C4", 4)
    xbits = [z3.ZeroExt(7, z3.Extract(i, i, A4))
             + z3.ZeroExt(7, z3.Extract(i, i, B4))
             - 2 * (z3.ZeroExt(7, z3.Extract(i, i, A4))
                    & z3.ZeroExt(7, z3.Extract(i, i, B4)))
             for i in range(NB)]
    zprove("Z0.593-xorbits[BV4]: sum_i 2^i*(a_i+b_i-2a_i*b_i) == A^B, "
           "ALL 4-bit A,B",
           z3.Concat(*[z3.Extract(0, 0, xbits[NB - 1 - j])
                       for j in range(NB)]) == (A4 ^ B4), "Z0")
    andbits = [xbits[i] & z3.ZeroExt(7, z3.Extract(i, i, C4))
               for i in range(NB)]
    zprove("Z0.593-andbits[BV4]: sum_i 2^i*((a_i^b_i)&c_i) == (A^B)&C, "
           "ALL 4-bit A,B,C",
           z3.Concat(*[z3.Extract(0, 0, andbits[NB - 1 - j])
                       for j in range(NB)]) == ((A4 ^ B4) & C4), "Z0")
    R = z3.BitVec("R", 8)
    Cf = z3.BitVec("Cf", 8)
    zprove("Z0.597-shift[BV8]: r*(1+15c) == if c==1 then r<<4 else r, "
           "ALL r<=15, c in {0,1} (§597 place value)",
           R * (1 + 15 * Cf) == z3.If(Cf == 1, R << 4, R),
           "Z0", [z3.ULE(R, z3.BitVecVal(15, 8)), z3.Or(Cf == 0, Cf == 1)])

    # ---- Z1: per-machine composition (BV4 operands; exact-integer ramps
    # per AXIOM P1; scratch BV16 so no operand-range wrap can hide)
    print("== Z1: per-machine composition == documented formula "
          "(ALL inputs)", flush=True)
    ZA, ZB, ZC = bv16(A4), bv16(B4), bv16(C4)
    # AM: v = a+b -> two-ramp split; out = p_lo + 16 p_hi
    v = ZA + ZB
    r1lo, r1k = wrap16(v)
    p_lo, p_hi = r1lo * ZC, r1k * ZC
    zprove("Z1.AM-L1: r1bus==a+b, r1lo==(a+b)%16, r1k==[a+b>=16], "
           "r1lo+16*r1k==a+b (§591+§600)",
           z3.And(v == ZA + ZB,
                  r1lo == z3.ZeroExt(12, z3.Extract(3, 0, v)),
                  r1k == z3.If(z3.UGT(v, z3.BitVecVal(15, 16)),
                               z3.BitVecVal(1, 16), z3.BitVecVal(0, 16)),
                  r1lo + 16 * r1k == ZA + ZB), "Z1")
    zprove("Z1.AM-comp: p_lo + 16*p_hi == (a+b)*c (§593 half products, "
           "readout T), ALL 4-bit a,b,c",
           p_lo + 16 * p_hi == (ZA + ZB) * ZC, "Z1")
    # SA/SS share layer 1: v = a+16-b (two's complement, nonneg in [1,31])
    v2 = ZA + z3.BitVecVal(16, 16) - ZB
    s_r1lo, s_r1k = wrap16(v2)
    zprove("Z1.SA-L1(=SS-L1): r1bus==a+15-b, r1lo==(a-b)%16, "
           "r1k==[a>=b] (§591 two's complement + §600 borrow)",
           z3.And(v2 - 1 == ZA + z3.BitVecVal(15, 16) - ZB,
                  s_r1lo == z3.ZeroExt(12, z3.Extract(3, 0, ZA - ZB)),
                  s_r1k == z3.If(z3.UGE(ZA, ZB), z3.BitVecVal(1, 16),
                                 z3.BitVecVal(0, 16))), "Z1")
    w = s_r1lo + ZC
    r2bus, k2 = wrap16(w)
    zprove("Z1.SA-comp: r2bus==(a-b+c)%16 and k2==[r1+c>=16], ALL 4-bit "
           "a,b,c (§591+§600 wrap on the stage-1 output)",
           z3.And(r2bus == z3.ZeroExt(12, z3.Extract(3, 0, ZA - ZB + ZC)),
                  k2 == z3.If(z3.UGT(w, z3.BitVecVal(15, 16)),
                              z3.BitVecVal(1, 16), z3.BitVecVal(0, 16)),
                  r2bus == z3.ZeroExt(12, z3.Extract(
                      3, 0, ZA + z3.BitVecVal(16, 16) - ZB + ZC))), "Z1")
    # XA: per-bit algebra in BV16 (recombine), then AND stage
    def bit16(x4, i):
        return z3.ZeroExt(15, z3.Extract(i, i, x4))

    xr1 = bvsum([(bit16(A4, i) + bit16(B4, i) - z3.BitVecVal(2, 16)
                  * (bit16(A4, i) & bit16(B4, i)))
                 << z3.BitVecVal(i, 16) for i in range(NB)], 16)
    zprove("Z1.XA-L1: sum_i 2^i*(a_i+b_i-2a_i*b_i) == (a^b) as BV16, "
           "ALL 4-bit a,b",
           xr1 == z3.ZeroExt(12, A4 ^ B4), "Z1")
    xout = bvsum([((bit16(A4, i) + bit16(B4, i) - z3.BitVecVal(2, 16)
                    * (bit16(A4, i) & bit16(B4, i))) & bit16(C4, i))
                 << z3.BitVecVal(i, 16) for i in range(NB)], 16)
    zprove("Z1.XA-comp: sum_i 2^i*(xorbit_i & c_i) == (a^b)&c, ALL 4-bit "
           "a,b,c",
           xout == z3.ZeroExt(12, (A4 ^ B4) & C4), "Z1")
    # SS: layer-1 as SA; stage 2 = §597 shift with the flag bit as gate
    A8, B8 = z3.ZeroExt(4, A4), z3.ZeroExt(4, B4)
    vs = A8 + z3.BitVecVal(16, 8) - B8
    ss_r1, _ = wrap8(vs)
    cb0 = z3.ZeroExt(7, z3.Extract(0, 0, C4))
    ss_out = ss_r1 + 15 * (ss_r1 * cb0)
    zprove("Z1.SS-L1: r1lo==(a-b)%16 in BV8 (same algebra as SA-L1)",
           ss_r1 == z3.ZeroExt(4, z3.Extract(3, 0, A4 - B4)), "Z1")
    zprove("Z1.SS-comp: r1 + 15*r1*(c&1) == if c==1 then r1<<4 else r1, "
           "ALL 4-bit a,b with c in {0,1}",
           ss_out == z3.If(cb0 == 1, ss_r1 << 4, ss_r1),
           "Z1", [z3.Or(C4 == 0, C4 == 1)])
    for cv in (0, 1):
        sub = z3.substitute(ss_out, (C4, z3.BitVecVal(cv, 4)))
        want = (z3.Concat(z3.Extract(3, 0, ss_r1), z3.BitVecVal(0, 4))
                if cv else ss_r1)
        zprove(f"Z1.SS-comp-c{cv}: flag c={cv} -> r2bus == "
               f"{'concat(r1,0000) = r1<<4' if cv else 'r1'} exactly",
               sub == want, "Z1")

    # ---- Z2: fp64 (IEEE-754 theory) — the fp bridge, unconditional.
    # Integer operands enter as BitVec -> toFP conversions (exact for
    # |i| < 2^31 << 2^53), which Z3's fp tactic handles far better than
    # Int->BV bridges.
    print("== Z2: fp64 lanes/bus/products (IEEE-754 theory; silu "
          "saturation itself is AXIOM P1)", flush=True)
    F = z3.RoundNearestTiesToEven()
    FPS = z3.FPSort(11, 53)

    def fpv(x):
        return z3.FPVal(x, FPS)

    def tof(x):                        # exact fp64 of a signed BV32 integer
        return z3.fpSignedToFP(F, x, FPS)

    Cb = z3.BitVec("Cb", 4)            # c in [0,15] as its natural BV4
    Cf = z3.fpUnsignedToFP(F, Cb, FPS)
    zprove("Z2.lane-gate: fl(fl(c/15)*15) == c for ALL c in [0,15] "
           "(the §593 gate lane /15 round-trip)",
           z3.fpMul(F, z3.fpDiv(F, Cf, fpv(15.0)), fpv(15.0)) == Cf, "Z2")
    zprove("Z2.lane-up: fl(fl(c/15)*15S) == c*S for ALL c in [0,15] "
           "(the §591 up lane, weight 15*S, S=1e6)",
           z3.fpMul(F, z3.fpDiv(F, Cf, fpv(15.0)), fpv(15.0e6))
           == z3.fpUnsignedToFP(F, z3.ZeroExt(28, Cb)
                                * z3.BitVecVal(1000000, 32), FPS), "Z2")
    # bus adds / SwiGLU products / down contributions are exact-integer
    # fp ops; the operands are the S-multiples the machines actually
    # produce, so the domains are their natural small bitvector ranges.
    U = z3.BitVec("U", 7)
    Vv = z3.BitVec("Vv", 7)

    def s32(x):
        return z3.SignExt(32 - x.size(), x)

    MULS = z3.BitVecVal(1000000, 32)
    zprove("Z2.bus-add: fl(S*u + S*v) == S*(u+v) EXACTLY for ALL "
           "integers u,v in [-46,46] (every pre-activation/bus sum; "
           "|S*(u+v)| <= 92e6 < 2^53, integer -> exact)",
           z3.fpAdd(F, tof(s32(U) * MULS), tof(s32(Vv) * MULS))
           == tof((s32(U) + s32(Vv)) * MULS),
           "Z2", [U >= -46, U <= 46, Vv >= -46, Vv <= 46])
    K6 = z3.BitVec("K6", 6)
    M6 = z3.BitVec("M6", 6)
    zprove("Z2.swiglu-mul: fl(S*k * m) == S*(k*m) EXACTLY for ALL k in "
           "[0,31], m in [0,16] (silu-saturated up value x gate value; "
           "|S*k*m| <= 496e6 < 2^53)",
           z3.fpMul(F, tof(s32(K6) * MULS), tof(s32(M6)))
           == tof(s32(K6) * s32(M6) * MULS),
           "Z2", [K6 >= 0, K6 <= 31, M6 >= 0, M6 <= 16])
    # the deployed down-projection constants w (machine2 write weights).
    # Value equality: Z3's fp == is BIT-exact, so -0.0 (the k=0 product
    # for w < 0) must be identified with +0.0 — semantically identical
    # (adding -0.0 is the identity on every residual bus; Part E measures
    # the resulting dust as exactly 0.0 over the full domain).
    def fpeq0(a, b):
        return z3.Or(a == b, z3.And(z3.fpIsZero(a), z3.fpIsZero(b)))

    ws = set()
    for key in ("AM", "SA", "XA", "SS"):
        for u in TwoMLPMachine(key).units:
            for _, w in u.writes:
                ws.add(float(w))
    conj = []
    for w in sorted(ws):
        d = z3.fpDiv(F, fpv(w), fpv(1.0e6))          # the stored W_down entry
        conj.append(z3.fpMul(F, d, fpv(1.0e6)) == fpv(w))
        conj.append(fpeq0(z3.fpMul(F, d, tof(s32(K6) * MULS)),
                          tof(s32(K6) * z3.BitVecVal(int(w), 32))))
    zprove("Z2.down-rt: fl(w/S)*S == w AND fl(fl(w/S)*(S*k)) == w*k "
           "(value-exact) for every deployed down constant w "
           f"(n={len(ws)}) and ALL k<=31 — the down contribution is the "
           "exact integer w*k",
           z3.And(*conj), "Z2", [K6 >= 0, K6 <= 31])

    OUT["z3"] = {
        "method": "validity by unsat (free constants + domain constraints; "
                  "Not(claim) unsat)",
        "axioms": [{
            "name": "P1 (silu saturation)",
            "statement": "silu(S*k) == S*k exactly for fp64 S*k, integer "
                         "k >= 1; silu(S*k) == -0.0 for k <= -1; "
                         "silu(0) == 0; S = 1e6",
            "status": "PROVED ELSEWHERE by exhaustion/analysis: "
                      "interp_proof.py L1 (sigma(1e6) == 1.0; the "
                      "transcendental boundary of INTERP_PROOF_COVERAGE)",
            "used_by": ["Z0.600-*", "Z1.* (ramp semantics)"]}],
        "lemmas": ZL,
        "tally": {"proven": sum(1 for z in ZL if z["proven"]),
                  "total": len(ZL)}}


def wrap8(v):
    r15 = ramp(v, z3.BitVecVal(15, 8))
    r16 = ramp(v, z3.BitVecVal(16, 8))
    return v - 16 * r15 + 16 * r16, r15 - r16


def main():
    torch.manual_seed(0)
    part_e()
    part_z()
    OUT["meta"] = {"script": __file__, "wall_s": round(time.time() - T0, 1),
                   "torch": torch.__version__, "z3": z3.get_version_string(),
                   "dtype": "float64",
                   "note": "machine2.validate n=5096 (AM/SA/XA) = the "
                           "complete 16^3=4096 domain + 1000 redundant "
                           "random draws; n=1512 (SS) = the complete "
                           "512 + 1000. Here the enumeration is the "
                           "complete domain only (nothing sampled)."}
    bad = [k for k, m in OUT["machines"].items()
           for nm, L in m["lemmas"].items() if L["status"] != "PROVEN"]
    un = [z["name"] for z in ZL if not z["proven"]]
    OUT["meta"]["all_exhaustion_lemmas_proven"] = not bad
    OUT["meta"]["failed_lemmas"] = bad + un
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, "proof_2mlp.json")
    with open(path, "w") as fh:
        json.dump(OUT, fh, indent=1, default=float)
    print(f"\n== SUMMARY: exhaustion "
          f"{'ALL PROVEN' if not bad else 'FAILURES: ' + str(bad)}; "
          f"Z3 {OUT['z3']['tally']['proven']}/{OUT['z3']['tally']['total']} "
          f"PROVEN" + (f"  NOT PROVEN: {un}" if un else ""), flush=True)
    print(f"[done] wall {OUT['meta']['wall_s']}s -> {path}", flush=True)
    return 0 if (not bad and not un) else 1


if __name__ == "__main__":
    sys.exit(main())
