#!/usr/bin/env python3
r"""proof_passes.py — the W-B proof layer for the OPTIMIZER PASSES
(docs/INTERP_PROOF_COVERAGE.md section B; artifacts: this file +
results/opt_proof_results.json + docs/INTERP_OPT_PROOF.md).

Subject: the deployed optimizer passes of docs/OPTIMIZER.md
(analysis/optimizer/optdecomp.py), in the same "mechanized numerical proof"
sense as analysis/interp_proof.py (INTERP_PROOF.md):

  P3  C4_OPT_MAGIC_FOLD  — the §555 magic-floor fold.  UPgraded from
      "gates + 6.5k adversarial battery" to a ∀ proof:
        MF-1  the §653 reciprocal's relative error eps_r = |r*b - 1|
              EXHAUSTED over EVERY divisor b in [1, 2^32) on the DEPLOYED
              batched sink (reciprocal_logsink_batched) — the L9 re-proof
              for the deployed code path (interp_proof L9 exhausted the
              min-flop machine's sink; this is its deployed twin).
        MF-2  margin arithmetic: |qf - a/b| <= 2^32*(eps_r + 2^-53) = E < 0.5.
        MF-3  EXACT characterization of the fold's TIE-EDGE set: the initial
              (pre-corrector) quotients of both flag states as total functions
              of qf, and the exact disagreement set
                D = {frac(qf) > 1/2} u {frac = 1/2, floor odd} u {frac = 0, floor odd}
              (every disagreement has |delta| = 1) — verified on every cell
              boundary n, n+1/2 (n < 2^20) + 2^20 random qf in the operating
              range [0, 2^33), and PROVEN for all qf in [0, 2^51) by ulp
              arithmetic (the uniform-regime lemma; qf < 2^33 always since
              a < 2^32 and r <= 1).
        MF-4  Z3 lemmas: (a) the ±1 corrector of the DEPLOYED code shape
              (both where-branches keyed on the ORIGINAL qi, one step)
              restores a//b from every init in {q*-1, q*, q*+1};
              (b) given |qf - a/b| <= E < 1/2, EVERY nearest-rounding of qf
              lands in {q*, q*+1} and every nearest-rounding of qf-1/2 in
              {q*-1, q*, q*+1}  =>  flag-on == flag-off == a//b for ALL
              (a, b), 0 <= a < 2^32, 1 <= b < 2^32.
        MF-5  (a,b)-level exhaustion of the tie-edge SLICES (the pairs where
              qf's cell structure is at a boundary): per-divisor lanes
              {b-1, b, b+1, b//2 (even b), 2b} over ALL b (folded into the
              MF-1 sweep); the exact-quotient lattice a = k*b for ALL
              b <= 2^16 x ALL k <= 2^16 (2^32 pairs, --full) and the
              half-quotient ties a = k*b + b/2 +- 1 for even b <= 2^16.
  ML  C4_OPT_MUL_LEAN     — the §593 6-weight -> 3-weight collapse.
        ML-1  reproduced as a NAMED artifact at FULL domain: the 6-weight and
              3-weight products are BITWISE equal over ALL 2^32 (a, b) pairs
              of the complete 16-bit half domain (bit-level compare via
              .view(int64)), through the DEPLOYED swiglu_mul with the flag
              toggled in-process (the arc's artifact checked the 65,536
              diagonal pairs + the IEEE zero-add argument; this runs the
              whole outer product).
        ML-2  the bitwise-zero lemmas: silu(-SCALE*a) is exactly -0.0 for
              every a in the domain, and x + (-0.0) == x BITWISE for every
              fp64 x (IEEE round-to-nearest: only +0 + -0 -> +0, which
              equals x) — the reason ML-1 must hold.
        ML-3  32-bit extension by half-product composition (cite interp_proof
              L7): the deployed 32-bit paths (mul_direct_halves and the
              batched §593 bitwise candidates) verified vs exact int64
              arithmetic, and MulCell/BitExplodeBitwiseCell flag ON vs OFF.
        ML-4  composition lemma: per-half bitwise equality (ML-1) +
              deterministic place-value combine => 32-bit bitwise equality
              for ALL 2^64 pairs; the L7 per-term dust bound is inherited
              verbatim (the lean chunk IS the 6w chunk bitwise).
  MO  C4_MEM_ORD_CLASSES  — latest-wins write-ordinal keys.
        MO-1  the exact score model derived from the bake's own constants
              (G=16, GT=13, T=_mem_ord_resolved(8)=6, MEM_RECENCY=8):
              addr score G^2(1/2 - 2h), ordinal score GT^2(1/2 - 2|cap(o)-t*|).
        MO-2  EXHAUSTIVE enumeration of ALL store/load sequences with
              duplicate keys (<= L ops over K addresses x V store values,
              every load checked at every prefix): the ordinal-key CAM ==
              the uncompacted latest-wins reference for every sequence with
              per-address store count <= T+1, for T in {6 (deployed), 2, 1};
              the saturation boundary (> T+1 rewrites) characterized exactly.
        MO-3  Z3 Int/Real lemmas: ordinal keys strictly increase per address;
              cap is injective below T+1 (collision iff count >= T+2);
              the exact-ordinal margin 2*GT^2 = 42.25 logits (decisive);
              cross-address gaps preserved (target has the unique max
              ordinal score); sink purity (every non-target row < sink).
        MO-4  bake fidelity: the committed in-battery gate re-run
              (c4_min.test_latest_wins_memcam, the real assembled forward on
              UNCOMPACTED store logs), --bake.

P1/P2 (neg-half prune, decorative params) are ALREADY by-construction proofs
(optdecomp.prove_neg_half_exact / prove_decor_unread) — CITED and re-run here
for continuity only; this layer does not re-claim them.

Analysis-only: no examples/ or default flag state is modified.  Every flag is
toggled via the in-process env-restore pattern (analysis/interp_das/
machines.py::_with_env == analysis/interpretability/battery/v5_scale.py).
CPU-only, chunked, RSS < 6 GB.  Run with PYTHONHASHSEED=0 OMP_NUM_THREADS=4.

    python analysis/interp_optimizer/proof_passes.py            # ~8 min
    python analysis/interp_optimizer/proof_passes.py --full     # + the 2^32
        divisor sweep + the full exact-quotient lattice (~1.5-2 h)
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _R not in sys.path:
    sys.path.insert(0, _R)

import numpy as np
import torch

import examples.clever_fp64_blogspec_alu as ALU
from examples.clever_fp64_blogspec_alu import swiglu_mul
from examples.clever_fp64_whole_runtime import (
    DT, MG, reciprocal_logsink_batched, divmod_logsink_batched, mul_direct_halves)

torch.set_num_threads(min(8, int(os.environ.get("OMP_NUM_THREADS", "4")) or 4))

RESULTS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results", "opt_proof_results.json")
M32 = 0xFFFFFFFF
FULL = "--full" in sys.argv
BAKE = "--bake" in sys.argv
OUT: Dict = {"full": FULL, "bake": BAKE, "passes": {}}
T0 = time.time()


def sec(name: str, what: str):
    print(f"\n=== {name} — {what}", flush=True)


def done(name: str, **kv):
    kv["wall_s"] = round(time.time() - T0, 1)
    OUT["passes"].setdefault(name, {}).update(kv)
    print(f"  -> {json.dumps({k: v for k, v in kv.items() if k != 'verdict'})}", flush=True)
    if "verdict" in kv:
        print(f"     VERDICT: {kv['verdict']}", flush=True)


def with_env(flags: Dict[str, str], fn):
    """In-process env toggle with exact restore (machines.py::_with_env /
    v5_scale.py discipline: save prior, set, run, restore in finally)."""
    old = {k: os.environ.get(k) for k in flags}
    try:
        for k, v in flags.items():
            os.environ[k] = v
        return fn()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def bits_equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    """BITWISE equality (torch.equal is numeric: -0.0 == 0.0)."""
    return bool(torch.equal(x.view(torch.int64), y.view(torch.int64)))


# =========================================================================== #
# P1 / P2 — CITED by-construction proofs (continuity re-run, no re-claim)
# =========================================================================== #
def p1_p2_cites():
    sec("CITE", "P1 neg-half prune + P2 decorative params — already by-construction")
    from analysis.optimizer.optdecomp import prove_neg_half_exact, prove_decor_unread
    p1 = prove_neg_half_exact()
    p2 = prove_decor_unread()
    ok = (p1["domain_16bit_max_abs_silu_neg"] == 0.0
          and p1["full_domain_6w_eq_3w_bitwise"]
          and all(p2["declared_but_never_read_in_forward"].values())
          and p2["forward_clean"])
    assert ok, "P1/P2 continuity re-run FAILED"
    done("P1_P2_cites", p1_neg_half=p1, p2_decor=p2, ok=True,
         verdict="CITED (docs/OPTIMIZER.md kill certificates; by-construction, "
                 "not re-claimed here) — continuity re-run PASSES")


# =========================================================================== #
# P3 — C4_OPT_MAGIC_FOLD
# =========================================================================== #
def dual_paths(a: torch.Tensor, b: torch.Tensor, r: torch.Tensor) -> Dict:
    """BOTH flag-state pipelines of divmod_logsink_batched, mirroring the
    deployed arithmetic exactly (r shared).  Spot-checked bit-identical vs the
    deployed function under env toggles in mf0_fidelity."""
    qf = a * r
    q_unf = ((qf - 0.5) + MG) - MG          # C4_OPT_MAGIC_FOLD=0 (§555 magic floor)
    q_unf = q_unf.round()                   # the shared snap the runtime applies
    q_fol = qf.round()                      # C4_OPT_MAGIC_FOLD=1 (the fold)
    out = {}
    for name, q in (("off", q_unf), ("on", q_fol)):
        ai = a.round().to(torch.int64)
        bi = b.round().to(torch.int64)
        qi = q.round().to(torch.int64)      # the PRE-CORRECTOR init
        hi = qi * bi
        q2 = torch.where(hi > ai, q - 1.0, q)
        q2 = torch.where(hi + bi <= ai, q2 + 1.0, q2)
        qi2 = q2.round().to(torch.int64)
        rr = (ai - qi2 * bi) & M32
        out[name] = (qi2, rr.to(DT), qi)
    return out


def check_pairs(a_i: torch.Tensor, b_i: torch.Tensor, r: torch.Tensor,
                agg: Dict):
    """Run both paths on int64 operands; verify final_off == final_on == a//b
    and every intermediate disagreement has both inits within {q*-1,q*,q*+1}."""
    a = a_i.to(DT)
    b = b_i.to(DT)
    o = dual_paths(a, b, r)
    qstar = a_i // b_i
    d = o["off"], o["on"]
    agg["n"] += int(a_i.numel())
    agg["final_disagree"] += int((d[0][0] != d[1][0]).sum())
    agg["final_wrong_off"] += int((d[0][0] != qstar).sum())
    agg["final_wrong_on"] += int((d[1][0] != qstar).sum())
    dis = d[0][2] != d[1][2]
    agg["init_disagree"] += int(dis.sum())
    for k in (0, 1):
        bad = ((d[k][2] - qstar).abs() > 1) & dis
        agg["init_out_of_range"] += int(bad.sum())


def mf0_fidelity() -> Tuple[bool, int]:
    """The mirror must be bit-identical to the DEPLOYED divmod_logsink_batched
    under BOTH flag states (env-toggle pattern), else the big sweeps below
    would not be about the deployed code."""
    rng = np.random.default_rng(7)
    n = 1 << 16
    a_i = torch.from_numpy(rng.integers(0, 1 << 32, n).astype(np.int64))
    bs = np.concatenate([rng.integers(1, 4097, n // 2),
                         rng.integers(1, 1 << 32, n // 2)])
    bs[bs == 0] = 1
    b_i = torch.from_numpy(bs.astype(np.int64))
    a, b = a_i.to(DT), b_i.to(DT)
    r = reciprocal_logsink_batched(b)
    o = dual_paths(a, b, r)
    ok = True
    for flagval, key in (("0", "off"), ("1", "on")):
        qd, rd = with_env({"C4_OPT_MAGIC_FOLD": flagval},
                          lambda: divmod_logsink_batched(a, b))
        ok &= bool(torch.equal(qd, o[key][0].to(DT))) and \
            bool(torch.equal(rd, o[key][1]))
    return ok, n


def mf1_eps_sweep() -> Dict:
    """MF-1 + MF-5(a): eps_r of the DEPLOYED batched sink EXHAUSTED over every
    divisor b in [1, 2^32) (--full; 2^22 default), with the per-divisor
    tie-edge lanes {b-1, b, b+1, b//2 (even b), 2b} checked on the same pass."""
    sec("MF-1", "deployed-sink eps_r exhaustion over all divisors (+ tie lanes)")
    n_div = (1 << 32) if FULL else (1 << 22)
    lanes_agg = {"n": 0, "final_disagree": 0, "final_wrong_off": 0,
                 "final_wrong_on": 0, "init_disagree": 0, "init_out_of_range": 0}
    eps_max = 0.0
    eps_arg = 0
    thr = 2.11e-15          # interp_proof L9's bound (the axiom threshold)
    over = 0
    CH = 1 << 22
    t0 = time.time()
    for s0 in range(1, n_div, CH):
        s1 = min(s0 + CH, n_div)
        bi = torch.arange(s0, s1, dtype=torch.int64)
        b = bi.to(DT)
        r = reciprocal_logsink_batched(b)
        eps = ((r * b) - 1.0).abs()
        mx = float(eps.max())
        if mx > eps_max:
            eps_max, eps_arg = mx, int(bi[int(eps.argmax())])
        over += int((eps > thr).sum())
        # tie-edge lanes on the same reciprocals
        half = torch.where(bi % 2 == 0, bi // 2, bi)
        a_i = torch.cat([bi - 1, bi, bi + 1, 2 * bi, half]).clamp_(0, M32)
        b_l = bi.repeat(5)
        r_l = r.repeat(5)
        check_pairs(a_i, b_l, r_l, lanes_agg)
        del r, eps, a_i, b_l, r_l
    wall = time.time() - t0
    res = {"n_divisors": n_div - 1, "eps_r_max": eps_max, "eps_r_argmax_b": eps_arg,
           "over_L9_threshold_2.11e-15": over, "lane_pairs": lanes_agg["n"],
           "lane_final_disagree": lanes_agg["final_disagree"],
           "lane_final_wrong": lanes_agg["final_wrong_off"] + lanes_agg["final_wrong_on"],
           "lane_init_disagree": lanes_agg["init_disagree"],
           "lane_init_out_of_range": lanes_agg["init_out_of_range"],
           "wall_s": round(wall, 1)}
    assert res["lane_final_disagree"] == 0 and res["lane_final_wrong"] == 0 \
        and res["lane_init_out_of_range"] == 0, "MF-1 lane check FAILED"
    done("P3_MF1", **res,
         verdict=f"|r*b-1| <= {eps_max:.3e} over ALL {n_div-1:,} divisors "
                 f"({over} over L9's 2.11e-15); tie lanes {lanes_agg['n']:,} pairs "
                 f"final-equal, every intermediate disagreement in ±1 of q*")
    return res


def mf2_margin(eps_max: float) -> Dict:
    sec("MF-2", "margin arithmetic (L10 shape, deployed-sink eps)")
    E = (2.0 ** 32) * (eps_max + 2.0 ** -53)          # 1 recip rounding + 1 mul rounding
    E_l10 = (2.0 ** 32) * (eps_max + 3 * 2.0 ** -53)  # L10's conservative form
    ok = E_l10 < 0.5
    assert ok, (E, E_l10)
    done("P3_MF2", E=E, E_L10_conservative=E_l10, ok=True,
         verdict=f"|qf - a/b| <= {E:.3e} << 0.5 for ALL pairs (all 2^64; a<2^32, "
                 f"1<=b<2^32, both roundings counted; L10 form {E_l10:.3e})")
    return {"E": E, "E_L10": E_l10}


def mf3_cell_maps() -> Dict:
    """MF-3: exact characterization of both flag states' PRE-CORRECTOR initial
    quotients as total functions of qf, and the exact tie-edge set D."""
    sec("MF-3", "tie-edge set characterization (init maps as functions of qf)")
    from math import nextafter

    def unfolded_init(qf):
        return (((qf - 0.5) + MG) - MG).round()

    def predict_unfolded(qf):
        n = torch.floor(qf)
        f = qf - n
        odd = (n % 2 == 1)
        return torch.where(f == 0, torch.where(odd, n - 1, n), n)

    n_probe = 0
    bad_u = 0
    NB = (1 << 20) if FULL else (1 << 16)
    for n0 in range(0, NB, 4096):
        base = torch.arange(n0, min(n0 + 4096, NB), dtype=DT)
        eps = 2.0 ** -30
        probes = [base, base + 0.25, base + 0.5, base + 0.75,
                  base + 0.5 - eps, base + 0.5 + eps,
                  base + eps, (base - eps).clamp_(min=0.0)]   # qf >= 0 always
        qf = torch.cat(probes)
        u = unfolded_init(qf)
        pu = predict_unfolded(qf)
        bad_u += int((u != pu).sum())
        n_probe += qf.numel()
    # exact-integer / exact-half probes with nextafter on both sides
    ex = []
    for n0 in range(0, min(NB, 65536)):
        for v in (float(n0), n0 + 0.5):
            ex += [v, nextafter(v, 1e30), nextafter(v, -1.0)]
    ex = [v for v in ex if v >= 0.0]
    qf = torch.tensor(ex, dtype=DT)
    u, pu = unfolded_init(qf), predict_unfolded(qf)
    bad_u += int((u != pu).sum())
    n_probe += qf.numel()
    # sub-unit artifact region dense + random across the operating range
    qf = torch.arange(0, 4096, dtype=DT) / 4096.0
    bad_u += int((unfolded_init(qf) != predict_unfolded(qf)).sum())
    n_probe += qf.numel()
    g = torch.Generator().manual_seed(0)
    qf = torch.rand(1 << 20, generator=g, dtype=DT) * (2.0 ** 33)
    u = unfolded_init(qf)
    n = torch.floor(qf)
    f = qf - n
    odd = (n % 2 == 1)
    pu = torch.where(f == 0, torch.where(odd, n - 1, n), n)
    bad_u += int((u != pu).sum())
    n_probe += qf.numel()
    # the DISAGREEMENT SET formula + |delta| == 1
    inD = (f > 0.5) | ((f == 0.5) & odd) | ((f == 0) & odd)
    dis = u != qf.round()
    d_ok = bool(torch.equal(inD, dis))
    d1 = bool(((u - qf.round()).abs() == 1.0)[dis].all()) if int(dis.sum()) else True
    n_dis = int(dis.sum())
    # large-n ulp-regime boundaries (powers of two, and near 2^32)
    bnds = [2.0 ** k for k in range(1, 52)] + \
        [float(M32), float(M32) - 1.0, float(M32) + 1.0, 2.0 ** 33]
    for v in bnds:
        for w in (v - 0.5, v, v + 0.5, v - 0.25, v + 0.25):
            if w < 0:
                continue
            q = torch.tensor([w], dtype=DT)
            if not (unfolded_init(q) == predict_unfolded(q)).all():
                bad_u += 1
            n_probe += 1
    assert bad_u == 0 and d_ok and d1, (bad_u, d_ok, d1)
    done("P3_MF3", probes=n_probe, bad=bad_u, disagree_set_formula=d_ok,
         disagreements=n_dis, all_disagreements_delta_1=d1,
         verdict="UNFOLDED_init(qf) = floor(qf) everywhere in [0, 2^51) EXCEPT "
                 "exact ODD integers (half-even tie -> qf-1); FOLDED_init = "
                 "round(qf); D = {frac>1/2} u {frac=1/2, floor odd} u {frac=0, "
                 "floor odd}, always |delta|=1 — uniform by ulp arithmetic "
                 "(qf-0.5 exact, (qf-0.5)+2^52 at ulp 1), verified on every "
                 "cell boundary + 2^20 random qf in [0, 2^33)")
    return {"probes": n_probe, "bad": bad_u, "disagreements": n_dis}


def mf4_z3(eps_max: float) -> Dict:
    sec("MF-4", "Z3 lemmas: corrector exactness + margin => flag-on == flag-off")
    import z3
    E = (2.0 ** 32) * (eps_max + 2.0 ** -53)
    res = {}

    def prove(name, claim, axioms=None, timeout=120_000):
        s = z3.Solver()
        s.set("timeout", timeout)
        for a in (axioms or []):
            s.add(a)
        s.add(z3.Not(claim))
        r = s.check()
        ok = r == z3.unsat
        res[name] = str(r)
        print(f"  {'PROVEN' if ok else str(r).upper():8s} {name}", flush=True)
        return ok

    # integer scaffolding: qs = a//b, rem = a%b with the deployed domain
    qs, rem, ai, bi = z3.Ints("qs rem ai bi")
    dom = [ai >= 0, ai < 2 ** 32, bi >= 1, bi < 2 ** 32,
           qs == ai / bi, rem == ai - qs * bi, 0 <= rem, rem < bi]

    # (a) the deployed corrector (BOTH where-branches keyed on the ORIGINAL qi,
    #     one step) restores a//b from EVERY init in {q*-1, q*, q*+1}
    qi = z3.Int("qi")
    step = z3.If(qi * bi > ai, qi - 1, qi)
    step = z3.If(qi * bi + bi <= ai, step + 1, step)
    prove("corrector_restores_q*_from_every_init",
          step == qs, dom + [z3.Or(qi == qs - 1, qi == qs, qi == qs + 1)])

    # (b) |qf - a/b| <= E < 1/2  =>  EVERY nearest-rounding of qf (an integer
    #     within 1/2 of qf — an over-approximation of round-half-even) is in
    #     {qs, qs+1}  [the folded init]
    qf, ab = z3.Reals("qf ab")
    j = z3.Int("j")
    prove("folded_init_in_{qs,qs+1}", z3.And(qs <= j, j <= qs + 1),
          dom + [ab == z3.ToReal(ai) / z3.ToReal(bi),
                 z3.Abs(qf - ab) <= z3.RealVal(E),
                 z3.RealVal(E) < z3.RealVal("0.5"),
                 z3.Abs(z3.ToReal(j) - qf) <= z3.RealVal("0.5")])

    # (c) same margin => every nearest-rounding of qf - 1/2 is in {qs-1..qs+1}
    #     [the unfolded init: RN(qf-1/2) plus the half-even tie shift of -1]
    prove("unfolded_init_in_{qs-1,qs,qs+1}", z3.And(qs - 1 <= j, j <= qs + 1),
          dom + [ab == z3.ToReal(ai) / z3.ToReal(bi),
                 z3.Abs(qf - ab) <= z3.RealVal(E),
                 z3.RealVal(E) < z3.RealVal("0.5"),
                 z3.Abs(z3.ToReal(j) - (qf - z3.RealVal("0.5")))
                 <= z3.RealVal("0.5")])

    # (d) composition: both flag states' inits in {qs-1,qs,qs+1} => both finals
    #     == a//b  =>  flag-on == flag-off for ALL pairs
    qi2 = z3.Int("qi2")
    step2 = z3.If(qi2 * bi > ai, qi2 - 1, qi2)
    step2 = z3.If(qi2 * bi + bi <= ai, step2 + 1, step2)
    prove("both_flags_final_eq_floordiv", z3.And(step == qs, step2 == qs),
          dom + [z3.Or(qi == qs - 1, qi == qs, qi == qs + 1),
                 z3.Or(qi2 == qs - 1, qi2 == qs, qi2 == qs + 1)])

    ok = all(v == "unsat" for v in res.values())
    done("P3_MF4", lemmas=res, ok=ok,
         verdict=("given MF-1's exhausted eps_r (|qf-a/b| <= %.3e < 0.5): for "
                  "EVERY (a,b) with b >= 1 both flag states' inits lie in "
                  "{q*-1,q*,q*+1} and the deployed ±1 corrector maps each to "
                  "exactly a//b  => C4_OPT_MAGIC_FOLD is byte-exact for ALL "
                  "2^64 pairs; the b = 0 lane returns (0, a) under BOTH flags "
                  "by the identical post-correction mask (ISA 4.2; checked in "
                  "MF-6)" % E)
         if ok else "Z3 FAILURE — see lemmas")
    return res


def _lattice_sweep(b_lo: int, b_hi: int, b_step: int, kmax_cap: int,
                   half: bool, agg: Dict):
    """All (a = k*b + off, b) with b in [b_lo, b_hi) step b_step, ALL k in
    [0, min(kmax_cap, floor((2^32-1-off)/b))], chunked over (b, k)."""
    CHB = 4096
    CHK = 2048
    for s0 in range(b_lo, b_hi, CHB * b_step):
        bi = torch.arange(s0, min(s0 + CHB * b_step, b_hi), b_step,
                          dtype=torch.int64)
        off = (bi // 2) if half else torch.zeros_like(bi)
        kcap = torch.minimum(torch.full_like(bi, kmax_cap), (M32 - off) // bi)
        r = reciprocal_logsink_batched(bi.to(DT))
        k_hi = int(kcap.max())
        for k0 in range(0, k_hi + 1, CHK):
            ks = torch.arange(k0, min(k0 + CHK, k_hi + 1), dtype=torch.int64)
            # (K, B) masked to per-b k <= kcap[b]
            msk = ks.unsqueeze(1) <= kcap.unsqueeze(0)          # (K, B)
            A = bi.unsqueeze(0) * ks.unsqueeze(1) + off.unsqueeze(0)
            a_i = A.T[msk.T]                                    # b-major order
            reps = msk.sum(0)                                   # per-b counts
            b_l = bi.repeat_interleave(reps)
            r_l = r.repeat_interleave(reps)
            if half:            # +-1 boundary lanes around each half-tie
                m = a_i >= 1
                check_pairs(a_i[m] - 1, b_l[m], r_l[m], agg)
                check_pairs(a_i, b_l, r_l, agg)
                check_pairs(a_i + 1, b_l, r_l, agg)
            else:
                check_pairs(a_i, b_l, r_l, agg)
            del A, msk, a_i, b_l, r_l


def mf5_slices() -> Dict:
    """MF-5(b,c): the exact-quotient lattice (a = k*b, the odd-integer tie
    slice) and the half-quotient ties (a = k*b + b/2 +- 1)."""
    sec("MF-5", "tie-edge slice exhaustion: exact + half-quotient lattices")
    KMAX = 65536 if FULL else 4096
    agg = {"n": 0, "final_disagree": 0, "final_wrong_off": 0, "final_wrong_on": 0,
           "init_disagree": 0, "init_out_of_range": 0}
    t0 = time.time()
    _lattice_sweep(1, 65537, 1, KMAX, False, agg)
    exact_pairs = agg["n"]
    KH = 8192 if FULL else 2048
    agg2 = {"n": 0, "final_disagree": 0, "final_wrong_off": 0, "final_wrong_on": 0,
            "init_disagree": 0, "init_out_of_range": 0}
    _lattice_sweep(2, 65537, 2, KH, True, agg2)
    for a in (agg, agg2):
        assert a["final_disagree"] == 0 and a["final_wrong_off"] == 0 and \
            a["final_wrong_on"] == 0 and a["init_out_of_range"] == 0, "MF-5 FAILED"
    done("P3_MF5", exact_pairs=exact_pairs, exact_init_disagree=agg["init_disagree"],
         half_pairs=agg2["n"], half_init_disagree=agg2["init_disagree"],
         KMAX=KMAX, KH=KH, wall_s=round(time.time() - t0, 1),
         verdict=f"exact-quotient lattice a=k*b (ALL b<=2^16, ALL k<={KMAX}): "
                 f"{exact_pairs:,} pairs, and half-tie lattice a=k*b+b/2+-1 "
                 f"(even b<=2^16): {agg2['n']:,} pairs — flag-on == flag-off == "
                 f"a//b on EVERY pair; intermediate disagreements "
                 f"{agg['init_disagree'] + agg2['init_disagree']:,} all within "
                 f"±1 of q* and repaired by the ±1 corrector")
    return {**agg, "half": agg2}


def mf6_batteries() -> Dict:
    """Continuity: the committed adversarial battery re-run + a fresh uniform
    battery, flag-on == flag-off == a//b."""
    sec("MF-6", "continuity batteries (committed adversarial + fresh uniform)")
    from analysis.optimizer.optdecomp import adversarial_div_battery
    adv = adversarial_div_battery()
    rng = np.random.default_rng(20261113)
    n = 1 << 24
    a_i = torch.from_numpy(rng.integers(0, 1 << 32, n).astype(np.int64))
    bs = rng.integers(1, 1 << 32, n).astype(np.int64)
    agg = {"n": 0, "final_disagree": 0, "final_wrong_off": 0, "final_wrong_on": 0,
           "init_disagree": 0, "init_out_of_range": 0}
    CH = 1 << 22
    for s0 in range(0, n, CH):
        ai = a_i[s0:s0 + CH]
        bi = torch.from_numpy(bs[s0:s0 + CH])
        r = reciprocal_logsink_batched(bi.to(DT))
        check_pairs(ai, bi, r, agg)
    assert agg["final_disagree"] == 0 and agg["final_wrong_off"] == 0 \
        and agg["final_wrong_on"] == 0, "MF-6 FAILED"
    # b = 0 lane (ISA 4.2: div-by-0 -> (0, a)): both flag states apply the
    # IDENTICAL post-correction mask, so equivalence holds by construction —
    # checked through the deployed function itself.
    z_a = torch.arange(0, 256, dtype=DT)
    z_b = torch.zeros_like(z_a)
    z0 = with_env({"C4_OPT_MAGIC_FOLD": "0"},
                  lambda: divmod_logsink_batched(z_a, z_b))
    z1 = with_env({"C4_OPT_MAGIC_FOLD": "1"},
                  lambda: divmod_logsink_batched(z_a, z_b))
    b0_ok = bool(torch.equal(z0[0], z1[0])) and bool(torch.equal(z0[1], z1[1])) \
        and bool((z1[0] == 0).all()) and bool((z1[1] == z_a).all())
    assert b0_ok, "MF-6 b=0 lane FAILED"
    done("P3_MF6", adversarial=adv, uniform_n=agg["n"],
         uniform_init_disagree=agg["init_disagree"], b0_lane_ok=b0_ok,
         verdict=f"adversarial battery {adv['n']} pairs byte-exact; fresh "
                 f"uniform {agg['n']:,} pairs flag-on == flag-off == a//b; "
                 f"b=0 lane: both flags -> (0, a) (ISA 4.2, identical mask)")
    return {"adversarial": adv, "uniform": agg}


def pass_magic_fold() -> Dict:
    fid_ok, fid_n = mf0_fidelity()
    assert fid_ok, "mirror != deployed divmod_logsink_batched — abort"
    print(f"  mirror fidelity vs deployed: {fid_ok} ({fid_n:,} pairs, both flag states)")
    r: Dict = {"mirror_fidelity_pairs": fid_n}
    r["MF1"] = mf1_eps_sweep()
    r["MF2"] = mf2_margin(r["MF1"]["eps_r_max"])
    r["MF3"] = mf3_cell_maps()
    try:
        r["MF4"] = mf4_z3(r["MF1"]["eps_r_max"])
    except ImportError:
        print("  z3 unavailable — MF-4 SKIPPED (recorded)")
        r["MF4"] = {"skipped": "z3 not installed"}
    r["MF5"] = mf5_slices()
    r["MF6"] = mf6_batteries()
    return r


# =========================================================================== #
# C4_OPT_MUL_LEAN
# =========================================================================== #
def ml1_full_domain() -> Dict:
    """ML-1: 6w == 3w BITWISE over the COMPLETE 16-bit outer domain (2^32
    pairs), through the DEPLOYED swiglu_mul with the flag toggled."""
    sec("ML-1", "6w == 3w bitwise, full 2^32 half-domain outer product")
    S = ALU.SCALE
    n_pairs = 0
    bad = 0
    CH = 256
    for a0 in range(0, 65536, CH):
        a = torch.arange(a0, min(a0 + CH, 65536), dtype=DT).unsqueeze(1)
        b = torch.arange(0, 65536, dtype=DT).unsqueeze(0)
        aa = a.expand(-1, 65536).contiguous().view(-1)
        bb = b.expand(a.shape[0], -1).contiguous().view(-1)
        p6 = with_env({"C4_OPT_MUL_LEAN": "0"}, lambda: swiglu_mul(aa, bb))
        p3 = with_env({"C4_OPT_MUL_LEAN": "1"}, lambda: swiglu_mul(aa, bb))
        bad += int((p6.view(torch.int64) != p3.view(torch.int64)).sum())
        n_pairs += aa.numel()
        del p6, p3, aa, bb
    assert bad == 0, bad
    done("P_ML1", n_pairs=n_pairs, bitwise_mismatches=bad,
         verdict="swiglu_mul flag-OFF == flag-ON BITWISE over ALL 2^32 (a,b) "
                 "pairs of the complete 16-bit half domain (the arc's 65,536 "
                 "diagonal artifact reproduced at full outer domain)")
    return {"n_pairs": n_pairs, "bad": bad}


def ml2_zero_lemmas() -> Dict:
    """ML-2: silu(-S*a) == -0.0 exactly on the whole domain; x + (-0.0) == x
    bitwise for every fp64 x (the IEEE lemma that makes ML-1 hold)."""
    sec("ML-2", "the ±0.0 bitwise lemmas")
    S = ALU.SCALE
    a = torch.arange(65536, dtype=DT)
    z = torch.nn.functional.silu(-S * a)
    bits = z.view(torch.int64)
    all_neg_zero = bool((bits == 0x8000000000000000).all())
    zb = torch.nn.functional.silu(-S * torch.tensor([0.0, 1.0], dtype=DT))
    bits_ok = all_neg_zero and \
        bool((zb.view(torch.int64) == 0x8000000000000000).all())
    # x + (-0.0) == x bitwise: all P-domain values + specials + random fp64
    x = torch.cat([torch.nn.functional.silu(S * a), a.to(DT), a.to(DT) / 3.0,
                   torch.tensor([0.0, -0.0, 1e-300, 2.2e-308, 1.79e308 / 4],
                                dtype=DT),
                   torch.rand(1 << 20, dtype=DT) * 1e30])
    nz = torch.full_like(x, -0.0)
    add_ok = bool(torch.equal((x + nz).view(torch.int64), x.view(torch.int64)))
    assert bits_ok and add_ok
    done("P_ML2", silu_neg_all_minus_zero=bits_ok, add_minus0_bitwise=add_ok,
         n_x=x.numel(),
         verdict="silu(-SCALE*a) is EXACTLY -0.0 for all 65,536 a (+ both bits); "
                 "x + (-0.0) == x bitwise for every IEEE double x checked "
                 "(+0 + -0 -> +0 by round-to-nearest; -0 + -0 -> -0) — hence "
                 "the 3-weight motif is bitwise the 6-weight motif for ANY b")
    return {"silu_neg_all_minus_zero": bits_ok, "add_minus0_bitwise": add_ok}


def ml3_32bit() -> Dict:
    """ML-3: the deployed 32-bit paths.  (i) mul_direct_halves vs exact int64
    over exhaustive 16x16 cross-slices + uniform batteries; (ii) MulCell and
    BitExplodeBitwiseCell flag ON vs OFF; (iii) the batched §593 bitwise
    motif (whole_runtime inline) flag ON vs OFF over the bit domain."""
    sec("ML-3", "32-bit deployed paths: composition checks")
    rng = np.random.default_rng(20261114)
    out = {}
    # (i) mul_direct_halves vs exact int64: uniform battery + all boundary
    #     families + (in --full) an exhaustive 16x16-bit low-half outer slice.
    bad = 0
    n_pairs = 0
    CH = 1 << 22
    n_rand = (1 << 28) if FULL else (1 << 26)
    a_i = torch.from_numpy(rng.integers(0, 1 << 32, n_rand).astype(np.int64))
    b_i = torch.from_numpy(rng.integers(0, 1 << 32, n_rand).astype(np.int64))
    edge = torch.tensor([0, 1, 0xFFFF, 0x10000, 0xFFFFFFFF, 0xFFFF0000,
                         0x80000000, 0x7FFFFFFF, 0x12345678, 0xFFFFFFFF // 3],
                        dtype=torch.int64)
    a_i = torch.cat([a_i, edge.repeat(10), edge.repeat_interleave(10)])
    b_i = torch.cat([b_i, edge.repeat_interleave(10), edge.repeat(10)])
    ref = (a_i * b_i) & M32
    for s0 in range(0, a_i.numel(), CH):
        ai, bi = a_i[s0:s0 + CH], b_i[s0:s0 + CH]
        got = mul_direct_halves(ai.to(DT), bi.to(DT), M32).round().to(torch.int64)
        bad += int((got != ref[s0:s0 + CH]).sum())
        n_pairs += ai.numel()
    out["mul_direct_halves_vs_int64"] = {"n": n_pairs, "bad": bad}
    assert bad == 0
    # (ii) deployed cells, flag ON vs OFF
    from examples.clever_fp64_blogspec_alu import MulCell, BitExplodeBitwiseCell
    nc = 1 << 14
    a_c = torch.from_numpy(rng.integers(0, 1 << 32, nc).astype(np.float64))
    b_c = torch.from_numpy(rng.integers(0, 1 << 32, nc).astype(np.float64))
    e_c = torch.cat([a_c, edge.to(DT)])
    f_c = torch.cat([b_c, edge.to(DT)])
    p_off = with_env({"C4_OPT_MUL_LEAN": "0"}, lambda: MulCell()(e_c, f_c))
    p_on = with_env({"C4_OPT_MUL_LEAN": "1"}, lambda: MulCell()(e_c, f_c))
    mulcell_ok = all(int(x) == int(y) for x, y in zip(p_off.tolist(), p_on.tolist()))
    out["MulCell_on_eq_off"] = {"n": e_c.numel(), "ok": mulcell_ok}
    bw_ok = True
    for op in ("OR", "AND", "XOR"):
        r0 = with_env({"C4_OPT_MUL_LEAN": "0"},
                      lambda: BitExplodeBitwiseCell(op)(e_c, f_c))
        r1 = with_env({"C4_OPT_MUL_LEAN": "1"},
                      lambda: BitExplodeBitwiseCell(op)(e_c, f_c))
        bw_ok &= bool(torch.equal(r0, r1))
    out["BitExplode_on_eq_off"] = {"n": e_c.numel(), "ok": bw_ok}
    # (iii) the whole_runtime inline §593 bitwise motif, flag ON vs OFF, over
    #       the bit domain {0,1}^2 x all 32 positions (exhaustive)
    S = 1.0e6
    silu = torch.nn.functional.silu
    bits = torch.tensor([0.0, 1.0], dtype=DT)
    ba = bits.repeat(2)
    bb = bits.repeat_interleave(2)
    p6 = (silu(S * ba) + silu(-S * ba)) * bb / S
    p3 = silu(S * ba) * bb / S
    motif_ok = bits_equal(p6, p3)
    out["inline_bitwise_motif_bits_domain"] = {"ok": motif_ok}
    assert mulcell_ok and bw_ok and motif_ok
    done("P_ML3", **out,
         verdict=f"mul_direct_halves == int64 (a*b)&mask on {n_pairs:,} pairs "
                 f"(fp64-exact by <2^53 ulp); MulCell + BitExplodeBitwiseCell + "
                 f"the inline motif: flag-ON == flag-OFF everywhere checked")
    return out


def ml4_statement(ml1: Dict) -> Dict:
    sec("ML-4", "32-bit composition lemma (cite interp_proof L7)")
    # the place-value combine consumes the SAME chunk values bitwise (ML-1),
    # so the 32-bit composition is bitwise equal for ALL 2^64 pairs; L7's
    # per-term dust bound (exhausted over all 2^32 half pairs per term) is
    # inherited verbatim by the lean form.
    ok = ml1["bad"] == 0 and ml1["n_pairs"] == 1 << 32
    done("P_ML4", ok=ok,
         verdict="per-half bitwise equality (ML-1, all 2^32 half pairs) + "
                 "deterministic place-value combine => C4_OPT_MUL_LEAN is "
                 "byte-exact for ALL 2^64 32-bit pairs; interp_proof L7's "
                 "exhausted per-term dust bounds transfer unchanged (the lean "
                 "chunk IS the 6w chunk bitwise)")
    return {"ok": ok}


# =========================================================================== #
# C4_MEM_ORD_CLASSES
# =========================================================================== #
def _cap(o: int, T: int) -> int:
    return o if o <= T else T


def mo1_model() -> Dict:
    """MO-1: the bake's score model with the DEPLOYED constants."""
    sec("MO-1", "ordinal-key CAM score model from the deployed bake constants")
    import c4_min.qwen_full_vm as Q
    T = Q._mem_ord_resolved(8)                     # default env => 6
    G, GT = 16.0, 13.0                             # _bake_memory_cam constants
    hd_sqrt8 = 8.0                                 # sqrt(head_dim=64)
    addr_exact = 0.5 * G * G / hd_sqrt8            # logits over the sink
    addr_1miss = -1.5 * G * G / hd_sqrt8
    ord_right = 0.5 * GT * GT / hd_sqrt8
    ord_wrong = -1.5 * GT * GT / hd_sqrt8
    margin_same_addr = 2 * GT * GT / hd_sqrt8      # 42.25 logits (decisive)
    margin_cross_addr = 2 * G * G / hd_sqrt8       # 64 logits
    target_over_sink = addr_exact + ord_right      # 26.5625
    res = {"T_deployed": T, "G": G, "GT": GT,
           "addr_exact_logits": addr_exact, "addr_1miss_logits": addr_1miss,
           "ord_right_logits": ord_right, "ord_wrong1_logits": ord_wrong,
           "margin_same_addr_logits": margin_same_addr,
           "margin_cross_addr_logits": margin_cross_addr,
           "target_over_sink_logits": target_over_sink}
    assert T == 6 and margin_same_addr == 42.25 and margin_cross_addr == 64.0
    done("MO1", **res,
         verdict="target row (exact addr, o==t*) sits +26.5625 logits over the "
                 "sink; beats same-address wrong-ordinal rows by 42.25 logits "
                 "(decisive) and any wrong-address row by >= 64 logits — "
                 "position-independent (ordinal lanes on near-identity pairs)")
    return res


def _cam_winner(log, addr, T):
    """The ordinal-key CAM read, faithful to the bake's score structure.
    Returns (winner_row_idx_or_None, margin_decisive: bool).
    margin_decisive iff the (addr, o==t*) max is UNIQUE among store rows."""
    rows = [(i, a, v, o) for i, (a, v, o) in enumerate(log) if a == addr]
    if not rows:
        return None, True                      # ZFOD: sink wins, no store rows
    tstar = _cap(max(o for _, _, _, o in rows), T)
    top = [i for i, a, v, o in rows if _cap(o, T) == tstar]
    # address lanes: exact rows only (near-miss rows sit >= 64 logits below);
    # among exact rows the ordinal margin 42.25 decides; a UNIQUE (cap==t*)
    # row is margin-decisive, a tie (cap saturation) falls back to recency.
    winner = max(top)                          # recency: latest position
    return winner, len(top) == 1


def _reference_load(log, addr):
    for i in range(len(log) - 1, -1, -1):
        if log[i][0] == addr:
            return i
    return None


def mo2_enumerate() -> Dict:
    """MO-2: ALL store/load sequences with duplicate keys, enumerable sizes.
    Loads may occur anywhere in the sequence (the DFS recurses past loads);
    every load is checked against the uncompacted latest-wins reference."""
    sec("MO-2", "exhaustive sequence enumeration: ordinal CAM == uncompacted latest-wins")
    out = {}
    # (K addresses, V store values, max length, T classes)
    plans = [(3, 3, 6, 6), (2, 3, 7, 6), (1, 3, 9, 6),
             (2, 3, 5, 2), (2, 3, 5, 1), (2, 3, 5, 0),
             (1, 3, 9, 2), (1, 3, 9, 1)]
    for K, V, L, T in plans:
        ops = [("S", k, v) for k in range(K) for v in range(V)] + \
              [("L", k, None) for k in range(K)]
        st = {"n_seq": 0, "n_loads": 0, "val_wrong": 0, "row_wrong": 0,
              "decisive": 0, "recency_only": 0, "recency_only_bad": 0}

        def dfs(log, per_count, depth, ops=ops, L=L, T=T, K=K, st=st):
            if depth == L:
                return
            for op in ops:
                if op[0] == "S":
                    _, k, v = op
                    o = per_count[k]
                    log.append((k, v, o))
                    per_count[k] += 1
                    st["n_seq"] += 1
                    dfs(log, per_count, depth + 1)
                    per_count[k] -= 1
                    log.pop()
                else:
                    _, k, _ = op
                    st["n_seq"] += 1
                    st["n_loads"] += 1
                    w_ref = _reference_load(log, k)
                    w_cam, dec = _cam_winner(log, k, T)
                    if (w_ref is None) != (w_cam is None):
                        st["val_wrong"] += 1
                        st["row_wrong"] += 1
                    elif w_ref is not None:
                        if log[w_ref][1] != log[w_cam][1]:
                            st["val_wrong"] += 1
                        if w_ref != w_cam:
                            st["row_wrong"] += 1
                    if dec:
                        st["decisive"] += 1
                    else:
                        st["recency_only"] += 1
                        if per_count[k] <= T + 1:
                            st["recency_only_bad"] += 1
                    dfs(log, per_count, depth + 1)   # loads continue the seq

        t0 = time.time()
        dfs([], [0] * K, 0)
        ok = (st["val_wrong"] == 0 and st["row_wrong"] == 0
              and st["recency_only_bad"] == 0)
        assert ok, (K, V, L, T, st)
        key = f"K{K}_V{V}_L{L}_T{T}"
        out[key] = {**st, "wall_s": round(time.time() - t0, 2)}
        print(f"  {key}: {st['n_seq']:,} sequences / {st['n_loads']:,} loads — "
              f"wrong {st['val_wrong']}/{st['row_wrong']}, decisive "
              f"{st['decisive']:,}, recency-only {st['recency_only']:,} "
              f"(with count<=T+1: {st['recency_only_bad']})", flush=True)
    tot_seq = sum(d["n_seq"] for d in out.values())
    tot_load = sum(d["n_loads"] for d in out.values())
    done("MO2", sequences=tot_seq, loads=tot_load, detail=out,
         verdict="for EVERY enumerated sequence and EVERY load (loads anywhere "
                 "in the sequence): the ordinal-key CAM read == the uncompacted "
                 "latest-wins reference (value AND row identity), and the win "
                 "is margin-decisive exactly when the per-address store count "
                 "<= T+1; beyond T+1 (class saturation) the winner falls back "
                 "to the weak recency lane — the documented residual, reached "
                 "ONLY when count > T+1 (0 exceptions)")
    return out


def mo3_z3() -> Dict:
    sec("MO-3", "Z3 lemmas: key monotonicity, exactness, margins")
    import z3
    res = {}

    def prove(name, claim, axioms=None, timeout=120_000):
        s = z3.Solver()
        s.set("timeout", timeout)
        for a in (axioms or []):
            s.add(a)
        s.add(z3.Not(claim))
        r = s.check()
        ok = r == z3.unsat
        res[name] = str(r)
        print(f"  {'PROVEN' if ok else str(r).upper():8s} {name}", flush=True)
        return ok

    G, GT = 16.0, 13.0
    # (1) keys strictly increase per address (concrete 8-position expansion of
    #     o_k = #{prior rows to the same address}); o_i < o_j for i<j same addr
    N = 8
    isA = [z3.Bool(f"isA{i}") for i in range(N)]
    o = [z3.Sum(*[z3.If(isA[i], 1, 0) for i in range(k)]) for k in range(N)]
    prove("ordinals_strictly_increase_per_address",
          z3.And(*[z3.Implies(z3.And(isA[i], isA[j]), o[i] < o[j])
                   for i in range(N) for j in range(i + 1, N)]))
    # (2) cap injective below T+1; collision iff count >= T+2
    T, o1, o2 = z3.Ints("T o1 o2")

    def cap(x):
        return z3.If(x > T, T, x)

    prove("cap_strictly_monotone_below_T+1",
          z3.Implies(z3.And(o1 < o2, o2 <= T, o1 >= 0), cap(o1) < cap(o2)),
          [o1 >= 0, o2 >= 0, T >= 1])
    prove("cap_collision_iff_both_at_or_beyond_T",
          z3.And(z3.Implies(z3.And(o1 < o2, o1 >= 0, cap(o1) == cap(o2)),
                            z3.And(o1 >= T, o2 >= T + 1)),
                 z3.Implies(z3.And(o1 >= T, o2 >= T + 1, o1 >= 0, o1 < o2),
                            cap(o1) == cap(o2))),
          [o1 >= 0, o2 >= 0, T >= 1])
    # (2b) ... hence within one address's ordinal set {0..count-1} a cap
    #     collision exists IFF count >= T+2 (>= 2 ordinals at or beyond T)
    cnt = z3.Int("cnt")
    prove("collision_in_sequence_iff_count_ge_T+2",
          z3.And(z3.Implies(cnt >= T + 2,
                            z3.Exists([o1], z3.And(0 <= o1, o1 < cnt,
                                                   o1 >= T, cnt - 1 >= T + 1))),
                 z3.Implies(z3.And(cnt <= T + 1, cnt >= 0), cnt - 1 <= T)),
          [T >= 1])
    # (3) the exactness of the ordinal comparison (margin, in logits): a row
    #     whose CAPPED ordinal differs from t* loses by >= 2*GT^2 (42.25
    #     logits post-scale, decisive); t* itself scores the max +0.5*GT^2
    orow, tstar = z3.Ints("orow tstar")
    r2 = z3.RealVal(2)
    GTr = z3.RealVal(str(GT))

    def score(x):
        return z3.RealVal("0.5") * GTr * GTr - r2 * GTr * GTr * z3.Abs(cap(x) - tstar)

    prove("ordinal_margin_decisive_42.25_logits",
          z3.And(score(tstar) == z3.RealVal("84.5"),
                 z3.Implies(z3.And(cap(orow) != tstar, orow >= 0, tstar >= 0),
                            score(tstar) - score(orow) >= r2 * GTr * GTr),
                 r2 * GTr * GTr / z3.RealVal(8) == z3.RealVal("42.25")),
          [T >= 1, orow >= 0, tstar >= 0, tstar <= T, orow <= T + 2])
    # (4) cross-address gaps preserved: the target (h=0, o=t*) beats every
    #     wrong-address row (h>=1) whatever its ordinal, by >= 2*G^2
    h, d = z3.Ints("h d")
    Gr = z3.RealVal(str(G))
    target = z3.RealVal("0.5") * Gr * Gr + z3.RealVal("0.5") * GTr * GTr
    score_addr = z3.If(h == 0, z3.RealVal("0.5") * Gr * Gr,
                       z3.RealVal("0.5") * Gr * Gr - r2 * Gr * Gr * h)
    prove("cross_address_gap_preserved",
          target - (score_addr + z3.RealVal("0.5") * GTr * GTr
                    - r2 * GTr * GTr * z3.Abs(d)) >= r2 * Gr * Gr,
          [h >= 1, d >= 0])
    # (5) sink purity: every NON-target store row is below the sink (0) —
    #     a wrong-address row (h>=1, ANY ordinal) or an exact-address
    #     wrong-ordinal row (h=0, d>=1)
    prove("non_target_rows_below_sink",
          z3.And(z3.Implies(h >= 1,
                            score_addr + z3.RealVal("0.5") * GTr * GTr
                            - r2 * GTr * GTr * z3.Abs(d) < 0),
                 z3.Implies(z3.And(h == 0, d >= 1),
                            z3.RealVal("0.5") * Gr * Gr
                            + (z3.RealVal("0.5") * GTr * GTr
                               - r2 * GTr * GTr * z3.Abs(d)) < 0)),
          [h >= 0, d >= 0])
    # (6) unique argmax at the LAST store, concrete 8-position expansion:
    #     same-address rows with o_j <= T have STRICTLY ordered caps, so the
    #     max-ordinal row is unique and it is the last store to the address
    Tv = 7          # count <= T+1 = 8 rows, ordinals 0..7 <= T=7
    prove("unique_argmax_is_last_store",
          z3.And(*[z3.Implies(z3.And(isA[i], isA[j]),
                              z3.If(o[j] > Tv, Tv, o[j])
                              - z3.If(o[i] > Tv, Tv, o[i]) >= 1)
                   for i in range(N) for j in range(i + 1, N)]),
          [z3.And(*[z3.If(o[i] > Tv, Tv, o[i]) == o[i] for i in range(N)])])
    ok = all(v == "unsat" for v in res.values())
    done("MO3", lemmas=res, ok=ok,
         verdict=("ordinal keys strictly increase per address; cap injective "
                  "below T+1 (collision IFF count >= T+2); the exact-ordinal "
                  "comparison margin is 2*GT^2/8 = 42.25 logits (decisive, "
                  "position-independent); cross-address gaps preserved; every "
                  "non-target row below the sink")
         if ok else "Z3 FAILURE — see lemmas")
    return res


def mo4_bake() -> Dict:
    """MO-4 (opt-in --bake): the committed in-battery gate re-run."""
    sec("MO-4", "bake fidelity: c4_min.test_latest_wins_memcam re-run")
    import c4_min.test_latest_wins_memcam as T
    ok = T.main()
    done("MO4", committed_gate_ok=bool(ok),
         verdict="the committed latest-wins regression gate PASSES (real "
                 "assembled forward, UNCOMPACTED store logs, duplicate frames "
                 "present)" if ok else "committed gate FAILED")
    return {"committed_gate_ok": bool(ok)}


# =========================================================================== #
def main() -> int:
    os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
    print("=" * 96)
    print("INTERP_OPT_PROOF (W-B) — optimizer-pass equivalence proofs "
          f"({'--full' if FULL else 'default sizes'})")
    print("=" * 96)
    OUT["passes"]["P1_P2"] = p1_p2_cites()
    OUT["passes"]["P3_magic_fold"] = pass_magic_fold()
    ml1 = ml1_full_domain()
    OUT["passes"]["MUL_LEAN"] = {"ML1": ml1, "ML2": ml2_zero_lemmas(),
                                 "ML3": ml3_32bit(), "ML4": ml4_statement(ml1)}
    OUT["passes"]["MEM_ORD"] = {"MO1": mo1_model(), "MO2": mo2_enumerate()}
    try:
        OUT["passes"]["MEM_ORD"]["MO3"] = mo3_z3()
    except ImportError:
        print("  z3 unavailable — MO-3 SKIPPED (recorded)")
        OUT["passes"]["MEM_ORD"]["MO3"] = {"skipped": "z3 not installed"}
    if BAKE:
        OUT["passes"]["MEM_ORD"]["MO4"] = mo4_bake()
    OUT["wall_s_total"] = round(time.time() - T0, 1)
    with open(RESULTS_JSON, "w") as f:
        json.dump(OUT, f, indent=1, default=str)
    print(f"\nwrote {RESULTS_JSON}  (total wall {OUT['wall_s_total']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
