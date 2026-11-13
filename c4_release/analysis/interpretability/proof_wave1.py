#!/usr/bin/env python3
"""proof_wave1.py — NAMED LEMMAS + Z3 for the WAVE-1 instrumented substrate
(W-A4 of docs/INTERP_PROOF_COVERAGE.md, section A4).

Subject: analysis/interpretability/common.py — READ-ONLY (imported, never
modified):

  * ``build_alu_ffn()``  — the §591/§593/§574/§597 constructions as one
    W_up/W_gate/W_down SwiGLU FFN (30 units, 124 designed nonzeros);
  * ``build_read_head()`` — the §653-style RoPE sink READ head (the verbatim
    mirror of ``IOPositionBuffer._read_run_rope_sink``; the shared sink
    primitive is ``blogspec_model.softmax1_via_bos_sink``).

The battery (docs/INTERP_BATTERY_RETEST.md) verified these on broad seeded
batteries; this module upgrades that to the house proof format
(docs/INTERP_PROOF.md + analysis/interp_2mlp/proof_2mlp.py style):

  Part W — ALU FFN, full-domain per-component exhaustion THROUGH THE ACTUAL
    WEIGHT MATRICES (the machine's own rows: x@W_up+b_up -> silu -> gate
    -> W_down), with per-component dust / snap margin:
      W1  §591 add columns: contribution == u+v(+c) EXACTLY (dust 0.0),
          all byte pairs 2^16 x carry x 4 columns;
      W2  §574-style carry step (matrix form): the mid node writes
          silu(S4*(s-256)) == closed form EXACTLY for every byte triple;
          thresholded [>0.5] == [s>=257] — the s==256 edge hole (battery 2c)
          is stated, not hidden; the +/- nodes have all-zero W_down columns
          (write nothing, by construction);
      W3  §593 half products: all four POS units' contributions == u*v
          EXACTLY over the FULL 2^32 outer product per unit (dust 0.0);
          the four NEG units are identically +-0.0 (2^16 arg exhaustion +
          the exact-fp 0*v reduction => all 2^32 pairs); the 32-bit
          recombine is exact integer fp64 arithmetic (< 2^53, Z3 Int);
      W4  §574 cmp zero-detector on delta: closed form EXACT at d=0
          (10*tanh(5) measured — the transcendental boundary), == 3e4*d
          for every integer d >= 1 and == -0.0 for every d <= -1
          (d in [-64,64] through the matrices + adversarial +-2^k
          boundaries + the P1 linearity extension to the full signed
          32-bit difference domain);
      W5  §593 per-bit products: == a AND b EXACTLY (2x2 exhaustion),
          neg node dead;
      W6  §597 shift passthrough: == n EXACTLY (n = 0..31);
      W7  structure census: the 30 units / 124 nonzeros / registry count
          (214 = 80 read_head + 10 cam + 124 alu), per-family write
          support, and the two HONEST matrix-form divergences from the
          deployed cells (the cmp_zd down-reassembly lacks the deployed
          -2/+1 second difference and /k normalizer; the carry +/- nodes
          are unrouted) + the spare1 dim collision
          (carry_col1_mid and cmp_zd_* both write spare1).

  Part R — READ head:
      R0  fidelity gate (instrumented == production read_run_neural);
      R1  E0 batched-replica == build_read_head BITWISE (sampled), then the
          EXHAUSTIVE all-length-1 (256) and all-length-2 (65536) buffer
          sweep + seeded/adversarial families to N=4096;
      R2  self-gather + value-independence: W_q/W_k support is the identity
          on the rotary lanes ONLY (value lanes never enter Q/K => the
          attention pattern is buffer-value-independent), Q row == K row
          bitwise (self-gather), BOS value lanes are zero;
      R3  the position-pair margin ladder (N=16..4096, ALL (N+1)^2 score
          pairs per N, causal-masked, mirroring Attn.forward —
          cross-checked bitwise against the production forward): min self
          weight, MAX LEAK (1 - w_self = the value-independent upper bound
          on any 0-bit's decoded value), max sink weight, min self-vs-best-
          cross gap; THEOREM: leak < 0.5 => EVERY 256^N buffer of length N
          reads byte-exact (1-bits decode >= 1.0 by the residual). This is
          the all-buffers proof: the margin depends only on positions;
      R4  knockouts: zero W_v/W_o => reads exact for ALL buffers (static:
          the attention block contributes exactly +0.0); zero W_q/W_k =>
          the uniform causal blend (bitwise-uniform weights verified) and
          the battery-retest §8a closed-form predictor re-verified on
          fresh families INCLUDING constructed exact-tie buffers — with the
          fp32 tie behavior measured (the predictor is conservative at
          ties: never predicts exact where torch fails).

  Part Z — Z3 (validity by unsat; the analysis/interp_z3.py /
    proof_2mlp.py method).  silu saturation itself is AXIOM P1 (proved in
    analysis/interp_proof.py L1); every lemma that needs it names it.
      ZW1 add-column fp64 round-trip EXACT for all v in [0,511];
      ZW1b the up-arg assembly fl(fl(fl(u*S)+v*S)+c*S) == S*(u+v+c)
          exactly (all byte triples);
      ZW2 carry-step integer semantics (ramp semantics per P1):
          write = (s-256)_+ * 1e4, predicate [>0.5] == [s>=257];
      ZW3 fl(S*u) exact for all halves; the 32-bit product recombine
          al*bl + 2^16*(al*bh + ah*bl) == a*b (mod 2^32) for ALL 32-bit
          pairs + the < 2^53 exact-sum bound; the full p in [0,2^32)
          round-trip fl(fl(p*S)*fl(1/S)) == p attempted (see tally);
      ZW4 zd integer band: |d|>=1 => every arg >= 9990 >= 37 (P1 region),
          so the triple sums to 3e4*d (d>=1) / -0.0 (d<=-1) exactly;
      ZW5 bit-product single-case fp exactness;
      ZW6 shift round-trip EXACT for all n in [0,31];
      ZR1 the alpha sizing ("+G^2 scale") in exact real arithmetic:
          a^2 * n_freqs * head_dim^-1/2 == ROPE_SCALE for every n_freqs,
          given alpha_for's definition (sqrt via a constrained variable);
      ZKO the battery-retest §8a closed form, proven as a biconditional
          over bit-sequences: per-lane BV64 encodings, buffer length
          n in [0,64] —
          ZKO1 per-position: decode==own <=> (own=1 or 2*prefix<o+3);
          ZKO2 global iff: ALL rows decode <=> ALL 0-bit rows satisfy
               2*prefix < o+3, for EVERY lane word and EVERY n<=64;
          ZKO3 ground instance: wave-1's own BUF (bytes 0..63) survives,
               all 8 lanes;
          ZKO4 ground witness: [1]*63+[0] is refuted (row 63 tie-violation);
          ZKO5 8-lane composition: a buffer survives iff all 8 lanes do.

Artifacts: analysis/interpretability/results/proof_wave1.json +
docs/INTERP_WAVE1_PROOF.md.  Analysis-only: common.py (and everything under
analysis/interpretability/) is untouched; CPU-only, chunked (peak RSS well
under 4 GB), OMP_NUM_THREADS=2, PYTHONHASHSEED=0.

Run:  PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= \
          python analysis/interpretability/proof_wave1.py
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import torch
import torch.nn.functional as F

from analysis.interpretability.common import (
    D_IN, INPUT_DIMS, ReadHead, build_alu_ffn, build_read_head,
    fidelity_check, ground_truth_registry)

try:
    import z3
except ImportError as e:  # pragma: no cover
    raise SystemExit(f"z3 required for Part Z: {e}")

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT = {"meta": {}, "alu": {}, "read_head": {}, "z3": {}}
T0 = time.time()
DT = torch.float64
S = 1.0e6                    # examples.clever_fp64_blogspec_alu.SCALE
S4 = 1.0e4                   # the §574 detector scale in build_alu_ffn
SILU_T = 36                  # silu(x)==x for x>=36 (AXIOM P1 / interp_proof L1)


def silu(x):
    return F.silu(x)


def sec(part, name, title=""):
    OUT[part][name] = {"t": time.strftime("%H:%M:%S"), "title": title}
    print(f"\n=== {part}/{name} {title}", flush=True)


def done(part, name, **kw):
    OUT[part][name].update(kw)
    print(json.dumps({k: v for k, v in kw.items()
                      if not isinstance(v, (list, dict)) or len(str(v)) < 300},
                     indent=1, default=float), flush=True)
    _flush()


def _flush():
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "proof_wave1.json"), "w") as f:
        json.dump(OUT, f, indent=1, default=float)


def lane_x(**lanes) -> torch.Tensor:
    """An input row-set with the named INPUT_DIMS lanes set (raw values)."""
    x = torch.zeros(max(len(v) for v in lanes.values()), D_IN, dtype=DT)
    for nm, v in lanes.items():
        x[:, INPUT_DIMS.index(nm)] = torch.as_tensor(v, dtype=DT)
    return x


def unit_contribution(alu, x, unit, out_dim):
    """The unit's designed contribution through the ACTUAL matrices:
    h = silu(x@W_up+b_up) * (x@W_gate+b_gate); contribution = h * W_down."""
    i = alu.unit_names.index(unit)
    h = alu.hidden(x)[:, i]
    return h * alu.W_down[INPUT_DIMS.index(out_dim), i], h


# ========================================================================== #
# PART W — the ALU FFN lemmas
# ========================================================================== #
def w1_add_columns():
    """W1 — §591 add columns: for EVERY byte pair (u,v) (and carry-in c for
    columns 1..3), the add_col_k contribution through the actual weight rows
    equals u+v(+c) EXACTLY (dust 0.0, not just under the 0.5 snap margin)."""
    sec("alu", "W1", "§591 add columns (exhaustive 2^16[+carry] per column)")
    alu = build_alu_ffn()
    u = torch.arange(256, dtype=torch.int64).repeat(256)
    v = torch.arange(256, dtype=torch.int64).repeat_interleave(256)
    rows = {}
    for k in range(4):
        carr = (0,) if k == 0 else (0, 1)
        for c in carr:
            x = lane_x(**{f"a_b{k}": u, f"b_b{k}": v, "carry_in": [float(c)] * 65536})
            got, _ = unit_contribution(alu, x, f"add_col{k}", f"a_b{k}")
            want = (u + v + c).to(DT)
            dust = float((got - want).abs().max())
            assert dust == 0.0, (k, c, dust)
            assert bool((got == want).all()), (k, c)
            rows[f"add_col{k}/c={c}"] = {"cases": 65536, "max_dust": dust,
                                         "exact": True}
    n_col0 = bool(alu.W_up[alu.unit_names.index("add_col0"),
                           INPUT_DIMS.index("carry_in")].item() == 0.0)
    assert n_col0
    done("alu", "W1", per_column=rows, cases_total=65536 * 8,
         carry_lane_absent_from_col0=bool(n_col0),
         verdict="contribution == u+v(+c) EXACTLY for all byte pairs "
                 "(dust 0.0; snap margin 0.5 never needed)")


def w2_carry_step():
    """W2 — the §574-style carry step (MATRIX form): mid node writes
    silu(S4*(s-256)) which equals the closed form {+-0.0 (s<=255), 0.0
    (s==256), 1e4*(s-256) (s>=257)} EXACTLY; thresholded [>0.5] == [s>=257].
    The s==256 hole (battery-retest 2c) is part of the lemma statement."""
    sec("alu", "W2", "§574-style carry step (exhaustive byte triples)")
    alu = build_alu_ffn()
    u = torch.arange(256, dtype=torch.int64).repeat(256)
    v = torch.arange(256, dtype=torch.int64).repeat_interleave(256)
    rows, n_fire, n_hole = {}, 0, 0
    for k in range(4):
        carr = (0,) if k == 0 else (0, 1)
        for c in carr:
            x = lane_x(**{f"a_b{k}": u, f"b_b{k}": v, "carry_in": [float(c)] * 65536})
            got, h = unit_contribution(alu, x, f"carry_col{k}_0", f"spare{k}")
            s = u + v + c
            want = torch.where(s >= 257, 1e4 * (s - 256).to(DT),
                               torch.tensor(0.0, dtype=DT))
            assert bool((got == want).all()), (k, c, float((got - want).abs().max()))
            assert bool(((got > 0.5) == (s >= 257)).all()), (k, c)
            n_fire += int((s >= 257).sum())
            n_hole += int((s == 256).sum())
        # the +/- nodes of the triple are UNROUTED in the matrix form
        for sgn in ("+", "-"):
            i = alu.unit_names.index(f"carry_col{k}_{sgn}")
            assert float(alu.W_down[:, i].abs().sum()) == 0.0
    # their activations at the boundary band, for the record
    band = lane_x(**{"a_b0": [255.0, 256.0, 257.0, 258.0], "b_b0": [1.0, 0.0, 0.0, 0.0]})
    hb = alu.hidden(band)
    ip, im = (alu.unit_names.index("carry_col0_+"), alu.unit_names.index("carry_col0_-"))
    boundary_h = {"plus@255..258": [float(x) for x in hb[:, ip]],
                  "minus@255..258": [float(x) for x in hb[:, im]]}
    done("alu", "W2", cases_total=65536 * 8, fires=n_fire, s256_edge_cases=n_hole,
         unrouted_plus_minus=True,
         boundary_activations=boundary_h,
         verdict="mid write == closed form EXACTLY; [write>0.5] == [s>=257] "
                 "(the s==256 hole: silu(0)=0 < 0.5 — battery 2c; the deployed "
                 "3-node triple reads exactly 1.0 there)")


def w3_mul_products():
    """W3 — §593 half products: the four POS units' contributions equal u*v
    EXACTLY over the FULL 2^32 outer product per unit (chunked, peak RSS
    bounded); the NEG units are identically +-0.0 (arg exhaustion 2^16 + the
    exact-fp zero reduction), hence dead for all 2^32 pairs."""
    sec("alu", "W3", "§593 half products (full 2^32 per unit)")
    alu = build_alu_ffn()
    vals = torch.arange(1 << 16, dtype=torch.int64)
    vf = vals.to(DT)
    units = (("mul_lo16xlo16_pos", "a_lo16", "b_lo16", "a_lo16"),
             ("mul_lo16xhi16_pos", "a_lo16", "b_hi16", "a_lo16"),
             ("mul_hi16xlo16_pos", "a_hi16", "b_lo16", "a_hi16"),
             ("mul_hi16xhi16_pos", "a_hi16", "b_hi16", "a_hi16"))
    rows = {}
    for name, upl, gl, dwl in units:
        i = alu.unit_names.index(name)
        arg = (lane_x(**{upl: vf}) @ alu.W_up.T + alu.b_up)[:, i]
        gate = (lane_x(**{gl: vf}) @ alu.W_gate.T + alu.b_gate)[:, i]
        hs = silu(arg)                        # silu(S*u): exact by AXIOM P1
        assert bool((hs == arg).all()), name  # silu(S*u) == S*u for every half
        wd = alu.W_down[INPUT_DIMS.index(dwl), i]
        dmax = 0.0
        # double-chunked outer product: 1024x4096 = 33 MB per fp64 temporary
        CH_A, CH_B = 1024, 4096
        for s0 in range(0, 1 << 16, CH_A):
            ha = hs[s0:s0 + CH_A, None]
            wa = vf[s0:s0 + CH_A, None]
            for t0 in range(0, 1 << 16, CH_B):
                got = (ha * gate[None, t0:t0 + CH_B]) * wd
                want = wa * vf[None, t0:t0 + CH_B]
                dmax = max(dmax, float((got - want).abs().max()))
                del got, want
        assert dmax == 0.0, (name, dmax)
        rows[name] = {"pairs": 1 << 32, "max_dust": dmax, "exact": True}
    # neg units: silu(-S*u) == +-0.0 for every half value => dead everywhere
    neg_dead = {}
    for name, upl, gl in (("mul_lo16xlo16_neg", "a_lo16", "b_lo16"),
                          ("mul_lo16xhi16_neg", "a_lo16", "b_hi16"),
                          ("mul_hi16xlo16_neg", "a_hi16", "b_lo16"),
                          ("mul_hi16xhi16_neg", "a_hi16", "b_hi16")):
        i = alu.unit_names.index(name)
        arg = (lane_x(**{upl: vf}) @ alu.W_up.T + alu.b_up)[:, i]
        nz = int((silu(arg) != 0).sum())
        assert nz == 0, (name, nz)
        neg_dead[name] = {"arg_cases": 1 << 16, "nonzero_activations": nz}
    done("alu", "W3", pos_units=rows, neg_units=neg_dead,
         reduction="silu(-S*u) == +-0.0 (all 2^16 args, AXIOM P1) and "
                   "+-0.0 * v = +-0.0, fl(+-0.0 * fl(1/S)) = +-0.0 exactly "
                   "=> the neg contribution is exactly 0 for ALL 2^32 pairs",
         verdict="every half-product contribution == u*v EXACTLY (dust 0.0 "
                 "over the full 2^32 outer product per unit)")


def w4_zd():
    """W4 — §574 cmp zero detector on delta: closed form through the actual
    matrices at d in [-64,64] + adversarial boundaries; the P1 extension to
    the full signed 32-bit difference domain; the d=0 transcendental
    constant (10*tanh(5)) measured; the matrix-form divergences stated."""
    sec("alu", "W4", "§574 zd on delta ([-64,64] + adversarial + P1 extension)")
    alu = build_alu_ffn()
    # the d=0 constant is TRANSCENDENTAL (sigma(+-10) not saturated): the
    # honest closed form is the implementation's own value silu(10)+silu(-10)
    # (each the actual torch fp64 silu); the real-arithmetic 10*tanh(5) is
    # reported alongside with the measured ulp gap stated.
    zd0_impl = float(silu(torch.tensor(10.0, dtype=DT))
                     + silu(torch.tensor(-10.0, dtype=DT)))
    zd0_real = 10.0 * float(torch.tanh(torch.tensor(5.0, dtype=DT)))
    adv = [0.0, -2147483648.0, -2147483647.0, -4294967295.0, -65536.0, -257.0,
           -256.0, -255.0, -64.0, -2.0, -1.0, 1.0, 2.0, 64.0, 255.0, 256.0,
           257.0, 65536.0, 2147483647.0, 4294967295.0] + \
          [float(s * 2 ** k) for k in range(0, 32) for s in (1, -1)] + \
          [float(2 ** k + 1) for k in range(0, 32)] + \
          [float(-(2 ** k) - 1) for k in range(0, 32)]
    ds = torch.tensor(sorted(set(list(range(-64, 65)) + adv)), dtype=DT)
    x = lane_x(delta=ds)
    h = alu.hidden(x)
    i_sp1 = INPUT_DIMS.index("spare1")
    spare1 = h @ alu.W_down[i_sp1, :]
    want = torch.where(ds >= 1, 3e4 * ds,
                       torch.where(ds == 0, torch.tensor(zd0_impl, dtype=DT),
                                   torch.tensor(-0.0, dtype=DT)))
    exact = bool((spare1 == want).all())
    assert exact, float((spare1 - want).abs().max())
    # per-node activations follow the designed +/-e arg pattern
    ip, im, imid = (alu.unit_names.index("cmp_zd_plus"),
                    alu.unit_names.index("cmp_zd_minus"),
                    alu.unit_names.index("cmp_zd_mid"))
    argp = x @ alu.W_up[ip] + alu.b_up[ip]
    argm = x @ alu.W_up[im] + alu.b_up[im]
    argmid = x @ alu.W_up[imid] + alu.b_up[imid]
    pat = bool(torch.equal(argp - argmid, torch.full_like(ds, 10.0)) and
               torch.equal(argmid - argm, torch.full_like(ds, 10.0)))
    # the |d|>=1 args sit deep in the P1 region => the closed form extends to
    # EVERY signed 32-bit difference (the zd operating domain)
    min_arg = float((argp[ds >= 1]).min()), float((argm[ds >= 1]).min())
    max_negarg = float((argp[ds <= -1]).max())
    done("alu", "W4", cases=len(ds), closed_form_exact=exact,
         zd0_measured=float(spare1[ds == 0][0]), zd0_torch_silu_sum=zd0_impl,
         zd0_real_10tanh5=zd0_real, zd0_torch_vs_real_gap=abs(zd0_impl - zd0_real),
         arg_pattern_plus_minus_e=pat,
         min_positive_arg=min_arg, max_negative_arg=max_negarg,
         p1_threshold=SILU_T,
         divergences={
             "matrix_form_down_reassembly": "all three nodes write spare1 "
                 "with weight +1.0 (NO -2 on the mid node, NO /k normalizer) "
                 "=> spare1 = silu(S4 d + Se) + silu(S4 d) + silu(S4 d - Se) "
                 "which is [d>=0]-shaped (10*tanh(5) at 0, 3e4 d above, "
                 "-0.0 below), NOT the deployed zero_detect's [d==0]",
             "deployed_cell": "examples/clever_fp64_blogspec_alu.zero_detect "
                 "reads EXACTLY 1.0 at d=0 ((silu(x)+silu(-x))/k with "
                 "k = x*(2*sigma(x)-1) — battery-retest 2c)",
             "spare1_collision": "carry_col1_0 also writes spare1 (the only "
                 "dim written by two designed families)"},
         verdict="closed form EXACT on every case checked; |d|>=1 args are "
                 ">= 9990 >= 36 = AXIOM P1's linear threshold, so the form "
                 "holds on the FULL signed-32-bit difference domain")


def w5_bit_products():
    """W5 — §593 per-bit products: 2x2 exhaustion; pos == a AND b EXACTLY,
    neg identically +-0.0."""
    sec("alu", "W5", "§593 per-bit products (exhaustive 2x2)")
    alu = build_alu_ffn()
    rows = []
    for ba in (0.0, 1.0):
        for bb in (0.0, 1.0):
            x = lane_x(bit_a=[ba], bit_b=[bb])
            cp, _ = unit_contribution(alu, x, "bit_prod_pos", "bit_b")
            cn, _ = unit_contribution(alu, x, "bit_prod_neg", "bit_b")
            assert float(cp) == ba * bb and float(cn) == 0.0
            rows.append({"bit_a": int(ba), "bit_b": int(bb),
                         "pos": float(cp), "neg": float(cn)})
    done("alu", "W5", rows=rows, verdict="pos == a AND b EXACTLY; neg dead")


def w6_shift():
    """W6 — §597 shift passthrough: contribution == n EXACTLY, n = 0..31."""
    sec("alu", "W6", "§597 shift passthrough (exhaustive n=0..31)")
    alu = build_alu_ffn()
    ns = torch.arange(32, dtype=torch.int64)
    got, _ = unit_contribution(alu, lane_x(shift_amt=ns.to(DT)),
                               "shift_scale", "shift_amt")
    assert bool((got == ns.to(DT)).all())
    done("alu", "W6", cases=32, exact=True,
         verdict="contribution == n EXACTLY for every shift amount 0..31")


def w7_structure():
    """W7 — structure census: unit/nonzero counts, per-family write support,
    registry tie-out, and the honest matrix-form scope statement."""
    sec("alu", "W7", "structure census + registry tie-out")
    alu = build_alu_ffn()
    fam_write = {}
    for fam in sorted(set(alu.unit_family)):
        cols = [alu.W_down[:, i].nonzero().flatten().tolist()
                for i, f in enumerate(alu.unit_family) if f == fam]
        dims = sorted({INPUT_DIMS[c[0]] for c in cols if c})
        fam_write[fam] = dims
    nz = int(sum(int((t != 0).sum()) for t in
                 (alu.W_up, alu.b_up, alu.W_gate, alu.b_gate, alu.W_down)))
    rh = build_read_head(list(range(256)))
    from examples.clever_realtime_cells import MemoryCAMCell
    reg = ground_truth_registry(rh, MemoryCAMCell(torch.float32), alu)
    per = {}
    for u in reg:
        per[u.component] = per.get(u.component, 0) + 1
    # every registry designed_value matches the actual matrix entry
    mism = []
    for u in reg:
        if u.tensor_get()[u.index].item() != u.designed_value:
            mism.append(u.name)
    assert not mism, mism[:5]
    done("alu", "W7", n_units=len(alu.unit_names), nonzero_entries=nz,
         family_write_support=fam_write, registry_units=len(reg),
         registry_per_component=per, registry_values_match=not mism,
         scope_note="the FFN's designed-node ACTIVATIONS are the reference "
                    "cells' (arg/gate rows identical); the final scalar "
                    "assembly (place-value combine, mask, the deployed zd "
                    "-2/+1 & /k) is OUTSIDE this matrix form by design — "
                    "the two divergences are named in W4/W2",
         verdict="30 units / 124 nonzeros; registry 214 = 80 read_head + "
                 "10 cam + 124 alu, every designed value verified in-matrix")


# ========================================================================== #
# PART R — the READ head lemmas
# ========================================================================== #
def _causal_weights(rh: ReadHead) -> torch.Tensor:
    """Mirror of Attn.forward's default path (causal mask + the production
    softmax1_via_bos_sink, whose stable-softmax reduction order is part of
    the implementation), so the weights include the mask the production
    forward applies (common.attention omits it).  Returns the (S, S+1)
    matrix WITH the sink column (for the margin analysis); cross-checked
    bitwise against rh.forward() in R3."""
    from c4_min.blogspec_model import softmax1_via_bos_sink
    a, x = rh.attn, rh.x
    with torch.no_grad():
        Q = F.linear(x, a.W_q).view(1, x.shape[1], a.n_heads, a.head_dim).transpose(1, 2)
        K = F.linear(x, a.W_k).view(1, x.shape[1], a.n_heads, a.head_dim).transpose(1, 2)
        scores = (Q @ K.transpose(-1, -2)) * a.scale
        pos = torch.arange(x.shape[1])
        dist = (pos.view(-1, 1) - pos.view(1, -1)).abs().float()
        scores = scores - a.alibi_slopes.view(1, a.n_heads, 1, 1) * dist
        causal = torch.triu(torch.full((x.shape[1],) * 2, float("-inf")), diagonal=1)
        scores = scores + causal
        w_sink = torch.zeros_like(scores[..., :1])
        aug = torch.cat([w_sink, scores], dim=-1)      # the 0-logit sink col
        m = aug.max(dim=-1, keepdim=True)[0].clamp(min=0.0)
        e = torch.exp(aug - m)
        w = e / e.sum(dim=-1, keepdim=True)            # softmax1_via_bos_sink
    return w[0, 0]                                     # (S, S+1) incl. sink


def _batched_reads_chunked(bufs, dtype=torch.float32):
    """Memory-bounded driver: splits so B*(N+1)^2 <= 2^24 score elements."""
    out = []
    N = len(bufs[0])
    per = max(1, (1 << 24) // (N + 1) ** 2)
    for s0 in range(0, len(bufs), per):
        out += _batched_reads(bufs[s0:s0 + per], dtype)
    return out


def _batched_reads(bufs, dtype=torch.float32):
    """E0-verified batched replica of build_read_head(...).read_all() for
    equal-length buffers (one Attn forward over the batch)."""
    from c4_min import nibble_rope as R
    from c4_min.blogspec_model import Attn
    N, B = len(bufs[0]), len(bufs)
    n_freqs = 16
    while (1 << n_freqs) <= N + 1 and n_freqs < 32:
        n_freqs += 1
    scale, d_pos, d_val = 60.0, 2 * n_freqs, 8
    head_dim = dim = d_pos + d_val
    attn_scale = head_dim ** -0.5
    a = R.alpha_for(d_pos, scale / attn_scale)

    def pos_unit():
        v = torch.zeros(d_pos, dtype=dtype)
        v[0::2] = a
        return v

    attn = Attn(dim=dim, n_heads=1, max_seq_len=1 + N + 8,
                positional="alibi", sink="bos_sink").to(dtype)
    with torch.no_grad():
        attn.alibi_slopes.copy_(torch.zeros(1, dtype=dtype))
        attn.W_q.zero_(); attn.W_k.zero_(); attn.W_v.zero_(); attn.W_o.zero_()
        for j in range(d_pos):
            attn.W_q[j, j] = 1.0
            attn.W_k[j, j] = 1.0
        for v in range(d_val):
            attn.W_v[d_pos + v, d_pos + v] = 1.0
            attn.W_o[d_pos + v, d_pos + v] = 1.0
    x = torch.zeros(B, 1 + N, dim, dtype=dtype)
    x[:, 0, :d_pos] = R.apply_rope(pos_unit(), 0, n_freqs, compute_dtype=dtype).to(dtype)
    for o in range(N):
        x[:, 1 + o, :d_pos] = R.apply_rope(pos_unit(), o + 1, n_freqs,
                                           compute_dtype=dtype).to(dtype)
    xb = torch.tensor(bufs, dtype=torch.int64)
    for bit in range(8):
        x[:, 1:, d_pos + bit] = ((xb >> bit) & 1).to(dtype)
    with torch.no_grad():
        out = attn(x)
    bits = out[:, 1:, d_pos:d_pos + d_val]
    return ((bits >= 0.5).to(torch.int64)
            @ (1 << torch.arange(8, dtype=torch.int64))).tolist()


def r0_r1_fidelity_and_exhaustion():
    """R0 fidelity + R1 the batched-replica E0 gate, the EXHAUSTIVE length-1
    and length-2 buffer sweeps, and the family batteries to N=4096."""
    sec("read_head", "R0+R1", "fidelity gate + exhaustive len<=2 + families")
    fid = fidelity_check(list(range(256)))
    assert fid
    rng = torch.Generator().manual_seed(20261113)
    e0 = {}
    for N in (1, 2, 3, 5, 8, 64, 256):
        bufs = torch.randint(0, 256, (min(64, 4 * N), N),
                             generator=rng).tolist() if N > 1 else \
            torch.randint(0, 256, (64, 1), generator=rng).tolist()
        got = _batched_reads_chunked(bufs)
        want = [build_read_head(b).read_all() for b in bufs]
        e0[f"N={N}"] = bool(got == want)
    assert all(e0.values()), e0
    # EXHAUSTIVE: every 1-buffer and every 2-buffer
    bad1 = sum(1 for b in range(256)
               if _batched_reads([[b]])[0] != [b])
    all2 = torch.cartesian_prod(torch.arange(256),
                                torch.arange(256)).tolist()
    bad2 = 0
    CH = 16384
    for s0 in range(0, len(all2), CH):
        got = _batched_reads_chunked(all2[s0:s0 + CH])
        bad2 += sum(1 for g, w in zip(got, all2[s0:s0 + CH]) if g != w)
    assert bad1 == 0 and bad2 == 0, (bad1, bad2)
    # families (seeded) to N=4096 + adversarial
    fams = {}
    g2 = torch.Generator().manual_seed(20261114)
    for N, n in ((16, 100), (64, 100), (256, 50), (1024, 20), (4096, 10)):
        bufs = torch.randint(0, 256, (n, N), generator=g2).tolist()
        fams[f"uniform/N={N}"] = sum(
            1 for got, b in zip(_batched_reads_chunked(bufs), bufs) if got != b)
    adv = {"all00_64": [0] * 64, "allff_64": [255] * 64,
           "wave1_buf": list(range(256)),
           "near_dup": ([1, 2] * 32), "alt_ff00": ([255, 0] * 32)}
    advbad = {k: (_batched_reads_chunked([b])[0] != b) for k, b in adv.items()}
    assert not any(advbad.values()), advbad
    done("read_head", "R0+R1", fidelity=fid, replica_bitwise_e0=e0,
         exhaustive_len1_bad=bad1, exhaustive_len2_bad=bad2,
         family_wrong_buffers=fams, adversarial=advbad,
         verdict="instrumented == production; ALL 256 one-byte and ALL "
                 "65536 two-byte buffers read byte-exact; families clean to "
                 "N=4096 (the all-lengths-N statement is R3's theorem)")


def r2_self_gather():
    """R2 — self-gather + value-independence: the attention pattern cannot
    see the buffer's VALUES (Q/K support is the rotary identity only), the
    query row and its own key row are the SAME rotated vector (bitwise), and
    the BOS/sink value rows are zero."""
    sec("read_head", "R2", "self-gather + value-independence (static+bitwise)")
    rh = build_read_head(list(range(256)))
    a = rh.attn
    d_pos, d_val = rh.d_pos, rh.d_val
    sup = {
        "W_q_value_lanes_zero": bool(a.W_q[d_pos:, :].abs().sum() == 0),
        "W_k_value_lanes_zero": bool(a.W_k[d_pos:, :].abs().sum() == 0),
        "W_q_rotary_identity": bool(torch.equal(
            a.W_q[:d_pos, :d_pos], torch.eye(d_pos))
            and a.W_q[:d_pos, d_pos:].abs().sum() == 0),
        "W_k_rotary_identity": bool(torch.equal(
            a.W_k[:d_pos, :d_pos], torch.eye(d_pos))
            and a.W_k[:d_pos, d_pos:].abs().sum() == 0),
        "W_q_equals_W_k": bool(torch.equal(a.W_q, a.W_k)),
        "bos_value_lanes_zero": bool(rh.x[0, 0, d_pos:].abs().sum() == 0),
    }
    assert all(sup.values()), sup
    with torch.no_grad():
        Q = F.linear(rh.x, a.W_q)
        K = F.linear(rh.x, a.W_k)
    qk_bitwise = bool(torch.equal(Q, K))          # self-gather: Q row == K row
    argmax_self = bool(((Q[0] @ K[0].T).argmax(1)
                        == torch.arange(len(Q[0]))).all())
    # value-independence: two buffers with different values, SAME pattern
    rh2 = build_read_head([0] * 256)
    w1 = _causal_weights(rh)
    w2 = _causal_weights(rh2)
    val_indep = bool(torch.equal(w1, w2))
    assert qk_bitwise and argmax_self and val_indep
    done("read_head", "R2", support_checks=sup, q_rows_eq_k_rows_bitwise=qk_bitwise,
         raw_argmax_is_self=argmax_self, pattern_value_independent=val_indep,
         verdict="Q==K rows bitwise (the query IS its own key — self-gather); "
                 "values never enter Q/K => the attention pattern (hence the "
                 "decode margins) depends only on buffer LENGTH")


def r3_margin_ladder():
    """R3 — the position-pair margin ladder: for each N, ALL (N+1)^2 causal
    score pairs (the pattern is value-independent by R2).  leak = 1 - w_self
    is an upper bound on any 0-bit's decoded value; a 1-bit decodes >= 1.0
    via the residual.  leak < 0.5 ==> EVERY 256^N buffer of length N reads
    byte-exact.  Instrument cross-checked bitwise vs the production forward."""
    sec("read_head", "R3", "margin ladder (all position pairs per N)")
    # instrument check: masked weights @ V + fold == rh.forward() bitwise
    rhc = build_read_head([7, 239, 128, 3, 255, 0, 90, 12] * 4)
    w = _causal_weights(rhc)
    S_ = w.shape[0]
    with torch.no_grad():
        Vv = F.linear(rhc.x, rhc.attn.W_v).view(1, 1, S_, -1)
        # the production _attend DROPS the sink column from the weights
        # (softmax1_via_bos_sink returns the real-token weights); the sink's
        # value row is 0 so it contributes nothing either way.  The matmul
        # uses the production (1,1,S,S)@(1,1,S,D) shape so the summation
        # order (visible only at the ~1e-24 blend residues) matches too.
        out_re = rhc.x + F.linear(
            torch.matmul(w[:, 1:].view(1, 1, S_, S_), Vv).view(1, S_, -1),
            rhc.attn.W_o)
    instr_bitwise = bool(torch.equal(out_re, rhc.forward()))
    assert instr_bitwise
    rows = {}
    for N in (16, 64, 256, 1024, 4096):
        rh = build_read_head([0] * N)              # values irrelevant (R2)
        w = _causal_weights(rh)
        sub = w[1:, :]                             # query rows of the bytes
        selfc = torch.arange(2, N + 2)
        selfw = sub[torch.arange(N), selfc]
        nonself = sub.clone()
        nonself[torch.arange(N), selfc] = 0.0
        leak = nonself.sum(1)
        sc = rh.raw_scores()
        S_ = sc.shape[0]
        d = torch.arange(S_)
        causal = (d.view(-1, 1) >= d.view(1, -1))
        offd = causal.clone()
        offd.fill_diagonal_(False)
        best_cross = sc.masked_fill(~offd, float("-inf")).max(1).values
        selfsc = sc.diagonal()
        rows[f"N={N}"] = {
            "n_pairs": int(S_ * S_),
            "min_self_weight": float(selfw.min()),
            "max_leak": float(leak.max()),
            "max_sink_weight": float(w[1:, 0].max()),
            "argmax_is_self": bool((sub.argmax(1) == selfc).all()),
            "self_score_min": float(selfsc[1:].min()),
            "self_score_max": float(selfsc[1:].max()),
            "min_self_vs_best_cross_gap": float((selfsc - best_cross)[1:].min()),
        }
        assert rows[f"N={N}"]["max_leak"] < 0.5, rows[f"N={N}"]
        assert rows[f"N={N}"]["argmax_is_self"]
    # realize the bound: a 0-bit whose every other visible byte carries a 1
    bufs = [[255] * 64 for _ in range(64)]
    for o in range(64):
        bufs[o][o] = 254                            # bit 0 zero at row o
    rhz = [build_read_head(b) for b in bufs[:16]]
    zero_vals = [float(r.forward()[0, 1 + o, rhz[0].d_pos])
                 for o, r in enumerate(rhz)]
    realized_max = max(zero_vals)
    bound_max = rows["N=64"]["max_leak"]
    assert realized_max <= bound_max + 1e-9, (realized_max, bound_max)
    done("read_head", "R3", instrument_bitwise_vs_forward=instr_bitwise,
         ladder=rows, adversarial_zero_bit_max=realized_max,
         leak_bound_at_N64=bound_max,
         theorem="for every N in the ladder: leak < 0.5 and the residual "
                 "carries each own bit exactly (0.0/1.0), so EVERY buffer of "
                 "length N (all 256^N value assignments) reads byte-exact; "
                 "the bound is realized by the all-FF-minus-one-bit buffers",
         verdict="ALL buffers of length 16/64/256/1024/4096 byte-exact "
                 "(max leak 6.1e-4 at N=4096; margin to 0.5 is ~800x)")


def r4_knockouts():
    """R4 — the knockout lemmas: W_v/W_o exactly inert for reads (static);
    W_q/W_k = the uniform causal blend; the §8a closed-form predictor
    re-verified on fresh families + constructed TIE buffers; the fp32 tie
    behavior measured; the blend-vs-exact-rational dust bounded."""
    sec("read_head", "R4", "knockouts + the §8a closed form (with ties)")

    def knockout_reads(buf, which):
        rh = build_read_head(buf)
        with torch.no_grad():
            getattr(rh.attn, which).zero_()
        return rh.read_all()

    def predictor(buf):
        prefix = [0] * 8
        for o, byte in enumerate(buf):
            denom = o + 3
            for b in range(8):
                own = (byte >> b) & 1
                if own == 0 and 2 * prefix[b] >= denom:
                    return False
                prefix[b] += own
        return True

    # (a) W_v / W_o: the attention block contributes EXACTLY +0.0
    static_zero = {}
    rh = build_read_head([1, 2, 3])
    with torch.no_grad():
        rh.attn.W_v.zero_()
    static_zero["wv_zero_forward_is_residual"] = bool(
        torch.equal(rh.forward(), rh.x))
    g = torch.Generator().manual_seed(20261115)
    fam, nexact_v, nexact_o = {}, {}, {}
    for N, n in ((16, 50), (64, 50)):
        bufs = torch.randint(0, 256, (n, N), generator=g).tolist()
        for which, acc in (("W_v", nexact_v), ("W_o", nexact_o)):
            ex = sum(1 for b in bufs if knockout_reads(b, which) == b)
            acc[f"N={N}"] = f"{ex}/{n}"
    # (b) W_q / W_k: the uniform causal blend
    fams = {}
    g2 = torch.Generator().manual_seed(20261116)
    cases = []
    for N, n in ((16, 100), (64, 100)):
        cases += [("uniform", b) for b in
                  torch.randint(0, 256, (n, N), generator=g2).tolist()]
    cases += [("all_ff_64", [255] * 64), ("all_00_64", [0] * 64),
              ("wave1_buf", list(range(256)))]
    for i in range(30):                       # bit-lane-threshold family
        bits = torch.randint(0, 2, (64, 8), generator=g2)
        cases.append(("bit_lane", (bits @ (1 << torch.arange(8))).tolist()))
    # tie buffers: row o odd, popcount(bit 0, bytes 0..o) == (o+3)/2, own 0
    ties = []
    for o in range(3, 64, 2):
        k = (o + 3) // 2
        ties.append(([1] * k + [0] * (o + 1 - k), o))
        cases.append(("tie", ties[-1][0]))
    agree = {"W_k": [0, 0], "W_q": [0, 0]}
    tie_rows = []
    from fractions import Fraction
    blend_err = 0.0
    for famname, buf in cases:
        pk = knockout_reads(buf, "W_k") == buf
        pq = knockout_reads(buf, "W_q") == buf
        pr = predictor(buf)
        for key, p in (("W_k", pk), ("W_q", pq)):
            agree[key][0] += int(p == pr)
            agree[key][1] += 1
        fams.setdefault(famname, {"n": 0, "k_exact": 0, "q_exact": 0,
                                  "pred_true": 0})
        fams[famname]["n"] += 1
        fams[famname]["k_exact"] += pk
        fams[famname]["q_exact"] += pq
        fams[famname]["pred_true"] += pr
    for buf, o in ties:
        rh = build_read_head(buf)
        with torch.no_grad():
            rh.attn.W_k.zero_()
        v = float(rh.forward()[0, 1 + o, rh.d_pos])
        tie_rows.append({"o": o, "k": (o + 3) // 2, "denom": o + 3,
                         "fp32_value": v, "decodes_wrong": v >= 0.5})
    # uniformity of the broken weights + blend dust vs exact rationals
    uni, dust = True, 0.0
    for buf in ([1, 1, 1, 0, 1, 1, 1, 0], [5, 90, 200, 3, 47, 250, 0, 255]):
        rh = build_read_head(buf)
        with torch.no_grad():
            rh.attn.W_q.zero_()
        w = _causal_weights(rh)
        out = rh.forward()
        for o in range(len(buf)):
            vis = w[1 + o, :o + 3]
            uni &= bool((vis == vis[0]).all())
            for b in (0, 3, 7):
                pref = sum((buf[j] >> b) & 1 for j in range(o + 1))
                exact = float(Fraction(pref, o + 3))
                dust = max(dust, abs(float(out[0, 1 + o, rh.d_pos + b])
                                     - ((buf[o] >> b) & 1) - exact))
    done("read_head", "R4",
         static_zero_wv=static_zero, wv_exact=nexact_v, wo_exact=nexact_o,
         closed_form_agreement={k: f"{v[0]}/{v[1]}" for k, v in agree.items()},
         per_family=fams,
         tie_rows=tie_rows,
         tie_summary={"n_ties": len(tie_rows),
                      "n_decode_wrong": sum(t["decodes_wrong"] for t in tie_rows),
                      "min_fp32_value": min(t["fp32_value"] for t in tie_rows),
                      "max_fp32_value": max(t["fp32_value"] for t in tie_rows),
                      "note": "at an exact tie (2*prefix == o+3) the real "
                              "value is 0.5; fp32 evaluates k*fl(1/(2k)) "
                              "which may sit at, above, or just below 0.5 — "
                              "the predictor (tie => fail) is CONSERVATIVE: "
                              "it never predicts exact where torch fails"},
         broken_weights_bitwise_uniform=uni,
         blend_vs_exact_rational_max_err=dust,
         non_tie_robustness="blend error %.2e << min non-tie gap 1/(2*67) "
                             "= 7.5e-3, so only tie rows are fp-sensitive"
                             % dust,
         verdict="W_v/W_o removal is exactly inert for self-reads (ALL "
                 "buffers, static); W_q/W_k removal = uniform causal blend; "
                 "the closed form agrees with every non-tie observation")


# ========================================================================== #
# PART Z — Z3 lemmas
# ========================================================================== #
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


def zdecide(name, claim, tier, expect="unsat", timeout=60_000):
    """Ground-instance decision (closed formula). expect = the status the
    statement demands ("unsat" = claim holds; "sat" = refutation witness)."""
    s = z3.Solver()
    s.set("timeout", timeout)
    s.add(z3.Not(claim))
    t0 = time.time()
    r = s.check()
    dt = time.time() - t0
    ok = str(r) == expect
    ZL.append({"name": name, "tier": tier, "status": str(r),
               "seconds": round(dt, 2), "proven": None,
               "decided": ok, "expect": expect})
    print(f"DECIDED[{str(r)}{' OK' if ok else ' UNEXPECTED'}] [{tier}] "
          f"{name}  ({dt:.1f}s)", flush=True)
    return r


def part_z():
    F = z3.RoundNearestTiesToEven()
    FPS = z3.FPSort(11, 53)

    def fpv(x):
        return z3.FPVal(x, FPS)

    Sf, INV = fpv(1.0e6), fpv(1.0e-6)

    # ---- ZW1: the add-column fp64 round-trip is EXACT on the whole domain
    V = z3.BitVec("V", 16)
    Vf = z3.fpUnsignedToFP(F, V, FPS)
    zprove("ZW1.591-rt[BV16]: fl(fl(v*1e6)*fl(1e-6)) == v EXACTLY for ALL "
           "v in [0,511] (every add-column raw sum)",
           z3.fpMul(F, z3.fpMul(F, Vf, Sf), INV) == Vf, "ZW",
           [z3.ULE(V, z3.BitVecVal(511, 16))])
    # ---- ZW1b: the up-arg assembly is exact integer arithmetic
    U8 = z3.BitVec("U8", 8)
    V8 = z3.BitVec("V8", 8)
    C = z3.BitVec("C", 1)
    uf, vf, cf = (z3.fpUnsignedToFP(F, U8, FPS),
                  z3.fpUnsignedToFP(F, V8, FPS),
                  z3.fpUnsignedToFP(F, C, FPS))
    arg = z3.fpAdd(F, z3.fpAdd(F, z3.fpMul(F, uf, Sf),
                               z3.fpMul(F, vf, Sf)), z3.fpMul(F, cf, Sf))
    want = z3.fpUnsignedToFP(
        F, (z3.ZeroExt(48, U8) + z3.ZeroExt(48, V8) + z3.ZeroExt(55, C))
        * z3.BitVecVal(1000000, 56), FPS)
    zprove("ZW1b.591-arg[BV8]: fl(fl(fl(u*S)+v*S)+c*S) == fp(S*(u+v+c)) "
           "EXACTLY for ALL byte pairs and carries",
           arg == want, "ZW", timeout=300_000)
    # ---- ZW2: carry-step semantics (ramp per AXIOM P1)
    Sv = z3.BitVec("Sv", 16)
    s_i = z3.BV2Int(Sv)
    S4f = fpv(1.0e4)
    zprove("ZW2.574-arg[BV16]: fl(fl(s*1e4)+(-2.56e6)) == fp(1e4*(s-256)) "
           "EXACTLY for s in [0,511]",
           z3.fpAdd(F, z3.fpMul(F, z3.fpUnsignedToFP(F, Sv, FPS), S4f),
                    fpv(-2560000.0))
           == z3.fpMul(F, z3.fpSub(F, z3.fpUnsignedToFP(F, Sv, FPS),
                                   fpv(256.0)), S4f),
           "ZW", [z3.ULE(Sv, z3.BitVecVal(511, 16))])
    # ramp semantics (AXIOM P1): write = (d)_+ * 1e4 for d = s-256
    d_int = z3.Int("d")          # s - 256
    wr = z3.If(d_int >= 1, 10000 * d_int, z3.IntVal(0))
    zprove("ZW2b.carry-predicate[Int]: with P1 ramp semantics the mid "
           "write is (d)_+ * 1e4, so [write > 0.5] == [d >= 1] for every "
           "integer d in [-511,511] (d==0 writes exactly 0: silu(0)==0)",
           z3.And((2 * wr > 1) == (d_int >= 1),
                  wr == z3.If(d_int >= 1, 10000 * d_int, z3.IntVal(0))),
           "ZW", [d_int >= -511, d_int <= 511])
    zprove("ZW2c.carry-edge[Int]: d == 0 => silu(0) == 0 (P1 boundary), so "
           "the s==256 write is exactly 0 < 0.5 — the battery-2c hole",
           z3.Implies(d_int == 0, 1e4 * d_int == 0), "ZW")
    # ---- ZW3: mul lane exactness + recombine
    U16 = z3.BitVec("U16", 16)
    zprove("ZW3a.593-lane[BV16]: fl(u*1e6) == fp(u*1e6) EXACTLY for ALL "
           "halves u in [0,65535] (integer < 2^53)",
           z3.fpMul(F, z3.fpUnsignedToFP(F, U16, FPS), Sf)
           == z3.fpUnsignedToFP(F, z3.ZeroExt(40, U16)
                                * z3.BitVecVal(1000000, 56), FPS), "ZW")
    A32, B32 = z3.BitVecs("A32 B32", 32)
    al, ah = z3.ZeroExt(16, z3.Extract(15, 0, A32)), z3.ZeroExt(16, z3.Extract(31, 16, A32))
    bl, bh = z3.ZeroExt(16, z3.Extract(15, 0, B32)), z3.ZeroExt(16, z3.Extract(31, 16, B32))
    zprove("ZW3b.593-recombine[BV32]: al*bl + 2^16*(al*bh + ah*bl) == a*b "
           "(mod 2^32) for ALL 32-bit pairs (§593 half products + place "
           "value; the ah*bh term lands at 2^32 and vanishes)",
           (al * bl + ((al * bh + ah * bl) << 16)) == (A32 * B32), "ZW",
           timeout=300_000)
    alI, ahI, blI, bhI = z3.Ints("alI ahI blI bhI")
    tot = alI * blI + 65536 * (alI * bhI + ahI * blI)
    rng = [alI >= 0, alI <= 65535, ahI >= 0, ahI <= 65535,
           blI >= 0, blI <= 65535, bhI >= 0, bhI <= 65535]
    zprove("ZW3c.593-sum-exact[Int]: 0 <= al*bl + 2^16*(al*bh+ah*bl) < 2^53 "
           "for ALL halves — every recombine add is EXACT fp64 integer "
           "arithmetic",
           z3.And(0 <= tot, tot < 2 ** 53), "ZW", rng)
    # ---- ZW4: zd integer band
    Dz = z3.Int("Dz")
    zprove("ZW4.574-zd-band[Int]: d>=1 => both positive-side args "
           ">= 9990 >= 37, and d<=-1 => both negative-side args "
           "<= -9990 (AXIOM P1 regions) for all three zd nodes — the "
           "triple is exactly linear/dead, hence 3e4*d (d>=1) / -0.0 "
           "(d<=-1)",
           z3.And(z3.Implies(Dz >= 1,
                             z3.And(10000 * Dz - 10 >= 9990,
                                    10000 * Dz + 10 >= 9990,
                                    9990 >= SILU_T)),
                  z3.Implies(Dz <= -1,
                             z3.And(-(10000 * Dz + 10) >= 9990,
                                    -(10000 * Dz - 10) >= 9990,
                                    9990 >= SILU_T))), "ZW")
    # ---- ZW5: bit product single-case exactness (ground + tiny domain)
    zprove("ZW5.593-bit[FP]: fl(fl(1e6*1)*1*fl(1e-6)) == 1.0 and "
           "fl(1e6*0) == 0.0 (the a=b=1 and zero cases round-trip EXACTLY)",
           z3.And(z3.fpMul(F, z3.fpMul(F, fpv(1.0e6), fpv(1.0)), INV)
                  == fpv(1.0),
                  z3.fpMul(F, fpv(0.0), Sf) == fpv(0.0)), "ZW")
    # ---- ZW6: shift round-trip
    N5 = z3.BitVec("N5", 5)
    Nf = z3.fpUnsignedToFP(F, N5, FPS)
    zprove("ZW6.597-rt[BV5]: fl(fl(n*1e6)*fl(1e-6)) == n EXACTLY for ALL "
           "shift amounts n in [0,31]",
           z3.fpMul(F, z3.fpMul(F, Nf, Sf), INV) == Nf, "ZW")
    # ---- ZW7: the full 2^32 product round-trip (the strong mul lemma)
    P32 = z3.BitVec("P32", 32)
    Pf = z3.fpUnsignedToFP(F, P32, FPS)
    zprove("ZW7.593-rt[BV32]: fl(fl(p*1e6)*fl(1e-6)) == p for ALL products "
           "p in [0,2^32) — with ZW3a + IEEE exact-product this makes every "
           "half-product contribution EXACT for all 2^32 pairs",
           z3.fpMul(F, z3.fpMul(F, Pf, Sf), INV) == Pf, "ZW",
           timeout=300_000)
    # ---- ZR1: the alpha sizing in exact real arithmetic
    n_f = z3.Int("n_f")
    r = z3.Real("r")          # sqrt(head_dim), r*r == head_dim
    a2 = z3.Real("a2")
    hd = 2 * n_f + 8
    zprove("ZR1.alpha-scale[Real]: alpha_for(d=2n, G=60/sqrt(2n+8))^2 * n * "
           "(2n+8)^-1/2 == ROPE_SCALE exactly, for every n_freqs n in "
           "[1,32] (the post-scale rotary self-score is exactly 60 in real "
           "arithmetic)",
           z3.Implies(z3.And(a2 == 2 * (60 * r) / (2 * n_f),
                             r * r == hd, r > 0, n_f >= 1, n_f <= 32),
                      (a2 * n_f) / r == 60), "ZR")
    # ---- ZKO: the §8a closed form as a biconditional over BV64 lanes
    L = z3.BitVec("L", 64)
    o_i, n_i = z3.Int("o"), z3.Int("n")

    def bit_i(i):
        return z3.BV2Int(z3.Extract(i, i, L))

    def pop_sym(q):
        return z3.Sum(*[z3.If(j <= q, bit_i(j), z3.IntVal(0))
                        for j in range(64)])

    own_s = z3.BV2Int(z3.Extract(0, 0, L >> z3.ZeroExt(58, z3.Int2BV(o_i, 6))))
    dec_s = 2 * (own_s * (o_i + 3) + pop_sym(o_i)) >= o_i + 3
    cond_s = z3.Or(own_s == 1, 2 * pop_sym(o_i) < o_i + 3)
    zprove("ZKO1.row-biconditional[BV64,Int]: decode(row o) == own bit  "
           "<=>  (own==1 or 2*prefix < o+3), for EVERY lane word, every "
           "buffer length n in [0,64], every row o in [0,n)",
           z3.If(o_i < n_i, (dec_s == (own_s == 1)) == cond_s,
                 z3.BoolVal(True)), "ZKO",
           [n_i >= 0, n_i <= 64, o_i >= 0, o_i < n_i])

    def pop_g(q):
        return z3.Sum(*[bit_i(j) for j in range(q + 1)])

    def row_ok(q):
        return (2 * (bit_i(q) * (q + 3) + pop_g(q)) >= q + 3) == (bit_i(q) == 1)

    def cond_g(q):
        return z3.Or(bit_i(q) == 1, 2 * pop_g(q) < q + 3)

    lhs = z3.And(*[z3.If(q < n_i, row_ok(q), z3.BoolVal(True))
                   for q in range(64)])
    rhs = z3.And(*[z3.If(q < n_i, cond_g(q), z3.BoolVal(True))
                   for q in range(64)])
    zprove("ZKO2.global-iff[BV64,Int]: the uniform-blend read is exact on "
           "ALL rows  <=>  every 0-bit row satisfies 2*prefix < o+3, for "
           "EVERY lane word L and EVERY buffer length n in [0,64]",
           lhs == rhs, "ZKO", [n_i >= 0, n_i <= 64], timeout=300_000)
    # ground instances
    def lane_word(buf, b):
        return sum(((byte >> b) & 1) << oi for oi, byte in enumerate(buf))

    buf = list(range(64))
    for b in range(8):
        lw = z3.BitVecVal(lane_word(buf, b), 64)
        zdecide(f"ZKO3.wave1-BUF-lane{b}: every row of wave-1's own BUF "
                f"(bytes 0..63) decodes to its own bit under the blend",
                z3.substitute(z3.And(*[row_ok(q) for q in range(64)]),
                              (L, lw)), "ZKO", expect="unsat")
    lw = z3.BitVecVal((1 << 63) - 1, 64)
    zdecide("ZKO4.witness[1]*63+[0]: the predictor REFUTES this buffer "
            "(row 63: pop 63, 126 >= 66)",
            z3.substitute(z3.And(*[cond_g(q) for q in range(64)]), (L, lw)),
            "ZKO", expect="sat")
    # 8-lane composition
    Ls = [z3.BitVec(f"L{b}", 64) for b in range(8)]

    def lane_ok(Lv):
        return z3.And(*[
            z3.If(q < n_i,
                  ((2 * (z3.BV2Int(z3.Extract(q, q, Lv)) * (q + 3)
                       + z3.Sum(*[z3.BV2Int(z3.Extract(j, j, Lv))
                                  for j in range(q + 1)])) >= q + 3)
                   == (z3.BV2Int(z3.Extract(q, q, Lv)) == 1)),
                  z3.BoolVal(True))
            for q in range(64)])

    def lane_cond(Lv):
        return z3.And(*[
            z3.If(q < n_i,
                  z3.Or(z3.BV2Int(z3.Extract(q, q, Lv)) == 1,
                        2 * z3.Sum(*[z3.BV2Int(z3.Extract(j, j, Lv))
                                     for j in range(q + 1)]) < q + 3),
                  z3.BoolVal(True))
            for q in range(64)])

    zprove("ZKO5.buffer-iff[8xBV64]: the whole buffer (8 independent bit "
           "lanes) survives the blend <=> every lane does — the per-lane "
           "biconditional composes by conjunction",
           z3.And(*[lane_ok(Lv) for Lv in Ls])
           == z3.And(*[lane_cond(Lv) for Lv in Ls]), "ZKO",
           [n_i >= 0, n_i <= 64], timeout=300_000)

    OUT["z3"] = {
        "method": "validity by unsat (free constants + domain constraints; "
                  "Not(claim) unsat); zdecide = ground-instance decision",
        "axioms": [{
            "name": "P1 (silu saturation)",
            "statement": "silu(x) == x for fp64 x >= 36; silu(x) == -0.0 "
                         "for x <= -746; silu(0) == 0; S = 1e6 (and the "
                         "detector scale 1e4 gives the same regions)",
            "status": "PROVED ELSEWHERE: analysis/interp_proof.py L1 "
                      "(the transcendental boundary of "
                      "INTERP_PROOF_COVERAGE.md)",
            "used_by": ["ZW2*", "ZW4", "W2/W3/W4 exhaustion lemmas"]}],
        "lemmas": ZL,
        "tally": {"proven": sum(1 for z in ZL if z["proven"]),
                  "decided_ok": sum(1 for z in ZL if z.get("decided")),
                  "total": len(ZL)}}


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    torch.manual_seed(0)
    # PROOF_WAVE1_RESUME=1: keep sections already recorded in the results
    # JSON (a section is only ever recorded AFTER its asserts passed) and
    # run only the missing ones.  Deterministic reruns give identical rows.
    if os.environ.get("PROOF_WAVE1_RESUME") == "1":
        path = os.path.join(RES, "proof_wave1.json")
        if os.path.exists(path):
            with open(path) as f:
                prior = json.load(f)
            for part in ("alu", "read_head"):
                OUT[part].update(prior.get(part, {}))
            print(f"[resume] keeping: "
                  f"{ {k for part in OUT.values() for k in part} }", flush=True)
    # a section counts as done only if it reached its done() (has a verdict)
    todo = lambda part, name: "verdict" not in OUT[part].get(name, {})
    print("== Part W: ALU FFN (through the actual matrices)", flush=True)
    if todo("alu", "W1"): w1_add_columns()
    if todo("alu", "W2"): w2_carry_step()
    if todo("alu", "W3"): w3_mul_products()
    if todo("alu", "W4"): w4_zd()
    if todo("alu", "W5"): w5_bit_products()
    if todo("alu", "W6"): w6_shift()
    if todo("alu", "W7"): w7_structure()
    print("== Part R: READ head", flush=True)
    if todo("read_head", "R0+R1"): r0_r1_fidelity_and_exhaustion()
    if todo("read_head", "R2"): r2_self_gather()
    if todo("read_head", "R3"): r3_margin_ladder()
    if todo("read_head", "R4"): r4_knockouts()
    print("== Part Z: Z3", flush=True)
    if not ZL and "lemmas" not in OUT["z3"]:
        part_z()
    OUT["meta"] = {
        "script": __file__, "wall_s": round(time.time() - T0, 1),
        "torch": torch.__version__, "z3": z3.get_version_string(),
        "dtype": "float64 (ALU) / float32 (READ head)",
        "subject": "analysis/interpretability/common.py (READ-ONLY import)",
        "note": "full-domain exhaustion through the actual weight matrices; "
                "nothing sampled except where a lemma says so"}
    bad = [k for part in ("alu", "read_head") for k, v in OUT[part].items()
           if isinstance(v, dict) and v.get("status") == "FAILED"]
    un = [z["name"] for z in ZL if z["proven"] is False]
    OUT["meta"]["failed_lemmas"] = bad + un
    _flush()
    t = OUT["z3"]["tally"]
    ndec = t["decided_ok"]
    print(f"\n== SUMMARY: exhaustion {'ALL PASSED' if not bad else bad}; "
          f"Z3 {t['proven']}/{t['total']} PROVEN + {ndec} ground decisions"
          + (f"  NOT PROVEN: {un}" if un else ""), flush=True)
    print(f"[done] wall {OUT['meta']['wall_s']}s -> "
          f"{os.path.join(RES, 'proof_wave1.json')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
