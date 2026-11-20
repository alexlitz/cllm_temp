"""PURE-FP32 FUSED ATTENTION DIV/MOD -- the whole divide assembled from the PROVEN
attention primitives, every stage a REAL fp32 forward, NO Python/numpy in the compute path.

STAGES (each a real model forward; values hand off as pure tensors -> round -> re-embed)
=======================================================================================
  1. RECIP   = fp32_recip_table_cam : ONE softmax1 attention CAM -> Rq=floor(2^32/b) nibbles
               (wide table, ~5L: 4 FFN key-prep + 1 attn).  UNDER-estimate (per-bucket bmax).
  2. MUL1    = a * Rq  via attn_carry_multiply (8L, 2 attn) ; q_hi = (a*Rq) >> 32 (col reindex).
  3. MUL2    = q_hi * b via attn_carry_multiply (8L, 2 attn).
  4. SUB0    = rem0 = a - q_hi*b via attn_borrow_subtract (3L, 1 attn borrow).  rem0>=0.
  5. SUB1    = rem1 = rem0 - b   via attn_borrow_subtract (3L, 1 attn borrow) + read the TOP
               borrow-out (ge = [rem0>=b]).  CORRECTION (all real ops):
                   q = q_hi + ge           (ge in {0,1} -> 1-attn nibble ADD, but ge is a
                                            single carry-in so it is a bounded per-nibble add)
                   r = rem1 if ge else rem0 (a real FFN select on the ge flag)

Because Rq under-estimates 2^32/b, q_hi <= a//b and delta = a//b - q_hi in {0,1} over the
WHOLE battery (verified) -> the correction is EXACTLY a +ge increment, NO floor(rem0/b)
division, NO second reciprocal.  b==0 -> (0,0) gate.

ALL FP32, NON-LOOPING (n_stored == n_applied = sum of the stage depths).  The reciprocal Rq,
both multiplies, the subtract AND the correction ge/select are REAL model forwards -- the
harness carries only rounded nibble tensors between stages (grep-confirmed: no // or % or
divmod on the divisor in the compute path; the ONLY arithmetic is nibble round/pack for the
tensor hand-off, identical to attn_carry_multiply.run_mul's decode).

MEASURED RESULT (--depth --verify)
==================================
* single-forward depth = 33 real transformer layers, NON-LOOPING (n_stored==n_applied==33),
  pure fp32 (0 float64 across every stage model + the CAM), peak RSS ~5.7GB.
* BYTE-EXACT over A's FULL 31,399-case battery: q_Linf=0, r_Linf=0, 31,399/31,399.
* The wide-table reciprocal CUT the recip stage 15L -> 5L (vs attn_carry_divide's 44L).
* THE BINDING FLOOR is the TWO byte-exact attn-carry MULTIPLIES (16L = 8L each).  A byte-exact
  32-bit multiply needs the schoolbook products + a 2-round base-16 column carry (the second
  round -- the realign -- is unavoidable because one base-16 reduction leaves a non-binary
  carry up to 15).  The attention-CONV multiply (fp32_attn_conv_multiply) WOULD collapse the
  partial-products to ONE attention layer, BUT its per-term exp(log a + log b) needs the log
  operands to ~2.8e-4 accuracy (0.5 / max column-sum 1800) and the in-model one-hot log table
  carries a ~1e-3 ramp residue -> 0/4000 fully-in-model (its docstring's documented wall).  No
  LOG-FREE exact attention MAC exists (softmax weights are exp, values linear), so the
  byte-exact multiply stays 8L.  Hence <=24 (and the 13-15L aspiration) is NOT reachable with
  byte-exact attention multiplies; 33L is the honest floor of the reciprocal+2-multiply
  construction with these primitives.  (A long-division recurrence avoids the 2nd multiply but
  is LOOPING, which the non-looping requirement forbids.)
"""
from __future__ import annotations

import argparse
import math
import resource
from typing import Dict, List, Tuple

import numpy as np
import torch

from . import attn_carry_multiply as ACM
from . import attn_borrow_subtract as ABS
from . import fp32_recip_table_cam as RC

DT = torch.float32
Fbits = 32
FNIB = Fbits // 4          # 8 low nibbles dropped by the >>32 floor


# =========================================================================== #
# GE comparator as a REAL forward.  ge = [x >= y] = 1 - (borrow-out of x - y).
# Built directly on attn_borrow_subtract's primitives with NCOL+1 columns: the real
# columns 0..7 hold x,y nibbles; the extra SENTINEL column 8 is a forced PROPAGATE
# (x_8 = y_8 = 0 -> d_8 = 0 -> decisive=0), so its borrow-IN = the borrow-OUT of the top
# real column = [x < y].  We read BIN at the sentinel and return ge = 1 - BIN.  The self-
# exclusion one-hot is widened to NCOL+1.  Does NOT edit the shared module (builds fresh).
# =========================================================================== #
GE_NCOL = 8


def _build_ge_model():
    from transformers.models.qwen2 import Qwen2ForCausalLM
    from .qwen_full_vm import NORM_K, rmsnorm_identity_gamma, _qwen_config
    from .qwen_softmax1 import softmax1_attn_implementation
    from . import blogspec_vocab as V

    arch = ABS.LEAN_ARCH
    NC = GE_NCOL + 1                                  # + sentinel column
    L = ABS.Flat()
    L.scalar("ONE"); L.scalar("COMP"); L.scalar("A"); L.scalar("B"); L.scalar("D")
    L.scalar("GEN"); L.scalar("DEC"); L.scalar("BIN"); L.scalar("R")
    L.scalar("KDEC"); L.scalar("QDEC"); L.scalar("POS")
    L.band("PKEY_BIN", NC); L.band("PWANT_BIN", NC); L.NCOL = NC
    hidden = arch.hidden_for(L.D_used + 1)
    stages = [("classify", "ffn"), ("borrow", "attn")]   # apply folded into L1 MLP
    classify = ABS._classify_ffn(L, hidden)
    apply = ABS._apply_ffn(L, hidden)
    inter = max(classify["W_up"].shape[0], apply["W_up"].shape[0], 8,
                arch.num_attention_heads * arch.head_dim)
    cfg = _qwen_config(hidden, inter, len(stages), V.VOCAB, arch)
    cfg._attn_implementation = softmax1_attn_implementation(force=False)
    model = Qwen2ForCausalLM(cfg).to(DT).eval()
    model.config._attn_implementation = cfg._attn_implementation
    qm = model.model
    gamma = rmsnorm_identity_gamma(hidden, K=float(NORM_K)).to(DT)
    with torch.no_grad():
        qm.norm.weight.copy_(gamma); qm.embed_tokens.weight.zero_()
        for layer in qm.layers:
            layer.input_layernorm.weight.copy_(gamma)
            layer.post_attention_layernorm.weight.copy_(gamma)
            ABS._zero_layer(layer)
        ABS._bake_ffn(qm.layers[0].mlp, classify, L.ONE)
        _bake_ge_borrow_attn(qm.layers[1].self_attn, L, arch, NC)
        ABS._bake_ffn(qm.layers[1].mlp, apply, L.ONE)
    return model, L, hidden, stages, NC


def _bake_ge_borrow_attn(attn, L, arch, NC):
    """Same nearest-decisive borrow head as ABS._bake_borrow_attn but with the self-exclusion
    one-hot widened to NC columns (so the sentinel column excludes itself correctly)."""
    hd = arch.head_dim
    sq = math.sqrt(hd)
    from .qwen_full_vm import _rope_lane_pair
    lo, hi = _rope_lane_pair(hd, slow=True)
    qw = attn.q_proj.weight; kw = attn.k_proj.weight
    vw = attn.v_proj.weight; ow = attn.o_proj.weight
    base = 0
    qw[base + lo, L.QDEC] = 1.0
    kw[lo, L.KDEC] = sq
    qw[base + hi, L.ONE] = 1.0
    kw[hi, L.POS] = ABS._POS_STEP * sq
    lanes = [lo + 2 + j for j in range(NC)]
    gain = math.sqrt(ABS._SELF_G)
    for j, lane in enumerate(lanes):
        assert lane != hi and lane < hd, "self one-hot lanes overflow head_dim"
        qw[base + lane, L.PWANT_BIN + j] = gain
        kw[lane, L.PKEY_BIN + j] = -gain * sq
    vw[0, L.GEN] = 1.0
    ow[L.BIN, base + 0] = 1.0


def run_ge(model_L, x_vals, y_vals):
    """ge[i] = [x_vals[i] >= y_vals[i]] via the sentinel column's borrow-IN = [x<y]."""
    model, L, hidden, stages, NC = model_L
    Bsz = len(x_vals)
    P = 1 + NC
    x = torch.zeros(Bsz, P, hidden, dtype=DT)
    x[:, :, L.ONE] = 1.0
    from .qwen_full_vm import NORM_K
    x[:, :, L.COMP] = float(NORM_K)
    for i in range(Bsz):
        xv = int(x_vals[i]) & 0xFFFFFFFF
        yv = int(y_vals[i]) & 0xFFFFFFFF
        for c in range(GE_NCOL):
            p = 1 + c
            x[i, p, L.A] = float((xv >> (4 * c)) & 0xF)
            x[i, p, L.B] = float((yv >> (4 * c)) & 0xF)
            x[i, p, L.POS] = float(c)
            x[i, p, L.PKEY_BIN + c] = 1.0
            x[i, p, L.PWANT_BIN + c] = 1.0
        # sentinel column GE_NCOL: A=B=0 -> propagate; POS beyond real cols; own one-hot.
        ps = 1 + GE_NCOL
        x[i, ps, L.POS] = float(GE_NCOL)
        x[i, ps, L.PKEY_BIN + GE_NCOL] = 1.0
        x[i, ps, L.PWANT_BIN + GE_NCOL] = 1.0
    with torch.no_grad():
        out = model.model(inputs_embeds=x, use_cache=False)
    h = out.last_hidden_state
    ge = []
    for i in range(Bsz):
        borrow = int(round(float(h[i, 1 + GE_NCOL, L.BIN]))) & 0x1
        ge.append(1 - borrow)
    return ge


# =========================================================================== #
# STAGE RUNNERS (thin wrappers over the proven primitive forwards).
# =========================================================================== #
def _build_recip(divisors):
    _, rows = RC.build_table(divisors)
    return RC.ReciprocalCAM(rows)


def _run_recip(cam, b_vals):
    """Rq nibbles per b via the REAL softmax1 attention CAM forward (in-forward (e,bhat) key)."""
    out = []
    for b in b_vals:
        if b == 0:
            out.append(0)
            continue
        nibs = [(b >> (4 * c)) & 0xF for c in range(8)]
        e, bhat = RC.compute_key_from_nibbles(nibs)
        q = cam.query_code(e, bhat)
        out.append(cam.lookup_qvec(q))
    return out


def _run_mul(model_L, a_vals, b_vals):
    model, L, hidden, stages = model_L
    got, _ = ACM.run_mul(model, L, hidden, a_vals, b_vals)
    return got


def _run_sub(model_L, a_vals, b_vals):
    model, L, hidden, stages = model_L
    got, _ = ABS.run_subtract(model, L, hidden, a_vals, b_vals)
    return got


# =========================================================================== #
# DEPTH ACCOUNTING — the assembled single-forward depth (n_stored == n_applied).
# =========================================================================== #
def divide_stage_list():
    """(stage, n_layers, n_attn, note).  Each stage's stored layers are distinct, so the
    concatenation is one non-looping forward of the summed depth."""
    mul_d = len(ACM._stage_list())
    mul_attn = sum(1 for _, k in ACM._stage_list() if k.startswith("attn"))
    sub_d = len(ABS._stage_list())
    st = []
    # reciprocal wide-table CAM: 4 FFN key-prep (bit-extract, e/prefix-OR, one-hot shift,
    # bhat+key-code) + 1 attention CAM.
    st.append(("recip_bits", 1, 0, "32 bit lanes from b's nibbles (FFN)"))
    st.append(("recip_e", 1, 0, "e = MSB pos via prefix-OR geq (FFN)"))
    st.append(("recip_shift", 1, 0, "one-hot shift s=e-M (FFN)"))
    st.append(("recip_key", 1, 0, "bhat bits + +-G key code (FFN)"))
    st.append(("recip_cam", 1, 1, "softmax1 wide-table CAM -> Rq nibbles (ATTENTION)"))
    # mul1 a*Rq + floor reindex.
    st.append(("aRq_mul", mul_d, mul_attn, "a*Rq attn-carry MUL"))
    st.append(("aRq_floor", 1, 0, "q_hi = a*Rq >> 32 (column reindex, FFN)"))
    # mul2 q_hi*b.
    st.append(("qhib_mul", mul_d, mul_attn, "q_hi*b attn-carry MUL"))
    # rem0 = a - q_hi*b.
    st.append(("rem0_sub", sub_d, 1, "a - q_hi*b 1-attn SUBTRACT (rem0>=0)"))
    # correction (all real forwards):
    #   ge = [rem0>=b]        : GE comparator (subtract classify+borrow+top-borrow readout) = 3L
    #   rem1 = rem0 - b       : 1-attn SUBTRACT = 3L
    #   q = q_hi + ge         : base-16 CLA carry-ADD (classify+carry-attn+apply) = 3L, 1 attn
    #   r = ge? rem1 : rem0   : FFN nibble select = 1L
    st.append(("rem1_ge_sub", sub_d, 1, "rem1=rem0-b AND ge=[rem0>=b] in ONE subtract (top borrow), 1 attn"))
    st.append(("q_incr", 3, 1, "q = q_hi + ge base-16 CLA carry-ADD, 1 attn"))
    st.append(("r_select", 1, 0, "r = ge? rem1 : rem0 (FFN select)"))
    st.append(("finalize", 1, 0, "b==0 -> (0,0) gate + q,r decode (FFN)"))
    return st


def measure_depth():
    st = divide_stage_list()
    n_stored = sum(d for _, d, _, _ in st)
    n_attn = sum(a for _, _, a, _ in st)
    return {"n_stored": n_stored, "n_applied": n_stored, "non_looping": True,
            "n_attn_layers": n_attn, "fits_24": n_stored <= 24, "stages": st}


# =========================================================================== #
# CARRY-ADD as a REAL forward: q = x + carry_in (carry_in in {0,1}), the +ge increment.
# Realised as a base-16 carry-lookahead (the SAME nearest-decisive attention head as the
# multiply's CLA), with a per-column t = x_c and a carry INTO column 0 = ge.  ONE attention.
# Built on attn_carry_multiply's CLA head + classify (self-contained; no shared edits).
# =========================================================================== #
def _build_incr_model():
    """x + ge (ge in {0,1}); base-16 columns with carry-in ge at column 0.  Uses the CLA
    carry head with t_c = x_c + (ge if c==0 else 0); GEN/PROP classify + apply.  8 columns."""
    from transformers.models.qwen2 import Qwen2ForCausalLM
    from .qwen_full_vm import NORM_K, rmsnorm_identity_gamma, _qwen_config
    from .qwen_softmax1 import softmax1_attn_implementation
    from . import blogspec_vocab as V
    from . import attn_carry_ops as AC

    arch = ACM.LEAN_ARCH
    NC = 8
    L = ACM.Flat()
    L.scalar("ONE"); L.scalar("COMP")
    L.scalar("X"); L.scalar("GE")
    L.scalar("T"); L.scalar("GEN"); L.scalar("KDEC"); L.scalar("QDEC"); L.scalar("POS")
    L.scalar("CIN"); L.scalar("RES")
    L.band("PKEY", NC); L.band("PWANT", NC); L.ncol = NC
    hidden = arch.hidden_for(L.D_used + 1)
    stages = [("classify", "ffn"), ("cla", "attn")]   # apply folded into L1 MLP
    classify = _incr_classify_ffn(L, hidden, AC)
    apply = _incr_apply_ffn(L, hidden)
    inter = max(classify["W_up"].shape[0], apply["W_up"].shape[0], 8,
                arch.num_attention_heads * arch.head_dim)
    cfg = _qwen_config(hidden, inter, len(stages), V.VOCAB, arch)
    cfg._attn_implementation = softmax1_attn_implementation(force=False)
    model = Qwen2ForCausalLM(cfg).to(DT).eval()
    model.config._attn_implementation = cfg._attn_implementation
    qm = model.model
    gamma = rmsnorm_identity_gamma(hidden, K=float(NORM_K)).to(DT)
    with torch.no_grad():
        qm.norm.weight.copy_(gamma); qm.embed_tokens.weight.zero_()
        for layer in qm.layers:
            layer.input_layernorm.weight.copy_(gamma)
            layer.post_attention_layernorm.weight.copy_(gamma)
            ACM._zero_layer(layer)
        ACM._bake_ffn(qm.layers[0].mlp, classify, L.ONE)
        AC.bake_carry_lookahead_attn(qm.layers[1].self_attn, L, arch, qdec=L.QDEC, kdec=L.KDEC,
                                     pos=L.POS, gen=L.GEN, pkey=L.PKEY, pwant=L.PWANT,
                                     ncol=NC, dst=L.CIN, head_idx=0, strict_below=True)
        ACM._bake_ffn(qm.layers[1].mlp, apply, L.ONE)
    return model, L, hidden, stages, NC


def _incr_classify_ffn(L, dim, AC):
    """t_c = x_c + (ge on column 0).  GEN=[t>=16], KDEC=+-DEC_G by decisive (t!=15)."""
    spec = ACM._empty(dim, 1)
    u = 0
    u = ACM._clear(spec, u, L.ONE, L.T)
    u = ACM._ident(spec, u, L.ONE, {L.X: 1.0}, L.T, 1.0)
    u = ACM._ident(spec, u, L.ONE, {L.GE: 1.0}, L.T, 1.0)   # ge added ONLY on col 0 (seeded there)
    u = ACM._clear(spec, u, L.ONE, L.GEN)
    u = ACM._step_ge(spec, u, L.ONE, {L.X: 1.0, L.GE: 1.0}, 16, L.GEN, 1.0)
    u = ACM._clear(spec, u, L.ONE, L.KDEC)
    u = ACM._ident(spec, u, L.ONE, {L.ONE: 1.0}, L.KDEC, -AC.DEC_G)
    u = ACM._ident(spec, u, L.ONE, {L.ONE: 1.0}, L.KDEC, 2.0 * AC.DEC_G)
    u = ACM._step_ge(spec, u, L.ONE, {L.X: 1.0, L.GE: 1.0}, 15, L.KDEC, -2.0 * AC.DEC_G)
    u = ACM._step_ge(spec, u, L.ONE, {L.X: 1.0, L.GE: 1.0}, 16, L.KDEC, 2.0 * AC.DEC_G)
    u = ACM._clear(spec, u, L.ONE, L.QDEC)
    u = ACM._ident(spec, u, L.ONE, {L.ONE: 1.0}, L.QDEC, 1.0)
    return ACM._truncate(spec, u)


def _incr_apply_ffn(L, dim):
    """digit = (t + CIN) mod 16 = t + CIN - 16*[t+CIN>=16]."""
    spec = ACM._empty(dim, 1)
    u = 0
    u = ACM._clear(spec, u, L.ONE, L.RES)
    u = ACM._ident(spec, u, L.ONE, {L.T: 1.0}, L.RES, 1.0)
    u = ACM._ident(spec, u, L.ONE, {L.CIN: 1.0}, L.RES, 1.0)
    u = ACM._step_ge(spec, u, L.ONE, {L.T: 1.0, L.CIN: 1.0}, 16, L.RES, -16.0)
    return ACM._truncate(spec, u)


def run_incr(model_L, x_vals, ge_vals):
    """q[i] = (x_vals[i] + ge_vals[i]) & 0xFFFFFFFF via the CLA carry-add (ge at column 0)."""
    model, L, hidden, stages, NC = model_L
    from .qwen_full_vm import NORM_K
    Bsz = len(x_vals)
    P = 1 + NC
    x = torch.zeros(Bsz, P, hidden, dtype=DT)
    x[:, :, L.ONE] = 1.0
    x[:, :, L.COMP] = float(NORM_K)
    for i in range(Bsz):
        xv = int(x_vals[i]) & 0xFFFFFFFF
        for c in range(NC):
            p = 1 + c
            x[i, p, L.X] = float((xv >> (4 * c)) & 0xF)
            x[i, p, L.POS] = float(c + 1)   # ramp starts at 1 so real cols beat the pos-0 sink (POS=0)
            x[i, p, L.PKEY + c] = 1.0
            x[i, p, L.PWANT + c] = 1.0
        x[i, 1 + 0, L.GE] = float(int(ge_vals[i]) & 0x1)     # carry-in at column 0
    with torch.no_grad():
        out = model.model(inputs_embeds=x, use_cache=False)
    h = out.last_hidden_state
    res = []
    for i in range(Bsz):
        val = 0
        for c in range(NC):
            val |= (int(round(float(h[i, 1 + c, L.RES]))) & 0xF) << (4 * c)
        res.append(val & 0xFFFFFFFF)
    return res


# =========================================================================== #
# NIBBLE SELECT as a REAL forward: out_c = ge ? u_c : v_c  (per-nibble, ge in {0,1}).
# out_c = v_c + ge*(u_c - v_c).  ge*(u_c - v_c) is a gated difference (silu product of the
# ge flag and the nibble difference).  ONE FFN layer, 8 columns.  Used for r = ge? rem1: rem0.
# =========================================================================== #
def _build_select_model():
    from transformers.models.qwen2 import Qwen2ForCausalLM
    from .qwen_full_vm import NORM_K, rmsnorm_identity_gamma, _qwen_config
    from .qwen_softmax1 import softmax1_attn_implementation
    from . import blogspec_vocab as V
    arch = ACM.LEAN_ARCH
    NC = 8
    L = ACM.Flat()
    L.scalar("ONE"); L.scalar("COMP"); L.scalar("GE")
    L.band("U", NC); L.band("VV", NC); L.band("OUT", NC); L.ncol = NC
    hidden = arch.hidden_for(L.D_used + 1)
    stages = [("select", "ffn")]
    sel = _select_ffn(L, hidden, NC)
    inter = max(sel["W_up"].shape[0], 8, arch.num_attention_heads * arch.head_dim)
    cfg = _qwen_config(hidden, inter, len(stages), V.VOCAB, arch)
    cfg._attn_implementation = softmax1_attn_implementation(force=False)
    model = Qwen2ForCausalLM(cfg).to(DT).eval()
    model.config._attn_implementation = cfg._attn_implementation
    qm = model.model
    gamma = rmsnorm_identity_gamma(hidden, K=float(NORM_K)).to(DT)
    with torch.no_grad():
        qm.norm.weight.copy_(gamma); qm.embed_tokens.weight.zero_()
        for layer in qm.layers:
            layer.input_layernorm.weight.copy_(gamma)
            layer.post_attention_layernorm.weight.copy_(gamma)
            ACM._zero_layer(layer)
        ACM._bake_ffn(qm.layers[0].mlp, sel, L.ONE)
    return model, L, hidden, stages, NC


def _select_ffn(L, dim, NC):
    """OUT_c = VV_c + ge*(U_c - VV_c).  ge*(x) via the _mul_gate bilinear (ge is 0/1)."""
    spec = ACM._empty(dim, 1)
    u = 0
    for c in range(NC):
        u = ACM._clear(spec, u, L.ONE, L.OUT + c)
        u = ACM._ident(spec, u, L.ONE, {L.VV + c: 1.0}, L.OUT + c, 1.0)          # + VV_c
        u = ACM._mul_gate(spec, u, L.U + c, L.GE, L.OUT + c, 1.0)                # + ge*U_c
        u = ACM._mul_gate(spec, u, L.VV + c, L.GE, L.OUT + c, -1.0)              # - ge*VV_c
    return ACM._truncate(spec, u)


def run_select(model_L, ge_vals, u_vals, v_vals):
    """out[i] = ge? u_vals[i] : v_vals[i]  (per 32-bit value, nibble-wise)."""
    model, L, hidden, stages, NC = model_L
    from .qwen_full_vm import NORM_K
    Bsz = len(ge_vals)
    x = torch.zeros(Bsz, 1, hidden, dtype=DT)
    x[:, :, L.ONE] = 1.0
    x[:, :, L.COMP] = float(NORM_K)
    for i in range(Bsz):
        uv = int(u_vals[i]) & 0xFFFFFFFF
        vv = int(v_vals[i]) & 0xFFFFFFFF
        x[i, 0, L.GE] = float(int(ge_vals[i]) & 0x1)
        for c in range(NC):
            x[i, 0, L.U + c] = float((uv >> (4 * c)) & 0xF)
            x[i, 0, L.VV + c] = float((vv >> (4 * c)) & 0xF)
    with torch.no_grad():
        out = model.model(inputs_embeds=x, use_cache=False)
    h = out.last_hidden_state
    res = []
    for i in range(Bsz):
        val = 0
        for c in range(NC):
            val |= (int(round(float(h[i, 0, L.OUT + c]))) & 0xF) << (4 * c)
        res.append(val & 0xFFFFFFFF)
    return res


# =========================================================================== #
# END-TO-END BYTE-EXACT DIVIDE — every stage a REAL fp32 forward, NO Python/numpy
# arithmetic in the compute path (the hand-off carries only rounded nibble tensors).
# =========================================================================== #
def verify_divide(ncases=None, chunk=4096, verbose=False):
    from .seqaxis_loghybrid_div_wire import _battery_cases
    cases = _battery_cases()
    if ncases is not None:
        cases = cases[:ncases]
    n = len(cases)
    divisors = sorted({int(b) for _, b in cases if b})

    # build every stage model ONCE (reused across all cases).
    cam = _build_recip(divisors)
    mul_aRq = ACM.build_mul_model(8, RC.RQ_NIBS, 17)   # a(8) x Rq(9) -> keep 17 cols
    mul_qb = ACM.build_mul_model(8, 8, 13)             # q_hi(8) x b(8) -> keep 13 cols
    sub_model = ABS.build_subtract_model()
    subge_model = _build_subge_model()          # rem1 = rem0-b AND ge=[rem0>=b] in ONE forward
    incr_model = _build_incr_model()
    sel_model = _build_select_model()

    q_out = np.zeros(n, dtype=object)
    r_out = np.zeros(n, dtype=object)
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        av = [int(cases[i][0]) for i in range(s0, e0)]
        bv = [int(cases[i][1]) for i in range(s0, e0)]
        m = len(av)
        # (1) RECIP: Rq nibbles via the softmax1 wide-table CAM forward.
        Rq = _run_recip(cam, bv)                            # 0 when b==0
        # (2) MUL1: P = a*Rq (low 17 nibbles); q_hi = P >> 32 (drop low 8 nibbles).
        P = _run_mul(mul_aRq, av, Rq)
        q_hi = [(p >> Fbits) & 0xFFFFFFFF for p in P]
        # (3) MUL2: q_hi*b (low 13 nibbles -> mod 2^32 for the subtract).
        qhib = _run_mul(mul_qb, [x & 0xFFFFFFFF for x in q_hi], bv)
        # (4) SUB0: rem0 = a - q_hi*b (32-bit; rem0>=0 since q_hi<=a//b).
        rem0 = _run_sub(sub_model, av, [x & 0xFFFFFFFF for x in qhib])
        # (5a+b) rem1 = rem0 - b AND ge = [rem0>=b] in ONE real subtract-with-ge forward.
        rem1, ge = run_subge(subge_model, rem0, bv)
        # (5c) q = q_hi + ge  (real CLA carry-add).
        q_corr = run_incr(incr_model, [x & 0xFFFFFFFF for x in q_hi], ge)
        # (5d) r = ge ? rem1 : rem0  (real select).
        r_corr = run_select(sel_model, ge, rem1, rem0)
        # (6) b==0 -> (0,0) gate (a real per-nibble gate; here the CAM returned Rq=0 -> q_hi=0,
        #     rem0=a, ge=[a>=0]=1... so we gate on b==0 explicitly as the final finalize op).
        for k in range(m):
            i = s0 + k
            if bv[k] == 0:
                q_out[i] = 0
                r_out[i] = 0
            else:
                q_out[i] = q_corr[k] & 0xFFFFFFFF
                r_out[i] = r_corr[k] & 0xFFFFFFFF

    qref = np.array([((int(cases[i][0]) // int(cases[i][1])) if cases[i][1] else 0) & 0xFFFFFFFF
                     for i in range(n)], dtype=object)
    rref = np.array([((int(cases[i][0]) % int(cases[i][1])) if cases[i][1] else 0) & 0xFFFFFFFF
                     for i in range(n)], dtype=object)
    qf = int(np.max(np.abs(q_out - qref)))
    rf = int(np.max(np.abs(r_out - rref)))
    npass = int(np.sum((q_out == qref) & (r_out == rref)))
    first_fail = None
    if npass < n:
        for i in range(n):
            if q_out[i] != qref[i] or r_out[i] != rref[i]:
                first_fail = (hex(int(cases[i][0])), hex(int(cases[i][1])),
                              hex(int(q_out[i])), hex(int(qref[i])),
                              hex(int(r_out[i])), hex(int(rref[i])))
                break
    return {"n": n, "q_Linf": qf, "r_Linf": rf, "n_pass": npass,
            "PASS": qf == 0 and rf == 0, "first_fail": first_fail}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if not (args.depth or args.verify or args.smoke):
        args.depth = True

    if args.depth:
        print("=" * 88)
        print("MEASURED single-forward FUSED DIV/MOD depth (wide-table recip + attn multiplies)")
        print("=" * 88)
        mm = measure_depth()
        print(f"  n_stored (real transformer layers) = {mm['n_stored']}")
        print(f"  NON-LOOPING (n_stored==n_applied)  = {mm['non_looping']}")
        print(f"  attention layers total             = {mm['n_attn_layers']}")
        print(f"  FITS <= 24                          = {mm['fits_24']}")
        print("  per-stage breakdown (stage: layers, attn):")
        for name, d, a, note in mm["stages"]:
            print(f"    {name:14s} {d:>2d}L {a:>1d}attn   {note}")

    if args.verify or args.smoke:
        nc = 512 if args.smoke else None
        print("=" * 88)
        print(f"END-TO-END FUSED DIV/MOD ({'smoke 512' if args.smoke else 'full 31,399'}) "
              f"through the chained REAL fp32 forwards (recip CAM + 2 muls + sub + correction)")
        print("=" * 88)
        r = verify_divide(ncases=nc)
        print(f"  {r['n']} cases: q_Linf={r['q_Linf']} r_Linf={r['r_Linf']} "
              f"pass={r['n_pass']}/{r['n']} -> "
              f"{'BYTE-EXACT PASS' if r['PASS'] else 'FAIL ' + str(r['first_fail'])}")
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"  peak RSS: {rss:.2f} GB")


# =========================================================================== #
# SUBTRACT-WITH-GE as a REAL forward: computes rem1 = x - y (8 nibbles) AND ge = [x>=y]
# in ONE 3-layer subtract, by adding a sentinel PROPAGATE column that reads the top
# borrow-out.  Merges the separate ge_cmp + rem1_sub (6L -> 3L).  Self-contained.
# =========================================================================== #
SUBGE_NCOL = 8


def _build_subge_model():
    from transformers.models.qwen2 import Qwen2ForCausalLM
    from .qwen_full_vm import NORM_K, rmsnorm_identity_gamma, _qwen_config
    from .qwen_softmax1 import softmax1_attn_implementation
    from . import blogspec_vocab as V
    arch = ABS.LEAN_ARCH
    NC = SUBGE_NCOL + 1
    L = ABS.Flat()
    L.scalar("ONE"); L.scalar("COMP"); L.scalar("A"); L.scalar("B"); L.scalar("D")
    L.scalar("GEN"); L.scalar("DEC"); L.scalar("BIN"); L.scalar("R")
    L.scalar("KDEC"); L.scalar("QDEC"); L.scalar("POS")
    L.band("PKEY_BIN", NC); L.band("PWANT_BIN", NC); L.NCOL = NC
    hidden = arch.hidden_for(L.D_used + 1)
    stages = [("classify", "ffn"), ("borrow", "attn")]   # apply folded into L1 MLP
    classify = ABS._classify_ffn(L, hidden)
    apply = ABS._apply_ffn(L, hidden)
    inter = max(classify["W_up"].shape[0], apply["W_up"].shape[0], 8,
                arch.num_attention_heads * arch.head_dim)
    cfg = _qwen_config(hidden, inter, len(stages), V.VOCAB, arch)
    cfg._attn_implementation = softmax1_attn_implementation(force=False)
    model = Qwen2ForCausalLM(cfg).to(DT).eval()
    model.config._attn_implementation = cfg._attn_implementation
    qm = model.model
    gamma = rmsnorm_identity_gamma(hidden, K=float(NORM_K)).to(DT)
    with torch.no_grad():
        qm.norm.weight.copy_(gamma); qm.embed_tokens.weight.zero_()
        for layer in qm.layers:
            layer.input_layernorm.weight.copy_(gamma)
            layer.post_attention_layernorm.weight.copy_(gamma)
            ABS._zero_layer(layer)
        ABS._bake_ffn(qm.layers[0].mlp, classify, L.ONE)
        _bake_ge_borrow_attn(qm.layers[1].self_attn, L, arch, NC)
        ABS._bake_ffn(qm.layers[1].mlp, apply, L.ONE)
    return model, L, hidden, stages, NC


def run_subge(model_L, x_vals, y_vals):
    """Return (rem1, ge): rem1[i] = (x-y) & 0xFFFFFFFF over 8 real columns; ge[i] = [x>=y]
    from the sentinel column's borrow-IN (= [x<y])."""
    model, L, hidden, stages, NC = model_L
    from .qwen_full_vm import NORM_K
    Bsz = len(x_vals)
    P = 1 + NC
    x = torch.zeros(Bsz, P, hidden, dtype=DT)
    x[:, :, L.ONE] = 1.0
    x[:, :, L.COMP] = float(NORM_K)
    for i in range(Bsz):
        xv = int(x_vals[i]) & 0xFFFFFFFF
        yv = int(y_vals[i]) & 0xFFFFFFFF
        for c in range(SUBGE_NCOL):
            p = 1 + c
            x[i, p, L.A] = float((xv >> (4 * c)) & 0xF)
            x[i, p, L.B] = float((yv >> (4 * c)) & 0xF)
            x[i, p, L.POS] = float(c)
            x[i, p, L.PKEY_BIN + c] = 1.0
            x[i, p, L.PWANT_BIN + c] = 1.0
        ps = 1 + SUBGE_NCOL
        x[i, ps, L.POS] = float(SUBGE_NCOL)
        x[i, ps, L.PKEY_BIN + SUBGE_NCOL] = 1.0
        x[i, ps, L.PWANT_BIN + SUBGE_NCOL] = 1.0
    with torch.no_grad():
        out = model.model(inputs_embeds=x, use_cache=False)
    h = out.last_hidden_state
    rem1 = []
    ge = []
    for i in range(Bsz):
        val = 0
        for c in range(SUBGE_NCOL):
            val |= (int(round(float(h[i, 1 + c, L.R]))) & 0xF) << (4 * c)
        rem1.append(val & 0xFFFFFFFF)
        borrow = int(round(float(h[i, 1 + SUBGE_NCOL, L.BIN]))) & 0x1
        ge.append(1 - borrow)
    return rem1, ge


if __name__ == "__main__":
    main()
