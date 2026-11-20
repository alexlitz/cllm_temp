"""ONE-ATTENTION-LAYER SIGNED NIBBLE SUBTRACT — the borrow PREFIX resolved in a
SINGLE all-pairs attention layer (NOT a log-depth FFN Kogge-Stone tree, NOT an
ncol serial ripple).

THE BREAKTHROUGH
================
A single attention layer is ALL-PAIRS: every destination column c attends (causal)
to EVERY lower column c' <= c at once, so it can compute the ENTIRE borrow prefix in
ONE layer.  Prior fp32 subtracts spent ~4-7 layers rippling the borrow one column per
FFN round; here the whole borrow-lookahead is a single softmax select.

THE BORROW-LOOKAHEAD (base-16, per column)
==========================================
Base-16 subtract ``a - b``.  Per column c the raw difference is ``d_c = a_c - b_c`` in
``[-15, +15]``.  Given the INCOMING borrow ``bin_c in {0,1}`` the result digit is
``r_c = (d_c - bin_c) mod 16`` and the OUTGOING borrow is ``bout_c = [d_c - bin_c < 0]``.
Because ``d_c in [-15,15]`` the borrow generate/propagate/absorb classes are:

    GENERATE  G_c = [d_c <  0]   (borrows out no matter the incoming borrow)
    PROPAGATE P_c = [d_c == 0]   (borrows out IFF a borrow arrives)
    ABSORB        [d_c >  0]     (never borrows out; kills an incoming borrow)

and ``bout_c = G_c OR (P_c AND bin_c)``, with ``bin_0 = 0`` and ``bin_c = bout_{c-1}``.

THE PREFIX AS A NEAREST-DECISIVE SELECT
=======================================
Unrolling the recurrence: the borrow INTO column c is decided by the NEAREST lower
column ``c' < c`` that is DECISIVE (not-propagate, i.e. ``d_{c'} != 0``):

    * if that nearest decisive column GENERATES (d_{c'} < 0)  ->  bin_c = 1
    * if it ABSORBS               (d_{c'} > 0)                ->  bin_c = 0
    * if NO decisive column below c exists                    ->  bin_c = 0

So ``bin_c`` is a single content-addressable lookup: "among columns c' < c, take the
one with the LARGEST index that is decisive, and read its GENERATE bit".  That is
exactly ONE all-pairs attention head:

    * KEY(c')   — a DECISIVE indicator (large + only when d_{c'} != 0) plus a
      position-graded lane so, among the causal candidates c' < c, the LARGEST c'
      wins the softmax (nearest-below priority).
    * QUERY(c)  — matches any decisive key, with the position bias reading c.
    * VALUE(c') — the GENERATE bit G_{c'} = [d_{c'} < 0].
    * the softmax1 SINK (BOS at logit 0, value 0) gives borrow 0 when no decisive
      column below exists (empty prefix).

The head output at column c IS ``bin_c`` (weight ~1 on the nearest decisive column,
its value G_{c'}; ~0 elsewhere; sink 0 for the empty case).  ONE layer, all columns.

fp32 DISCIPLINE
===============
Keys/queries are per-lane +-G bipolar codes plus a small position ramp; the scores are
O(G^2) ~ tens of logits (a clean hardmax); values are the 0/1 generate bits.  Every FFN
relu argument is a nibble (< 16) or a 0/1 flag.  NO 2^24-scale value, NO fp64.

DEPTH
=====
* seed d_c + classify (G/decisive) into per-position bands  ....  1 FFN layer
* borrow-lookahead (the whole prefix)  .......................  1 ATTENTION layer
* apply r_c = (d_c - bin_c) mod 16 + sign-decode  ............  1 FFN layer
= 3 stored layers, of which the borrow resolve is genuinely ONE attention layer
  (the load-bearing claim).  The seed and apply are trivial per-column FFN glue.

This module PROVES it byte-exact in a REAL ``Qwen2ForCausalLM.forward``: random 32-bit
pairs (both a>=b and a<b), the full borrow resolved in the ONE attention layer, q read
from the FINAL layer's residual, pure fp32, non-looping.
"""
from __future__ import annotations

import argparse
import math
import random
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from .qwen_full_vm import (QwenArch, NORM_K, rmsnorm_identity_gamma, _qwen_config,
                           _rope_lane_pair)
from . import blogspec_vocab as V

DT = torch.float32

# silu-identity gadget scales (the proven fp32-exact constants).
S = 60.0
SILU_S = float(F.silu(torch.tensor(S, dtype=DT)))
RELU_S = 200.0

# attention CAM gains (all scores are AFTER the Qwen 1/sqrt(head_dim) scale).
#
# The head at column c computes BIN(c) = the borrow INTO c = "nearest DECISIVE column
# c' STRICTLY BELOW c (c' < c), read its GENERATE bit".  Score(c -> c') for c' <= c
# (causal):
#   decisive gate:  +DEC_G if c' decisive, -DEC_G if propagate   (propagate below the sink)
#   nearest ramp:   +POS_STEP * c'    (monotone in c' -> the LARGEST decisive c' wins)
#   self penalty:   -SELF_G * [c' == c]   (STRICT-below: a column never reads itself)
# The self penalty uses a binary-position match (bipolar +-1 per bit): the score gets
#   -SELF_G  at c' == c and > -SELF_G + 2*SELF_G/NB off-self, so with SELF_G large the
# self row is buried under ANY real decisive c' < c AND under the logit-0 sink (so a
# column with no decisive below correctly gets BIN = 0 via the sink).
# Budget: ramp spread POS_STEP*(NCOL-1) < 2*DEC_G (propagate never beats decisive); the
# per-bit self margin 2*SELF_G/NB >> DEC_G + ramp (self always loses to a below-decisive).
_DEC_G = 30.0           # decisive gate: exact-match separation (clean hardmax)
_POS_STEP = 1.5         # nearest-below ramp per column (ordered, spread < 2*DEC_G)
_SELF_G = 400.0         # self-exclusion (strict-below), spread over the NB position bits

NCOL = 8                  # 32-bit -> 8 nibble columns
NB_POS = max(1, (NCOL - 1).bit_length())   # position-code bits (self detection)

LEAN_ARCH = QwenArch(name="lean-2head", num_attention_heads=2, num_key_value_heads=1,
                     head_dim=64)


# =========================================================================== #
# Per-position band layout: column c lives on token position c.  Each position
# carries its own small working band.
# =========================================================================== #
class Flat:
    def __init__(self):
        self._names: Dict[str, Tuple[int, int]] = {}
        self._off = 0

    def band(self, name, w):
        self._names[name] = (self._off, w)
        setattr(self, name, self._off)
        self._off += w
        return self._off - w

    def scalar(self, name):
        return self.band(name, 1)

    @property
    def D_used(self):
        return self._off


def _sub_layout() -> Flat:
    L = Flat()
    L.scalar("ONE")           # constant-1 bias lane
    L.scalar("COMP")          # RMSNorm compensator (dominates the RMS -> identity)
    L.scalar("A")             # this column's a nibble (input)
    L.scalar("B")             # this column's b nibble (input)
    L.scalar("D")             # d_c = a_c - b_c  in [-15, 15]
    L.scalar("GEN")           # G_c = [d_c < 0]  (the borrow-generate bit = VALUE)
    L.scalar("DEC")           # decisive indicator (1 if d_c != 0 else 0)  -> gates the KEY
    L.scalar("BIN")           # borrow INTO this column (the attention output)
    L.scalar("R")             # result digit r_c = (d_c - bin_c) mod 16
    L.scalar("KDEC")          # +DEC_G iff decisive else -DEC_G   (KEY decisive gate)
    L.scalar("QDEC")          # +1 always                          (QUERY decisive-match)
    L.scalar("POS")           # position-graded scalar (the nearest-below ramp, = column c)
    L.band("PKEY_BIN", NCOL)     # one-hot position code of THIS column (key side)
    L.band("PWANT_BIN", NCOL)    # one-hot position code THIS column wants excluded (self)
    L.NCOL = NCOL
    return L


# =========================================================================== #
# FP32 SwiGLU gadget primitives (silu-identity + relu-step), same family as
# nibble_alu32 / fp32_single_forward_divide.
# =========================================================================== #
def _empty(dim, n):
    return {"W_up": torch.zeros(n, dim, dtype=DT), "b_up": torch.zeros(n, dtype=DT),
            "W_gate": torch.zeros(n, dim, dtype=DT), "b_gate": torch.zeros(n, dtype=DT),
            "W_down": torch.zeros(dim, n, dtype=DT)}


def _grow(spec, u):
    n = spec["W_up"].shape[0]
    if u < n:
        return
    dim = spec["W_up"].shape[1]
    add = max(n, u - n + 1)
    z = lambda r, c: torch.zeros(r, c, dtype=DT)
    spec["W_up"] = torch.cat([spec["W_up"], z(add, dim)], 0)
    spec["b_up"] = torch.cat([spec["b_up"], torch.zeros(add, dtype=DT)], 0)
    spec["W_gate"] = torch.cat([spec["W_gate"], z(add, dim)], 0)
    spec["b_gate"] = torch.cat([spec["b_gate"], torch.zeros(add, dtype=DT)], 0)
    spec["W_down"] = torch.cat([spec["W_down"], z(dim, add)], 1)


def _truncate(spec, u):
    u = max(1, u)
    return {"W_up": spec["W_up"][:u].contiguous(), "b_up": spec["b_up"][:u].contiguous(),
            "W_gate": spec["W_gate"][:u].contiguous(), "b_gate": spec["b_gate"][:u].contiguous(),
            "W_down": spec["W_down"][:, :u].contiguous()}


def _ident(spec, u, ONE, gate_terms, dst, scale, gate_const=0.0):
    """dst += scale * (gate_terms . x + gate_const), a linear form via a saturated silu."""
    _grow(spec, u)
    spec["W_up"][u, ONE] = S
    for band, coeff in gate_terms.items():
        spec["W_gate"][u, band] += coeff
    spec["b_gate"][u] += gate_const
    spec["W_down"][dst, u] += scale / SILU_S
    return u + 1


def _clear(spec, u, ONE, band):
    return _ident(spec, u, ONE, {band: 1.0}, band, -1.0)


def _relu(spec, u, ONE, terms, const, dst, scale):
    _grow(spec, u)
    for band, coeff in terms.items():
        spec["W_up"][u, band] += RELU_S * coeff
    spec["b_up"][u] += RELU_S * const
    spec["W_gate"][u, ONE] = 1.0
    spec["W_down"][dst, u] += scale / RELU_S
    return u + 1


_RAMP_W = 0.25


def _step_ge(spec, u, ONE, terms, thr, dst, scale):
    """dst += scale * [ terms . x >= thr ] (sharp 2-relu ramp of width _RAMP_W)."""
    if not isinstance(terms, dict):
        terms = {terms: 1.0}
    c = thr - 0.5
    w = _RAMP_W
    u = _relu(spec, u, ONE, terms, -(c - w), dst, scale / w)
    u = _relu(spec, u, ONE, terms, -c, dst, -scale / w)
    return u


# =========================================================================== #
# STAGE 1 (FFN): seed d_c, classify GEN / DEC, and build the key/query/pos lanes.
# =========================================================================== #
def _classify_ffn(L, dim):
    """From the loaded A, B nibbles compute:
         D   = A - B                         (in [-15, 15])
         GEN = [D < 0]  = [A - B <= -1]      (the borrow-generate bit, the VALUE)
         DEC = [D != 0] = [A > B] + [A < B]  (decisive: 1 iff d != 0)
         KDEC = MATCH_G*(2*DEC - 1)          (+G iff decisive, -G iff propagate)
         QDEC = MATCH_G                       (query always wants a decisive key)
    POS is written directly in the input embedding (a per-position constant), so it is
    NOT computed here.  All args are nibbles (< 16) or 0/1 flags -> fp32-trivial."""
    spec = _empty(dim, 1)
    u = 0
    # D = A - B
    u = _clear(spec, u, L.ONE, L.D)
    u = _ident(spec, u, L.ONE, {L.A: 1.0}, L.D, 1.0)
    u = _ident(spec, u, L.ONE, {L.B: 1.0}, L.D, -1.0)
    # GEN = [A - B <= -1] = [B - A >= 1]
    u = _clear(spec, u, L.ONE, L.GEN)
    u = _step_ge(spec, u, L.ONE, {L.B: 1.0, L.A: -1.0}, 1, L.GEN, 1.0)
    # DEC = [A > B] + [A < B] = [A-B >= 1] + [B-A >= 1]   (a convenience probe band)
    u = _clear(spec, u, L.ONE, L.DEC)
    u = _step_ge(spec, u, L.ONE, {L.A: 1.0, L.B: -1.0}, 1, L.DEC, 1.0)
    u = _step_ge(spec, u, L.ONE, {L.B: 1.0, L.A: -1.0}, 1, L.DEC, 1.0)
    # KDEC = DEC_G*(2*DEC - 1)  (+DEC_G iff decisive else -DEC_G).  Computed DIRECTLY
    # from A,B (an FFN unit reads the LAYER INPUT, so it CANNOT read the DEC band this
    # same layer just wrote): KDEC = -DEC_G + 2*DEC_G*([A>B] + [A<B]).
    u = _clear(spec, u, L.ONE, L.KDEC)
    u = _ident(spec, u, L.ONE, {L.ONE: 1.0}, L.KDEC, -_DEC_G)
    u = _step_ge(spec, u, L.ONE, {L.A: 1.0, L.B: -1.0}, 1, L.KDEC, 2.0 * _DEC_G)
    u = _step_ge(spec, u, L.ONE, {L.B: 1.0, L.A: -1.0}, 1, L.KDEC, 2.0 * _DEC_G)
    # QDEC = 1 (constant query decisive-match).
    u = _clear(spec, u, L.ONE, L.QDEC)
    u = _ident(spec, u, L.ONE, {L.ONE: 1.0}, L.QDEC, 1.0)
    return _truncate(spec, u)


# =========================================================================== #
# STAGE 2 (ATTENTION): the borrow-lookahead.  ONE all-pairs head.
#
# Score(c -> c') = QDEC(c)*KDEC(c') / sqrt(hd) + POS(c')*posbias(c)
#   = +MATCH_G^2/sqrt(hd)   if c' decisive     (a strong, near-equal peak)
#     -MATCH_G^2/sqrt(hd)   if c' propagate    (pushed BELOW the sink)
#   + a small monotone-in-c' term so the LARGEST decisive c' <= c wins.
# The causal mask forbids c' > c.  The softmax1 sink (BOS, logit 0, value 0) makes
# the output 0 when no decisive c' <= c exists (empty prefix -> borrow 0).
# VALUE(c') = GEN(c') -> the head output at c is exactly bin_c.
# =========================================================================== #
def _bake_borrow_attn(attn, L, arch, head_idx=0):
    """BIN(c) = borrow INTO column c = "nearest DECISIVE column c' STRICTLY BELOW c,
    read its GENERATE bit".  ONE all-pairs causal head.

    Score budget (post 1/sqrt(hd) scale), for c querying c' <= c:
      DEC :  +DEC_G if c' decisive, -DEC_G if propagate     (KDEC lane)
      RAMP:  +POS_STEP * c'                                   (POS lane)  [nearest wins]
      SELF:  -SELF_G  at c'==c, rising by +2*SELF_G/NB per Hamming bit off-self
    STRICT-BELOW is exact when, for EVERY query c, the self row (c'==c) scores strictly
    below the TRUE winner (the nearest decisive c' < c) AND below the logit-0 sink:
      * winner's worst-case score: a decisive c'=c-1 -> +DEC_G + POS_STEP*(c-1)
        minus its OWN self-penalty falloff.  The nearest below column is at Hamming
        distance >= 1 from c, so its self-penalty is >= -SELF_G + 2*SELF_G/NB.
      * self row score: -SELF_G + (+/-DEC_G) + POS_STEP*c.
    Choosing SELF_G >> DEC_G + POS_STEP*NCOL keeps the self row far below the sink (0),
    while the PER-BIT falloff 2*SELF_G/NB is applied to the below columns too — so we
    must ALSO keep DEC_G large enough that a below decisive column stays net-positive.
    To get a CLEAN separation we instead make the self penalty NEGLIGIBLE off-self by
    using a HIGH per-bit gain in a WIDE code: with a one-hot (unary) self code the
    penalty is -SELF_G only at self and EXACTLY 0 for every c' != c (no falloff)."""
    hd = arch.head_dim
    sq = math.sqrt(hd)
    lo, hi = _rope_lane_pair(hd, slow=True)
    qw = attn.q_proj.weight; kw = attn.k_proj.weight
    vw = attn.v_proj.weight; ow = attn.o_proj.weight
    base = head_idx * hd
    # (1) decisive gate on lane `lo`: q=QDEC(=1), k=KDEC(=+-DEC_G).
    qw[base + lo, L.QDEC] = 1.0
    kw[lo, L.KDEC] = sq
    # (2) nearest-below ramp on lane `hi`: q=1, k = POS_STEP * c'.
    qw[base + hi, L.ONE] = 1.0
    kw[hi, L.POS] = _POS_STEP * sq
    # (3) self-exclusion as a UNARY (one-hot) match: PKEY/PWANT hold a one-hot of the
    #     column index (NCOL lanes).  q(c).k(c') = SELF_G at c'==c and EXACTLY 0 off-self
    #     (orthogonal one-hots) -> a clean self-only penalty with NO falloff.
    lanes = [lo + 2 + j for j in range(NCOL)]
    gain = math.sqrt(_SELF_G)
    for j, lane in enumerate(lanes):
        assert lane != hi and lane < hd, "self one-hot lanes overflow head_dim"
        qw[base + lane, L.PWANT_BIN + j] = gain
        kw[lane, L.PKEY_BIN + j] = -gain * sq       # -SELF_G only when j==c==c'
    # value: GEN bit -> BIN band.
    vlane = head_idx
    vw[vlane, L.GEN] = 1.0
    ow[L.BIN, base + vlane] = 1.0


# =========================================================================== #
# STAGE 3 (FFN): apply the borrow.  r_c = (d_c - bin_c) mod 16.  Also decode the
# TOP borrow-out (the sign of a - b) for the caller (a >= b iff no borrow out of the
# top column).  d_c - bin_c in [-16, 15]; mod 16:
#     if d_c - bin_c >= 0:  r_c = d_c - bin_c
#     else               :  r_c = d_c - bin_c + 16
# = (d_c - bin_c) + 16*[d_c - bin_c < 0] = (d_c - bin_c) + 16*bout_c, and
#   bout_c = GEN(c) OR (PROP(c) AND bin_c) = [d_c - bin_c < 0].
# =========================================================================== #
def _apply_ffn(L, dim):
    """r_c = (d_c - bin_c) mod 16, computed via the borrow-out flag
       bout = [d_c - bin_c < 0] = [d_c - bin_c <= -1] = [bin_c - d_c >= 1].
       r_c = d_c - bin_c + 16*bout."""
    spec = _empty(dim, 1)
    u = 0
    u = _clear(spec, u, L.ONE, L.R)
    u = _ident(spec, u, L.ONE, {L.D: 1.0}, L.R, 1.0)          # + d_c
    u = _ident(spec, u, L.ONE, {L.BIN: 1.0}, L.R, -1.0)        # - bin_c
    # + 16*[bin_c - d_c >= 1]
    u = _step_ge(spec, u, L.ONE, {L.BIN: 1.0, L.D: -1.0}, 1, L.R, 16.0)
    return _truncate(spec, u)


# =========================================================================== #
# MODEL ASSEMBLY: 3 layers (classify FFN, borrow ATTENTION, apply FFN).
# =========================================================================== #
def _zero_layer(layer):
    for lin in (layer.self_attn.q_proj, layer.self_attn.k_proj,
                layer.self_attn.v_proj, layer.self_attn.o_proj):
        lin.weight.zero_()
        if lin.bias is not None:
            lin.bias.zero_()
    for lin in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
        lin.weight.zero_()


def _bake_ffn(mlp, spec, ONE):
    hidden = spec["W_up"].shape[0]
    inter = mlp.gate_proj.weight.shape[0]
    H = mlp.gate_proj.weight.shape[1]
    Dg = spec["W_up"].shape[1]
    dt = mlp.gate_proj.weight.dtype
    gate_w = torch.zeros(inter, H, dtype=dt)
    up_w = torch.zeros(inter, H, dtype=dt)
    down_w = torch.zeros(H, inter, dtype=dt)
    gate_w[:hidden, :Dg] = spec["W_up"].to(dt)
    up_w[:hidden, :Dg] = spec["W_gate"].to(dt)
    down_w[:Dg, :hidden] = spec["W_down"].to(dt)
    gate_w[:hidden, ONE] += spec["b_up"].to(dt)
    up_w[:hidden, ONE] += spec["b_gate"].to(dt)
    mlp.gate_proj.weight.copy_(gate_w)
    mlp.up_proj.weight.copy_(up_w)
    mlp.down_proj.weight.copy_(down_w)


def _noop_ffn(L, dim):
    """A trivial valid FFN (writes nothing) so the attention layer's MLP is inert."""
    spec = _empty(dim, 1)
    spec["W_up"][0, L.ONE] = S
    spec["W_gate"][0, L.ONE] = 0.0
    return _truncate(spec, 1)


# the ordered stage list.  Each entry = one real transformer layer.
def _stage_list():
    # apply FOLDED into the borrow layer MLP (Qwen: attention THEN mlp within a layer, so the
    # MLP reads BIN written by that layer attention) -> 2 layers, 1 attention.
    return [("classify", "ffn"), ("borrow_lookahead", "attn")]


def build_subtract_model(arch=LEAN_ARCH, softmax1=False):
    from transformers.models.qwen2 import Qwen2ForCausalLM
    L = _sub_layout()
    hidden = arch.hidden_for(L.D_used + 1)
    L._hidden = hidden
    stages = _stage_list()
    n_layers = len(stages)
    # build the stage FFN specs.
    classify = _classify_ffn(L, hidden)
    apply = _apply_ffn(L, hidden)
    noop = _noop_ffn(L, hidden)
    inter_needed = max(classify["W_up"].shape[0], apply["W_up"].shape[0], 8,
                       arch.num_attention_heads * arch.head_dim)
    cfg = _qwen_config(hidden, inter_needed, n_layers, V.VOCAB, arch)
    from .qwen_softmax1 import softmax1_attn_implementation
    cfg._attn_implementation = softmax1_attn_implementation(force=softmax1)
    model = Qwen2ForCausalLM(cfg).to(DT).eval()
    model.config._attn_implementation = cfg._attn_implementation
    qm = model.model
    gamma = rmsnorm_identity_gamma(hidden, K=float(NORM_K)).to(DT)
    with torch.no_grad():
        qm.norm.weight.copy_(gamma)
        qm.embed_tokens.weight.zero_()
        for layer in qm.layers:
            layer.input_layernorm.weight.copy_(gamma)
            layer.post_attention_layernorm.weight.copy_(gamma)
            _zero_layer(layer)
        # layer 0: classify FFN (attention inert)
        _bake_ffn(qm.layers[0].mlp, classify, L.ONE)
        # layer 1: borrow-lookahead ATTENTION + apply FFN (apply reads this layer BIN).
        _bake_borrow_attn(qm.layers[1].self_attn, L, arch, head_idx=0)
        _bake_ffn(qm.layers[1].mlp, apply, L.ONE)
    return model, L, hidden, stages


def _make_input(L, hidden, a_arr, b_arr):
    """Column c on token position c (c = 0..NCOL-1); a BOS/sink row at position 0.
    POS(c) = c (the nearest-below ramp).  PKEY_BIN / PWANT_BIN are the bipolar binary
    code of the column index (self-exclusion match)."""
    Bsz = len(a_arr)
    P = 1 + NCOL             # BOS/sink at pos 0, columns 0..7 at positions 1..8
    x = torch.zeros(Bsz, P, hidden, dtype=DT)
    x[:, :, L.ONE] = 1.0
    x[:, :, L.COMP] = float(NORM_K)
    for i in range(Bsz):
        av = int(a_arr[i]) & 0xFFFFFFFF
        bv = int(b_arr[i]) & 0xFFFFFFFF
        for c in range(NCOL):
            p = 1 + c
            x[i, p, L.A] = float((av >> (4 * c)) & 0xF)
            x[i, p, L.B] = float((bv >> (4 * c)) & 0xF)
            x[i, p, L.POS] = float(c)                  # nearest-below ramp
            x[i, p, L.PKEY_BIN + c] = 1.0              # one-hot position of column c (key)
            x[i, p, L.PWANT_BIN + c] = 1.0             # one-hot position of column c (self)
    return x, P


def run_subtract(model, L, hidden, a_arr, b_arr):
    """ONE model.model forward; decode r_c from the FINAL layer at each column position."""
    x, P = _make_input(L, hidden, a_arr, b_arr)
    with torch.no_grad():
        out = model.model(inputs_embeds=x, use_cache=False)
    h = out.last_hidden_state
    assert h.dtype == torch.float32
    Bsz = len(a_arr)
    res = []
    for i in range(Bsz):
        val = 0
        for c in range(NCOL):
            nib = int(round(float(h[i, 1 + c, L.R]))) & 0xF
            val |= nib << (4 * c)
        res.append(val & 0xFFFFFFFF)
    return res, h


# =========================================================================== #
# VERIFY: byte-exact (a - b) mod 2^32 over random 32-bit pairs (both signs).
# =========================================================================== #
def verify(n_random=4000, seed=0, softmax1=False, chunk=4096):
    rng = random.Random(seed)
    M = 0xFFFFFFFF
    edges = [(0, 0), (0, 1), (1, 0), (M, M), (M, 0), (0, M), (M, 1), (1, M),
             (0x10000000, 0x0FFFFFFF), (0x0FFFFFFF, 0x10000000),
             (0x80000000, 0x7FFFFFFF), (0x7FFFFFFF, 0x80000000),
             (0xFFFF0000, 0x0000FFFF), (0x12345678, 0x87654321),
             (0xAAAAAAAA, 0x55555555), (0x10000000, 1), (1, 0x10000000)]
    pairs = list(edges)
    for _ in range(n_random):
        pairs.append((rng.randint(0, M), rng.randint(0, M)))
    model, L, hidden, stages = build_subtract_model(softmax1=softmax1)
    npass = 0
    first_fail = None
    for s in range(0, len(pairs), chunk):
        e = min(len(pairs), s + chunk)
        a_arr = [p[0] for p in pairs[s:e]]
        b_arr = [p[1] for p in pairs[s:e]]
        got, _ = run_subtract(model, L, hidden, a_arr, b_arr)
        for k, (a, b) in enumerate(pairs[s:e]):
            exp = (a - b) & M
            if got[k] == exp:
                npass += 1
            elif first_fail is None:
                first_fail = (hex(a), hex(b), hex(got[k]), hex(exp))
    # count the attention layers used for the borrow.
    n_attn = sum(1 for _, k in stages if k == "attn")
    f64 = sum(1 for _, p in model.named_parameters() if p.dtype == torch.float64)
    f64 += sum(1 for _, bb in model.named_buffers() if bb.dtype == torch.float64)
    return {"n": len(pairs), "n_pass": npass, "PASS": npass == len(pairs),
            "first_fail": first_fail, "n_layers": len(stages),
            "n_borrow_attn_layers": n_attn, "fp32_float64_count": f64,
            "d_model": hidden}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--softmax1", action="store_true")
    ap.add_argument("--nrandom", type=int, default=4000)
    args = ap.parse_args()
    print("=" * 84)
    print("ONE-ATTENTION-LAYER SIGNED NIBBLE SUBTRACT — the whole borrow in ONE attention layer")
    print("=" * 84)
    r = verify(n_random=args.nrandom, softmax1=args.softmax1)
    print(f"  {r['n']} (a,b) pairs through {r['n_layers']} real fp32 layers (ONE forward)")
    print(f"  borrow-lookahead attention layers = {r['n_borrow_attn_layers']}  "
          f"(the whole borrow prefix resolved in this many attention layers)")
    print(f"  d_model = {r['d_model']}   fp32 float64 count = {r['fp32_float64_count']} "
          f"(GREEN: {r['fp32_float64_count'] == 0})")
    print(f"  byte-exact: {r['n_pass']}/{r['n']} -> "
          f"{'BYTE-EXACT PASS' if r['PASS'] else 'FAIL ' + str(r['first_fail'])}")


if __name__ == "__main__":
    main()
