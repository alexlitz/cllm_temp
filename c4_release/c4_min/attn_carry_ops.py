"""ATTENTION CARRY/BORROW PRIMITIVES — the all-pairs 1-layer carry-lookahead reused
across the divide's multiplies and subtracts.

Both primitives are the SAME all-pairs nearest-decisive select the 1-attention-layer
subtract (``attn_borrow_subtract``) proved byte-exact:

  * a column c queries, CAUSAL + ALL-PAIRS, for the NEAREST DECISIVE column c' <= c (or
    < c for the borrow-into form), and reads that column's GENERATE bit.
  * decisive = (not propagate); propagate columns pass an incoming carry through, so the
    nearest decisive column's generate bit IS the carry at c.  ONE attention layer
    resolves the WHOLE prefix (no log-depth FFN tree, no ncol ripple).

BASE-16 CARRY (ADD / MULTIPLY column-resolve)
=============================================
After the partial-product split a column holds ``col_c < ~256``.  ONE base-16 carry
round reduces it to ``t_c = (col_c mod 16) + floor(col_{c-1}/16)`` in ``[0, 30]``; then,
given a BINARY incoming carry, the carry-out is binary and obeys the textbook CLA:

    GENERATE  G_c = [t_c >= 16]     (carries out with no incoming carry)
    PROPAGATE P_c = [t_c == 15]     (carries out IFF an incoming carry arrives)
    ABSORB        [t_c <= 14]       (kills an incoming carry)

carry INTO column c = "nearest column c' < c that is DECISIVE (not propagate), read its
GENERATE bit" — ONE attention layer.  digit_c = (t_c + carry_in_c) mod 16.

BORROW (SUBTRACT column-resolve)
================================
Per column ``d_c = minuend_c - subtra_c`` in ``[-15, 15]``.
    GENERATE  G_c = [d_c <  0]
    PROPAGATE P_c = [d_c == 0]
    ABSORB        [d_c >  0]
borrow INTO c = nearest decisive c' < c, read GENERATE — same 1-attention head.
result_c = (d_c - borrow_in_c) mod 16.

These are the load-bearing depth wins: every multiply's carry-propagate and every
subtract's borrow-propagate is ONE attention layer instead of a 3-7-layer FFN chain.
"""
from __future__ import annotations

import math
from typing import Dict

import torch

from .qwen_full_vm import _rope_lane_pair

DT = torch.float32

# CAM score constants (post 1/sqrt(hd) scale), shared with attn_borrow_subtract.
DEC_G = 30.0            # decisive gate: +DEC_G decisive, -DEC_G propagate (clean hardmax)
POS_STEP = 1.5         # nearest-below ramp per column (spread < 2*DEC_G)
SELF_G = 400.0         # one-hot self-exclusion penalty (strict-below)


def bake_carry_lookahead_attn(attn, L, arch, *, qdec, kdec, pos, gen, pkey, pwant,
                              ncol, dst, head_idx=0, strict_below=True):
    """Bake the all-pairs carry/borrow lookahead into ONE attention head.

    ``qdec``/``kdec``   : the decisive-match query(=1) / key(=+-DEC_G) band bases.
    ``pos``             : the nearest-below ramp scalar (= column index) band base.
    ``gen``             : the GENERATE bit band base (the VALUE).
    ``pkey``/``pwant``  : one-hot position code bands (self-exclusion), width ``ncol``.
    ``dst``             : where to write the carry/borrow INTO each column.
    ``strict_below``    : True -> carry INTO column c (nearest decisive c' < c, self
                          excluded); False -> carry OUT of column c (c' <= c, self
                          included) — used when the +1 shift is folded elsewhere.

    The head output at each column position is the carry into (or out of) that column.
    """
    hd = arch.head_dim
    sq = math.sqrt(hd)
    lo, hi = _rope_lane_pair(hd, slow=True)
    qw = attn.q_proj.weight; kw = attn.k_proj.weight
    vw = attn.v_proj.weight; ow = attn.o_proj.weight
    base = head_idx * hd
    # (1) decisive gate: q=1 (qdec), k=+-DEC_G (kdec).
    qw[base + lo, qdec] = 1.0
    kw[lo, kdec] = sq
    # (2) nearest-below ramp: q=1, k = POS_STEP * c'.
    qw[base + hi, L.ONE] = 1.0
    kw[hi, pos] = POS_STEP * sq
    # (3) one-hot self-exclusion (strict-below).  When strict_below is False the head
    #     may read itself (carry-OUT form): drop the self penalty.
    if strict_below:
        lanes = [lo + 2 + j for j in range(ncol)]
        gain = math.sqrt(SELF_G)
        for j, lane in enumerate(lanes):
            assert lane != hi and lane < hd, "self one-hot lanes overflow head_dim"
            qw[base + lane, pwant + j] = gain
            kw[lane, pkey + j] = -gain * sq
    # value: GEN bit -> dst.
    vlane = head_idx
    vw[vlane, gen] = 1.0
    ow[dst, base + vlane] = 1.0
