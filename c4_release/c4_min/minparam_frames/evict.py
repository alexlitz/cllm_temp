"""Dominance gap for proven-exact KV eviction on the framed machines.

For a head with ALiBi slope rho > 0, two cached support rows i < j with BIT-IDENTICAL key
vectors get the same content score s = q.k for every query q, so their logits differ only
by the ALiBi term: l_i = fl(s - rho*min(d_i, cap)), l_j = fl(s - rho*min(d_j, cap)),
d_i = d_j + (r_j - r_i).  softmax1 with max subtraction gives row i the weight
exp(fl(l_i - m)) / den with m = max(0, max_k l_k) >= max(0, l_j) and den >= 1, so row i
weighs exactly 0 once l_i - max(0, l_j) <= -U (U = the float underflow point of exp).

dominance_gap(head) is the gap g used by the runner: rho*g covers U plus two ulps of the
largest logit magnitude that matters (|s| + U + rho).  proofs/check_unbounded.py verifies,
on the real constants and in the evaluator's own float arithmetic, that every gap >= g
gives weight exactly 0 for every query distance (capped heads: while the newer row is
within cap - g of the query; the runner evicts at insertion, so the newer row is at
distance 0 then).
"""
from __future__ import annotations

import math

import numpy as np


def underflow(dt) -> float:
    """Smallest x (on a 1% grid from 1) with exp(-x) == 0 in dtype dt (as check_heads)."""
    x = dt(1.0)
    while np.exp(-x) != 0:
        x = dt(x * 1.01)
    return float(x)


def support_score(h) -> float:
    """Content score q.k of a support row whose content matches (the maximum score):
    flag heads: T*1 - T/2 = T/2;  content (cam) heads: T*flag - T/2 + 0 = T/2."""
    T = h.q[0][1] if h.support == "flag" else h.q[-1][1]
    return float(T) / 2.0


def dominance_gap(h, dt) -> int:
    U = underflow(dt)
    s = support_score(h)
    B = abs(s) + U + float(h.rho)
    eps = float(np.spacing(dt(B)))
    return int(math.ceil((U + 2.0 * eps) / float(h.rho)))
