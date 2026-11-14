"""
S-2: Contribution algebra for FFNRules.

Compute conservative upper bounds on a rule's pre-softmax contribution
to a specific output dim. Used by strength/margin verification to check
which rule must dominate at each output dim.

FX-7 (W-IR F4): the bounds are computed in MACHINE (silu) units -- the
units the lowered ``PureFFN`` actually writes -- not step units.  The
historical ``write_weight * max(0, sum_pos - threshold)`` algebra ran in
step units and was ~S/silu(S*delta) off in absolute terms (exactly 100x
at S=100 in the saturated one-hot regime), so absolute margins
(``margin=1.0``) were step-units, not residual units.  Relative
rankings among same-scale rules were unaffected.
"""

import math
from typing import Optional
from neural_vm.embedding import E as _E
from neural_vm.unified_compiler.ir import FFNRule


def _silu(x: float) -> float:
    """Numerically stable fp64 silu (same algebra as PureFFN.forward)."""
    if x >= 0.0:
        if x > 700.0:      # exp(-x) underflows; silu(x) == x
            return x
        return x / (1.0 + math.exp(-x))
    if x < -700.0:         # exp(x) underflows; x*e/(1+e) -> -0.0
        return 0.0
    e = math.exp(x)
    return x * e / (1.0 + e)


def max_contribution(
    rule: FFNRule,
    output_dim_name: str,
    *,
    output_offset: Optional[int] = None,
    S: Optional[float] = None,
) -> float:
    """Conservative upper bound on `rule`'s signed additive contribution
    to the pre-softmax logit at output dim `output_dim_name` (optionally
    at a specific offset within a one-hot family), under any position
    in the rule's effective firing scope.

    Returns 0.0 if the rule doesn't write to that output_dim.

    Algebra (FX-7 F4, machine units):
      max_activation = silu(S * max(0, sum_positive_condition_weights
                                    - threshold))
      contribution = write_weight_at_target_dim * max_activation

    This is exactly the amplitude the lowered machine writes at the
    score maximum (silu is monotone), so absolute margins are residual
    units.  ``S`` defaults to the production scale ``E.SCALE`` (100.0).
    The bound is tight in the saturated regime (silu(S*delta) ~ S*delta)
    and correctly ~0 deep below threshold.

    Sign: positive for override rules (positive write_weight); negative
    for suppressor rules (negative write_weight). Callers that need to
    compare magnitudes across signs should use
    :func:`signed_contribution_bound`.
    """
    write_weight = _write_weight_for_dim(rule, output_dim_name, output_offset)
    if write_weight == 0.0:
        return 0.0

    scale = float(_E.SCALE) if S is None else float(S)
    positive_sum = sum(t.weight for t in rule.conditions if t.weight > 0)
    max_activation = _silu(scale * max(0.0, positive_sum - rule.threshold))
    return write_weight * max_activation


def signed_contribution_bound(
    rule: FFNRule,
    output_dim_name: str,
    *,
    output_offset: Optional[int] = None,
    S: Optional[float] = None,
) -> tuple[float, str]:
    """Return ``(magnitude, sign)`` for ``rule``'s bound at the given
    output dim, where ``magnitude >= 0`` and ``sign`` is one of
    ``'positive'`` (override rule, wants this dim to win argmax) or
    ``'negative'`` (suppressor rule, wants this dim to lose argmax).

    The sign is decided by the rule's *write_weight* at this dim — not
    by the resulting contribution — so that suppressor sub-writes (e.g.
    a 16-wide one-hot's negative competitors) remain classified as
    suppressors even when the rule's activation upper bound is zero.

    Magnitudes are in MACHINE (silu) units (FX-7 F4): the residual
    amplitude the lowered PureFFN writes.  ``S`` defaults to
    ``E.SCALE``.

    Override rules and suppressor rules pursue different goals at a
    shared output dim and therefore do not directly compete in the
    dominance algebra.
    """
    write_weight = _write_weight_for_dim(rule, output_dim_name, output_offset)
    contrib = max_contribution(
        rule, output_dim_name, output_offset=output_offset, S=S)
    sign = 'negative' if write_weight < 0 else 'positive'
    return (abs(contrib), sign)


def _write_weight_for_dim(rule: FFNRule, output_dim_name: str, output_offset: Optional[int]) -> float:
    """Find the write weight for the given (name, offset). 0.0 if not written."""
    for wt in rule.writes:
        if wt.dim.name == output_dim_name:
            if output_offset is None or wt.dim.offset == output_offset:
                return wt.weight
    return 0.0


def write_dims(rule: FFNRule) -> list[tuple[str, int, float]]:
    """Return list of (output_dim_name, offset, write_weight) tuples that
    the rule writes to (with nonzero weight)."""
    return [(wt.dim.name, wt.dim.offset, wt.weight) for wt in rule.writes if wt.weight != 0.0]


def is_dominant_writer(
    rule: FFNRule,
    output_dim_name: str,
    competing_rules: list[FFNRule],
    *,
    output_offset: Optional[int] = None,
    backbone_bound: float = 0.0,
    margin: float = 1.0,
    S: Optional[float] = None,
) -> tuple[bool, float]:
    """Check if `rule` dominates over `competing_rules` + backbone at
    the given output dim, comparing only same-sign contributions.

    Override rules (positive write_weight) and suppressor rules
    (negative write_weight) have different goals at a shared dim, so
    cross-sign rules are treated as non-competing. Within a sign,
    dominance compares contribution magnitudes:

    * Override: dominator's positive contribution magnitude must be
      >= max(other positives) + backbone + margin.
    * Suppressor: dominator's negative contribution magnitude must be
      >= max(other negative magnitudes) + backbone + margin.

    All magnitudes -- ``margin`` included (FX-7 F4) -- are in MACHINE
    (silu) units: the residual amplitudes the lowered PureFFN writes at
    the score maximum (``S`` defaults to ``E.SCALE``).

    Returns (is_dominant, margin_actual). ``margin_actual`` is
    ``rule_magnitude - (competing_max + backbone_bound)``.
    """
    rule_mag, rule_sign = signed_contribution_bound(
        rule, output_dim_name, output_offset=output_offset, S=S
    )
    same_sign_mags: list[float] = []
    for r in competing_rules:
        m, s = signed_contribution_bound(
            r, output_dim_name, output_offset=output_offset, S=S
        )
        if s == rule_sign:
            same_sign_mags.append(m)
    competing_max = max(same_sign_mags, default=0.0)
    required = competing_max + backbone_bound + margin
    return (rule_mag >= required, rule_mag - (competing_max + backbone_bound))
