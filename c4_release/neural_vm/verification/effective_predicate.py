"""
F-5: Effective-predicate inference from FFNRule conditions.

Given an FFNRule, returns a predicate over token-position state
characterizing positions where the rule CAN fire. Conservative
over-approximation: the actual firing set is a SUBSET of the
returned predicate's satisfying positions.
"""

from __future__ import annotations

from typing import List, Optional

from neural_vm.dim_registry import DimRegistry
from neural_vm.unified_compiler.ir import FFNRule
from neural_vm.verification.predicates import (
    And,
    Atom,
    Not,
    Or,
    Predicate,
    parse,
    satisfiable,
)


def dim_semantics_map(registry: DimRegistry):
    """Return ``{dim_name: semantics_predicate_str}`` over the static dim
    registry UNION the op-local residual-band declarations.

    FX-7 (W-IR F2): op-private over-width bands (``register_residual_band``)
    live outside the static registry; their bands' owners can now declare a
    position-semantics predicate at the registration site, and this union
    is the single source both for the legacy scope-atom translation
    (:func:`predicates.parse_with_legacy`) and for
    :func:`effective_predicate` below, so a scope literal and a condition
    dim referencing the same band resolve to the SAME predicate.
    """
    sem = {name: slot.semantics for name, slot in registry.slots.items()
           if slot.semantics is not None}
    try:
        from neural_vm.unified_compiler.ops.residual_band_registry import (
            collect_registered_band_semantics,
        )
        sem.update(collect_registered_band_semantics())
    except ImportError:
        pass
    return sem


HARD_BLOCKER_THRESHOLD = 1e6   # |weight| >= this is treated as hard NOT-blocker

# Maximum disjunct count permitted in any single contribution to the
# AND-of-positives / AND-of-NOT-blockers. Predicates whose NNF expansion
# would exceed this are dropped (weaker over-approximation, still safe).
_MAX_DISJUNCTS_PER_CONTRIB = 4

# Total DNF size budget: product of all kept contributions' disjunct
# counts must not exceed this. Once the budget is exhausted, remaining
# multi-disjunct contributions are dropped (further weakening).
_TOTAL_DNF_BUDGET = 256


# Sentinel tautology expressed via the DSL: returned when we have no
# useful information to constrain the over-approximation.
_TAUTOLOGY = parse("step_is_fresh OR NOT step_is_fresh")

# Sentinel contradiction expressed via the DSL: returned when the AND of
# positive condition semantics (and NOT-blockers) is unsatisfiable -- i.e.,
# the rule's effective firing set is empty under our over-approximation,
# meaning two condition semantics structurally contradict (e.g., MARK_MEM
# AND CMP+X-with-mark==AX). entails(contradiction, anything) returns True
# vacuously, so callers treating effective_predicate output as the firing
# set under-approximation correctly conclude "rule fires nowhere -> any
# scope claim trivially holds."
_CONTRADICTION = parse("is_byte AND NOT is_byte")


def _nnf_disjunct_count(p: Predicate, negated: bool = False) -> int:
    """Estimate the number of disjuncts that `p` (optionally negated)
    would contribute to a DNF cross-product, in NNF form.

    Multiplicative across And children; additive across Or children.
    Atoms count as 1. Used to bound contributions and avoid exponential
    blowup downstream in `entails()`.
    """
    if isinstance(p, Atom):
        return 1
    if isinstance(p, Not):
        return _nnf_disjunct_count(p.child, not negated)
    if isinstance(p, And):
        if negated:
            # NOT (A AND B) -> NOT A OR NOT B -> additive
            return sum(_nnf_disjunct_count(c, True) for c in p.children)
        # AND -> multiplicative cross-product
        total = 1
        for c in p.children:
            total *= _nnf_disjunct_count(c, False)
            if total > _MAX_DISJUNCTS_PER_CONTRIB * 4:
                return total  # short-circuit
        return total
    if isinstance(p, Or):
        if negated:
            # NOT (A OR B) -> NOT A AND NOT B -> multiplicative
            total = 1
            for c in p.children:
                total *= _nnf_disjunct_count(c, True)
                if total > _MAX_DISJUNCTS_PER_CONTRIB * 4:
                    return total
            return total
        return sum(_nnf_disjunct_count(c, False) for c in p.children)
    return 1


# FX-7 (W-IR F3): max number of positive-weight conditions for the tight
# subset-reachability enumeration (2**n subsets); beyond this the sound
# coarser union-of-singles approximation is used instead.
_MAX_TIGHT_CONDITIONS = 10


def effective_predicate(rule: FFNRule, registry: DimRegistry) -> Predicate:
    """Return the predicate over token-position state characterizing
    positions where `rule` can fire under `registry`.

    FX-7 (W-IR F3) subset-reachability over-approximation.  The rule
    fires iff ``sum(cond_value * weight) >= threshold`` with condition
    dims bounded by 1.0, so any position where the rule CAN fire has the
    set of ON conditions reaching the threshold.  Therefore

        firing set  ⊆  UNION over threshold-reaching subsets S of
                       (AND of the semantics of the conditions in S)

    (negative-weight conditions can only lower the score, so they are
    dropped; hard blockers are ANDed as NOT-semantics into every
    disjunct; gate semantics are ANDed in as before).  In the strict-
    conjunction regime (threshold > sum(pos weights) - min(pos weights):
    dropping any one condition kills the rule) the ONLY reaching subset
    is the full set, so the result degenerates to exactly the historical
    AND-of-positives -- every production conjunction rule keeps its
    previous effective predicate byte-for-byte.

    Outside that regime the historical AND-of-positives was an UNDER-
    approximation (W-IR F3: a subset could carry the threshold while the
    full AND was unsatisfiable -> the contradiction sentinel claimed
    "fires nowhere" and verify_rule_scopes vacuously passed ANY scope).
    The union-of-subsets result is sound everywhere; the contradiction
    sentinel is now returned only when the rule provably CANNOT fire
    (no subset reaches the threshold, or every reaching subset's
    semantics are structurally unsatisfiable) -- modulo the documented
    gate fallback below.

    Contributions whose NNF expansion would exceed
    ``_MAX_DISJUNCTS_PER_CONTRIB`` disjuncts are treated as unconstrained
    (their weight still counts toward reachability) -- a strictly weaker,
    still-sound approximation.  Rules with more than
    ``_MAX_TIGHT_CONDITIONS`` positive conditions, or whose reaching-
    subset count would exceed ``_TOTAL_DNF_BUDGET``, use the coarser but
    sound union-of-single-condition-semantics.
    """
    semantics_map = dim_semantics_map(registry)

    # ---- collect positive candidates: (pred_or_None, weight) ----------
    pos: List[tuple] = []          # (Predicate or None, weight)
    pos_weight_total = 0.0
    for term in rule.conditions:
        if term.weight <= 0:
            continue
        sem_str = semantics_map.get(term.dim.name)
        if sem_str is None:
            pos.append((None, float(term.weight)))   # unconstrained dim
            pos_weight_total += float(term.weight)
            continue
        sem_pred = parse(sem_str)
        if _nnf_disjunct_count(sem_pred) > _MAX_DISJUNCTS_PER_CONTRIB:
            pos.append((None, float(term.weight)))   # too complex: drop
            pos_weight_total += float(term.weight)
            continue
        pos.append((sem_pred, float(term.weight)))
        pos_weight_total += float(term.weight)

    # ---- hard blockers (ANDed as NOT-semantics into every disjunct) ---
    blocker_preds: List[Predicate] = []
    for term in rule.conditions:
        if term.weight >= 0 or abs(term.weight) < HARD_BLOCKER_THRESHOLD:
            continue
        sem_str = semantics_map.get(term.dim.name)
        if sem_str is None:
            continue
        sem_pred = parse(sem_str)
        if _nnf_disjunct_count(sem_pred, negated=True) > _MAX_DISJUNCTS_PER_CONTRIB:
            continue
        blocker_preds.append(sem_pred)

    # ---- gate candidates (F-5-gate-extension, unchanged behavior) ------
    gate_pos_candidates: List[tuple] = []
    gate_blocker_candidates: List[tuple] = []
    if rule.gate is not None:
        gate_sem_str = semantics_map.get(rule.gate.name)
        if gate_sem_str is not None:
            gate_sem_pred = parse(gate_sem_str)
            dc = _nnf_disjunct_count(gate_sem_pred, negated=False)
            if dc <= _MAX_DISJUNCTS_PER_CONTRIB:
                gate_pos_candidates.append((gate_sem_pred, dc))

    for gt in rule.gate_terms:
        sem_str = semantics_map.get(gt.dim.name)
        if sem_str is None:
            continue
        sem_pred = parse(sem_str)
        if gt.weight > 0:
            dc = _nnf_disjunct_count(sem_pred, negated=False)
            if dc > _MAX_DISJUNCTS_PER_CONTRIB:
                continue
            gate_pos_candidates.append((sem_pred, dc))
        elif gt.weight < 0:
            if abs(gt.weight) >= HARD_BLOCKER_THRESHOLD:
                dc = _nnf_disjunct_count(sem_pred, negated=True)
                if dc > _MAX_DISJUNCTS_PER_CONTRIB:
                    continue
                gate_blocker_candidates.append((sem_pred, dc))
            # else: soft blocker, dropped in over-approximation
        # weight == 0: skip

    gate_parts: List[Predicate] = [p for p, _dc in gate_pos_candidates]
    gate_parts.extend(Not(p) for p, _dc in gate_blocker_candidates)
    gate_result: Optional[Predicate] = None
    if gate_parts:
        gate_result = (
            gate_parts[0] if len(gate_parts) == 1
            else And(tuple(gate_parts))
        )

    threshold = float(rule.threshold)

    def _disjunct(preds: List[Predicate]) -> Optional[Predicate]:
        """Build AND(preds + blockers + gate); None means the disjunct
        is the unconstrained tautology (no constraining parts)."""
        parts = list(preds)
        parts.extend(Not(p) for p in blocker_preds)
        if gate_result is not None:
            parts.append(gate_result)
        if not parts:
            return None    # tautology disjunct
        return parts[0] if len(parts) == 1 else And(tuple(parts))

    # ---- enumerate threshold-reaching subsets ---------------------------
    disjuncts: List[Predicate] = []
    saw_tautology = False
    tight = len(pos) <= _MAX_TIGHT_CONDITIONS
    if tight:
        n = len(pos)
        for mask in range(1 << n):
            weight_sum = 0.0
            preds: List[Predicate] = []
            constrained = False
            for i in range(n):
                if not (mask >> i) & 1:
                    continue
                pred_i, w_i = pos[i]
                weight_sum += w_i
                if pred_i is not None:
                    preds.append(pred_i)
                    constrained = True
            if weight_sum < threshold:
                continue
            if not constrained and not blocker_preds and gate_result is None:
                saw_tautology = True     # unconstrained disjunct
                continue
            d = _disjunct(preds)
            if d is None:
                saw_tautology = True
                continue
            disjuncts.append(d)
            if len(disjuncts) > _TOTAL_DNF_BUDGET:
                tight = False    # over budget: fall through to coarse mode
                break

    if not tight:
        # Coarse sound approximation: union of single-condition semantics
        # (every reaching subset's conjunction is contained in the
        # semantics of each of its members), plus a tautology disjunct
        # whenever some reaching subset constrains nothing.
        disjuncts = []
        saw_tautology = threshold <= 0.0 or any(
            p is None and w >= threshold for p, w in pos)
        for pred_i, w_i in pos:
            if pred_i is None:
                continue
            d = _disjunct([pred_i])
            if d is None:
                saw_tautology = True
                continue
            disjuncts.append(d)

    # ---- assemble --------------------------------------------------------
    result: Optional[Predicate] = None
    sat_parts: List[Predicate] = [d for d in disjuncts if satisfiable(d)]
    if saw_tautology:
        # an unconstrained reaching subset: the rule can fire anywhere
        # the blockers/gate allow; if those are empty too this is the
        # plain tautology.
        gate_or_none = gate_result
        if gate_or_none is None and not blocker_preds:
            result = _TAUTOLOGY
        elif gate_or_none is not None and not blocker_preds:
            result = gate_or_none
        else:
            result = _disjunct([])
            if result is None:
                result = _TAUTOLOGY
    elif sat_parts:
        result = sat_parts[0] if len(sat_parts) == 1 else Or(tuple(sat_parts))

    if result is not None:
        return result

    # No satisfiable disjunct remains: the rule provably cannot fire
    # under the one-hot value bound (no threshold-reaching subset has a
    # satisfiable semantics conjunction).
    #
    # EXCEPTION (F-5-gate-extension, preserved): if the rule has a
    # `gate`/`gate_terms` and the gate-only predicate is satisfiable,
    # fall back to JUST the gate semantics.  Even when condition
    # semantics describe a wire's source position (e.g., MEM_STORE has
    # "mark == MEM" but is relayed into STACK0 positions), the gate's
    # semantics correctly identifies the firing set.  Without this
    # fallback, all 255 of L10's tail_stack0_store_loaded_byte_* rules
    # collapse to contradiction sentinels and silently bypass scope
    # verification.
    if gate_result is not None and satisfiable(gate_result):
        return gate_result
    return _CONTRADICTION
