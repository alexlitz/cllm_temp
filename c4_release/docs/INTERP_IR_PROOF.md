# INTERP_IR_PROOF — W-IR: lowered weights ≡ declared semantics, per constructor

Status: **DONE** (wave W-IR). Artifacts:
[`analysis/interp_irproof/proof_lowering.py`](../analysis/interp_irproof/proof_lowering.py)
(+ [`results/irproof_results.json`](../analysis/interp_irproof/results/irproof_results.json),
all numbers below from that run: 812 FFN rule instances (+17 attention
spec/bundle instances, +5 embedding bundles), 24,098 FFN behavioral
probes (+~130 attention sequences), 25,248 invariant model-checks, 1,040
predicate pairs; CPU-only, 6.5 s, 548 MB RSS).

**Compiler under test**: the weight-authoring IR pipeline
(`neural_vm/unified_compiler/`) at git `452db860` == `main`, the final
production state — the parent of the surgical GOLDEN deletion
(`26970d03`) on minflop-canonical; `git log main..26970d03 --
c4_release/neural_vm/unified_compiler` lists only the deletion itself,
so the pinned tree is byte-identical with what production last built.
The proof imports the compiler from a pristine `git archive` extraction
at run time (never modified, never mixed with the worktree's
minflop-canonical `neural_vm/`).

## The two-level contract being proven

The **declared semantics** of this compiler is the cell-write algebra
(`docs/FFN_RULE_MIGRATION_PATTERN.md` §2 table + constructor docstrings):

```
W_up[unit, cond.dim]     += S * cond.weight          b_up[unit] = -S * threshold
W_gate[unit, gate.dim]   += gate_weight              b_gate[unit] = gate_bias (1.0 constant)
W_gate[unit, term.dim]   += term.weight   (gate_terms)
W_down[write.dim, unit]  += write.weight
```

On top of it live two *idealized readings* of the same declaration:

* **step semantics** (`CompilerIR.symbolic_ffn`): fires iff
  `Σ cond·w ≥ threshold`, contributes `gate_value · write_weight`;
* **silu algebra** (what `PureFFN.forward` actually computes):
  `y = x + Σ_u silu(S·(score_u − thr_u)) · gate_pre_u · write_u`.

The proofs below establish (i) the lowered tensors are EXACTLY the
declared cell algebra (CHECK-W, exhaustive per constructor), (ii) the
module forward is EXACTLY the silu algebra of the declaration (CHECK-B,
region probes), (iii) the step reading equals the machine exactly on the
calibration manifold `score−thr = 1.278464542761074/S` (where
`silu ≡ 1`) and deep below threshold, and diverges by design in the
transition band (CHECK-S, characterized) — which is precisely why the
production gate `_synthetic_ffn_state` probes every rule at
`thr + margin`.

## Constructor × {oracle, coverage, result, gap}

Oracle column: every expectation is computed by an INDEPENDENT pure-Python
expansion of the declared data (own `NAME+k` parser, own cell tables, own
fp64 silu/softmax; the compiler is only ever the *object under test*).
"exhaustive" = full cross-product of the enumerated grid.

| constructor | oracle | instance coverage | result | gap |
|---|---|---|---|---|
| `FFNRule.constant_write` | cell algebra + fp64 silu forward + independent step | 8 cond patterns (empty/dup-dim/`+offset`/`A+0` alias/negative) × 6 thresholds (incl 0.0, −1.0) × 6 write patterns (incl dup-dim, empty) = **288, exhaustive**; 3,114 probes; shipped gate 50/60 ok (the 10 DRIFTs = gate-shape limits, F6) | **PASS** | numeric weights/thresholds are grids, not all of ℝ — sound because each expected cell is affine in every numeric parameter, so structure+grid ⇒ equality everywhere |
| `FFNRule.gated_write` | same + gate row (gate, gate_weight, gate_terms, gate_bias) | 3 cond × 2 thr × 4 gate variants (None/±1/0.5) × 3 gate_terms × 3 gate_biases (0, 1, −2.5) × 2 writes = **432, exhaustive**; 18,252 probes; gate 60/60 | **PASS** | same affine-parameter caveat |
| `step_function_rule` | docstring contract → fields → cell algebra + behavior | 5 thresholds (incl −0.5, 0, 2.5) × 3 write_values (incl negative) × 2 gate = **30, exhaustive**; 795 probes | **PASS** | — |
| `one_hot_indicator_rule` | same | **all 16 band cells** + gate/gate_terms variant = 17; 204 probes | **PASS** | — |
| `band_range_check_rules` | per-cell expansion | 7 (lo,hi) ranges (incl lo==hi degenerate, full band, boundary 12–15) + gated = 8 bundles (**40 rules**); 699 probes; `lo>hi` raises ✓ | **PASS** | — |
| `multi_way_and_rule` | derived-threshold formula + behavior on the full {0,1} cube | 7 weight tuples (default thr) + 4 explicit thr + gated = 12 in the W-check; **780 weight tuples** exhaustively cube-checked in the AND-hood analysis | **PASS (weights/behavior)** · **CHARACTERIZED (default threshold, F1)** | F1 |
| `multi_way_or_rules` | per-condition rule expansion + accumulation | 5 condition lists (incl empty) + gated/multi-write = 6 (**11 rules**) | **PASS** | overlapping-condition accumulation is declared caller responsibility (docstring) — verified additive |
| `cancel_residual_rule` | sign-flipped write | 2 out_dims (incl self-cancel) × 2 values × 2 gates = 8 | **PASS** | — |
| `lookup_table_rules` | per-key scaling `write_value_scale·raw/S` | plain / scaled+gated+scope / empty table = 3 (**~7 rules**) | **PASS** | — |
| multi-rule bundles | additive cells across rules | overlapping write dims, 3-rule mix, identical duplicate rule (double amplitude), condition-dim == write-dim | **PASS** | — |
| `S` variants | same, S-scaled | S ∈ {10, 50, 100, 200} | **PASS** | deep-band/calibration margins are S-relative (stated in code) |
| `DeclarativeAttentionHeadSpec` + `AP`/`AO` | independent cell algebra (Q/O at `head_idx·HD`, K/V at `kv_head_idx·HD`, GQA grouping, custom-`head_dim` cumulative bases, **assignment** last-wins) + independent fp64 causal masked-softmax forward from the declared writes | 10 specs: multi-slot, negative weights, duplicate same-cell writes, boundary slot `HD−1`, slopes {0.5, 2.0}, GQA `group_size` {2, 4}, empty spec; + 3-spec bundle, same-`head_idx` collision, 2 custom-`head_dim` orders; 11 behavioral sequences each (amplitude sweep, ties, random dense); out-of-range slot raises ✓ | **PASS** | GQA + custom `head_dim` are **weight-level only** (F7): `PureAttention.forward` has no KV-repeat / fixed per-head HD — behavioral bridge needs the deployed GQA/vision runtime |
| `TokenEmbeddingRule` (`embed_write`/`head_weight_write`/`head_bias_write`) | independent accumulation table | 5 bundles over 9 rules: int vs tuple token_ids, `+offset` writes, dup cells, cross-rule accumulation, empty writes/token list; bogus-target + bad-head_bias `ValueError` paths ✓ | **PASS** | raw-tuple `head_bias` writes crash `AttributeError` instead of `ValueError` (unclean validation, recorded) |
| secondary constructors | direct contract checks | `MultiPassOp.lower_multi_pass` per-pass == single-pass oracle; `StructuralOp.resolve_num_heads` exhaustive small domain; `RuntimeAttentionFragment.should_emit` (None/True/False); `Primitives.lower_ffn_rules` **bitwise ==** `CompilerIR.lower_ffn`; `layer_compiler._dispatch_operation_ir(ffn)` reaches the same lowerer; `FFNRule.dominates_at_for` fallback; guard raises | **PASS** | — |

## Lowering-level invariants

| invariant | statement | check | result |
|---|---|---|---|
| INV-P predicate engine | `entails`/`satisfiable`/`overlaps` sound (decider-True ⇒ semantic-True) vs exhaustive finite-model enumeration per pair; universe over mentioned atom families + fresh witnesses; marker/byte partition axiom `is_byte ⟺ mark == NONE`; `opcode_in_step` domain = ∅+singletons (VM: one opcode per step) | 1,040 pairs (24² curated atom pairs + 11 crafted + 500 random predicates) | **PASS** — 0 unsound entails, 0 unsound sat, 0 overlap-miss; 15 incomplete entails + 3 overlap-phantoms (both direction-safe, F5) |
| INV-E `effective_predicate` | every model where the rule CAN fire satisfies the effective predicate (over-approximation soundness) | 526 rules × 48-model universe = 25,248 checks | **PASS in the strict-conjunction regime** (241 rules, 0 violations — the production rule shape); **violated outside it** (F3) |
| INV-C contribution algebra | sign classification, same-sign-only dominance, offset addressing; measured amplitude vs algebra | crafted collisions + 44 one-hot-regime probes | **PASS** + units gap characterized (F4), bridge bound `|Δ| ≤ Σ|w|·silu(S(Σpos−thr))` holds ∀ probes |
| INV-S scopes / `dominates_at` | `verify_rule_scopes` passes exact/conjunct/always-true scopes, flags too-narrow + always-false scopes; `verify_rule_strength` margins; corpus census | 6 constructed cases + 138 live `scope=` literals | **PASS** + census finding (F2) |
| `symbolic_ffn` == independent step oracle | the compiler's own executor implements the declared step semantics | 4,408 probe evaluations | **PASS** |
| CHECK-S step vs silu | exact-agreement region empty of violations; transition band quantified | per-family: **0 exact-region violations** across all 24,098 probes | **PASS** (characterization, table below) |

### CHECK-S: where the step reading equals the machine (S = 100, write 2/S)

| score−thr | step | silu algebra | lowered (fp32) |
|---|---|---|---|
| −2.0 | 0 | −5.5e−87 | 0.0 |
| −0.5 | 0 | −1.9e−22 | −1.9e−22 |
| −0.2 | 0 | −8.2e−10 | −8.2e−10 |
| −0.05 | 0 | −6.7e−04 | −6.7e−04 |
| **0.0 (tie)** | **0.02** | **0.0** | **0.0** |
| **+0.01278 (calibration)** | **0.02** | **0.02** | **0.02** |
| +0.05 | 0.02 | 0.099 | 0.099 |
| **+0.5 (one-hot firing)** | **0.02** | **1.0** | **1.0** |
| +2.0 | 0.02 | 4.0 | 4.0 |

Exact agreement ⟺ `δ ≤ −17/S` (leak < tolerance) or `δ = 1.278464…/S`.
The production gate (`compare_symbolic_to_lowered_ffn`) probes exactly
the calibration manifold; its step (3) cannot see the transition band.
Gate **sensitivity proven**: mutating a declared threshold or a write dim
and validating the mutated weights against the original declaration is
FLAGGED in both cases.

## Findings (verbatim; NONE are weight-lowering bugs — the lowered
weights are exact; these are declared-semantics/verifier-coverage gaps.
Per task rules they are reported, not fixed.)

**F1 — `multi_way_and_rule` default threshold is not an AND for
unbalanced weights.** Docstring claims "fires iff ALL conditions are
active"; derived threshold `thr = total − max/2` lets the subset missing
condition `i` fire iff `w_i ≤ max_w/2`, so the flat claim holds only
when `max_w < 2·min_w`. **738/780** enumerated weight tuples (sizes 1–4
over {0.5, 1, 2, 3, 10}) violate it. Minimal witness:
`multi_way_and_rule(conditions=[("A", 0.5), ("B", 1.0)], …)` → thr 1.0;
state `A=0, B=1` scores 1.0 ≥ 1.0 → fires without all conditions. The
"balanced" qualifier in the docstring headline is load-bearing and
unstated in the flat claim.

**F2 — production `scope=` strings split across two languages; 52/138
(37.7%) are outside the verifier's language.** `predicates.parse`
accepts a closed atom set (`mark == SP`, `is_byte`, `byte_index == k`,
…) and rejects the legacy dim-presence language still used across ops
(`MARK_AX and OP_EQ`, `IS_BYTE and TEMP+3`, …) with
`unknown atom` / `unexpected character '+'`. `verify_rule_scopes`
reports these as `scope_parse_error` — i.e. the scope contract for those
rules is **unchecked** (fail-loud, not silently passed). Census over the
9 ops files carrying literal scopes: 138 literals, 86 parse, 52 error.
Examples verbatim: `flag_gated_ops.py: 'IO_IN_OUTPUT_MODE AND
OUTPUT_BYTE_LO+0 AND OUTPUT_BYTE_HI+0' -> unexpected character '+'`;
`l10_ops.py: 'MARK_AX and OP_EQ' -> unknown atom: 'MARK_AX'`.
`docs/FFN_RULE_MIGRATION_PATTERN.md` §4 documents the legacy language as
if it were the checkable one.

**F3 — `effective_predicate`'s contradiction collapse under-approximates
the firing set outside strict-conjunction rules.** When two
positive-condition semantics contradict (e.g. `MARK_PC` + `MARK_AX`),
the collapse returns the `_CONTRADICTION` sentinel ("fires nowhere") —
sound only if the threshold cannot be met without both. Witnesses
(rules that DO fire but get the empty effective predicate, so
`verify_rule_scopes` vacuously passes any scope):
`constant_write(conditions=[("MARK_PC",1.0),("MARK_AX",1.0)],
threshold=0.5)` (either marker alone reaches 0.5; fires at every AX row)
and `…("MARK_PC",1.0),("MARK_AX",1.0),("CONST",1.0)], threshold=1.5`
(the always-on CONST dim carries the threshold at AX rows even though
1.5 > every single weight). Exhaustive result: **0 violations in the
strict-conjunction regime** (thr > Σpos − min pos: dropping any one
condition kills the rule — where production conjunction rules live);
4,709 model-rule violations across the other 285 grid rules. The
gate-fallback path (contradictory conditions + satisfiable gate
semantics → gate semantics) reproduced and behaves as documented.

**F4 — the strength verifier's algebra runs in step units, not machine
units.** `max_contribution = w · max(0, Σpos − thr)`: for
`one_hot_indicator_rule(NIB,7)→O (write_value 2.0)` it computes **0.01**
while the lowered machine writes **1.0** (ratio exactly 100 =
silu(S·0.5)/1·(1/S- scaling)). Ranking among same-scale rules is
unaffected (uniform factor in the saturated regime), but absolute
margins (`margin=1.0`) are step-units, not residual units. Bridge bound
proven ∀ 44 one-hot-regime probes: `|ΔO| ≤ Σ|w|·silu(S·(Σpos − thr))`.

**F5 — predicate-decider incompleteness on the partition axiom (safe
direction).** `entails('mark == SP', 'NOT is_byte')` returns False (the
axiom `is_byte ⟺ mark == NONE` is encoded in `atom_contradicts` but not
in `atom_subsumes`), 15/1,040 pairs. Effect: false scope-violation
alarms, never missed violations. Related: `overlaps` produces 3 phantom
competitors (stricter checking); zero missed competitors under the
single-opcode-step domain. If a step ever carried 2+ opcodes the
`opcode_in_step` set reasoning would miss competitors (witness step
`{ENT, MUL}` satisfies both `in {ENT}` and `in {MUL, ADJ}`, decider says
disjoint) — exact only under the VM's one-opcode-per-step contract.

**F6 — the shipped byte-identity gate has a fail-loud shape limitation.**
On 11 sampled edge instances (threshold ≤ 0 exact ties, always-saturated
negative thresholds, bundles whose shared condition dims cannot hold
every rule at its calibration margin simultaneously) the gate reports
DRIFT (`symbolic expected 0.02, lowered observed 2` etc.):
`_synthetic_ffn_state` has no knob to place such rules at
`thr + margin`. The direction is safe (never PASSes a bad lowering —
mutation tests confirm it flags real weight errors), and CHECK-B here
verifies the lowered forward on those exact shapes equals the declared
algebra. The gate is simply not a complete checker for non-production
rule shapes.

**F7 — attention lowering scope boundaries (documented, verified at
weight level).** Spec-carried `alibi_slope` writes only onto targets
that expose an `alibi_slopes` buffer (`generate_attention_head` checks
`hasattr`); bare `PureAttention` silently drops it (deployed attention
modules expose the buffer — the proof target registers it). `group_size
> 1` (GQA) K/V row bases and custom `head_dim` cumulative layouts are
proven at weight level; behavioral bridging requires the deployed
GQA-repeating / dynamic-HD runtime, out of scope here.

**F8 — `TokenEmbeddingRule(target="head_bias", writes=(("O", 1.0),))`
crashes with `AttributeError: 'tuple' object has no attribute 'dim'`**
in `__post_init__` instead of the intended `ValueError` (unclean
validation of malformed input; the canonical single-write forms behave
correctly).

## Honest scope — what this composes to, and what it does not

**Composes to**: for any `CompilerIR` layer whose FFN rules are produced
by the proven constructors, `CompilerIR.lower_ffn` writes exactly the
declared cells (the lowerer is a per-rule loop, independent of rule
origin; the proof covers every rule FORM over the parameter grids, and
each expected cell is affine in every numeric field, so grid + structure
⇒ all values). Same for attention heads via `lower_attention`/
`generate_attention_heads` and for `lower_token_embeddings`.
`PureFFN.forward`/`PureAttention.forward` then compute exactly the
declared silu/masked-softmax algebra of those cells (proven jointly on
24,098 + 100+ probes, fp32 vs independent fp64). Multi-rule additivity,
duplicate-dim accumulation, assignment-vs-accumulation semantics, and
`start_unit`/`write_scale`/S plumbing are covered.

**Does NOT compose to** (stated boundary):
* full-model lowering — dim-layout construction (`DimResolver`,
  allocators, auto-widen/repack), op ordering in `layer_compiler`,
  cross-op accumulation into shared blocks, `apply_ffn_band_suppressors`
  post-passes; those are gated by the golden hash + 1096 suite, not here;
* the deployed runtime semantics around the blocks — softmax1 sink
  normalization, KV eviction, GQA KV-repeat, RoPE (PureAttention here
  runs plain softmax with an explicitly baked causal/ALiBi mask);
* `CompositeFFNFragment` / `RuntimeAttentionFragment.bake_fn` /
  `StructuralOp` resize bodies — imperative escape hatches whose
  declared semantics IS the carried callable (`should_emit`,
  `resolve_num_heads`, and the fragment emission order are checked);
* the transition-band behavior of the step idealization (CHECK-S
  characterizes it; it is inherent to the silu representation, not a
  translation error).

Re-run after any compiler change with
`python c4_release/analysis/interp_irproof/proof_lowering.py`
(`--quick` = weight-level only).
