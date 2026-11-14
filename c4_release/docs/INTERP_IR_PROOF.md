# INTERP_IR_PROOF — W-IR: lowered weights ≡ declared semantics, per constructor

Status: **DONE** (wave W-IR; findings **FIXED** by wave FX-7 — see the
findings section). Artifacts:
[`analysis/interp_irproof/proof_lowering.py`](../analysis/interp_irproof/proof_lowering.py)
(+ [`results/irproof_results.json`](../analysis/interp_irproof/results/irproof_results.json),
all numbers below from that run: 812 FFN rule instances (+17 attention
spec/bundle instances, +5 embedding bundles), 24,098 FFN behavioral
probes (+~130 attention sequences), 25,248 invariant model-checks, 1,040
predicate pairs; CPU-only, 6.5 s, 548 MB RSS).

**Compiler under test**: originally the weight-authoring IR pipeline
(`neural_vm/unified_compiler/`) at git `452db860` == `main`, the final
production state — the parent of the surgical GOLDEN deletion
(`26970d03`) on minflop-canonical; `git log main..26970d03 --
c4_release/neural_vm/unified_compiler` lists only the deletion itself,
so the pinned tree is byte-identical with what production last built.
The W-IR run imported the compiler from a pristine `git archive`
extraction. **As of FX-7** the compiler tree is restored byte-identical
from that pin into this branch (the restore commit's `git diff` vs
`452db860` on those paths is empty) and carries the eight gap fixes;
the harness now imports the WORKTREE tree (falling back to the pinned
snapshot on pre-restore branches) and records
`compiler_source`/`compiler_head_sha` in the results meta.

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
| `FFNRule.constant_write` | cell algebra + fp64 silu forward + independent step | 8 cond patterns (empty/dup-dim/`+offset`/`A+0` alias/negative) × 6 thresholds (incl 0.0, −1.0) × 6 write patterns (incl dup-dim, empty) = **288, exhaustive**; 3,114 probes; shipped gate 50/60 ok at W-IR (the 10 DRIFTs = gate-shape limits) — **60/60 ok post-FX-7 F6** | **PASS** | numeric weights/thresholds are grids, not all of ℝ — sound because each expected cell is affine in every numeric parameter, so structure+grid ⇒ equality everywhere |
| `FFNRule.gated_write` | same + gate row (gate, gate_weight, gate_terms, gate_bias) | 3 cond × 2 thr × 4 gate variants (None/±1/0.5) × 3 gate_terms × 3 gate_biases (0, 1, −2.5) × 2 writes = **432, exhaustive**; 18,252 probes; gate 60/60 | **PASS** | same affine-parameter caveat |
| `step_function_rule` | docstring contract → fields → cell algebra + behavior | 5 thresholds (incl −0.5, 0, 2.5) × 3 write_values (incl negative) × 2 gate = **30, exhaustive**; 795 probes | **PASS** | — |
| `one_hot_indicator_rule` | same | **all 16 band cells** + gate/gate_terms variant = 17; 204 probes | **PASS** | — |
| `band_range_check_rules` | per-cell expansion | 7 (lo,hi) ranges (incl lo==hi degenerate, full band, boundary 12–15) + gated = 8 bundles (**40 rules**); 699 probes; `lo>hi` raises ✓ | **PASS** | — |
| `multi_way_and_rule` | derived-threshold formula + behavior on the full {0,1} cube | 7 weight tuples (default thr) + 4 explicit thr + gated = 12 in the W-check; **780 weight tuples** exhaustively cube-checked in the AND-hood analysis | **PASS (weights/behavior)** · **PASS (default threshold; F1 FIXED in FX-7: derived thr = total − min_w/2, a true AND for any positive weights)** | — |
| `multi_way_or_rules` | per-condition rule expansion + accumulation | 5 condition lists (incl empty) + gated/multi-write = 6 (**11 rules**) | **PASS** | overlapping-condition accumulation is declared caller responsibility (docstring) — verified additive |
| `cancel_residual_rule` | sign-flipped write | 2 out_dims (incl self-cancel) × 2 values × 2 gates = 8 | **PASS** | — |
| `lookup_table_rules` | per-key scaling `write_value_scale·raw/S` | plain / scaled+gated+scope / empty table = 3 (**~7 rules**) | **PASS** | — |
| multi-rule bundles | additive cells across rules | overlapping write dims, 3-rule mix, identical duplicate rule (double amplitude), condition-dim == write-dim | **PASS** | — |
| `S` variants | same, S-scaled | S ∈ {10, 50, 100, 200} | **PASS** | deep-band/calibration margins are S-relative (stated in code) |
| `DeclarativeAttentionHeadSpec` + `AP`/`AO` | independent cell algebra (Q/O at `head_idx·HD`, K/V at `kv_head_idx·HD`, GQA grouping, custom-`head_dim` cumulative bases, **assignment** last-wins) + independent fp64 causal masked-softmax forward from the declared writes | 10 specs: multi-slot, negative weights, duplicate same-cell writes, boundary slot `HD−1`, slopes {0.5, 2.0}, GQA `group_size` {2, 4}, empty spec; + 3-spec bundle, same-`head_idx` collision, 2 custom-`head_dim` orders; 11 behavioral sequences each (amplitude sweep, ties, random dense); out-of-range slot raises ✓; slope-onto-bufferless-target raises ✓ (F7 FIXED in FX-7: fail-loud) | **PASS** | GQA + custom `head_dim` are **weight-level only**: `PureAttention.forward` has no KV-repeat / fixed per-head HD — behavioral bridge needs the deployed GQA/vision runtime |
| `TokenEmbeddingRule` (`embed_write`/`head_weight_write`/`head_bias_write`) | independent accumulation table | 5 bundles over 9 rules: int vs tuple token_ids, `+offset` writes, dup cells, cross-rule accumulation, empty writes/token list; bogus-target + bad-head_bias `ValueError` paths ✓; raw-tuple writes raise clean `ValueError` ✓ (F8 FIXED in FX-7) | **PASS** | — |
| secondary constructors | direct contract checks | `MultiPassOp.lower_multi_pass` per-pass == single-pass oracle; `StructuralOp.resolve_num_heads` exhaustive small domain; `RuntimeAttentionFragment.should_emit` (None/True/False); `Primitives.lower_ffn_rules` **bitwise ==** `CompilerIR.lower_ffn`; `layer_compiler._dispatch_operation_ir(ffn)` reaches the same lowerer; `FFNRule.dominates_at_for` fallback; guard raises | **PASS** | — |

## Lowering-level invariants

| invariant | statement | check | result |
|---|---|---|---|
| INV-P predicate engine | `entails`/`satisfiable`/`overlaps` sound (decider-True ⇒ semantic-True) vs exhaustive finite-model enumeration per pair; universe over mentioned atom families + fresh witnesses; marker/byte partition axiom `is_byte ⟺ mark == NONE`; `opcode_in_step` domain = ∅+singletons (VM: one opcode per step) | 1,040 pairs (24² curated atom pairs + 11 crafted + 500 random predicates) | **PASS** — 0 unsound entails, 0 unsound sat, 0 overlap-miss, 0 overlap-phantoms post-FX-7 F5; 2 incomplete entails remain (cross-family OR-structure, direction-safe) |
| INV-E `effective_predicate` | every model where the rule CAN fire satisfies the effective predicate (over-approximation soundness) | 526 rules × 48-model universe = 25,248 checks | **PASS on the FULL grid post-FX-7 F3** (union-of-reaching-subsets; 0 violations in every regime; degenerates to the historical AND in the strict-conjunction regime) |
| INV-C contribution algebra | sign classification, same-sign-only dominance, offset addressing; measured amplitude vs algebra | crafted collisions + 44 one-hot-regime probes | **PASS** post-FX-7 F4 (machine/silu units; algebra == measured on the one-hot witness), bridge bound `|Δ| ≤ Σ|w|·silu(S(Σpos−thr))` holds ∀ probes |
| INV-S scopes / `dominates_at` | `verify_rule_scopes` passes exact/conjunct/always-true scopes, flags too-narrow + always-false scopes; `verify_rule_strength` margins; corpus census | 8 constructed cases + 140 live `scope=` literals | **PASS** post-FX-7 F2 (legacy dim-presence language translated; census 140/140 parse, 0 errors) |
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

## Findings (W-IR reported 8 contract-layer gaps; NONE were weight-
lowering bugs — the lowered weights are exact. **ALL EIGHT ARE NOW FIXED
by wave FX-7**, weight-neutral on every production rule instance; fix
records below, each with its harness witness.)

**F1 — FIXED (semantics; zero production weight change).**
`multi_way_and_rule`'s derived threshold was the max-weight midpoint
`total − max_w/2`, which lets the subset missing condition `i` fire iff
`w_i ≤ max_w/2` — 738/780 enumerated weight tuples violated the
docstring's flat "fires iff ALL" claim; it held only for balanced
weights (`max_w < 2·min_w`). Fix: the derivation is now
`total − min_w/2` — exactly midway between the largest proper-subset
sum (`total − min_w`) and the all-on sum, a true AND for ANY strictly
positive weights, matching the codebase's own
`band_guarantees._default_all_conditions_threshold`. For balanced
weights the two formulas coincide exactly, and ALL 311 production call
sites in `ops/` pass an explicit `threshold=` (none uses the derived
default), so no production rule instance changes. Witness: AND-hood
clean on 780/780 tuples + the derived threshold asserted to lie in
`(total − min_w, total]`; the old formula characterized analytically
(would violate on the same 738).

**F2 — FIXED (translation shim).** 52/138 live `scope=` literals were
in the legacy dim-presence language (`MARK_AX and OP_EQ`,
`IS_BYTE and TEMP+3`, `IO_IN_OUTPUT_MODE AND OUTPUT_BYTE_LO+0 …`),
which `predicates.parse` rejected (`unknown atom` /
`unexpected character '+'`) — their scope contracts unchecked as
`scope_parse_error`. The migration doc's intent (§4 documents the
legacy language AS the checkable one) says teach the parser, not
migrate the literals: `predicates.parse_with_legacy` /
`translate_legacy` now translate each legacy atom to its DECLARED dim
semantics (the same mapping `effective_predicate` uses), via
`effective_predicate.dim_semantics_map` = static registry UNION the new
metadata-only `register_residual_band(semantics=…)` declarations
(the two previously untranslatable op-private bands declare theirs at
their l14 registration sites). `verify_rule_scopes` parses through the
shim; unknown atoms still fail loud. Witness: census 140/140 literals
parse (was 86 ok / 52 error), and a census parse error is now a harness
FAIL.

**F3 — FIXED (tightened approximation).** The contradiction collapse
under-approximated the firing set outside strict-conjunction rules:
witnesses `MARK_PC+MARK_AX thr 0.5` (fires at every AX row) and
`+CONST thr 1.5` both collapsed to the `_CONTRADICTION` sentinel
("fires nowhere") → `verify_rule_scopes` vacuously passed ANY scope
(4,709 model-rule violations out of regime). Fix:
`effective_predicate` now returns the UNION over threshold-reaching
subsets of the AND of those conditions' semantics (hard blockers ANDed
as NOT-semantics per disjunct; the documented gate fallback preserved).
It degenerates to exactly the historical AND-of-positives in the
strict-conjunction regime, so production conjunction rules keep their
previous effective predicates; `_CONTRADICTION` now means
provably-cannot-fire. Witness: 0 violations across the full 25,248
model-rule grid in BOTH regimes; the two historical witnesses get
non-contradiction effective predicates covering the AX row.

**F4 — FIXED (converted to machine units).** The strength verifier's
algebra ran in step units (`w · max(0, Σpos − thr)`), reading 0.01
where the lowered machine writes 1.0 on the one-hot witness (ratio
exactly 100 at S=100) — absolute margins were step-units, not residual
units. Fix: `max_contribution` / `signed_contribution_bound` /
`is_dominant_writer` compute `w · silu(S · max(0, Σpos − thr))` with
`S` defaulting to `E.SCALE` and pluggable per call — exactly the
amplitude the machine writes at the score maximum; the whole
strength-verifier stack (writer_index, verify_rule_strength) now
speaks residual units. Witness: the one-hot witness ASSERTS algebra ==
measured lowered residual write (1.0 == 1.0); the proven bridge bound
stays as the soundness statement.

**F5 — FIXED (missing entails rules added).** The partition axiom
`is_byte ⟺ mark == NONE` was encoded in `atom_contradicts` but not
`atom_subsumes`, so `entails('mark == SP', 'NOT is_byte')` returned
False (15/1,040 pairs → false scope-violation alarms; 3 overlap
phantoms). Fix: `atom_subsumes` gains the sound cross-family
implications of the axiom in both directions (marking atoms vs
`is_byte`/`NOT is_byte`, including the set forms; `NOT is_byte`
deliberately entails no specific `MarkEq` — any of the 7 marker roles
is possible — an unsound variant of exactly that shape was caught by
the INV-P finite-model oracle during development). Witness: 0 unsound
entails / 0 unsound sat / 0 overlap-miss / 0 overlap-phantom over the
1,040 pairs; incomplete entails 15 → 2 (cross-family OR-structure
tautologies, direction-safe). The `opcode_in_step` set reasoning stays
exact only under the VM's one-opcode-per-step contract (witness
characterization preserved).

**F6 — FIXED (gate taught the shapes).** The shipped gate
`compare_symbolic_to_lowered_ffn` went fail-loud DRIFT on 11 sampled
edge instances (threshold ≤ 0 exact ties, always-saturated negative
thresholds, shared-condition-dim margin conflicts) because
`_synthetic_ffn_state` produced ONE state piling each rule's shortfall
onto shared dims. Fix: `_synthetic_ffn_states` emits a probe battery —
one state per calibratable rule with exactly that rule at the silu==1
calibration manifold plus the rest state — and rules sitting in the
step/machine transition band in a given state (the CHECK-S divergence,
by design) are compared through the declared silu algebra instead of
the step idealization. Weight-level checks and calibration-manifold
step checks unchanged; explicit `state=` keeps the historical
single-state behavior. Witness: shipped-gate samples full-ok on every
family with 0 DRIFT notes (was 50/60 + 3/4); five pinned shape
witnesses ok; mutation sensitivity preserved (mutated threshold and
mutated write dim still flagged, plus post-lowering W_down corruption).

**F7 — FIXED (fail-loud).** Spec-carried `alibi_slope` was silently
dropped on attention targets without an `alibi_slopes` buffer (bare
`PureAttention`). Fix: `generate_attention_head` raises `ValueError`
naming the head/slope/target when the buffer is absent. Production is
unaffected: the deployed module (`AutoregressiveAttention`) registers
the buffer on every ALiBi build (the default). Witness: lowering a
slope-carrying spec onto bare `PureAttention` must raise
`ValueError` (harness counter `alibi_slope_on_bare_target_raises`);
GQA/custom-`head_dim` remain weight-level-only as before (behavioral
bridge still needs the deployed GQA/dynamic-HD runtime).

**F8 — FIXED (clean validation).** `TokenEmbeddingRule(target=
"head_bias", writes=(("O", 1.0),))` crashed `__post_init__` with
`AttributeError: 'tuple' object has no attribute 'dim'` instead of the
intended `ValueError`. Fix: `__post_init__` validates every element of
`writes` is a `WriteTerm` (all three targets) before the head_bias
shape check, raising a `ValueError` that names the offending index and
points at the convenience constructors. Witness: the embedding proof
records the clean `ValueError`; an `AttributeError` there is now a
harness FAIL.

**FX-7 weight-neutrality record** (weights are frozen; no fix may
change lowered weights on any production rule instance):
F1 — no production caller derives the threshold (311/311 explicit;
balanced derivations coincide anyway). F2/F3/F4/F5 —
verifier-subgraph files only; no build-path module
(`full_vm_compiler_dynamic` → `layer_compiler` → `ops/` →
`ir`/`primitives`) imports them (the four `layer_compiler` audit hooks
import `op_introspect`/`dim_integrity`/`dsl_interpreter`/
`model_shape_constraint`, none of which touch the changed modules).
F2's `register_residual_band(semantics=…)` and the two l14 declarations
are name-table metadata (same class as `register_band_category`).
F6 — verification helpers only; `lower_ffn` untouched. F7 — raise-only;
the deployed target exposes the buffer. F8 — validation only;
production uses the `WriteTerm`-building classmethods. The golden-hash
gate (`tools/_isa_golden_hash.py`) was deleted with the model in
`26970d03` and cannot be run on this branch; the byte-identity gates
that remain are the `compare_symbolic_to_lowered_*` self-checks: the
FFN gate is exercised on every harness instance (full-ok post-F6), and
the attention + embedding gates were run standalone (embedding 3/3
bundles ok; attention ok except a duplicate-same-cell-write DRIFT that
reproduces IDENTICALLY on the pristine pinned tree — pre-existing gate
expectation vs assignment semantics, covered by the W-IR oracle, not an
FX-7 regression).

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
(`--quick` = weight-level only). Since FX-7 the harness imports the
worktree's restored+fixed `neural_vm` tree when present (results meta
records `compiler_source` and `compiler_head_sha`); on branches without
the restored tree it falls back to the pristine pinned `git archive`
snapshot of `452db860`.
