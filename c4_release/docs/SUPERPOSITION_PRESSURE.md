# SUPERPOSITION_PRESSURE — forcing more ground-truth features than neurons, then checking mixing vs coarsening causally

Branch `task-superpos` (from `minflop-canonical` @ 52db760e). Code + raw results:
`analysis/superposition_pressure/` (`common.py`, `train_grid.py`, `run_grid.py`,
`census.py`, `run_census_queue.py`, `sae_probe.py`, `run_sae_queue.py`,
`aggregate.py`, `inspect_neurons.py`, `tuning_probe.py`, `sanity.py`;
`results/` = train/census/SAE JSON + `tables.md` + `summary.json`;
`results/neurons/` = per-neuron census records; `ckpts/` = every trained model,
gitignored — see §10).
Analysis/training only: no model-build code touched, no large VM loaded.

## TL;DR (169 trained models, every neuron censused; details and scope below)

- **Single task replicates already_clean**: ADD alone → 74–90% monosemantic
  final-layer neurons at every working width; the cliff is bimodal per seed
  (d=12: 0/3 solved, d=32: 3/3), no partial band.
- **Eight exclusive tasks, same architecture/census/thresholds → 1–9%
  monosemantic** at every width d=8–128; 40–56% of final-layer neurons compute
  different functions for different tasks.
- **Causal mixing is real**: 22–51% of the individually load-bearing neurons in
  K=8 nets (d=8–32, every sparsity) are needed by ≥2 tasks AND compute a
  different function for each (task-mean ablation + task-swap test). Robust to
  ablation type, thresholds and sign-flip tolerance; 15–37% under the strictest
  prefix-free variant. Mixing is NOT redundancy: redundant copies are never
  individually load-bearing.
- **But the squeeze is not what creates it (for ≥4 tasks)**: load-bearing
  fraction collapses with width (97% at d=8 → 1.4% at d=64 → 0% at d=128 —
  the already_clean redundancy), while the mixing share among neurons that
  matter stays 31–46% (graded ΔCE, d=8–32). What drives mixing is the number of
  exclusive tasks: 2-task nets mostly PARTITION (42–62% dedicated neurons) and
  mix only a little, only when squeezed.
- **Coarsening coexists**: the biggest class in narrow K=8 nets is `shared` —
  one coarse feature (e.g. a_k−b_k) needed by up to 6 tasks.
- **Partially-learned nets don't drop tasks**: failed/partial tasks keep 58–75
  load-bearing neurons, ≥86% shared with or mixed into solved tasks.
- **No sparsity threshold**: no Zipf effect, no rare-vs-frequent effect within a
  model (Spearman ρ mean +0.15, 16 neg / 31 pos).
- **SAEs do no better in the superposed regime**: hidden-factor best atom AUC
  0.64–0.81 (K=8) vs 0.63–0.75 (K=1), 0.10–0.22 below a linear probe, best atoms
  task-agnostic; a single MLP neuron beats the best atom in 29/30 models.

## 0. The question

`docs/ALREADY_CLEAN_ON_OUR_TESTBED.md` found that squeezing a trained adder
(d 128→32) produces COARSENING, not mixing: final-layer mono-neuron share rose
35→54→99%, the "mixed"-looking wide neurons were redundant copies, and d=16 fell
off a cliff with no partially-learned band. Its own scope caveat: one synthetic
algorithm, ~4 factors, a 4× pressure range, so "we cannot rule out that a much
harsher squeeze with a partially-learned solution WOULD mix."

Superposition theory (Elhage et al. 2022, *Toy Models of Superposition*) says
when mixing should appear: when there are MORE features than dimensions and the
features are SPARSE. One task with ~4 always-present factors is dense and small —
it never satisfies either condition. This experiment builds the regime that does.

## 1. Design

### 1.1 Tasks (all ground-truth factors exact by construction)

One shared format, signalled by a task token: `[T_t] a0..a5 b0..b5 = r0..r5`
(digits LSB-first, 20 tokens, vocab 19 = 10 digits + 8 task tokens + `=`).
Answer digit r_k is predicted at position 13+k. Factors are defined at every
answer position k, exactly as already_clean defines a_k, b_k, s_k, carry c_k.

| task | operands | output r_k | census factors (per k) | binary factor (SAE/probe) |
|---|---|---|---|---|
| ADD | decimal | digit k of (a+b) mod 10^6 | a, b, s=a+b, carry-in | carry-in (hidden) |
| CMP | decimal | prefix compare of digits 0..k (lt/eq/gt) | a, b, local cmp, prefix state | a_k<b_k (output-aligned) |
| XOR | bits | a_k XOR b_k | a, b, x | x (= output) |
| SUB | decimal | digit k of (a−b) mod 10^6 | a, b, a−b, borrow-in | borrow-in (hidden) |
| DMUL | decimal | (a_k·b_k) mod 10 | a, b, product, product tens | product ≥ 10 (hidden) |
| AND | bits | a_k AND b_k | a, b, y | y (= output) |
| PAR | decimal | prefix parity of Σ(a_j+b_j) | a, b, local parity, prefix state | local parity (hidden) |
| SMUL | decimal | digit k of a·b_0 mod 10^6 | a, multiplier b_0, product, carry-in (0–8) | carry-in > 0 (hidden) |

Task sets: K=1 {ADD} (the already_clean subject, shortened to 6 digits);
K=2 {ADD, CMP}; K=4 {+XOR, SUB}; K=8 {all}. At K=8 there are 30 factor types ×
6 positions = 180 position-specific ground-truth factors (most multi-valued),
against MLP widths of 4d = 32…512 neurons per layer and residual widths d = 8…128.
Every task's answers were verified against a pure-Python reference on 4,000
samples (0 mismatches) and the factor identities (r = (a+b+carry) mod 10 etc.)
asserted (`sanity.py`).

**Sparsity.** Tasks are mutually exclusive (one task per sequence), so each
task's features are active with probability p_t — the toy-models sparsity knob.
Three frequency conditions for K>1: `uniform` (p_t = 1/K), `zipf1`
(p ∝ 1/rank), `zipf2` (p ∝ 1/rank²; at K=8 p_t spans 0.655 … 0.010). Which task
gets which rank is a SEED-SPECIFIC permutation, so task difficulty and task
frequency are not confounded across seeds.

### 1.2 Model family and training

Exactly the already_clean family: 2 layers, 4 heads, pre-LN, learned positional
embeddings, FFN 4d with GELU, final LN, untied unembedding without bias,
MultiheadAttention-style biased in/out projections, PyTorch-default init
(parameter counts are identical to already_clean's: d=8 2,216 … d=128 404,096).
It is re-implemented with a leading MODEL axis so 3–9 models train in one
process; AdamW is elementwise, the loss is a sum of per-model losses and gradient
clipping is per model, so this is mathematically the same as independent runs.

Training: AdamW lr 1e-3, betas (0.9, 0.98), wd 0.01, 500-step warmup, cosine to
10%, batch 256 per model, **fixed 30,000 steps for every cell** (fixed step
budget rather than wall time, so a task with frequency p_t sees 256·30k·p_t
examples in every cell; the one exception is the 90k-step budget check, §2). Loss on the 6 answer tokens. TF32 matmuls for training
only; every evaluation and every analysis below runs in full fp32.
Evaluation: greedy autoregressive exact-match (EM) on 1,000 fresh samples per task.

Task status (pre-set before looking at per-task results, refined once): `solved`
EM ≥ 0.95; `partial` EM ≥ shortcut + 0.10; `failed` otherwise, where `shortcut`
is the EM of the best cheap shortcut for that task, by simulation (per-position
majority token; ADD/SUB without carry; CMP local compare only; PAR local parity
only; SMUL only for b_0∈{0,1}): ADD .05, CMP .60, XOR .02, SUB .05, DMUL .00,
AND .18, PAR .03, SMUL .20. (The first status rule used EM ≥ 0.05 and would have
called SMUL's trivial b_0=0 solutions "partial"; it is superseded.)

### 1.3 Measurements per model

All on BALANCED fresh eval sets (equal samples per task, whatever the training
mix), all MLP neurons of both layers, post-GELU, at the 6 answer-predicting positions.

(a) **Selectivity census — already_clean's definitions, applied within each
task**: eta² of the neuron's activation by each of the task's factors at each k,
averaged over k; `mono` = top factor ≥ 0.30 with margin ≥ 0.15; `mixed` ≥ 0.30
without the margin; `inert` = nothing ≥ 0.10 and no causal effect; `weak` = rest.
A task counts for a neuron only where the neuron is ENGAGED (within-task
variance ≥ 10% of its max over tasks). For K=1 this is exactly already_clean's
census. For K>1 a neuron selective in ≥2 engaged tasks is `multi_shared` or
`multi_poly` depending on whether it computes one function or several (see (c)).

(b) **Causal census** (1,000 samples/task, teacher-forced): ablate one neuron
at every answer position and count, per task, the newly-wrong answer-token rate
(base-correct → wrong). Two ablations: `zero` (already_clean's protocol) and
**`tmean`** = replace the activation with its own mean for that (task, k). tmean
removes only the neuron's WITHIN-task variation (the factor information) and
keeps any task-conditional offset, so a neuron that merely signals task identity
or acts as a per-task bias is NOT counted as load-bearing. **Load-bearing (LB)
for task t** iff ≥ 1% of task-t answer tokens become wrong.

(c) **Same function or different functions? — the task-swap test.** Re-run each
task's samples with the task token swapped to another task (only in-distribution
directions: never decimal operands under a binary-task token) and correlate the
neuron's activation under the two tokens across the SAME inputs (Pearson, per k,
averaged). Correlation is affine-invariant: a neuron computing the same feature
with a task-dependent gain/offset keeps corr ≈ 1; one re-purposed by the task
token does not. The neuron's **number of distinct functions** over a task set S
= connected components of the graph on S with an edge where the symmetrized swap
correlation ≥ 0.5 (chaining merges, so this under-counts).

**Causal classes** (tmean ablation, primary):
`inert`/`quiet`/`redundant` = LB for no task (redundant = selective but
individually non-load-bearing: the already_clean "copies"); `dedicated` = LB for
exactly one task (**task partition**); `shared` = LB for ≥2 tasks that all see
ONE function (**one coarse feature, many users**); **`mixing`** = LB for ≥2
tasks that split into ≥2 distinct functions — the neuron's within-task variation
is needed by several tasks AND it computes something different for each. That
is causal polysemanticity, and it cannot be produced by redundancy (redundant
copies are not individually load-bearing) or by a shared input feature (that
would be one function).

Design note (honesty): after a 2-model pilot (not part of the grid; artifacts in
`/dev/shm/wave3_superpos/pilot_results/`), two definitions were changed BEFORE
the grid ran: the arbiter for "different function" moved from the
activation-change magnitude (rho) to the affine-invariant swap correlation,
because the pilot showed a_k-tuned neurons with task-dependent gain scoring
rho > 1; and "mixing" became "≥ 2 function components" rather than "mean
correlation < 0.5". The rho variant is reported as a sensitivity column; so are
k=0-only swap correlation (no answer prefix at all), a sign-flip-tolerant |corr|
variant, zero-ablation, five LB thresholds τ, and a graded ΔCE criterion.

(d) **Dictionaries vs probes** (`sae_probe.py`, seed 0, uniform + zipf2): ReLU
SAE with the EXACT already_clean protocol (unit-norm decoder, L1 3e-3, 8d atoms,
3000 steps) plus a 10× sparser L1 and a TopK-8 SAE, trained on 60k final-
residual activations drawn from the model's OWN task mix (rare tasks stay rare),
at k ∈ {1,2,4}; per task, best single-atom AUC for the task's binary factor on
task-t samples vs a linear probe, the best raw residual dimension and the best
final-layer MLP neuron. Plus residual geometry: per-task within-task PCA dims
for 90% variance summed over tasks / d (>1 ⇒ tasks must share residual
dimensions), and mean |cos| between different tasks' factor directions vs the
random-direction baseline √(2/πd).

### 1.4 Grid actually run

| K | widths d | sparsity | seeds | models |
|---|---|---|---|---|
| 1 (ADD) | 8, 12, 16, 24, 32, 64 | — | 0,1,2 | 18 |
| 2 | 8, 12, 16, 32, 64 | uniform, zipf1, zipf2 | 0,1,2 | 45 |
| 4 | 8, 12, 16, 32, 64 | uniform, zipf1, zipf2 | 0,1,2 | 45 |
| 8 | 8, 12, 16, 24, 32, 64 | uniform, zipf1, zipf2 | 0,1,2 | 54 |
| 8 | 128 | uniform, zipf2 | 0,1 | 4 |
| 8 (budget check) | 12, 90k steps (3×) | uniform | 0,1,2 | 3 |

169 models, every one censused (selectivity + 2 causal ablations + task swap);
SAE/probe on 30 of them. The plan was revised ONCE mid-run (logged in
`run_grid.py`): measured d=64 at ~52 ms/step on the shared GPU, so K=2/K=4
dropped d=24 and K=8 d=128 went from 9 to 4 models. Runtime per group is in
`results/train_*.json` (`wall_s`) and `results/grid_runtime.json`.

## 2. Accuracy frontier — the partially-learned regime exists here

Cell = mean over seeds of (#solved / #partial / #failed tasks) and, in
parentheses, mean exact-match over tasks.

| K | sparsity | d=8 | d=12 | d=16 | d=24 | d=32 | d=64 | d=128 |
|---|---|---|---|---|---|---|---|---|
| 1 | uniform | 0.0/0.0/1.0 (0.00) | 0.0/0.0/1.0 (0.00) | 0.7/0.0/0.3 (0.67) | 0.7/0.0/0.3 (0.67) | 1.0/0.0/0.0 (1.00) | 1.0/0.0/0.0 (1.00) | — |
| 2 | uniform | 1.0/0.0/1.0 (0.50) | 2.0/0.0/0.0 (1.00) | 2.0/0.0/0.0 (1.00) | — | 2.0/0.0/0.0 (1.00) | 2.0/0.0/0.0 (1.00) | — |
| 2 | zipf1 | 0.7/0.7/0.7 (0.64) | 2.0/0.0/0.0 (1.00) | 2.0/0.0/0.0 (1.00) | — | 2.0/0.0/0.0 (1.00) | 2.0/0.0/0.0 (1.00) | — |
| 2 | zipf2 | 0.7/0.3/1.0 (0.48) | 2.0/0.0/0.0 (1.00) | 1.7/0.3/0.0 (0.87) | — | 2.0/0.0/0.0 (1.00) | 2.0/0.0/0.0 (1.00) | — |
| 4 | uniform | 1.7/0.3/2.0 (0.50) | 3.0/0.3/0.7 (0.83) | 4.0/0.0/0.0 (1.00) | — | 4.0/0.0/0.0 (1.00) | 4.0/0.0/0.0 (1.00) | — |
| 4 | zipf1 | 1.0/1.0/2.0 (0.42) | 2.7/1.0/0.3 (0.82) | 3.7/0.3/0.0 (0.99) | — | 4.0/0.0/0.0 (1.00) | 4.0/0.0/0.0 (1.00) | — |
| 4 | zipf2 | 0.7/0.3/3.0 (0.30) | 1.7/0.7/1.7 (0.57) | 3.0/0.7/0.3 (0.85) | — | 4.0/0.0/0.0 (1.00) | 4.0/0.0/0.0 (1.00) | — |
| 8 | uniform | 2.0/0.7/5.3 (0.37) | 4.3/1.7/2.0 (0.69) | 7.0/0.3/0.7 (0.90) | 7.7/0.3/0.0 (0.99) | 8.0/0.0/0.0 (1.00) | 8.0/0.0/0.0 (1.00) | 8.0/0.0/0.0 (1.00) |
| 8 | zipf1 | 2.3/0.3/5.3 (0.35) | 4.7/0.7/2.7 (0.63) | 5.3/1.0/1.7 (0.75) | 7.0/1.0/0.0 (0.96) | 7.7/0.3/0.0 (1.00) | 8.0/0.0/0.0 (1.00) | — |
| 8 | zipf2 | 2.0/1.0/5.0 (0.33) | 2.7/1.0/4.3 (0.42) | 5.0/0.3/2.7 (0.68) | 7.0/0.3/0.7 (0.92) | 7.0/0.7/0.3 (0.95) | 8.0/0.0/0.0 (1.00) | 8.0/0.0/0.0 (1.00) |

Per-task EM, K=8 (mean over seeds; zipf ranks are seed-specific):

Uniform:

| d | ADD | CMP | XOR | SUB | DMUL | AND | PAR | SMUL |
|---|---|---|---|---|---|---|---|---|
| 8 | 0.00 | 0.38 | 1.00 | 0.00 | 0.03 | 1.00 | 0.45 | 0.09 |
| 12 | 0.13 | 0.98 | 1.00 | 0.60 | 0.75 | 1.00 | 0.99 | 0.10 |
| 16 | 0.98 | 1.00 | 1.00 | 0.99 | 0.99 | 1.00 | 1.00 | 0.24 |
| 24 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.88 |
| 32 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 64 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 128 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Zipf2:

| d | ADD | CMP | XOR | SUB | DMUL | AND | PAR | SMUL |
|---|---|---|---|---|---|---|---|---|
| 8 | 0.00 | 0.64 | 0.74 | 0.00 | 0.01 | 0.84 | 0.34 | 0.09 |
| 12 | 0.00 | 0.66 | 0.83 | 0.05 | 0.35 | 1.00 | 0.43 | 0.05 |
| 16 | 0.33 | 0.97 | 1.00 | 0.66 | 0.68 | 1.00 | 0.67 | 0.10 |
| 24 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.35 |
| 32 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.64 |
| 64 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 128 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

- **Single task (K=1, ADD alone) reproduces already_clean's cliff**: every seed
  is either ~1.00 or ~0.00 (d=8: 0/3 solved, d=12: 0/3, d=16: 2/3, d=24: 2/3,
  d=32: 3/3, d=64: 3/3) — bimodal per seed, NO partial band, even with the
  6-digit task.
- **Multi-task nets live in a wide partially-capable band.** At K=8, d=8–16 (all
  sparsities) and d=24–32 (zipf) the typical net solves some tasks, half-solves
  others and fails the rest (e.g. K=8 uniform d=12: 4.3 solved / 1.7 partial /
  2.0 failed per net; zipf2 d=16: 5.0 / 0.3 / 2.7). This is the regime the
  already_clean caveat asked about.
- **8 tasks fit where 1 task barely fits.** K=8 uniform solves ADD at d=16 in
  3/3 seeds (EM 0.98) while ADD alone does so in 2/3; K=4 solves ADD at d=12 in
  1/3 uniform seeds where ADD alone is 0/3. Adding seven more tasks does not
  move ADD's own cliff outward — the strongest behavioural hint that the tasks
  share machinery rather than partition it.
- **Budget check.** The K=8 d=12 uniform cell retrained for 90k steps (3×):
  ADD 0.04/0.26/0.07 → 0.98/0.99/0.98, SUB 0.87/0.02/0.90 → 0.989/0.995/0.980,
  DMUL → ≥0.996; SMUL stays unsolved (0.11/0.10/0.37). So much of the d=12
  "partial" band is an optimisation-budget effect, not a hard capacity limit —
  "partial" in this report always means "at 30k steps". (§6 shows the causal
  structure does not depend on it.)

## 3. Selectivity census (already_clean's per-neuron definitions)

FINAL MLP layer, % of neurons, mean±sd over seeds (uniform sparsity shown; all
sparsities in `results/tables.md` §B — they look alike). `mono`/`mixed`/`weak`/
`inert` are already_clean's classes; `multi_shared` = selective in ≥2 engaged
tasks computing ONE function across them (swap test); `multi_poly` = selective in
≥2 engaged tasks with ≥2 distinct functions — "looks polysemantic".

| K | sparsity | d | acc (mean EM) | mono | mixed (within-task) | multi_shared | multi_poly | weak | inert |
|---|---|---|---|---|---|---|---|---|---|
| 1 | uniform | 8 | 0.00 | 0±0 | 0±0 | 0±0 | 0±0 | 100±0 | 0±0 |
| 1 | uniform | 12 | 0.00 | 32±29 | 1±1 | 0±0 | 0±0 | 67±30 | 0±0 |
| 1 | uniform | 16 | 0.67 | 74±18 | 15±10 | 0±0 | 0±0 | 11±8 | 0±0 |
| 1 | uniform | 24 | 0.67 | 78±17 | 3±1 | 0±0 | 0±0 | 19±18 | 0±0 |
| 1 | uniform | 32 | 1.00 | 90±5 | 4±2 | 0±0 | 0±0 | 6±4 | 0±0 |
| 1 | uniform | 64 | 1.00 | 81±14 | 9±6 | 0±0 | 0±0 | 10±9 | 0±0 |
| 2 | uniform | 8 | 0.50 | 8±3 | 52±5 | 7±6 | 6±7 | 26±6 | 0±0 |
| 2 | uniform | 12 | 1.00 | 15±7 | 22±7 | 35±11 | 24±8 | 3±3 | 0±0 |
| 2 | uniform | 16 | 1.00 | 15±9 | 21±3 | 44±3 | 10±9 | 10±4 | 0±0 |
| 2 | uniform | 32 | 1.00 | 19±7 | 13±2 | 59±11 | 1±0 | 8±5 | 0±0 |
| 2 | uniform | 64 | 1.00 | 23±3 | 18±3 | 35±13 | 12±9 | 11±2 | 0±0 |
| 4 | uniform | 8 | 0.50 | 10±8 | 23±15 | 28±16 | 27±19 | 11±12 | 0±0 |
| 4 | uniform | 12 | 0.83 | 4±5 | 6±3 | 33±7 | 57±8 | 0±0 | 0±0 |
| 4 | uniform | 16 | 1.00 | 8±1 | 10±4 | 53±10 | 26±14 | 3±1 | 0±0 |
| 4 | uniform | 32 | 1.00 | 11±2 | 7±1 | 60±4 | 18±3 | 4±1 | 0±0 |
| 4 | uniform | 64 | 1.00 | 8±5 | 7±2 | 41±6 | 40±6 | 4±1 | 0±0 |
| 8 | uniform | 8 | 0.37 | 5±4 | 4±1 | 39±16 | 49±14 | 3±3 | 0±0 |
| 8 | uniform | 12 | 0.69 | 4±0 | 1±2 | 55±10 | 40±12 | 0±0 | 0±0 |
| 8 | uniform | 16 | 0.90 | 4±2 | 5±1 | 47±4 | 43±8 | 0±0 | 0±0 |
| 8 | uniform | 24 | 0.99 | 3±0 | 2±1 | 39±3 | 56±2 | 0±0 | 0±0 |
| 8 | uniform | 32 | 1.00 | 3±1 | 6±2 | 42±7 | 48±6 | 0±0 | 0±0 |
| 8 | uniform | 64 | 1.00 | 4±1 | 4±1 | 40±8 | 50±8 | 2±1 | 0±0 |
| 8 | uniform | 128 | 1.00 | 5±1 | 3±1 | 43±5 | 47±7 | 3±1 | 0±0 |

- **K=1 replicates already_clean**: at every solved width the final layer is
  mono-dominated (74–90% mono), failed widths are `weak` (d=8: 100% weak).
  (Our 6-digit adder is already 81% mono at d=64, so the 35→99% rise of the
  10-digit adder is not reproduced as a trend — at this task size it is clean at
  every working width.)
- **K=2 is in between**: final-layer mono 8–26%, with much within-task `mixed`
  (13–52%) and `multi_shared` (7–59%), and little `multi_poly` (1–28%).
- **K≥4: the monosemantic neuron all but disappears — at EVERY width.** K=8
  final-layer mono is 1–9% from d=8 to d=128 (K=4: 4–21%). The neurons are
  selective in several tasks at once: 27–60% (K=8) are `multi_poly` — they
  compute different functions for different tasks — and most of the rest are
  `multi_shared` (one function reused, e.g. an a_k−b_k unit). Same architecture,
  same width, same census, same thresholds: one task → ~80% clean neurons; eight
  tasks → ~3%.
- **Width does not change the picture**: K=8 `multi_poly` is 49/40/43/56/48/50/47%
  at d=8/12/16/24/32/64/128 (uniform). The polysemantic-looking neurons are there
  in the unpressured d=64 and d=128 nets too (every task solved with slack). Whether they are
  REAL mixing, redundancy or a shared feature is a causal question — §4.

## 4. Causal census — mixing vs redundancy vs partition vs shared feature

### 4.1 Class fractions (task-mean ablation, PRIMARY), all MLP neurons, mean±sd over 3 seeds

| K | sparsity | d | acc | inert | quiet | redundant | dedicated | shared | MIXING | mixing/LB | mixing/LB (zero-abl) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | uniform | 8 | 0.00 | 12±6 | 3±3 | 0±0 | 85±3 | 0±0 | 0±0 | 0±0 | 0±0 |
| 1 | uniform | 12 | 0.00 | 1±2 | 11±10 | 2±2 | 85±10 | 0±0 | 0±0 | 0±0 | 0±0 |
| 1 | uniform | 16 | 0.67 | 1±1 | 16±4 | 22±12 | 61±10 | 0±0 | 0±0 | 0±0 | 0±0 |
| 1 | uniform | 24 | 0.67 | 11±10 | 29±3 | 40±20 | 19±9 | 0±0 | 0±0 | 0±0 | 0±0 |
| 1 | uniform | 32 | 1.00 | 6±5 | 27±7 | 64±10 | 3±0 | 0±0 | 0±0 | 0±0 | 0±0 |
| 1 | uniform | 64 | 1.00 | 10±4 | 32±5 | 58±9 | 0±0 | 0±0 | 0±0 | — | — |
| 2 | uniform | 8 | 0.50 | 0±0 | 1±1 | 23±13 | 55±3 | 16±6 | 5±6 | 5±6 | 25±11 |
| 2 | uniform | 12 | 1.00 | 0±0 | 1±1 | 27±9 | 53±9 | 14±3 | 5±0 | 7±1 | 10±1 |
| 2 | uniform | 16 | 1.00 | 1±1 | 8±3 | 58±18 | 28±17 | 4±2 | 2±2 | 2±4 | 4±5 |
| 2 | uniform | 32 | 1.00 | 4±6 | 11±5 | 70±3 | 13±4 | 1±0 | 0±0 | 0±0 | 0±0 |
| 2 | uniform | 64 | 1.00 | 0±0 | 21±7 | 78±7 | 1±1 | 0±0 | 0±0 | 0±0 | 3±4 |
| 4 | uniform | 8 | 0.50 | 0±0 | 3±2 | 17±10 | 20±10 | 40±8 | 21±10 | 25±8 | 39±2 |
| 4 | uniform | 12 | 0.83 | 0±0 | 0±0 | 5±0 | 16±7 | 50±8 | 29±6 | 30±6 | 40±3 |
| 4 | uniform | 16 | 1.00 | 1±1 | 6±4 | 44±6 | 16±3 | 23±5 | 9±3 | 19±5 | 19±9 |
| 4 | uniform | 32 | 1.00 | 4±5 | 10±5 | 74±5 | 7±1 | 3±1 | 2±1 | 20±12 | 16±8 |
| 4 | uniform | 64 | 1.00 | 0±0 | 17±4 | 82±5 | 0±0 | 0±0 | 0±0 | 35±2 | 69±24 |
| 8 | uniform | 8 | 0.37 | 0±0 | 0±0 | 1±1 | 2±2 | 56±8 | 42±6 | 42±6 | 43±3 |
| 8 | uniform | 12 | 0.69 | 0±0 | 0±0 | 1±1 | 3±0 | 69±4 | 27±4 | 27±4 | 28±6 |
| 8 | uniform | 16 | 0.90 | 0±0 | 0±0 | 18±7 | 14±4 | 38±9 | 30±2 | 37±5 | 31±4 |
| 8 | uniform | 24 | 0.99 | 0±0 | 6±3 | 29±9 | 28±6 | 10±4 | 27±6 | 41±2 | 42±2 |
| 8 | uniform | 32 | 1.00 | 0±0 | 3±2 | 57±7 | 19±3 | 6±5 | 15±3 | 39±10 | 38±10 |
| 8 | uniform | 64 | 1.00 | 0±0 | 7±2 | 91±2 | 1±0 | 0±0 | 0±0 | 10±13 | 22±12 |
| 8 | uniform | 128 | 1.00 | 0±0 | 8±0 | 92±0 | 0±0 | 0±0 | 0±0 | — | — |
| 8 | zipf1 | 8 | 0.35 | 0±0 | 0±0 | 1±1 | 4±1 | 44±11 | 51±9 | 51±10 | 51±11 |
| 8 | zipf1 | 12 | 0.63 | 0±0 | 0±0 | 8±7 | 5±3 | 65±9 | 23±1 | 24±1 | 25±2 |
| 8 | zipf1 | 16 | 0.75 | 0±0 | 0±0 | 3±3 | 7±5 | 58±11 | 32±7 | 33±8 | 32±7 |
| 8 | zipf1 | 24 | 0.96 | 0±0 | 6±2 | 30±4 | 31±6 | 6±2 | 28±0 | 44±3 | 40±1 |
| 8 | zipf1 | 32 | 1.00 | 0±0 | 4±2 | 54±3 | 18±5 | 4±1 | 20±4 | 47±10 | 50±8 |
| 8 | zipf1 | 64 | 1.00 | 0±0 | 9±2 | 90±2 | 1±1 | 0±0 | 0±0 | 12±10 | 27±8 |
| 8 | zipf2 | 8 | 0.33 | 0±0 | 0±0 | 9±2 | 11±5 | 45±10 | 35±16 | 39±17 | 48±18 |
| 8 | zipf2 | 12 | 0.42 | 0±0 | 0±0 | 6±4 | 4±1 | 68±9 | 23±6 | 24±7 | 27±6 |
| 8 | zipf2 | 16 | 0.68 | 0±0 | 1±1 | 25±16 | 13±2 | 41±20 | 21±4 | 30±10 | 30±2 |
| 8 | zipf2 | 24 | 0.92 | 0±0 | 4±3 | 36±13 | 25±16 | 20±7 | 14±8 | 22±10 | 19±11 |
| 8 | zipf2 | 32 | 0.95 | 0±0 | 4±2 | 50±6 | 23±1 | 7±5 | 16±5 | 34±9 | 39±12 |
| 8 | zipf2 | 64 | 1.00 | 0±0 | 8±1 | 90±0 | 1±1 | 0±0 | 1±1 | 34±27 | 32±6 |
| 8 | zipf2 | 128 | 1.00 | 0±0 | 7±1 | 93±1 | 0±0 | 0±0 | 0±0 | — | 0 |

(K=2/K=4 zipf rows: `results/tables.md` §C.)

"mixing/LB" = mixing neurons as a share of the load-bearing ones (dedicated +
shared + mixing); the last column is the same share under ZERO-ablation
(already_clean's protocol).

### 4.2 The width trend: with ≥4 tasks the squeeze makes mixing load-bearing rather than creating it

Two different quantities move differently with width:

- **How many neurons are individually load-bearing** collapses with width —
  K=8 (mean over the 9 models per width): 97% at d=8, 95% at d=12, 84% at d=16,
  63% at d=24, 43% at d=32, 1.4% at d=64, 0% at d=128 (argmax criterion). Wide
  nets are REDUNDANT (90% `redundant` at d=64, 92% at d=128): the already_clean
  "copies" pattern, now in a multi-task net.
- **What fraction of the load-bearing neurons are mixing** does not. Under the
  argmax criterion it is 22–51% at every K=8 width d=8–32 (all 15
  width×sparsity cells); under the graded ΔCE criterion (which still sees neurons whose ablation costs loss but flips no
  argmax) it is:

| K | d | δ | % neurons LB≥1 task | % neurons dedicated | % neurons shared | % neurons MIXING | mixing share of LB |
|---|---|---|---|---|---|---|---|
| 2 | 8 | 0.001 | 92±9 | 47±23 | 28±20 | 16±12 | 17±12 |
| 2 | 8 | 0.01 | 68±16 | 51±11 | 10±9 | 7±8 | 9±10 |
| 2 | 12 | 0.001 | 94±5 | 42±12 | 39±15 | 13±8 | 14±8 |
| 2 | 12 | 0.01 | 80±10 | 51±9 | 22±9 | 8±4 | 9±4 |
| 2 | 16 | 0.001 | 64±26 | 38±11 | 18±16 | 8±9 | 10±8 |
| 2 | 16 | 0.01 | 51±27 | 36±16 | 9±7 | 5±6 | 7±7 |
| 2 | 32 | 0.001 | 18±5 | 15±4 | 2±1 | 0±1 | 1±2 |
| 2 | 32 | 0.01 | 14±4 | 13±4 | 1±1 | 0±0 | 1±2 |
| 2 | 64 | 0.001 | 3±1 | 3±1 | 0±0 | 0±0 | 1±2 |
| 2 | 64 | 0.01 | 1±1 | 1±1 | 0±0 | 0±0 | 1±3 |
| 4 | 8 | 0.001 | 96±6 | 12±12 | 50±11 | 34±12 | 35±11 |
| 4 | 8 | 0.01 | 84±14 | 22±11 | 39±14 | 23±11 | 26±10 |
| 4 | 12 | 0.001 | 99±1 | 4±5 | 59±8 | 37±9 | 37±9 |
| 4 | 12 | 0.01 | 95±3 | 15±9 | 50±12 | 30±9 | 32±9 |
| 4 | 16 | 0.001 | 88±11 | 14±11 | 53±11 | 22±14 | 24±13 |
| 4 | 16 | 0.01 | 72±19 | 16±6 | 39±13 | 17±13 | 22±12 |
| 4 | 32 | 0.001 | 23±5 | 10±3 | 9±4 | 4±2 | 19±11 |
| 4 | 32 | 0.01 | 17±3 | 8±2 | 6±3 | 3±2 | 18±11 |
| 4 | 64 | 0.001 | 3±2 | 1±1 | 0±0 | 1±2 | 51±30 |
| 4 | 64 | 0.01 | 2±1 | 1±1 | 0±0 | 1±1 | 44±36 |
| 8 | 8 | 0.001 | 99±2 | 2±3 | 51±14 | 46±15 | 46±15 |
| 8 | 8 | 0.01 | 90±10 | 14±8 | 45±14 | 31±12 | 34±11 |
| 8 | 12 | 0.001 | 99±1 | 2±2 | 67±9 | 31±7 | 31±7 |
| 8 | 12 | 0.01 | 93±8 | 6±6 | 63±14 | 23±7 | 25±7 |
| 8 | 16 | 0.001 | 98±2 | 3±3 | 61±9 | 34±7 | 35±7 |
| 8 | 16 | 0.01 | 86±14 | 10±6 | 49±18 | 27±7 | 32±9 |
| 8 | 24 | 0.001 | 91±7 | 19±8 | 38±10 | 34±11 | 37±10 |
| 8 | 24 | 0.01 | 68±14 | 23±10 | 17±9 | 28±10 | 40±12 |
| 8 | 32 | 0.001 | 75±17 | 23±8 | 20±14 | 31±6 | 44±11 |
| 8 | 32 | 0.01 | 51±9 | 20±5 | 9±6 | 23±6 | 45±10 |
| 8 | 64 | 0.001 | 9±5 | 6±3 | 1±0 | 2±2 | 25±9 |
| 8 | 64 | 0.01 | 4±2 | 3±2 | 0±0 | 1±1 | 23±18 |
| 8 | 128 | 0.001 | 0±0 | 0±0 | 0±0 | 0±0 | 0±0 |
| 8 | 128 | 0.01 | 0±0 | 0±0 | 0±0 | 0±0 | 0±0 |

So, for K=8, the fraction of ALL neurons that are causally mixing rises under
the squeeze (uniform: 0% at d=64–128 → 15% at d=32 → 27–42% at d≤12) — but
because the squeeze removes the redundant copies, not because it creates new
mixed features: the polysemantic selectivity profile (§3, 40–56% `multi_poly`
from d=8 to d=128) and the ΔCE mixing share among neurons that matter (31–46% at
d=8–32) are roughly width-invariant. At d=64 the ΔCE share is 25% but rests on
the ~7% of neurons that matter at all, and at d=128 NO neuron is individually
load-bearing even at ΔCE ≥ 0.001 — single-neuron ablation simply cannot see the
wide nets' structure, which is the main limit of this design.

K=4 behaves like K=8 (ΔCE share 24–37% at d=8–16, 19% at d=32). **K=2 is the
exception that shows a genuine squeeze effect**: there the nets mostly PARTITION
(dedicated 42–62% of neurons at d≤12), and mixing appears only under pressure —
ΔCE mixing share 17% / 14% / 10% at d=8/12/16, ≤1% at d≥32. With few tasks,
pressure does push towards mixing; with many tasks the mixing is there at every
measurable width.

### 4.3 Robustness of the mixing share (pooled over sparsities and seeds)

| K | d | mean #LB (primary) / #neurons | tmean τ=.002 c=.5 | tmean τ=.01 c=.3 | **tmean τ=.01 c=.5 (PRIMARY)** | tmean τ=.01 c=.7 | tmean τ=.05 c=.5 | zero τ=.01 c=.5 | tmean τ=.01 k0-corr .5 | tmean τ=.01 rho≥.5 | tmean τ=.01 abs-corr .5 (sign-flip=same) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 8 | 48 / 64 | 21±9 | 7±7 | 9±10 | 13±13 | 3±5 | 23±12 | 10±13 | 17±14 | 9±10 |
| 2 | 12 | 64 / 96 | 10±5 | 3±2 | 6±3 | 10±5 | 4±3 | 9±5 | 6±3 | 15±5 | 6±3 |
| 2 | 16 | 53 / 128 | 7±7 | 2±2 | 3±4 | 9±5 | 1±1 | 5±6 | 2±3 | 15±5 | 3±4 |
| 2 | 32 | 30 / 256 | 1±2 | 0±0 | 0±0 | 3±3 | 0±0 | 1±1 | 1±2 | 4±3 | 0±0 |
| 2 | 64 | 5 / 512 | 1±3 | 0±0 | 0±0 | 0±0 | 0±0 | 1±2 | 0±0 | 0±0 | 0±0 |
| 4 | 8 | 55 / 64 | 42±6 | 19±6 | 30±9 | 39±10 | 13±9 | 42±5 | 33±16 | 54±19 | 29±10 |
| 4 | 12 | 90 / 96 | 34±9 | 18±8 | 29±9 | 41±12 | 27±11 | 37±9 | 36±15 | 57±13 | 29±10 |
| 4 | 16 | 81 / 128 | 23±12 | 9±5 | 20±11 | 40±9 | 19±8 | 23±13 | 22±12 | 45±8 | 19±11 |
| 4 | 32 | 33 / 256 | 19±11 | 8±6 | 15±11 | 29±17 | 11±12 | 14±8 | 19±16 | 39±13 | 12±11 |
| 4 | 64 | 5 / 512 | 44±30 | 22±34 | 27±33 | 36±33 | 17±17 | 45±27 | 12±16 | 29±21 | 12±16 |
| 8 | 8 | 62 / 64 | 49±12 | 34±11 | 44±13 | 55±11 | 22±7 | 47±13 | 37±17 | 72±15 | 39±15 |
| 8 | 12 | 91 / 96 | 31±5 | 17±3 | 25±5 | 39±6 | 14±8 | 27±5 | 29±10 | 55±4 | 22±7 |
| 8 | 16 | 108 / 128 | 33±5 | 17±4 | 33±8 | 48±10 | 29±15 | 31±5 | 24±10 | 55±10 | 32±9 |
| 8 | 24 | 121 / 192 | 36±12 | 14±5 | 36±11 | 51±13 | 28±13 | 33±12 | 17±6 | 54±10 | 35±11 |
| 8 | 32 | 110 / 256 | 40±11 | 14±7 | 40±11 | 50±9 | 20±9 | 42±11 | 15±8 | 51±9 | 40±11 |
| 8 | 64 | 7 / 512 | 23±14 | 3±5 | 18±21 | 19±22 | 0±0 | 27±10 | 2±5 | 18±21 | 18±21 |
| 8 | 128 | 0 / 1024 | 0±0 | — | — | — | — | 0 | — | — | — |

Reading: across all nine variants the K=8 mixing share at d=8–32 never drops
below 14% of load-bearing neurons (strictest: LB at τ=5% of tokens, or the
c=0.3 similarity threshold, or the prefix-free k=0 swap) and reaches 51–72%
under the loosest (rho, the pre-pilot definition). Zero-ablation (already_clean's
protocol) agrees with the primary within a few points. K=2 stays ≤ 23% under
every variant and ≤4% at d ≥ 32. The K=4/K=8 d=64 entries rest on ~5–7
load-bearing neurons per model and should not be read as a trend.

### 4.4 What is shared and what is mixed (K=8, all widths/sparsities/seeds)

Among neurons load-bearing for ≥2 tasks: {1: 1734, 2: 1101, 3: 316, 4: 111, 5: 33, 6: 8} (number of distinct functions →
number of neurons). Per task pair, how often a neuron load-bearing for both
computes ONE function for both vs DIFFERENT functions:

| pair | #neurons: same function | #neurons: different functions | %different |
|---|---|---|---|
| ADD-SMUL | 1279 | 857 | 40% |
| ADD-SUB | 1836 | 232 | 11% |
| SUB-SMUL | 1189 | 841 | 41% |
| DMUL-SMUL | 1115 | 899 | 45% |
| ADD-DMUL | 1434 | 339 | 19% |
| SUB-DMUL | 1407 | 316 | 18% |
| DMUL-PAR | 790 | 200 | 20% |
| PAR-SMUL | 513 | 367 | 42% |
| SUB-PAR | 680 | 192 | 22% |
| ADD-PAR | 639 | 206 | 24% |
| CMP-DMUL | 652 | 192 | 23% |
| CMP-SUB | 605 | 174 | 22% |
| CMP-SMUL | 431 | 347 | 45% |
| ADD-CMP | 573 | 192 | 25% |
| CMP-PAR | 437 | 150 | 26% |
| XOR-PAR | 332 | 65 | 16% |
| XOR-SMUL | 244 | 122 | 33% |
| XOR-DMUL | 291 | 64 | 18% |
| XOR-SUB | 282 | 72 | 20% |
| ADD-XOR | 260 | 70 | 21% |
| CMP-XOR | 189 | 58 | 23% |
| DMUL-AND | 202 | 16 | 7% |
| AND-SMUL | 136 | 58 | 30% |
| AND-PAR | 166 | 28 | 14% |
| SUB-AND | 145 | 28 | 16% |
| ADD-AND | 132 | 24 | 15% |
| XOR-AND | 142 | 11 | 7% |
| CMP-AND | 115 | 29 | 20% |

### 4.5 Two neurons, read off directly (K=8, d=12, uniform, seed 0; ADD EM 0.04, SUB 0.87, SMUL 0.10, the other five ≥ 0.97)

- **L1 u14 — MIXING, 5 tasks.** Task-mean ablation makes 35% of ADD, 40% of
  XOR, 45% of SUB, 42% of PAR and 8% of SMUL answer tokens newly wrong. Its
  tuning (k=2): under ADD it is a graded magnitude unit (E[act|a_k] rises
  0.65→1.21 with a_k and falls with b_k); under PAR it is an ODD/EVEN detector
  (≈0.33–0.41 for odd a_k, ≈−0.07 for even); under XOR it fires for a bit = 1
  (0.45 vs −0.10); under CMP it is silent (sd 0.01). Swap correlations among its
  LB tasks are −0.29…+0.26 except XOR→ADD 0.74 and XOR→PAR 0.68, so the
  conservative component count is 3 ({ADD, XOR, PAR} chained through XOR, {SUB},
  {SMUL}) even though ADD-vs-PAR alone correlate at −0.09/+0.05. One unit,
  several unrelated jobs, each individually necessary — superposition in the
  textbook sense, read off a trained net against ground truth.
- **L1 u38 — SHARED, 6 tasks, ONE function.** Load-bearing for ADD, CMP, SUB,
  DMUL, PAR, SMUL (14–50% of tokens) and computing the same thing for all of them:
  swap correlations 0.77–0.92 everywhere; in SUB its eta²(a−b) = 0.97. A single
  coarse "a_k − b_k" feature reused by six tasks — the multi-task form of the
  essay's COARSENING.

(`python inspect_neurons.py K8_d12_L2_uniform_s0 mixing 1 --top`,
`... shared 1 --top`, `python tuning_probe.py K8_d12_L2 0 1 14 2`.)

## 5. Sparsity — is there a threshold where mixing appears?

Three sparsity knobs were varied: the number of mutually exclusive tasks K
(uniform mix ⇒ each task's features are active with p = 1/K), the Zipf exponent
at fixed K (uniform / zipf1 / zipf2), and — within one zipf model — rare vs
frequent tasks.

**(a) Across K at matched width (uniform mix)** — the one knob that moves mixing:

| d | K | p per task | mean EM | final mono | final multi_poly | mixing/LB (primary) | mixing/LB (ΔCE≥.001) | % neurons LB (ΔCE≥.001) |
|---|---|---|---|---|---|---|---|---|
| 8 | 1 | 1 | 0.00 | 0±0 | (n/a) | (n/a: one task) | (n/a) | — |
| 8 | 2 | 0.500 | 0.50 | 8±3 | 6±7 | 5±6 | 18±14 | 93±9 |
| 8 | 4 | 0.250 | 0.50 | 10±8 | 27±19 | 25±8 | 27±12 | 94±8 |
| 8 | 8 | 0.125 | 0.37 | 5±4 | 49±14 | 42±6 | 42±8 | 100±0 |
| 12 | 1 | 1 | 0.00 | 32±29 | (n/a) | (n/a: one task) | (n/a) | — |
| 12 | 2 | 0.500 | 1.00 | 15±7 | 24±8 | 7±1 | 17±5 | 97±2 |
| 12 | 4 | 0.250 | 0.83 | 4±5 | 57±8 | 30±6 | 39±5 | 99±1 |
| 12 | 8 | 0.125 | 0.69 | 4±0 | 40±12 | 27±4 | 32±8 | 100±0 |
| 16 | 1 | 1 | 0.67 | 74±18 | (n/a) | (n/a: one task) | (n/a) | — |
| 16 | 2 | 0.500 | 1.00 | 15±9 | 10±9 | 2±4 | 6±4 | 59±21 |
| 16 | 4 | 0.250 | 1.00 | 8±1 | 26±14 | 19±5 | 20±6 | 81±10 |
| 16 | 8 | 0.125 | 0.90 | 4±2 | 43±8 | 37±5 | 36±3 | 99±1 |
| 24 | 1 | 1 | 0.67 | 78±17 | (n/a) | (n/a: one task) | (n/a) | — |
| 24 | 8 | 0.125 | 0.99 | 3±0 | 56±2 | 41±2 | 45±3 | 93±7 |
| 32 | 1 | 1 | 1.00 | 90±5 | (n/a) | (n/a: one task) | (n/a) | — |
| 32 | 2 | 0.500 | 1.00 | 19±7 | 1±0 | 0±0 | 0±0 | 19±3 |
| 32 | 4 | 0.250 | 1.00 | 11±2 | 18±3 | 20±12 | 28±13 | 19±2 |
| 32 | 8 | 0.125 | 1.00 | 3±1 | 48±6 | 39±10 | 42±5 | 69±19 |
| 64 | 1 | 1 | 1.00 | 81±14 | (n/a) | (n/a: one task) | (n/a) | — |
| 64 | 2 | 0.500 | 1.00 | 23±3 | 12±9 | 0±0 | 2±3 | 2±1 |
| 64 | 4 | 0.250 | 1.00 | 8±5 | 40±6 | 35±2 | 61±10 | 3±2 |
| 64 | 8 | 0.125 | 1.00 | 4±1 | 50±8 | 10±13 | 20±10 | 7±0 |
| 128 | 8 | 0.125 | 1.00 | 5±1 | 47±7 | — | 0 | 0±0 |

Mixing grows with K at every width where the nets are load-bearing: mixing share of load-bearing neurons (primary, uniform) d=8: K=2 5% → K=4 25% → K=8 42%; d=12: K=2 7% → K=4 30% → K=8 27%; d=16: K=2 2% → K=4 19% → K=8 37%; d=32: K=2 0% → K=4 20% → K=8 39%.
The big step is K=2 → K≥4 (K=8 ≥ K=4 at 3 of the 4 widths; at d=12 they are
30% vs 27%). At K=2 (p = 0.5 — not sparse in any toy-models sense) mixing is
small but nonzero (≤7% primary, ≤18% ΔCE, essentially only at d≤12), so there is no sharp
threshold; it is a dose-response with the number of exclusive tasks. Caveat: K also sets the number of
features and the number of task PAIRS a neuron can be shared across, so this axis
cannot separate "sparser" from "more features to pack".

**(b) Zipf at fixed K — no effect.** K=8 mixing share of LB neurons, uniform /
zipf1 / zipf2: d=8 42/51/39%, d=12 27/24/24%, d=16 37/33/30%, d=24 41/44/22%,
d=32 39/47/34% — no consistent ordering (seed sd ≈ 5–17 points).

**(c) Rare vs frequent tasks inside one model — no effect (if anything the
wrong sign).** Within-model Spearman ρ between a task's frequency p_t and the
mixing share of its load-bearing neurons, over all zipf models with K≥4:
all-task ρ mean +0.15 (16 neg / 31 pos of 50 models); solved-only ρ mean +0.13 (9 neg / 19 pos of 28). Superposition theory predicts ρ < 0 (rarer → more superposed). In the
pooled per-task bins (`results/tables.md` §E), rare tasks (p_t < 0.2) are
43–48% mixing vs 25–31% for p_t ≥ 0.2, but those bins mix K values (the
frequent bins are mostly K=2/4 models, which mix less — §5a), so the
within-model test is the clean one.

What frequency DOES govern is whether a task is learned at all: tasks with
p_t < 0.05 fail in 46/133 task-model cases (35%) vs 14/128 (11%) for
p_t ≥ 0.35 — the
toy-models "rare & unimportant features get dropped" branch, at the level of
whole tasks.

## 6. The partially-learned regime: are tasks dropped wholesale or squeezed into shared neurons?

Per (model, task) pair, K>1, all widths, tmean classes; "share" = fraction of
THAT task's load-bearing neurons that are dedicated / shared / mixing:

| status | n | mean #LB neurons | % with 0 LB neurons | dedicated share | shared share | MIXING share |
|---|---|---|---|---|---|---|
| solved | 557 | 18.8 | 19% | 19±32 | 40±29 | 41±31 |
| partial | 47 | 74.7 | 0% | 14±22 | 49±24 | 37±14 |
| failed | 130 | 57.5 | 0% | 8±19 | 56±18 | 36±17 |

- **Unsolved tasks are not dropped wholesale.** 0% of partial and failed tasks
  have zero load-bearing neurons; they have MORE (75 and 58 on average) than
  solved tasks (19) — they live in the narrow nets where every neuron matters.
  (19% of SOLVED tasks have none: the redundant wide nets.)
- **They are not partitioned off either.** Only 8% (failed) / 14% (partial) of
  their load-bearing neurons are dedicated to them; the rest are shared with or
  mixed into the solved tasks' neurons (shared 49–56%, mixing 36–37%). A failing
  task in a partially-capable multi-task net is a task whose computation is
  smeared across neurons that also serve other tasks — the opposite of the
  single-task cliff, where the failed nets were 100% `weak` (no structure).
- **Dedicated neurons, where they exist, belong to the hardest task.** E.g. K=8
  d=24 uniform seed 0: 39 dedicated neurons, 34 of them SMUL's (SMUL needs 94
  load-bearing neurons, ADD 45, the bit tasks ≤ 6).
- **More training at fixed width adds mixing, not partition.** The 3× budget run
  on K=8 d=12 (§2) solves ADD/SUB/DMUL; its mixing share of LB neurons goes from
  30/30/21% (seeds 0/1/2, 30k steps) to 35/33/44% (90k); dedicated stays at
  1–12 neurons of 96.
  The mixing in the partial regime is not an artifact of under-training.

## 7. Dictionaries vs probes in the superposed vs the clean regime

Final residual stream, k ∈ {1,2,4}, one binary factor per task (seed 0; uniform
and zipf2). HIDDEN factors are intermediates that are not the predicted token
(ADD carry, SUB borrow, DMUL product≥10, PAR local parity, SMUL carry>0);
OUT-ALIGNED factors equal (XOR, AND) or nearly equal (CMP a_k<b_k) the token
being predicted. Purity = share of the best hidden-factor atom's activation mass
that falls on its own task (1/K = task-agnostic).

| K | sparsity | d | seed | mean EM | HIDDEN: probe | HIDDEN: SAE protocol | HIDDEN: best SAE | HIDDEN: best raw resid dim | HIDDEN: best MLP neuron | HIDDEN gap probe-bestSAE | OUT-ALIGNED: probe | OUT-ALIGNED: best SAE | best-atom task purity (protocol, hidden) | recon R2 (protocol) | sum dims90 / d | mean abs cos of factor dirs (random) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | uniform | 12 | 0 | 0.00 | 0.774 | 0.622 | 0.633 | 0.604 | 0.681 | +0.141 | - | - | 1.000 | 0.776 | 0.33 | - (0.23) |
| 1 | uniform | 16 | 0 | 1.00 | 0.855 | 0.675 | 0.693 | 0.667 | 0.744 | +0.162 | - | - | 1.000 | 0.998 | 0.19 | - (0.20) |
| 1 | uniform | 32 | 0 | 1.00 | 0.924 | 0.746 | 0.746 | 0.722 | 0.965 | +0.178 | - | - | 1.000 | 0.993 | 0.28 | - (0.14) |
| 1 | uniform | 64 | 0 | 1.00 | 0.893 | 0.673 | 0.673 | 0.688 | 1.000 | +0.220 | - | - | 1.000 | 0.763 | 0.12 | - (0.10) |
| 2 | uniform | 8 | 0 | 0.49 | 0.804 | 0.710 | 0.711 | 0.680 | 0.763 | +0.093 | 1.000 | 0.996 | 0.766 | 0.999 | 0.38 | 0.39 (0.28) |
| 2 | zipf2 | 8 | 0 | 0.44 | 0.658 | 0.563 | 0.573 | 0.553 | 0.670 | +0.085 | 0.997 | 0.995 | 0.622 | 0.998 | 0.62 | 0.12 (0.28) |
| 2 | uniform | 12 | 0 | 1.00 | 0.725 | 0.589 | 0.602 | 0.554 | 0.675 | +0.123 | 1.000 | 0.998 | 0.440 | 0.997 | 0.42 | 0.58 (0.23) |
| 2 | zipf2 | 12 | 0 | 1.00 | 0.786 | 0.591 | 0.601 | 0.561 | 0.591 | +0.185 | 1.000 | 0.997 | 0.339 | 0.998 | 0.33 | 0.16 (0.23) |
| 2 | uniform | 32 | 0 | 1.00 | 0.967 | 0.706 | 0.716 | 0.679 | 0.870 | +0.251 | 1.000 | 1.000 | 0.638 | 0.998 | 0.25 | 0.1 (0.14) |
| 2 | zipf2 | 32 | 0 | 1.00 | 0.981 | 0.661 | 0.697 | 0.599 | 0.797 | +0.284 | 1.000 | 1.000 | 0.625 | 0.998 | 0.28 | 0.26 (0.14) |
| 2 | uniform | 64 | 0 | 1.00 | 1.000 | 0.659 | 0.686 | 0.604 | 0.868 | +0.314 | 1.000 | 1.000 | 0.527 | 0.998 | 0.14 | 0.27 (0.10) |
| 2 | zipf2 | 64 | 0 | 1.00 | 1.000 | 0.675 | 0.714 | 0.620 | 0.903 | +0.285 | 1.000 | 1.000 | 0.448 | 0.999 | 0.17 | 0.01 (0.10) |
| 4 | uniform | 12 | 0 | 0.75 | 0.853 | 0.663 | 0.675 | 0.614 | 0.790 | +0.178 | 1.000 | 1.000 | 0.278 | 0.997 | 0.83 | 0.24 (0.23) |
| 4 | zipf2 | 12 | 0 | 0.49 | 0.829 | 0.652 | 0.670 | 0.612 | 0.723 | +0.159 | 0.999 | 0.997 | 0.413 | 1.000 | 0.67 | 0.31 (0.23) |
| 4 | uniform | 16 | 0 | 1.00 | 0.870 | 0.611 | 0.638 | 0.594 | 0.792 | +0.232 | 1.000 | 1.000 | 0.205 | 0.997 | 0.69 | 0.32 (0.20) |
| 4 | zipf2 | 16 | 0 | 0.78 | 0.837 | 0.627 | 0.637 | 0.613 | 0.711 | +0.200 | 1.000 | 0.997 | 0.208 | 0.996 | 0.69 | 0.3 (0.20) |
| 4 | uniform | 32 | 0 | 1.00 | 0.972 | 0.672 | 0.686 | 0.643 | 0.825 | +0.286 | 1.000 | 1.000 | 0.160 | 0.997 | 0.38 | 0.35 (0.14) |
| 4 | zipf2 | 32 | 0 | 1.00 | 0.941 | 0.629 | 0.649 | 0.655 | 0.787 | +0.292 | 1.000 | 0.999 | 0.186 | 0.996 | 0.44 | 0.3 (0.14) |
| 4 | uniform | 64 | 0 | 1.00 | 0.996 | 0.682 | 0.696 | 0.589 | 0.762 | +0.300 | 1.000 | 0.999 | 0.262 | 0.997 | 0.39 | 0.22 (0.10) |
| 4 | zipf2 | 64 | 0 | 1.00 | 1.000 | 0.698 | 0.708 | 0.683 | 0.782 | +0.292 | 1.000 | 0.999 | 0.348 | 0.997 | 0.47 | 0.21 (0.10) |
| 8 | uniform | 16 | 0 | 0.89 | 0.892 | 0.740 | 0.743 | 0.719 | 0.796 | +0.148 | 1.000 | 0.999 | 0.289 | 0.998 | 2.00 | 0.26 (0.20) |
| 8 | zipf2 | 16 | 0 | 0.51 | 0.744 | 0.642 | 0.643 | 0.625 | 0.685 | +0.100 | 1.000 | 1.000 | 0.206 | 0.999 | 1.12 | 0.34 (0.20) |
| 8 | uniform | 24 | 0 | 1.00 | 0.989 | 0.772 | 0.793 | 0.728 | 0.906 | +0.196 | 1.000 | 0.996 | 0.125 | 0.994 | 2.38 | 0.28 (0.16) |
| 8 | zipf2 | 24 | 0 | 0.89 | 0.969 | 0.758 | 0.771 | 0.745 | 0.858 | +0.198 | 1.000 | 1.000 | 0.215 | 0.998 | 1.54 | 0.34 (0.16) |
| 8 | uniform | 32 | 0 | 1.00 | 0.981 | 0.750 | 0.764 | 0.742 | 0.924 | +0.216 | 1.000 | 0.999 | 0.128 | 0.994 | 1.81 | 0.36 (0.14) |
| 8 | zipf2 | 32 | 0 | 0.89 | 0.940 | 0.721 | 0.732 | 0.697 | 0.752 | +0.208 | 1.000 | 0.998 | 0.250 | 0.998 | 1.53 | 0.28 (0.14) |
| 8 | uniform | 64 | 0 | 1.00 | 0.999 | 0.801 | 0.810 | 0.720 | 0.937 | +0.189 | 1.000 | 1.000 | 0.128 | 0.996 | 0.95 | 0.41 (0.10) |
| 8 | zipf2 | 64 | 0 | 1.00 | 1.000 | 0.780 | 0.783 | 0.730 | 0.904 | +0.217 | 1.000 | 0.998 | 0.092 | 0.992 | 1.02 | 0.36 (0.10) |
| 8 | uniform | 128 | 0 | 1.00 | 1.000 | 0.773 | 0.778 | 0.715 | 0.921 | +0.222 | 1.000 | 0.999 | 0.200 | 0.997 | 0.47 | 0.45 (0.07) |
| 8 | zipf2 | 128 | 0 | 1.00 | 1.000 | 0.784 | 0.794 | 0.733 | 0.930 | +0.206 | 1.000 | 1.000 | 0.196 | 0.995 | 0.51 | 0.35 (0.07) |

1. **SAEs do NOT do better in the superposed regime.** For the hidden
   intermediates the best single atom (best of THREE SAE configs) reaches
   0.64–0.81 in the K=8 nets vs 0.63–0.75 in the clean K=1 nets; the
   probe−SAE gap is +0.10–+0.22 (K=8) vs +0.14–+0.22 (K=1). The SAE is as blind to
   carry/borrow/parity in the regime it was designed for as in the clean one —
   the already_clean and INTERP_SAE result extends to genuine superposition.
2. **The atoms that do work are the loud, output-aligned ones**: XOR/AND/CMP
   factors get atoms with AUC ≈ 1.00 at every width — exactly the "loud
   feature" pattern from the hand-built machine.
3. **The best atoms are not task-pure**: purity 0.09–0.29 in K=8 nets
   (task-agnostic = 0.125). The dictionary does not de-superpose the tasks; its
   best "carry" atom fires across tasks — it carves a shared operand-level basis,
   not the per-task factors.
4. **The residual stream IS in superposition** (in the geometric sense) in the
   narrow multi-task nets: the per-task 90%-variance subspaces sum to
   1.12–2.38 × d at K=8 d≤32 (vs 0.12–0.33 × d for K=1), and different tasks'
   factor directions are MORE aligned than random (mean |cos| 0.26–0.45 vs
   random 0.07–0.20). So the failure of the SAE is not for lack of
   superposition to find.
5. **Probes and single MLP neurons stay strong**: the linear probe reads the
   hidden factors at 0.98–1.00 for solved nets, and the best single MLP neuron
   (final layer) beats the best SAE atom in 29 of 30 rows (median margin +0.11).

## 8. Verdict on the already_clean scope caveat

**One sentence: with ≥4 mutually exclusive tasks, trained nets DO mix — 22–51%
of their individually load-bearing neurons are causally polysemantic at every
width where single neurons matter — but the mixing is set mainly by how many
exclusive tasks share the network, not manufactured by the width squeeze (2-task
nets partition and mix only a little, only when squeezed); the squeeze's main
effect is to strip the redundancy that hides the mixing, and coarsening (one
shared feature, many users) grows right alongside it.**

In detail, against the already_clean caveat ("a much harsher squeeze with a
partially-learned solution WOULD mix"):

1. **The caveat was right to worry — the single-task result does not
   generalise.** Same architecture, same census, same thresholds: ADD alone →
   74–90% monosemantic final-layer neurons at every working width (already_clean
   replicated); eight tasks → 1–9% monosemantic, 27–60% computing different
   functions for different tasks, and 22–51% of the individually load-bearing
   neurons causally MIXING (needed by ≥2 tasks, different function for each) at
   every width d=8–32 and every sparsity condition. A concrete specimen (§4.5:
   one neuron that is an a_k-magnitude unit for ADD, an odd/even detector for PAR
   and a bit detector for XOR, each role individually necessary) is exactly what
   "superposition" was coined for, now with ground truth and an intervention.
2. **But for K≥4 it is not "pressure → mixing".** The polysemantic-looking
   fraction is flat from d=8 to d=128 (K=8 multi_poly 40–56% uniform); under the
   graded ΔCE criterion the mixing share of load-bearing neurons stays 31–46%
   from d=8 to d=32 (25% at d=64 on the ~7% of neurons that matter; none matter
   individually at d=128). What width changes is REDUNDANCY: at d=64–128, 90–93%
   of K=8 neurons are individually non-load-bearing (`redundant`), exactly the
   already_clean "redundant copies" pattern; squeezing to d≤16 makes ~every
   neuron load-bearing, and the polysemantic structure that was there all along
   becomes causally visible. Only at K=2 does the squeeze itself add mixing
   (ΔCE share 10–17% at d≤16 vs ≤1% at d≥32), on top of a mostly partitioned
   net. So the essay's mechanism claim survives in a sharpened form — pressure
   is not what turns clean features into mixed ones when there are many tasks —
   while its empirical claim ("networks are clean") fails for this regime.
3. **Coarsening is ALSO real, side by side.** The largest causal class in the
   narrow multi-task nets is `shared` (one coarse function reused by several
   tasks: 38–69% of all neurons at K=8 d≤16; ADD–SUB pairs share one function 89%
   of the time). Per-task partition is rare (dedicated 2–11% of neurons at K=8
   d≤12), and appears mainly for the hardest task (SMUL) at mid widths.
4. **Partially-learned nets do not drop tasks wholesale.** Failed and partial
   tasks keep 58–75 load-bearing neurons each, ≥86% of them shared with / mixed
   into solved tasks (§6). More training at fixed width solves more tasks AND
   raises the mixing share (21–30% → 33–44%).
5. **Sparsity:** mixing rises with the number of mutually exclusive tasks
   (K=2 → K≥4; §5a) but shows no sharp threshold, no Zipf effect and no
   rare-vs-frequent effect within a model (§5b–c); frequency instead decides
   whether a task is learned at all. This is closer to the
   toy-models result for ANTI-CORRELATED features (mutually exclusive features
   superpose at no interference cost) than to the sparsity-threshold phase
   diagram for independent features.
6. **SAEs do no better in the superposed regime** (§7): hidden-factor atoms stay
   0.10–0.30 AUC below a linear probe at K=4/8 vs 0.14–0.22 at K=1, the atoms
   that work are output-aligned, and the best atoms are task-agnostic. The dictionary
   failure documented on the hand-built machine and the clean trained adder holds
   in the one regime SAEs were designed for.

Bottom line for the arc: "networks are already clean" is a property of the
single-dense-task (and, mostly, 2-task) regime; under task-level superposition
the per-neuron census (already_clean's own definitions) reads ~3% monosemantic, and the causal census
shows that most of what looks polysemantic is either a shared coarse feature or
genuine causal mixing — not redundancy. The tool that keeps working is the same
as in every other experiment in the arc: interventions (task-mean ablation + the
task-swap test) — not dictionaries.

## 9. Caveats (scope, stated plainly)

- **Tiny, synthetic, algorithmic.** 2-layer, ≤404k-parameter transformers, 8
  hand-picked digit tasks, 6-digit operands. "Feature" is exactly enumerable here;
  that is the point, and also the limit. Nothing here measures LLM-scale circuits.
- **What "mixing" means here.** Causal mixing = LB (≥1% of a task's answer tokens
  flip under task-mean ablation) for ≥2 tasks AND ≥2 distinct functions under the
  task-swap correlation test (threshold 0.5). Thresholds were fixed before the
  grid; sensitivity to every one of them is tabulated (§4.3) and the qualitative
  result survives all of them, but the absolute percentages move by ±15 points.
- **Analogous features count as different functions.** A neuron that computes
  "carry" under ADD and "borrow" under SUB is "mixing" if its activations on the
  same inputs decorrelate under the swap — arguably one abstract feature
  ("propagate"). ADD–SUB is in fact the LEAST mixed pair (§4.4), so this does not
  drive the result, but it bounds what "different function" means.
- **The task-swap test** puts task-t1 operands and answer prefix under task t2's
  token. Off-distribution directions (decimal digits under a bit-task token) are
  excluded; the answer prefix is still task-t1's. The prefix-free k=0-only
  variant gives lower mixing shares at d ≥ 24 (15–17% vs 36–40%) — the strictest
  reading.
- **Single-neuron ablation is blind under redundancy.** At d=64 (K=8) ≤ 1.5% of
  neurons are individually load-bearing, so causal classes there rest on ~7
  neurons/model (§4.2); the graded ΔCE criterion helps but group ablations were
  not run.
- **Fixed step budget.** 30k steps × 256 for every cell; the partial regime is
  "partial at this budget". A 3× longer run on the K=8 d=12 partial cell is
  reported in §6 to bound this.
- **Seeds.** 3 per cell (2 at K=8 d=128); several partial cells are bimodal across
  seeds (a task solved in one seed, failed in another), so per-cell means hide
  seed-level all-or-nothing behaviour — reported where it matters.
- **SAE subset.** Seed 0, uniform + zipf2, a subset of widths; three SAE configs,
  not a full hyper-parameter sweep. TF32 was used for SAE and model TRAINING
  only; all evaluation/analysis in fp32.

## 10. Reproduce

All commands from `analysis/superposition_pressure/`, GPU 1, `PYTHONHASHSEED=0`
(every RNG is explicitly seeded: init seed = 1000·seed + d, data stream seed per
group, eval/census/SAE sets with fixed generator seeds).

```
CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 python sanity.py --time      # task answers vs python reference, factor identities
CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 python run_grid.py --workers 3   # whole grid -> ckpts/*.pt, results/train_*.json
#   (one group by hand:  python train_grid.py --K 8 --d 16 --sparsities uniform,zipf1,zipf2 --seeds 0,1,2 --steps 30000)
CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 python run_census_queue.py   # -> results/census_*.json, results/neurons/*.json.gz
#   (one group:  python census.py --group K8_d16_L2)
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 python run_sae_queue.py     # CPU; -> results/sae_*.json
python compact_neurons.py                                             # shrink per-neuron files for the repo
python aggregate.py                                                   # -> results/tables.md, results/summary.json
python inspect_neurons.py K8_d12_L2_uniform_s0 mixing 3 --top         # eyeball neurons
CUDA_VISIBLE_DEVICES=1 python tuning_probe.py K8_d12_L2 0 1 14 2      # tuning curves + swaps for one neuron
```

Checkpoints (all 169 models, fp32 state, 25 MB, one `.pt` per group) are in
`ckpts/` but are NOT committed (the repo's `.gitignore` excludes `*.pt`, as for
already_clean); they are mirrored in `/dev/shm/wave3_superpos/ckpts/` and are
regenerable with `run_grid.py` (fixed seeds; TF32 training means exact float
replay is GPU-dependent). Per-neuron
records in `results/neurons/` are compacted (full-fidelity copies incl. the
per-neuron sensitivity dict were in `/dev/shm/wave3_superpos/neurons_full/`;
regenerate with `census.py`). Wall time: 24 training groups = 6.2
GPU-process-hours (16 min/group mean), 3 concurrent on GPU 1, 11:50–14:03 (a
first launch at 11:45 was aborted after 5 min to switch training to TF32);
census (GPU) and SAE/probe runs (CPU) overlapped and finished at 14:06; the GPU
was shared with other agents throughout. Mid-run engineering changes, none
affecting results: `census.py`'s per-task averaging was moved on-GPU (fp64) for
speed after the d=128 census OOM'd/crawled — re-checked on K8_d8 seed 0 against
the earlier code: max |Δ| 8e-8 in every rate, 0 load-bearing-set changes; the
SAE queue's model index for the 4-model d=128 group was fixed by hand
(`sae_probe.py --group K8_d128_L2 --models 2`).
