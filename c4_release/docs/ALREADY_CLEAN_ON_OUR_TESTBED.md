# ALREADY_CLEAN_ON_OUR_TESTBED — testing Goodfire/Cammarata's "Neural Networks Are Already Clean" on the one testbed where truth is known

Branch `task-clean` @ 68d3efb1 + this commit. Code: `analysis/already_clean/`
(`common.py`, `train_widths.py`, `retry_narrow.py`, `census.py`, `sae_width.py`),
checkpoints + raw JSON in `analysis/already_clean/ckpts/` and
`analysis/already_clean/census_*.json` / `sae_*.json`. Analysis/training only;
no canonical model path touched; goldens untouched. `PYTHONHASHSEED=0`, cuda:0.

## 0. The essay's claims, operationalized

Goodfire & Cammarata ("Neural Networks Are Already Clean") argue: (1) apparent
polysemanticity was largely an artifact of bad tools and old architectures,
not a real property of networks; (2) pressure (capacity squeeze) does not
produce superposition — networks keep clean features; (3) ordinary per-neuron
investigation scales (their ~90% "one main job" estimate for InceptionV1);
(4) dictionaries/SAEs are not the magic fix.

Our testbed is the one place these claims are checkable against KNOWN truth:
the trained addition transformer (`docs/TRANSFER_TO_TRAINED.md`, 2L d=128,
100% on 5k held-out) whose algorithm intermediates (operand digits a_k, b_k,
carry-in c_k, digit-sum s_k=a_k+b_k, per-position) are exact by construction
for every sample. Everything below is from real runs; every number is
reproducible with the scripts above.

**SCOPE, stated plainly:** this is a tiny regime — a 2-3 layer, ≤405k-param
model on a synthetic task with ~4 ground-truth factors. Nothing here refutes
or confirms anything about InceptionV1 or LLM-scale circuits; it is the
clean-signal limit of the question, the same role the hand-built machine
played in `docs/INTERP_SAE.md`.

## 1. Experiment 1 — the pressure frontier (width squeeze)

The essay's InceptionV1 3b→10-unit squeeze analog: the SAME adder
architecture (2 layers, 4 heads, FFN 4x, same data/optimizer/protocol as the
100%-accurate d=128 baseline), at d_model ∈ {128, 64, 32, 16, 8}, plus 3-layer
variants at d ∈ {64, 32}.

| config | params | held-out-5000 exact-match | budget |
|---|---|---|---|
| d=128, L2 | 404,096 | **1.0000** | 480s (converged in 2.4k steps) |
| d=64, L2 | 103,744 | **1.0000** | 480s |
| d=32, L2 | 27,296 | **0.9982** | 480s |
| d=16, L2 | 7,504 | **0.0000** | 480s, +1500s retry (lr 1e-3, cosine, 210k steps) — loss plateaus ~1.47 |
| d=8, L2 | 2,216 | **0.0000** | 480s, +1500s retry (229k steps) — loss plateaus ~1.47 |
| d=64, L3 | 153,728 | **0.9988** | 480s |
| d=32, L3 | 40,000 | **0.9978** | 480s |
| d=16, L3 | 10,784 | **0.0000** | 900s (depth does NOT rescue d=16) |
| d=8, L3 | 3,088 | **0.0000** | 900s |

The frontier is sharp and honest: **100% survives a 4x squeeze (128→32); the
failure at d=16 is abrupt, not gradual** (0.9982 → 0.0 with no intermediate
partial-accuracy band; the d=16/8 models get only the trivially-predictable
high positions right, base per-digit acc = 1.0 only at k≥6 where the digits
are deterministic zeros). This is an optimization/expressivity cliff, not a
graceful degradation — so the "pressure" regime available for study here is
128→32 at matched accuracy, plus the failed widths as a contrast.

## 2. Experiment 2 — the per-neuron legibility census

For every MLP neuron (post-GELU, 4d per layer) at each width, on 20k FRESH
eval samples (chance eta² measured by label-shuffle: ≤0.0009):

- **Selectivity**: eta² (variance explained) of the neuron's activation by
  each ground-truth factor at each answer position k (mean over k=0..10):
  a_k (10-level), b_k (10-level), s_k (19-level), carry c_k (2-level).
- **Causal fingerprint**: zero the neuron at all answer-region positions
  (teacher-forced), per-digit newly-wrong rate (4k samples).
- **Verdict**: `mono` = one factor explains ≥30% of variance with ≥15-point
  margin over the runner-up; `mixed` = dominant ≥30% but small margin;
  `inert` = nothing ≥10% and no causal effect; `weak` = the rest.
- **Attention heads**: greedy re-decode with the head's residual write zeroed
  (per-digit causal effect) + best-k carry AUC of a linear probe on the
  head's OWN output vector (manual QKV replay verified equal to
  `nn.MultiheadAttention` to 5e-5).

### The pressure table (2-layer widths)

| width | final-layer %mono | final-layer %mixed | L0 %inert+weak | mono median margin | dominant factor |
|---|---|---|---|---|---|
| d=128 | 35% | 28% | 97% (53% inert) | 0.23 | s (digit-sum) |
| d=64 | 54% | 27% | 100% (36% inert) | 0.24 | s / b |
| d=32 | **99%** | 1% | 89% | **0.41** | s |
| d=16 (0% acc) | 0% | 0% | 100% weak | — | — |
| d=8 (0% acc) | 0% | 0% | 100% weak | — | — |

(3-layer models repeat the pattern: d64_L3 final layer 99% mono, d32_L3
final layer 98% mono; middle layers carry the mixed load: 52% mixed at
d32_L3 L1.)

### Findings

1. **No mixing under pressure — the opposite.** As width shrinks 128→32 at
   matched accuracy, the final compute layer goes from 35% mono (median
   margin 0.23) to **99% mono (median margin 0.41)**. Squeezing REMOVES
   redundancy and makes neurons MORE single-job, not polysemantic. In the
   essay's terms: pressure produced **coarser-but-cleaner features** — this
   is the essay's claim, confirmed in our regime. (In the classic
   superposition story, narrowing should force features to share neurons and
   raise `mixed`.)

2. **Redundancy, not polysemanticity, is what wide models have.** At d=128,
   the s-coded final-layer neurons are ~zero causal effect individually
   (ablation changes nothing — e.g. L1-u254: eta_s=0.59, causal_total=0.0000)
   because duplicates cover each other. At d=32 the SAME kind of neuron is
   individually load-bearing (L1-u72: eta_s=0.84, margin 0.41, causal_total
   1.06 — ablating it breaks 100% of digit-1 predictions). A census that
   looks only at activation statistics calls the wide model "messier"; the
   causal fingerprint shows it is the SAME clean feature, replicated. This
   is a concrete, ground-truthed instance of "apparent messiness was the
   tooling" (here: the statistic), from the essay's playbook.

3. **But the honest headline is far from "~90% one-main-job" overall.**
   Whole-network mono fractions at matched accuracy: d=128 17.8%,
   d=64 27.3%, d=32 50.8% (2L). The compute layer is clean; layer 0 is
   mostly `inert`/`weak` (53% of d=128 L0 neurons are causally dead with no
   factor selectivity). Even granting the essay's per-neuron optimism, our
   census says: the ONE layer that computes the algorithm is ~99% legible
   under pressure; the rest is padding. In this regime the essay's
   "~90%" holds for the load-bearing layer, not the network.

4. **Failed widths are maximally illegible**: d=16/8 (0% accuracy) have
   literally 0/128 and 0/64 neurons with any factor ≥30% eta² — 100%
   `weak`. Where the algorithm is absent, per-neuron investigation finds
   nothing (consistent with the Pythia-14M 0%-behavior contrast in
   TRANSFER_TO_TRAINED.md).

5. **Heads**: every head at every width has a large causal effect
   (ablation breaks 0.4-10 of 11 digit positions), and several heads are
   individually carry-monosemantic (linear AUC on the head's own output:
   d=128 L1H2 = 1.00, L1H0 = 0.98; d=64_L3 L1H0 = 0.99) — matching the
   prior finding that carry is head-readable even without a single dedicated
   "carry head" (roles shared across heads). Head legibility does NOT
   degrade with width: best head carry-AUC 1.00→0.98→0.89 (128→64→32).

## 3. Experiment 3 — the dictionary cross-check per width

Same protocol as `docs/INTERP_SAE.md`: ReLU SAE (unit-norm decoder cols,
L1, K=8d), trained on 60k final/mid residual-stream activations at answer
positions; best single-atom carry AUC on 10k held-out, vs a plain linear
probe and vs the best raw neuron on the SAME activations.

| width | layer | best SAE atom AUC | linear probe AUC | best raw neuron AUC |
|---|---|---|---|---|
| d=128 | L1 resid | 0.711 | **1.000** | 0.692 |
| d=64 | L1 resid | 0.698 | **1.000** | 0.724 |
| d=32 | L1 resid | 0.680 | **0.927** | 0.689 |
| d=64 L3 | L2 resid | 0.615 | **0.999** | 0.622 |
| d=32 L3 | L2 resid | 0.666 | **0.993** | 0.702 |
| (d=16, 0% acc) | L1 resid | 0.791 | 0.841 | 0.794 |

**Result: the dictionary stays blind at every width** (best atom ≤0.85,
uniformly below the linear probe, roughly at the raw-neuron level) — even at
d=32 where the model is 99% neuron-monosemantic and a linear readout is
~perfect, and even though recon R² is 0.996. This extends our hand-built
result to TRAINED networks: it is not the training noise or the hand-wiring
that defeats the dictionary; the modest-size SAE does not isolate the carry
bit anywhere on this testbed. The strongest form of the essay's tooling
claim (a perfectly clean machine, dictionaries still fail) gets its second,
independent confirmation on a naturally trained subject.

## 4. Synthesis — the honest comparison

**Where our results SUPPORT the essay:**
- *Pressure does not cause mixing.* The cleanest possible version of their
  InceptionV1 squeeze: narrowing made features coarser AND cleaner (99%
  mono at d=32, margins +0.18 over d=128). Zero evidence of superposition
  emerging under pressure at matched accuracy.
- *Apparent messiness was the tooling/statistic.* Wide-model "mixed"
  neurons are redundant copies of one clean feature, exposed as such by the
  causal fingerprint — and SAEs failed to isolate the carry at every width
  while a linear probe and single neurons succeeded, on both our
  hand-built machine (INTERP_SAE.md) and now a trained one.
- *Ordinary per-neuron investigation works* — for the layer that computes.
  Every algorithm factor is readable off individual units (neurons: s;
  heads: carry up to AUC 1.00) without any dictionary.

**Where our results CUT AGAINST (or bound) the essay:**
- *The ~90% one-main-job number does not transfer* to even this friendly
  trained network as a whole-network statistic (17.8%-50.8% mono). It holds
  only after you know which layer to look at — and "which layer computes"
  is exactly what the per-neuron census itself reveals (clean layer =
  load-bearing layer), so the method does recover the answer, but the
  headline fraction depends entirely on the denominator you choose.
- The task has an abrupt capacity cliff (d=32→16), so our pressure range is
  4x, not 480x like InceptionV1 3b→10; we cannot rule out that a much
  harsher squeeze with a partially-learned solution WOULD mix.

**Where they're orthogonal (and strongest):** the hand-built machine
(INTERP_SAE.md) is trivially clean BY CONSTRUCTION and dictionaries STILL
found no monosemanticity under standard protocols — no training process,
no pressure, no architecture confound at all. Combined with the per-width
SAE blindness above on trained nets, the tooling claim survives every test
we can construct; the "already clean" claim survives every pressure test we
can construct; and the two compose: the networks are clean where they
compute, and the standard dictionary toolkit is the wrong instrument at
every width.

**Scope caveat (repeat):** 2-3 layers, ≤405k params, one synthetic
algorithm, ~4 factors. A regime where "feature" is exactly enumerable. The
right reading is directional evidence with ground truth, not a measurement
of real-world networks.

> **Follow-up (2026-10-16): the single-task caveat was tested in
> `SUPERPOSITION_PRESSURE.md`** (169 models, K = 1/2/4/8 exclusive tasks ×
> width 8–128 × Zipf sparsity, same census). K=1 replicates this doc (74–90%
> mono). With **K ≥ 4 tasks the nets genuinely mix**: 22–51% of
> individually load-bearing neurons are needed by ≥2 tasks for *different*
> functions (task-swap test), and mono-% drops to 1–9%. Pressure does not
> create the mixing; it strips the redundancy that hides it. So "coarsening,
> not mixing" holds for one task (and mostly for K=2), not in general.

## 5. Reproduce

```
cd analysis/already_clean
PYTHONHASHSEED=0 python train_widths.py     # frontier (480s/config) -> ckpts/, frontier.json
PYTHONHASHSEED=0 python retry_narrow.py     # d=16/8 long retry (1500s each)
PYTHONHASHSEED=0 python census.py           # per-neuron census -> census_*.json
PYTHONHASHSEED=0 python sae_width.py        # SAE/probe cross-check -> sae_*.json
```
