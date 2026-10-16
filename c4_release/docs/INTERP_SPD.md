# INTERP_SPD — parameter-space decomposition (SPD) scored against the hand-built min-flop

Branch `task-spd` (wave 3 of the interpretability-on-ground-truth arc). Code and
results: `analysis/interp_spd/`. This is analysis only. No model-build path, no
substrate module and no golden is touched. Everything runs in fp64 on CPU at
≤12 threads, with scratch in `/dev/shm/wave3_spd/`.

**Question.** Stochastic Parameter Decomposition (SPD; Bushnaq et al. 2025, the
successor to APD by Braun et al. 2025) splits each weight matrix into rank-1
subcomponents, each with a learned causal-importance function. Its importance
comes from ablation, not activation magnitude. So unlike the arc's activation
dictionaries, it *should* be able to see quiet but load-bearing machinery. Does
it, on a machine where we know every unit's causal role?

---

## TL;DR (numbers; scope in brackets)

| # | question | answer |
|---|---|---|
| Q1 | components ↔ designed units | **No per-unit components.** A designed unit's own row/col slice reaches best \|cos\| ≥ 0.9 for only **1.7–3.4 % of 56 slices** [std sweep, 12 runs], and 0 % with raw norm. The structure SPD *does* show (W_gate 6/6 and W_down 4/4 designed minimal-rank groups at cos ≥ 0.95 in its own coordinates, 3/3 seeds; 0/6 and 0/4 from random init) is **already present in the blind SVD initialisation (6/6, 4/4) and is not discovered by training**. From random init the INTERP_SAE series alignment is **0.00** (W_up/W_gate) versus 0.64 with SVD init. |
| Q2 | the tiny-unit headline | **Magnitude wins.** The two live tiny units (the byte-0 add/sub contributions, max 1.19e-7, whose ablation flips 99.8 % / 99.9 % of ADD / SUB outputs) have their own weight represented (on-support rel. error < 0.5) in **0 of 42 runs**. Median rel. error is **1.6e4 / 2.1e4** and the best of 42 runs is 94 / 181. A byte-aware loss does not rescue them (6.8e5 / 6.2e5). The 14 "tiny" units that are dead by construction get no clean zero: SPD folds their W_up/W_gate rows into their live twin's component (marked important in 64–86 % of runs). |
| Q3 | importance on inert machinery | **Over-inclusive and op-blind.** Slice precision against the zero-patch ACDC union circuit is **0.64 ± 0.02** and recall **0.75 ± 0.04** [std, 12 runs]. Every false positive is a −SCALE neg-half slice: ≥ half of the 21 neg slices are marked important in **12/12** std runs. Per-op precision is **0.11–0.20**, against ACDC's 1.000. **READ head:** standard MSE-SPD gives W_q/W_k g ≈ 1e-7 in **24/24** runs, although they are the only individually load-bearing matrices, and gives W_v/W_o importance in 15/24. The circuit it implies is byte-exact on only **0.16–0.27** of buffers. A bit-margin loss returns ACDC's ∅ in 24/24. |
| Q4 | byte-exact or only MSE-close? | **Only MSE-close, and often not even that.** As trained with all components, the byte-exact fraction is ADD ≤ 0.0005, MUL ≤ 0.0015 and SUB ≤ 0.026 in **42/42** runs (AND4 1.00 in std runs). With g > 0.5 masks, ADD/SUB/MUL stay ≤ 0.028 in **42/42** runs. The g > 0.5 circuit's relative MSE ranges from 1e-3 to 1e18 (only 6/12 std runs < 1e-2), because exactly-dead SCALE = 1e6 units **revive** to RMS 1e9–5e11 (3/3 seeds). |
| Q5 | protocol fragility | **Stable negatives, fragile positives.** The tiny-unit absorption, the ADD/SUB/MUL byte-exact failures and the neg-half false positives hold in every arm (norm, p, C, seed, loss, init, b_i). Alignment, W_down sparsity, slice recall and MSE-closeness all flip with norm or init. The READ-head verdict flips with the **loss** (MSE: V/O important in 15/24 runs; hinge: ∅ in 24/24) and, under MSE, with the **seed**. |

**What we also found while setting up.** These are three corrections to earlier
arc claims, each with a repro (§2). The SAE substrate's readout never reads the
MLP. 14 of the "16 tiny load-bearing units" are identically zero, and their
probe R² = 1.0 is a 0/0 artifact. Wave-1's "zeroing all of W_k leaves reads
byte-exact" holds only for its single, perfectly bit-balanced test buffer.

---

## 1. Substrates

**S1, the bus machine.** We take the genuine designed SwiGLU MLP of the composed
min-flop layer machine (`analysis/interp_sae/minflop_machine.py`, the INTERP_SAE
testbed) **unmodified**: W_up 25×64, W_gate 25×64, W_down 64×25, plus fixed
biases. It contains the §591 add/sub byte columns, the §593 mul pos/neg pairs,
the §574 zd triple and the §593 per-bit products.

The module's own `readout()` ignores the MLP (§2a). So `substrate.py` decodes
every MLP-dependent op from the unit's designed **output-bus dim of x1**:

* ADD = round(2³²·x1[52]) mod 2³²
* SUB = round(2³²·x1[53]) + 1
* MUL = round(2³²·x1[54])
* AND4 = round(x1[59]), the low nibble of a&b
* EQ = x1[57] > 0.5

This is the same "R1" readout as merged `task-transcoder` (f2f27d1b) for these
five ops. Its OR4/XOR4 reuse dim 59, and its DIV/MOD/LT/SHL/SHR never touch the
MLP. The readout is **byte-exact (1.000) on a 10,240-token held-out battery**:
2,048 per op, mixing uniform 32-bit, small bytes, 10–50 % equal pairs,
near-equal pairs and boundary values.

**No SPD number in this doc is computed against `out`.** Every
reconstruction and byte-exactness number uses this x1 bus.

S1 comes in two variants:

* **S1-full**: all 25 units.
* **S1-noZD**: the 22 units without the zd triple. The three zd units feed only
  EQ, through dim 57.

noZD is the main sweep substrate because full S1 is not SPD-trainable (§7, row
"all std p=1 C=25").

**Gold.** Gold is zero-patch ACDC over the 64 (noZD: 56) nonzero designed
slices: each unit's W_up row, nonzero W_gate row and W_down column. It runs to
a fixpoint in ≤ 2 sweeps, with behaviour = byte-exact on that op's battery:

* Full-machine union circuit: 41 slices (ADD 8, SUB 8, MUL 9, AND4 12, EQ 4).
* noZD union circuit: 37 slices.
* **Inert slices** are the 21 neg-half slices (the 7 −SCALE units ×
  up/gate/down) plus zd3's up row and down column. zd3 is inert because the EQ
  threshold tolerates its removal: zd = σ(10)/(2σ(10)−1) ≈ 1.00005 at a = b.
* The single-slice knockout census equals the ACDC circuit exactly.

**S2, the READ head.** This is wave-1's verbatim `build_read_head` (RoPE
position match + bos sink; W_q/W_k/W_v/W_o 40×40 with 80 designed nonzeros),
promoted to fp64. We train on 256 random 16-byte buffers and score on 256
held-out buffers. Behaviour = every bit of every byte decodes ≥ 0.5 from
out = x + attn_out.

## 2. Corrections to the arc found during setup (repro'd; independent of SPD)

**(a) The SAE substrate's `out` is blind to its MLP.**
`MinFlopLayerMachine.readout()` recomputes every result from the integer
operands and reads x1 only at dim 48 (sinkval, from the attention head).

* Zeroing all of h gives max \|Δout\| = **0.0 over 20,000 tokens**
  (`substrate.check_mlp_inert`).
* So in INTERP_SAE, "load-bearing" meant "writes the residual", not "changes
  the output".
* Also found independently by `task-transcoder`, whose erratum f2f27d1b is on
  minflop-canonical.

**(b) "16 tiny load-bearing units" = 14 dead constants + 2 live units.**
On the INTERP_SAE eval split:

* **14** have max \|series\| = **0.0 exactly**. These are `mul_{ll,lh,hl}_neg`,
  `bitp{0..3}_neg` and their seven `contrib_*_neg` series, because
  silu(−1e6·x) underflows to exactly 0 for integer x ≥ 1.
* Their R² = 1.000 in all 6 probe configs of `interp_sae/results/probe.json`
  is degenerate. With an all-zero target the ridge predicts 0, so ss_res = 0
  against ss_tot clamped to 1e-30.
* The **2 live** tiny units, `contrib_add_b0` and `contrib_sub_b0` (max
  1.187e-7), have probe R² **between −1.10 and 0.044** across all 6 configs.
  They are *not* probeable.
* Zeroing either one's W_down column drops ADD / SUB byte-exactness to
  **0.24 % / 0.15 %** on our battery. They are genuinely load-bearing once a
  reader reads the bus.
* The INTERP_SAE prose list ("8 sink lanes, sinkval = 1/b") does not match the
  computed set: the sink lanes have max 0.94–1.00.

**(c) Wave-1's flagship "zeroing ALL of W_k leaves reads byte-exact" is
battery-conditional.**

* It was tested on one structured 64-byte buffer whose bit lanes 1–7 hold
  exactly 32/64 ones. Uniform attention then injects 32/65 = 0.492 < 0.5, and
  bit 0 is all ones.
* On random buffers, zeroing W_k (or W_q) is byte-exact on **3/200 = 1.5 %**
  of 16-byte buffers and **0/200** of 64-byte buffers.
* On our 256-buffer eval set, zeroing:
  * W_q → 0.39 %
  * W_k → 0.39 %
  * W_v → 100 %
  * W_o → 100 %
  * all four → 100 %
* The **minimal** zero-patch circuit is still ∅. ACDC zeroes V or O first and
  then Q/K are inert, in both sweep orders. But W_q and W_k are **individually
  load-bearing**. This is the "uniform softmax injects mean bits" effect the
  optimizer agent suspected and declined to bake; now it is measured.

## 3. SPD as implemented (`spd.py`) and the deviations the substrate forced

**Recipe, per the paper:**

* C rank-1 subcomponents per matrix, W ≈ Σ_c u_c v_cᵀ.
* Per-component scalar causal-importance MLP (1→16 GELU→1) on the inner
  activation v_c·x, followed by a leaky hard sigmoid: lower-leaky for the
  masks, upper-leaky for the importance loss.
* Masks m = g + (1−g)·r, with r ~ U(0,1).
* Loss = b_f·faithfulness (MSE of W − ΣUV over all params) + stochastic recon
  (all layers masked) + layerwise stochastic recon + b_i·Σ_c g_c^p.
* Biases are fixed (not decomposed).

The *function* is computed in original coordinates. The decomposition lives in
rescaled coordinates W = diag(s_out)·W~·diag(1/s_in), and diagonal rescaling
preserves rank-1-ness.

**Each deviation below was forced by a measured failure. The deviations are
part of the result.**

| deviation | why (measured) |
|---|---|
| faithfulness warm-up (faith-only, 3k steps) before SPD | without it faithfulness sticks at 0.021 and stochastic recon at ~1e20 (noZD) / ~1e47 (full). Garbage entries that cancel in the sum are un-cancelled by random masks and re-ignite dead SCALE units. |
| recon = log1p(per-sample normalised MSE) ("lmse") | with plain MSE, from-random-init runs without warm-up diverge (recon 1e20+). With warm-up and SVD init, plain MSE ends at recon 2.8 (vs 7e-4 for lmse) with ~2.8× more important components (45 vs 16). Plain MSE is kept as an arm. |
| b_f = 1e3, Adam eps = 1e-30 | b_f = 1 lets faithfulness drift to 1e-3–1e-2. Adam's default eps = 1e-8 floors fp64 precision at ~1e-9. |
| blind SVD init (uses only W) by default | random init is an arm. SVD init turns out to *carry* most of the alignment (§4). |
| "std" = per-input-dim RMS × per-row max | output-RMS normalisation puts 1e13 entries into W~: the zd contributions are ~4e12 each and cancel to 0/1. "raw" = one scalar per matrix (the standard magnitude-weighted objective). |
| post-hoc **fp64 polish** (faith-only, importance frozen, 6k steps) | separates "SPD's training residual" from "component structure". Both pre- and post-polish numbers are reported. The polish moves W_down components by 8–38 % of their norm (std runs). |

**Sweep.**

* Main: S1-noZD, norm {std, raw} × p {0.5, 1} × C {25, 50} × seed {0, 1, 2} =
  24 runs.
* Arms at (std, p = 1, C = 25), 3 seeds each:
  * byte-aware loss "ulp" (log1p of the error in ¼-ulp of the decoded integer)
  * plain MSE
  * random init
  * b_i 1e-4
  * b_i 1e-2
  * full S1 with the zd triple
* Total: 42 S1 runs, plus 48 S2 runs. Each run took 1.5–4 min CPU.

## 4. Q1: do components align with designed units?

| metric (S1-noZD) | std / SVD init | raw | std / random init | INTERP_SAE reference |
|---|---|---|---|---|
| designed single slice, best \|cos\| ≥ 0.9 (raw coords) | 1.7–3.4 % | 0 % | 0 % | n/a |
| series alignment (corr ≥ .95), W_up comp inner-act vs unit pre-act | **0.64** (all 12 runs) | 0.00 | **0.00** | x1 raw .03, x1 std .13–.15, h std .10–.11, best .25 |
| same, W_gate / W_down | 0.52–0.64 / 0.03–0.12 | 0.00 / 0.06–0.11 | 0.00 / 0.03 | |
| designed minimal-rank **groups** at cos ≥ 0.9, SPD coords (W_up 14, W_gate 6, W_down 4 groups) | 4/14, 6/6, 4/4 (3/3 seeds) | n/a | see §4 note | |
| …same for the **untrained blind SVD init** | **4/14, 6/6, 4/4** | | | |

* **SPD does not produce per-unit components.** It produces the
  minimum-description rank-1 basis.
  * Units whose slices are collinear share one component. Examples: the +S/−S
    up rows of a pos/neg pair, with projection 1.00 on both; the ll/hl gates
    sharing the blo row; all W_down columns writing one bus dim.
  * add_k and sub_k up rows are re-split into an a_k-part and a b_k-part,
    each carrying ~0.5 of both rows.
  * W_down always ends with **4 important components = the 4 output buses** in
    12/12 std runs.
* **That structure is inherited, not discovered.** The designed groups are
  mutually orthogonal, so the SVD of W~ already *is* the design. The untrained
  SVD init scores exactly the trained numbers (`mech_groups_seed0_svd_untrained.json`).
* In raw coordinates SPD training *degrades* it: W_gate 6/6 → 2/6 and W_down
  4/4 → 0/4. It adds off-structure entries that are tiny in SPD's coordinates
  but dominate at the original scales.
* From random init, SPD gives series alignment 0.00 and 23 of 25 W_up
  components important (vs 7).
* **Alignment is a property of initialisation × coordinates, not of the SPD
  objective.**

**From random init (2 seeds, `mech_groups_seed{0,1}_rand.json`):**

* **0/14, 0/6 and 0/4 designed groups** at cos ≥ 0.9, in both coordinate
  systems.
* 38 and 41 of 75 components are important.
* Every important component is a dense mixture, carrying 5–30 % of many units'
  slices at once.

**Why this happens (the identifiability point).** SPD separates mechanisms by
*input-conditional* sparsity. Here every designed unit fires on every token:
the MLP is op-agnostic, and the readout selects the op. So the number of
active rank-1 pieces per input is the same for every basis of the same rank.
Importance-minimality is then rotation-invariant inside the active subspace,
and nothing pulls a random basis toward the designed one.

The designed basis is recoverable only when the initialisation already sits on
it, which SVD does by accident of orthogonality.

## 5. Q2: the tiny-unit headline (all 16, per matrix; 42 S1 runs, SPD as trained)

The question: activation dictionaries never gave these units an atom. Does
ablation-based importance see them, or does magnitude-weighted
faithfulness/recon absorb them?

"Represented" means the on-support relative error of the unit's own weight is
< 0.5. "Important" means the signed projection of the g > 0.5 components onto
the slice is ≥ 0.5.

| unit (status, gold) | matrix | represented | important | median on-supp. rel.err | best run |
|---|---|---|---|---|---|
| **contrib_add_b0** (LIVE, causal: ablate → ADD 0.24 %) | down | **0.00** | 0.40* | **1.6e4** | 94 |
| **contrib_sub_b0** (LIVE, causal: ablate → SUB 0.15 %) | down | **0.00** | 0.71* | **2.1e4** | 181 |
| mul_ll_neg / lh / hl (DEAD ≡ 0, inert) | up | 1.00 | 0.81–0.83 | 2–3e-3 | |
| | gate | 1.00 | 0.76–0.81 | 2–4e-4 | |
| | down (= contrib_*_neg) | 0.00–0.02 | 0.52–0.57* | 8e10 – 1.3e16 | |
| bitp0..3_neg (DEAD ≡ 0, inert) | up | 0.71 | 0.64–0.86 | 2–5e-3 | |
| | gate | 0.74 | 0.29–0.67 | 4e-4 – 3e-3 | |
| | down (= contrib_*_neg) | 0.05–0.10 | 0.33–0.43* | 26–441 | |

\* For slices that are not represented, the "important" projection is garbage
(e.g. −4.8e3, +3.4e4, ±1e16): the important components carry huge cancelling
entries there. "Important" carries no information in those rows.

**Verdict: magnitude wins, in every arm.**

* The two live tiny units' W_down weights are never represented. W_down
  normalises per output row, so the add-bus row holds add_b0 at 2⁻²⁴ of add_b3.
  Adam-trained entries carry ~1e-7–1e-4 noise, so the on-support entry is
  buried. ADD/SUB are therefore ≤ 0.026 byte-exact in 42/42 runs as trained (ADD ≤ 0.0005).
* The byte-aware "ulp" loss makes the recon term care about 2⁻³² errors. It
  still leaves rel. errors of 6.8e5 / 6.2e5 and wrecks faithfulness (8.7e-4).
* Only the post-hoc fp64 faithfulness polish restores them (ADD/SUB 1.00 after
  polish in 9/12 std runs). That is not SPD's objective.
* SPD therefore inherits the SAE failure through the weight-space door:
  importance is ablation-based, but the decomposition the importance is
  attached to never contains the quiet weight.
* The 14 dead units are a dead-unit check, and SPD fails it in the opposite
  direction. Their up/gate rows are collinear with their live twin's, so SPD
  carries them inside the twin's important component. They come out as "≥ 50 %
  of neg slices important" in **12/12 std, 11/12 raw and 33/39 noZD runs**,
  against gold = inert.

## 6. Q3: importance on causally inert machinery

**S1 (zero-patch ACDC gold, slice level).**

| arm | union P / R | ADD P / R | SUB P / R | MUL P / R | AND4 P / R |
|---|---|---|---|---|---|
| std (12) | **0.64 ± 0.02 / 0.75 ± 0.04** | 0.11 / 0.57 | 0.11 / 0.58 | 0.20 / 0.93 | 0.20 / 0.65 |
| raw (12) | 0.52 ± 0.07 / 0.40 ± 0.11 | 0.09 / 0.30 | 0.09 / 0.32 | 0.19 / 0.58 | 0.16 / 0.38 |
| zero-patch ACDC (arc) | 1.000 / (genuinely smaller circuits) | | | | |

* **Every std false positive is a neg-half slice.** The false negatives are the
  low add/sub up rows, whose re-split halves carry < 0.5 each.
* **Per-op precision is low (0.11–0.20) by construction.** g_c(x) sees only
  v_c·x, and every unit fires on every token in this op-agnostic MLP. SPD can
  only return the union circuit, never ACDC's per-behaviour circuits.
* zd3 is gold-inert (full-S1 arm). Its up row is marked important in 2/3 seeds,
  and in seed 0 both of its slices are. The three zd up rows are identical, so
  they form one rank-1 group and zd3 rides along with zd1/zd2. Full S1 does not
  train cleanly anyway (§7).
* **Self-consistency.** For each SPD component we ablated it, keeping all other
  components and the faithfulness delta, and tested the behaviour [12 std
  runs].
  * Byte-exact semantics: **every component (100 %) breaks ADD, SUB and MUL**,
    because each carries ≳1e-7 off-structure entries on slices that need
    ~1e-11 precision. g > 0.5 recovers only **8–21 %** of them, at precision
    1.00.
  * MSE semantics (knockout rel. MSE > 1e-4): recall is 0.53–1.00 and
    precision 0.21–0.79.
  * AND4 has a 0.5 margin, so only 7–24 % of components are byte-causal for it.
    g recall there is 0.54–0.69.
  * **SPD's importance is roughly an MSE ablation map. Under byte-exact
    semantics it under-calls by about 5–12×.**

**S2, the READ head** (ground truth from §2c: minimal zero-patch circuit ∅;
W_q, W_k individually load-bearing; W_v, W_o individually inert):

The READ-head sweep has 48 runs: norm {std, raw} × loss {mse, hinge} × p
{0.5, 1} × C {40, 80} × 3 seeds. The faithfulness polish is applied before
scoring. "Important" means the matrix's g > 0.5 components carry ≥ 0.5 of its
norm.

| norm | loss | runs | W_q or W_k important | W_v or W_o important | nothing important (= ACDC ∅) | mean g (q,k) | mean g (v,o) | byte-exact, g>0.5 masks | byte-exact, all comps |
|---|---|---|---|---|---|---|---|---|---|
| std | **mse** | 12 | **0/12** | **7/12** | 5/12 | 9.5e-07 | 5.7e-02 | **0.16 ± 0.20** | 1.00 |
| raw | **mse** | 12 | **0/12** | **8/12** | 4/12 | 2.0e-07 | 5.1e-02 | **0.27 ± 0.33** | 1.00 |
| std | hinge | 12 | 0/12 | 0/12 | **12/12** | 6.0e-07 | 9.7e-07 | **1.00** | 1.00 |
| raw | hinge | 12 | 0/12 | 0/12 | **12/12** | 9.6e-08 | 3.7e-03 | **1.00** | 1.00 |

Which matrices come out important under MSE varies with the seed. At (std,
mse, p = 1, C = 40) the three seeds give {o}, {v} and {o,v}. At (std, mse,
p = 0.5, C = 40) they give {o,v}, {} and {}. Per-cell results are in
`results/summary_s2.json`.

* **Standard SPD (MSE on the head's output) reproduces the READ-head trap in a
  new, inverted form.**
  * W_q and W_k get g ≈ 1e-7 in **24/24** runs. Yet they are the only
    *individually* load-bearing matrices: zeroing either gives 0.39 %
    byte-exact (§2c).
  * W_v and W_o get the importance in **15/24** runs, though each is
    individually dispensable (zeroing either gives 100 %).
  * The circuit SPD implies (keep V/O, drop Q/K) is the one combination that
    breaks reads. With g > 0.5 masks, byte-exactness is **0.16 ± 0.20** (std)
    and **0.27 ± 0.33** (raw). Dropping Q/K makes attention uniform, and the
    kept V/O then inject the mean bit (§2c).
  * Mechanism: under the MSE loss, V/O carry the head's output *magnitude*.
    Random rescaling of Q/K by r ∈ (0, 1) barely moves the output, because the
    RoPE self-match margin is large. SPD's masks therefore never visit the
    uniform-attention regime that the knockout exposes.
* **With a behaviour-aware loss (bit-margin hinge), SPD returns exactly the
  zero-patch ACDC answer.** Nothing is important in 24/24 runs, and the empty
  circuit is byte-exact (1.00) in 24/24 runs.
* **SPD's verdict on "is this head inert?" is set by the output divergence,
  not by the method.** The divergence is exactly the choice that the paper's
  recipe (MSE/KL) fixes. This mirrors the ACDC finding that only *zero*
  ablation dodges the trap: here only a *behavioural* divergence does.

## 7. Q4 and Q5: byte-exactness and protocol fragility

S1 groups, 3 seeds each. Byte-exact columns are ADD / SUB / MUL / AND4, plus EQ
for the full-S1 row.

| arm (3 seeds) | faith (train) | exact, all comps, as trained | exact, all comps, after polish | exact, g>0.5 masks | #important up/gate/down (of C) | union slice P / R | neg-half slices marked important | add_b0 / sub_b0 own-weight rel.err (mean of 3) | W_up series-aligned |
|---|---|---|---|---|---|---|---|---|---|
| nozd raw p=0.5 C=25 | 6e-04 | 0.00 / 0.00 / 0.00 / 0.04±0.03 | 0.00 / 0.00 / 0.00 / 0.19±0.03 | 0.00 / 0.01±0.01 / 0.00 / 0.18±0.13 | 7 / 2 / 22 | 0.57±0.04 / 0.48±0.06 | 0.62±0.04 | 6e+05 / 1e+06 | 0.00 |
| nozd raw p=0.5 C=50 | 4e-04 | 0.00 / 0.00 / 0.00 / 0.02±0.02 | 0.00 / 0.00 / 0.00 / 0.56±0.24 | 0.00 / 0.02±0.01 / 0.00 / 0.22±0.13 | 13 / 2 / 37 | 0.49±0.03 / 0.35±0.02 | 0.65±0.08 | 5e+05 / 3e+05 | 0.00 |
| nozd raw p=1 C=25 | 7e-04 | 0.00 / 0.00 / 0.00 / 0.04±0.02 | 0.00 / 0.00 / 0.00 / 0.18±0.02 | 0.00 / 0.01±0.01 / 0.00 / 0.12±0.14 | 8 / 2 / 20 | 0.59±0.06 / 0.50±0.08 | 0.60±0.04 | 5e+05 / 2e+06 | 0.00 |
| nozd raw p=1 C=50 | 6e-04 | 0.00 / 0.00 / 0.00 / 0.04±0.03 | 0.00 / 0.00 / 0.00 / 0.56±0.31 | 0.00 / 0.02±0.01 / 0.00 / 0.22±0.12 | 8 / 3 / 28 | 0.45±0.04 / 0.28±0.06 | 0.62±0.14 | 1e+05 / 2e+05 | 0.00 |
| nozd std p=0.5 C=25 | 7e-07 | 0.00 / 0.00 / 0.00 / 1.00 | 0.86±0.19 / 0.76±0.33 / 0.33±0.47 / 1.00 | 0.00 / 0.00 / 0.00 / 0.62±0.04 | 6 / 4 / 4 | 0.64±0.03 / 0.69±0.03 | 0.70±0.08 | 7e+02 / 3e+03 | 0.64 |
| nozd std p=0.5 C=50 | 2e-07 | 0.00 / 0.00 / 0.00 / 1.00 | 1.00 / 1.00 / 0.13±0.02 / 1.00 | 0.00 / 0.00 / 0.00 / 0.77±0.09 | 7 / 5 / 4 | 0.64±0.02 / 0.79±0.01 | 0.79±0.04 | 2e+02 / 1e+03 | 0.64 |
| nozd std p=1 C=25 | 3e-06 | 0.00 / 0.00 / 0.00 / 0.99±0.01 | 1.00 / 1.00 / 0.54±0.37 / 1.00 | 0.00 / 0.00 / 0.00 / 0.73±0.16 | 7 / 5 / 4 | 0.64±0.02 / 0.76±0.02 | 0.75±0.08 | 2e+03 / 4e+03 | 0.64 |
| nozd std p=1 C=50 | 6e-07 | 0.00 / 0.00 / 0.00 / 1.00 | 0.75±0.18 / 0.57±0.33 / 0.05±0.05 / 1.00 | 0.00 / 0.00 / 0.00 / 0.69±0.03 | 7 / 5 / 4 | 0.64±0.02 / 0.77±0.01 | 0.75±0.06 | 3e+03 / 4e+03 | 0.64 |
| all std p=1 C=25 | 3e-03 | 0.00 / 0.02±0.01 / 0.00 / 0.31 / 0.52±0.02 | 0.00 / 0.00 / 0.00 / 1.00 / 0.56±0.11 | 0.00 / 0.02±0.01 / 0.00 / 0.14±0.12 / 0.45±0.04 | 12 / 8 / 3 | 0.55±0.07 / 0.24±0.11 | 0.35±0.12 | 9e+03 / 7e+03 | 0.60±0.06 |
| nozd std p=1 C=25 [lmse/rand/b_i=0.001] | 9e-06 | 0.00 / 0.00 / 0.00 / 1.00 | 1.00 / 1.00 / 0.73±0.38 / 1.00 | 0.00 / 0.00 / 0.00 / 0.38±0.03 | 23 / 10 / 6 | 0.68±0.01 / 0.89±0.06 | 0.75±0.08 | 8e+03 / 2e+04 | 0.00 |
| nozd std p=1 C=25 [lmse/svd/b_i=0.0001] | 1e-06 | 0.00 / 0.00 / 0.00 / 1.00 | 0.67±0.46 / 0.67±0.47 / 0.36±0.46 / 1.00 | 0.00 / 0.00 / 0.00 / 0.97±0.02 | 11 / 6 / 4 | 0.63±0.02 / 0.83±0.03 | 0.86±0.08 | 1e+03 / 2e+03 | 0.64 |
| nozd std p=1 C=25 [lmse/svd/b_i=0.01] | 2e-06 | 0.00 / 0.00 / 0.00 / 0.60±0.11 | 0.65±0.39 / 0.58±0.42 / 0.00 / 1.00 | 0.00 / 0.00 / 0.00 / 0.39 | 4 / 1 / 3 | 0.69±0.01 / 0.56±0.01 | 0.44±0.02 | 4e+04 / 8e+04 | 0.64 |
| nozd std p=1 C=25 [mse/svd/b_i=0.001] | 1e-05 | 0.00 / 0.00 / 0.00 / 0.67±0.30 | 0.10±0.06 / 0.00 / 0.00 / 1.00 | 0.00 / 0.00 / 0.00 / 0.16±0.09 | 15 / 19 / 11 | 0.63±0.07 / 0.50±0.11 | 0.49±0.06 | 5e+04 / 3e+04 | 0.64 |
| nozd std p=1 C=25 [ulp/svd/b_i=0.001] | 9e-04 | 0.00 / 0.00 / 0.00 / 0.47±0.04 | 0.04±0.06 / 0.00 / 0.00 / 1.00 | 0.00 / 0.00±0.01 / 0.00 / 0.27±0.03 | 14 / 11 / 7 | 0.65±0.04 / 0.73±0.08 | 0.70±0.12 | 7e+05 / 6e+05 | 0.64 |

Verdict stability is the fraction of runs in which each verdict holds:

| verdict | std sweep (12) | raw sweep (12) | all noZD runs (39) |
|---|---|---|---|
| ADD/SUB/MUL byte-exact (>=0.99) with ALL components, as trained | 0.00 | 0.00 | 0.00 |
| ADD/SUB/MUL byte-exact (>=0.99) with ALL components after fp64 polish | 0.17 | 0.00 | 0.13 |
| any of ADD/SUB/MUL >1% byte-exact under g>0.5 masks | 0.00 | 0.50 | 0.18 |
| AND4 byte-exact (>=0.99) under g>0.5 masks | 0.00 | 0.00 | 0.03 |
| add_b0 AND sub_b0 W_down weight represented (on-supp rel.err<0.5), as trained | 0.00 | 0.00 | 0.00 |
| >=50% of the 21 neg-half slices marked important (false positives vs gold) | 1.00 | 0.92 | 0.85 |
| slice precision vs UNION gold >= 0.9 | 0.00 | 0.00 | 0.00 |
| slice recall vs UNION gold >= 0.9 | 0.00 | 0.00 | 0.05 |
| W_down uses <= 6 important components (bus-group structure) | 1.00 | 0.00 | 0.59 |
| W_up series-aligned fraction >= 0.5 | 1.00 | 0.00 | 0.62 |
| g>0.5 masked circuit MSE-close (rel MSE < 1e-2) | 0.50 | 0.00 | 0.15 |

**Q4 in one paragraph.** SPD's reconstruction is MSE-close at best and never
byte-exact where precision matters.

* As trained with all components, ADD/SUB/MUL are ≤ 0.026 in 42/42 runs (ADD ≤ 0.0005, MUL ≤ 0.0015). AND4,
  whose 0.5 margin tolerates ~3 % error, is 1.00 in std runs.
* With g > 0.5 per-token masks, ADD/SUB/MUL stay ≤ 0.028 in 42/42 runs.
* The masked circuit is often not even MSE-close (rel. MSE 1e-3 – 1e18).
  **Mechanism (3/3 seeds, `mech_s1_seed*.json`):**
  * Under g > 0.5 masks on W_up/W_gate, the exactly-dead `mul_*_neg` hidden
    units **revive** from 0 to RMS 1e9–4.6e11.
  * The masked W_down holds 1e10–1e16× the designed weight on exactly those
    columns, because a dead input never constrains its column during training.
  * Masking only W_up+W_gate, or only W_down, stays at rel. MSE ≤ 4e-3 [seed 0]. It is the combination that explodes.
* The hand-built machine sits on an **exact-underflow manifold**. Any
  non-designed perturbation of the kind SPD's masks are made of leaves it.
* Only the post-hoc polish (not SPD) recovers ADD/SUB.

**Q5 in one paragraph.**

* **Stable across every arm:**
  * tiny-unit absorption (0/42 represented);
  * ADD/SUB/MUL never byte-exact as trained or masked (42/42);
  * neg-half false positives (≥ 43 % of the 21 dead slices marked important in 39/39 noZD runs, and ≥ 50 % in 33/39);
  * precision < 0.9 (0/39).
* **Flip with norm:** W_down sparsity (4 comps std vs 20–37 raw), series
  alignment (0.64 vs 0.00), recall (0.75 vs 0.40).
* **Flip with init:** alignment 0.64 (SVD) vs 0.00 (random), and the W_up
  important count (7 vs 23).
* **Flip with b_i:** AND4-under-mask exactness 0.97 (1e-4), 0.73 (1e-3),
  0.39 (1e-2).
* **Flip with seed:** MSE-closeness of the masked circuit (6/12 std).
* p and C matter least. C = 50 polishes worse (MUL 0.05–0.13 vs 0.33–0.54).
* **READ head (S2, 48 runs).** W_q/W_k ≈ 0 importance in **48/48** runs,
  whatever the loss, norm, p or C. Whether V/O are important flips with the
  **loss** (MSE 15/24, hinge 0/24), and under MSE also with the **seed**.
* **Full S1 with the zd cancellation does not train:** layerwise recon stays at
  ~25 (log units). The cancellation needs ~1e-13 relative faithfulness and the
  masks break it.
* The arc's lesson repeats: on this testbed, SPD's *positive* findings are
  protocol artifacts (SVD init, coordinates), while its negatives are robust.

## 8. Scorecard against the arc (same units)

| method | per-unit recovery | 2 live tiny units | 14 dead units | inert machinery | byte-exact |
|---|---|---|---|---|---|
| SAE / NMF / AA (INTERP_SAE) | .03 raw, .10–.25 std aligned | 0/2 atoms; probe R² ≤ 0.04 (§2b) | "R² = 1" artifact | n/a | recon ≠ recovery |
| **SPD (this doc)** | per-group only, inherited from SVD init; 1.7–3.4 % slices | **0/42 runs represented** (median rel.err 1.6e4) | folded into live twins; ≥ 43 % of dead slices marked important in 39/39 noZD runs | union P 0.64, per-op P 0.11–0.20; READ head: MSE → Q/K ≈ 0 and V/O important (inverted vs knockout), hinge → ∅ (= ACDC) | ADD/SUB/MUL ≤ 0.03 in 42/42 runs, as trained or masked |
| zero-patch ACDC (gold) | node/slice exact, P = 1.000 | causal (both) | inert (all 21 slices) | READ head ∅ | by definition |
| magnitude pruning (wave-2 exp 13) | — | the 1e-6 weights die first (2.7 % pruned breaks exactness) | — | Spearman \|w\| ↔ causal −0.04 | breaks at 2.7 % |

## 9. Honest caveats

* **Implementation.** SPD here is our own fp64 implementation from the paper's
  description. We did not use the reference codebase (no network). The six
  deviations in §3 are needed to train at all on this machine. A different
  stabilisation could change the numbers. It could not change the precision
  arithmetic: byte-exact MUL needs ~2⁻⁴⁹ relative weight error and ADD ~6e-11.
* **Readout.** S1's bus readout is analysis-side (same as task-transcoder's R1)
  and covers the 5 MLP-dependent behaviours. The other 7 ops never touch the
  MLP and are out of scope. Full S1 (with zd) did not train, so the main sweep
  is on noZD. zd results are a 3-seed arm.
* **Gold.** Gold is **by-envelope** (the 10,240-token battery). The 21 neg-half
  slices are additionally inert **by construction** (silu(−1e6·x) = 0 for
  integer x ≥ 1; the optimizer's exhaustive 16-bit proof). zd3's inertness is
  by-envelope on integer operands.
* **Importance thresholds** are g > 0.5 on ≥ 50 % of an op's tokens, and slice
  projection ≥ 0.5. We did not sweep these thresholds.
* **Mechanism reads** (§4 groups, §7 revival) come from saved decompositions:
  3 SVD seeds and 2 random-init seeds at the default config.
* **Polish.** Post-polish numbers describe a decomposition that differs from
  SPD's trained one by 2–38 % of component norm. They are reported only to
  separate training residual from structure.
* **S2.** S2's training buffers are random 16-byte buffers. Wave-1's structured
  buffer would give a different (balanced) ground truth.

## 10. Reproduce

```bash
cd c4_release
PYTHONHASHSEED=0 python analysis/interp_spd/run_all.py          # everything (~1.5 h, 4 procs x 3 threads)
# or piecewise:
python analysis/interp_spd/substrate.py                          # §2 checks + bus exactness + READ-head knockouts
python analysis/interp_spd/run_s1.py --sweep --variants --procs 4  # 42 S1 runs  -> /dev/shm/wave3_spd/s1/
python analysis/interp_spd/run_s2.py --sweep --procs 4           # 48 S2 runs  -> /dev/shm/wave3_spd/s2/
SEED=0 python analysis/interp_spd/mech.py; SEED=0 python analysis/interp_spd/mech_groups.py
INIT=svd_untrained python analysis/interp_spd/mech_groups.py     # the SVD-init control
python analysis/interp_spd/summarize.py                          # tables + results/summary_s{1,2}.json
```

Results: `analysis/interp_spd/results/` contains `summary_s1.json`,
`summary_s2.json`, the per-run JSONs (`s1/`, `s2/`, per-component dumps
stripped), `mech_s1_seed*.json` and `mech_groups_*.json`.
