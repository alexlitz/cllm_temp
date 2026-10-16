# INTERP_TRANSCODERS: transcoders, skip-transcoders and attribution graphs, scored against the hand-built min-flop

Wave 3 of the interpretability-on-ground-truth arc. Branch `task-transcoder`. Code is in
`analysis/interp_transcoder/` and results JSON in `analysis/interp_transcoder/results/`.
The work is analysis only: no model-build code was touched (`neural_vm/`, `examples/`, and the
min-flop substrate modules are imported unmodified), and the golden hash is untouched.

**Question.** SAEs reconstruct activations. A transcoder (Dunefsky et al. 2024) instead learns a
sparse replacement of the MLP's input-to-output map. A skip-transcoder (Paulo et al. 2025) adds a
linear skip path. Attribution graphs (Ameisen, Lindsey et al. 2025, "Circuit Tracing") trace a
prompt through such a replacement. On this machine the MLP's hidden units *are* the designed rules,
so transcoders should have the right inductive bias. Do they recover the rules? And do the graphs
built on them agree with the gold circuit?

---

## 0. Scorecard

| question | verdict | key numbers |
|---|---|---|
| Q1: do features align to designed units? | **No (no better than SAEs).** Only the loudest units get a feature, in place-value order. | Over 432 TC runs, aligned (corr ≥ 0.95) live MLP units: mean 0.05–0.07, max 0.167 (std). Raw: 0.000 in all 216 runs. SAE(h) on the same corpus and code: 0.17 mean / 0.33 max. There is no knee from K = 25 to 800. Best corr per AND bit is 1.000 / 1.000 / 0.977 / 0.789 for place values 8 / 4 / 2 / 1. |
| Q2: does output-matching rescue the 16 tiny units? | **Most of the question dissolves.** 14 of the 16 are identically 0.0, i.e. dead by construction. The 2 live ones (ADD/SUB byte-0) get no feature under any objective. Their causal effect survives only through an exact fp64 linear skip solve. | 14/16 have 0 nonzero activations in 75,000 tokens. add_b0 / sub_b0 best TC corr is 0.629 / 0.520, vs SAE(h) 0.711 / 0.734. Spliced ADD byte-0 accuracy stays at chance (≤ 0.8%) for fp32, fp64, e2e-MSE and e2e-bits, including 20k steps. fp64 skip refit gives ADD/SUB 100%. |
| Q3: replacement fidelity (byte-exact when spliced in place of the MLP) | **Only for the linear (skip-refit) and 4-bit parts.** | Trained std TCs: ADD / SUB / MUL **0.00**; EQ 0.53 (equal pairs detected 12–16%); AND4 0.49–0.56 mean, 0.98 best, 1.000 at 20k steps. fp64 skip refit: ADD / SUB 0.98 mean (183/216 runs exact). MUL is ≤ 0.004 in every one of the 864 splices. Raw-norm TCs break the **MLP-inert ops** (DIV 0.14–0.16, SHL 0.02–0.05) by writing into dims the MLP never touches. |
| Q4: do attribution graphs match the zero-patch ACDC gold? | **Partly at input level, mostly wrong at unit level.** | Mean F1 over the 7 MLP ops, std configs, 3 seeds: input-node 0.41–0.52, path 0.45–0.53, **unit-edge 0.10–0.13** (lenient 0.23–0.28). Raw: path 0.27, unit 0.00. Per-prompt check against real knockouts: XOR4 P/R 0.63 / 0.94, ADD 0.31 / 0.28, EQ 0.00 / 0.01. |
| Q4: does XOR read as AND? | **No in std, yes-ish in raw (normalization-dependent).** | std: AND-labelled features carry negative attribution (−3.3 to −9.1 per prompt), and every prompt's pruned graph keeps at least one direct bit edge, so the graph tells the correct story XOR = a + b − 2·AND. raw: 0% direct edges, and the attribution sits on "b"-labelled features. |
| Q4: does the graph give the inert READ head a role? | **Yes, it falls into the arc's flagship trap.** | Head share 0.500 of every bit. It is kept by pruning in 4,096 / 4,096 cells. The predicted pre-activation change is exact (error 0), yet decoded bits change in 0 / 4,096 cells. Zero-patch ACDC: head inert. |
| Q5: tuned lens vs the logit-lens XOR→AND failure | **Fixed iff the lens reads the full state.** | Staged XOR, depth 1: logit lens reads AND (exact 1.000 vs AND). Tuned lens on that band reads **NAND** (0.99 exact vs NAND, 0.75 bit accuracy vs XOR). Tuned lens on the full state reads XOR exactly (1.000). |

For comparison, the arc's earlier verdicts are: zero-patch ACDC precision 1.000 (gold); SAE tiny-aligned 0.00; attribution patching F1 0.158 on the limb chain; logit lens reads XOR's L1 band as AND.

**Surprising finding (a correction to the arc's record).** INTERP_SAE's headline was "ALL 16
tiny-magnitude load-bearing units get ZERO atoms yet 14/16 are linearly probeable". That
description is wrong about what the 16 units are:

- **14 of the 16 are the −SCALE SwiGLU neg-half units and their contributions.** They are
  identically 0.0 on every token, because silu(−1e6·x) is −0.0 for every integer x ≥ 1, and
  x = 0 gives 0 × gate.
- Their "probe R² = 1.0" is a clamped 0/0. In `interp_sae/probe.py`, `ss_tot.clamp(min=1e-30)`
  is applied to a constant target, so the probe reports a perfect fit to nothing.
- Their "corr = 0" is likewise forced, because Pearson correlation with a constant is undefined.
- They are not load-bearing: zero-ablation changes 0/512 outputs on each of the 7 MLP-op batteries.
  This matches INTERP_ACDC (neg half pruned) and the optimizer's P1 proof.
- **Only 2 of the 16 are real:** the byte-0 bus contributions `contrib_add_b0` and `contrib_sub_b0`
  (max 1.19e-7). They are load-bearing: ablating each changes 99.8% / 100% of ADD / SUB outputs.
- These 2 are tiny only in output space. Their h-site series is loud (5.1e8), and the corr metric
  is scale-invariant.
- They are not even representable in the fp32 corpus the SAEs trained on. ADD byte 0 is
  recoverable from the fp32 `x1[52]` of the SAE corpus on only **22.3%** of ADD tokens.

The memory entry "16/16 tiny load-bearing units invisible to SAEs" should read: "2/2 live tiny
units invisible; 14/14 'tiny' units are dead-by-construction constants".

---

## 1. Substrate and adaptation

### 1.1 The substrate's own readout makes the MLP vacuous
The substrate is `analysis/interp_sae/minflop_machine.py`: d = 64, a sink-attention head, then a
25-unit designed SwiGLU, then a readout. Its `readout()` recomputes every op result from the
integer operands and reads `x1` only at dim 48 (`sinkval`, which the attention head writes).

`substrate.py::check_vacuity` confirms this numerically:

- Replacing the MLP output by zeros leaves `out` identical on 2,000 / 2,000 tokens.
- Adding N(0, 1e3) noise to every x1 dim except 48 also leaves `out` identical.

So any transcoder splice would be trivially "byte-exact" on that readout. This substrate fact was
not stated in INTERP_SAE.

### 1.2 R1: an x1-only readout (our wiring, byte-exact-validated)
`substrate.py::R1Machine` keeps embed, attention and MLP verbatim. It then decodes each op from x1
alone, using a linear per-op target T_op (the "logit") followed by the VM commit path (round and
32-bit mask; this is the exp-11 readout basis):

| op | T_op (linear in x1) | the MLP is |
|---|---|---|
| ADD / SUB | 2^32·x1[52] / 2^32·x1[53] + 1, then mod 2^32 | load-bearing (§591 bus) |
| MUL | 2^32·x1[54], then mod 2^32 | load-bearing (§593 products) |
| EQ | x1[57] | load-bearing (§574 zero detector) |
| AND4 / OR4 / XOR4 | x1[59] ; Σ2^i(a_i+b_i) − x1[59] ; Σ2^i(a_i+b_i) − 2·x1[59] | load-bearing (bit products, bits 0..3) |
| DIV / MOD | §653 from x1[48] (attention), a and b from x1[12], x1[13]; layer-2 magic floor ±1 | **inert** |
| LT, SHL, SHR | from x1[50]/x1[51], x1[12]/x1[14] | **inert** |

R1 is byte-exact on all 12 ops (4,000 tokens each, L-inf 0). Bitwise ops are 4-bit because the
substrate's MLP has bit-product units for bits 0..3 only.

### 1.3 Why there is no cross-layer transcoder
A CLT needs at least two MLP layers. The only candidate second layer is the whole-value 32-bit wrap
(the carry-out of a + b), and it **cannot be an exact fp64 SiLU step**. A step that is sharp to one
integer unit over a 2^33 range must be exact to 2^-32 relative on the bus. That needs roughly
2^64·S of dynamic range, more than fp64's 2^53.

Measured with the designed two-ramp step (`measure_l2_wrap_precision`): ADD is exact on only 50.2%
of 20k tokens, with a maximum error of 762 integer units. The deployed machine avoids this by
stepping per byte column, where raw ≤ 511; this substrate's bus superposes the bytes. The wrap
therefore lives in the commit path, the substrate has one MLP, and no CLT was built. This is stated
here rather than silently skipped.

### 1.4 Gold: zero-patch ACDC on R1 (`gold.py`)
This uses INTERP_ACDC's algorithm: iterative backward pruning to a fixpoint, zero-patch, and an
exact-match metric on a per-op battery of 256. The battery includes overflow cases, 50% equal pairs,
small and exact divisors, and sign crossings. It runs at node level (64 residual dims and 25 units)
and at edge level (in-edges dim→unit, unit→dim, and dim→readout; 151 edges).

| op | gold input dims | gold units | gold edges |
|---|---|---|---|
| ADD | byte cols 16–23 | add_b0..3 | 12 |
| SUB | 16–23 | sub_b0..3 | 12 |
| MUL | 16–23 | mul_{ll,lh,hl}_**pos** (neg half pruned, as in INTERP_ACDC) | 15 |
| EQ | signed 50, 51 | zd1, zd2, zd3 | 9 |
| AND4 | bits 24–27, 32–35 | bitp0..3_pos | 12 |
| OR4 / XOR4 | the same 8 bits | bitp0..3_pos, plus 8 direct residual bit edges | 20 |
| DIV / MOD | 12, 13, 48 | none | 3 |
| LT / SHL / SHR | {50, 51} / {12, 14} / {14, 50} | none | 2 |

The gold matches the construction exactly, which validates the harness.

---

## 2. Q1: feature ↔ designed-unit alignment (`sweep.py`)

**Grid.** 432 transcoder runs:

- K ∈ {25, 50, 100, 200, 400, 800}, i.e. 1–32× the 25 units.
- ReLU + L1 with c ∈ {0.3, 1, 3}, or TopK with k ∈ {2, 4, 8}.
- Plain or skip.
- Normalization raw (one global scalar, the standard practice) or per-dim std.
- 3 seeds, 3,000 Adam steps, fp32 on GPU.

**Baselines.** 180 matched-code SAE runs on h and on x1, using the same class with X = Y.

**Corpus.** The identical INTERP_SAE tokens (60k / 15k), recomputed in fp64. Recomputed h matches
the SAE corpus with relative difference 0.0.

**Metrics.** INTERP_SAE's: aligned means best |corr| ≥ 0.95; dedicated means the 2nd-best unit is
≤ 0.8. They are reported over:

- U63, the same 63-unit matrix as INTERP_SAE;
- the 18 live MLP units;
- 12 per-output-dim **function groups**. These are the identifiable targets: a transcoder sees only
  the input→output map, so units that write the same dim in the same regime cannot be separated.

| method \| norm \| sparsity (n runs) | aligned U63 mean/max | aligned live-18 mean/max | dedicated live-18 | aligned groups-12 | tiny_aligned |
|---|---|---|---|---|---|
| TC \| std \| L1 (54) | .064 / .175 | .070 / .111 | .019 | .126 | 0.00 |
| TC \| std \| TopK (54) | .032 / .127 | .048 / .167 | .029 | .087 | 0.00 |
| skip-TC \| std \| L1 (54) | .075 / .222 | .063 / .167 | .024 | .113 | 0.00 |
| skip-TC \| std \| TopK (54) | .073 / .175 | .045 / .111 | .028 | .081 | 0.00 |
| TC / skip-TC \| raw \| any (216) | ≤ .032 | **.000** | .000 | .000 | 0.00 |
| SAE(h) \| std \| TopK (18) | .097 / .190 | **.170 / .333** | .170 | .072 | 0.00 |
| SAE(x1) \| std \| L1+TopK (45) | .091–.103 / .159 | .00–.012 | .00–.012 | .044–.067 | 0.00 |

My SAE baselines reproduce INTERP_SAE's published ballpark (h/std .10–.11, x1/std .13–.15, best
TopK-8 h/std .25), so the harnesses are comparable.

- **Transcoders do not beat SAEs.** On the designed units they are below the SAE on h, which is
  the only site where unit = coordinate. They are slightly above the SAE on x1 for live MLP units.
- **There is no knee.** For std TCs, aligned live-18 by K (25 → 800) is
  .043 / .065 / .052 / .071 / .080 / .043, and dead fractions rise to 0.11 at K = 800.
- **Raw normalization is degenerate.** The input scale is dominated by the qf lane (dim 49, up to
  4e9) and the output scale by MUL (dim 54), so 77–85% of latents are dead. This is the raw-x1 SAE
  result again (.03).

**Per-unit best |corr| over all 432 TC runs reveals a loudness ladder.**

| unit (output weight) | TC best | SAE(h) best | SAE(x1) best |
|---|---|---|---|
| bitp3 / bitp2 / bitp1 / bitp0 (place value 8/4/2/1) | **1.000 / 1.000 / .977 / .789** | 1.000 / 1.000 / 1.000 / .962 | .996 / .820 / .529 / .597 |
| mul_lh / mul_hl (×2^16) vs mul_ll (×1) | .955 / .945 vs **.708** | 1.000 / .999 / .999 | .748 / .844 / .610 |
| add_b3 vs add_b0 ; sub_b3 vs sub_b0 | .904 vs **.629** ; .884 vs **.520** | .832 vs .711 ; .719 vs .734 | .739 vs .703 ; .680 vs .641 |
| zd1/2/3 (the EQ spike's three ramps) | .764 (group G_eq_spike .944) | .999 (the three ramps are mutually ~1-correlated) | .752 |
| the 7 neg-half units | 0.000 (constant, so corr is undefined) | 0.000 | 0.000 |

Output-matching ranks units by **output variance, which here is place value**. Within one op, the
order of alignment is exactly the order of the units' write weights. This is the dictionary
"loud-feature" story again, now with the objective that was supposed to fix it. Function groups do
a little better than units: G_and_bit3 is .9999, G_mul_lh .955, G_eq_spike .944 and G_add_bus .905.
Even so, no transcoder ever represents the full add bus or the EQ spike at ≥ 0.95 correlation as a
single feature.

---

## 3. Q2: the 16 "tiny load-bearing" units (`tiny_units.py`, `long_schedule.py`)

### 3.1 What they are (re-derived from fp64 ground truth)

| units (count) | max \|series\| | nonzero / 75,000 tokens | zero-ablation effect (R1, 512/op) | verdict |
|---|---|---|---|---|
| mul_{ll,lh,hl}_neg, bitp0..3_neg (7) and their contrib series (7) | **0.0** | **0** | 0 outputs change on all 7 MLP-op batteries | **dead by construction** (silu(−1e6·x) = −0.0 for integer x ≥ 1) |
| contrib_add_b0_dim52 | 1.19e-7 (h: 5.1e8) | 74,915 | ADD: 99.8% of outputs and 99.2% of byte 0 change | live, tiny only in output space |
| contrib_sub_b0_dim53 | 1.19e-7 (h: 5.1e8) | 74,998 | SUB: 100% of outputs and 99.4% of byte 0 change | live, tiny only in output space |

**Precision.** These numbers are by construction, measured on 20k tokens:

- On the fp32 bus, ADD byte 0 is correct on only 50.2% of tokens (SUB: 0.5%), with a maximum bus
  error of 256 integer units.
- The whole low-byte contribution falls below half an fp32 ulp of the bus value on 15% (ADD) and
  34% (SUB) of tokens.
- In the SAE corpus actually used by INTERP_SAE (fp32 x1), ADD byte 0 is recoverable from dim 52
  on only **22.3%** of ADD tokens.

In other words, the training data never contained this unit's effect on the bus. The information
is still in x1 through the byte-column residual dims.

### 3.2 Output-matching does not give them a feature
add_b0 / sub_b0 best |corr| over all 432 TC runs is **0.629 / 0.520**. That is *below* SAE(h)'s
0.711 / 0.734. Matching the MLP output, rather than activations, makes the low byte less visible,
because output variance is dominated by byte 3.

### 3.3 Does the spliced replacement preserve their effect? The principled fixes
Setup: TopK-8, K = 200, std, 4,000 steps, 3 seeds, scored on a 12 × 512 battery. The loss variants
are:

- **e2e-MSE**: per-op-standardized MSE on all 7 downstream targets T_op. This is the regression
  analogue of e2e-SAE's KL on outputs.
- **e2e-bits**: Σ_op log(1 + ΔT²). This weights every output bit equally, which is exactly the
  byte-exact criterion.
- **refit**: a closed-form fp64 least-squares solve of the decoder and skip on the frozen codes.

| variant | ADD exact | ADD bytes 0/1/2/3 correct | AND4 | after fp64 refit: ADD / SUB | corr(add_b0) |
|---|---|---|---|---|---|
| skip, fp32, MSE | 0.00 | .001 / .003 / .005 / .143 | .97 | **1.00 / 1.00** | ≤ .198 |
| skip, fp64, MSE | 0.00 | .002 / .003 / .003 / .143 | .96 | 1.00 / 1.00 | ≤ .197 |
| skip, fp64, e2e-MSE | 0.00 | .008 / .005 / .003 / .211 | .97 | 1.00 / 1.00 | ≤ .456 |
| skip, fp64, e2e-bits | 0.00 | .002 / .004 / .004 / .004 | .22 | 1.00 / 1.00 | ≤ .335 |
| no-skip (any of the 4) | 0.00 | ≤ .007 / ≤ .004 / ≤ .007 / ≤ .089 | .23–.91 | **0.00 / 0.00** | ≤ .341 |
| skip, fp64, MSE, **20k steps**, lr → 1e-10 | 0.00 | .002 / .004 / .006 / **.551** | 1.000 | — | — |
| skip, fp64, e2e-MSE, **20k steps** | 0.00 | .002 / .008 / **.465 / .740** | 1.000 | — | — |

Chance level per byte is 0.0039.

**Verdict.** Output-matching does not rescue the tiny units. Neither the end-to-end losses nor a 5×
longer fp64 schedule do either. Byte fidelity climbs the place-value ladder (byte 3, then byte 2)
and byte 0 stays at chance.

The only thing that rescues their causal effect is the *exact solver*: the fp64 closed-form skip
refit. Because add_b0..3 are linear in the inputs, the skip path holds (a + b) exactly and ADD and
SUB become byte-exact. It does this **without any feature for the unit** (corr ≤ 0.46).

Precision of training (fp32 vs fp64) changes nothing. The precision of the final solve changes
everything. e2e-bits is worse than MSE because log(1 + ΔT²) has vanishing gradients at the large
initial errors.

---

## 4. Q3: replacement fidelity (splice the TC in place of the MLP)

Per-op byte-exact fraction on a held-out 12 × 256 battery, as a mean over K, sparsity and seeds:

| config (n=108 each) | ADD | SUB | MUL | EQ | AND4 | OR4 | XOR4 | DIV | MOD | LT | SHL | SHR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TC std, trained | .00 | .00 | .00 | .53 | .49 | .50 | .26 | 1 | 1 | 1 | 1 | 1 |
| skip-TC std, trained | .00 | .00 | .00 | .54 | .56 | .56 | .31 | 1 | 1 | 1 | 1 | 1 |
| skip-TC std, fp64 refit | **.98** | **.97** | .00 | .54 | .63 | .63 | .37 | 1 | 1 | 1 | 1 | 1 |
| TC raw, trained | .00 | .00 | .00 | .21 | .05 | .01 | .01 | **.16** | **.10** | **.53** | **.05** | **.04** |
| skip-TC raw, fp64 refit | 1.00 | 1.00 | .00 | .50 | .12 | .15 | .08 | 1 | 1 | 1 | 1 | 1 |

The best single std config is skip-TC, L1 c = 0.3, K = 400, after refit: ADD / SUB 1.00, AND4 .91,
OR4 .95, XOR4 .74, EQ .58, MUL 0.

- **The skip refit is exact in 183/216 runs.** The 33 imperfect runs are all std, mostly strong-L1
  or TopK-2. In those runs, active features share the linear bus in the least-squares solution and
  extrapolate on the battery's small-operand strata.
- **MUL is ≤ 0.004 in all 864 splices** (1 of 256 tokens, once). A 16×16-bit bilinear map cannot be tiled by finitely many ReLU
  features to integer precision. The median error node is |ΔT| ≈ 6e12 integer units.
- **EQ is never really detected.** The spike has width 2^-32 in input space. On equal pairs it is
  detected 12–16% of the time; unequal pairs are 93–96% correct (`posthoc.json`). The 0.53 is
  essentially "always answer 0".
- **Error nodes.** Median |ΔT| for trained std is ADD 1.5e8, SUB 9e7, AND4 0.49, XOR4 1.0 integer
  units. After the skip refit, ADD and SUB drop to 2e-5.
- **Normalization flips the inert-op verdict.**
  - Std fixes the 59 constant output dims at their constant (σ = 0 is undefined), so the decoder
    is implicitly confined to the MLP's 5-dim support. Inert ops are then 1.000 by protocol.
  - Raw TCs learn every output dim and leak about 21 RMS (off-support) into dims 12/13/14/48/50/51.
    That breaks DIV / MOD / LT / SHL / SHR, which **the MLP never touches**: 0.04–0.53 exact.
  - The fp64 refit removes the leak exactly, because the least-squares solution for an identically
    zero target is zero.

---

## 5. Q4: attribution graphs vs the zero-patch ACDC gold (`attribution.py`)

**Construction (per prompt).**

- **Nodes:**
  - xa input dims;
  - the attention outputs, frozen (dims 40–49 as fixed sources);
  - the active TC features, with their frozen ReLU/TopK pattern;
  - one error node, e = y_true − TC(x), which makes the replacement exact;
  - the target T_op.
- **Edges** are linear direct effects with a zero baseline (the same baseline as zero-patch ACDC):
  - x_j → f: W_e[f, j]·x_j
  - f → T: z_f·(d_f · ∂T/∂x1)
  - residual and skip edges x_j → T
  - err → T

  Biases are constants, not nodes.
- **Pruning** follows the circuit-tracing paper: row-normalized |A|, influence A + A², keep nodes to
  τ_node = 0.8, then edges to τ_edge = 0.98.

**Configs.** Five configs, 3 seeds each, each scored trained and after refit. 64 prompts per op;
an edge is claimed if it appears in at least one prompt's pruned graph (the battery-level analogue
of ACDC's "ever changes the output"). ≥10% and ≥50% thresholds are also in the JSON.

**Scoring levels.**
- **input**: which xa dims matter.
- **path**: (dim, via-MLP or direct). Mapping-free.
- **unit-edge**: each feature is mapped to its best-corr designed unit if corr ≥ 0.9. Edges are
  then compared to the gold edges. Under the strict variant, unmapped-feature edges and skip edges
  count as false positives.

### 5.1 Graph vs gold (mean F1 over 3 seeds)

| config | input F1 (7 MLP ops) | path F1 (MLP ops) | unit-edge F1 strict / lenient (MLP ops) | path F1 (all 12 ops) | features mapped (corr ≥ 0.9) |
|---|---|---|---|---|---|
| std skip TopK-8 K200 (trained) | .41 | .46 | .10 / .28 | .65 | 2–3 |
| same, fp64 refit | .46 | .49 | .11 / .28 | .67 | 2–3 |
| std no-skip TopK-8 K200 | .44 | .47 | .12 / .26 | .66 | 2–4 |
| std skip L1 c=1 K200 | .45 | .48 | .13 / .27 | .66 | 2–6 |
| std no-skip TopK-4 K50 | .49 | .51 | .11 / .23 | .68 | 1 |
| **raw** skip TopK-8 K200 (trained) | .29 | .27 | **.00 / .00** | **.16** | 0 |
| raw, fp64 refit | .38 | .41 | .04 / .14 | .62 | 0 |

Per op, for std skip TopK-8 trained (path / unit F1):

| ADD | SUB | MUL | EQ | AND4 | OR4 | XOR4 | DIV | MOD | LT | SHL | SHR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| .38 / .00 | .34 / .00 | .35 / .05 | .10 / .00 | .52 / .06 | .78 / .35 | .73 / .23 | .80 | .80 | 1.0 | 1.0 | 1.0 |

What the graphs get wrong, with measurements:

- **Proxies for the true inputs.** ADD's claimed inputs are {0 (the *ADD op one-hot*), 12, 13 (the
  whole-value a, b scalars), byte cols, 39–47 (attention sink lanes)}, against gold {16–23}.
  - The residual stream encodes a and b redundantly. Exactly, dim 12 = Σ_k 255·256^k·x[16+k] / 2^32,
    and the low-byte bits equal byte 0.
  - The replacement is free to read any of these encodings. On ADD prompts its input attribution
    splits: byte cols .39–.42, a/b scalars .27–.32, op one-hot .05–.09, attention lanes .08–.11,
    low-byte bits .11–.14.
  - **After the fp64 refit the replacement is byte-exact on ADD**, yet its attribution is
    **49.8% on dims 12/13**. Zero-patching those dims leaves the real ADD byte-exact.
  - This is a byte-exact replacement whose graph is function-faithful and half mechanism-wrong.
- **Unit level is the real gap.** Only 1–6 of 200 features map to any designed unit at corr ≥ 0.9.
  Those are the bitp2/3 and mul_lh/hl features. The 4-unit add decomposition is not identifiable
  from the map at all, because only the sum (a + b) is.
- **Inert ops in std** are correct: features get no role, and path F1 is 0.8–1.0. DIV / MOD miss b
  (dim 13) because b enters only through the integer ±1 correction, which the linear QF target
  cannot see. This is the same limitation INTERP_ACDC found for attribution patching on
  floor-dominated chains.
- **Raw graphs give the MLP false roles in ops it never touches.** On DIV / MOD / LT / SHL / SHR,
  features carry **87–96%** of the attribution, through leaked decoder weights, and path F1 is 0.00.

### 5.2 Validation by intervention on the REAL machine
**V1: per-prompt zero-knockout of every nonzero input dim on the real R1 machine.** The graph's
kept inputs are compared with whether the integer output actually changes:

| op | kept-vs-real P / R (std skip TopK-8 trained) | median rel. error of predicted ΔT vs real | vs the replacement's own knockout |
|---|---|---|---|
| ADD | .31 / .28 | 1.9e6 | 0.11 |
| SUB | .34 / .40 | 1.5e6 | 0.11 |
| MUL | .43 / .47 | 1.1e11 | 0.15 |
| EQ | .002 / .010 | 0.011 | 0.005 |
| AND4 | .27 / .91 | 0.058 | 0.023 |
| OR4 | .36 / .92 | 0.055 | 0.024 |
| XOR4 | .63 / .94 | 0.14 | 0.047 |
| DIV / MOD | .64 / .57, .73 / .59 | 0 | 0 |
| LT | .42 / 1.00 | 0 | 0 |
| SHL / SHR | 1.00 / .63, 1.00 / .62 | 0 | 0 |

The graph is faithful to its *replacement*, but the replacement is unfaithful to the machine. For
ADD the real-vs-graph error is 1.9e6× while graph-vs-replacement is only 0.11. The skip refit makes
the ADD replacement exact (graph-vs-replacement 1e-7), and the real-vs-graph error falls to 0.50,
which is the encoding split.

**V2: features mapped to a designed unit.** The graph's predicted ΔT from ablating the feature is
compared with the real ΔT from zero-ablating the unit:

- **On the unit's own op** (AND4 / XOR4 for bitp features): sign agreement .27–.84, median relative
  error .03–.72.
- **On ops where the unit has exactly zero causal effect** (ADD / SUB; bitp writes dim 59, not 52):
  the mapped "AND-bit-3" feature is still assigned a median |ΔT| of 1e7–2e8 integer units in the
  ADD graph, while real ablation gives exactly 0 (sign agreement 0.00 for the trained replacements).
- A feature that correlates ≥ 0.9 with a unit therefore inherits roles the unit does not have.

### 5.3 XOR: does the graph read XOR as AND (the logit-lens failure)?
- **std, all 4 std configs: no, and the story is correct.** The signed attribution of features by
  Boolean label (corr with AND_i / OR_i / XOR_i / a_i / b_i on the eval set) is AND **−3.3 to −9.1**
  per prompt, a and b −0.1 to +2.6, XOR −0.4 to +1.2. Every XOR prompt's pruned graph keeps at
  least one direct residual bit edge (100% of prompts; 40–48% of all nonzero bit paths survive). So the graph says XOR4 = (a_bits + b_bits) − 2·(AND features), which is
  the true mechanism. The linear signed decomposition through the residual avoids the logit lens's
  band-reading mistake.
- **raw: the story breaks.** Direct edges are kept in 0% of prompts. The attribution sits on
  features best-labelled "b" (signed ±500 to ±5,000 per prompt, cancelling). Large cancelling
  attributions dominate, and the graph says "XOR = some b-features". This is normalization-dependent,
  the same lesson the arc learned in wave 1.

### 5.4 The causally inert READ head
The head is wave-1's `build_read_head`: the fp32 RoPE head, 64 buffers × 16 bytes. Treated with
frozen attention:

- every query attends to its own row (mean self-weight **1.000**), so the head's OV path contributes
  exactly the row's own bits;
- the graph assigns the head **0.500** of every set bit's value and keeps it in **4,096 / 4,096**
  output cells at τ = 0.8;
- the graph's predicted effect of removing the head is *exactly right* at the pre-activation level
  (−1.0, maximum error 0.0);
- yet zero-ablating the head changes **0 / 4,096** decoded bits, because the 0.5 threshold is still
  cleared by the residual.

Zero-patch ACDC says the head is inert. The attribution graph is linearly faithful to activations
but assigns a behavioural role to a component with none. This is the same confident false story the
arc found for gradients, attention patterns and attribution patching. Faithfulness at the
pre-activation level does not imply causal relevance through a thresholded readout.

---

## 6. Q5: tuned lens vs the logit-lens XOR→AND failure (`tuned_lens.py`)

The scan reuses exp 11's staged XOR (`harness.bitwise_staged`, validated byte-exact vs
BitExplodeBitwiseCell), 4,000 pairs with a 70/30 split. The tuned lens is an affine least-squares
translator per depth, mapping to the 32 output bits.

| depth | logit lens (band → commit readout) | tuned lens, band only | tuned lens, full state |
|---|---|---|---|
| 0 (a, b bits) | — | — | reads NAND-ish, 0.505 bit acc. (XOR is not affine in the inputs) |
| 1 (product band) | **reads AND**: 1.000 exact vs AND, 0.000 vs XOR | **reads NAND**: .99 exact vs NAND, .75 bit acc. vs XOR | **reads XOR: 1.000 exact** |
| 2 (combine band) | XOR 1.000 | XOR 1.000 | XOR 1.000 |

On R1's residual stream:

- At x1, the tuned lens targeting the *value* reads XOR at 1.000. With *per-bit* targets it reaches
  only .133, because the AND bits are superposed in one place-valued dim, so the target format
  matters.
- At xa (pre-MLP), the XOR unembed reads the **nibble sum a + b** exactly (1.000): another coherent
  wrong answer.

**Verdict.** The tuned lens fixes the XOR→AND misreading only if it reads the full state. In a real
transformer it does, since the residual carries the bits. Restricted to the band, it replaces one
confident wrong answer (AND) with another (NAND).

---

## 7. Honest caveats
- **Wiring.** The R1 readout and the 4-bit bitwise scope are ours, as INTERP_SAE's residual wiring
  was. Embed, attention and MLP arithmetic are verbatim. R1 is byte-exact-validated (L-inf 0, 12 ops
  × 4,000).
- **By-construction vs by-envelope.**
  - By construction: the 14 dead units (silu(−1e6·x) = −0.0 for every integer x ≥ 1); the fp32
    unrepresentability of byte 0 on the bus; the inexpressibility of the whole-value wrap; the
    non-identifiability of same-dim linear units and of redundant input encodings.
  - By envelope (tested battery or grid): all fidelity, alignment and F1 numbers.
- **Battery dependence.** EQ is scored on 50% equal pairs. A uniform battery would make EQ look
  ~100% "exact" from always answering 0. The wave-2 battery lesson is applied here.
- **Normalization dependence** is reported for every verdict. The ones that flip are inert-op
  fidelity, the XOR story and alignment (raw is degenerate). The tiny-unit verdict and MUL do not
  flip.
- **Attribution targets.** These are the linear pre-commit targets. For DIV / MOD / SHL / SHR, the
  target (QF, a·2^imm) is a linearization and misses integer-only dependencies such as b in the ±1
  correction. Those ops' F1 numbers carry that caveat; the 7 MLP ops have exactly linear targets.
- **Feature→unit mapping** uses corr ≥ 0.9. The strict unit-edge score treats skip and unmapped
  edges as false positives; the lenient score ignores them. Both are reported.
- **Training budget.** Transcoders were trained for 3–4k Adam steps in fp32. The 20k-step fp64
  control shows more steps help only the loud bytes. Gold ACDC uses 256 tokens per op; the graphs
  use 64 prompts per op.
- **Not done.** No CLT (§1.3: one MLP layer, with the reason measured). The tuned lens covers only
  the XOR depth scan, not all 6 ops of exp 11.

---

## 8. Reproduce
From `c4_release/`, with GPU 0. Total wall time was about 2.5 h on a shared machine.

```bash
python analysis/interp_sae/collect.py                     # only if /dev/shm/sae_corpus.pt is missing
python analysis/interp_transcoder/substrate.py            # vacuity check, R1 byte-exact, L2-wrap precision
python analysis/interp_transcoder/gold.py                 # zero-patch ACDC gold   -> results/gold_acdc.json
CUDA_VISIBLE_DEVICES=0 python analysis/interp_transcoder/sweep.py --part tc    # 432 TC runs  -> results/sweep_tc.json
CUDA_VISIBLE_DEVICES=0 python analysis/interp_transcoder/sweep.py --part sae   # 180 SAE runs -> results/sweep_sae.json
CUDA_VISIBLE_DEVICES=0 python analysis/interp_transcoder/tiny_units.py         # Q2       -> results/tiny_units.json
CUDA_VISIBLE_DEVICES=0 python analysis/interp_transcoder/long_schedule.py      # Q2 control -> results/long_schedule.json
CUDA_VISIBLE_DEVICES=0 python analysis/interp_transcoder/attribution.py        # Q4 + READ head -> results/attribution.json
CUDA_VISIBLE_DEVICES=0 python analysis/interp_transcoder/posthoc.py            # EQ split, encoding split -> results/posthoc.json
python analysis/interp_transcoder/tuned_lens.py           # Q5 -> results/tuned_lens.json
python analysis/interp_transcoder/summarize.py            # tables -> results/summary.json
```

All scripts are seeded (`PYTHONHASHSEED=0` was set for the reported runs). The corpus cache is
`/dev/shm/wave3_transcoder/corpus.pt`, rebuilt from `/dev/shm/sae_corpus.pt`. Run logs are in
`results/*.log`.
