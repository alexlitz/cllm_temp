# TRANSFER_TO_TRAINED.md — running the min-flop interpretability battery on NATURALLY TRAINED transformers

The bridge experiment: the interpretability techniques validated on our hand-built
ground-truth min-flop machine, run unchanged on trained networks, scored by the
bar that matters — **behavioral validation** (a mechanism claim counts only if an
intervention predicted by the claim produced the predicted change). Everything
below comes from real runs; every command is shown.

Worktree: `.wt-trained/c4_release`, branch `task-trained`. Code:
`transfer_trained/`. Env: `PYTHONHASHSEED=0`, cuda:0 (2-layer adder) /
cuda:1 (Pythia-14M).

---

## 0. Subjects

### (1) Addition transformer — trained fresh this session

The user's published "Minimal Transformer for 10-digit Addition" work
(`~/Documents/misc/personal_coding/ten-digit-tiny/`) was located but contains
**no trained checkpoint**: it is hand-compiled RASP weights (559 nonzero
params, weights set by construction, "Training: NONE") plus JAX training
scripts with no saved params. Per the brief, a fresh model was trained.

- Format: `a0..a9 + b0..b9 = r0..r10`, digits LSB-first (reversed),
  vocab 12 (`0-9 + =`), seq len 33.
- Model: 2 layers, d=128, 4 heads/layer, FFN 4x, learned pos-emb, causal.
  404,096 params. `transfer_trained/train_addition.py` (~10 min, AdamW 3e-4,
  loss reaches 0.0000).

```
cd transfer_trained && PYTHONHASHSEED=0 python train_addition.py
# FINAL heldout-5000 exact-match acc: 5000/5000 = 1.0000   (adder.pt)
```

Accuracy gate passed: **100% exact-match on 5,000 held-out random pairs**
(greedy autoregressive decode, unseen operands). No analysis below was run
before this gate. (Two debugging notes, for honesty: PyTorch 2.10's SDPA
produces NaNs with a *boolean* causal mask at T=33 — fixed by using a float
-inf mask; and an earlier eval loop undercounted its denominator — fixed;
both are in git history.)

### (2) Pythia-14M (public, naturally trained) on addition

From HF cache. Zero/few-shot prompting, its own tokenizer, natural format
`A+B=`. Behavioral result first:

```
CUDA_VISIBLE_DEVICES=1 python pythia.py behav
# 1-digit: exact 0/500 = 0.000, digit-acc 0.000
# 2-digit: exact 0/500 = 0.000, digit-acc 0.030
# 3-digit: exact 0/500 = 0.000, digit-acc 0.030
```

Pythia-14M **cannot do the task** (0%). This makes it the perfect contrast
case: what does "probing finds structure" mean when the behavior is absent?

---

## 1. The battery (2-layer adder, primary)

All from `PYTHONHASHSEED=0 python battery.py all` → `battery_all.json`,
`battery_log.txt`.

### 1.1 Algorithm-state probing (linear + MLP probes, held-out)

Probe the residual stream at the token predicting answer digit r_k, for the
algorithm's intermediates: carry-in c_k, operand digits a_k, b_k. Split is
STRICT: probes train on answer positions k=0-4 (and 8k samples), eval on
k=5-10 (and 4k different samples). Control = identical probe on
shuffled labels. (train_addition answer positions k=0..10.)

| layer (residual) | carry_in linear | carry_in MLP | digit_a linear | digit_b linear |
|---|---|---|---|---|
| L0 (post-embed)  | 0.694 (ctrl .43) | 0.659 | 0.098 (ctrl .10) | 0.067 (ctrl .07) |
| L1 (post-L1)     | 0.701 (ctrl .45) | 0.700 | 0.417 (ctrl .10) | 0.345 (ctrl .07) |
| L2 (post-L2)     | **0.967** (ctrl .43) | **0.983** | 0.500 (ctrl .09) | 0.458 (ctrl .09) |

Carry is decodable far above control at every depth, hitting ~0.97-0.98
LINEARLY only at the last layer. Operand digits are decodable only partially
(0.35-0.50) — and never fully, i.e., digits live (partly) in a nonlinear /
distributed form, while the carry bit — a 1-bit quantity the model must
transport across positions — converges to an almost linearly-available
feature.

### 1.2 Activation patching — BEHAVIORAL VALIDATION

Two tests:

**(a) Natural intervention vs carry-model prediction.** Swap one operand
digit a_k between two prompts; predict the set of changed output digits
exactly (digit k always; j>k iff the carry chain propagates through 9s).

```
carry-model prediction of output-change sets: 300/300 exact agreements
```

**(b) Layer-resolved patching.** Patch the single operand-token residual
(from the modified prompt) into the clean run at one layer entry; does the
model then emit the *modified* prompt's answer?

```
patch operand-digit token at L0: answer matches patched truth 0/180
patch operand-digit token at L1: answer matches patched truth 150/180
patch operand-digit token at L2: answer matches patched truth 180/180
```

The mechanism claim "operand information is read out between L1 and L2; the
carry computation completes in L2" is confirmed by intervention: patching at
L2 flips behavior to the patched prompt 100%, at L0 0%. Combined with (a):
**the carry story is behaviorally validated**, not just probe-correlated.

### 1.3 Attention-role analysis (stability across inputs)

Every head at every answer-predicting position: where does it attend
(argmax)? All 8 heads attend to operand positions; per-input argmax is
operand-position for 100% of inputs in 5/8 heads (0.75-1.00 in the rest).
Roles are stable across inputs — consistent with a learned alignment
("attend to the two operand digits of my column") rather than input-specific
pattern matching. (On the min-flop machine this is true by construction via
address-CAM heads; here it is an empirical finding, stable but head-level,
i.e. no single "carry head" — roles are shared across the 4 heads of a
layer.)

### 1.4 Logit-lens depth scan

Per-answer-digit accuracy of `unembed(lnf(residual))` per layer (answer
available vs state available):

```
L0: [.11 .10 .10 .11 .09 .09 .09 .11 .09 .08 .55]   (chance ~.10; last col = final carry mostly 0)
L1: [.19 .22 .24 .24 .25 .25 .23 .31 .35 .43 .91]
L2: [1.00 × 11]
```

Gap analysis: **state-available ≠ answer-available**. Carry is ~0.70 decodable
at L1 but answers only 19-43% linearly readable at L1 → the answer is
assembled in L2 (post-attention readout of operands + carry), matching the
patching result exactly (L2 patch 100%).

### 1.5 Small SAE (budget item) on the best layer (post-L2 residual)

`SAE_LAYER=2 python sae.py`: tied 128→256 dictionary, L1 0.05, 4000 steps.
Recon MSE 0.28 vs raw variance 215 (reconstruction fine). Carry alignment of
individual dictionary features (AUC of feature activation vs carry=1):

```
top features: f154 AUC=0.783, f112 AUC=0.228, f166 AUC=0.663, ...
```

**No monosemantic carry feature** (best AUC 0.78, vs 0.97 for a plain linear
probe on the same activations). The carry bit exists as a linear direction in
the residual stream but is NOT isolated by dictionary learning into a single
interpretable unit — it is spread across several weakly-aligned features.

---

## 2. The battery on Pythia-14M (secondary, task NOT learned)

`CUDA_VISIBLE_DEVICES=1 python pythia.py probe` (linear probes at the `=`
position, 3-digit problems, held-out half):

| layer | carry_out(ones) | a_ones | b_ones |
|---|---|---|---|
| L0 | 0.531 (ctrl .53) | 0.106 | 0.112 |
| L2 | 0.696 (ctrl .54) | 0.243 | 0.426 |
| L4 | 0.782 (ctrl .54) | 0.427 | 0.718 |
| L6 (last) | 0.785 (ctrl .51) | 0.451 | 0.711 |

Operand digits are substantially linearly decodable (b_ones 0.72 ≫ ctrl 0.10)
even though the model gets **0% of additions right**. This is the cleanest
possible demonstration of why probing alone is not evidence of mechanism:
the inputs are represented, the algorithm is absent. Behavioral validation
(interventions) is the only bar that separates these cases.

---

## 3. TRANSFER SCORECARD

On the min-flop machine (waves 1-2 framing): every technique trivially
"succeeds" because the ground truth is authored — probes recover exactly the
baked state bits (100%), interventions are byte-exact by construction (a
patched CAM head changes exactly the addressed bytes), attention roles are
the declared head specs, logit lens = the OUTPUT band at the exact layer,
and "features" are the FFN rules themselves. The table scores what SURVIVES
that scaffolding being removed.

| Technique | min-flop (hand-built) | trained adder (100% acc) | Pythia-14M (0% acc) |
|---|---|---|---|
| Algorithm-state probing | exact by construction | **worked, validated**: carry 0.97-0.98 linear at L2, 0.70 above ctrl even at L0; operands only 0.35-0.50 (partial) | plausible-unconfirmed: digits 0.72 decodable, behavior absent |
| Activation patching | byte-exact by construction | **worked**: 300/300 natural change-sets match carry model; layer-patch L0 0% → L2 100% localizes readout | not applicable (no behavior to patch toward) |
| Attention roles | declared CAM head specs | worked (stability 0.75-1.00 per-head operand-argmax), but head-level only — no dedicated carry head | (not run — meaningless without behavior) |
| Logit lens | exact at the authored layer | **worked with a gap**: answer linearly available only at L2; L1 has carry state (0.70) but not answer (≤0.43) — state/answer gap measured | n/a |
| SAE feature↔state | features ARE the rules | **failed**: best carry feature AUC 0.78 vs linear probe 0.97 — direction exists, dictionary doesn't isolate it | n/a |

## 4. Honest gap analysis — why each technique degrades off the hand-built machine

1. **Probing**: on the min-flop machine the state bits are *stored*
   (one-hot bands, register_residual_band dims). In a trained net, decodability
   is graded and depends on representation format: the 1-bit carry becomes
   almost-linear because it must be robustly transported; 10-class operand
   digits stay half-linear because the model computes WITH them nonlinearly
   (sum-mod-10 in FFN) rather than storing them. Probing measures
   *availability*, not *use* — Pythia's 0.72 digit probes with 0% behavior is
   the cautionary result.
2. **Patching**: transfers BEST — it asks a behavioral question and got a
   sharp answer (0% / 83% / 100% across three layers) that cross-validates
   the probing depth and the logit-lens gap. This is the one technique whose
   min-flop "byte-exact intervention" spirit survives unchanged, because it
   never assumed anything about the representation format.
3. **Attention roles**: transfer is weaker than the min-flop's declared-CAM
   picture. Trained heads are redundant/mixed (4 heads sharing one role,
   per-input argmax 0.75-1.00, not 1.00): the "which head does what" story
   that is exact on the hand-built machine becomes statistical on a trained
   one.
4. **Logit lens**: on min-flop the OUTPUT band IS the answer at one authored
   layer. In the trained net the answer exists in logits only after the last
   layer; intermediate state (carry) is probe-visible but not lens-visible —
   i.e., the technique measures *format* (linear-to-unembed), not *presence*.
5. **SAE**: the biggest degradation. Hand-built FFN rules are monosemantic
   by construction; the trained net's carry lives in a distributed linear
   direction that a small SAE splits across many weak features (AUC 0.78).
   Not superposition of many tasks here — the task is single — but
   distributed coding within one task, which dictionary learning at this
   scale does not recover.

**Bottom line**: interventions transfer cleanly (and cross-validate the other
four); probes transfer as *necessary* evidence; representation-format
techniques (attention-role identity, logit lens, SAE monosemanticity) lose
the exactness the hand-built machine guarantees. The min-flop machine is not
"too easy" for the battery — it is too easy specifically for the three
format-claiming techniques, and the bar that fixes this is the one we
brought from it: behavioral validation.

## Reproduce

```
cd transfer_trained
PYTHONHASHSEED=0 python train_addition.py        # ~10 min, saves adder.pt
PYTHONHASHSEED=0 python battery.py all           # battery_all.json + battery_log.txt
SAE_LAYER=2 PYTHONHASHSEED=0 python sae.py       # sae_aucs.json
CUDA_VISIBLE_DEVICES=1 python pythia.py behav    # pythia_results.json
CUDA_VISIBLE_DEVICES=1 python pythia.py probe
```
