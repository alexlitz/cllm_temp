*[draft — AI-written, pending review]*

## (3) llmvm-qwen2.5-0.5b (v2): why the basin is thin, and a bounded-decode variant

Branch `feat/fp32-doom-and-sgd-05b`, based on `minflop-canonical` a07f1a1f (the v2 merge).
Script: `c4_min/_agent_05b_sgd_stable.py`. It imports the A5 harness
`c4_min/_agent_a5_canonical_basin.py` unchanged, so the gate, the perturbations and the CSR
execution are A5's. Each run writes a JSON and a log to `~/c4_runs/05b_sgd/`; the JSONs are copied into `analysis/sgd_05b/`. The canonical
v2 weights are rebuilt in memory and hash-checked (`8306321d…`, 915,996 non-zeros). No
package weight was changed.

**Conditions.** CPU only, 3 torch threads per process, on a shared box with load average
80–230 throughout. A gate run took 40 s when the box was idle and 5–15 min under that load. All
numbers are measured; nothing is projected.

### Two gates

* **divmod34**: the 34-program A5 gate (30 DIV/MOD programs plus `mul_wrap`, `shr_sign`,
  `cmp_signed`; 6,089 emitted tokens). This is the gate A5 reported.
* **nodiv28** (new): no DIV/MOD. Each of the 14 two-operand ALU/compare ops (ADD SUB MUL AND
  OR XOR SHL SHR EQ NE LT GT LE GE) runs on two fixed 32-bit operand pairs as
  `IMM a; PSH; IMM b; OP; HALT`. Expected AX comes from the reference interpreter. It covers
  fetch, decode, the stack store/load, the ALU and the 35-token emission. It does not cover
  the divide.

A program passes only if its whole literal-AR token stream is byte-exact.

### What makes the basin thin: mechanism attribution (measured)

In each row, every non-zero weight of one class moves by exactly one float32 ulp, in a random
direction, and everything else stays bit-identical. Two seeds per cell. "Non-div fails" says
whether any of the 3 non-divide programs inside divmod34 failed.

| class | non-zeros | canonical v2, divmod34 | non-div fails? | canonical, nodiv28 | **bounded_decode, divmod34** | non-div fails? | **bounded_decode, nodiv28** |
|---|---|---|---|---|---|---|---|
| 9 L23 anchor-cancel weights | 9 | 34, **1** | yes | 28, **0** | (removed) | — | (removed) |
| embedding: 3 anchor columns (2.5e7/1.7e7/8.4e6 for every token) | 455,808 | **0, 0** | yes | **0, 0** | 7, 8 | no | **28, 28** |
| embedding: payload (bit patterns, ONE, phases, markers) | 155,375 | 0, 1 | yes | 0, 14 | 7, 7 | no | **28, 28** |
| RMSNorm gammas (all 2^20) | 43,904 / 43,901 | **0, 0** | yes | **0, 0** | 9, 7 | no | **28, 28** |
| attention q/k | 4,243 | 34, 34 | — | | 34, 34 | — | |
| attention v/o (exact 1.0 copies) | 1,011 | 5, 10 | no | | 5, 10 | no | |
| FFN, phase-compensation splines | 49,514 | 34, 34 | — | | 34, 34 | — | |
| FFN, gate gain ≥ 2^16 (outside splines) | 46,418 | 19, 20 | no | | 19, 20 | no | |
| FFN, gate gain < 2^16 | 159,714 | 6, 7 | no | | 6, 7 | no | |
| FFN units added by the radix-16 DIV/MOD wiring | 53,053 | | | | **7, 8** | no | |
| every other FFN unit | 202,593 | | | | **34, 34** | — | |

Empty cells were not run.

The thin basin has two separate causes.

1. **The decode path, i.e. the RMSNorm anchor trick at the final norm.** Each residual vector
   carries three anchors (24·2^20, 16·2^20, 8·2^20) so that every RMSNorm is an exact
   identity. Nine L23 weights cancel the anchors before the final norm. The tied LM head
   multiplies the anchor channels by 2.5e7 for every vocabulary row, and the final norm
   rescales the small payload by 2^20/rms. The result is logits around 1e13 with a minimum
   teacher-forced gap of **6,510,864**.
   * A one-ulp error in any cancel weight or anchor leaves a residue of about 1–2 in an
     anchor channel. That residue becomes a near-uniform logit offset whose fp32 rounding is
     about 1e6 per token, the same size as the margins.
   * The non-divide programs fail too: canonical nodiv28 is 0/28 under one-ulp moves of the
     anchor columns or gammas, and 0/28 in one seed from the **9** cancel weights alone.
2. **The radix-16 divide.** `divide_radix16_feasibility.stage1/2/3` carries the partial
   remainder (UL/UH) as a single float scalar at scale 2^-20. Each digit computes it linearly
   as `16·UL + 16·2^16·BORROW − 2^16·NEXT_LOW + a_digit`, with no re-quantization. Any
   relative error is multiplied by 16 per digit over up to 8 digits. That arithmetic was
   derived from the code; the measurements are:
   * One-ulp moves of only the divide's units: 7–8/34.
   * One-ulp moves of the 202,593 other FFN weights: 34/34.
   * Exact 1.0 attention v/o copies that carry those scalars: 5–10/34.
   * **Every failure under every class in the bounded-decode variant is a DIV/MOD
     program.**
   * Large gate gain on its own is not the problem. The radix-16 step units at 2^29 and
     2^45, and the 1e7–1e9 spline gains, are more tolerant (19–20/34 and 34/34) than the
     gain-40 linear transport units (6–7/34).

### The variant that was built: `bounded_decode` (sha256 `61549bec…`, 915,984 non-zeros)

* Built from canonical v2 in memory with two changes:
  * The 3 L23 anchor-cancel SwiGLU units (9 weights) are removed.
  * The final-norm gamma is set to 0 on the 3 anchor channels.
* Effect:
  * The anchors stay in the residual up to the final norm, which is then the same exact
    identity (rms = gamma = 2^20) as the other 48 norms.
  * The logits become E·x over the payload channels: the ±1.5 byte bit patterns read
    against the computed ±4 bit band, i.e. the bounded `2v·x − v²` readout.
  * The minimum teacher-forced margin goes from 6,510,864 (on ~1e13 logits) to **5.0**.
* Zeros are not parameters in this protocol, so the removed entries stay removed.
* Unchanged: stock Qwen2.5-0.5B shape, causal attention, `input_ids` only, 35-token frame.
* Gates: divmod34 **34/34**, nodiv28 **28/28** (CSR CPU execution, literal AR loop). The 88
  corpus was not run on the variant.

### Static basin (A5 protocol, 5 seeds; "all" = every seed passes everything)

**divmod34**, fraction f of non-zeros moved by one ulp (weights moved ≈ f·916K):

| f | ~weights | canonical v2 (per seed) | bounded_decode (per seed) |
|---|---|---|---|
| 1e-6 | 0 | 34 ×5 | — |
| 1e-5 | 7–12 | **34 ×5** | **34 ×5** |
| 1e-4 | 76–100 | 34,33,34,33,31 (mean 33.0) | identical |
| 1e-3 | 906–941 | 32,29,32,26,19 (27.6) | identical |
| 1e-2 | 9.1–9.3K | 13,7,0,12,5 (7.4) | 13,7,11,12,10 (10.6) |

Static basin on divmod34: **~10 one-ulp weights for both builds**, unchanged from A5's v1
figure. The divide binds this gate, and bounded_decode does not touch the divide.

**nodiv28**, same protocol (per-seed counts of 28):

| f (ulp mode) | ~weights | canonical v2 | **bounded_decode** |
|---|---|---|---|
| 1e-4 | 76–100 | 28 ×5 | 28 ×5 |
| 1e-3 | ~930 | 28 ×5 | 28 ×5 |
| 1e-2 | ~9.2K | 28,28,0,28,12 | **28 ×5** |
| 1e-1 | ~92K | **0 ×5** | **28 ×5** |
| 1 (every non-zero weight) | 915,984 | — | **28 ×5** |

| σ (multiplicative w·(1+σN), every weight) | canonical v2 | **bounded_decode** |
|---|---|---|
| 1e-7 | **0 ×5** | 28 ×5 |
| 1e-6 | — (stopped at zero) | 28 ×5 |
| 1e-5 | — | **28 ×5** |
| 1e-4 | — | 27, 27, 0, 14, 0 (mean 13.6) |

Off the divide, the bounded decode changes the result qualitatively:
* **Canonical:** below σ = 1e-7 relative, and 0/28 when 10% of the weights move by one ulp.
* **bounded_decode:** **static basin σ = 1e-5 relative on every weight**, and byte-exact
  with every one of its 915,984 non-zero weights moved by one ulp.
* For comparison, SGD_FULLISA's read-out machine holds 3e-4 to 5e-4. The 0.5B slice is still
  about 30× narrower.

### Recovery (perturb, then AdamW with wd = 0 on the hinge margin loss; gradient on the non-zero support)

* **Optimizer.** The weights span 3e-18 … 3.5e13. AdamW therefore runs in relative
  coordinates: w = w_p·exp(θ), θ starts at 0, and lr is the per-weight relative step. This
  choice is stated because a raw-weight lr has no meaning at this dynamic range.
* **Loss.** The hinge margin m is half the unperturbed minimum margin, over every
  teacher-forced position of the gate.

| build / gate | start point | lr | result |
|---|---|---|---|
| bounded_decode / divmod34 | ulp f=1e-3 seed 0 (941 weights, 32/34, 3 wrong positions) | 1e-4 | **diverges at step 1**: loss 0.0123 → 13,680, wrong 3 → 130; Adam moved 25,130 weights |
| bounded_decode / divmod34 | same | 1e-7 | **diverges at step 1**: loss 0.0123 → 1,479, wrong 62 |
| bounded_decode / nodiv28 | σ=1e-4 multiplicative seed 0 (27/28, 2 wrong positions) | 1e-3 | diverges at step 1: loss 0.0050 → 1.95, wrong 173 |
| bounded_decode / nodiv28 | same | 1e-4 | diverges at step 1: loss 0.0050 → 0.66, wrong 64 |
| bounded_decode / nodiv28 | same | **1e-5** | **recovers: step 2 → wrong 0, gate 28/28** (loss 0.0050 → 0.0068 → 0.00045) |
| bounded_decode / nodiv28 | σ=1e-4 seed 1 (27/28, 1 wrong) | **1e-5** | **recovers: step 2 → loss 0, min margin 3.25, gate 28/28** |
| bounded_decode / nodiv28 | σ=1e-4 seed 2 (**0/28**, 33 wrong) | 1e-5 | no recovery in 5 steps (wrong 33 → 56, gate 0); stopped |
| bounded_decode / nodiv28 | σ=1e-4 seed 0 | 1e-6 | REC_1e-6 |
| canonical / nodiv28 | σ=1e-4 seed 0 (0/28, 4,928 of 4,928 positions wrong, loss 2.8e11) | 1e-5 | no recovery in 3 steps (all positions still wrong); stopped |

On nodiv28, the bounded-decode slice is a working attractor just outside its basin:
* From two starts with 1–2 wrong positions, AdamW at relative lr 1e-5 returned to 28/28 in
  2 steps.
* lr ≥ 1e-4 diverges.
* A start at 0/28 (33 wrong positions) did not return within 5 steps.
* This is 3 starts; it is not a rate over many trials.

On the divmod34 gate, any Adam step diverges, even at a relative step of 1e-7, which is
about one ulp on every weight with a non-zero gradient. This matches the static result
that one ulp on the divide's weights breaks 26 of 34 programs. A5's one-ulp greedy
coordinate descent on v1 also diverged.

### Verdict and what it would take

* **Canonical v2 is not an SGD attractor.**
  * Its static basin is about ten one-ulp weight changes on divmod34.
  * Its non-divide part fails at σ = 1e-7 multiplicative.
  * Every recovery run diverges in one step.
* **Two constructions cause this.**
  * The anchor-cancel decode, which the bounded_decode variant fixes.
  * The linear float remainder recurrence of the radix-16 divide, which is not fixed here.
* **bounded_decode** is byte-exact on both gates. It removes the decode cause:
  * With the divide excluded (nodiv28), it holds σ = 1e-5 multiplicative noise on all
    weights and one ulp on every weight. Canonical is 0/28 at σ = 1e-7.
  * It returns to 28/28 under AdamW (lr 1e-5, wd = 0) from 2 of the 3 starts tried just
    outside that basin.
  * It removes every non-divide failure from every one-ulp class test.
  * It does not change the divmod34 basin.
* **To make the 0.5B an attractor**, still to do (design, not built):
  1. Rebuild the divide so the remainder is re-quantized every digit. Carry it as nibble
     one-hots or ±1.5 bit patterns and use a bounded LUT or comparator per digit (the
     #910 `2v·x − v²` read-out), so that an error shrinks instead of being multiplied by 16.
     The present 18 divide layers (L2–L23) have no spare layer for a separate snap stage,
     so this means re-laying-out the divide, not patching it.
  2. Remove exact-scalar transport. Attention v/o copies and gain-32 "linear" units that
     move remainder scalars at 2^-20 scale should carry bounded bit patterns instead.
  3. Re-measure the A5 static and recovery protocol at the SGD_FULLISA scale (σ grid
     1e-5 … 1e-2), with private lanes for the rebuilt units and wd = 0.
* **Not done**:
  * the 88-program corpus on the variant;
  * per-layer attribution on the variant;
  * GPU execution;
  * cross-backend checks of the variant (summation-order sensitivity was measured for
    canonical only, in A5 and REBUILD_05B_V2).

### Files

* `c4_min/_agent_05b_sgd_stable.py`: builds, nodiv28 gate, mechanism classes (`--mech-split
  gain|divide`), static sweep for any gate, relative-AdamW recovery.
* `analysis/sgd_05b/` (copies of `~/c4_runs/05b_sgd/`):
  * `v2_static_ulp.json`, `bd_static_ulp.json`;
  * `v2_mech3_ulp.json`, `bd_mech3_ulp.json`, `bd_mechdiv_ulp.json`;
  * `canonical_nodiv_mech.json`, `bounded_decode_nodiv_mech.json`;
  * `v2_nodiv_static_ulp.json`, `bd_nodiv_static_ulp.json`;
  * `canonical_nodiv_static_elem.json`, `bounded_decode_nodiv_static_elem.json`;
  * `canonical_margins.json`, `bounded_decode_margins.json`;
  * `bd_recover_lr1e-4.json`, `bd_recover_lr1e-7.json`, `bd_nodiv_recover_e1e-4_lr*.json`.

### Proposed FEATURE_MATRIX text (0.5B column, SGD-stable row)

> **Measured, not stable (v2).**
> * Static basin on the 34-program divmod gate: about 10 one-ulp weight changes.
> * Attribution, one ulp per class: (i) the anchor-cancel decode, where 9 L23 weights or the
>   2.5e7 embedding anchors break every program; (ii) the radix-16 divide's linear float
>   remainder (×16 per digit), where its 53K weights give 7/34 and the other 203K FFN
>   weights give 34/34.
> * Variant `bounded_decode` (61549bec, final-norm gamma 0 on the anchors, cancel units
>   removed; min logit margin 5 instead of 6.5e6) is byte-exact 34/34 and 28/28.
>   * Off the divide (28-program no-DIV gate), its static basin is σ = 1e-5 relative, and it
>     survives one ulp on all 916K weights. Canonical is 0/28 at 1e-7.
>   * AdamW at lr 1e-5 recovers 2 of 3 starts in 2 steps.
>   * The divmod basin is unchanged.
>   * Recovery on the divmod gate (relative AdamW, wd = 0) diverges in one step at
>     lr 1e-4 … 1e-7.
> * An attractor needs a re-quantizing divide (not built).
> * `docs/FP32_DOOM_AND_SGD.md` §3.
