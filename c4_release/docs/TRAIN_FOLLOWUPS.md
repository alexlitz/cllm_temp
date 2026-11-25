# Training follow-ups: 0.5B v4 SGD attractor, 0.5B unit-wise from random, fp32 rung 1

*[draft — AI-written, pending review]*

Branch `train/followups` (off `minflop-canonical` `8e3d3704`). Code:
`c4_release/c4_min/train_followups/`. Status words as in the proof ledger: **PROVEN** = a
completed exhaustive/Z3 run on the stated domain (job id given); **BATTERY** = sampled;
**measured** = an end-to-end run that finished. No canonical package weight was changed:
every variant below is rebuilt in memory, or written as a new sparse export under
`~/c4_runs/train_followups/`.

**Conditions.** One shared workstation (64 logical CPUs, load average 70–80 throughout from
other jobs). CPU only, 2–3 torch threads per process, at most 4 of this task's processes at
once. Every number is from a run that finished, unless it is marked otherwise.

## 0. Summary

@@SUMMARY@@

## 1. 0.5B: is v4 (order-free divide) an SGD attractor?

Script: `c4_min/train_followups/sgd_v4.py`. It is a thin wrapper over the v2 study
(`c4_min/_agent_05b_sgd_stable.py`, which imports the A5 harness
`c4_min/_agent_a5_canonical_basin.py` unchanged): the same gates, perturbation draws, CSR
execution and relative-coordinate AdamW (wd = 0) recovery. Only the build changes:

* **canonical v4** = `build(version=4)`, state dict `3528187f…` (913,351 non-zeros; hash
  checked on every run);
* **bounded_decode + v4** = v4 with the same two edits as the v2 variant (the 3 L23
  anchor-cancel units removed, final-norm gamma 0 on the 3 anchor channels): `edfd9839…`,
  913,339 non-zeros.

Gates (literal greedy AR loop, `input_ids` only): `divmod34` (the A5 gate: 30 DIV/MOD
programs + `mul_wrap`, `shr_sign`, `cmp_signed`; 6,089 emitted tokens) and **`full62`** =
divmod34 ∪ nodiv28 (the 14 two-operand ALU/compare ops on two operand pairs each): 62
programs, 11,017 teacher-forced positions.

### 1.1 Short answer

**No.** v4 removes the order dependence of the divide, but not its perturbation
sensitivity. On every DIV/MOD gate the v4 basin is the v2 basin, and AdamW recovery
diverges in one step, exactly as on v2.

* Static basin on divmod34 (one-ulp moves of a random fraction f of the non-zeros, 5
  seeds): **about 10 weights**, for canonical v4 and for bounded_decode + v4 alike — the
  same as v2 (A5) and v2 bounded_decode (FP32_DOOM_AND_SGD_05B_SECTION).
* **Every failing program in every perturbed run of bounded_decode + v4 is a DIV/MOD program** (`chained` is a DIV/MOD chain). One ulp on every
  one of the 202,593 non-divide FFN weights: 34/34. One ulp on the 50,414 divide FFN
  weights alone: 12 and 7 of 34.
* Recovery (relative AdamW, wd = 0, hinge margin loss) from 930 one-ulp weights (22/34)
  diverges at relative lr 1e-5 and 1e-6 in the first step.

### 1.2 Why: order-free is not perturbation-tolerant

The v4 order-free proof (`v4div-order-free` / `v4bdiv-order-free`, PROVEN) certifies that
every divide accumulator's terms are multiples of 2^e with Σ max|term| ≤ 2^(e+24), so every
summation order rounds nothing. That argument is about the *unperturbed* weights: a
one-ulp change to any weight of a divide unit moves its term off the 2^e grid, and the
divide has no stage that rounds an off-grid value back. Read from the proof's result file
(`analysis/rebuild_05b_v4_divide/order_free_v4_result.json`), 12 accumulator families even
use **93.7–99.9999 %** of the 2^24-grid range:

| accumulator | layers | Σ\|terms\| / 2^(e+24) |
|---|---|---|
| UH candidate selection (ch 619) | L5, L8, L11, L14, L17 | 0.999999 |
| MOD decoder (ch 126) | L21 | 0.996 |
| BORROW_15 bank (ch 141) | L3, L6, L9, L12, L15, L18 | 0.937 |

**But the near-limit rows are not what breaks first** (measured below: one ulp on the 3,546
weights of the units writing those rows costs 8–9 programs; one ulp on the other 46,868
divide weights costs 22–27). What breaks is the recurrence itself: the partial remainder
is carried as a float scalar and updated linearly every digit (`16·UL + … + a_digit`,
×16 per digit), and the integer-offset steps fire on exact integers (gate exactly 0 at
t = T − 1). An off-grid error anywhere in an early digit is multiplied through the later
digits and flips a step. That is the mechanism the v2 study found; v4 made the rounding
order-independent but kept the un-requantized linear recurrence.

**Measured attribution inside the divide** (bounded_decode + v4, divmod34, one ulp on every
weight of one band of the divide's units, 2 seeds; `bd4_mechdivband_ulp.json`):

| divide units in | non-zeros | passed (seed 0, 1) |
|---|---|---|
| L2 (operand setup) | 2,229 | 11, 9 |
| L3–L5 (digit stages) | 5,661 | 13, 13 |
| L6–L8 | 5,721 | 14, 13 |
| L9–L11 | 5,661 | 15, 14 |
| L12–L14 | 5,692 | 21, 18 |
| L15–L17 | 5,661 | 23, 25 |
| L18–L20 | 4,557 | 28, 30 |
| L21 (MOD decoder) | 4,080 | 30, 30 |
| L22 (MOD decoder, layer 2) | 11,152 | **34, 34** |

The damage falls monotonically with depth: an error injected in an early digit stage is
carried through every later digit (×16 each), one injected in the last stages is not. The
L22 decoder layer, whose rows are far from the grid limit, tolerates one ulp on all of its
11,152 weights.

**Near-limit rows vs the rest** (`bd4_mechdivtight_ulp.json`; "tight" = the divide units
writing ch 619 / 141 / 126, the rows at ≥ 0.93 of the grid range):

| divide units | non-zeros | f = 1 (all moved) | f = 0.1 (~10 % moved) |
|---|---|---|---|
| tight rows | 3,546 | 26, 25 | 25, 27 (351 / 369 moved) |
| all other divide units | 46,868 | **12, 7** | 13, 11 (4,707 / 4,666 moved) |



### 1.3 Static basin (A5 protocol; programs passing per seed)

**divmod34**, one-ulp mode (fraction f of non-zeros moved by one ulp):

| f | ~weights | v2 (A5 / FP32_DOOM_AND_SGD §3) | canonical v4 | bounded_decode + v4 |
|---|---|---|---|---|
| 1e-5 | 6–12 | 34 ×5 | **34 ×5** | **34 ×5** |
| 1e-4 | 77–97 | 34,33,34,33,31 (33.0) | 29,34,34,33,32 (32.4) | 29,34,34,33,32 (32.4) |
| 1e-3 | 894–939 | 32,29,32,26,19 (27.6) | 22,31,29,30,23 (27.0) | 22,31,29,30,23 (27.0) |
| 1e-2 | 9.1–9.2K | 13,7,0,12,5 (7.4) | 13,13,15,13,0 (10.8) | 13,13,15,13,12 (13.2) |

Width (largest f with every seed 34/34): **1e-5 for both v4 builds** (v2: 1e-5).

**full62** (bounded_decode + v4; the run's report key says `nodiv28` because the
62-program union goes through the n-program static path), one-ulp mode, passed per seed and
how many of the failures are DIV/MOD-gate programs:

| f | ~weights | passed | failing programs that are not in divmod34 |
|---|---|---|---|
| 1e-4 | 77–96 | 57, 62, 62, 61, 60 | **0** |
| 1e-3 | ~920 | 50, 59, 57, 58, 51 | **0** |
| 1e-2 | ~9.1K | 41, 41, 43, 41, 40 | **0** |
| 1e-1 | ~91K | 38, 36, 41, 39, 41 | **0** |
| 1 (every non-zero weight) | 913,339 | 37, 38, 35, 38, 36 | **0** |

So the bounded-decode property carries over to v4 unchanged: the 28 non-divide programs
survive one ulp on **every** weight; the gate is decided by the divide alone.

Multiplicative noise `w·(1 + σN)` on every weight (full62):

| σ | canonical v4: passed (of which non-divide / 28) | bounded_decode + v4: passed (non-divide / 28; DIV/MOD-gate / 34) |
|---|---|---|
| 1e-8 | 56, 53, 55, 56, 49 (28 ×5) | — |
| 1e-7 | **0 ×5** (0 ×5: the anchor decode breaks everything) | 41, 36, 37, 38, 39 (**28 ×5**; 13, 8, 9, 10, 11) |
| 1e-6 | — (stopped at zero) | 39, 37, 34, 41, 38 (**28 ×5**; 11, 9, 6, 13, 10) |
| 1e-5 | — | 39, 37, 33, 38, 36 (**28 ×5**; 11, 9, 5, 10, 8) |
| 1e-4 | — | 0, 2, 30, 0, 0 (0, 0, 26, 0, 0; 0, 2, 4, 0, 0) |
| 1e-3 | — | 0 ×5 |

Off the divide, bounded_decode + v4 reproduces the v2 bounded_decode basin (σ = 1e-5 on
every weight: v2 nodiv28 28 ×5, here 28 ×5; at 1e-4 v2 gave 27, 27, 0, 14, 0, here 0, 0,
26, 0, 0). On the divide programs there is **no** σ in the grid at which every seed
passes: already at σ = 1e-7 (relative noise of about one float32 ulp) only 8–13 of the 34
DIV/MOD-gate programs survive.

### 1.4 Mechanism classes, one ulp on every weight of one class (bounded_decode + v4, divmod34, 2 seeds)

| class | non-zeros | passed (seed 0, 1) | v2 bounded_decode (same protocol) |
|---|---|---|---|
| FFN units of the radix-16 DIV/MOD wiring | 50,414 | **12, 7** | 7, 8 (53,053 units) |
| every other FFN unit | 202,593 | **34, 34** | 34, 34 |
| attention q/k | 4,239 | 34, 34 | 34, 34 |
| attention v/o (exact 1.0 copies) | 1,009 | 10, 13 | 5, 10 |
| embedding anchor columns | 455,808 | 13, 8 | 7, 8 |
| embedding payload | 155,375 | 12, 11 | 7, 7 |
| RMSNorm gammas | 43,901 | 12, 10 | 9, 7 |

The non-divide FFN is untouched by one ulp on all of its 202,593 weights. Everything that
breaks the gate reaches it through the divide: its own weights, the exact v/o copies that
move its scalars, and the embedding/anchor values that become its operand bits (the
anchor and payload rows fail only DIV/MOD programs, as on v2).

### 1.5 Recovery (perturb, then relative AdamW, wd = 0, hinge margin m = half the W0 margin)

| build / gate | start | lr | result |
|---|---|---|---|
| bounded_decode + v4 / divmod34 | one ulp, f = 1e-3, seed 0 (930 weights; 22/34, 28 wrong positions) | 1e-5 | **diverges**: wrong 28 → 67 at step 1, gate 22 → 9 → 0; 10 steps, never returns |
| same | same | 1e-6 | **diverges**: wrong 28 → 68 at step 1 (loss 0.16 → 7,613) |
| bounded_decode + v4 / full62 | one ulp, f = 1e-4, seed 0 (96 weights; 57/62, 11 wrong positions, all in DIV/MOD programs) | 1e-5 | **diverges**: wrong 11 → 71 → 75 in 2 steps, gate 57 → 33; stopped |
| bounded_decode + v4 / full62 | σ = 1e-4 multiplicative, seed 0 (913,004 weights; 0/62, 313 wrong) | 1e-5 | wrong 313 → 267 → 264 → 280 in 3 steps, gate 0 → 1; stopped (no recovery) |

For contrast, v2 bounded_decode on the no-divide gate returned to 28/28 from 2 of 3 starts
at lr 1e-5 (FP32_DOOM_AND_SGD_05B_SECTION); here every start that includes the divide
diverges.

### 1.6 What would make it an attractor (design, not built)

The order-free proof itself gives the target: a divide whose accumulators keep a margin.
Every row used to ~100 % of the 2^24 grid must be split or re-scaled so that
Σ|terms| ≤ 2^(e+24−k) (k bits of headroom tolerate relative perturbations ≈ 2^(k−24)), and
the partial remainder must be re-quantized every digit (nibble one-hots or ±1.5 bit
patterns read by the bounded `2v·x − v²` LUT), so that an error shrinks per digit instead
of being carried ×16. The v2 study's recommendation stands; v4 is a prerequisite (order
independence), not the fix.


## 2. 0.5B from random, unit by unit

@@TASK2@@

## 3. llmvm-fp32 rung 1: the limb machine from random weights

@@TASK3@@

## 4. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

@@MATRIX@@

## 5. Reproduce

@@REPRO@@
