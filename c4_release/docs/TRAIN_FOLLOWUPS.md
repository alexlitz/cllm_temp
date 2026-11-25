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

| task | result |
|---|---|
| (1) 0.5B v4 SGD attractor | **No, on any gate that contains DIV/MOD.** Static basin on divmod34 is ~10 one-ulp weights for v4 and for bounded_decode + v4, the same as v2. Every failure of bounded_decode + v4 is a DIV/MOD program. With 202,593 non-divide FFN weights moved one ulp each: 34/34. With the 50,414 divide weights moved: 12 and 7 of 34. AdamW recovery (relative lr 1e-5 and 1e-6, wd 0) diverges in one step from every start that includes the divide. Off the divide, bounded_decode + v4 keeps the v2 bounded-decode basin: the 28 non-divide programs survive one ulp on all 913,339 weights and σ = 1e-5 relative noise on every weight. Cause (measured by layer band): the divide's linear float remainder recurrence (×16 per digit, no re-quantization). v4 made it order-free but not perturbation-tolerant. Early digit stages break the most programs. |
| (2) 0.5B unit-wise from random | **Partial, not a machine.** 11,611 of 24,352 constrained FFN units (47.7 %) are bit-exact on their observed domain: 8,972 equal the canonical values, 2,639 are other solutions. After one CEGIS round on L19–L23 the count is 11,781 of 24,448 (48.2 %). No layer reaches 100 %; L21 reaches 95 %, L10 92 %. SGD alone made 0 units exact; the codebook snap-and-refit did all of it. Attention: v/o exact in 7 of 8 groups, q/k exact in 0 of 8. Composed: `trained` gets 0/62 and 0/88. `diag` (trained exact units, canonical elsewhere) gets 55/62 and 87/88. All 8 of its failures are DIV/MOD programs, caused by units that are exact locally but wrong globally. The existing divide proofs REFUTE the trained divide units (order_free, ses_z3, decoders). One CEGIS round from the decoder counterexamples added 167 exact units in L19 and moved the counterexample to a neighbouring point. |
| (3) fp32 rung 1 | **Yes, with the routing sparsity given (2 seeds).** All 10 units are exact from random on both seeds. The fp32 divide is bit-serial, so the fp64 rung's failing reciprocal unit does not exist here. Composed step: 20,000/20,000 held-out steps per seed (BATTERY). Full corpus: **1096/1096 programs, 84,908/84,908 steps** in lockstep with the shipped llmvm-fp32. **18/18 unit lemmas PROVEN** on the trained weights (`tfu-fp32-masked-seed{0,1}-unit-*`). The composed-step Z3 theorem was not re-run for fp32. Dense routing diverged. |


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
| same | same | 1e-6 | **diverges**: wrong 28 → 68 at step 1 (loss 0.16 → 7,613), 65–68 wrong through step 3, gate 11 at step 2; stopped |
| bounded_decode + v4 / full62 | one ulp, f = 1e-4, seed 0 (96 weights; 57/62, 11 wrong positions, all in DIV/MOD programs) | 1e-5 | **diverges**: wrong 11 → 71 → 75 in 2 steps, gate 57 → 33; stopped |
| bounded_decode + v4 / full62 | σ = 1e-4 multiplicative, seed 0 (913,004 weights; 0/62, 313 wrong) | 1e-5 | wrong 313 → 267 → 264 → 280 in 3 steps, gate 0 → 1; stopped (no recovery) |

For contrast, v2 bounded_decode on the no-divide gate returned to 28/28 from 2 of 3 starts
at lr 1e-5 (FP32_DOOM_AND_SGD_05B_SECTION); here every start that includes the divide
diverges.

### 1.6 What would make it an attractor (design, not built)

The measurements point at the recurrence, not at the headroom. One ulp on the 3,546
weights of the near-limit rows costs 8–9 programs; one ulp on the rest of the divide
costs 22–27; the damage falls with digit depth. The partial remainder must therefore be
**re-quantized every digit**: carry it as nibble one-hots or ±1.5 bit patterns, read by
the bounded `2v·x − v²` LUT, so that an off-grid error shrinks per digit instead of being
carried ×16. Headroom on the near-limit accumulators (Σ|terms| ≤ 2^(e+24−k) instead of
≈ 2^(e+24)) is the second requirement, so that the order-free argument survives a
relative perturbation of about 2^(k−24). The v2 study's recommendation stands. v4 is a
prerequisite (order independence), not the fix.


## 2. 0.5B from random, unit by unit

Code: `c4_min/train_followups/unitwise05b*.py` (`unitwise05b.py` collect,
`unitwise05b_train.py` FFN units, `unitwise05b_attn.py` attention groups,
`unitwise05b_compose.py` compose + gate, `unitwise05b_divproof.py` divide-proof CEGIS,
`unitwise05b_report.py`). Per-layer results: `results/u05b/layer{L}.json`,
`attn_L{L}.json`, `report.json`, `gate_*.json`.

### 2.1 Setup

**Units.** An FFN unit is one SwiGLU hidden neuron of the v4 construction (`3528187f`): its
gate row, up row and down column, **restricted to the construction's non-zero positions**
(the sparsity is given; the values are not). 29,553 units in 24 layers (units with a
non-zero gate, up and down entry; 253K FFN non-zeros). An attention unit is one kv group of
one layer: its query heads' q rows, the group's shared k rows (GQA), v rows and the heads'
o columns. Embeddings and norms were not trained (see 2.6).

**Initialisation.** Every trained position `w = sinh(u)`, `u ~ N(0, 1)` (seeded), as rung 1.

**Local data ("domain").** One teacher-forced pass of the canonical v4 weights (lean CSR
runner) over **412 domain programs** (287 random ALU / straight-line / loop programs on
random 32-bit operands, own RNG stream; 125 programs of the 1,096 corpus that are not in
the corpus-88 sample; ≤ 2,500 tokens each; 205,631 tokens). At every layer the MLP input
`rms(x, ln2)` is recorded, and for every read set (the union of a unit's gate and up
columns; 9,569 distinct read sets) **every distinct input vector** is kept, first-seen,
capped at 4,096 per read set (803 of the 9,569 read sets hit the cap, mostly the
position-dependent phase lanes). This is the observed domain, not an exhaustive
enumeration of reachable inputs: the 32-bit operand space and the 32,767 positions are
not enumerable per unit, so the composed gate on held-out programs is the test of
coverage. **No gate program is a domain program** (gates: corpus-88, divmod34, nodiv28).

**Local exact check (CEGIS).** On every point of the unit's domain, the trained unit's
fp32 contribution `d_c · silu(g·x) · (u·x)` must equal the canonical unit's **bit for bit**
on every lane c it writes (±0 equal). Bit-equal contributions on the reached inputs make
the composed forward identical to the canonical one on those inputs.

**Training per unit (all units of a layer in one vectorised problem; units are
independent given the canonical inputs).**
1. *Continuous SGD*: Adam on the per-unit relative squared error of the contribution
   (1,300 steps: lr 0.05 / 0.005 / log-residual polish at 0.01), on a sample of ≤ 192
   domain rows (¼ the most active rows, ¾ random). fp64 latents.
2. *Snap-and-refit to the construction's value codebook* (the distinct non-zero values of
   that layer's gate / up / down tensor; sizes in the table). Four closed-form refits are
   tried in order, each followed by the exact check on the full domain:
   (a) **null-space search**: in the saturated (ReLU) limit the rows where the unit fires
   give linear equations for the gate; the trained gate is projected to their solution
   set `g₀ + N t`; a gauge scan maps the determined entries onto codebook values (scored
   jointly with the (u, d) factors they imply) and, for a 1-dim null space, every
   codebook value of the most free entry is tried; (u, d) are then refit by least squares
   and snapped the same way;
   (b) **silu inversion**: (u, d) are fixed to codebook values first (their gauge is set by
   the codebooks alone); then the gate pre-activation of every row with a non-zero output
   — including the tiny silu(z < 0) leaks of OFF rows — is recovered by inverting silu,
   and g is their least-squares solution, snapped;
   (c) alternating least squares + gauge snap; (d) plain nearest-codebook snap with
   alternatives.
   Failing points join the sample (CEGIS) and a second restart (fresh N(0,1) draw) is run
   for the units still failing.
3. The divide units of the composed model are written in the units-file format of the v4
   divide proof, and `order_free.py`, `ses_z3.py` and `decoders.py` are re-run on them on
   the queue. Their counterexamples become programs whose teacher rows join the domain,
   and the affected layers are retrained (§2.5).

Budgets (honest scope): L1, L2, L4–L6, L8, L10, L12–L14, L16–L21 and L23 used check budgets
of 64 / 48 / 48 per unit for (a) / (b) / (d). L0, L3, L7, L9, L11, L15 and L22 started after
the budgets were cut to 24 / 16 / 16 for wall time. A
MILP codebook assignment (`--milp`, HiGHS) was tried on 6 previously failing L20 units:
0/6 exact at ~25 s per unit; it is not used.

### 2.2 FFN units: how many reach exact (all 24 layers, measured)

The table is round 0 (`results/u05b/report_r0.json`). After the CEGIS round of §2.5
(L19–L23 only), the totals are 11,781 exact of 24,448 constrained (48.2 %), with 9,143 equal
to the canonical values (`report_r1.json`). L19 goes from 325 to 492, L22 to 1,773 and L23
to 455.

**11,611 of the 24,352 constrained FFN units (47.7 %) reach their local exact check**;
8,972 of them land on the canonical values bit for bit, 2,639 on a different solution that
is bit-exact on the observed domain. 5,201 further units are UNCONSTRAINED (their
canonical contribution is 0 on every observed input — 1,014 of L0's and 1,024 of L9's
are phase-compensation spline units that only act at positions beyond the ≤ 2,500-token
domain programs; 918 in L11). **No layer reaches 100 %.** The continuous SGD phase alone
made **0** units exact in any layer (`exact_without_snap` false everywhere); every exact
unit came out of the codebook snap-and-refit stage, as in rung 1.

| layer | units | unconstrained | constrained | exact | = canonical | other exact | codebook g/u/d | main failure classes (constrained, not exact) |
|---|---|---|---|---|---|---|---|---|
| L0 | 1,349 | 1,014 | 335 | 239 | 239 | 0 | 2516/1/20705 | gate free=0 69, gate free>=2 10, gate free=1 8 |
| L1 | 205 | 0 | 205 | 189 | 189 | 0 | 7/1/4 | never fired 15, gate free>=2 1 |
| L2 | 427 | 31 | 396 | 42 | 40 | 2 | 45/5/32 | gate free>=2 271, gate free=0,up reads>1 60, never fired 22 |
| L3 | 4,101 | 203 | 3,898 | 397 | 254 | 143 | 67/5/5 | gate free>=2 2288, diverged 484, never fired 431 |
| L4 | 1,902 | 192 | 1,710 | 691 | 488 | 203 | 58/7/7 | gate free>=2 502, diverged 219, gate free=1,up reads>1 152 |
| L5 | 265 | 49 | 216 | 78 | 67 | 11 | 26/11/4 | gate free>=2 82, diverged 32, gate free=1,up reads>1 15 |
| L6 | 317 | 15 | 302 | 251 | 131 | 120 | 60/5/4 | never fired 33, gate free>=2 18 |
| L7 | 1,664 | 56 | 1,608 | 515 | 465 | 50 | 66/1/16 | gate free>=2 736, never fired 187, diverged 140 |
| L8 | 2,238 | 29 | 2,209 | 321 | 199 | 122 | 13/9/14 | never fired 1734, gate free>=2 139, diverged 11 |
| L9 | 2,105 | 1,024 | 1,081 | 448 | 448 | 0 | 2594/1/20710 | never fired 378, gate free>=2 119, gate free=0 93 |
| L10 | 1,262 | 22 | 1,240 | 1,146 | 805 | 341 | 62/5/14 | gate free>=2 71, never fired 21, gate free=1 2 |
| L11 | 1,780 | 918 | 862 | 105 | 83 | 22 | 128/11/7 | never fired 490, diverged 106, gate free>=2 92 |
| L12 | 499 | 91 | 408 | 374 | 194 | 180 | 276/5/7 | gate free>=2 19, gate free=1 11, never fired 4 |
| L13 | 908 | 180 | 728 | 625 | 521 | 104 | 402/1/9 | gate free>=2 61, gate free=1 38, never fired 4 |
| L14 | 614 | 229 | 385 | 307 | 123 | 184 | 487/9/5 | gate free>=2 67, gate free=1,up reads>1 6, never fired 4 |
| L15 | 878 | 246 | 632 | 422 | 331 | 91 | 670/1/8 | gate free=1 183, gate free>=2 23, never fired 4 |
| L16 | 1,297 | 256 | 1,041 | 852 | 340 | 512 | 791/5/10 | gate free>=2 169, gate free=1 16, never fired 4 |
| L17 | 993 | 255 | 738 | 492 | 209 | 283 | 888/9/7 | gate free>=2 187, gate free=1 52, never fired 4 |
| L18 | 1,266 | 252 | 1,014 | 419 | 175 | 244 | 1044/4/7 | gate free>=2 309, gate free=1 282, never fired 4 |
| L19 | 556 | 103 | 453 | 325 | 300 | 25 | 272/1/5 | gate free=1 119, gate free>=2 9 |
| L20 | 433 | 24 | 409 | 121 | 120 | 1 | 12/6/2 | gate free>=2 282, never fired 4, gate free=1,up reads>1 2 |
| L21 | 1,086 | 0 | 1,086 | 1,027 | 1,027 | 0 | 518/1/3 | gate free=1 59 |
| L22 | 2,552 | 12 | 2,540 | 1,771 | 1,771 | 0 | 261/1/5 | gate free>=2 642, gate free=1 111, gate free=0 12 |
| L23 | 856 | 0 | 856 | 454 | 453 | 1 | 10/4/5 | gate free>=2 296, gate free=1 54, never fired 25 |
| **total** | **29,553** | **5,201** | **24,352** | **11,611** | **8,972** | **2,639** | | gate free ≥ 2: 6,393; never fired: 3,450; gate free = 1: 1,082; diverged: 1,005; up reads > 1: 612; gate free = 0: 199 |

Failure classes (computed for the report from the canonical unit and the domain only;
`unitwise05b_report.py`):

* **gate free ≥ 2 (6,393)** — on the rows where the unit fires, its gate inputs span too few
  directions: the remaining ≥ 2 gate weights are pinned only by inequalities on OFF rows
  (e.g. the byte-pattern detectors of L20: 8 bit lanes at ±26.67 plus 3 enables, bias −420;
  the domain shows 3 independent firing patterns for 12 weights). The snap only enumerates
  a ≤ 1-dim free space; a MILP over the codebook (HiGHS) was tried and solved 0 of 6.
* **never fired (3,450)** — the canonical gate is never ≥ 0 on the domain; only silu(z < 0)
  leaks are visible (L8: 1,734, the domain programs barely exercise that layer's units).
* **gate free = 1 (1,082)** — a 1-dim free space whose codebook points all fail the bit
  check (often a gauge the joint scan did not rank in its top 6–8).
* **diverged (1,005)** — the continuous phase blew up (loss > 1) in both restarts; mostly
  L3/L4/L7/L11 units with large-gain integer steps (L3 is the first radix-16 digit stage).
* **up reads > 1 (612)** — multi-lane up projections whose ratio pattern the alternating
  least squares did not recover.

### 2.3 Attention groups (q/k/v/o per kv group, 5 of the 9 attention layers)

Trained from random on 8 domain sequences (≤ 700 tokens), checked on 20 held-out domain
sequences (7,372 positions): stage QK = cross-entropy on the canonical softmax + a margin
hinge (20) on selected keys, 1,000 Adam steps, then a k-gauge codebook snap; stage VO =
relative squared error of the o_proj contribution under the canonical attention weights.

| group | heads | nnz q/k/v/o | codebook q/k/v/o | QK continuous: argmax agrees | QK continuous: head output bit-equal | QK snapped: bit-equal | QK snapped: argmax agrees | VO snapped: bit-equal |
|---|---|---|---|---|---|---|---|---|
| L0 g0 | 0–4 | 36/6/21/33 | 33/3/1/1 | 1.0000 | 11,957/36,860 | 29,370/36,860 | 0.650 | 7,372/7,372 (= canonical) |
| L0 g1 | 7–13 | 88/11/18/20 | 34/6/1/1 | 0.9934 | 18,526/51,604 | 36,847/51,604 | 0.553 | 7,372/7,372 (= canonical) |
| L3 g0 | 0–6 | 354/8/9/56 | 163/4/1/1 | 0.9993 | 12,172/51,604 | 48,003/51,604 | 0.933 | 7,372/7,372 (= canonical) |
| L3 g1 | 7–13 | 617/8/8/56 | 219/3/1/1 | 0.9998 | 11,325/51,604 | 49,706/51,604 | 0.971 | 7,372/7,372 (= canonical) |
| L6 g0 | 4 | 38/8/8/8 | 35/3/1/1 | 1.0000 | 712/7,372 | 6,760/7,372 | 0.925 | 7,372/7,372 (= canonical) |
| L6 g1 | 11 | 10/6/16/16 | 10/1/1/1 | 1.0000 | 2,080/7,372 | 60/7,372 | 0.003 | 7,372/7,372 (= canonical) |
| L22 g1 | 7 | 19/29/25/9 | 4/6/2/1 | 0.5064 | 2,600/7,372 | 2,758/7,372 | 0.558 | **0**/7,372 |
| L23 g0 | 0–3 | 36/6/32/32 | 26/1/1/1 | 0.9993 | 19,920/29,488 | 2,396/29,488 | 0.003 | 7,372/7,372 (= canonical) |

* **q/k: 0 of 8 groups exact.** The continuous scores pick the canonical key at 99.3–100 %
  of query positions in 7 of 8 groups, but the head outputs are bit-equal only where the
  softmax is saturated enough (the selector lemma needs the non-target weight < 2^-25 of
  the target; the trained scores are not that large). Snapping to the q/k codebooks
  (163–219 distinct q values in L3) raises the bit-equal rows in some groups (L3: 93–96 %)
  and destroys the selection in others (L6 g1, L23: argmax agreement 0.3 %); it is not a
  recovery of the construction.
* **v/o: 7 of 8 exact and identical to the canonical values** — the v and o codebooks have
  one value (1.0) except L22 h7 (v has 2 values), which fails.
* L1, L2, L4, L5 attention was not run (budget: ~15–20 min per group on this machine).

### 2.4 Composed gates (literal greedy AR loop, token input only; lean CSR runner)

| variant | what is trained | full62 | corpus-88 |
|---|---|---|---|
| **trained** (every FFN unit that reached exact carries its trained values; every other FFN unit is removed; attention, embeddings, norms canonical) | 11,611 FFN units | **0 / 62** (first wrong token = the first emitted token in all 40 recorded failures) | **0 / 88** (same) |
| **diag** (same, but the non-exact and unconstrained units keep their canonical values) | 11,611 FFN units | **55 / 62** (all 28 non-divide pass) | **87 / 88** (130,218 tokens; the one failure is `gcd_0`, a MOD loop, first wrong token 916) |

`trained` fails at token 0: with 52 % of the constrained units missing (and every
unconstrained unit) the machine cannot emit the first frame. `diag` isolates whether the
units that *did* pass their local check compose: 7 of the 62 gate programs fail, so some
of the 2,639 "different but locally exact" units are wrong on inputs the domain programs
never produced — the local data was not exhaustive (§2.1) and the gate found it. (Units
equal to the canonical values cannot cause a difference.) The 7 diag failures are all
DIV/MOD programs (`div_one`, `mod_one`, `div_small3`, `mod_small3`, `div_remainder_byte2`,
`mod_remainder_byte2`, `chained`), first wrong token at frame offset 111/114 (the result
bytes of the divide step); all 28 non-divide programs pass, and on corpus-88 the only
failure is the MOD program `gcd_0`. The divide proofs below find the same thing on the
full operand domain.

### 2.5 CEGIS against the existing divide proofs

The composed models' divide units were written in the v4 proof's units-file format
(`unitwise05b_divproof.py`; template entries checked equal to the canonical v4 npz first):

| variant | divide units identical / changed / removed | `order_free.py` (all a, b, every order) | `ses_z3.py` (stage semantics, Z3) | `decoders.py` |
|---|---|---|---|---|
| diag (round 0) | 7,673 / 1,379 / 0 | **REFUTED** `tfu-05b-unitwise-diag-order-free`: 44 accumulator checks off the grid, first L3 small-divide unit 241 (ratio 1.9e4) | **REFUTED** `tfu-05b-unitwise-diag-ses-z3`: 137 of 776 lemma instances SAT (B2 L4/L10/L13/L16/L19, B3 L5/L8/L20, S1 L3, S2 L10) | **REFUTED** `tfu-05b-unitwise-diag-decoders`: D-small MOD, b = 255, r = 254, ARITH_BITS lane 54 = −135 (want 0) |
| trained (round 0) | 5,680 / 1,379 / 1,993 | **REFUTED** (44 checks) | first run: no result line (`ses_z3.py` S1 reads `out[VALID_3]`, KeyError 112 because training removed every writer of that channel); re-run with the script's own missing-channel convention (`unitwise05b_ses_robust.py`): **REFUTED** `tfu-05b-unitwise-trained-ses-z3-r2`, 574 of 776 lemma instances SAT | **REFUTED**: D-small MOD, b = 173, r = 172 |
| diag, CEGIS round 1 | 7,674 / 1,378 / 0 | **REFUTED** `tfu-05b-unitwise-diag_r1-order-free` (the same 44 checks) | **REFUTED** `tfu-05b-unitwise-diag_r1-ses-z3`: 137 / 776 SAT, the same lemma instances as round 0 | **REFUTED**: new counterexample b = 253, r = 252 |
| trained, CEGIS round 1 | 5,848 / 1,378 / 1,826 | **REFUTED** `tfu-05b-unitwise-trained_r1-order-free` (44 checks) | first run: no result line (as round 0); re-run: **REFUTED** `tfu-05b-unitwise-trained_r1-ses-z3-r2`, 574 / 776 SAT | **REFUTED**: b = 173, r = 172 (that unit is still not exact) |

**These refutations are findings about the trained weights, not script failures.** The
same three scripts PROVE the canonical v4 divide units (`v4bdiv-order-free`,
`v4bdiv-ses-z3`, `v4bdiv-decoders`). The S1 wrapper `unitwise05b_ses_robust.py` gives
PROVEN, 776/776 unsat, on the canonical units file (local control run). The 1,378–1,379
changed divide units are bit-exact on the observed domain, but their values are not
dyadic, so `order_free` finds products off the 2^e grid (first: L3 unit 241, ratio 1.9e4).
`ses_z3` finds Z3 models where their stage outputs leave the specification, and `decoders`
finds explicit (b, r) operands.

**The CEGIS round** (`unitwise05b.py --stage augment`, then `--repair` on L19–L23, the
layers the decoder lemma covers): the two decoder counterexamples became programs
(`IMM r; PSH; IMM b; MOD; HALT` with (b, r) = (255, 254) and (173, 172)); their teacher
rows were added to every domain (0–4,708 new rows per layer); every previously exact unit
of L19–L23 was re-checked on the enlarged domain (3 in L19 failed and were retrained);
all non-exact units were retrained with fresh draws. Result: **L19 325 → 492 exact**
(96 units that had never been constrained now are — the domain programs had almost no
small-divisor MOD rows), L22 1,771 → 1,773, L23 454 → 455, L20/L21 unchanged; full62
unchanged (diag 55/62, trained 0/62); the decoder lemma moves to the neighbouring
counterexample (253, 252). One counterexample per round does not converge on a 32,640-case
lemma domain; the lemma's own domain (every (b, r) with b ≤ 255) is the local data the
decoder units need.

### 2.6 What was not trained, and why

* **Embeddings (611,183 non-zeros) and the 49 RMSNorm gammas** were kept canonical: the
  embedding is a per-token lookup whose "local data" is the canonical row itself, so
  training it unit-wise is a copy, not a test.
* **Attention in L1, L2, L4, L5** (budget).

### 2.7 Verdict

Unit-wise training inside the known sparsity gets much further than end-to-end training
(rung 2: 0 arithmetic bytes), but not to an exact machine: **47.7 % of the constrained FFN
units and 7 of 8 v/o groups reach exact, no layer and no q/k group does**, and the units
that pass compose only partially (diag 55/62, corpus-88 87/88). The two walls are measured: (1) **local
data does not pin the weights** — 3,450 units never fire on 205K domain tokens and 6,393
are determined only by OFF-row inequalities; observed-domain exactness then fails
off-domain (diag); (2) **exactness lives in the snap, not in SGD** — gradient descent made
no unit exact by itself; the codebook search did all of it, and it is only as good as its
enumeration (≤ 1 free dimension). Exhaustive local domains per unit (enumerating the
reachable input combinations of each read set instead of observing them) and an
inequality-aware codebook search are what would be needed next.


## 3. llmvm-fp32 rung 1: the limb machine from random weights

Code: `c4_min/train_followups/fp32_rung1/` (`twin32.py`, `teacher32.py`, `train32.py`,
`gate_corpus32.py`, `check_units32.py`, `heldout32.py`, `submit_jobs32.py`; results in
`results/`, logs in `logs/`). Same recipe as fp64 rung 1 (TRAIN_BYTEEXACT_FROM_RANDOM §1).

**What is trained.** A trainable twin of the shipped `Fp32LimbFullISAVM` (llmvm-fp32
package): every census weight position is a free parameter, and every unit forward and
exact check runs in **float32 on the half-limb datapath** (no value above 2^17, no fp64
tensor on the machine path; training latents are fp64). Units: dec (40 centres), add (byte
column SiLU cell, recombined into 16-bit halves), mul (the fp32 package's §593 form on
byte limbs + limb radix), bit (bit-serial cell on 16-bit halves), cmp (zero detector +
sign reads on half differences, sign threshold, combos; the half→32-bit signed
composition is fixed boolean plumbing), shift (base), div (the fp32 machine's bit-serial
restoring division built from the trained compare/subtract cells plus a trained doubling
factor and quotient increment; **no reciprocal**), cam, byte, half (the 2^16 base), frame,
route. The masked routing sparsity is derived automatically from the shipped fp32
`_candidates` (159 entries), never retyped. Wiring self-check with a debug-only design
theta: 4,000/4,000 random steps equal to the shipped fp32 step; 4 mutated thetas rejected.

**Result: byte-exact from random weights, both seeds (masked routing).**

* Stage 1, seed 0: **all 10 units exact, each on its first restart**; seed 1: all 10 exact
  (add 3 restarts, mul 2; bit 4,593 snap tries). The fp64 rung failed seed 1 at its
  log-sink reciprocal (1 exact of 24 restarts); the fp32 divide is bit-serial, so that
  unit does not exist here.

  | unit (seed 0) | snap tries | wall | learned vs shipped |
  |---|---|---|---|
  | dec | 0 | 9 s | centres 0..39 (same) |
  | cam | 0 | 54 s | lanes (1, ½, 1, ½, 1, 1, ½, 1), threshold 6 (shipped: all 1) |
  | half | 0 | 9 s | 65,536 (same) |
  | byte | 0 | 17 s | 256 / 128 (same) |
  | shift | 0 | 6 s | base 2 (same) |
  | add | 13 | 148 s | 32 / 1/32 / 256 (shipped scale 64) |
  | mul | 1,062 | 29 s | wu 64, wn 0, wg −1/64, wd −1, r 256 (drops the shipped −4096 node) |
  | bit | 285 | 33 s | wu 32, wn 0, wd 1/32, shipped combine |
  | cmp | 2,141 | 311 s | a different 2-node zero detector, different NE/LT combos |
  | div | 0 | 73 s | doubling 2, quotient increment 1 |

* Stage 2 (routing + framing): composed step exact on 4,000/4,000 held-out steps in
  training and on **20,000/20,000 fresh steps per seed** (queue `tfu-fp32-masked-seed{0,1}-heldout`,
  TEST/BATTERY, PASS). Learned routing = the derived mask (159 entries, all 1.0); framing
  1 / 4 / 8 / 1. 261 non-zero positions, 51 distinct values.
* **Full corpus, seed 0: 1096/1096 programs, 84,908/84,908 steps equal to the shipped fp32
  machine at every step** (PC/AX/SP/BP/halt, then exit and stdout; 8 shards
  `results/gate32_masked-seed0_s{0..7}.json`, run locally because the queue was
  saturated). The CAM match cell is checked on its whole 256-pattern domain at build.
* **Proofs on the real trained theta: 18/18 unit lemmas PROVEN** (queue
  `tfu-fp32-masked-seed{0,1}-unit-{dec,cam,half,add,mul,bit,cmp,shift,div}`, EXH + Z3): add
  on all 131,072 (a, b, c) + Z3 ripple/radix/SUB identity; mul gate on all 65,536 byte
  pairs + carry decode on every column sum < 2^19 + Z3 schoolbook; cmp on every half delta
  in [−65535, 65535], sign threshold on every hi half, and a Z3 proof that the composition
  gives the 6 signed 32-bit predicates; div shl1 / quotient-increment primitives on their
  full domains; shift (Z3 SHR recipe); dec, cam, half, bit exhaustive.
* **Not covered:** the composed-step Z3 theorem (`proof_step_trained.py`) was not adapted
  to fp32 (the step is BATTERY-checked: 20,000 + 84,908 steps); the divide is proven per
  primitive with the restoring algorithm argued equal to the shipped one, not end to end.
* **Recipe changes for fp32 (each measured):** the log-residual polish raised the loss on
  every fp32 unit, so it is reverted when it does; mul loss on a subsample; mul
  snap-refit tolerance 1e-12 (1e-24 is not reachable in fp32 and pruned every root);
  stage-2 lanes computed in fp32 (fp64 lanes of the fp32-snapped units gave a wrong XOR
  lane by up to 65,536 and stalled seed 1).
* **Unmasked routing (seed 0): diverged** (stride → −154,706; 0 exact after 3 rounds),
  as on fp64.


## 4. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

FEATURE_MATRIX.md: proposed updates to two rows.

Row "SGD-stable" (0.5B column):

> *[draft — AI-written, pending review]* **v4 measured, not stable on DIV/MOD.** The v4 order-free
> divide does not widen the basin. On divmod34 it holds about 10 one-ulp weights, the same
> as v2. One ulp on the divide's 50K weights gives 12/34 and 7/34, while one ulp on the other
> 203K FFN weights gives 34/34. AdamW recovery diverges at relative lr 1e-5 and 1e-6.
> bounded_decode + v4 (`edfd9839`) keeps σ = 1e-5 on the non-divide programs, and one ulp on
> every weight still passes 28/28 of them. An attractor needs a re-quantizing divide
> (`TRAIN_FOLLOWUPS.md` §1).

Row "Trained from random weights":

| | llmvm-qwen2.5-0.5b | llmvm-fp64 | llmvm-fp32 |
|---|---|---|---|
| Trained from random weights *[draft — AI-written, pending review]* | **not reached.** End to end: 0/77 (rung 2). Unit by unit inside the v4 sparsity: 11,611 of 24,352 constrained FFN units reach bit-exact on their observed domain, but no layer reaches 100 %. Attention v/o is exact in 7 of 8 groups and q/k in 0 of 8. Composed: 0/62. With the canonical weights kept for the non-exact units: 55/62 and corpus-88 87/88. The v4 divide proofs REFUTE the trained divide units (`TRAIN_FOLLOWUPS.md` §2). | yes, with the routing sparsity given (`TRAIN_BYTEEXACT_FROM_RANDOM.md`) | **yes, with the routing sparsity given (2 seeds)**: trained from random and snapped to fp32; 1096/1096 corpus programs and 84,908/84,908 steps equal to the shipped machine; 18/18 unit lemmas PROVEN on the trained weights (`tfu-fp32-masked-seed{0,1}-unit-*`); held-out 20,000/20,000 steps per seed (BATTERY); composed-step Z3 theorem not re-run; dense routing diverged (`TRAIN_FOLLOWUPS.md` §3) |

STATUS_MAP_2026_11_23.md, new items:
* "F-train-v4: 0.5B v4 SGD basin = v2 basin (~10 ulp-weights on divmod34; every failure a
  DIV/MOD program; AdamW recovery diverges); bounded_decode + v4 non-divide basin σ 1e-5;
  attribution: divide recurrence, early digit stages worst."
* "F-train-unitwise: 0.5B unit-wise from random: 47.7 % of constrained FFN units exact
  (8,972 = canonical), composed 0/62 (diag 55/62, corpus-88 87/88); divide proofs REFUTED on the trained
  units; local data not exhaustive (3,450 never-fired, 6,393 inequality-only units)."
* "F-train-fp32: fp32 limb machine trained from random (masked): 1096/1096, 84,908 steps;
  unit lemmas 18/18 PROVEN (`tfu-fp32-*`)."


## 5. Reproduce

```
cd c4_release
# (1) v4 SGD attractor (A5 protocol; ~2-5 min per gate run on a loaded CPU, 3 GB RSS)
P=c4_min/train_followups/sgd_v4.py
python $P --variant bounded_decode --gate full62 --stage margins --report R.json
python $P --variant canonical      --gate divmod34 --stage static --mode ulp --sigmas 1e-5 1e-4 1e-3 1e-2 --report R.json
python $P --variant bounded_decode --gate full62   --stage static --mode ulp --sigmas 1e-4 1e-3 1e-2 1e-1 1 --report R.json
python $P --variant bounded_decode --gate full62   --stage static --mode elementwise --sigmas 1e-7 1e-6 1e-5 1e-4 1e-3 --report R.json
python $P --variant bounded_decode --gate divmod34 --stage mech --mech-split divide|divband|divtight --report R.json
python $P --variant bounded_decode --gate divmod34 --stage recover --mode ulp --rec-sigma 1e-3 --lr 1e-5 --report R.json
# (2) 0.5B unit-wise from random
python c4_min/train_followups/unitwise05b.py --stage collect                 # domain, ~25 min
python c4_min/train_followups/unitwise05b_train.py --layers L --rounds 1 --restarts 2   # per layer
python c4_min/train_followups/unitwise05b_attn.py --stage collect && ... --stage train --layers 0 3 6 22 23
python c4_min/train_followups/unitwise05b_report.py
python c4_min/train_followups/unitwise05b_compose.py --variant trained|diag --sets full62 corpus88
python c4_min/train_followups/unitwise05b_divproof.py --npz <composed npz> --out results/u05b/units_V.json
python c4_min/train_followups/unitwise05b_submit.py --variant V            # order_free / ses_z3 / decoders
python c4_min/train_followups/unitwise05b.py --stage augment --progs MOD:254:255,MOD:172:173   # CEGIS round
python c4_min/train_followups/unitwise05b_train.py --layers 19 --repair --restarts 1           # ... 20-23
# (3) fp32 rung 1: see c4_min/train_followups/fp32_rung1/ (train32.py --stage 1/2, gate_corpus32.py --shard i/8,
#     submit_jobs32.py)
```

