# Training from random weights to byte-exact

*[draft — AI-written, pending review]*

Branch `train/byteexact-from-random` (off `minflop-canonical` `1b64e564`). Code:
`c4_release/c4_min/train_from_random/`. Status words as in the proof ledger:
**PROVEN** = a completed exhaustive/Z3 run says so on the stated domain (job id given);
**queued** = submitted, no verdict yet; **BATTERY** = sampled evidence; **measured** =
an end-to-end run that finished.

## 0. Summary

**Rung 1 (fp64 min-param machine, MASKED routing): reached byte-exact from random
weights.** Seed 0: every unit trained from `w = sinh(u), u ~ N(0,1)` and snapped to
dyadic values passes its exact checker; the composed machine is exact on 4,000/4,000
held-out random single steps, and **the full 1,096 corpus runs 1096/1096 programs,
84,908/84,908 steps equal to the shipped fp64 machine at every step** (exit == expected,
stdout equal; local run of `gate_corpus.py`, 4 shards, `results/gate_masked-seed0_s*.json`).
The composed-step theorem of `proof_step.py`, re-run on the trained twin, is **PROVEN
locally** for opcodes 0..29, 38, 39 × control (128/128 cases, 13,764 exactness
obligations), and **every lemma it cites is PROVEN on the queue on the real trained
weights**: decode, CAM, add, mul, bit, shift, the step proof itself, CMP on all
2^33 − 1 deltas (8 shards) and DIV on all 2^32 − 1 divisors (16 shards) — 31 jobs
`tfr-masked-seed0-*`, all PROVEN (fetch/CAM-memory lemmas bounded, as for the shipped
machine).
**Honest scope:** gradient descent alone did not produce exact weights for any unit
with a SiLU gate or a large constant; exactness came from a discrete snap-and-refit
search seeded by the trained values (12,296 tries for the bit cell), random restarts
(5 for the divide), unit-specific curricula, and alternating optimisation in the
composed stage. The **UNMASKED** routing arm (dense 40×42 commit mux) **failed**:
gradient descent diverged (framing offsets to 2.4e4 / −5.5e6), 0/4,000 held-out steps
after 3 CEGIS rounds.

**Rung 2 (stock Qwen2.5-0.5B shape): failed — the rung stops here.** After 4,000
steps (one program per step) both arms plateau far from exact: MASKED (915,996
trainable entries inside the v2 sparsity mask) 0/77 corpus-88 programs, 0/128 operand
programs, token accuracy 0.75 / 0.88; UNMASKED (all 494,032,768 weights, bf16 Adam
states, full model on a shared A5000) 1/77, 0/128, token accuracy 0.80 / 0.91. In both
arms the median first wrong token is frame offset 6 (the first AX value byte): the
models learn the frame template and copied fields, not the arithmetic. Rung 3 was not
started (it requires rung 2a at 100%).

## 1. Rung 1 — the fp64 min-param machine from random weights

### 1.1 What is trained (`twin.py`)

A trainable twin of the shipped `Fp64WholeFullISAVM` with the census cell structure
(`examples/clever_fp64_machine_census.py`) and every stored weight position a free
parameter. Units and their positions:

| unit | positions | role | local domain |
|---|---|---|---|
| dec | 40 decode centres `c_k` | `2 c op − c²` nearest-centre head → opcode one-hot | 40 opcodes (exhaustive) |
| add | wa, wb, wc, wd, mb, rad | byte column `wd·silu(wa a + wb b + wc c)`, carry `floor(raw/mb)`, radix | 131,072 (a,b,c) (exhaustive) |
| mul | wu, wg, wd, wH | §593 gate `silu(wu a)·(wg b)·wd` on 16-bit halves, half radix | 2^32 half pairs |
| bit | wu, wd, 3×3 combine, w2 | per-bit product + OR/AND/XOR combine + 2^i ladder | 4 lane cases × 3 ops, ladder over words |
| cmp | 3 SiLU ups, 2 biases, 3 downs, threshold, 2×2 sign reads, 6×4 combos | §574 zero detector, LT/GT sign reads, predicate combine | 2^33 − 1 deltas |
| fold | sign (2^31), fold (2^32) | two's-complement fold; the value-fold base of every `fp_mask` | 2^32 values |
| shift | base | §597 `2^n` scale | 2^32 × counts |
| div | L16, Ld[1..15] (continuous), wq[8], route, sink | §653 log-sink reciprocal; shipped ±1 correction plumbing | 2^32 − 1 divisors |
| cam | 8 match lanes, threshold, value read | full 8-nibble address match | 256 equality patterns (exhaustive) |
| byte | b256, b128 | LC/SC byte fold and signed-char threshold | 2^32 values |
| frame | pc_inc, stride, lev, jsr_inc | sequencer framing scalars | states |
| route | 7 channels × 40 ops × lanes (42 lanes) | the commit mux over a fixed lane bank | states |

Fixed plumbing (identical to the shipped package; same split as
`docs/SGD_FULLISA_ATTRACTOR.md`): fetch, integer byte / half / bit splitting, the int64
±1 divide correction, the latest-write-wins dictionary behind the CAM cell, the I/O
syscall intercept.

Arms (routing only): **masked** — each routing row restricted to the hand-built
sparsity, which `teacher.py` derives automatically from the shipped step (159 entries;
never retyped); **unmasked** — dense 40 × 42 routing (1,680 entries).

The wiring was checked with a debug-only design theta (`teacher.py
reference_design_theta`, not used by training): 4,000/4,000 random single steps equal to
the shipped step, 28/28 corpus programs (1,018 steps) in lockstep, all unit checkers and
the step proof PROVEN on it, and three mutated thetas (stride 8, ADD routed to SUB,
pc_inc + 2^-52) REFUTED by `proof_step_trained.py`.

### 1.2 Method (`train_rung1.py`)

* **Init**: every position `w = sinh(u)`, `u ~ N(0,1)` (seeded). The sinh map is uniform
  over all weights (it does not know which ones are scales).
* **Curriculum**: stage 1 per unit on its local domain; stage 2 the composed single
  step (routing + framing) on single-step transitions of the SHIPPED machine
  (`teacher.py`; that step is proven equal to the reference interpreter); stage 3 is the
  corpus gate (§1.4).
* **Losses**: margin/hinge on decisions (decode, zero detector, sign reads, CAM match,
  byte threshold), relative or class-balanced squared error on values, then a
  **log-residual polish** `log(L)` (its gradient does not vanish as the residual goes to
  zero, which is what drives SiLU gates toward fp-exact saturation).
* **Snapping**: straight-through training with an 8-bit-mantissa dyadic grid, then
  snapping to the coarsest dyadic candidate (0, ±2^k, small integers, then 2..8-bit
  mantissas) that keeps the unit exact; when plain greedy snapping fails, a
  **snap-and-refit search**: fix one group of tied weights to a candidate, L-BFGS-refit
  the rest, recurse (depth-first with backtracking; rooted at the least-confident group).
* **CEGIS**: every unit's exact checker returns counterexamples that join its training
  set; the full-domain proofs run on the queue (§1.5).
* **Random restarts** of a unit's weights when its pipeline does not reach exactness.
* Unit-specific curricula (each one measured necessary — see 1.3): decode needs a
  temperature-annealed cross-entropy; add needs an operand-magnitude curriculum,
  class-balanced loss and teacher-forced carry modulus; div needs a residual on
  `1/(r b)` and a nibble-position curriculum.

Stage-1 record, seed 0 (`results/units/seed0_*.json`; wall = CPU, 2 threads, contended):

| unit | restarts used | continuous loss (best restart) | exact before snapping | snap search tries | wall s | learned (snapped) weights |
|---|---|---|---|---|---|---|
| dec | 1 | 5.5e-6 | yes | — | 14 | centres 0, 1, …, 39 |
| cam | 1 | 0 | yes | — | 9 | lanes (1,1,2,1,1,1,1,2), threshold 9, value read 1 |
| add | 1 | 1.9e-5 | no | 85 | 290 | wa = wb = wc = 64, wd = 1/64, mb = 256, rad = 256 |
| mul | 1 | 6.8e-6 | no | 269 | 30 | wu = 64, wg = 4, wd = 1/256, wH = 65,536 |
| bit | 1 | 4.1e-30 | no | 12,296 | 337 | wu = 64, wd = −1/64; OR (1,1,+1), AND (0,0,−1), XOR (1,1,+2); ladder 2 |
| cmp | 1 | 1.5 (hinge) | no | 143 | 57 | zd = −4·silu(2d − 2) + 0·silu(0) + 1·silu(d/4) > 1/2; LT: −2d − ½ > 0; GT: d − ¼ > 0; EQ = 1 − LT − GT, NE = 1 − EQ, LT = 1 − EQ − GT, GT, LE = EQ + LT, GE = EQ + GT; fold 2^31 / 2^32 |
| shift | 1 | 1.1e11 | no | — (greedy) | 16 | base 2 |
| div | 5 | 2.3e-15 | no | — (3 CEGIS rounds) | 471 | wq = 1.5234375 (all 8 lanes), route = sink = 0.087890625; L16, Ld[1..15] continuous fp64 |
| byte | 1 | 1.1e-17 | no | — | 15 | 256, 128 |

**Seed 1 (repeat of stage 1, same code, `results/units/seed1_*.json`): 8 of 9 units
exact, the divide is not.** add (3 restarts; 89 snap tries), mul (4 restarts; 453), bit
(8,559), cmp (194), shift, dec, cam, byte exact; **div failed after all 12 restarts**
(best continuous residuals 5.7e-4 and 6.2e-4, then 3 CEGIS rounds each without an exact
reciprocal bound; others stalled at 0.25–0.5 or diverged to 1e11–1e22). Seed 1 therefore
has no composed machine. Across the two seeds the divide reciprocal is the unit that
decides whether rung 1 succeeds: 1 exact of 24 restarts (seed 0 restart 5).

Stage 2 (masked): continuous phases 1,500 + 1,000 steps (relative), routing snapped,
1,500 + 800 steps (absolute), then 2 CEGIS rounds (round 0: 97.4% of training steps
exact, only LEV wrong; round 1 after the block-coordinate re-fit: snapped, 4,000/4,000
held-out exact); 1,236 s. Learned framing: pc_inc 1, stride 4, lev 8, jsr_inc 1; the
learned routing equals the mask (all 159 entries exactly 1.0).

Positions: 286 non-zero (127 unit positions + 159 routing), 57 distinct snapped values
(40 of them the decode centres 0..39) plus 16 continuous divide log seeds. The census
counts 217 stored / 21 distinct for the hand-built machine; the counts are not
comparable one-to-one (the twin stores 40 decode centres the shipped code computes
with `arange`, and 159 routing ones the census collapses to 72).

### 1.3 What was hard (measured failure modes, in order of discovery)

Each item was measured, then addressed; items 1-9 are why the method has the parts it has.

1. **Decode centres collapse** under a fixed-temperature cross-entropy (0/6 seeds at
   τ = 1 and τ = 0.1) and under the multi-class hinge (all centres pile up near 0–2).
   A temperature-annealed cross-entropy (τ 40 → 0.5) converges 5/5 seeds to the integers.
2. **SiLU dead side (add).** From random init the add column lands where
   `wa, wb < 0`, `silu` is flat, and the loss stalls at 0.228 (4/4 restarts). An operand
   magnitude curriculum (a, b < 2, 4, 16, 64, 256) fixes the sign (3/4 seeds).
3. **Long tail of small sums (add).** The mean loss is dominated by large sums, so the
   rare small sums where an unsaturated gate is wrong are invisible; the trained gate sat
   at wa ≈ 2.8, and scaling it up did not lower the mean loss. Class-balanced weights plus
   a max term expose them.
4. **Leaking modulus (add).** The carry modulus `mb` trained through `raw` pulled the
   gate weights; teacher-forcing the exact sum into the modulus term decoupled them.
5. **Saturation is needed but gradients vanish.** Exact SiLU gates need `σ(z) == 1.0` in
   fp64 (z ≳ 37), where the gradient is ~e^−z. A log-residual polish keeps moving them but
   slowly; in practice the dyadic snap search found the saturating value (64) for add,
   mul and bit. A bug made the log polish a no-op for most of the session (a `tol = 0`
   early stop on a negative log loss); fixed in `67466dfa`.
6. **Non-saturating exact-in-the-reals basins (bit).** Every seed of the bit cell found a
   solution with error 1e-16 and `wu ≈ −1.5` (the 4-point domain lets the combine
   coefficients absorb `silu(wu)`); it has no dyadic snap. The snap search had to flip
   `wu` to +64 with the combine coefficients re-fitted: 12,296 refit trials.
7. **Coupled scale directions.** `wa = wb = wc` (add) and `wu·wg·wd = 1` (mul) cannot be
   snapped one weight at a time; tied-group snapping and refit-after-snap were needed.
8. **The divide reciprocal from random init** stalls with `(r b − 1)²` (losses 1e14–1e18:
   the sink denominator crosses zero) and with `(log r b)²`; a damped residual of
   `1/(r b)` plus a nibble-position curriculum converges in about 1 of 6 restarts
   (measured on 6 seeds); restart 5 of the run reached 2.3e-15. The scale gauge
   (`wq`, seeds, sink) is learned as a uniform rescaling, not the hand-built `wq = 1`.
9. **Composed stage: relative losses hide offsets.** `stride = 4` next to `SP ≈ 2^22`
   is invisible to a relative loss (it drifted to −44 while the loss looked fine); an
   absolute `log(1 + |e|)` loss sees it but cannot learn the routing; an unbounded
   normaliser lets offsets run away to a flat loss (stride → −1.1e13). What worked:
   bounded symmetric relative loss for the routing → snap routing → absolute loss for
   the offsets → snap → re-fit routing with the offsets fixed (LEV's memory read only
   hits once `stride` is exactly 4).
10. **Unmasked routing: not solved.** The lane bank is collinear (e.g. `bz_t + bnz_t =
    pc_next + imm`), so exact routings form an affine set; with an L1 sparsity prior
    the dense mux still diverged (framing offsets to 2.4e4 and −5.5e6). Structure
    (the mask) is what made the composed stage trainable.

### 1.4 Composed machine and the 1,096 corpus

* Held-out single steps (fresh random states, the shipped step as reference): 4,000/4,000
  exact (masked, seed 0).
* **Full corpus, per step** (`gate_corpus.py`, lockstep with the shipped
  `Fp64WholeFullISAVM`, every step compares PC/AX/SP/BP/halt exactly, then exit and
  stdout): **1096/1096 programs, 84,908/84,908 steps** (shards: 274/274 each;
  18,875 + 20,292 + 24,739 + 21,002 steps; 144–188 s per shard, 1 CPU thread).
  `results/gate_masked-seed0_s{0..3}.json`.
* The CAM match cell is checked on its whole 256-pattern domain when the machine is built
  (`CAM_CELL_OK`); the runtime then uses the exact dictionary lookup behind it, the same
  argument as `BYTECELL_MEMORY.md`.

### 1.5 Proofs on the trained weights

Same theorem and same reference as `docs/PROOF_MINPARAM_COMPOSED_STEP.md`, executed
on the trained machine (`proof_step_trained.py`; the trained producers enter as lemmas
`T-*`, proven by `check_units_trained.py` on the same theta file):

| item | method | local result | queue job |
|---|---|---|---|
| composed step, opcodes 0..29, 38, 39 × in-range × halted (decode, framing, lanes, commit mux, LC/SC byte fold) | Z3 symbolic execution vs the AST-extracted reference | **PROVEN** 128/128 cases, 13,764 obligations, 15 s | **PROVEN** `tfr-masked-seed0-step` |
| T-DEC decode head | EXH 40 | PROVEN | **PROVEN** `tfr-masked-seed0-unit-dec` |
| T-CAM match cell + value read | EXH 256 patterns | PROVEN | **PROVEN** `tfr-masked-seed0-unit-cam` |
| T-ADD column + ripple + SUB identity | EXH 131,072 + Z3 | PROVEN | **PROVEN** `tfr-masked-seed0-unit-add` |
| T-MUL gate | EXH 65,536 halves + power-of-two scaling; recombination = U-MUL64 | PROVEN | **PROVEN** `tfr-masked-seed0-unit-mul` |
| T-BIT lanes | EXH per lane × background (U-BIT64 method) | PROVEN | **PROVEN** `tfr-masked-seed0-unit-bit` |
| T-SHIFT | Z3 via `twin.shift2` | PROVEN | **PROVEN** `tfr-masked-seed0-unit-shift` |
| T-CMP decisions on every delta in [−(2^32−1), 2^32−1], fold on every v < 2^32 | EXH, 8 shards | — | **PROVEN** `tfr-masked-seed0-cmp-s0of8` … `s7of8` (8/8; 329–703 s each) |
| T-DIV reciprocal bound on every divisor in [1, 2^32) + Z3 ±1 correction | EXH + Z3, 16 shards | smoke shard 1000/4096 PROVEN (E = 2.55e-15) | **PROVEN** `tfr-masked-seed0-div-s0of16-r2` … `s15of16-r2` (16/16; 276–599 s each; the first submission `…-div-s*of16` was KILLED_MEMORY at the 2^23 chunk size and is superseded) |

Negative controls: three mutated thetas (stride 8; ADD routed to the SUB lane;
pc_inc = 1 + 2^-52) are REFUTED by the step proof; opcodes 34..37 fail exactly as on the
shipped machine (reference intrinsics, witness X1 of the shipped proof) and are excluded
the same way. Not covered: I/O opcodes 30..33 (they run the shipped intercept), the
fetch and CAM lemmas (bounded, as for the shipped machine), and robustness of the
continuous divide seeds to a different libm `exp`/`log` (the E bound is measured on this
machine's torch).

### 1.6 Do the learned weights resemble the hand-built ones?

Compared position by position (the 217-cell machine is small enough that the weight
decompiler is not needed; its patterns are designed for the 0.5B-style layouts):

| unit | hand-built (census cell / shipped code) | learned | same function? same weights? |
|---|---|---|---|
| decode | equality `op == k` | centres = k | same |
| framing | +1, 4, 8, +1, 256, 128, 2^31, 2^32 | identical | same |
| routing (masked) | one-hot per (op, channel) | exactly the mask | same (structure was given) |
| add | SCALE 1e6 / 1e-6, mod 256 | 64 / 1/64, 256 | same circuit, different (dyadic) saturation scale |
| mul | ±1e6, gate 1, 1e-6, 2^16 (neg node removed by C4_OPT_MUL_LEAN) | 64, 4, 2^-8, 2^16 | same circuit, scale gauge spread over gate and down |
| bit | product +, combine (1,1,−1) (0,0,1) (1,1,−2) | product −, combine (1,1,+1) (0,0,−1) (1,1,+2) | sign-flipped twin |
| cmp | 3-node second difference, S = 1e4, ε = 1e-3; NE/LE/GE from EQ | 2-node bump (middle node off), EQ computed as 1 − LT − GT | **different circuit** (and one SiLU node fewer) |
| cam | 8 lanes of 1, sharp softmax | lanes (1,1,2,1,1,1,1,2), threshold 9 | different weighting, same decision on all 256 patterns |
| divide | wq = 1, seeds log d, log 16, sink 1 | wq = 1.5234375, seeds rescaled, sink = route = 0.0879 | same function, different gauge |

So the trained machine reaches the hand-built design where the structure was given
(routing) or the constant is forced (framing, radices), lands in sign/scale-equivalent
twins where the circuit has a gauge, and finds a genuinely different, smaller zero
detector in the compare unit.

## 2. Rung 2 — stock Qwen2.5-0.5B shape from random weights (`rung2_*.py`)

**Data** (`rung2_data.py`, `results/rung2_data.json` not committed): sequences are
`build_prompt(code)` + the reference frames (`frame_tokens`) + HALT, from the v2 model's
own module (branch `rebuild/05b-v2`, `4c8c322c`). Train: 4,000 random programs (half a
single ALU op on random 32-bit operands, half random straight-line programs with
stores/loads and ENT/LEA/ADJ), 1.39M target tokens. Eval (never trained on): 77 of the
88-corpus sample (11 excluded: longer than 4,096 tokens or 4,000 steps), 128 operand
programs (8 per ALU op, a separate RNG stream), 3 BNZ loop programs (not evaluated in
these runs). Targets are the reference tokens, which equal the v2 teacher's emitted
tokens on these programs (the corpus gates); the teacher's logits are saturated, so
logit distillation reduces to these targets.

**Loss / method**: cross-entropy + margin hinge on the frame positions, hard-example
replay (CEGIS-style), fp32, TF32 off, gradient checkpointing, one program per step.
"Exact" = teacher-forced argmax equal at every frame position, which is equivalent to an
exact autoregressive run.

| arm | trainable | optimiser | steps | wall | corpus-88 exact (best / final) | operand programs exact | token acc. 88 / ops / train | median first wrong frame offset |
|---|---|---|---|---|---|---|---|---|
| MASKED (v2 non-zero mask, values from random, w = sinh(u)) | 915,996 | Adam lr 1e-2 | 4,000 | 3,742 s, GPU 1 | 0 / 0 of 77 | 0 / 128 | 0.747 / 0.885 / 0.843 (best 0.789 / 0.886 / 0.867) | 6 |
| UNMASKED (stock HF init, all weights) | 494,032,768 | Adam lr 3e-4, bf16 moment buffers | 4,000 | 4,767 s, GPU 1 | 1 / 1 of 77 | 0 / 128 | 0.797 / 0.914 / 0.904 (best 0.844 / 0.918 / 0.923) | 6 |

Curves (every 250 steps) are in `results/rung2_masked_seed0.json` and
`results/rung2_unmasked_seed0.json`. Both plateau by step ~1,000–1,500. Frame offset 6
is the first byte of the AX value in the first frame: everything before it (markers,
PC bytes, copies) is learned, every arithmetic byte is not. A first attempt at the
unmasked arm with fp32 Adam states ran out of GPU memory next to other jobs (11.2 GiB
in use at the failure); the bf16-state optimiser fixed that, so no proxy was needed for
the reported run (a CPU 4-layer proxy was started and stopped at step 500: token accuracy
0.81 / 0.91, 0 exact). A second masked run at lr 3e-3 (`results/rung2_masked_seed0_lr0.003.json`, GPU 0,
3,385 s) reaches the same plateau: 0/77, 0/128, token accuracy 0.756 / 0.904 / 0.866
at step 4,000 (best 0.788 / 0.904 / 0.874).

**Why it stops here (measured, not projected):** neither arm learns a single arithmetic
byte; the masked arm, which has the exact non-zero support of a working machine, does
not do better than the dense model. The hand-built 0.5B relies on large exact gains
(e.g. `NORM_GAIN = 2^20`, per-unit SiLU gate gains of 512) and float32-ulp-thin margins
(`A5_CANONICAL_05B_BASIN.md`); rung 1 shows that each such gain needed a discrete snap
search even in a 4-parameter cell, and the 0.5B has ~10^5–10^6 of them coupled through
attention. Rung 1's method does not transfer by scaling up the gradient phase.

## 3. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

FEATURE_MATRIX.md, new row "**Trained from random weights**":

| | llmvm-qwen2.5-0.5b | llmvm-fp64 | llmvm-fp32 |
|---|---|---|---|
| Trained from random weights *[draft — AI-written, pending review]* | **not reached**: 4,000-step runs, masked to the v2 sparsity 0/77 corpus-88 and 0/128 operand programs exact, unmasked full model 1/77 and 0/128; both plateau at 0.8–0.9 token accuracy and first fail on the first AX value byte (`TRAIN_BYTEEXACT_FROM_RANDOM.md`) | **yes, with the routing sparsity given**: every weight drawn at random, trained + snapped to dyadic values; 1096/1096 corpus programs, 84,908/84,908 steps equal to the shipped machine; composed-step theorem PROVEN on the trained weights with every unit lemma PROVEN on its full domain (queue `tfr-masked-seed0-*`, 31/31); exactness needed a discrete snap search, restarts and per-unit curricula on top of gradient descent; dense routing not reached | not attempted |

STATUS_MAP_2026_11_23.md, new item: "F-train: fp64 twin trained from random (masked
routing) — 1096/1096 per step; step proof + all unit lemmas PROVEN on the trained
weights (`tfr-masked-seed0-*`, 31/31); seed 1 fails at the divide; unmasked routing
fails; 0.5B from random — FAIL (plateau at 0.8–0.9 token accuracy), rung 3 not started."

## 4. Reproduce

```
cd c4_release/c4_min/train_from_random
python teacher.py                                   # derives results/route_mask.json + wiring self-check
for g in dec,cam add mul bit cmp,shift div byte; do python train_rung1.py --stage 1 --seed 0 --units $g; done
python train_rung1.py --stage 2 --arm masked --seed 0
python gate_corpus.py --theta results/rung1_masked_seed0.json --shard 0/4   # ... 3/4
python submit_jobs.py results/rung1_masked_seed0.json                      # queue proofs
PYTHONHASHSEED=0 python rung2_data.py
python rung2_train.py --arm masked     # / --arm unmasked / --arm proxy --device cpu
```
