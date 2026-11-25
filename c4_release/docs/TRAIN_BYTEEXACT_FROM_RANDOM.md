# Training from random weights to byte-exact

*[draft — AI-written, pending review]*

Branch `train/byteexact-from-random` (off `minflop-canonical` `1b64e564`). Code:
`c4_release/c4_min/train_from_random/`. Status words as in the proof ledger:
**PROVEN** = a completed exhaustive/Z3 run says so on the stated domain (job id given);
**queued** = submitted, no verdict yet; **BATTERY** = sampled evidence; **measured** =
an end-to-end run that finished.

## 0. Summary

RUNG1_SUMMARY

RUNG2_SUMMARY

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

UNIT_TABLE

### 1.3 What was hard (measured failure modes, in order of discovery)

FAILURES

### 1.4 Composed machine and the 1,096 corpus

STAGE2

### 1.5 Proofs on the trained weights

PROOFS

### 1.6 Do the learned weights resemble the hand-built ones?

RESEMBLANCE

## 2. Rung 2 — stock Qwen2.5-0.5B shape from random weights (`rung2_*.py`)

RUNG2

## 3. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

PROPOSED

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
