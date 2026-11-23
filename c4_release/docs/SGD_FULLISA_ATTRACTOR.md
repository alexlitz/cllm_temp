# Full-ISA SGD-stable byte-exact attractor — scaling #910 to all 31 core ops (2026-11-20)

Question: does the #910 construction (bounded softmax-LUT primitive + margin loss +
decoupled weight decay = byte-exact weights as a STABLE SGD attractor) scale from its
representative 6-op subset to the FULL 31-op core of the min-param machine's ISA?

## E2 update (2026-11-23) — private key lanes, and the composed stepping machine

Two follow-ups to the read-out-level result below, both run (no projections).
Scripts: `c4_min/_agent_sgd_fullisa_private_lanes.py`, `c4_min/_agent_sgd_composed_machine.py`;
results `c4_min/_agent_sgd_fullisa_private_lanes_results.json`,
`c4_min/_agent_sgd_composed_machine_results.json` (+ `*_run.log`, `*_long_results.json`).

### CORRECTIONS to the 2026-11-20 text below (kept for the record, superseded here)

1. **The attributed cause was wrong.** The text below blames "mirrored-lane comparisons"
   and "ops sharing the A lane … one perturbed row moves several ops' keys at once".
   `W_key` is `[op, lane]`: a row belongs to ONE op, so a perturbed row cannot move
   another op's key. The measured cause (ablation below) is that every op's row reads
   ALL lanes, including the ones its construction leaves at 0 — unused lanes carry
   0..255 operand values, so their perturbed coefficients inject key noise. 6-op
   subset: 8 lanes. Full ISA: 17 lanes.
2. **"~3× narrower" was grid resolution.** On a finer shared σ grid (20 trials) the
   subset's static basin is 3e-4 and the full ISA's is 2e-4 (75% of trials still hold at
   3e-4) — 1.5×, not 3× (the old grid jumped 1e-4 → 1e-3).
3. **"0% recovery at σ=1e-3" was an optimizer-step artifact, not a missing attractor.**
   Adam's per-parameter step is ≈ lr; lr 1e-3 is itself a kick larger than a 2e-4 basin
   (at σ=3e-4, where the perturbed model is still 99.9% correct, 40% of trials fail to
   reach 100% within 300 steps). At
   lr 1e-4 the SAME shared-lane model recovers 100% of trials at σ=3e-4 and σ=1e-3.

### (1) Private key lanes — does the basin return to the 6-op subset's 3e-4? YES

A private lane = structural sparsity of the key table: a fixed 0/1 `lane_mask[op, lane]`
multiplies `W_key`, so an op's key reads only the lanes its construction uses
(architecture, non-trainable; 36 live entries instead of 527). Same data (992
teacher-forced steps), K=8, T=30, same σ grid, 20 perturbation trials, 1678 s, 0.77 GB.

Static basin (largest σ at which 100% of trials stay 100% byte-exact):

| model | lanes read per op | ALL | linear | nonlinear | decision | memory-state | hold at 5e-4 / 1e-3 |
|---|---|---|---|---|---|---|---|
| #910 6-op subset (git `826b1a4a`) | 8 (shared) | **3e-4** | — | — | — | — | 95% / 10% |
| full ISA, shared lanes (committed) | 17 (shared) | 2e-4 | 3e-4 | 3e-4 | 2e-4 | 2e-4 | 0% / 0% |
| full ISA, private lanes for the DECISION family only | 17 (decision: 1–2) | 2e-4 | 3e-4 | 3e-4 | **≥5e-3** (grid top) | 2e-4 | 0% / 0% |
| full ISA, private lanes for ALL ops | 1–2 | **3e-4** | 3e-4 | 5e-4 | **≥5e-3** | 3e-4 | 90% / 45% |

GD recovery (AdamW, wd 1e-4, margin loss, 5 trials; "rate" = trials back to 100%):

| model | σ=3e-4 | σ=1e-3 | σ=3e-3 |
|---|---|---|---|
| shared, lr 1e-3 × 300 | 60% | 0% (final 91.2%, decision 61.7%) | 0% (91.3%, decision 59.0%) |
| shared, lr 1e-4 × 1500 | 100% | **100%** | 0% (97.9%, decision 95.0%) |
| private-decision, lr 1e-3 × 300 | 60% | 20% (98.2%, decision 100%) | 20% (decision 100%) |
| private-decision, lr 1e-4 × 1500 | 100% | 100% | 0% (98.7%, decision 100%) |
| private-all, lr 1e-3 × 300 | 100% | **100%** | **100%** |
| private-all, lr 1e-4 × 1500 | 100% | 100% | 100% |

Reading: private lanes for the decision family alone fix the decision family completely
(its lanes are booleans, so its basin jumps to the top of the grid and it recovers 100%
everywhere), but the whole-model width stays 2e-4 because linear / memory-state rows
still read every lane. Private lanes for all ops return the whole-model basin to the
subset's 3e-4 — and hold better past it (90% vs 95% at 5e-4, 45% vs 10% at 1e-3) — and
make the model recover from σ=3e-3 in every trial, where the shared model never does.
The #918 straight-through decode on/off made no static difference and no qualitative
recovery difference (`*_noST` arms in the JSON).
The remaining ceiling is the one #910 already named: a unit coefficient on a 255-valued
lane tolerates 0.5/255 ≈ 2e-3 before the key leaves its snap cell.

### (2) The read-out composed into a stepping machine, gated on real corpus programs

**Machine.** 32-bit c4 semantics (the fp64 package's compiler ABI): PC / AX / SP / BP +
word/byte memory. Every byte of every next-state register, and every byte of every
store's address and value, is decoded each step by the same bounded LUT
(`W_key[40 ops, 6 roles, 37 lanes]`, T=30, the `2v·x−v²` head); the decoded bytes ARE the
next state, so one wrong byte corrupts everything after it. Memory reads are a bounded
softmax CAM with a zero sink (T=200, no trainable weights).
**Fixed plumbing** (same split as #910's QUOT/CMP/GMEM lanes): instruction fetch, the
candidate lanes (operand bytes, carry/borrow booleans, exact MUL/DIV/MOD/bitwise/shift
words, signed-compare booleans, address adders, branch-resolved targets), and the
latest-write-wins store. The trainable part routes and decodes: ADD/SUB are genuine
4-lane linear keys with ∓256 carry coefficients, NE/LE/GE are linear boolean
combinations, everything else selects one lane.

**Programs.** `tests/test_suite_1000.py::generate_test_programs` (1096), compiled with
the fp64 package compiler. The reference step was validated on ALL 1096 against the
package interpreter's final registers and the corpus expected values. Gate sample: 50
programs stratified over the 16 categories (2,877 VM steps, 53,440 byte read-outs); a
disjoint stratified held-out 50 (2,350 steps); 42 hand-assembled supplementary programs
for the core ops the corpus never executes (OR XOR AND SHL SHR GE BNZ LC SC NOP) — all
31 core ops have executed runs. A program is byte-exact iff the autoregressive run
matches the reference at every step (4 registers + every store) and halts with AX equal
to the expected value.

**AR vs teacher-forced.** The sweeps use a batched teacher-forced evaluator; its
per-program verdict was checked against the genuine AR machine at W0, under 20 perturbed
weight draws (σ 5e-5 … 3e-3) and on trial 0 of all 18 recovery configurations:
identical verdict sets every time.

**Results** (3030 s, 1.03 GB; both arms share W0 behaviour — the mask only matters off W0):

- **W0, autoregressive: 50/50 gate, 50/50 held-out, 42/42 supplementary, and the FULL
  CORPUS 1096/1096** (84,908 VM steps, 1.57M byte read-outs), min margin 1.000.
- **(a) PRESERVED:** AdamW and SGD at lr 1e-3 / 1e-4 × 400 steps, and AdamW lr 1e-3 ×
  12,000 steps: gate 50/50, held-out 50/50, grad-norm 0 at W0, no NaN, AR-confirmed.
- **(b) Static basin** (50/50 gate programs in all 20 trials): **shared 1e-4, private
  5e-4.** Shared: 46.5/50 mean at 2e-4, 19.8/50 at 3e-4, 2.5/50 at 5e-4 (full corpus
  1025 / 395 / 26 of 1096 over the first 5 trials). Private: 50/50 and 1096/1096 through
  5e-4; 21.1/50 at 1e-3; 0 at 2e-3.
- **(c) Recovery** (perturb, then GD on the gate sample's step rows; 5 trials; a
  percentage is the share of trials that return to 50/50 gate programs):

| arm | σ | AdamW lr 1e-3 × 300 | lr 1e-4 × 1500 | lr 1e-5 × 4000 |
|---|---|---|---|---|
| private | 3e-4 | 50/50 in 100% (corpus 1096) | 100% (1096) | 100% (1096) |
| private | 1e-3 | 80%; mean 43.8/50; corpus 971.4 | **100%**; held-out 50/50; corpus **1096/1096** | 100%; held-out 49.8; corpus 1093 |
| private | 3e-3 | 20%; mean 38.0/50 | 0%; mean 16.4/50 | 0%; mean 10.4/50 |
| shared | 3e-4 | 0%; mean 0.0/50 (GD destroys 23.4 → 0) | **100%**; held-out 49.4; corpus 1074.8 | 100%; held-out 49.8; corpus 1083.8 |
| shared | 1e-3 | 0% | 0%; mean 31.8/50; corpus 560.6 | 0%; mean 17.4/50 |
| shared | 3e-3 | 0% | 0% | 0% |

  After private-lane recovery at σ=1e-3 the supplementary battery sits at ~40/42: GD
  only repairs rows it has data for, and the gate sample never executes those ops.

- **(a′) Long-run weight-decay equilibrium — NOT byte-exact (new negative result).**
  PRESERVED above is a zero-gradient statement: on the plateau the margin loss is 0, so
  the only force is weight decay, shrinking every coefficient by lr·wd = 1e-7 per step.
  After ≈16.5k steps a 255-valued lane's key crosses the LUT's 0.5 snap boundary and
  the loss engages. Run to 60,000 steps (gate/held-out programs, AR-confirmed at the end):

  | optimizer (decay/step 1e-7) | step 15k | step 20k | step 60k |
  |---|---|---|---|
  | AdamW lr 1e-3, wd 1e-4, private | 50/50 | **0/50** (rows 97.0%) | 0/50 (never returns) |
  | AdamW lr 1e-3, wd 1e-4, shared | 50/50 | **0/50** (rows 95.5%) | 0/50 (rows 93.4%) |
  | SGD lr 1e-3, wd 1e-4, private | 50/50 | **diverged** (coefficients to −2.1, rows 39%) | 0/50 |
  | AdamW lr 1e-4, wd 1e-3, private | 50/50 | 50/50, held-out 49/50 | 49/50, held-out 46/50 (rows 99.994%) |
  | AdamW lr 1e-3, **wd 0**, private and shared (30k steps) | 50/50 | 50/50 | 50/50 at 30k (nothing moves) |

  So in this construction weight decay is not what keeps the machine exact — it is what
  eventually breaks it. At lr 1e-3 the step taken when the loss first engages (Adam ≈ lr
  per parameter; SGD ∝ a large gradient) is bigger than the basin; at lr 1e-4 the
  equilibrium is gentler but still leaks rare large-valued rows. #910's 400-step
  protocol (and the 12,000-step run here) ends before decay reaches the boundary, so it
  cannot see this. Byte-exactness under weight decay is a finite-horizon property
  (≈16k steps at decay 1e-7/step); with wd = 0 the plateau is stationary.

**Verdict for the composed machine.** Byte-exact on the whole corpus at W0 and
GD-preserved: yes, both arms. Attractor: with private lanes, yes through σ=1e-3 at
lr ≤ 1e-4 (every trial returns to 50/50, and the recovered weights are byte-exact on all
1096 programs); with shared lanes only through σ=3e-4, and there the recovery
generalizes imperfectly (≈1075–1084 of 1096). Not an attractor at σ=3e-3 in either arm
within these budgets. And with weight decay on, exactness does not survive past the
≈16k-step decay horizon in any optimizer setting tried ((a′)); the "stable attractor"
statement holds for wd = 0 or for horizons short of that.

**Scope limits.** (i) The plumbing lanes are exact fixed functions; this gates the
trainable routing/decoding and the state feedback loop, not learned arithmetic.
(ii) Basins are measured on the corpus's operand distribution — the composed private
basin (5e-4) is wider than the uniform-random-byte read-out's (3e-4) because corpus
bytes are mostly small. (iii) Byte memory is the package's value-per-slot model.
(iv) The 12,000-step preserved run shrinks unit coefficients only to 0.9988 (weight
decay 1e-7/step), inside the LUT's snap tolerance; (a′) goes past it and fails.
(v) Recovery runs are ≤4,000 steps, far inside that horizon; they say nothing about
recovery followed by long training with weight decay.

## What was built

`c4_min/_agent_sgd_fullisa.py` (self-contained, CPU fp32, RSS-polled) extends the #910
reference (`826b1a4a`, reconstructed from that commit — the original branch is gone):

- **31 ops**: IMM LEA ADD SUB MUL DIV MOD OR XOR AND SHL SHR EQ NE LT GT LE GE LI LC
  SI SC PSH JMP BZ BNZ JSR ENT ADJ LEV NOP — the census "31-op core" (I/O-boundary ops
  excluded, as in the census).
- **Nonlinear value ops** (MUL MOD OR XOR AND SHL SHR DIV) read out FIXED exact
  plumbing lanes (the #910 QUOT pattern generalized: FMUL/FMOD/FOR/FXOR/FAND/FSHL/FSHR).
- **Decision ops** (the 6 compares; res IS a boolean) use the #918 NON-SATURATING
  straight-through-on-key softmax (crisp forward, softmax backward).
- **Inverted comparisons** (NE/LE/GE) read mirrored boolean lanes written by the fixed
  plumbing — one coefficient per key row everywhere.
- **Branch ops** (JMP BZ BNZ JSR): RESULT echoes AX (linear key on A); the branch
  *decision* rides the flag pathway, which this substrate does not head-decode — stated
  so the claim's scope is exact.
- Same substrate otherwise: ONE shared weight-tied ALU block applied 8× per step, the
  `2v·x−v²` argmax head, the identical protocol functions.

## Measured results (the honest bar: full pass, or the per-family map)

Construction (full run, 992 teacher-forced steps — 32/op; byte-exact at every swept T ∈ {10,20,30,40,60}):

- **100% byte-exact at W0 across all 31 ops and all 4 families**
  (linear / nonlinear-value / decision / memory-state), min margin 1.0000,
  Lipschitz ≈ 60.6 (vs #907's 2.56e6 — 4.3e4× smaller).
- **(a) PRESERVED: HELD** — AdamW lr 1e-3, 400 steps: grad-norm 0.0 at the attractor,
  100% byte-exact throughout, no NaN.
- **(b) ATTRACTOR — the scaled finding** (full run, 992 teacher-forced steps, 5
  trials/σ): recovery is 100% at σ=1e-4 (all families return to byte-exact under GD —
  attribution run below) but **0% at σ=1e-3 within the 300-step GD budget** (final
  95.7%, i.e. close-but-not-exact). #910's 6-op subset recovered at σ=1e-3 — the full
  ISA's recovery basin is ~3× narrower, still **~500× wider than #907's 2e-7**
  (static basin: 100% hold at σ≤1e-4, 0% at σ≥1e-3 → width exactly 1e-4).
- Lipschitz at the chosen temperatures: 177 at T=10, 99 at T≥20 (vs #907's 2.56e6 —
  1.4e4× smaller); PRESERVED held for AdamW AND SGD at lr 1e-3/1e-4 (plain Adam's
  coupled-wd artifact reproduces, as #910 documented).
- **Per-family resistance map at σ=1e-3** (the "which families resist and why"):
  linear 100% / nonlinear-value 96.5% / decision 72.9% / memory-state 93.2%.
  Worst ops: LE (21 wrong), LT (17), SC (17), GT (14), MUL (8), PSH (7).
  Cause (structural, by construction): the mirrored-lane comparisons (NE/LE/GE share
  their lanes with EQ/GT/LT) and the twelve ops keyed on the single A lane form the
  densest coupling in the shared [31×17] key matrix — one perturbed row moves several
  ops' keys at once, and margin-loss GD from the perturbed point finds a joint plateau
  short of 100%.

## Verdict

- **Full-ISA byte-exact + PRESERVED: YES** (stable under GD at real LRs).
- **Full-ISA ATTRACTOR: YES at σ≤1e-4; the basin is ~3× narrower than the subset's**
  — the honest scaled statement of #910. The narrowing is attributable to lane sharing
  (measured above), suggesting per-op private key lanes (a width cost) or the #918
  per-op treatments would recover the subset's 3e-4 — not attempted here.

## Honest scope limits

- This is the ISA read-out level of #910's substrate (K recurrent blocks, one shared
  ALU), not the composed production machine (no PC/stack/memory system, no corpus
  battery) — same scope rule as #910, now with every op family present.
- The saturating-#907 contrast gadget in the script is the illustrative toy (its Lip
  probe reads 0 in a dead-gradient flat region); #907's real 22-block numbers remain
  the authoritative repeller contrast.

Run: `PYTHONPATH=<repo> python c4_min/_agent_sgd_fullisa.py` (SGD_QUICK=1 for smoke).
Results JSON: `c4_min/_agent_sgd_stable_byteexact_results.json` (overwritten by this
script — the full run's numbers are the authoritative record; the #910 subset JSON
lives in git history at `826b1a4a`).
