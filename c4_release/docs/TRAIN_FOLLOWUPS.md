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

@@TASK1@@

## 2. 0.5B from random, unit by unit

@@TASK2@@

## 3. llmvm-fp32 rung 1: the limb machine from random weights

@@TASK3@@

## 4. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

@@MATRIX@@

## 5. Reproduce

@@REPRO@@
