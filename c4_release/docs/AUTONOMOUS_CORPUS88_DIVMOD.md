# 88-corpus with DIV/MOD live: 86/88 byte-exact (2026-11-21)

First complete-ISA corpus runs on the autonomous stock-Qwen2.5-0.5B VM, in the
worktree branch (autonomous/qwen05b-base-wip), from the divmod integration
cherry-picked from canonical (9f4b5873 + validator deps from 9ee0d6c3).

## Results (both genuine AR loop: input_ids only, default causal mask)

| build | passes | failures |
|---|---|---|
| `autonomous_qwen05b_divmod` (plain) | **85/88** | 450 mismatch, 451 + 750 timeout |
| `autonomous_qwen05b_divmod_phasecomp` (this work) | **86/88** | 450, 451 (both timeout) |

Plain run: 69,397 physical forwards, 134,522 checked tokens, 2,311 s (GPU 1).
Phasecomp run: 64,013 forwards, 131,556 tokens, 1,819.5 s. Reports preserved at
`analysis/autonomous_qwen05b/corpus88_divmod_{plain,phasecomp}.json`. The
divmod CUDA gate re-verified in this worktree before running: 34/34 all_exact
(893/896 channels, FFN max 4102/4864); the phasecomp build passes the same
34/34 (894/896 channels).

## The phasecomp wrapper (new: `autonomous_qwen05b_divmod_phasecomp.py`)

Chains `autonomous_qwen05b_divmod.build()` (CPU) with
`autonomous_phase_compensation.compile_phase_compensation()` (imported from the
canonical fork), then moves to device. Uses the single reserved scalar channel
(893 + 1 = 894 of 896) and the measured FFN headroom (L8 2642 / L9 4064 / L10
3762 free vs +16/+906/+160 needed).

- **750 rec_sum_0 (300 steps): pass** — reproduces the phasecomp doc's
  296-frame claim on the divmod base.
- **450/451 loop_sum: the failure MOVED, not closed.** Pre-compensation the
  step-357 read returned aliased garbage (0xF4 -> 0xf4f4f4f4, the baseline
  signature); post-compensation the same read (step 357, offset 21, both
  programs at the IDENTICAL index 12,516) returns 0x00 — the absent-word
  value. Position ≈ 12.9k. This matches the phasecomp doc's own scope note:
  address-phase compensation is in, the **recency lane is not** ("at age
  20000, R800 loses 412625 against a fresh sink, exceeding the 193600 content
  margin; no recency setting changes are part of this checkpoint"). The
  0xF4 -> 0x00 transition pins the root to the CAM's positional
  address/recency machinery at ~13k positions — not arithmetic.

## Earlier same-session measurements (context)

- Mainline (this branch's autonomous_qwen05b.py, cmp+lc_pos battery 34/34):
  interim non-divmod corpus subset 22/52 — every failure is a LEA instruction
  the mainline never wired (the divmod base has LEA). Not a regression; the
  mainline/divmod lineage reconciliation is future work.
- Ceiling arithmetic: the coordinator's 71+11=82 assumed the baseline's four
  mismatches persist; 325/326 are fixed in the divmod snapshot (normalization
  evidence landed between the baseline and the fork), hence 85 plain / 86
  with phasecomp.

## Remaining

1. 450/451: the recency-lane age wall at ~13k positions (design change, not a
   one-unit fix — the phasecomp doc scopes it out).
2. Mainline reconciliation: port this branch's cmp rows-29-32 / lc_pos /
   fetch2-L1h6 wins into the canonical lineage (its own cmp already passes;
   the port is optional consolidation, not a correctness gap).
