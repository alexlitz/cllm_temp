# INTERPRETABILITY_ON_MINFLOP.md — scoring standard interpretability techniques against a hand-built 567-U machine

> **BROAD-BATTERY RETEST (2026-10-24):** every verdict in this doc was re-run on broad seeded batteries — see [`INTERP_BATTERY_RETEST.md`](INTERP_BATTERY_RETEST.md) for SURVIVES / BATTERY-CONDITIONAL labels per claim.
>
> **PROOF LAYER (2026-11-13, W-A4):** this doc's instrumented substrates (`build_alu_ffn`, `build_read_head`) now have named all-inputs lemmas + Z3 — see [`INTERP_WAVE1_PROOF.md`](INTERP_WAVE1_PROOF.md) (`analysis/interpretability/proof_wave1.py`).

Branch `task-interp` @ 3bed8790. Analysis-only: no model code modified, no
byte-exact gate at stake. All runs
`PYTHONHASHSEED=0 OMP_NUM_THREADS=4`, CPU-only, RSS < 1 GB.

Reproduce: `python analysis/interpretability/run_all.py` (runs all six
techniques, writes `analysis/interpretability/results/*.json` +
`results/SUMMARY.md`).

## The experiment (reverse interpretability)

The min-flop c4-VM transformer (`Fp64WholeFullISAVM`, whole-model U = 567:
core 487 + the 80-U fp32 RoPE READ head — `docs/FP32_ROPE_HEAD_REPORT.md`) is
HAND-CONSTRUCTED: every nonzero's causal role is documented (§591 SiLU add,
§593 direct SwiGLU mul, §574 zero-detector, §597 shift, the RoPE READ head,
the nibble-match CAM, the one-hot dispatch). So unlike normal interp work we
can score the TECHNIQUES against known ground truth, not just admire outputs.

### What was instrumented (honest scope)

The 567-U machine is a collection of cells + one real attention head, not a
monolith. We instrumented:

* **READ head** — the real `blogspec_model.Attn`, built exactly as
  `IOPositionBuffer._read_run_rope_sink` builds it (same helpers, same 80
  designed weights, fp32). **Fidelity gate: the instrumented forward is
  byte-exact vs the production `read_run_neural` path** (256/256 bytes).
* **CAM** — the real `examples.clever_realtime_cells.MemoryCAMCell`.
* **ALU** — the reference cells (`examples/clever_fp64_blogspec_alu.py`) where
  their weights are on the compute path, plus a matrix-form SwiGLU FFN
  (`common.build_alu_ffn`) carrying the designed §591/§593/§574 weights as
  W_up/W_gate/W_down — used by the gradient/decomposition/SAE techniques.
* **Dispatch** — the one-hot decode + 7-channel commit-mux
  (`clever_vm_fullisa._sequencer_dispatch_nonzero` semantics) materialized as
  matrices (a 16-op representative subset; census totals stay authoritative).

Ground-truth registry: `common.ground_truth_registry` enumerates 214 designed
units (80 read_head + 10 cam + 124 alu) with role + predicted patch effect.

## SCORECARD

| # | technique | score | verdict |
|---|-----------|-------|---------|
| 1 | attention-pattern analysis | **7/8** pattern claims match designed truth | RECOVERS |
| 2 | activation/weight patching | 16 patches: 6 confirmed, 1 partial, 8 no-effect, 1 catastrophic | SHARPEST causal map; also exposes doc-vs-reality gaps |
| 3 | linear probing | 4/12 clean hits + 7 correctly-negative + 1 textbook FALSE POSITIVE (train R2 1.00 → eval −0.93) | truth-matching where it claims, misleading exactly under correlation |
| 4 | gradient attribution (input-grad + IG) | ALU top-2 precision **0.50** (IG 0.50); READ head grads flag patch-inert weights | MISLEADS (saturation + sensitivity-vs-importance) |
| 5 | SVD + NMF | SVD eff-rank 9 vs 6 designed families; NMF purity **0.77**; dispatch rank 16 == n_ops EXACT | PARTIAL |
| 6 | tiny SAE (4× dict, L1, held-out eval) | ALU **5/5** families get dedicated atoms (recon R2 1.000); READ **8/8** bit-lanes selective atoms (recon 0.998) | BEST feature-level recovery |

## The most interesting findings, both ways

### Where techniques WORK

1. **Attention patterns name the READ head's roles almost perfectly** —
   self-mass ≈ 1.0 on the query's own position, sink mass < 1e-3, entropy
   ~1e-14, self-score == the designed SCALE 60.0 (min margin 5+ logits), and
   the pattern is provably about POSITION not value (control buffer with
   uncorrelated bytes: argmax==self 100%). CAM: hard one-hot select
   (winner weight > 0.999 on unique match), ZFOD-0 on miss.
2. **Patching gives an exact, sparse causal map on load-bearing weights**:
   swapping the JMP/JSR one-hot rows swaps EXACTLY those two commit patterns
   and nothing else; zeroing PSH's wACT delta touches only PSH; zeroing the
   matrix-FFN carry detectors severs exactly the overflow signal.
3. **Linear probing agrees with construction-truth everywhere it renders a
   verdict**: byte value decodes perfectly from the 8 value-bit lanes (R2
   ≈ 1.0 held-out) and NOT from the rotary lanes (R2 −3.9); the RoPE offset
   code is correctly NON-decodable by a linear probe; the neighbour's byte is
   correctly absent; ALU sums/carries decode exactly where designed; operand
   A decodes only PARTIALLY (R2 0.58) — exactly as the construction predicts
   (a is entangled in a·b and a+b, never stored alone).
4. **The SAE recovers the designed features** — on a hand-built machine the
   dictionary cleanly rediscovers the machine's own feature set: 5/5 ALU op
   families get dedicated atoms (fires-on-family 0.27–0.95, off-family ~0),
   and all 8 READ bit-lanes get selective atoms. The cleanest-possible
   testbed answer to "do SAE features align with real units": YES, when the
   units are the true generative features.

### Where techniques FAIL or MISLEAD (the honest half)

1. **The READ head's attention is causally INERT for its own task.** Patching
   shows ZEROING ALL OF W_k (destroying attention entirely) leaves every read
   byte-exact: the head's output is `x + attn@W_o` and the residual `x`
   already carries each row's own bits. All 80 documented weights — the
   "position gather machinery" the patterns so beautifully display — are
   redundant for self-reads. Pattern analysis (and gradient magnitude on
   W_v/W_o, mass 288/2304) actively over-claims here; only patching reveals
   the redundancy. (The attention IS load-bearing for cross-row reads and the
   ZFOD guard, which the self-read battery never exercises.)

   > **ERRATUM (2026-10-16, INTERP_SPD.md §2(c); re-verified with the unmodified
   > `common.build_read_head`).** The W_k result is an artifact of the single
   > test buffer `BUF` (bit 0 set in all 64 bytes, bits 1–7 exactly 32/64 ones,
   > so the uniform blend 32/65 < 0.5 happens to decode correctly). On random
   > buffers zeroing W_k is exact on **0/50** (16-byte and 64-byte); zeroing W_q
   > 1/50 and 0/50; zeroing W_v stays **50/50**. Correct statement: the head is
   > **removable** (zero V or O → the residual carries the bits; minimal
   > zero-patch circuit = ∅, INTERP_ACDC holds) but **not inert** — Q/K are
   > individually load-bearing, because broken attention with V/O intact writes
   > a corrupting mean-bit blend. It is a redundant writer that must not
   > malfunction, not dead machinery.
2. **Census-decorative weights.** Several declared torch Parameters
   (`MemoryCAMCell.value_read`, `MulCell.w_up_pos`, ...) are NEVER READ by
   their forward — the compute runs on module constants (`swiglu_mul`,
   `zero_detect`). Patching the "weights" is a no-op; an analyst would score
   them causal from the census docs and be wrong. Weight-level interp on
   declared Parameters ≠ interp on the compute path.
3. **Gradient attribution misleads twice.** (a) It assigns large gradient to
   designed-ZERO positions (sensitivity to a weight that could exist, not
   importance of one that does) — READ-head off-designed W_v grad mass (3488)
   EXCEEDS on-designed mass (288). (b) It assigns ~0 to the §593 neg node:
   its SiLU is saturated (locally flat), so both input-gradients and
   integrated gradients miss a designed-causal unit → top-2 precision 0.50.
4. **§593's SCALE is causally inert at 16-bit operand width**: patching
   SCALE 1e6 → 1 changes NO product (silu(a)+silu(−a) = a·tanh(a/2) ≈ a for
   |a| ≫ 4, and the cell rounds). The "load-bearing" sharpness constant only
   matters for tiny operands.
5. **CAM naive predictions are wrong in both directions**: zeroing one match
   lane kills EVERY read (the exact-match test requires score == 8), while
   temperature 40 → 1 changes nothing (the select is realized by ARGMAX, not
   the softmax weights). The softmax you can see in a pattern is not the
   mechanism that computes the answer.
6. **The latest-write-wins memory semantic is invisible to every technique**
   at cell level — it lives in the dict/scan layer; the cell's argmax
   tie-break is first-match. A structural blind spot of weight/activation
   interp on this machine.
7. **SVD does not reveal the designed block count** (effective rank 9 vs 6
   designed families; the scale heterogeneity of the designed weights — 1e6
   vs 1e-6 — dominates the spectrum). NMF at k = #families recovers them at
   0.77 purity, and the dispatch one-hot is nailed exactly (rank = n_ops).

## Files

* `analysis/interpretability/common.py` — instrumented model + ground-truth
  registry (214 units) + READ-head fidelity gate.
* `t1_attention.py` … `t6_sae.py` — one per technique; each writes
  `results/t*.json`.
* `run_all.py` — the scoring harness; writes `results/SUMMARY.md`.
* Golden 174ece66/e50521f3/1c04c3fd untouched (analysis-only, examples/ and
  c4_min/ unmodified).
