# OPTIMIZER.md — the DECOMPILER-DRIVEN WEIGHT OPTIMIZER (task-optdecomp)

> **PROOF LAYER (W-B):** every landed pass now has an equivalence proof at the
> interp_proof standard — [`INTERP_OPT_PROOF.md`](INTERP_OPT_PROOF.md)
> (`analysis/interp_optimizer/proof_passes.py`): P3 magic-fold ∀ all pairs,
> MUL_LEAN ∀ 2⁶⁴ 32-bit pairs, MEM_ORD latest-wins exhaustive + Z3.

The weight-level linter/optimizer from the class survey, made real: **decompile
the min-flop's hand-authored weights to a structure IR -> run dead-code /
peephole passes over the STRUCTURE -> regenerate the weights through the real
builders -> gate on byte-exactness after every pass.** A pass that saves U but
fails ANY gate is REJECTED and recorded (negative results are results).

Pipeline: `analysis/optimizer/optdecomp.py` (results JSON:
`analysis/optimizer/results/optdecomp_results.json`).  Reproduce:

```
PYTHONHASHSEED=0 PYTHONPATH=. python analysis/optimizer/optdecomp.py     # CPU, ~40 s
```

It reuses `analysis/decompiler/weight_decompiler.py` (symbols-ON provenance) +
the census machinery (`examples/clever_fp64_machine_census.py`) as its
decompile/regenerate front- and back-end.

---

## The passes and the ledger (fp64-whole machine)

U = whole-model unrolled census + the 80-U fp32 RoPE READ head.  Gates, run
after EVERY pass incrementally:

| gate | what |
|---|---|
| A | per-op ALU battery (ADD/SUB/MUL/DIV/MOD/OR/AND/XOR/SHL/SHR/CMP, 3k + edges each, L-inf=0) |
| B | §653 div battery `--n 20000` **+ adversarial** exact-quotient / small-divisor / byte-boundary lanes (n≈6.5k) |
| C | 39-op syscall program (`verify_syscalls_fp64`: reg/mem/stdout L-inf=0) |
| D | coreutils `echo`/`wc`/`seq` on `Fp64WholeFullISAVM` CPU, stdout == `gcc -m32 -std=c90` |
| E | structure fidelity: weight-decompiler DSL round-trip through the real builders, byte-identical |
| F | census re-count (the U ledger) |

| pass | evidence class | U (whole-model) | gates |
|---|---|---|---|
| baseline (pre-optimizer) | — | 567 | ALL PASS |
| **P1** §593 neg-half collapse (6-weight motif -> 3) | **by-construction** | 567 -> **528** (−39) | ALL PASS |
| **P2** census-decorative param removal (`b_gate`, `carry_thresh`) | **by-construction** | 528 -> **524** (−4) | ALL PASS |
| **P3** §555 MAGIC-floor fold (given `round()` snap + ±1 correct) | **by-redundancy** | 524 (−0 census; −1 runtime-layer constant `2^52`) | ALL PASS |
| LANDED default-ON (clean env) | — | **524** | ALL PASS |

New census headline (default build): **distinct 21 / looped 217 / unrolled 444**
(was 21 / 231 / 487).  The `=0` escape hatch (`C4_OPT_MUL_LEAN=0
C4_OPT_DROP_DECOR=0 C4_OPT_MAGIC_FOLD=0`) reproduces the pre-optimizer
21/231/487 build exactly — the flag-OFF branch IS the original code path, and
both sides pass every gate.

### Kill certificates (the envelope honesty rule)

* **P1 [by-construction]** — `silu(−SCALE·a)` is EXACTLY `0.0` in fp64 for
  every `a` in the node's complete domain: all 65,536 values of [0, 65535]
  (16-bit MUL halves) and both bits {0, 1} (`exp(−1e6)` underflows to `0.0`),
  proven exhaustively in `prove_neg_half_exact` (incl. bitwise equality of the
  6-weight and 3-weight products over the full domain — `x + 0.0 == x`
  bitwise for every IEEE double, so the kill is safe for ANY `b`, ANY batch).
  This upgrades ACDC's measured "behaviorally 3 weights" recall-miss and
  wave-2's 6 dead −SCALE edges from by-envelope to by-construction.
* **P2 [by-construction]** — static no-read proof: `AddSubCell.b_gate` (the
  documented-but-UNROUTED gate bias — wave-2's doc/code drift) and
  `AddSubCell.carry_thresh` (threshold served by `mod_base` in `_column`) are
  never referenced by any forward-path method (`prove_decor_unread`).
* **P3 [by-redundancy]** — the §555 MAGIC floor `((qf−0.5)+2^52)−2^52` +
  `round()` snap folds to ONE `qf.round()`: the only divergent cases are the
  MAGIC path's half-even ties at exact odd integers `qf`, which the ±1
  remainder correction (kept in the build) restores.  Verified on the 20k
  battery + a 6.5k adversarial battery aimed exactly at the identity's edge
  (exact quotients `a=k·b` across odd/even `k`, small divisors 1..4096,
  byte-boundary and pow-2 divisors with ±1 near-miss dividends) — L-inf 0/0.
  Saves 1 weight position at the RUNTIME layer (the `2^52` constant); the
  census's DivModCell line is the reference-cell accounting and is unchanged.

### REJECTED passes (by-envelope-only — NOT harvestable)

| # | candidate | why rejected |
|---|---|---|
| R1 | READ-head `W_k` zeroing (32 U) — wave-1 "zeroing ALL W_k leaves reads byte-exact" | with `W_k=0` the softmax degenerates to uniform and `attn_out` injects `Σ_s w_s·bit_s ≈ mean(bits)` into each residual value bit; NOT provably below the 0.5 decode margin for ALL buffers (a >50%-one-bits buffer flips a stored 0). The wave-1 byte-exactness is an envelope artifact of their buffers. |
| R2 | dead dispatch deltas (ACDC DISPATCH) | live-set is input-conditional per op; dead on tested programs ≠ dead on the ISA envelope |
| R3 | fits-0.5B input-conditional dead blocks (ADD 51/57 dead AT THOSE OPERANDS) | the task's own rule: dead at tested operands ≠ globally dead; no domain argument closes the full battery envelope. **No fits-0.5B weight was touched.** |
| R4 | §653 `d1` (−1 correction direction) never fires | the one-sided reciprocal error is an fp64-precision envelope fact, not a construction guarantee; zero census U saved anyway (the ±1 correction is 1 shared weight) |

## fits-0.5B (28,314 U): honest state

Nothing landed.  The measured dead-set there (input-conditional ADD blocks,
51/57 dead at tested operands) is **by-envelope-only** and per the honesty rule
is NOT harvestable.  Baseline gates confirmed PASS on this branch (unchanged
weights):

* `_e2e_battery_916`: 8-bit programs 42/42, steps 246/246, divmod 31/31, wide
  10/10 + random 400/400, out-of-range 3/4 (documented limit a>~2^16),
  uncompacted latest-wins 6/6, peak RSS 1394 MB.
* `_token_pipeline_whole_isa`: **ALL BYTE-EXACT: True** (LITERAL-0.5B
  whole-ISA byte-exact end-to-end True; per-token d_model 474 ≤ 896, FFN
  hidden 1052, peak RSS 2350 MB).

## Where the changes live (all flag-gated, golden untouched)

* `examples/clever_fp64_blogspec_alu.py` — `C4_OPT_MUL_LEAN` (default ON),
  `C4_OPT_DROP_DECOR` (default ON): the lean 3-weight §593 product on nonneg
  domains + removal of the two never-read AddSubCell parameters; the cells'
  `count_nonzero()` honors the flags.
* `examples/clever_fp64_whole_runtime.py` — `C4_OPT_MAGIC_FOLD` (default ON):
  `divmod_logsink_batched` folds MAGIC+round to one `round()`; the batched
  §593 bitwise product honors `C4_OPT_MUL_LEAN`.
* `examples/clever_fp64_machine_census.py` — self-check updated for the two
  builds (74/444 default-ON, 88/487 flag-OFF).
* Everything is in `examples/` (off every model build path); the golden hashes
  `174ece66` / `e50521f3` are untouched.
