# INTERP_BATTERY_RETEST — every wave-1/2 verdict re-run on BROAD batteries

Branch `minflop-canonical` (worktree), 2026-10-24.  Harness:
`analysis/interpretability/battery/` (`run_battery.py` + `v1..v8` + seeded
`batteries.py`); raw numbers: `analysis/interpretability/battery/results/
battery_results.json`.  Analysis-only — no model-build path touched, golden
`e50521f3` untouched.  CPU-only (`CUDA_VISIBLE_DEVICES=`), `PYTHONHASHSEED=0`,
`OMP_NUM_THREADS=4`, wall 80 s, peak RSS 1.10 GB.  All RNG seeds are fixed and
recorded in the JSON (`meta.seeds`, base 20261024..20261104).

Reproduce:

```
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
    python analysis/interpretability/battery/run_battery.py
```

Method: each original wave-1/2 verdict was measured on ONE hand-picked case
(one buffer, one 512-pair draw, one op pair).  Here every verdict is re-run on
>=1000 uniform-random cases per family PLUS targeted edge sets (boundary
values 0/1/0xFFFF/0xFFFFFFFF, carry-triggering and exact-boundary pairs,
overflow pairs, bit-imbalanced / near-duplicate / correlated buffers), and
labeled **SURVIVES** (holds on every battery), **BATTERY-CONDITIONAL** (holds
on some batteries, fails on others — the original battery was the lucky
subclass), or **OVERTURNED** (fails on the broad battery).  Where the metric
differs from the original it is said so in the row.

## VERDICT TABLE

| # | verdict (doc of origin) | original claim | original battery | broad-battery result | label | N |
|---|---|---|---|---|---|---|
| 1a | READ-head self-select pattern (INTERPRETABILITY_ON_MINFLOP §T1) | self-mass ~= 1, argmax==self 100% | 1 buffer `list(range(256))` + 1 control | self-mass min 1.0 and argmax==self 100% on 12 value-adversarial families (near-dup 2/4-symbol, all-00, all-FF, correlated, anti-correlated, bit-lane-skewed) x100 buffers; exact on every length 1..4096 | **SURVIVES** | 1,381 buffers |
| 1b | sink/entropy claims (same) | sink < 1e-3, entropy ~ 1e-14, self-score == 60, cross gap > 5 | same | sink max 8.8e-27, off-diag 0, entropy <= 1.4e-16 (N=64); at N=1024/4096 entropy 3.6e-3/8.9e-3 and min cross-gap **7.51** (58.3 at N<=8, 35.4 at 256) — margin is length-dependent but stays > 5; reads byte-exact everywhere | **SURVIVES** (margin quantified) | 1,381 |
| 1c | "position not value" (same) | argmax==self on an uncorrelated control buffer | 1 control buffer (64 B) | 100% on every adversarial-value family; production ZFOD short-read (bytes past EOF == 0) 50/50 buffers | **SURVIVES** | 750 + 50 |
| 2a | JMP/JSR one-hot swap exactness (§T2) | swaps EXACTLY the two commit patterns | 1 op pair | all **240/240** ordered op pairs: the two decode rows swap commit patterns bitwise, all 14 other ops bitwise unchanged | **SURVIVES** | 240 pairs |
| 2b | PSH wACT delta isolation (§T2) | zeroing the delta touches only PSH | 1 mux entry | all **24/24** override deltas isolated (only their (op, channel) flips 1->0), all **88/88** dead zero-entries inert | **SURVIVES** | 112 entries |
| 2c | FFN carry-detector zeroing "severs exactly the overflow signal" (§T2) | detector fires iff column overflowed; patch -> all-dead; add columns untouched | 256 uniform byte pairs | patch effects hold on ALL batteries (dead after patch, add columns bitwise untouched, 6 x 4096 rows); BUT "fires iff s >= 256" fails at the exact edge: on the exact-boundary battery (all 4096 rows s == 256) agreement is **0/4096** — the matrix form's mid node reads silu(0)=0 < 0.5, while the DEPLOYED 3-node §574 triple reads **exactly 1.0** at d=0 (`silu(Se)+silu(-Se) == k` identity). Same metric as original, broadened battery | **BATTERY-CONDITIONAL** (holds a.e.; fails on the measure-zero s==256 edge in the wave-1 matrix form only) | 19,198 rows |
| 3a | byte value from 8 bit-lanes R2 ~= 1 (§T3) | R2 1.0 held-out | 2 x 128-row random buffers | R2 = 1.0 in-family on 9 families AND cross-family (train uniform -> eval each); constant families (all-00/all-FF) undefined (ss_tot = 0) | **SURVIVES** | 9 x 1024 eval rows |
| 3b | rotary lanes negative (§T3) | R2 -3.9 | same | R2 -2.98 .. **-17,174** (near-dup buffers are worse) on every family | **SURVIVES** | same |
| 3c | RoPE offset NOT linearly decodable (§T3) | R2 ~ -2.96 | 128 rows | disjoint-offset eval R2 -27.0 .. -45.1 at every length N=8..2048 (and both extreme frequency pairs). NEW caveat: IN-RANGE eval at N <= 32 gives R2 = 1.0 (32 features memorize <= 32 offsets) — a probe-eval artifact, not decodability | **SURVIVES** (with the in-range-eval caveat) | 7 lengths |
| 3d | operand A partial R2 0.58 (§T3) | a is entangled, probe PARTIAL | 384/128 split of 512 uniform 16-bit pairs | R2: uniform **0.505**, zipf 0.528, boundary 0.477 (cross) — but **1.000** in-family whenever b is degenerate (b=0, b=const, a==b; cross train-uniform->equal 0.999) and **-5.6** on tiny 0..15 operands (cross -2.4e5) | **BATTERY-CONDITIONAL** (0.5-ish only on "b is a random variable" batteries) | 5,000/family |
| 4a | off-designed W_v grad mass > on-designed (§T4) | 3488 vs 288 (W_o 2016 vs 288) | 1 buffer | off > on on **100/100** random 16-B and **100/100** 64-B buffers (W_v median 3257 vs 255; W_o 1785 vs 255); wave-1's exact numbers reproduce on its own BUF (3488.16 vs 288.0) | **SURVIVES** | 200 buffers |
| 4b | §593 neg-node ~0 grad (saturation) (§T4) | both input-grad and IG miss the neg node | 1 battery | grad mass ratio neg/pos = **0.0 exactly** on uniform16 and zipf16 (4096 rows each); tiny/boundary batteries leak 1.8%/2.7% — entirely from a == 0 rows (`silu'(0) = 0.5`); a in 1..4 -> exactly 0; fractional a <= 1e-4 -> 0 (saturation boundary |S·a| > ~40) | **SURVIVES** on the machine's integer-operand domain (the a=0 row is the single leak) | 8,673 rows |
| 5 | §593 SCALE causally inert at 16-bit operands (§T2) | SCALE 1e6 -> 1 changes NO product | 512 uniform 16-bit pairs | SCALE=1: uniform16 **1/5000 wrong** (0.02%, dev 1736), uniform32 1/2000 (dev 1.2e14 — the recombine amplifies a bad half), 0..63 grid **9.1%**, tiny 0..15 **24.6%**, boundary grid **25.8%**; failures occur ONLY with `a < 8 or b < 8` (0 pairs with both >= 8 wrong; the region is a strict superset — 39% of it fails on the 0..63 grid) [main-session re-check, seed 777 + exhaustive grid: 6/20000 small-operand products still round correctly]; SCALE = 100 and 1e4: **0 wrong everywhere incl. tiny**. The original 512-pair draw was lucky: true uniform-16 rate ~2e-4/pair (P(>=1 failure in 512 draws) ~ 10%, and the original draw observed 0) | **BATTERY-CONDITIONAL** (inert iff every operand half >= 8, or SCALE >= ~100; the "matters only for tiny operands" half of the claim is exactly right) | 11,577 products x 4 scales |
| 6a | one CAM match-lane zero kills every read (§T2) | catastrophic all-dead | 1 store set | all 8 lanes x 4 families: every read returns 0; matched reads killed 1024 (unique) / 2048 (duplicates) per family; the miss-only family is vacuous (nothing to kill). Base semantics (latest-write-wins + ZFOD-0) correct 128/128 sets per family | **SURVIVES** | 8 x 4 x 2048 reads |
| 6b | CAM temperature 40 -> 1 no-op (§T2) | select realized by argmax, not softmax | 1 set | reads bit-identical at temp in {0.1, 1, 40, 1e6, **-40**} on all 4 families; the visible softmax DOES soften (winner weight 1.0 -> 0.984 at temp=1) — pattern-level change, mechanism-level no-op | **SURVIVES** (structural: temp never enters `read()`) | 5 temps x 8192 reads |
| 6c | value_read is census-decorative (§T2) | zeroing it is a no-op | 1 set | bit-identical reads on all batteries | **SURVIVES** | 8192 reads |
| 7a | ACDC zero-patch minimal circuit for the READ head is EMPTY (INTERP_ACDC §c) | kept = {} | 256 random 16-B buffers | kept = {} on random-16B x50, random-64B x50, and adversarial-value x50; mean/resample keep {V} (the patch-distribution artifact) exactly as documented | **SURVIVES** | 150 buffers x 3 modes |
| 7b | "-1 branch never fires" pre-C4_OPT_MAGIC_FOLD (INTERP_ACDC §b) | d1 (dec) 0.0%; only +1 exercised | 256 mixed rows (with 24 targeted) | replica bitwise-identical to the deployed `divmod_logsink_batched` under BOTH flag states, oracle-exact on all rows. Pre-fold dec fires **0/25,081** across 6 batteries (uniform, exact-quotient, small-divisor, byte-boundary, pow2, boundary32) — never fires, on ANY battery; post-fold dec 19.8–48.9% (uniform **43.9%**, matching the doc's 44.3%) and inc 0.0%. NEW: pre-fold inc is ALSO battery-conditional — 0.0% on plain uniform pairs, fires only near exact quotients (44.7% on exact-quotient, 12.2% byte-boundary, 1.4% small-divisor) | **SURVIVES** pre-fold (and sharpened: pre-fold BOTH branches are battery-conditional; dec is never exercised by anything, inc only near-exact-quotients) | 25,081 pairs x 2 modes |
| 8a | READ head "removable but NOT inert" (2026-10-16 erratum) | W_k 0/50, W_q 0–1/50, W_v 50/50 random buffers | 50 random buffers per size | zero W_v / W_o: **100% byte-exact** on all 351 buffers. Zero W_k / W_q: 0/100 (16 B), 0/100 (64 B), 0/30 adversarial, but **2/100** at 16 B (rare lucky draws), **30/30 on all-FF buffers** (fully-set lanes have no 0-bits to corrupt), and **1/1 on wave-1's own BUF** (the original artifact, reproduced). A closed form — broken attention is exact iff for every row o and bit b with own bit 0: `2·prefix_b(o) < o+3` (causal uniform blend over {sink, BOS, bytes 0..o}) — predicts every one of these outcomes: **agrees 291/291** buffers, both W_k and W_q | **SURVIVES + now CLOSED-FORM** (the erratum's "blend 32/65" description is replaced by the exact per-row causal-prefix condition) | 351 buffers + 2 x 40,960 single-lane bytes |
| 8a' | single-lane margin redundancy (§T2) | zeroing ONE W_q/W_k lane keeps all reads | 1 buffer, 2 lanes | 0 wrong bytes over all 32 lanes x 20 random 64-B buffers, per matrix | **SURVIVES** | 81,920 bytes |
| 8b | "16 tiny units" -> 2 live + 14 dead constants (INTERP_SAE erratum) | 14/16 identically 0.0; only contrib_add/sub_b0 live | SAE machine corpus (not re-runnable: `minflop_machine.py` readout() bug in flight) | same mechanism quantified on wave-1's matrix-FFN substrate: all **5 neg-half units are identically ±0.0 (nnz = 0) on every row of all 6,577 battery rows** (`silu(-SCALE·a) = -0.0` for integer a >= 0); 8 carry +/− nodes are live-hidden but write 0 (unrouted down-weights); live units for contrast: mul pos max write 4.2e9, add_col0 505. Full per-unit max\|series\| + nnz table in the JSON | **CONFIRMED** (mechanism; the SAE machine's own 14/16 count stands as the erratum's) | 6,577 rows |
| 8c | "probe R2 > 0.9 on dead units" is a 0/0 artifact (INTERP_SAE erratum) | clamp(min=1e-30) on ss_tot | SAE probe.py | ridge on a constant-0 target learns w == 0 exactly -> ss_res = 0 -> clamped R2 = **1.0**; honest value undefined | **CONFIRMED** | — |

## What changed vs the original docs (the deltas that matter)

1. **The §593 SCALE verdict is the fourth battery-conditional headline.**
   "Inert at 16-bit operands" was a lucky 512-pair draw: even uniform 16-bit
   operands fail at ~2e-4/pair (an unlucky half < 8), tiny operands fail 25%,
   and a 32-bit failure is amplified to ~1e14 error by the place-value
   recombine. The precise statement: the constant is inert iff every operand
   half >= 8 (or SCALE >= ~100 — SCALE = 100 is exact even on 0..15 operands).
2. **The wave-1 carry-detector has an exact-edge hole the deployed cell does
   not.** The matrix-FFN mid-node reads silu(0) = 0 at s == 256 (0/4096
   agreement on the exact-boundary battery) while the deployed §574 3-node
   triple reads exactly 1.0 there. The PATCH claim (severs the overflow
   signal, leaves add columns untouched) survives on every battery.
3. **The READ-head erratum now has a closed form.** Zeroing W_k or W_q gives
   each row a uniform blend over its causal prefix {sink, BOS, bytes 0..o};
   the read stays byte-exact iff every zero-bit's prefix stays under half the
   window. This predicts 291/291 buffers — including the three exact regimes
   (wave-1's BUF, all-FF buffers, 2% of random 16-B buffers) and every
   failure. "Not inert" is now exact, not anecdotal.
4. **Operand-A probing R2 = 0.58 is an artifact of b being random.** Fix b
   (0, constant, or a == b) and a decodes perfectly (R2 = 1.0); go to tiny
   operands and it collapses to negative R2.
5. **Both §653 div corrections are battery-conditional pre-fold.** dec (−1)
   never fires on ANY of 25,081 rows (the ACDC claim survives as stated); inc
   (+1) also never fires on plain uniform pairs — it only exists near exact
   quotients (44.7%) and byte-boundary divisors (12.2%). The wave-1/ACDC eval
   set (with its 24 targeted rows) was the only reason inc looked "exercised".
6. **Attention-pattern margins are length-dependent.** The RoPE self-select
   gap shrinks 58 -> 35 -> 7.5 logits from N=8 to N=4096 (still above the
   wave-1 threshold of 5; entropy rises to ~9e-3). No claim flips, but any
   future "margin" citation should carry the buffer length.
7. **Probe-eval in-range memorization**: at N <= 32 rows the 32 rotary lanes
   can memorize all offsets (R2 = 1.0 in-range) while disjoint-offset R2 stays
   ~ -30. Short-range probe evals on this head are uninformative by
   construction.

Everything else — dispatch patch exactness, CAM lane/temp semantics,
gradient-misleading (off > on designed mass; saturated neg node), the empty
zero-patch ACDC circuit, byte/rotary probe polarity — **SURVIVES unchanged**
on the broad batteries.

## Harness note (metric equivalence)

All metrics are the wave-1 metrics, re-implemented verbatim from
`analysis/interpretability/{common,t1..t4}.py` and `analysis/interp_acdc/
acdc.py` (the READ head is wave-1's `build_read_head`, byte-exact vs the
production `read_run_neural` path; the div replica is validated bitwise
against the deployed `divmod_logsink_batched` in both `C4_OPT_MAGIC_FOLD`
states; SCALE patching follows t2's in-process `ALU.SCALE` swap with
`C4_OPT_MUL_LEAN=0` so the original 6-weight motif is live).  The only new
metrics are the closed-form predictor (8a) and the exhaustive
failure-region map (5).  `analysis/interp_sae/minflop_machine.py` was NOT
used (known readout() bug being fixed on the main checkout).
