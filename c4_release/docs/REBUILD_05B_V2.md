# REBUILD_05B_V2 — llmvm-qwen2.5-0.5b, v2 weights

*[draft — AI-written, pending review]*

Branch `rebuild/05b-v2` (off `minflop-canonical` `cb88034c`). One new build, v2, carrying all
requested fixes plus the change that actually removes the GPU/COO DIV/MOD misses (fix 4b).
Frame format (35 tokens), vocabulary use and the stock Qwen2.5-0.5B config are unchanged;
causal, `input_ids` only, literal generate loop.

## 1. Weights

| | v1 (first release) | v2 |
|---|---|---|
| builder | `endpark.build(version=1)` (byte-identical to the old default) | `endpark.build()` (`version=2`, new default) |
| state-dict sha256 | `5bccf8bbd5c289d1997e29ba2dd32b4f610f769592d631384fa43e776c32ee09` | `2a1b02644b5ce95e51fa9e36a0cfd651cf8d53c4a2a81ec46a6d1a324929dccb` |
| non-zeros (of 494,032,768) | 881,546 | 890,668 (+9,122) |
| residual channels used | 894 / 896 | 895 / 896 (+1: NMNP, fix 1) |
| FFN units L2 / L9 | 229 / 1,706 | 395 / 2,105 (max of any layer unchanged: L3 4,102 of 4,864) |
| heads, frame, vocab | — | unchanged |
| sparse export | 1,516,235 B | 1,551,159 B |

Non-zero delta by fix: fix 1 +17, fix 2 +7,581 (399 extra spline units), fix 3 +11, fix 4a 0
(rescale only), fix 4b +1,513. `tests/test_v2_build.py` checks v1 reproduction and the v2
structure; `tests/test_mnpsink_fix.py` (fix 1 delta, now measured against v1) passes.

## 2. Fixes (all derived from the construction)

1. **Step-2 memory flags** — `apply_mnp_sink_fix` (moved unchanged into
   `c4_min/autonomous_qwen05b_v2_fixes.py`; docs/FIX_05B_STEP2_STK_BYTE.md). G_MNPE is the
   MNP lane of L0 head mval8 (≤ 1 by softmax convexity); NMNP gates the 17 MVAL-row store-flag
   units.
2. **Phase-compensation horizon** — the spline is compiled to
   `config.max_position_embeddings − 1` = 32,767 (was the literal 20,000). L9 1,706 → 2,105
   units. Proved residual (real tier) max |g_n(p) − 1| = 3.0e-6 over every p ≤ 32,767
   (v1: 3.0e-6 to 20,000, 0.167 at 32,767).
3. **Zero sink in every frame** — `apply_end_sink`: in the memcam's kv group (L22 group 1, the
   only head whose Q reads MQB and whose K reads ADRB) the END id's K column gets exactly
   the BOS sink's entries (pair 22 √7.96·G, pair 23 2R, lane 55 −R/2) and its V column the
   BOS value (−1.5 per bit = byte 0). 11 entries; the build asserts the END column was zero
   and that no other q-head of the group reads those K or V lanes. Same pattern as the
   END-park re-anchor. A load of an unwritten byte now always has a zero sink ≤ 24 tokens
   back (previous frame's END), whatever the store history.
   * Latest-wins margins (PROOF_05B_MEMORY_READ_PATH (a)/(b)): the wrong-mass model already
     admits a sink at every δ ≥ SINK_MIN_DELTA. END rows put a sink 1 token before load
     row 0, so v2 proves with SINK_MIN_DELTA = 1 (v1 assumed 7, which was already violated
     by LEV's load rows 0..3 / 15..18 at δ = 2..5 from row-33 sinks). Results in §4.
   * Compaction (PROOF_05B_COMPACTION lemma G6): G6 stays true but is no longer needed for
     zero reads: any context that keeps the last frame (every selection rule does) has an END
     sink within 24 tokens. The census was updated to accept the v2 sink set.
4. **SiLU leak in the radix-16 divide (4a)** — `R.silu_exact_step_gain()` returns the smallest
   power of two ≥ 128 whose OFF gate −gain/4 gives silu == −0.0 in fp32: 512. Step units and
   L2/L8 predicates get gate ×4, down ×1/4 (a power-of-two rescale of whole gate rows, exact
   in every order, so ON outputs are bit-identical). This removes the −4e-13 leaks, but on
   its own did **not** remove the GPU misses (still the same 9/464) or the COO flips (still
   37/6,089).

4b. **What does fix them: an L2 operand setup exact under fused multiply-add.**
   * Measured: the GPU misses depend only on the batch shape. The same 9 programs fail at
     12–16 lanes and pass at 1, 2, 4, 8, 17, 24, 32 and 64 lanes
     (`analysis/rebuild_05b_v2/gpu_div_shape_probe.py`). In the fresh battery every miss
     was in the last 16-program shard (even MOD 3 % 6).
   * Located (`gpu_div_locate.py`, every layer's residual at the DIV row, 16 lanes vs CPU):
     the L2 FFN writes UL₀ = −2^-15·S instead of 0. The x16-per-digit recurrence
     amplifies that to a wrong digit by layer 11.
   * Cause: v1 packs ±1.5 bit patterns with weights S·2^i/3 and −2/3. fl(2^i/3)·1.5 rounds
     back onto the grid only if the product is rounded by itself. An FMA adds the
     unrounded product (128 + 2^-18 instead of 128), so GPU GEMM kernels for some batch
     shapes (and the COO order) keep the residue. **v1's lemma E ("every L2 gate/up dot
     product exact in any order") modelled rounded products only, so it missed FMA.**
     Re-run FMA-aware, it is REFUTED on v1: 17 gate/up dot products have products that
     are not exactly representable in fp32.
   * Fix (`_wire_divmod(exact_setup=True)`): every L2 div unit is now an exact conjunction
     predicate. The gate weights are step_gain·{1.5 on the 0/1 op/marker one-hots, ±1 on
     the ±1.5 bit literals}, with threshold at (all-literals value − ½). There is one unit
     per operand bit, writing bit·2^i·S, plus 'b < 256' and 'b == 0' as conjunctions of
     clear-bit literals (UL₀'s small/big choice is the conjunction 'b < 256 ∧ bit').
     Every product is an exact fp32 number and every partial sum is a multiple of
     step_gain/2 below 2^24 grid units. So the setup is exact in every summation order,
     **with or without FMA**. The strengthened lemma E (`l2_setup.py`, E-FMA) is
     PROVEN on v2.
   * Result: all batch shapes pass on GPU (the 9 former misses at 12, 15, 16, 64 lanes,
     reversed, and alone). A5 summation-order check: CSR 0, **COO 0** (v1: 37), reversed
     COO 0 of 6,089.

## 3. Gates (v2 sha256 2a1b0264; every emitted token compared with the reference VM)

**Verdict: one gate fails, so the package was not swapped.** `src:loop_sum:37` runs past
30,000 tokens without compaction (prompt 349 + 30,906 trace = 31,255 positions). It emits a
wrong token at 24,661 (step 704, STK byte 0: got 0x1d, want 0x1e) on CPU (lean) and on GPU
(package literal loop). v1's `loop_sum:34` fails at the same token.

Snapshot when this was written: every finished gate other than that one is exact; several
long CPU runs were still in progress (outputs in `~/c4_runs/rebuild_05b_v2/gates2/`).

| gate | CPU | GPU |
|---|---|---|
| 464 former step-2 failures (`run_vm_divmod_battery`, batch 64) | 384/384 so far (running) | **464/464** (the old 9 misses included) |
| fresh DIV/MOD battery, seed 20261125, 2,000 uniform + 600 log-uniform pairs × DIV/MOD = 5,200 | 1,536/1,536 so far (running) | **5,200/5,200** (the final 16-lane shard included) |
| package `tests/test_smoke.py` | **5/5** (v2 candidate d0883d36; rerun on 2a1b0264 running) | queued after the GPU program gate |
| package `tests/test_slow.py` (battery + corpus sample, literal loop) | battery running | queued |
| 88-program corpus (lean runner) | **88/88**, 130,218 tokens | **88/88**, 130,218 tokens (CUDA graph, 22 lanes) |
| `pshgap` 35 / 100 / 500 (`IMM low-1; PSH×n; LC`) | **exact / exact / exact** (lean) | **exact / exact / exact** (package literal loop) |
| > 30,000 tokens without compaction, `src:loop_sum:37` | **FAIL at token 24,661** | **FAIL at token 24,661** |
| full 1,096 corpus, lean runner, prompt + trace ≤ 32,768 | 136/136 so far (8 shards running) | **1,053/1,053** of the ≤ 9,000-token programs, 1,282,018 tokens; the 35 longer ones and the 8 beyond the window (compaction) still running |
| ≥ 200-program 1,096 sample through the package's literal loop (234 programs, trace ≤ 4,000 tokens, every 4th) | 116/116 so far (6 shards running) | queued |
| A5 summation order (34-program divmod gate, teacher-forced) | **CSR 0, COO 0, reversed COO 0 of 6,089** (v1: COO 37) | — |

**What fails at 24,661 (attributed with `analysis/rebuild_05b_v2/loopsum_memcam_probe.py`).**
* The read is the step-704 `SI`'s own forwarded value: the frame's early key at row 6,
  δ = 14 tokens before the STK query.
* At that row the fetched opcode is not one-hot: OPB = 0.9959·SI + 0.0041·(op 2). The
  instruction is ~24,700 tokens back in the prompt, beyond the fetch lemma's proven reach
  (Δ ≤ 8,192, `05bstep-fetch-lemma-D8192`).
* So G_MEME = 0.9918 and the key's address phasor is shrunk by ~1.6 %. Its score is
  4,839,652, below the sink level (≈ 4.8957e6) and below the previous iteration's
  full-strength key for the same address (value 0x1d, δ = 830, 4,919,126), which wins.
* So this is **not** the phase-compensation horizon. The memory-read doc called `loop_sum:34`
  "consistent with the horizon, not attributed"; it is fetch reach. Fix 2 moved nothing
  here; with compaction (contexts ≲ 9k) the fetch distance stays inside the proven reach.
* A fix would be another construction change, not one of the four: clean the fetched OPB
  to an exact one-hot (or phase-compensate the fetch CAM the way the memory CAM is) before
  the L3 key flags. Not attempted, per the brief (stop at the candidate).

Negative controls: v1 gets `pshgap35` wrong at token 1,266 (lean CPU; got byte 0x73,
want 0). The intermediate candidate (fixes 1–4a, no 4b) reproduced the 9 GPU misses and the
37 COO flips exactly.

## 4. Proof re-runs against v2

All finished v1 jobs of the four 0.5B families were re-submitted unchanged as `<id>-v2`
(cwd in this worktree, whose builder default and package weights are v2;
`analysis/rebuild_05b_v2/resubmit_proofs.py`). Scripts that hard-coded the v1 structure
were adapted, not weakened: `p05b_model.py` reads the expected hash from the package
manifest. `prove_memcam.py` accepts END = BOS key/value and uses SINK_MIN_DELTA = 1.
`head_census.py` accepts the marker-derived G_MNPE, the NMNP-gated keys and END sinks
(job `…-v2r`). `extract.py` passes the new build kwargs through.

Snapshot: 104 v2 jobs finished, **all PROVEN** except the first head-census run. That
one failed on the v1-structure assertion, was fixed and is PROVEN as `…-v2r`.

* compaction: 46 PROVEN, including the Lean G0–G6 invariant (r2, r3), the Z3 invariant, all
  8 length-4 exhaustive shards, select-closure n12 and head-census-v2r.
* step: 53 PROVEN, including decode lemma, fetch lemma D4096/D8192, ZAX, Z3 bridge, and the
  cmpbyte/cmpcomb units.
* memread: parks PROVEN (END park ≥ 0.99999 everywhere; BOS-only zero crossing 13,603).
  The 16 memcam shards are still queued. A local smoke at pq 32,760–32,767 (real tier) gives:
  compensation max E = 3.0e-6 over all positions; live hit guaranteed for age < 11,956;
  zero read guaranteed with the END sink (≤ 24 tokens) at every position; latest-wins
  gaps 1/11/35 still not proven, ≥ 70 proven.
* radix16: `l2-setup-v2` PROVEN, and **`radix16-l2-setup-fma-v2` PROVEN**: lemma E
  strengthened to FMA. The same script on v1's `units.json` is REFUTED (17 dot products).
  The SES Z3 job, the 8 fp32 small-digit jobs (v1's d2 was REFUTED by a 1.6e-28 predicate
  leak, which fix 4a removes), the decoders, extract-verify and chain-sample are queued.
* Still queued: 87 jobs (31 step reg, 12 step units, 3 markers, coo-locate/attrib,
  hyp-battery, 9 compaction, 17 memread, 11 radix16). Verdicts land in
  `~/c4_runs/proof_queue/done/<id>-v2.json`.

## 5. Proposed FEATURE_MATRIX text (0.5B column)

Not to be applied until the >30k-token gate passes. Proposed cell once it does:

> v2 weights (sha256 2a1b0264…, 890,668 non-zeros, 895/896 channels; v1 5bccf8bb… kept):
> zero-reads proven at every position via per-frame END sinks (`pshgap` 35/100/500 exact),
> phase compensation over all 32,768 positions, step-2 STK fault fixed, and a DIV/MOD setup
> exact under any summation order including FMA (GPU 5,200/5,200 + 464/464 at every batch
> shape; COO/CSR/reversed all 0/6,089). Known limit: without compaction, programs whose
> instructions sit > ~24k tokens before the fetching row can mis-fetch
> (`loop_sum:37` @ token 24,661); with compaction they stay inside the proven 8,192-token
> fetch reach (docs/REBUILD_05B_V2.md).

## 6. Files

* `c4_min/autonomous_qwen05b_divmod_endpark.py` — `build(version=2)`; `V1_HORIZON`, `DEFAULT_VERSION`.
* `c4_min/autonomous_qwen05b_v2_fixes.py` — fixes 1 and 3.
* `c4_min/autonomous_qwen05b_divmod.py` — `step_gain`, `exact_setup` (fixes 4a/4b).
* `c4_min/divide_radix16_feasibility.py` — `Compiler.step_units`, `silu_exact_step_gain()`.
* `c4_min/run_vm_divmod_battery.py` (+`--seed`, `--threads`, weight hash in header),
  `c4_min/run_v2_program_gate.py`, `c4_min/run_v2_plain_sample.py`, `c4_min/fast_qwen05b.py`
  (`LLMVM_05B_NPZ`).
* `analysis/rebuild_05b_v2/` — shape/locate probes, proof resubmission.
* Gate outputs: `~/c4_runs/rebuild_05b_v2/gates2/`; proof verdicts: `~/c4_runs/proof_queue/done/*-v2*.json`.
* `hf_release/llmvm-qwen2.5-0.5b/` in this branch — the re-vendored v2 candidate package.
