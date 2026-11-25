# REBUILD_05B_V2 — llmvm-qwen2.5-0.5b, v2 weights

*[draft — AI-written, pending review]*

Branch `rebuild/05b-v2` (off `minflop-canonical` `cb88034c`). One new build, v2. It contains
the four requested fixes plus two found during gating:
* 4b, an FMA-exact divide setup (the real cause of the GPU and COO DIV/MOD misses);
* 5, fetch reach to 32,767 (fetch-CAM phase compensation plus a ROLE veto on the
  instruction-entry flag).

Frame format (35 tokens), vocabulary use and the stock Qwen2.5-0.5B config are unchanged.
The model is causal, takes `input_ids` only, and runs in the literal generate loop.

## 1. Weights

| | v1 (first release) | v2 |
|---|---|---|
| builder | `endpark.build(version=1)` (byte-identical to the old default) | `endpark.build()` (`version=2`, new default) |
| state-dict sha256 | `5bccf8bbd5c289d1997e29ba2dd32b4f610f769592d631384fa43e776c32ee09` | `8306321db10eae869dd5949cd1482ee8e5a7c337b8c014b584edd81c8bcec6e4` |
| non-zeros (of 494,032,768) | 881,546 | 915,996 (+34,450) |
| residual channels used | 894 / 896 | 895 / 896 (+1: NMNP, fix 1) |
| FFN units L0 / L1 / L2 / L9 (of 4,864) | 44 / 29 / 229 / 1,706 | 1,349 / 205 / 395 / 2,105 |
| heads, frame, vocab | — | unchanged |

Non-zero delta by fix:

| fix | non-zeros |
|---|---|
| 1 | +17 |
| 2 (399 extra memory-spline units) | +7,581 |
| 3 | +11 |
| 4a (rescale only) | 0 |
| 4b | +1,513 |
| 5 (fetch spline 1,305 units + 176 L1 rotation/clear units) | +25,321 |
| 5b | +7 |

Tests:
* `tests/test_v2_build.py` checks v1 reproduction and every fix's structure.
* `tests/test_mnpsink_fix.py` checks fix 1 against v1.

Intermediate candidates, all superseded:
* d0883d36: fixes 1–4a;
* 2a1b0264: + 4b;
* 51047f7a: + 5 without the ROLE veto.

## 2. Fixes (all derived from the construction)

1. **Step-2 memory flags.** `apply_mnp_sink_fix` (docs/FIX_05B_STEP2_STK_BYTE.md), moved
   unchanged into `c4_min/autonomous_qwen05b_v2_fixes.py`.
2. **Memory phase-compensation horizon.** The spline is compiled to
   `config.max_position_embeddings − 1` = 32,767 instead of the literal 20,000.
3. **Zero sink in every frame.** `apply_end_sink`: in the memory-read head's kv group, the
   END id gets exactly the BOS zero-sink key (pair 22 √7.96·G, pair 23 2R, lane 55 −R/2) and
   value (−1.5 per bit). That is 11 entries; the build asserts no other q-head of the group
   reads those lanes. A never-written byte now always has a zero sink at most 24 tokens back.
   * Latest-wins margins (PROOF_05B_MEMORY_READ_PATH (a)/(b)): the proof now allows a sink
     1 token before a load (SINK_MIN_DELTA 7 → 1). v1's 7 was already violated by LEV's load
     rows. The (a) and (b) frontiers barely move (§4).
   * Compaction lemma G6 stays true but is no longer needed for zero reads: every selection
     keeps the last frame, so an END sink is always within 24 tokens.
4. **(4a) SiLU leak in the radix-16 divide.** `R.silu_exact_step_gain()` picks the smallest
   power of two whose OFF gate −gain/4 has fp32 silu == −0.0, which is 512. The rescale is
   ×4 on the gate and ×1/4 on the down projection: exact, so ON outputs are bit-identical.
   On its own this did **not** remove the GPU misses or the COO flips.

   **(4b) What does: an L2 operand setup that is exact under fused multiply-add.**
   * Symptom: the GPU misses depend only on batch shape (they fail at 12–16 lanes and pass at
     1–8 and at ≥ 17). Every fresh-battery miss was in the final 16-program shard, including
     MOD 3 % 6.
   * Located: at 16 lanes the L2 FFN writes UL₀ = −2^-15·S. The ×16-per-digit recurrence
     turns that into a wrong digit (`analysis/rebuild_05b_v2/gpu_div_locate.py`).
   * Cause: v1 packs ±1.5 bit patterns with weights 2^i/3 and −2/3. Each product lands back
     on the grid only if it is rounded by itself; an FMA adds the unrounded product.
   * **v1's lemma E ("exact in any order") modelled rounded products only, so it missed
     FMA.** The FMA-aware lemma E (`l2_setup.py`) is REFUTED on v1 (17 dot products) and
     PROVEN on v2.
   * Fix: every L2 div unit is now an exact conjunction predicate. Weights are
     step_gain·{1.5 on 0/1 one-hots, ±1 on ±1.5 bit literals}, so every product is an
     exact fp32 number and every partial sum is a multiple of 256 below 2^24. There is one
     unit per operand bit, and 'b < 256' / 'b == 0' are conjunctions of clear-bit literals.
5. **Fetch reach (requested after the first gate round).** v1's fetch CAM is not compensated
   for RoPE: the uncompensated fetch lemma is PROVEN for D ≤ 8,192, INCONCLUSIVE at 16,384,
   and REFUTED at 24,576 (a wrong index can outscore the right one). Two changes:
   * **(5) Phase-compensate the fetch the same way as the memory CAM.**
     `apply_fetch_phase_compensation`:
     * the L0 FFN carries the identical spline (same design and horizon, same L0 x = 1/(p+1)
       scalar), writing into QAXB[0:16], which is free before L3;
     * the L1 FFN rotates PCB and IDXB pair by pair by −θ_n·p and clears the
       coefficients. PCB/IDXB are written only by L1 attention and read only by L2 q/k
       (asserted).

     I chose this over cleaning the fetched opcode to a one-hot because cleaning cannot be
     proved: past ~24k tokens the wrong instruction wins outright, so there is no correct
     majority to clean. Compensation removes the distance dependence altogether, and its
     residual is already bounded by the memory proof's C1 (the splines are asserted
     unit-for-unit identical).
   * **(5b) ROLE veto on G_INSTRE.** With 5 alone, two programs still failed near
     position 28,950 (`loop_sum:37` @ 28,631 and `loop_mix:19` @ 28,351: OPB = 0).
     * Cause: the always-on Δ7 `min7` selector reaches a prompt T_MIN through RoPE
       sidelobes, so G_INSTRE = 1 on generated byte rows. Those rows become pseudo fetch
       keys whose index is this frame's PC and whose value is OPB = 0.
     * Fix: every frame byte row has ROLE = 1 (measured exactly 1.0 on all generated byte
       rows) and prompt rows have ROLE = 0 (≤ 4e-9). The G_INSTRE unit gets −2A per ROLE
       lane (7 weights).

     This also makes the fetch lemma's hypothesis H_F ("non-anchor rows have G_INSTRE ≈ 0")
     true on generated rows.

**Measured limit that v2 does not remove: live reads older than ~12k tokens without
compaction.**
* Six 1,096 programs diverge uncompacted at the same tokens as on v1:
  * `rec_fib(7)` ×5 at token 16,086;
  * `rec_fib_21` at 15,596.
* Probe (`loopsum_memcam_probe.py c1096:727 16086`): the read is a saved BP written
  15,390 tokens earlier. The END/row-33 sinks win, as PROOF_05B_MEMORY_READ_PATH (a)
  predicts for age ≥ 11,958 (recency lane R_REC = 800).
* So (a)'s "prediction, no program run" now has a real counterexample, and it is
  unchanged from v1.
* There is a construction-level conflict: the sink must score like a fresh key to beat
  near mismatches (zero-fill), yet that same freshness beats old exact hits.
* All six pass with compaction (6/6, 1–3 compactions), which is how v1's 1,096 gate was
  also met (1,082 uncompacted + 14 compacted, CANONICAL_FASTPATHS §3a).

## 3. Gates (v2 sha256 8306321d; every emitted token compared with the reference VM)

All gates ran on 8306321d. Every emitted token was compared with the reference VM.

| gate | CPU | GPU |
|---|---|---|
| 464 former step-2 failures (`run_vm_divmod_battery`, batch 64) | **464/464** | **464/464** (incl. the 16-lane shard) |
| fresh DIV/MOD battery, seed 20261125, 2,000 uniform + 600 log-uniform pairs × DIV/MOD | **5,200/5,200** | **5,200/5,200** |
| package `tests/test_smoke.py` + `tests/test_slow.py` (literal loop) | **6 passed** (smoke + battery; corpus sample deselected) | **7 passed** (incl. the 88-program corpus sample) |
| 88-program corpus, lean runner | **88/88**, 130,218 tokens | **88/88**, 130,218 tokens (CUDA graph, 22 lanes) |
| `pshgap` 35 / 100 / 500 | exact / exact / exact (lean) | exact / exact / exact (package literal loop) |
| > 30,000 tokens, no compaction: `loop_sum:37` (to position 31,254), `loop_mix:19` (31,790), `loop_sum:38` (32,094) | **3/3 exact** (lean) | **3/3 exact** (literal loop) and 2/2 (lean) |
| 1,096 corpus, lean runner, prompt+trace ≤ 32,768, no compaction | **1,082/1,088** | **1,053/1,053** (≤ 9k-token programs) + **29/35** (longer) = 1,082/1,088 |
| the 6 non-exact above, with compaction (lean `longrun`) | **6/6** (1–3 compactions) | — |
| 8 programs beyond the 32,768 window, with compaction (lean `longrun`) | 6/8 exact; the remaining 2 (rec_fib, up to 293k tokens) were still running at hand-off | started; partial at hand-off |
| 1,096 sample through the package's literal loop (234 drawn, trace ≤ 4,000 tokens, every 4th) | 174/174 exact (stopped early) | 164/164 exact (stopped early); 176 distinct programs over both devices |
| A5 summation order (34-program divmod gate, teacher-forced) | **CSR 0, COO 0, reversed COO 0 of 6,089** (v1: COO 37) | — |

Notes on the table:
* The 6 non-exact programs are the documented age limit (§2): ids 727/730/735/741/749
  fail at token 16,086 and id 746 at 15,596, identical to v1. With compaction the whole
  corpus reproduces, as for v1 (CANONICAL_FASTPATHS §3a).
* The literal-loop sample was stopped at the coordinator's instruction: 338 runs, all
  exact.

Negative controls:
* v1 emits a wrong token on `pshgap35` at 1,266.
* Candidate 2a1b0264 (no fix 5) failed `loop_sum:37` at 24,661; candidate 51047f7a (no 5b)
  failed at 28,631.
* The fixes-1–4a candidate reproduced the 9 GPU misses and the 37 COO flips exactly.

## 4. Proof re-runs against v2 (8306321d)

**Erratum (2026-11-25, docs/REBUILD_05B_V3.md §4):** the (b) check in `prove_memcam.py` normalised the duplicate suffix log-sum-exp by the global maximum and underflowed to −inf for duplicates more than ~745 nats below the age-0 score (older than ~770 tokens), so those duplicates were counted as zero mass. Re-run with the fix (commit 3483def1): jobs `05b-memread-memcam-{real,robust}-{0..7}of8-v2fix` on the v2d dump: (b) ≥ 50 real (the stated ≥ 70 holds), ≥ **7,000** robust (≥ 3,500 fails; the stated ≥ 1,400 was vacuous). (a) and (c) are unchanged.

The finished v1 jobs of the four 0.5B families were re-submitted as `<id>-v2d`, with cwd in
this worktree, the fresh v2 weight dump for memread, and units.json re-extracted.

Skipped, because they never read the weights:
* the 52 abstract-machine / Z3 / Lean compaction jobs (`check_programs`, `check_traces`,
  `check_select`, `compaction_z3`, `run_lean.sh`);
* they were also re-run once on candidate 2a1b0264 and were all PROVEN.

New jobs:
* `05bstep-fetch-lemma-comp-{robust,real}-v2d`: fetch lemma for all PCs, Δ ≤ 32,767,
  positions ≤ 32,767;
* `radix16-l2-setup-fma-v2d`.

Scripts that hard-coded the v1 structure were adapted, not weakened:
* `p05b_model.py` takes the hash from the package manifest;
* `prove_memcam.py` accepts END = BOS and the L0/L1 fetch-phase writers, with
  SINK_MIN_DELTA = 1;
* `head_census.py` accepts the marker G_MNPE, NMNP-gated keys and END sinks;
* `extract.py` passes the build kwargs through.

150 v2d jobs: **145 PROVEN, 0 REFUTED.** 5 are INCONCLUSIVE by design (batteries or
measurements): `coo-locate` and `coo-attrib` (0 wrong positions), `hyp-battery` (H_DEC and
H_F hold), `radix16-chain-sample-200k` (no failure), and `real-dupgap` (predictions
confirmed).

* **step (109 PROVEN).**
  * New: **fetch lemma, phase-compensated, for all 65,536 PCs, Δ ≤ 32,767 and positions
    ≤ 32,767**, with min score gap 3,039 robust / 3,072 real (380 / 384 nats > 104). The
    uncompensated lemma on v1 is PROVEN only to D = 8,192 and REFUTED at 24,576.
  * Also: decode lemma, ZAX, Z3 bridges, every per-byte unit, register and marker jobs.
* **memread (18 PROVEN).**
  * Dump equals the fresh build; parks.
  * memcam, all 16 shards over pq ∈ [0, 32768):
    * compensation residual max E = 3.0e-6 real / 3.4e-4 robust at every position
      (v1: 0.167 at 32,767);
    * zero read guaranteed at every position with the ≤ 24-token END sink;
    * live hit guaranteed for age < 11,956 real / 11,121 robust: the (a) frontier, now
      position-independent instead of vanishing past ~22k;
    * latest-wins proven for gaps ≥ 50 real / ≥ **7,000** robust (corrected: this section first
      said ≥ 70 / ≥ 1,400; see the erratum below); 1/11/35-token gaps remain battery-only, as in v1.
* **radix16 (13 PROVEN).**
  * SES Z3;
  * all 8 fp32 small-digit steps. Digit 2 was REFUTED on v1 by a 1.6e-28 leak; on v2
    every quotient bit is exactly 0/1;
  * decoders, extract-verify, L2 setup, and **L2 setup with FMA (`radix16-l2-setup-fma`)**,
    which is REFUTED on v1.
* **compaction.** head-census PROVEN; real-dupgap battery as above. The 52 weight-
  independent abstract-machine / Z3 / Lean jobs were PROVEN on the 2a1b0264 re-run and do
  not read weights.

## 5. Proposed FEATURE_MATRIX text (0.5B column)

> v2 weights (sha256 8306321d…, 915,996 non-zeros, 895/896 channels; v1 5bccf8bb… kept
> recoverable). Instruction fetch proven exact for all 65,536 PCs at every distance and
> position ≤ 32,767 (fetch CAM phase-compensated). Zero reads proven at every position via
> per-frame END sinks. Phase compensation is proven over all 32,768 positions. The
> step-2 STK fault is fixed. The DIV/MOD setup is proven exact under any summation order
> including FMA. Gates: GPU+CPU DIV/MOD batteries 464/464 and 5,200/5,200 at every batch
> shape; COO/CSR/reversed all 0/6,089; uncompacted runs to position 32,094 exact.
> Remaining limit: a live value read more than ~12k tokens after it was written can lose to
> the zero sink (6 deep-recursion programs of the 1,096 corpus); those need compaction
> (docs/REBUILD_05B_V2.md).

## 6. Package swap (pkg-05b worktree, branch `release/llmvm-qwen05b`)

* v1 kept recoverable:
  * local tag `llmvm-qwen05b-v1` on the previous release commit 3b550cc2;
  * `build_manifest.v1.json`;
  * `weights/v1/llmvm_qwen05b.v1.sparse.npz` (loads with hash 5bccf8bb);
  * `api.build(version=1)` rebuilds v1 byte for byte (checked).
* v2: re-vendored package, sparse weights and manifest (8306321d, 915,996 non-zeros, 895
  channels). The vendored `api.build()` reproduces the hash.
* README card updated (what changed, measured results, the age limit).
* Package tests in that worktree: `tests/test_smoke.py` 5 passed (CPU). The full
  smoke + slow suite on these exact weights is in §3.
* Not uploaded, not pushed.

## 7. Files

* `c4_min/autonomous_qwen05b_divmod_endpark.py` — `build(version=2)`.
* `c4_min/autonomous_qwen05b_v2_fixes.py` — fixes 1, 3, 5, 5b.
* `c4_min/autonomous_qwen05b_divmod.py` — `step_gain`, `exact_setup` (4a/4b).
* `c4_min/divide_radix16_feasibility.py` — `Compiler.step_units`, `silu_exact_step_gain()`.
* `analysis/proof_05b_step/p05b_fetch_lemma_comp.py`.
* `analysis/proof_05b_radix16/l2_setup.py` (E-FMA).
* Gate drivers:
  * `c4_min/run_vm_divmod_battery.py` (`--seed`);
  * `c4_min/run_v2_program_gate.py`;
  * `c4_min/run_v2_plain_sample.py`;
  * `c4_min/fast_qwen05b.py` (`LLMVM_05B_NPZ`).
* `analysis/rebuild_05b_v2/` — probes (shape, locate, memcam, row) and proof resubmission.
* Gate outputs: `~/c4_runs/rebuild_05b_v2/gates4/`.
* Proof verdicts: `~/c4_runs/proof_queue/done/*-v2d.json`.
