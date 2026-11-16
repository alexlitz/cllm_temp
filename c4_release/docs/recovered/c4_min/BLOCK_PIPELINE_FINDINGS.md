# STEP/BLOCK-PIPELINE parallelism for the single-stream byte-exact Doom VM — MEASURED

Branch `block-pipeline-singlestream` off `39ba04e0`. GPU: **uncontended** RTX A5000
(24 GB, 768 GB/s HBM, **64 SMs**), CUDA graph replay path. Model: lean sparse-resident
`build_lib_model_streaming` (~1.5 GB, NO densify). Golden flag-OFF **`174ece66`** verified
unchanged (all work is default-OFF `_agent_*` tooling, no build-path writes).

The lever: keep all ~49 doom-active dead-FFN blocks LIVE concurrently and stream speculative
steps stage-to-stage (step N in block k while step N+1 is in block k-1), to capture the idle
SM occupancy that batching leaves on the table. This is the SINGLE-STREAM (one game fast)
lever, distinct from batching (many games).

## 1. OCCUPANCY — the idle ~4x is REAL and measured (`_agent_pipeline_kcurve.py`)

The doom-active chain = **49** dead-FFN blocks (median Dff=73, median n_active=8, sum_active
=484). In the production fused-hidden path each block is ONE kernel, grid `(n_active, kcol)`
with `kcol = cdiv(K, 512)`. **The ONLY source of SM-fill is the K-tile dim `kcol`.** At true
single-stream (few steps in flight) `kcol` is tiny, so each block's grid is `(≈8, kcol)` CTAs
— far under the 64 SMs. The graphed-chain us/step vs K makes the starvation explicit:

| K | us/step | %HBM | kcol | note |
|---|---------|------|------|------|
| 256 | 5.717 | 0.2% | 1 | ~8 CTAs/block, SMs ~empty |
| 1024 | 1.777 | 0.8% | 2 | |
| 2048 | 0.856 | 1.7% | 4 | plausible single-stream in-flight width |
| 4096 | 0.458 | 3.1% | 8 | |
| 8192 | 0.267 | 5.3% | 16 | |
| 16384 | 0.172 | 8.2% | 32 | |
| **32768** | **0.148** | **9.6%** | 64 | **fully-occupied floor** (one block fills SMs) |
| 65536 | 0.247 | 5.7% | 128 | L2 pressure regresses |

**23x spread** 256→32768. At K=2048 the chain is **5.8x above** the fully-occupied floor —
the SMs are 90%+ idle. The task's "~4x idle headroom" is real and lives in the K≈2048–8192
band. **Aggregate-CTA fill:** sequentially only one block is resident (peak ~328 CTAs @K=2048);
all 49 blocks concurrently = **1936 CTAs (30/SM)** — a 5.9x rise in resident CTAs, i.e. the
concurrency that would fill the SMs.

## 2. STAGE BALANCE (`_agent_block_pipeline.py`, K=2048)

- per-block-serial **sum-of-stages = 1.79 us/step** (naive UB)
- **GRAPHED chain (honest sequential) = 0.93 us/step** — the CUDA graph ALREADY overlaps
  independent blocks + erases launch (1.91x < the sum). This is the real baseline to beat.
- stage-cost histogram: min 0.0045 / median 0.036 / **max (slowest stage) 0.143** us/step.
  The pipeline is heavily UNBALANCED (one ~0.14 stage, most ~0.036). Perfectly-balanced
  throughput = slowest stage = 0.143 us/step (ideal, unrealizable). But a pipeline of the SAME
  kernels can't beat the point where ONE block saturates the SMs → the fully-occupied floor
  **0.148 us/step**. So the **realizable pipeline CEILING = max(slowest-stage, floor) ≈ 0.148
  us/step** for the chain (≈0.945 us/step incl non-chain).

## 3. MEASURED realization attempt — streams DON'T deliver it (same failure as K-parallel)

Timed multi-stream (S concurrent whole-chain groups over disjoint column-shards, block-order
preserved per shard) at K=2048:

| S streams | us/step |
|---|---|
| 1 | 1.23 |
| 2 | 2.42 (2x WORSE) |
| 4 | 5.22 (4x WORSE) |
| 6 | 7.79 |

**Streams SERIALIZE these tiny kernels — S=2..6 reproduce the 2–5x regression the K-parallel
persistent megakernel showed.** The CUDA graph (0.93 us/step) beats every stream config. So the
naive block-pipeline (streams/events for the residual handoff) does NOT capture the fill; a
real gain needs a **single persistent-grid megakernel** whose ONE launch tiles the aggregate
(step × block × K-tile) work across the SMs (see §5).

## 4. BYTE-EXACT — the pipeline is a pure REORDER, L-inf = 0

The block-pipeline computes the SAME per-block kernels on the SAME residual columns (the
perfect draft materializes every step's input, so no cross-step value is invented). Proven:
- concurrent column-shards (S=2/4/8) vs sequential chain on a random residual **and** on a REAL
  drafted **nested(40,40) 8000-step deep-loop** residual: **L-inf = 0.000e+00** (strict).
- the sequential mega-chain itself is DECODE byte-exact vs the eager golden path on the 29-op
  battery (LEA…HALT, AX/PC/SP/BP/STK), max residual-row Linf 6.75e-4 << nibble-snap margin
  (`_agent_megablock_byteexact.py`, this branch).
Composition (reorder ∘ byte-exact chain) ⇒ the pipelined schedule is byte-exact.

## 5. Why this differs from the regressed K-parallel megakernel; is the handoff satisfiable

- **K-parallel megakernel (regressed 2–5x):** grid `(work_rows, K)`; each program walks ALL 49
  blocks SERIALLY. Parallelism is ONLY across K. At single-stream K → few CTAs → under-fills.
- **Block-pipeline (untried):** parallelism ACROSS the 49 blocks (the DEPTH dim). At an instant,
  block 0 does step N+48, block 1 step N+47, …, block 48 step N → 49× the CTAs of one block,
  which fills the SMs even at tiny K-per-step. Orthogonal to K-parallel.
- **Residual cross-block dependency (step N+1 needs step N's state) — SATISFIABLE from the draft.**
  The perfect draft (`pf_speculative.verify_blocks` / precomputed schedule) materializes the WHOLE
  frame, so every step's block-0 INPUT is known up front; the pipeline only needs the intra-step
  block→block residual passed on-chip, which stays resident in the `[D,K]` buffer. No speculation
  rollback: the draft is exact (byte-exact verify).
- **Realization path (not landed in-session):** streams fail (§3); the CUDA graph already
  captures the only stream-level overlap. The realizable form is a **persistent-grid
  megakernel** that, in ONE launch, assigns SM partitions to blocks and iterates the pipeline
  fill so aggregate `(block × active-row × K-tile)` CTAs saturate the 64 SMs — reaching the
  fully-occupied floor (~0.148 us/step chain). This is a genuine kernel-authoring task; the
  prior persistent attempts were K-parallel, not block-pipelined, so this specific scheduling is
  still open.

## 6. fps verdict (render-reduced 358,058-step frame; non-chain 0.798 us/step from ATTN_MEGABLOCK/BLOCK0_DK)

| config | us/step | fps 1-GPU | fps 2-GPU | measured/modeled |
|---|---|---|---|---|
| SEQUENTIAL graphed (current) | 1.732 | **1.61** | 3.22 | MEASURED (chain) + measured non-chain |
| PIPELINE ceiling (realizable) | 0.946 | **2.95** | 5.91 | MODELED from measured floor/stage |
| PIPELINE ideal (perfect-balance) | 0.941 | 2.97 | 5.94 | MODELED (unrealizable UB) |

**Pipeline ceiling ≈ 1.83x over graphed-sequential** — IF realized by a persistent block-pipeline
kernel. It does NOT reach 35 fps: 35 fps needs **0.080 us/step**; the chain floor alone is 0.148
(1.8x short) and the non-chain 0.798 us/step dominates → even the ideal balanced pipeline is
**~3 fps 1-GPU**. **35 fps single-stream is NOT reachable on 1 A5000** — once the SMs are filled
the sparse chain hits its ~10% HBM efficiency wall; the remaining gap is the non-chain term +
kernel efficiency, not idle occupancy. 2-GPU pipeline ceiling ≈ **5.9 fps**.

## Honest bottom line

- The idle ~4x (measured 5.8x @K=2048) occupancy headroom is REAL and pipeline-addressable in
  principle; the block-pipeline ceiling is ~1.83x → **~3 fps 1-GPU / ~5.9 fps 2-GPU**, byte-exact.
- The realization is NOT free: CUDA streams regress (they serialize the tiny kernels, exactly the
  K-parallel failure); the CUDA graph already captures the only cheap overlap. Landing the gain
  needs a real persistent block-pipeline megakernel (SM-partitioned, on-chip residual handoff).
- **35 fps single-stream on 1 A5000 is off the table** even with a perfect pipeline — the wall
  past full occupancy is the sparse-kernel efficiency + non-chain terms, not idle SMs.

## Files (all default-OFF `_agent_*` tooling; golden `174ece66` unchanged)
- `_agent_block_pipeline.py` — occupancy/CTA-fill, per-block stage-cost histogram, byte-exact
  reorder check, measured stream throughput, pipeline fps model.
- `_agent_pipeline_kcurve.py` — the occupancy-starvation us/step-vs-K curve (the fully-occupied floor).
- `_agent_pipeline_verdict.py` — deep-nested-loop byte-exact reorder + the consolidated verdict.
- `_agent_megablock_byteexact.py` (pre-existing) — the 29-op decode byte-exact gate used in §4.
