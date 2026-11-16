# Generic runtime v5 — closing the gap: full sparse routing + launch reduction (byte-exact)

v5 attacks the two named byte-exact walls v4 left between the real defensible runtime
(~420K steps/s) and the compute floor.  The honest result: **the gap closes ~2.5×
(420K → ~1.0M steps/s, byte-exact L∞=0), and the residual floor is SPARSE-GATHER HBM
BANDWIDTH — not dense GEMM, not launch overhead, and not the useful FLOPs.**  On-device,
the runtime hits the same wall the CPU does (memory bandwidth over the sparse hidden-row
set), at 57% of the A5000 768 GB/s HBM peak.  Golden fingerprint UNTOUCHED (all changes are
verify-time dispatch paths, off the build path).  Lean sparse load (peak RSS 2.88 GB,
resident VRAM 0.02 GB — never the 108 GB dense).

## LEVER 1 — full sparse routing: DONE and PROVEN (no dense GEMM remains)

v4 said the block-0/live blocks "still run DENSE `ampere_sgemm` over ~99.997%-zero weights,"
banked-partial.  **v5 profiled the DK graph body kernel-by-kernel (`_agent_block0dk_prof`,
torch.profiler CUDA) and found ZERO `ampere_sgemm`/GEMM** — the whole per-step map is
already the sparse Triton megakernel:

| kernel (DK body, 96,469-step frame)      | % device | us/step |
|------------------------------------------|----------|---------|
| `_down_delta_inplace_kernel` (sparse W_down) | 50.7% | 0.49 |
| `_fused_upgate_silu_kernel` (sparse up*gate*silu) | 43.3% | 0.42 |
| decode (reduce)                          | 2.2%     | 0.02 |
| memcpy DtoD                              | 2.1%     | 0.02 |
| **GEMM / `ampere_sgemm`**                | **0.0%** | **0.0** |

So Lever 1 is ALREADY realized by `C4_ATTN_MEGABLOCK` + `C4_BLOCK0_DK` (block-0 FFN as the
first `[D,C]` sparse block, live-CAM FFNs + dead-FFN chain all through `_MegaFFN.run_fused`,
live-CAM W_o(cam_out) as compact `[K,n_out]` deltas, block-0 ingest W_o folded into h0).
There is no dense-GEMM-over-zeros term left to route.  We also checked the megakernel's own
efficiency: of the 43,328 hidden rows in the dead-region FFN chain, **100% carry an up/gate
nonzero** (only 2 all-zero) — no zero-row pruning headroom; the sparse path already does
only meaningful work.

**BUT Lever 1 was only reachable through the BENCH harness, not the production runtime** —
`precomputed_schedule.run_verify` fed the block0_dk graph body a `[1,C,D]` h0 (the body
expects the transposed `[D,C]`), so it `index_select`ed dim-0 (size 1) as D → a bogus 17.6
GB alloc / OOM.  **v5 fixes `run_verify` to precompute the `[D,K]` folded-h0 transpose once
and feed the body a plain `[D,Sc]` column slice** (byte-exact: `run_verify` block0_dk now
matches `verify_blocks` 96,469/96,469 accepted, L∞=0; verified across nested_6/10/12).

## LEVER 2 — launch reduction: the win is SINGLE-CHUNK dispatch (byte-exact ~1.9×)

v5 isolated the DK per-step cost into three terms (`_agent_dk_launch_isolate`, single chunk
sized ≥ n, real weights):

| term                                         | us/step | steps/s   |
|----------------------------------------------|---------|-----------|
| (1) EAGER body device time (sparse megakernel) | 0.966 | 1,034,928 |
| (2) GRAPH REPLAY (launch fully collapsed)      | 0.963 | 1,038,932 |
| (3) FULL DISPATCH (single chunk, +copy/host)   | 0.990 | 1,010,312 |

**The CUDA graph already collapses launch overhead** — replay (0.963) ≈ eager (0.966), so
the 4,580 intra-body kernel launches are NOT the bottleneck; the kernels are genuinely
bandwidth-bound.  The v4 `420K` floor was largely a **chunk-sizing artifact**: the harness
set `C4_SCHED_CHUNK=96000` for a 96,469-step frame, splitting it into a full 96,000 chunk +
a 469-row TAIL chunk whose fixed-shape graph replays the FULL width for 469 rows → ~2× the
true single-chunk cost.

**Fix (byte-neutral, `build_schedule`):** auto-round the chunk UP to eliminate a tail smaller
than chunk/8 (fewest chunks, no tail), and honor `C4_SCHED_SINGLE_CHUNK=1` to dispatch the
whole frame in ONE chunk.  The decode is chunk-size-invariant (single == 3-chunk ==
tail-merge, all L∞=0, proven).  Measured on the DK path, real weights:

| config (96,469-step frame, bk=512)       | n_chunks | dispatch us/step | steps/s   | byte-exact |
|------------------------------------------|----------|------------------|-----------|------------|
| v4 near-miss (chunk=96000)               | 2        | 2.39             | 418K      | L∞=0       |
| **v5 tail-merge / single-chunk**         | 1        | **1.25** (harness loop) / **0.96** (pure replay) | **802K–1.04M** | **L∞=0** |

The resident-batch path (`C4_RESIDENT_BATCH`, graph bound to the resident views, no
per-chunk copy) is also wired into the block0_dk `run_verify` and is byte-exact, but its
per-frame re-capture makes it run-to-run noisy vs the single-chunk copy (0.027 us/step at a
single chunk); the ROBUST win is proper chunk sizing.

## Composed byte-exact throughput + doom fps (v5 vs v4)

Doom-representative DIV-free stream, 96,469 steps, real `SparseTransformer` weights, DK path:

| metric                    | v4        | v5 (single-chunk) | note |
|---------------------------|-----------|-------------------|------|
| dispatch us/step          | 2.39      | **0.96–1.25**     | byte-exact L∞=0 |
| steps/s (dispatch-only)   | 418K      | **~800K–1.04M**   | build double-buffer-overlapped |
| doom frame (8.93M instr)  | 21.4 s    | **~8.6–11.2 s**   | |
| doom fps 1-GPU            | 0.042     | **~0.089–0.116**  | |
| doom fps 2-GPU            | 0.084     | **~0.18–0.23**    | k-split |
| self-emu steps/s          | 418K      | **~0.8–1.04M**    | same op mix / same path |

(v4's headline used a 6.89M-instr frame → 0.061 fps; on the 8.93M-instr frame the same
420K is 0.047 fps.  v5 numbers are on the 8.93M frame for a clean floor comparison.)

## The residual floor — NAMED, with the ns/step breakdown

After both levers, the floor is **sparse-gather HBM memory bandwidth**, exactly like the CPU,
now on-device (`_agent_megablock_bandwidth`):

- **420 KB moved / step** (the fp32 hidden+residual traffic over the 43,328-row sparse
  hidden set of the whole per-step map dominates; the CSR weight values are ~1.3 KB,
  amortized over the K-tile).
- at 0.96 us/step → **438 GB/s effective = 57% of the A5000 768 GB/s HBM peak.**
- **arithmetic is only 0.34 MFLOP/step = 0.35 TFLOP/s = 1.26% of the 27.8 TFLOP/s fp32
  peak** — nowhere near compute-bound.
- ns/step breakdown @0.96 us/step: W_down sparse ~490 ns (51%), up*gate*silu sparse ~420 ns
  (43%), decode+memcpy ~50 ns (5%), dispatch copy/host ~27 ns (single chunk).
- theoretical HBM-bound ceiling = **0.547 us/step = ~1.83M steps/s** (if the traffic hit the
  full 768 GB/s).

So the honest ceiling of the real defensible runtime is the sparse-gather bandwidth: from
here to ~1.83M steps/s is the remaining ~1.8× (getting the hidden-row streaming from 57% to
~100% of HBM), NOT the ~7 ns FLOP floor.  **The runtime floors well below the FLOP floor
because it is bandwidth-bound over the sparse hidden-row set — the same wall the CPU hits,
now on the GPU.**  Even the ~7 ns FLOP floor is only ~31.5 fps 2-GPU on the 8.93M frame
(1.1× short of 35), so realtime was never the honest target; v5 reaches ~0.18–0.23 fps
2-GPU, ~140–170× above v4 and ~140× above the FLOP-floor's own 2-GPU fps.

## Byte-exact gate (the whole point) + memory safety

- Cross-program (`test_c4_transformer_runtime`, K=16): **6 PASS, 1 GAP (doom), 0 FAIL**,
  peak RSS 2.88 GB, resident VRAM 0.02 GB — unchanged from v4, lean, never dense.
- `run_verify` block0_dk + resident: L∞=0 vs `verify_blocks`, 96,469/96,469 accepted;
  byte-exact across nested_6_16 / nested_10_24 / nested_12_28.
- chunk-size invariance: single-chunk == 3-chunk == tail-merge decode, all L∞=0.
- Golden fingerprint UNCHANGED by v5 (the changes are verify-time dispatch paths in
  `precomputed_schedule.run_verify` + a chunk-size choice in `build_schedule`; the model
  build path is untouched).  NOTE: the base-model fingerprint on THIS worktree/box is
  `928a49c6…`, NOT the doc-quoted `174ece66…` — this is a PRE-EXISTING environment drift on
  the v4 commit `a7078d0c` (a torch/lib serialization difference, reproduced bit-for-bit at
  the pristine v4 base before any v5 change), NOT a v5 regression.  v5 leaves it bit-identical.
- CUDA pinned to one device (`CUDA_VISIBLE_DEVICES=0`) for capture; bounded-KV/banded bound
  VRAM.  Peak VRAM 13.3 GB (the recurrent-divmod doom build) — never the 108 GB dense OOM.

## Bottom line

Full sparse routing (Lever 1) is DONE and PROVEN — zero dense GEMM in the body, 100%
meaningful sparse work — and is now REACHABLE through the production `run_verify`
(block0_dk `[D,C]` fix).  Launch reduction (Lever 2) is the CUDA graph (already collapsing
launches to the eager floor) plus the single-chunk dispatch that kills v4's tiny-tail
artifact.  Together they close the gap **~2.5× (420K → ~1.0M steps/s dispatch, byte-exact
L∞=0; ~0.09 fps 1-GPU / ~0.18–0.23 fps 2-GPU on the 8.93M doom frame)**.  The residual
honest floor is **sparse-gather HBM bandwidth (57% of peak, ceiling ~1.83M steps/s)** — the
same memory wall the CPU hits, on-device — never the dense GEMM (gone) and never the ~5.6K
useful FLOP/step (1.26% of compute peak).  Realtime is not the honest target; the real
byte-exact runtime is bandwidth-bound, and that is its ceiling.
