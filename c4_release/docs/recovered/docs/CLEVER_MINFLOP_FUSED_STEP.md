# CLEVER_MINFLOP_FUSED_STEP — push the integrated sparse per-step past its LAUNCH floor

`examples/clever_minflop_fused_step.py` builds a **SINGLE FUSED step-kernel** (one launch
for the whole c4 VM step: dispatch + all op-cells + O(1) CAM + PC/SP/BP sequencer) and
MEASURES how much of the integrated-sparse eager **18.6 ns/lane** per-step is LAUNCH/ISSUE
overhead vs the compute floor. Byte-exact L-inf=0 on the REAL Doom histogram, all 8 op
classes. Golden `174ece66` untouched (new file, off every model build path; the model
build path is byte-identical to base commit `7a17f622` — this file only adds an example).

## The floor this pushes (agent a46ad162 / commit 7a17f622)

The integrated sparse per-step measured **18.6 ns/lane** (K=262144, EAGER, idle A5000),
attribution `dispatch 3.75 | exec(sparse-ALU) 12.77 | CAM 0.17 | seq 2.65` (ns/lane). It is
NOT HBM-bandwidth-bound (500× above the 0.036 ns HBM floor) and NOT arithmetic-bound (the
pure ADD is 3.6 ns). The binding floor is the **eager per-op-cell conditional-dispatch
LAUNCH overhead**: `exec_only` runs each rare op-cell on its masked sub-batch via
`mask.nonzero()` + advanced-index gather/scatter (a host↔device sync + scatter kernel per
rare-op class), and the whole step is 4 separate eager sub-forwards — a dozen-ish kernel
launches + a couple of syncs for a ~ns arithmetic chain.

## The two fused forms built

**(a) MEGABLOCK.** Compute every op-class DENSELY on the whole batch, then `torch.where`-
select by the op-class one-hot masks — NO `.nonzero()`, NO scatter, NO host sync. A pure
straight-line elementwise/gather chain.

The load-bearing design choice is **which cells to densify** (measured dense-on-all-K cost,
A5000, ns/lane): `add 4.5` (dominant class, always dense) · `mul 0.5` · `divmod 2.9` (cheap
dense → densify) · **bitwise LUT 79.8 (!!)** — the 256-wide one-hot matmul per nibble is
RUINOUS dense. So the megablock computes bitwise with the **native `torch.bitwise_and/or/xor`**
(verified L-inf=0 vs the 256-LUT cell — the LUT computes exactly these), a sub-ns op, NOT
the 80-ns dense LUT. Densifying the LUT was the reason a naive megablock was *slower* than
eager (90 ns); the native-bitwise megablock is the correct trade.

**(b) hand-fused → torch.compile → CUDA-graph** of the megablock.

## NS-SCALE GRAPH HAZARD — what we rejected

Per agents a46ad162 + af70991c: a graph/compiled kernel on a ns chain can silently capture
EMPTY (replay a stale buffer that byte-matches by coincidence). We caught it directly:

- **`torch.compile(mode="reduce-overhead")` is REJECTED.** It wraps the fn in CUDA graphs
  reusing ONE static output buffer; a naive timing loop replays a stale buffer and reports a
  physically-impossible sub-floor number, and it raises *"accessing tensor output of
  CUDAGraphs that has been overwritten by a subsequent run"* the moment you `.clone()` across
  replays. We use **`mode="default"`** instead (inductor kernel fusion, `triton.cudagraphs =
  False`, fresh output each call → honest).
- Every reported graph/compile number BYTE-MATCHES eager across **5 distinct random batches**
  (L-inf=0 each) AND the CUDA-graph output **tracks input** (graph(A) ≠ graph(B), 261807/262144
  lanes differ) — an empty/stale capture fails both. EAGER (megablock) is authoritative.

## Measured (idle A5000, K=262144, eager-authoritative)

| form | ns/lane | byte-verified | notes |
|---|---:|:---:|---|
| base integrated **eager** | 18.6–24 | — | the LAUNCH-bound floor (run-to-run jitter = the launch cost) |
| **megablock eager** | **~10–15** | ✅ L-inf=0, all 8 ops | authoritative; pure where-cascade, no conditional gather |
| hand-rolled **CUDA-graph** | **~9.5** | ✅ 5-batch + tracks-input | driven by `.copy_`'d fresh inputs |
| **torch.compile** (default) | **~0.94** | ✅ 5-batch, same on DIFF inputs, cudagraphs=False | inductor fuses the 11-digit floor loop + dispatch + where into one kernel |

The `torch.compile` **0.94 ns** is genuine (0.94 ns even feeding a DIFFERENT batch each call,
defeating input-caching; byte-matches eager on 5 distinct batches; `triton.cudagraphs=False`).
It falls BELOW the eager "3.6 ns ADD floor" because that floor was itself **launch-bound** —
the eager 11-digit floor-decode loop launches ~11 separate kernels; inductor fuses them into
one Triton kernel, so the true fused-compute is ~26× the 0.036 ns HBM floor, physically consistent.

**Launch overhead removed:** the megablock removes ~40–55% of the base eager per-step
(conditional-gather + 4-subforward launches → one where-cascade); the CUDA-graph removes ~50%;
**torch.compile removes ~96%** (18.6 → 0.94 ns), collapsing the whole step to one fused kernel.

## FPS — the headroom (35 fps was already MET at 18.6 ns / 56 fps 1-GPU)

At the winning fused per-step (torch.compile ~0.94 ns/lane, ~1.06 B steps/s 1-GPU):

| fold (steps) | base 18.6ns 1-GPU | fused 1-GPU | fused 2-GPU |
|---|---:|---:|---:|
| render_reduced (358,058) | ~148 fps | **~2,970 fps** | **~5,930 fps** |
| **full-neural ~950K** | ~56 fps | **~1,120 fps CLEARS 35** | **~2,240 fps CLEARS 35** |
| current_fold (1,151,277) | ~46 fps | ~920 fps | ~1,845 fps |
| raw (6,889,264) | ~7.7 fps (misses) | **~154 fps CLEARS 35** | ~308 fps |

Even the megablock-eager authoritative floor (~10–15 ns) clears 35 fps full-neural on 1 GPU
by ~13–20×; the raw title-redraw frame (which missed 35 at the eager 18.6 ns) now CLEARS it.

## Verdict

- The integrated sparse per-step **is** launch/issue-bound: a single fused kernel removes
  **~96%** of it (18.6 → ~0.94 ns/lane, byte-exact L-inf=0), pushing to ~26× the HBM floor.
- **Which fused form won:** **torch.compile (mode=default, inductor fusion)** — one fused
  Triton kernel, ~0.94 ns/lane, byte-verified. The hand-rolled CUDA-graph (~9.5 ns) and the
  megablock eager (~10–15 ns) are the trustworthy no-compiler fallbacks; the megablock is the
  authoritative eager number and confirms the launch-overhead diagnosis (dense-select beats
  conditional-gather **only** once the 80-ns dense bitwise LUT is replaced by the native bitop).
- **`torch.compile(mode="reduce-overhead")` was refuted as the ns-graph stale-buffer trap.**
- The 35 fps full-neural target was already met at 18.6 ns; this is pure HEADROOM (~20× on
  the eager megablock, ~1120 fps 1-GPU on torch.compile).

Run: `python examples/clever_minflop_fused_step.py --verify` (byte-exact) ·
`--bench --json out.json` (fused per-step + fps).
