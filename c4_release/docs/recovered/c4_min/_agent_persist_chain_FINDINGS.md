# PERSIST whole-chain dead-FFN megakernel — FINDINGS (measurement-first)

Goal: push the doom dead-FFN mega-chain from the profiler's stated ~19–32% of HBM peak
toward the ~483 ns/step roofline by **batching the 238 sequential dead-FFN block kernels**
into ONE persistent kernel launch. Base `consolidate-0.5b` @ `e28935ba`. GPU: A5000
(24 GB, 768 GB/s HBM, 64 SMs, 48/100 KB smem/block). Harness:
`_agent_persist_verify.py`, `_agent_persist_timing.py`, `_agent_dep_waves.py`,
`_agent_dispatch_profile.py` (`--chunk 32768`, `C4_FFN_FUSED_HIDDEN=1`).

## The starting point was ALREADY better than the profiler's headline

The profiler's "2.49 µs/step = 19% HBM" is the **2-kernel HBM-hidden path @ block_k=64**.
The doom fps runner (`_agent_faithful_sd_doom_fps.py`, `_agent_frames_2gpu_fps.py`) already
runs `C4_FFN_FUSED_HIDDEN=1 C4_MEGABLOCK_BLOCK_K=512`. **With that config the full doom
dispatch is 1.116 µs/step = 333 GB/s achieved = 43% of HBM peak** (`--chunk 32768`), not
19–32%. Breakdown at K=32768:

| phase                        | µs/step | %     |
|------------------------------|---------|-------|
| mega dead-FFN chain (238 blk)| 0.657   | 58.9  |
| live-CAM (3 blk scatter+FFN) | 0.350   | 31.4  |
| block-0 FFN                  | 0.081   |  7.3  |
| decode lanes                 | 0.025   |  2.3  |
| launch/graph-replay overhead | 0.002   |  0.2  |

HBM floor = 483 ns/step; measured = 1116 ns → **2.3× over the roofline / 43% of peak**, not
5×. Fused-hidden (already shipped) captured most of the profiler's headroom.

## The chain is 202 SEQUENTIAL dependency levels (max wave = 3 blocks)

`_agent_dep_waves.py`: block j reads a residual dim block i<j WROTE. Over the 239 dead
blocks there are **202 dependency levels**, largest parallel wave = **3 blocks**, only
21/238 consecutive pairs independent, 237/239 blocks write a dim they also read
(self-overlap). So the chain **cannot** be batched across blocks into a shared-X
data-parallel grid — the "one kernel processing many blocks' active rows" form is forbidden
by the dependency.

## What CAN be done: the persistent K-parallel kernel (C4_MEGABLOCK_PERSIST)

Key structural insight the profiler missed: the dependency is **entirely intra-K-column**
(block j's read of y[d,k] depends only on block i's write to the SAME y[d,k]), and the K
axis is fully parallel. So ONE kernel with grid `(cdiv(K, BLOCK_K),)` — each program owning
a K-tile and looping ALL 239 blocks over its own K-columns — is correct with **no
cross-program sync** (the read-after-write is within one program's ordered stream). The
239×2 separate launches + 239 index_selects collapse to ~13 launches. Implemented as
`_persist_chain_kernel` (`fused_sparse_ffn.py`) + `_PersistSegment` (`fused_megablock.py`),
gated `C4_MEGABLOCK_PERSIST` (default OFF). Byte-exact: each block snapshots its read dims
into a per-tile scratch before writing, walks the SAME W_down/W_up/W_gate CSRs in the SAME
order as the graphed snap kernel.

### BYTE-EXACT — verified
- `_agent_persist_verify.py`: **L-inf(persist, snap) = 0.0** over the FULL 239-block chain
  at K=64/517/4096 (bit-identical accumulation order), and = 0.0 vs the 2-kernel path.
- `_agent_megablock_deeploop.py` with `C4_MEGABLOCK_PERSIST=1`: **64/64 AX steps match** the
  eager per-step decode.
- Golden flags-OFF UNCHANGED: `069cc32f` (`CUDA_VISIBLE_DEVICES="" python -m
  c4_min._fingerprint_build`). New flag pure-runtime, default OFF.

### PERFORMANCE — it REGRESSES on the A5000 (honest verdict)

`_agent_persist_timing.py` (graph-replayed, so both paths pay ~0 launch overhead):

| path                              | K=16384 µs/step | K=32768 µs/step |
|-----------------------------------|-----------------|-----------------|
| graphed snap chain (bk512/1024)   | **0.94**        | **0.78**        |
| persist bk64 cap96 (best persist) | 1.95            | 1.54            |
| persist bk32 / bk16               | 2.5 / 4.1       | 2.4 / 4.0       |

**Persist is 2–5× SLOWER.** Root cause = OCCUPANCY, not launch. The graph already erased
the launch overhead (profiler: launch residual ≈ 0.002 µs/step), so there was no launch cost
to save. The graphed snap chain launches each block with a `(n_active, cdiv(K,block_k))`
grid — the active-row × K-tile parallelism fills all 64 SMs across the chain. The persist
kernel's grid spans ONLY K-tiles (≤512 programs at bk64/K=32768), and each program runs the
whole 239-block chain serially, so it under-fills the GPU and cannot hide memory latency.
Collapsing to one launch TRADES AWAY the (needed) active-row parallelism. `num_warps` /
`num_stages` sweeps confirm the graphed kernels are already at their occupancy optimum
(`num_warps=4` default is best; raising warps regresses — the per-program work is too small).

## Verdict on the roofline

The graphed snap chain **with fused-hidden + block_k=512** is at the practical kernel-
efficiency ceiling on this A5000 (mega-chain 0.657 µs/step, full dispatch 1.116 µs/step =
43% of peak, 2.3× over the 483 ns floor). The named "batch the sequential blocks" lever is
**byte-exactly implementable (C4_MEGABLOCK_PERSIST) but regresses** — the dependency forbids
across-block data-parallelism, and the K-parallel persistent form sacrifices the active-row
occupancy the graphed per-block launches rely on. The remaining ~2.3× to the roofline is
NOT reachable by launch/tile restructuring; it is bounded by the 202-level sequential
dependency (each block must complete before the next) combined with the tiny per-block work
(median Dff=40, 8 active rows), which limits how much of the GPU any single block can fill.
`num_warps`/`block_k`/persistent-kernel are all exhausted. Deeper wins would need either
lower-precision activations (bf16, byte-exactness risk) or a fundamentally different residual
dependency structure (a model-build change), neither of which is a kernel lever.

## fps (358,058 steps/frame, dispatch-only, this config)
- **Today (shipped fused-hidden+bk512)**: 1.116 µs/step → 0.400 s/frame ≈ **2.50 fps** 1-GPU.
- **2-GPU (frame-level, scales 2×)**: ≈ **5.0 fps** dispatch-only.
- **Persist kernel**: slower → do NOT enable for doom (kept default-OFF; may help only on
  a device/regime where graph launch overhead is NOT already ~0).
- Roofline ceiling (483 ns/step, unreachable here): 0.173 s/frame ≈ 5.8 fps 1-GPU.
