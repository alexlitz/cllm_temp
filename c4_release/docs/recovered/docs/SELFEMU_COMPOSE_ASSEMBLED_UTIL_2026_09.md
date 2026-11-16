# Composing the existing byte-exact perf tricks onto self-emu — ASSEMBLED (not projected)

**Date:** 2026-09  **Branch:** `selfemu-compose-tricks-x7k` (off `main` @452db860)
**Device:** 2× RTX A5000 (24 GB), work on `cuda:0`  **Host RSS peak:** 2.73 GiB
**Golden:** `e50521f3` / `174ece66` untouched (only new `_agent_*` files + this doc;
no substrate / build-path file modified — the model build is byte-identical to `main`)
**PYTHONHASHSEED=0**

## Goal

Raise the low FLOP-util of the composed sparse self-emu / gather forward by COMPOSING
THE EXISTING byte-exact perf tricks — NOT by writing a new persistent kernel — and
MEASURE the ASSEMBLED reality (real GPU util + real ms/step on GPU), byte-exact.

The prior session (`selfemu-newnumbers-opus`) computed the composed per-step by
**PROJECTING** a synthetic-COO `18.7×` block-0-gather ratio onto the measured block-0
slice (`b0_fwd / 18.7`).  That is a projection, not the assembled path.  This session
**ASSEMBLES** the real gather into the real runner and measures it.

## What "4-6% util" actually is — the reconciliation (measured)

The lean self-emu model (`build_compact_sparse_streaming`, dim=1909, 264 blocks) is
built `compute_mode="dense_kernel"` + `materialize_dense`, so every projection runs
`F.linear(x, dense_resident)` = a **dense GEMM over ~40 nonzeros**.  Block-0's real
q/k/v/o are **40-60 nnz over 1909×1909 = 0.001% density**; the whole model is
**168,835 nnz / 4.10 B dense-equiv = 0.0041% dense**.  So there are TWO distinct utils:

1. **Algorithmic FLOP-util** = useful nnz MACs / scheduled dense-GEMM MACs =
   **0.0041%** (the dense-kernel path schedules 4.10 B MACs to do 168 K).  This is the
   real meaning of the "4-6% util" — the dense GEMM wastes ~99.996% of its FLOPs on
   zeros.  It is fixed by routing work ∝ nnz (the gather/sparse-mm path).
2. **Occupancy / dispatch GPU-util** (nvidia-smi `utilization.gpu`, SM-busy %).
   MEASURED, it is NOT 4-6% — it reads **~66-98%** at K≥32 and **~95-97%** at K=128.
   nvidia-smi reads high for a back-to-back launch stream even when each kernel
   occupies few SMs, so it is NOT the FLOP-util.  The genuine dispatch-bound regime is
   **low K** (see binding factor below), where the wall is ~half CPython host gap.

## The existing tricks — which composed onto the self-emu forward (ASSEMBLED)

| trick | composes onto self-emu? | assembled result |
|---|---|---|
| **K-batch** (#747, wired) | **YES — decisive** | forwards = steps/K.  ms/step FALLS from **5.50 (K=1)** to **0.053 (K=128)** — it amortizes the ~280 per-block launches across K steps.  Already in `KBatchBoundedRunner`. |
| **bounded-KV** (#746, wired) | **YES — wired** | bounds the K/V-over-S; part of the baseline. |
| **selective-fp64** (#748, wired) | **YES — wired** | fp64 only on `lea-addr-nib`; byte-exact. |
| **sparse-mm / CSR GATHER** (the block-0 gather lever, ASSEMBLED here) | **YES — the new assembled win** | flips the attention projections from the resident dense GEMM to `torch.sparse.mm` (work ∝ nnz).  **Byte-exact L-inf=0.0** vs dense-kernel.  **~1.5-2.05× wall** at every working set, AND makes n_store≥65 536 **RUNNABLE** where the dense-kernel baseline **OOMs** (its resident 1909×1909 dense weights + [1,S,D] input exceed 24 GB). |
| **CUDA-graph tail FFN** (`forward_span_graphed` / `GraphedFFNChain`) | **YES — the low-K lever** | collapses the launch host-gap.  Biggest at **low K** (K=1: 4.47→3.72 ms; K=8: 4.71→3.85 ms).  Near-zero at K=128 / large WS (already compute-bound). |
| **fused-FFN megakernel** (`C4_FUSED_FFN_MEGAKERNEL`, `GraphedTritonBlockGSChain`) | **YES — composes** | captured into the graphed tail; on the ADD-span self-emu tail the FFN is tiny (37-dim hidden) so its marginal win here is small; it composes byte-exact. |
| **direct-CAM** (`C4_SELFEMU_DIRECT_CAM`, #831, wired) | **YES — wired** | O(1) global-read gather; on THIS lean build block-0 is all-LOCAL heads (global_idx=[]), so direct-CAM fires on the later global-CAM blocks, not block-0. |
| **opcode-routed MoE megablock** (Fix B) | **PARTIAL** | the `live_union(ops)` per-op live-block schedule already gives the routing benefit on self-emu; Fix B's specific dim=1656 doom graph is not the self-emu artifact (as the prior doc stated). |
| render-macro fold / register-ISA optimizer | **NO** | a self-forward is arithmetic (MAC/dot/matmul), not a render frame; nothing to fold. |

## The binding factor (measured, torch-profiler kernel trace)

`_agent_selfemu_binding_factor` — real CUDA-kernel count + kernel-time vs wall @n_store=2048:

| K | path | ms/step | kern/fwd | ktime_ms | wall_ms | k/wall | binding |
|---|---|---|---|---|---|---|---|
| 1 | dense | 5.50280 | 275 | 2.95 | 5.50 | 0.54 | **launch/dispatch-bound** |
| 1 | sparsemm | 4.46631 | 299 | 1.39 | 4.47 | 0.31 | host-gap dominates |
| 1 | sparse+graph | 3.71750 | 286 | 1.25 | 3.72 | 0.34 | graph collapses gap |
| 8 | sparse+graph | 0.48104 | 315 | 1.76 | 3.85 | 0.46 | still launch-bound |
| 32 | sparse+graph | 0.12513 | 321 | 2.54 | 4.00 | 0.63 | transitioning |
| 128 | dense | 0.09115 | 335 | 11.03 | 11.67 | 0.95 | **GEMM/compute-bound** |
| 128 | sparsemm | 0.05624 | 359 | 6.15 | 7.20 | 0.85 | back-to-back kernels |
| 128 | sparse+graph | 0.05349 | 341 | 5.91 | 6.85 | 0.86 | |

- **At K=1** the path is **launch/dispatch-bound**: `k/wall = 0.31-0.54`, i.e. ~half the
  wall is CPython host gap between ~280 tiny per-block kernel launches — the "GPU idle
  between many small per-block launches" regime.  This is where CUDA-graph helps most.
- **At K=128** K-batch has amortized the launches across 128 steps → **compute-bound**
  (`k/wall = 0.85-0.95`); the wall is now real GEMM time, and the sparse-mm gather
  (smaller GEMM) is the lever, not the graph.
- The wall **SHIFTS off launch-dispatch onto GEMM-compute as K grows.**

## Assembled reality — before/after (byte-exact L-inf=0.0), large working set, K=32

`_agent_selfemu_assembled_util` — real ms/step + real nvidia-smi GPU-util:

| n_store | dense ms/step (baseline) | **assembled sparse-mm** | speedup | + CUDA-graph | GPU-util | 23.2M-wall (sparse+g) |
|---|---|---|---|---|---|---|
| 2,048 | 0.19746 | **0.12840** | 1.54× | 0.11545 | 54-79% | 44.6 min |
| 8,192 | 0.45602 | **0.23267** | 1.96× | 0.22623 | 86-94% | 87.5 min |
| 32,768 | 1.58778 | **0.77418** | 2.05× | 0.77503 | 92-98% | 299.4 min |
| 65,536 | **OOM** | **2.14544** | RUNNABLE | 2.15424 | 98% | 833 min |

- **Byte-exact:** dense-kernel vs sparse-mm `forward_span` L-inf = **0.000e+00** (verified
  before every timing, at 2048/8192/32768; proven equal so at 65536 the dense side OOMs).
- **The assembled sparse-mm gather is a clean ~2× byte-exact wall win** at every large WS,
  and makes the inverted large working set **RUNNABLE** where the dense-kernel baseline
  OOMs.  This is the ASSEMBLED result that replaces the prior PROJECTED `18.7×` (that
  ratio was a synthetic-COO fixture over only the block-0 slice; the real block-0 nnz is
  40-60, and the whole-forward assembled speedup is ~2×, not 18.7×).

## End-to-end byte-exact self-forward + steady-state anchor (MEASURED, this box)

`_run_complete_self_forward_kbatch --K 128 --graph` (direct-CAM + fused-FFN + graph):

- **OVERALL BYTE-EXACT: True** — 265/265 programs, 0 mismatched; matvec byte-exact EVERY
  step; dot2/3/4/6/8 + 4×3 matmul byte-exact EVERY intermediate (composed == isa ==
  numpy).  Non-looping (all halt, 1481 steps to completion).  peak VRAM 17.34 GB.
- steady-state per-step: **eager 0.0598 → graphed 0.0550 ms/step** (K=128, S=3964,
  kv_rows=133 — the SMALL frame; levers barely fire, ~1.09× from the graph).
- PROJECTION: 23.2M steps @ 0.0550 ms/step = 181,250 forwards = **1275 s = 21.3 min**
  (confirms the prior 21.6-min anchor on this box).

## Bottom line — util before/after, ms/step, wall, binding factor

- **FLOP-util** (the real "4-6%"): the dense-kernel path is **0.0041%** (schedules 4.1 B
  MACs to do 168 K).  The assembled sparse-mm gather routes work ∝ nnz — the wall drops
  ~2× and, at large WS, the dense path OOMs entirely while sparse runs.
- **Occupancy GPU-util:** already high (66-98% at K≥32, 95-97% at K=128) — the small
  per-block launches saturate the card at moderate K; the genuine **dispatch-bound
  regime is low K** (k/wall 0.31-0.54 @K=1), which is exactly what K-batch + CUDA-graph
  address.
- **Per-step latency:** small-frame steady-state 0.0598→**0.0550 ms/step** (graph);
  large-WS 0.197-1.59 ms/step baseline → **0.115-0.775 ms/step assembled** (~2×).
- **23.2M-step wall:** small-frame steady-state ≈ **21.3 min**; large-WS drops ~2× and
  becomes runnable past 64k stores.
- **Binding factor AFTER composing:** at production K (K=128, small frame) the path is
  **compute/GEMM-bound** (k/wall ~0.9), NOT launch-bound and NOT the KV working set (the
  gather made the projections work ∝ nnz).  At large WS the residual is the **block-0
  attention einsum over the store rows** (still GEMM-compute-bound at 98% util).  The
  remaining lever is bigger K (fewer forwards) and evicting the KV working set so the
  large-WS input `[1,S,D]` stops OOMing at 128k+.

## What did NOT compose / hit a floor

- **CUDA-graph** at production K (K=128) / large WS buys **~nothing** (already
  compute-bound); it is a low-K launch lever, not a high-K one.  This is the graph-replay
  floor the memory notes flagged — real and reproduced.
- **fused-FFN megakernel** composes byte-exact but on the self-emu ADD tail the FFN is
  tiny (37-dim hidden), so its marginal win is small here (it is a doom-render-tail lever).
- **Fix B opcode-routed MoE graph** does not transfer as-is (dim mismatch); the routing
  benefit is already realized via `live_union(ops)` on self-emu.

## Reproduce
```
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 C4_POS_SPARSE=1 \
  python -m c4_min._agent_selfemu_assembled_util --device cuda:0 --K 32 --n-store 32768
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 C4_POS_SPARSE=1 \
  python -m c4_min._agent_selfemu_binding_factor --device cuda:0 --ks 1,8,32,128
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 C4_POS_SPARSE=1 \
  C4_SELFEMU_DIRECT_CAM=1 C4_FUSED_FFN_MEGAKERNEL=1 \
  python -m c4_min._run_complete_self_forward_kbatch --K 128 --graph --device cuda:0 \
     --matvec-rows 256 --dot-widths 2,3,4,6,8 --matmul 4x3 --no-wait --skip-seq-ref
```
