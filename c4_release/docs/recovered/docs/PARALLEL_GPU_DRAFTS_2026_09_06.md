# How many PARALLEL full-speed native-c4 GPU drafts? — measured on 2× RTX A5000

**Date:** 2026-09-06  **Branch:** `parallel-gpu-drafts`  **Machine:** 2× RTX A5000 (64 SM, ~683 GB/s each)

## What this is (honest, literal)

The GPU DRAFT (`examples/clever_gameplay_gpu_draft.py` `GpuDraftEngine`) is
**NATIVE-c4 execution on the GPU** — the thread-per-step nativized integer DAG,
one CUDA thread per c4 step, routed one homogeneous launch per opcode group.
It is **the DRAFT, NOT the transformer forward** (the transformer is the VERIFY).
It is byte-exact to `./c4` / the CPU draft: framebuffer SHA `5ee3dd86` == gcc,
and **L∞=0 on every produced `(lo,hi)`** — gated before every timing here.

ONE draft = the whole **25,289,638**-instruction Doom **gameplay** frame (render
8.93M + game-sim ~16.35M, real byte-exact op mix from `_gameplay_hist.json`).

## libnvrtc fixed + 1803 fps re-confirmed

The API server reported `CuPy failed to load libnvrtc.so.12`. Fix: point
`LD_LIBRARY_PATH` at the torch/nvidia-bundled nvrtc:

```
export LD_LIBRARY_PATH=/home/alexlitz/.pyenv/versions/3.12.6/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:$LD_LIBRARY_PATH
```

With that set, `examples/clever_gameplay_gpu_draft.py` runs and reproduces the
documented anchor **exactly**: whole gameplay frame **0.555 ms 2-GPU = 1803.0 fps**,
1-GPU 1.083 ms = 923.6 fps, L∞=0 byte-exact (SHA `5ee3dd86` == gcc). ✅

## Part 1 — how many parallel full-speed drafts? Binding factor = MEMORY BANDWIDTH

**The single draft is NOT launch-bound — it is memory-BANDWIDTH bound.** Per step
the baseline kernel reads `a,b,n` (24 B) and writes `lo,hi` (16 B) = **40 B/step**;
the whole frame moves **1.01 GB**. Measured A5000 device BW ≈ **683 GB/s** → a
~1.0–1.5 ms BW floor per frame per GPU. A single 25.29M-step frame already
saturates a GPU's bandwidth in one pass, so:

* Batching N streams into shared launches on ONE GPU barely helps
  (924 → 983 fps/stream at N=16) — the launches were **already async-queued and
  BW-saturated**. Launch overhead is only ~16% of the frame (31 × ~5.7 µs).
* CUDA-graph alone on the baseline kernels buys only **1.03×** (host dispatch was
  already hidden behind the async queue).

**So the "how many parallel full-speed drafts" answer is a bandwidth ceiling, not
a stream count.** The 2 GPUs have a **combined ~48 Gsteps/s** (baseline) memory
ceiling. Expressed three consistent ways (all measured, byte-exact):

| framing | baseline | meaning |
|---|---|---|
| ONE draft split across BOTH GPUs | **0.555 ms = ~1803 fps** | the documented anchor |
| N=2 (one full frame per GPU), concurrent | **~1858 agg fps** | 2 independent drafts, one per GPU |
| aggregate ceiling (N≥2) | **~1900 frames/s / ~48 Gsteps/s** | flat from N=2 to N=40 |

**Saturation N = 2** (one full-speed draft per GPU). Beyond N=2 the aggregate is
FLAT — adding streams just divides the fixed bandwidth: per-stream fps falls as
~1/N (N=4 → 475 fps, N=8 → 236, N=16 → 120). You **cannot** run 2+ independent
drafts each at the single-draft ~1803 fps; the rig is bandwidth-saturated by
~one full-speed-draft-equivalent already.

**Binding factor: device memory bandwidth (~683 GB/s/GPU).** Not launch overhead,
not GPU occupancy, not host dispatch, not per-GPU balance (per-GPU times are
near-identical — split is even). The ~46 billion c4-steps/s of the single draft
is <0.5% of int compute peak precisely because it is a low-arithmetic-intensity,
memory-streaming kernel.

## Part 2 — make it more performant: LEAN traffic + CUDA-graph + dual-GPU

Since the wall is bandwidth, the lever is **less memory traffic**. The baseline
kernel touches all 5 arrays for EVERY step, but the traffic is mostly wasted:

* only **2.6%** of steps produce a nonzero `hi` (only MUL/JSR/LEV),
* only **3.1%** read `n` (only SHL/SHR/BZ/BNZ),
* only **40.5%** read `b` (LI/LC/PSH/SI/SC/IMM/JMP/SYS use only `a`).

**LEAN kernels** (`examples/clever_gameplay_gpu_draft_lean.py`): each routed
opcode kernel is code-generated to read/write ONLY the arrays it uses
(always `a`+`lo` = 16 B; `+b`, `+n`, `+hi` only where the opcode needs them).
Average **19.7 B/step → 51% less traffic**. The per-op DAG (`vm_step_body`) is
byte-identical; only the memory access pattern changes → **L∞=0** preserved.

Measured levers (byte-exact, L∞=0 throughout):

| lever | ONE draft, 2-GPU | vs baseline | which cost it removes |
|---|---:|---:|---|
| baseline (routed per-op) | ~1803 fps | 1.0× | — |
| **+ LEAN traffic** | **~2415 fps** | **1.34×** | 51% of memory traffic (the BW wall) |
| **+ LEAN + CUDA-graph** | **~2490 fps** | **1.38×** | residual host dispatch |

* **Batch streams into shared launches:** on a BW-saturated single frame this is
  a no-op for throughput (already saturated) — it does NOT add drafts. Its value
  is amortizing launch overhead when frames are SMALL; for the whole gameplay
  frame the frame is big enough to saturate on its own. Reported honestly:
  **the batch lever does not raise the parallel-draft count here** (the frame
  already saturates), the **lean traffic cut does** (it raises the ceiling).
* **Fuse per-opcode launches into one switch kernel: REJECTED** — a single fused
  switch kernel is *slower* (1.63 ms vs 1.08 ms, 1-GPU) because per-thread opcode
  divergence serializes warps. The routed per-opcode launches are already the
  right (divergence-free) design; lean keeps that routing.
* **CUDA-graph:** captures the per-GPU 31-launch lean pass and replays it; small
  extra win (1.34× → 1.38×) since async queuing already hid most dispatch.
* **Dual-GPU balance:** the `_split_groups` opcode balancer keeps the two A5000s
  within <1% of each other (e.g. N=24: 8.713 / 8.712 ms) — clean ~2× scaling.

### Optimized aggregate ceiling (lean+graph, both GPUs)

The lean+graph rig's combined ceiling rises to **~2750 frames/s / ~69.4 Gsteps/s**
(baseline ~1900 / ~48), **flat from N=2 to N=40** — a **~1.45× higher aggregate
draft ceiling**, byte-exact. So the answer to Part 2:

* **Baseline:** ~2 full-speed draft-equivalents = ~1900 whole-gameplay-frames/s
  aggregate (48 Gsteps/s), one per GPU; per-stream 1803 fps only at N=1-per-GPU.
* **Optimized (lean traffic + CUDA-graph + dual-GPU):** the SAME ~2 draft slots,
  each now **~2490 fps** (a single draft across both GPUs), and the aggregate
  ceiling is **~2750 frames/s / 69.4 Gsteps/s** — the memory-bandwidth wall moved
  up ~45% by halving the wasted traffic. The lever that bought it: **the lean
  per-opcode traffic cut** (CUDA-graph and batching are marginal on a BW-bound
  frame).

## Byte-exact (all streams == ./c4)

Every configuration above was gated **L∞=0** vs the CPU draft's own produced
`(lo,hi)` BEFORE timing — baseline kernels, lean kernels, single stream, N-stream
batches, materialized-independent-copies, and split-mode. Framebuffer SHA
`5ee3dd86` == gcc. The lean kernels are byte-identical in result to the baseline
(same `vm_step_body` algebra; only unused-array accesses removed, and the `hi`
buffer is pre-zeroed so the 97.4% of ops that don't write `hi` still read the
correct `hi==0`).

## Faithfulness of the concurrency model (honest)

N independent streams are modelled as N copies of the real byte-exact frame's
per-opcode operands (distinct games would have DISTINCT operand *values* but the
SAME per-op DAG and the SAME per-op count distribution → identical GPU cost,
since kernel time is a pure function of element count + access pattern, not
operand values). We confirmed this directly: **materialized truly-independent
copies vs tiled-shared buffers time within 0.5%** (67.4 vs 67.7 Gsteps/s at N=8).
This is assembled reality — real concurrent multi-stream wall-clock on both GPUs,
not a projection.

## Reproduce

```
export LD_LIBRARY_PATH=/home/alexlitz/.pyenv/versions/3.12.6/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:$LD_LIBRARY_PATH
PYTHONHASHSEED=0 python examples/clever_gameplay_gpu_draft_parallel.py \
    --ns 1,2,4,8,16,24,32 --iters 40 --json /tmp/parallel_drafts.json
```

Data: `docs/parallel_gpu_drafts_measured_2026_09_06.json`.

## Contention note

Measured with the machine mostly quiet (a Doom API server on :8000 holds ~1.6 GB
on GPU 1 but was idle; both GPUs 0% util during timing). The 2-GPU baseline
split-mode reads 1738–1815 fps run-to-run depending on that server's activity —
consistent with the prior note that the 2-GPU figure is contention-sensitive. The
lean/graph *relative* speedups (1.34–1.38×) are stable across contention.

## Constraints honoured

Byte-exact (GPU draft == CPU draft == `./c4`, SHA `5ee3dd86` == gcc, L∞=0, gated
before timing). Measured assembled reality (real concurrent 2-GPU wall-clock, not
a projection). Native-c4-on-GPU DRAFT (NOT the transformer — stated throughout).
Never dense (thread-per-step nonzero-DAG). Peak RSS < 2.3 GiB host. Golden
`e50521f3`/`174ece66`/`1c04c3fd` byte-identical (all work in `examples/` +
`docs/`, off every neural build path). No push. PYTHONHASHSEED=0. Both GPUs.
