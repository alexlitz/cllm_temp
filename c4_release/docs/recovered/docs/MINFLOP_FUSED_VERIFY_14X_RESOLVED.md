# Min-flop whole-frame verify: the 14× gap RESOLVED (measured, A5000)

**Question.** The min-flop neural-VM whole-frame verify was measured two ways that
disagreed ~14×: a torch op-gather verify reported ~4.16 ns/step (~45 fps, B=1M) while
a fresh WebGPU WGSL single kernel reported ~0.29–0.50 ns/step (~382–680 fps, B=4.19M).
Which is right — was the torch verify under-optimized, or is the WebGPU number inflated?

**Verdict (both were measuring the wrong thing, in opposite directions).**
The gap is explained by kernel fusion on the torch side and by readback on the WebGPU
side. A truly single-kernel-FUSED Triton verify settles it:

| path | ns/step | fps (÷5.31M) | what it measures |
|---|---|---|---|
| torch eager `_neural_step` (B=262K) | 328 | **0.6** | ~8,381 device kernel launches/step — NOT fused |
| torch eager `_neural_step` (B=1M) | 159 | **1.2** | same, launch-amortized at large B |
| WebGPU WGSL **compute-only** (benchTile, op-gathered) | 0.27–0.29 | **646–695** | compute dispatch only, NO readback, static in-VRAM tile ×60 |
| fused **Triton** **compute-only** (op-gathered, B=1M) | 0.44–0.47 | **404–430** | compute only, same methodology as WebGPU |
| fused **Triton** end-to-end verify (on-device compare, whole 2M trace) | 1.71 | **110** | fused fwd + on-device L∞/mismatch, read back the verdict |
| WebGPU **on-device** verify, trace pre-uploaded once | 9.6 | **~19–20** | fused fwd + on-device compare, read back the verdict |
| WebGPU full end-to-end (D2H all outputs + JS compare) | ~107 | **~1.7** | the naive host-side verify |

All byte-exact: **L∞ = 0**.

## 1. The torch "45-fps" path was NOT fused (the real structure)

`torch.profiler` over one `Fp32LimbFullISAVM._neural_step` (the op-gather one-hot
forward) at B=262,144:

- **14,422 aten op calls / step**
- **8,381 DEVICE (CUDA) kernel launches / step**
- dominated by **13× `torch.stack`/`aten::cat`** (the one-hot commit builds a 40-wide
  stack per output channel) + ~1,132 `mul` + ~1,080 `add` + ~687 `div`/`floor` +
  13× `aten::sum` (the weighted-sum reduce) + 123× `where`.

Measured wall: **0.6 fps** at B=262K, **1.2 fps** at B=1M. There is NO CUDA graph and
NO fusion — it is hundreds-to-thousands of tiny elementwise kernels per step, each
round-tripping the (B,) half-pairs through HBM/L2. The d64-class arithmetic is trivial;
the wall is entirely the launch/HBM overhead of ~8.4k kernels/step. So the reported
"~45 fps / 4.16 ns" torch number was **not** this eager `_neural_step` path (which is
~1 fps); whatever produced it, the eager op-gather verify is ~1 fps and was massively
under-optimized.

## 2. A truly fused single kernel (Triton) matches WebGPU's compute throughput

`examples/minflop_triton_verify.py` is the torch/Triton equivalent of the WGSL single
kernel: ONE Triton kernel per lane does the WHOLE step — 40-candidate compute (dense)
or op-gathered, the one-hot opcode select, commit all 13 output channels — mirroring
`web/minflop_realfwd.wgsl` exactly (c4/Doom ISA, mode==1). Compute-only (same
benchTile methodology as WebGPU), it hits **0.44–0.47 ns/step (~404–430 fps)** at large
B — the **same order** as WebGPU's 0.27–0.29 ns/step (~646–695 fps). The remaining
~1.5× is op-gather occupancy/scheduling, not a methodology artifact.

=> **The WebGPU ~660 "compute throughput" is NOT inflated as a compute number.** A real
fused kernel on the A5000 reaches the same ballpark. Fusing the torch verify into one
kernel closes the "14×" vs compute-only — the old op-gather torch verify was
under-optimized by ~3 orders of magnitude (1 fps → 400+ fps compute-only).

## 3. …but the 660 is COMPUTE-ONLY; the honest verify includes readback

The WebGPU headline comes from `benchTile()`, which times ONLY
`device.queue.onSubmittedWorkDone()` after re-dispatching the SAME static in-VRAM tile
60×. It never copies a result back and never compares to the expected outputs — it is
not verifying anything. Re-measured honestly (`web/minflop_realfwd_honest_e2e.mjs`):

- **compute-only** (reproduced): 646–695 fps op-gathered / 399–407 fps dense.
- **readback-only** (dispatch + D2H map, no compare): 56–64 ns/step → **~3 fps**
  (138–222× slower than compute-only).
- **full end-to-end** (D2H all outputs + JS per-field compare): ~107 ns/step → **~1.7 fps**.
- **on-device compare + verdict-readback**, trace pre-uploaded once
  (`web/minflop_realfwd_verify.wgsl`): 9.6 ns/step → **~19–20 fps** — the fair,
  apples-to-apples WebGPU verify.

The fused Triton verify, reducing on-device and reading back only the verdict, is
**1.71 ns/step → ~110 fps** end-to-end. It is faster than WebGPU's honest ~20 fps
because Dawn pays a larger per-submit/mapAsync latency, while torch/Triton keeps the
trace resident and fuses the reduce into the same CUDA launch schedule.

## 4. Kernel-count accounting that explains the gap

- The 14× "torch 45 vs WebGPU 660" was a comparison of two different quantities:
  an under-optimized (un-fused, ~8.4k launches/step, ~1 fps) torch path against a
  fully-fused compute-only (no-readback) WebGPU path.
- Fusing the torch verify into ONE kernel (Triton) raises it from ~1 fps to ~430 fps
  compute-only — the torch side was under-optimized by ~400×, far more than 14×.
- The WebGPU 660 is a real compute-throughput number but is NOT a verify: it omits the
  readback + comparison. An honest GPU-resident verify (on-device compare, verdict
  readback) is **~20 fps (WebGPU) / ~110 fps (fused Triton)**.

## The honest min-flop GPU whole-frame-verify fps

- **Compute throughput (no readback), fused, A5000:** ~400–700 fps — real, not inflated.
- **Honest end-to-end verify (byte-exact, verdict readback), fused Triton:** **~110 fps.**
- **Honest end-to-end verify, WebGPU (on-device compare, upload-once):** **~20 fps.**
- The old eager torch op-gather verify (~1 fps) was **under-optimized** (~8,381
  kernel launches/step, not fused); the WebGPU 660 was **compute-only** (no readback).
  Both are now reconciled: the fused min-flop verify is compute-capable at ~400+ fps and
  honestly verifies at ~110 fps (Triton) / ~20 fps (WebGPU).

## Byte-exact gate (L∞ = 0, non-negotiable)

- fused Triton == WASM c4vm draft over the real 2,000,000-step Doom trace
  (1,999,990 neural steps × 13 fields): **L∞ = 0**, DENSE and OP-GATHERED.
- fused Triton == independent fp64/int oracle of the c4/Doom ISA, 200,000 random steps
  over ALL 30 ops × the full 32-bit range (negatives, byte boundaries, div-by-zero,
  max shift): **L∞ = 0**, DENSE and OP-GATHERED.
  (`examples/minflop_triton_oracle_gate.py`)
- WebGPU on-device verify over the same trace: **mismatch = 0**.

## Artifacts

- `examples/minflop_triton_verify.py` — the fused single-kernel Triton verify
  (byte-exact gate + throughput bench: compute-only, CUDA-graph, honest end-to-end).
- `examples/minflop_triton_oracle_gate.py` — fp64/int oracle byte-exact gate.
- `examples/minflop_profile_torch_step.py` — torch `_neural_step` kernel-launch profiler.
- `web/export_doom_trace.mjs` — dumps the shared per-step Doom trace (branch
  `minflop-real-forward`).
- `web/minflop_realfwd_honest_e2e.mjs` + `web/minflop_realfwd_verify.wgsl` — honest
  WebGPU verify (readback + on-device compare), same branch.

Measured on NVIDIA RTX A5000 (Ampere), Triton 3.6 / torch 2.10 / Dawn WebGPU. Golden
`174ece66` untouched — all of this is example/web/doc only, off every model build path.
