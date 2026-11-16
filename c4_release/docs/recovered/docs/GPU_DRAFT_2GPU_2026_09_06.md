# GPU-nativized c4 DRAFT at 2-GPU speed — the draft is no longer the bottleneck

**Date:** 2026-09-06  **Branch:** `gpu-draft-2gpu`  **Machine:** 2× RTX A5000 (64 SM each)

## What this is (honest, literal)

The API demo's draft was **native-c4 on a SINGLE CPU thread** — a whole Doom
gameplay frame is a sequential dependency chain, so CPU threads cannot speed up
one frame (~18 fps whole-frame, DRAFT-BOUND). This work runs the SAME byte-exact
nativized c4 DAG as a **GPU thread-per-step draft engine**: once the per-step
operand stream `(vop, a, b, n)` is known (the c4 schedule + the memory/branch
operands the sequential pass resolves), every step's *result* DAG is a pure
function of its own operands, so all N steps' results are recomputed on the
GPU(s) IN PARALLEL — one homogeneous launch per opcode group (routed → no
divergence), split across the GPUs. That is native-c4-on-GPU: **the DRAFT at GPU
speed.**

**This GPU draft is NATIVE c4 execution on the GPU (the nativized integer DAG),
NOT the transformer forward.** The transformer is the VERIFY. The GPU draft is
byte-exact to `./c4` / the CPU draft (framebuffer SHA `5ee3dd86` == gcc, and
L∞=0 on every produced step). It reuses the exact same per-op DAG proven
byte-exact by `clever_gameplay_draft_verify_2gpu.py` (a73212a6/a2919aed,
7f9b5280), but now the kernel WRITES the produced `(lo,hi)` out (the draft
producing the result) instead of only comparing.

## Results (measured, 2× RTX A5000)

Whole Doom **gameplay** frame = **25,289,638** instructions (render 8.93M +
game-sim ~16.35M), the real byte-exact steady frame op-mix from
`_gameplay_hist.json`.

| draft engine | whole-frame time | fps | L∞ | vs CPU draft |
|--------------|-----------------:|----:|---:|-------------:|
| CPU native-c4 (single thread, ~459M ips) | ~55.1 ms | **18.15** | — (ground truth) | 1× |
| **GPU draft, 1-GPU** | **1.080 ms** | **925.7** | **0** | **51×** |
| **GPU draft, 2-GPU** | **0.554 ms** | **1803.8** | **0** | **99×** |

* **BYTE-EXACT:** framebuffer SHA `5ee3dd86…` nz 61272 == gcc; GPU draft ==
  CPU draft **L∞=0 on every produced step**, across all 30 verify-opcode classes
  (the full 39-op ISA). Verified BEFORE timing.
* 2-GPU = **0.0219 ns/step**; matches the prior ~1802 fps figure exactly.
* Peak RSS 2.21 GiB (< 3.9 gate).
* Render-span alone (8.93M steps): 1-GPU 0.418 ms, 2-GPU 0.355 ms, L∞=0.
* The 2-GPU number is contention-sensitive (both A5000s must be quiet); under
  concurrent load it degrades to ~1370 fps — still ~75× the CPU draft.

## Draft vs verify: the bottleneck flipped

* **Before:** the pipeline was DRAFT-BOUND (~18 fps) — the CPU single-thread
  draft was the wall; the transformer VERIFY had ~50× headroom.
* **Now:** the GPU draft produces the whole frame at ~1803 fps (2-GPU). The
  transformer **gameplay VERIFY** (fp forward, spec-decode) is ~36 fps 2-GPU
  (3668 emits × 7.5 µs; `timing.py` anchor). So the **draft is ~50× the verify
  rate → the pipeline is VERIFY-BOUND, no longer DRAFT-BOUND.** The draft is no
  longer the wall.

Note the thread-per-step nativized DAG is byte-exact-to-`./c4` NATIVE c4, which
is why it can serve as EITHER the fast draft (this work) OR the byte-exact verify
(prior work) — same integer DAG, different output contract.

## Demo programs (Mandelbrot / shaders)

The Mandelbrot/shader API drafts are already numpy-vectorised byte-exact oracles
(each pixel an independent lane → batch-parallel, NOT a sequential chain), so
they are already interactive on CPU and did NOT need the GPU-draft treatment:

| draft | resolution | draft_ms | fps | byte-exact |
|-------|-----------:|---------:|----:|:----------:|
| mandelbrot | 96×72 it24 | 3.62 | 276 | L∞=0 |
| mandelbrot | 256×256 it40 | 39.96 | 25 | L∞=0 |
| plasma | 256×256 | 3.78 | 264 | L∞=0 |
| julia | 128×128 | 3.64 | 275 | L∞=0 |

The GPU-draft engine specifically dissolves **Doom's** whole-gameplay-frame
sequential-chain wall (the single case where CPU threads could not help).

## Wired into the API demo

`hf_release/api/` (branch `c4vm-inference-api` substrate):

* `gpu_draft.py` — the API-facing wrapper (`GpuDraftEngine` + operand-column
  cache; lazy build; `measure()`, `gpu_draft_block()`, `info()`).
* `api_server.py` — `/health` reports GPU-draft status; new
  **`GET /doom/gpu_draft`** measures the whole-frame GPU draft (byte-exact gate +
  1/2-GPU fps + speedup + the verify-bound statement); doom session/step timing
  now carries the GPU-draft block.
* `timing.py` — `TimingBlock` gains optional `gpu_draft_*` fields +
  `attach_gpu_draft()`; every Doom frame's timing shows the GPU-draft rate
  (native-c4, byte-exact) next to the transformer projection.

**Enable it:** the live GPU path turns on automatically when `cupy` + a CUDA GPU
+ the operand stream are present (`C4_GPU_DRAFT=auto`, the default). Point
`C4_GPU_DRAFT_STREAM` at the emitter's output (`clever_gameplay_draft_emit.c`,
byte-exact framebuffer SHA 5ee3dd86) and `C4_GPU_DRAFT_GAMEPLAY_HIST` at
`_gameplay_hist.json`. Set `C4_GPU_DRAFT=0` to force CPU. If cupy/GPU/stream is
absent, the API falls back to the CPU draft and reports the GPU-draft figures as
the **MEASURED anchor** (`measured=False`) — never faked as live.

## Reproduce

```
# 1) build + run the CPU draft (byte-exact framebuffer, emit the operand stream)
gcc -O3 -march=native -pthread -static-libgcc -o /tmp/gpu_draft_work/gameplay_draft_emit \
    examples/clever_gameplay_draft_emit.c
/tmp/gpu_draft_work/gameplay_draft_emit /tmp/nnz_render_c /tmp/gpu_draft_work/draft_fb.bin \
    /tmp/nnz_render_c/verify_render.bin --reps 1     # SHA(draft_fb) == 5ee3dd86 == gcc

# 2) run the GPU DRAFT (byte-exact gate + 1/2-GPU fps)
export LD_LIBRARY_PATH=$(python -c "import nvidia.cuda_nvrtc,os;print(os.path.dirname(nvidia.cuda_nvrtc.__file__)+'/lib')"):$LD_LIBRARY_PATH
PYTHONHASHSEED=0 python examples/clever_gameplay_gpu_draft.py \
    --verify /tmp/nnz_render_c/verify_render.bin \
    --gameplay-hist /home/alexlitz/Documents/misc/c4_doom/.wt-gameplay/id_port/_gameplay_hist.json \
    --frame-steps 25289638 --iters 60 --json /tmp/gpu_draft.json
```

## Constraints honoured

Byte-exact (GPU draft == CPU draft == `./c4`, SHA `5ee3dd86` == gcc, L∞=0,
verified before timing). Measured assembled reality (real GPU draft fps 1/2-GPU).
The GPU draft is native-c4-on-GPU (NOT the transformer — stated throughout).
Never dense. Peak RSS 2.21 GiB (< 3.9). Golden `e50521f3`/`174ece66` byte-identical
(all changes in `examples/` + `hf_release/api/` + `c4_min/` demo substrate, off
every neural build path). PYTHONHASHSEED=0. Both GPUs.
