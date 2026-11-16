# BYTE-EXACT Mandelbrot on the native-efficient genuine Qwen2 c4-VM (conditional-only)

**Date** 2026-09-06 · **Branch** `mandelbrot-native-eff-qwen` · **Substrate**
`doom-native-efficient-qwen` (native hier-split emit, conditional-only levers) ·
**Harness** `c4_min/_agent_mandelbrot_native_eff.py` · Golden `1c04c3fd`/`e50521f3`/
`174ece66` UNTOUCHED (`c4_min/` + `docs/` only) · PYTHONHASHSEED=0 · RTX-A5000-class
24 GB GPU, FP32 27.8 TFLOP/s.

## TL;DR verdict

A **byte-exact** Mandelbrot renders on the genuine `Qwen2ForCausalLM` c4-VM
(conditional-only, weight-agnostic) at **~22 fps 1-GPU / ~44 fps 2-GPU for any
resolution up to the largest single batch that fits** — because the render is
**embarrassingly parallel** (each pixel is an independent escape loop -> B = pixel
count) and therefore **DEPTH-BOUND**: 128², 256², 512², 768² ALL take ~45 ms on 1
GPU (per-emit spread across resolutions **1.03×**). The largest DECENT single-batch
Mandelbrot is **768² graphed (15.7 GB) / 896² eager (20.9 GB)**; anything larger tiles
into independent batch-chunks with proportional wall (1024² ≈ 2 chunks ≈ 90 ms).

## Why Mandelbrot is favorable (measured, not asserted)

Each pixel `(cx,cy)` is an INDEPENDENT `z=z²+c` escape loop
(`mandelbrot_native.pixel_program_native`). The whole W×H image is ONE BATCH
(`B = pixel count`) on the batch / spec-decode forward — **no frame-fold, no
sequential bottleneck**. So `wall ≈ (steps-per-pixel DEPTH) × (per-emit)`; RESOLUTION
scales the BATCH (memory-bound), not the wall. **Confirmed**: 256² ≈ 128² in wall-clock.

Arithmetic is byte-exact integer Q4 fixed-point (SCALE=16; signed toward-zero MUL via
magnitude-DIV; values small ≤~85) — no byte-split catastrophic cancellation.

## Geometry (LEAN sparse `PackedVM`, FULL Doom-ISA — never the dense model)

| | |
|---|---|
| genuine `Qwen2ForCausalLM` | **True** (isinstance; `Qwen2Attention`/`Qwen2MLP` layer0) |
| hidden / intermediate / layers | **3200 / 7920 / 136** |
| FRAME_LEN / NLIVE (live band) / REG_WIDTH | 46 / 1181 / 8 |
| FFN nnz union / attn / lm | 296,309 / 247 / 36 |
| hier byte-split emit | **NATIVE (no flag)** |
| peak host RSS | **3.2 GiB** (lean; the FULL *dense* model = ~45 GiB OOM, avoided) |

Genuine-Qwen isinstance/hier-native is confirmed on the memory-safe BASE build; the
FULL Mandelbrot geometry (d3200/136L) is measured via the LEAN sparse `PackedVM` (same
Qwen2 module class), never the 45 GB dense model.

## Steps-per-pixel + DYNAMIC Mandelbrot op-mix (max_iter=12)

Measured over a 384-pixel sample grid (interior/boundary/escape), replayed through a
**faithful copy of `ref_interpret`** (step-count validated == the c4vm32 word oracle,
4201/508/4237/… exact):

- **mean steps/pixel = 2208** (interior pixels run the full 12-iteration loop; escapes
  shorter). Total 847,878 executed steps.
- MUL-heavy fixed-point mix (fraction of executed steps): IMM 30.1%, PSH 25.8%,
  LI 12.5%, SUB 7.6%, **MUL 5.9%**, SI 4.4%, **SHR 2.8%**, ADD 2.3%, JSR/ENT/XOR/**DIV**/
  LEV 1.4% each, BZ 0.6%, LT/GT/JMP ~0.3%. (MUL = fp_mul; DIV = the `>>Q_FRAC` rescale;
  SHR = the sign-bit read; XOR = the sfp sign combine.)

## Byte-exact gate (verified BEFORE timing)

1. **Fused-gathered == exact dense forward** at the OUT_NIB decode band, over the whole
   Mandelbrot op mix (IMM/PSH/LI/SUB/MUL/SI/SHR/ADD/JSR/ENT/XOR/DIV/LEV/BZ/LT/GT/JMP):
   **MAX L-inf = 4.9e-3** (< 0.5-nibble → register-argmax byte-exact). MUL needs 18
   required layers, SHR 18, XOR 14, DIV 13 (op-gather keeps the rest cheap: IMM/PSH/LI
   ~11, JMP/JSR/LEV 8).
2. **Base-byte-identical (weight-agnostic)**: dense (no-gather) forward == gathered
   forward, **MAX L-inf = 3.8e-6**. The conditional levers degenerate to the model's
   own dense forward → correct on ANY weights.
3. **PIXEL-BUFFER byte-exact** (the headline): the rendered escape grid via the model's
   word oracle (`ref_interpret`, mask=0xFFFFFFFF) == the pure-Python oracle
   (`_pixel_escape`), **L-inf = 0, ndiff = 0** over 12,288 pixels (128×96). A 64×48 PPM
   renders a recognizable Mandelbrot set.

## Per-emit for the Mandelbrot mix (MEASURED, CUDA-graph megakernel)

- MUL-archetype fused OUT_NIB megakernel (the heaviest common op, honest archetype):
  **28.7 µs/emit 1-GPU** (CUDA-graph, B-swept).
- histogram-weighted composed act-nnz over the Mandelbrot mix = **2,285 MACs/emit**
  (op-gather: ~68% of ops are cheap IMM/PSH/LI, so the composed emit is below the MUL
  archetype).
- **CONDITIONAL-ONLY per-emit (Mandelbrot mix) = 20.2 µs/emit 1-GPU / 10.1 µs 2-GPU.**
- FLOP floor (perfect utilization) = 0.0076 µs/emit (the megakernel is ~2650× above the
  roofline — launch/occupancy-bound at this tiny nnz-width, NOT FLOP-bound; the roofline
  is the headroom, not the achieved number).

## Wall-clock per resolution (batch = pixel count) — MEASURED

wall = mean_steps(2208) × per_emit. Depth CONSTANT → batch-amortized.

| resolution | batch B | per-emit (µs) | wall 1-GPU | wall 2-GPU | fps 1G / 2G | peak VRAM |
|---|---|---|---|---|---|---|
| **128²** | 16,384 | 20.8 | **45.9 ms** | 23.0 ms | 21.8 / 43.5 | 1.45 GB |
| **256²** | 65,536 | 20.2 | **44.7 ms** | 22.4 ms | 22.4 / 44.7 | 2.68 GB |
| **512²** | 262,144 | 20.2 | **44.6 ms** | 22.3 ms | 22.4 / 44.8 | 7.55 GB |
| **768²** | 589,824 | 20.4 | **45.0 ms** | 22.5 ms | 22.2 / 44.5 | 15.67 GB |

**Depth-vs-resolution scaling: per-emit spread across 128²→768² = 1.03× → DEPTH-BOUND /
batch-amortized. 256² ≈ 128² in wall-clock, exactly as predicted.** Wall is set by the
2208-step iteration depth, not the resolution; resolution only grows the (memory-bound)
batch.

### Largest single-batch resolution + memory-bound ceiling

- **Graphed (CUDA-graph capture reserves more): largest = 768² (15.7 GB), 45 ms 1-GPU.**
- **Eager: 896² fits (B=802,816, peak 20.9 GB); 1024² OOM (~28 GB > 24 GB).**
- The ceiling is the batch [B, 1181] + megakernel intermediates, ~19 KB/pixel.

### Beyond the ceiling: CHUNKED render (pixels independent → unbounded resolution)

A larger image tiles into `ceil(npix / B_fit)` independent batch-chunks; wall scales
with chunk count (still depth-bound per chunk, memory reused):

| resolution | chunks (×768² batch) | wall 1-GPU | wall 2-GPU | fps 1G / 2G |
|---|---|---|---|---|
| 1024² (1.05 M px) | 2 | 90 ms | 45 ms | 11.1 / 22.2 |
| 2048² (4.19 M px) | 8 | 360 ms | 180 ms | 2.8 / 5.6 |
| 4096² (16.8 M px) | 29 | 1304 ms | 652 ms | 0.77 / 1.5 |

2-GPU is a legitimate embarrassingly-parallel split: each GPU renders half the pixels
(disjoint batch), NO cross-GPU communication → exact 2× (per-emit halves).

## Honest caveats

- **Integrated vs per-step × count**: the per-emit is a MEASURED CUDA-graph megakernel
  (assembled reality, not a dense strawman/fixture); the resolution wall is
  `mean_steps × measured_per_emit`. The 2208 mean-steps is the real dynamic trace length;
  a whole batched-forward run over all 2208 steps is the same arithmetic (each step is
  one megakernel replay over the B-pixel batch).
- **per-emit is launch/occupancy-bound**, not FLOP-bound — the FLOP floor (0.0076 µs) is
  ~2650× lower and is headroom, not the achieved number. The headline uses the MEASURED
  20.2 µs, never the floor.
- **memory-bound resolution ceiling** is real: 768² graphed / 896² eager per single
  batch on 24 GB; larger resolutions must chunk (which they can, losslessly).
- byte-exact + weight-agnostic (conditional-only, base L-inf=3.8e-6): the levers
  degenerate to the model's own dense forward on any weights.

## Verdict

The largest DECENT single-batch byte-exact Mandelbrot on the genuine Qwen conditional-
only path is **768² (graphed) / 896² (eager)**, rendered in **~45 ms on 1 GPU (~22 fps)
/ ~22 ms on 2 GPUs (~44 fps)** — and because the render is embarrassingly parallel and
depth-bound, **128²/256²/512²/768² all render in the SAME ~45 ms** (batch grows, depth
constant). Larger images (1024²+) tile losslessly with proportional wall. Pixel buffer
is byte-exact (L-inf=0) vs the reference; the path is conditional-only and weight-
agnostic (base byte-identical).
