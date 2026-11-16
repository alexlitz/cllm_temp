# CLEVER_DIRECTCAM_REALTIME — does narrow + shallow + O(1) direct-CAM attention + batch clear 30 fps?

**The decisive test.** Three prior agents established that the clever c4 VM's
big FLOP/traffic reduction converts to realtime only if the *residual* HBM term
is removed. This doc closes the last blind spot: the **VM-memory attention** at a
realistic KV length `S`, in **O(S)** (softmax scan over the whole heap) vs **O(1)
direct-CAM** (address-decode gather of one entry), measured on the narrow+shallow
shape, batched to saturation, fp32 and bf16, on an RTX A5000.

Measured with `examples/clever_directcam_realtime.py`. Golden `174ece66`
untouched (no build-path file). Byte-exactness spot-checked (difference-min limb
extraction + direct-CAM hit/miss/mixed battery), all PASS.

- `python examples/clever_directcam_realtime.py --verify` — depth/size/HBM-decomp/byte-exact
- `python examples/clever_directcam_realtime.py --bench` — the O(S)-vs-O(1) fps sweep (GPU)

---

## The thesis under test

| prior fact (not re-derived) | source | number |
|---|---|---|
| WIDE vanilla VM is HBM-**bandwidth**-bound; that traffic is the dim-1416 / 210K-weight FFN dead-block chain, NOT attention | agent a003b090 | 371 KB/step → 0.98 render fps 1-GPU (30 fps would need 4.6 TB/s = 6× the A5000's 768 GB/s) |
| NARROW clever VM (d_model=32) sheds the FFN weight traffic; wall = DEPTH | agent aff7f754 | ~10 fps, 42-51 sequential layers |
| SHALLOW (larger radix) cuts digit-layers | agent ad9ca5fc | radix 256 → ~half the layers |
| doom MEMORY KV is LARGE, read via attention each step | memory note | tens-of-K up to ~262K persistent-heap entries |

The claim: after narrowing sheds the FFN weight-traffic, the **KV/attention scan
is the residual HBM term**, and an **O(1) direct-CAM removes it** → realtime.

The prior narrow/shallow scripts model the step with `T=1` (no memory history at
all — only FFN/projection weight traffic). This script adds the memory read at a
realistic per-lane heap length `S ∈ {4K, 32K, 262K}` and measures both variants.

---

## The shape (narrow + shallow)

| radix | ADD-step depth | d_model | ffn_inter | candidate band | binding precision (DIV r²) |
|---|---|---|---|---|---|
| 256  | 25 | 64 | 256  | 256  | fp32 (r²=65536) |
| 4096 | 15 | 64 | 4096 | 4096 | fp32 (r²=16.7M, at the boundary) |

radix 16 anchor = the narrow-VM's 42-51 layers; larger radix = fewer digit-layers
(shallower) but a **wider difference-min candidate LUT** in the FFN intermediate
(the depth↔width tradeoff — radix 4096's inter=4096 is the cost).

---

## HBM-traffic decomposition (analytic byte count, per-lane-step)

Per-lane = per-step / batch. Weights are shared across the batch, so per-lane
weight traffic collapses. The doom heap is **per-lane** (each batched lane = an
independent game with its OWN heap), so the O(S) scan is `2·S·hd·bytes` **per
lane** (not amortized); O(1) gathers one `hd`-row per lane (constant in S).

**radix 256, d_model 64, bf16** (the sweet spot):

| term | per-lane-step | vs wide 371 KB/step |
|---|---|---|
| FFN+proj **weights** | **0.012 KB** | **30,392× less** ← narrowing collapsed the FFN traffic |
| O(S) KV, S=4096   | 1.00 MB | 100% of the step (KV dwarfs weights) |
| O(S) KV, S=32768  | 8.00 MB | 100% |
| O(S) KV, S=262144 | 64.00 MB | 100% ← the KV scan IS the residual wall |
| **O(1)** KV, any S | **0.125 KB** | **removes 8,192×–524,288× of the KV HBM** |

This numerically confirms all three sub-claims: (i) narrowing collapsed the FFN
traffic (371 KB → 0.012 KB/lane, 30,392×); (ii) with O(S) the per-lane KV scan
dominates (100% of the per-lane step in the narrow regime — attention IS the
residual); (iii) O(1) direct-CAM removes it (down to a single `hd`-row).

---

## MEASURED fps — O(S) vs O(1), narrow+shallow, batched to saturation (RTX A5000)

`render` fps on the 358,058-step render-reduced frame. Best of eager /
CUDA-graph at each point. **Measured**, not projected.

### radix 256 (depth 25, inter 256)

| dtype | S | O(S) render fps | O(1) render fps | O(1)/O(S) | ms/step (O(1)) | batch |
|---|---|---|---|---|---|---|
| fp32 | 4096   | 0.706 | 3.939 | 5.6× | 185.9 | 262144 |
| fp32 | 32768  | **OOM** | 3.846 | — | 190.3 | 262144 |
| fp32 | 262144 | **OOM** | 3.654 | — | 200.4 | 262144 |
| bf16 | 4096   | 1.277 | 6.890 | 5.4× | 106.3 | 262144 |
| bf16 | 32768  | **OOM** | 6.906 | — | 106.0 | 262144 |
| bf16 | 262144 | **OOM** | **6.953** | — | 105.3 | 262144 |

### radix 4096 (depth 15, inter 4096)

| dtype | S | O(S) render fps | O(1) render fps | O(1)/O(S) | ms/step (O(1)) | batch |
|---|---|---|---|---|---|---|
| fp32 | 4096   | 0.370 | 0.674 | 1.8× | 67.9  | 16384 |
| fp32 | 262144 | **OOM** | 0.671 | — | 272.8 | 65536 |
| bf16 | 4096   | 0.816 | 1.660 | 2.0× | 441.1 | 262144 |
| bf16 | 262144 | **OOM** | 1.653 | — | 443.0 | 262144 |

**Two headline facts:**

1. **O(S) can't even run at doom S.** For `S ≥ 32K` the per-lane heap
   (`2·S·hd·bytes` × batch) OOMs the 24 GB card at every usable batch — O(S)
   softmax scanning a batched doom heap is not just slow, it is **infeasible to
   allocate**. At the one S where both run (S=4096), O(1) beats O(S) by 5.4-5.6×
   (radix 256). O(1) is **S-independent** (6.89→6.95 fps across S=4K→262K),
   proving the KV term is gone.

2. **The wall MOVED from KV-HBM to sequential-depth compute.** O(1) removes the
   KV term but tops out at **6.95 fps** — 105 ms/step for 25 sequential layers at
   batch 262144. radix 4096 is *slower* (1.66 fps) despite being shallower,
   because its inter=4096 candidate-LUT FFN compute outweighs the 15-vs-25 layer
   saving. Narrow+shallow+O(1) is now **compute-bound on the layer stack**, not
   bandwidth-bound.

---

## 30-fps verdict

**NO — narrow + shallow + O(1) direct-CAM + batch does NOT clear 30 fps.**

- Best O(1): **6.95 render fps** (bf16, radix 256, S=262144), 1-GPU → **4.3× short** of 30.
- 2-GPU linear scale-out: **13.9 fps** → still **2.2× short**.
- It would take ~5 GPUs (1-GPU-equivalent) to reach 30 fps at this shape.

### Per-lever contribution from the wide-vanilla 0.98 fps 1-GPU baseline

| lever | effect | fps after |
|---|---|---|
| baseline (wide vanilla, HBM-bound 371 KB/step) | — | 0.98 |
| **+ narrow width** | FFN weight traffic 30,392× less/lane (371 KB → 0.012 KB) — removes the wide-vanilla HBM wall | (unblocks the below) |
| **+ shallow depth** | radix 256 → 25 layers (from 42-51); radix 4096 → 15 but wider FFN *loses* the net | folded into fps |
| **+ O(1) direct-CAM** | removes the KV HBM term entirely (S-independent); vs O(S) which is 5.4× slower at S=4K and **OOM** at doom S | — |
| **+ batch to saturation** | occupancy: batch 262144 | **6.95 (7.1× over baseline)** |

The four levers together buy **7.1×** (0.98 → 6.95 fps). Narrow removed the
FFN-HBM wall; O(1) removed the KV-HBM wall (and made the doom-S heap *feasible* at
all); batch filled the card. **But the residual wall is now the sequential-depth
compute of the 15-25 layer clever stack at saturating batch** — a
compute (not bandwidth) limit that neither narrowing nor O(1) attention touches.

### The residual wall + distance

- Wall: **~105 ms/step** = 25 sequential transformer layers (d_model 64, inter
  256) at batch 262144, bf16, CUDA-graphed. This is genuine matmul FLOP across a
  strictly-sequential stack — batching fills the card width-wise but cannot
  shorten the layer chain.
- Distance to 30 fps: **4.3× (1-GPU)**, **2.2× (2-GPU)**.
- The only remaining lever is **depth itself** (fewer, weight-tied, or fused
  layers), or a coarser render macro on the frame (the separate byte-exact Doom
  track already does this: `DRAWPATCH` folds 6.6M→4796 steps = 1381× and hits
  60-77 fps, a fundamentally different — semantic, not per-step-perf — reduction).

---

## Byte-exactness

Spot-checked at 4,000 random ops (fp64/fp32) — all PASS:

| check | result |
|---|---|
| difference-min ADD limb extraction | PASS |
| difference-min SUB limb extraction | PASS |
| difference-min DIV long-division limb extraction | PASS |
| direct-CAM address-decode read — HIT (shuffled stored addrs) | PASS |
| direct-CAM read — MISS (never-stored addrs gather 0) | PASS |
| direct-CAM read — MIXED hit/miss battery (interleaved) | PASS |

The O(1) direct-CAM read is exact on both hit and miss: an exact-address query
returns its stored word; a never-stored address returns 0 (the CAM miss
semantics). The difference-min digit extraction is exact for any radix whose
op-accumulator stays under the datapath's exact-integer ceiling (radix 256/4096
DIV r² fits fp32).

---

## Bottom line

The thesis is **half-confirmed and half-refuted, honestly:**

- **Confirmed:** after narrowing sheds the FFN weight-traffic (30,392×), the
  O(S) KV scan IS the residual HBM term (100% of the per-lane step) — and at
  realistic doom S it is not merely slow but *infeasible to allocate batched*.
  O(1) direct-CAM removes it entirely (S-independent, 5.4× faster where O(S)
  runs, and the only feasible option at S ≥ 32K).
- **Refuted (for the 30-fps target):** removing the KV wall does NOT reach 30
  fps. The wall moves to the **sequential-depth compute** of the clever layer
  stack. Best measured: **6.95 fps 1-GPU / 13.9 fps 2-GPU (bf16, radix 256)** —
  a 7.1× lift over the 0.98 fps wide-vanilla baseline, but 4.3×/2.2× short of 30.

Golden: `174ece66edff1bb5ab8e9213e484bb1b9560f44ab6c23077a366491543d05637`
(unchanged — this is a measurement script + doc, off the build path).
