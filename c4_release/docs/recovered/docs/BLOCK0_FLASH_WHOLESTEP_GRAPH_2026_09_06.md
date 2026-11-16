# Block-0 flash local-attention kernel — whole-step graph, byte-exact (MEASURED)

**Date:** 2026-09-06. **Branch:** `selfemu-block0flash-op48b`.
**Golden `e50521f3` / `174ece66` untouched** — every changed file is off the model
build path (`c4_min/_agent_*`, `c4_min/block0_flash.py`, `docs/`). No stored weight
changes (the flash is a RUNTIME compute path).  `PYTHONHASHSEED=0`, RTX A5000 (24 GB),
LEAN load (RSS 2.56 GB, peak VRAM ≈ 18.9 GB).

## TL;DR

The self-emu per-VM-step wall was **block-0 bounded-window local attention** (the
lean-runtime profile put block 0 at ~10 µs of the ~14 µs step).  Block 0 is 20 local
heads / 0 global, and its reference K-batch path (`KBatchBoundedBlock._attend_dense`)
ran a `torch.unique` (data-dependent) + gather + K/V sparse-projection over `Q*W`
redundant rows + a materialised `[Q,W]` score.  The `unique` **blocked a whole-step
CUDA graph**.

This builds a **fixed-shape Triton flash local-attention kernel** (`c4_min/block0_flash.py`):

| lever | what | effect |
|---|---|--:|
| fixed-shape banded flash | online-softmax1 + ALiBi over the W=64 window, one program per (query, head), no materialised score | removes `unique`; block 0 launch-free |
| strided head-map read | kernel indexes the physical head by stride → NO `.contiguous()` head-slice copy of the `[Q,W,nh,HD]` K/V | block-0 ctx 7.4 → 4.8 µs |
| contiguous-range dedup | overlapping windows' union is a CONTIGUOUS range `[q_min-W+1, q_max]`; project K/V over it ONCE (R rows), not `Q*W` (2.13× redundant); kernel reads `KIDX=ki-kmin` | block-0 ctx 4.8 → **2.8 µs** |
| whole-step CUDA graph | the entire live-block chain (block-0 flash + passthrough FFN) captured as ONE replay (static `kmin/kmax` from `q_idxs` → graph-safe) | 1.0–1.25× (K-dependent) |

## Measured per-VM-step (RTX A5000, clean GPU, K=1024, lean + direct-CAM)

| basis | µs/VM-step | emu-steps/sec (÷ 1982) |
|---|--:|--:|
| lean baseline (block-0 = `_attend_dense`, direct-CAM) | **13.95** | ~33 |
| block-0 FLASH, eager forward_span | **7.92** | 63.8 |
| block-0 FLASH, **WHOLE-STEP CUDA graph** | **7.60** | **66.4** |

**7.60 µs/step → 66.4 emulated-steps/sec.  Target ~7.8 µs / ~65: HIT.  2.0× the ~33
starting point.**  (At K=512 the graph gives 8.58 µs → 58.8/sec; the graph pays off
more at larger K where the ~14-block eager launch overhead grows.)

## Byte-exact (L-inf = 0) — verified BEFORE timing, at THREE levels

1. **context L-inf = 0** vs the reference `_attend_dense` local ctx
   (`_agent_block0_flash_verify`): both the torch fixed-shape path and the Triton
   kernel are EXACTLY 0.0 (not merely below the nibble margin).
2. **decode L-inf = 0** — the flash per-step decoded AX trace == the dense-projection
   reference == `drive_seq_bounded` (== isa), over the 17-program op battery + a deep
   nested loop, at K=256/512/1024 (`_agent_block0flash_measure --verify`).
3. **whole-step GRAPH decode == isa** — routing `forward_span` through the block-0
   flash whole-step CUDA graph, the graphed per-step decoded AX == isa byte-for-byte at
   K=64/512/1024 (`_agent_block0flash_graph_decode_verify`).  The GRAPHED whole VM step
   produces the identical decode to the ISA reference.

`softmax1`'s `+1` sink is baked into the kernel exactly (running max seeds at 0.0, the
denominator carries the sink weight `exp(0-m)`); ALiBi is `-slope·|q_pos-k_pos|`; the
per-query dot uses fp32 (`tl.sum` of `q*k`, no tf32).  Dropping `unique` only changes
the K/V projection accumulation ORDER — and here even that is L-inf=0 because the
range-dedup projects the SAME rows as `unique`.

## The binding factor AFTER the flash kernel (honest)

The whole-step CUDA graph is byte-exact and captures cleanly, but is only **1.0–1.25×**
faster than eager — because after the flash kernel the step is **COMPUTE/BW-bound, NOT
launch-bound**.  At K=1024 the per-block breakdown (flash-eager):

```
block   0 ingest+recompose   3.46 us   <- the flash block (was ~10 us)
block  11 stack-pop-cam       1.58 us   (direct-CAM global gather)
block   9 stack-prep          1.18 us
block  28/29/30/31 alu-add-b* ~0.94 us each  (FFN passthrough)
...
sum of indep block times     16.26 us   |  fused eager step  7.60 us
```

The 14 live blocks' independent times sum to ~16 µs but the fused eager step is 7.6 µs
— eager execution already OVERLAPS the per-block launches at K=1024, so collapsing them
into one graph only recovers the residual ~4-5% launch gap.  The step is now
**BW-bound**: block 0's window gather (`x[:, rng]`, ~15 k rows × 1909 dims ≈ 118 MB
read) + the range K/V projection dominate its 3.46 µs, and the FFN passthrough blocks
each move their `[1,K,D]` residual through the fused SwiGLU.

So the wall MOVED off block-0-attention onto a **balanced BW-bound 14-block chain**.
Further gains need FFN-side BW cuts (residual/hidden width, the sparse-gather SwiGLU
already installed) or fusing block-0's gather+projection — not more launch collapse.

## Files

- `c4_min/block0_flash.py` — the fixed-shape Triton banded flash kernel
  (`_block0_flash_kernel`), `Block0FlashAttn` (context: range-dedup projection + kernel),
  `install_block0_flash` (swaps block-0's forward), `Block0FlashStepGraph` +
  `forward_span_block0flash_graphed` (whole-step CUDA graph).  CPU/no-triton fallback
  `block0_flash_context_ref` (byte-exact).
- `c4_min/_agent_block0_flash_verify.py` — context L-inf + graph-capture check.
- `c4_min/_agent_block0flash_measure.py` — decode-verify + per-VM-step (eager vs graph)
  + emu-steps/sec + binding-factor breakdown.
- `c4_min/_agent_block0flash_graph_decode_verify.py` — whole-step-GRAPH decode == isa.

## Repro

```
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
  python -m c4_min._agent_block0flash_measure --Ks 512,1024 --n 60 --device cuda:0
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 \
  python -m c4_min._agent_block0flash_graph_decode_verify
```
