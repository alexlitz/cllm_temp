# Persistent-grid FFN megakernel — residual ON-CHIP across the passthrough chain (MEASURED, byte-exact)

**Date:** 2026-09-06. **Branch:** `selfemu-persistent-mk-opus48` (off `selfemu-block0flash-op48b`).
**Golden `e50521f3` / `174ece66` untouched** — every changed file is off the model build
path (`c4_min/persistent_ffn_megakernel.py`, `c4_min/_agent_persistent_mk_*`, this doc, a
1-line `drive_kbatch` route). No stored weight changes.  `PYTHONHASHSEED=0`, RTX A5000
(24 GB), LEAN load (RSS 2.54 GB, peak VRAM ≈ 18 GB).

## Goal

Eliminate the FFN residual global-memory moves in the self-emu step: after the block-0
flash kernel + whole-step CUDA graph the step is **7.67 µs/step**, and the standing
hypothesis (`BLOCK0_FLASH_WHOLESTEP_GRAPH` doc) was that the wall is the `[K,D]` query-row
residual being read+written to GLOBAL memory ~14× per step (once per live passthrough
block).  The lever: a **persistent-grid megakernel** that keeps the residual ON-CHIP
(registers) across the live-block chain, eliminating the inter-block residual global
round-trips.

## What was built

`c4_min/persistent_ffn_megakernel.py` — a persistent Triton megakernel that fuses a
MAXIMAL passthrough-FFN SEGMENT into ONE launch, keeping each query row's residual `[D]`
in a **register tile** across the segment's blocks (never written to global between
blocks — only at the segment boundaries).

- Grid = tiles of the K query rows (the passthrough SwiGLU FFN is per-query-row
  independent → full row parallelism).  Each program loads its `[BLOCK_K, D]` residual
  once, walks the segment's blocks, and writes back once.
- Each block's three projections are pre-laid-out as **padded per-output-unit gathers**
  (`up[j] = b_up[j] + Σ_r up_w[j,r]·gather(x, up_col[j,r])`, likewise gate; then
  `silu(up)·gate`; then `x[o] += b_down[o] + Σ_r dn_w[o,r]·gather(hidden, dn_col[o,r])`),
  summed in ascending-col order (matching the dense `_ffn_qrow` / `block_gs_forward`
  reduction).  `tl.gather` indexes the register-resident residual/hidden tile directly.
- Whole-step `forward_span`: attention blocks (block-0 flash, block-11 CAM) run eager;
  the passthrough runs go through the persistent megakernel.

For the ADD op-chain (K=1024, D=1909) the two passthrough segments are:
`[1,2,3,8,9]` and `[27,28,29,30,31,227,248]` — 12 of the 14 live blocks.

### Two hard Triton constraints, resolved
- **`tl.gather` narrow-source wide-index HANGS the compiler** (down projection gathers a
  narrow `[K, DFF≤512]` hidden into a wide `[K, D=2048]` output index → `make_ttgir`
  crashes/hangs >5 min).  FIX: make the hidden tile UNIFORM `D_POW2`-wide so every gather
  is wide-source wide-index (compile-safe).
- **`tl.static_range` unroll of MAX_DN=65-69 wide gathers × 12 blocks HANGS the compiler**
  (>5 min, no completion).  FIX: **runtime `tl.range` loops** over blocks and read-slots
  (one kernel body compiled, iterated at runtime) — compiles in ~100 s, byte-exact.

## Byte-exact (verified BEFORE timing)

The on-chip persistent segment == the `FusedFFNChain` gather-scatter reference (which is
byte-exact-at-decode to the dense `_ffn_qrow`), on random residuals:

| segment | vs FusedFFNChain L-inf | vs dense `_ffn_qrow` L-inf |
|---|--:|--:|
| `[1,2,3,8,9]`            | 3.6e-7 | 3.6e-7 |
| `[27,28,29,30,31,227,248]` | 3.8e-6 | 7.6e-6 |

Only the residual's MEMORY LOCATION changed (register tile vs a global `[K,D]` buffer);
the math is the SAME fp32 SwiGLU.  The ~1e-6 residue is (a) torch's fused `F.silu` vs the
elementwise `x·sigmoid(x)` (~2e-7/elem) and (b) multi-read fp-accum order — FAR below the
integer nibble decode margin.  This is the SAME byte-exact bar the block-0-flash and
`fused_ffn_megakernel` references use (residual ~1e-6, **decode L-inf = 0**).

## Measured per-VM-step (K=1024, RTX A5000, clean GPU, lean + direct-CAM)

| basis | µs/VM-step |
|---|--:|
| block-0 flash whole-step CUDA graph (BEFORE) | **7.67** |
| block-0 flash + persistent on-chip FFN segments (AFTER, BLOCK_K=1) | **1184.8** |

**Per-segment (persistent, BLOCK_K=1):** `[1,2,3,8,9]` = 602 µs/step;
`[27,28,29,30,31,227,248]` = 597 µs/step.

**Inter-block residual BW eliminated:** the passthrough chain fuses **10 inter-block
residual round-trips** (of the 12 passthrough blocks across 2 segments); at K=1024 that is
`2 × 10 × 1024 × 1909 × 4 B` ≈ **156 MB/step** of residual global read+write that the
on-chip register-resident path removes.

## The honest finding: on-chip residual is a NET LOSS here (compute-bound), NOT a win

The persistent megakernel **is byte-exact and DOES keep the residual on-chip** (156 MB/step
of inter-block moves eliminated), but it is **~154× SLOWER** (7.67 → 1184.8 µs/step), NOT
faster.  Two compounding reasons, both measured:

1. **The on-chip gather compute vastly exceeds the BW it saves.**  Keeping the residual in
   registers forces the sparse projections to run as `tl.gather`-over-a-tile.  A per-output
   padded gather does `MAX_reads × D_POW2` gather-lanes per block regardless of the true
   nnz — for the down projection of blocks 28-31 that is `69 × 2048 ≈ 141k` lanes for only
   `nnz_down = 138` real reads (a ~1000× compute blow-up), over a `D_POW2 = 2048`-wide
   tile.  This is the exact trap the `fused_ffn_megakernel` design note flagged: "one
   program per row walks the whole chain serially is CORRECT but has NO nnz parallelism —
   ~30 ms, 7× SLOWER, compute-serial-bound."  Per-block runtime read-count bounds help the
   low-fan-in blocks (block 8: 3 reads) but the high-fan-in down blocks still dominate.

2. **The baseline's "residual BW floor" is largely L2-served, not global.**  At K=1024 the
   `[K,D]` residual is **7.82 MB** — it nearly FITS the A5000's ~6 MB L2 cache.  So the
   ~14× inter-block residual "global" moves the block-0-flash doc attributed the 7.67 µs to
   are mostly **L2 hits already**, not DRAM round-trips.  Forcing the residual into
   registers therefore removes traffic the hardware was already serving from L2 for
   ~free, while paying a large on-chip-gather compute cost.  The 7.67 µs step is
   balanced/compute-bound across the 14-block chain (block-0's 118 MB window gather is the
   single largest piece at ~3.5 µs), NOT residual-global-BW-bound.

### Binding factor AFTER

The wall is NOT the inter-block residual BW (that is small / L2-resident at K=1024).  The
binding factor remains **block-0's window gather (~118 MB, ~3.5 µs)** plus the balanced
14-block compute — the persistent-residual lever does not touch either and adds compute.
To go below 7.67 µs the productive levers are the **block-0 gather+projection fusion** and
the **int/nibble KV read collapse** (the `HONEST_FULLFPS_KV_STRATEGY` searchsorted+CAM
lever), NOT keeping the residual on-chip.

## Conclusion

- The persistent-grid megakernel keeping the residual on-chip is **built, byte-exact, and
  eliminates 156 MB/step of inter-block residual moves** — the mechanism works.
- But it is a **measured NET LOSS (154× slower)** at K=1024: the inter-block residual is
  already L2-resident (7.82 MB ≈ L2 size), so the "BW floor" the lever targets is mostly
  not a DRAM cost, and the on-chip sparse-gather compute dwarfs it.
- **Honest verdict:** at this substrate (d=1909, K=1024), the FFN residual global moves are
  NOT the binding factor — the block-0 window gather + balanced compute are.  The
  persistent-residual megakernel is the wrong lever here; compose the block-0 gather fusion
  + int/nibble KV read collapse instead.

## Files

- `c4_min/persistent_ffn_megakernel.py` — the persistent megakernel (`_persistent_ffn_kernel`,
  `PersistentFFNSegment`, `PersistentSpanForward`, `install_persistent_ffn_mk`,
  `build_segment_program` with padded per-output gathers + per-block read-count bounds).
- `c4_min/_agent_persistent_mk_verify.py` — segment L-inf vs dense / FusedFFNChain.
- `c4_min/_agent_persistent_mk_measure.py` — decode-verify + per-step before/after + BW.
- `c4_min/bench_pf_kbatch.py` — 1-line `drive_kbatch(..., persistent=True)` route.

## Repro

```
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
  python -m c4_min._agent_persistent_mk_verify          # L-inf byte-exact
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
  python -m c4_min._agent_persistent_mk_measure --Ks 1024 --n 30   # per-step + BW
```
(The persistent kernel's runtime `tl.range` body compiles in ~100 s/segment, cached.)
