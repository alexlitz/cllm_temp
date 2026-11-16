# Block-0 INT/NIBBLE KV storage — window gather BW cut, byte-exact (MEASURED)

**Date:** 2026-09-06. **Branch:** `selfemu-intkv-b0flash` (off `selfemu-block0flash-op48b`).
**Golden `e50521f3` / `174ece66` untouched** — every changed file is off the model build
path (`c4_min/block0_flash.py`, `c4_min/_agent_block0_intkv.py`, `c4_min/_probe_*`, and a
no-op arm hook in the `c4_min/bench_pf_kbatch.py` verify/bench driver). No stored weight
changes (int storage is a RUNTIME read-side compute path). `PYTHONHASHSEED=0`, RTX A5000
(24 GB), LEAN load (RSS 2.6 GB, peak VRAM 18.3 GB).

## TL;DR

The post-flash self-emu step is BW-bound on block-0's **window gather** — `x[:, rng]`
materialises a `[1, R, D]` fp32 slice (**117.5 MB @K=512 / 234.8 MB @K=1024**) that the
K/V/Q projections read.  The c4-VM residual is **INTEGER-valued** (register nibbles /
addresses), so that window can be stored in **uint8 (4×)** or **nibble (8×)** and lifted
to fp32 ONLY for the projection — **byte-exact** (integers are exact in fp32).

Measured (`_agent_block0_intkv`, K=1024, lean + block-0 flash + direct-CAM, eager):

| storage | step µs | block-0 µs | gather bytes | BW cut | emu-steps/sec | byte-exact |
|---|--:|--:|--:|--:|--:|:--:|
| fp32 (baseline) | **7.54** | 3.47 | 234.8 MB | 1× | 66.9 | (ref) |
| **uint8** | **7.34** (1.03×) | 3.29 (1.06×) | 58.7 MB | **4.0×** | 68.8 | **L∞=0** |
| **nibble** | **7.14** (1.06×) | 3.10 (1.12×) | 29.4 MB | **8.0×** | **70.6** | **L∞=0** |

(K=512: fp32 8.54 µs → nibble 8.04 µs, 1.06×; gather 117.5 MB → 14.7 MB, 8.0×.)

## Byte-exact (L∞ = 0) — verified BEFORE timing

The `_agent_block0_intkv --verify` gate runs the flash per-step decoded-AX trace vs the
dense-projection reference (== `drive_seq_bounded` == isa) over the 17-program op battery
+ a deep nested loop, at K=512/1024, for **each** storage mode.  All modes report
**ALL BYTE-EXACT (lean == dense == reference)**.  Direct ctx check
(`_probe_intkv_ctx`): the block-0 context L∞ is **0.0** (uint8 and nibble) vs the fp32
context.

Why lossless:
* The overlaid block-0 input stream is integer-valued in **[0, 240] ≤ 255** → uint8 exact.
* The block-0 K/V/Q projection reads only **24 unique input columns**, and those are
  integer-valued in **[0, 15]** → nibble (uint4) exact.  The (few) non-read columns that
  exceed 15 are NEVER read by the sparse projection, so their nibble clamp cannot reach
  the context (proven by the L∞=0 ctx check).
* uint8→fp32 (and nibble→fp32) reproduces the integer exactly, and the projection's fp32
  multiply is identical → the softmax1+ALiBi + decode are byte-for-byte identical.

## The load-bearing implementation detail (select-THEN-cast)

The naive "gather int → lift the whole `[R,D]` to fp32 → project" is **SLOWER** than the
fp32 gather (0.96× at K=512): it reads 29 MB uint8 but then WRITES a 117 MB fp32 slice —
MORE total traffic.  The BW win only materialises if the fp32 lift stays tiny:
`Block0FlashAttn._int_project` does the sparse `index_select` on the INT window and casts
ONLY the ~24 selected columns (`[R, 24]` fp32, 1.48 MB), never re-inflating the full D.

Stage breakdown (`_probe_block0_breakdown`, K=512):

```
gather fp32 x[:, rng]            0.706 us   (117.5 MB)
gather uint8 + full-D lift       1.032 us   (read 29.4 MB, WRITE 117.5 MB fp32)  <- SLOWER
gather uint8 + 24-col lift       0.551 us   (read 29.4 MB, write 1.48 MB fp32)   <- 1.28x
K/V projection (fp32 in)         1.023 us
whole context() fp32            2.537 us
```

## Honest binding factor (does the 8× BW cut reach per-step?)

**Partly.** The 8× gather-BW cut is real and byte-exact, but it moves the per-VM-step only
**~1.06×** (block-0 itself ~1.12×) — because the window gather is only ~0.7 µs of block-0's
~3.5 µs, and only ~half of that (~0.35 µs) is the fp32 slice write that int storage saves.
The rest of block-0 — the sparse K/V/Q projection's fp32 multiply-adds, the Triton flash
kernel, the `W_o` + FFN residual moves — is COMPUTE-bound, unchanged, and now dominant.

So the wall has moved OFF the window read onto the **block-0 projection + kernel + FFN
compute**.  The int-KV lever delivers the BW cut it promises (4×/8×, byte-exact) and a
small real per-step win; further block-0 gains need cutting the projection/kernel compute
(e.g. fusing the gather+select+cast+dot into one kernel), not more read-side BW.

## Files

- `c4_min/block0_flash.py` — `block0_intkv_mode()` (`C4_BLOCK0_INTKV=off|uint8|nibble`),
  `Block0FlashAttn.arm_intkv` (persistent uint8/nibble-packed KV store built once per
  stream), `_int_project` (select-then-cast projection from the int store),
  `arm_block0_intkv` (runner arm helper).
- `c4_min/_agent_block0_intkv.py` — verify (decode L∞=0 per mode) + per-step + BW measure.
- `c4_min/_probe_block0_bw.py` / `_probe_block0_cols.py` / `_probe_embed_range.py` /
  `_probe_intkv_ctx.py` / `_probe_block0_breakdown.py` — the BW / value-range / ctx-L∞ /
  stage-breakdown probes.
- `c4_min/bench_pf_kbatch.py` — a no-op `arm_block0_intkv` hook in `drive_kbatch` (arms the
  int store per stream so the full-step verify exercises the int read path).

## Repro

```
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
  python -m c4_min._agent_block0_intkv --Ks 512,1024 --n 60 --device cuda:0
```
