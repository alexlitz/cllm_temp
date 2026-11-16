# Generic runtime v3 — render kernels IN the real `verify_blocks` forward

This closes v2's honest render-kernel GAP: the depth-fused register-band kernel is now
PORTED onto the REAL `SparseTransformer` weights inside `pf_speculative.verify_blocks`,
and the standalone-fixture ~40fps / ~150M-steps/s claim is MEASURED against the real
in-runtime path. Golden `174ece66` untouched (all levers DEFAULT OFF, off the build path).

## Bottom line

The render kernels **DO port into `verify_blocks` byte-exact**, but the standalone
`~40fps / ~150M-steps/s` number **does NOT survive as a whole-step in-runtime figure**.
The honest integration overhead is **named and measured**: the fixture's block-0 ingest is
a `~1.6 ns` synthetic broadcast-MAC, while the REAL model's live-CAM read is a full
`softmax1` attention over the KV cache at `~2-4 us/block` (3 blocks = `~9.5 us/step`).
The dead-FFN megablock lever (v2 full-D and v3 compact-band) is already near its floor
(`~0.42 us/step`); the WHOLE per-step is **live-CAM-bound**, not megablock-bound.

## What was ported (the two render kernels)

1. **Depth-fused register-band** → `MegaBlockChainCompact` (`c4_min/fused_megablock.py`,
   `C4_MEGABLOCK_COMPACT_BAND`). Runs the dead-FFN mega-chain over the **compact
   touched-dim residual band** (the union of every dim any dead block reads or writes)
   instead of the full `[D=1440, K]` residual. On the real DIV-free region the band is
   **≤441/segment vs 1440 (3.27× narrower)**, so the whole chain's residual stays
   L2/register-resident across depth — the exact lever the standalone `MegaOpChain`
   compact band had that v2's full-D `MegaBlockChain` did not. Byte-exact by a pure dim
   RENAME (un-touched dims are read/written by no block → carried outside the band,
   re-attached at the boundary): **measured L∞ = 0.00e+00** vs the full-D chain.

2. **Rows-per-warp compact broadcast-MAC** — already the shape of the v2 fused kernels
   (`_fused_upgate_silu_kernel` / `_down_delta_inplace_kernel` in `fused_sparse_ffn.py`):
   hand-rolled scalar MACs over CSR nonzeros, NO `tl.dot` zero-padding. The compact band
   makes the residual reads coalesced over `Db` rather than `D`. The fixture's rows-per-
   warp lever *also* targets the block-0 ingest + v→o linear pre-collapse, which in the
   REAL path are the **live-CAM blocks** — those are genuine `torch.matmul` softmax1
   attention (an O(S²) score), not padded linear contractions, so the rows-per-warp lever
   does not apply to them.

## Measured in-runtime (REAL weights, A5000, `_agent_compactband_timing.py`)

Dead-FFN chain ISOLATED (the fused-megablock lever), K=8192:

| variant                 | us/step | steps/s | L∞ vs full |
|-------------------------|---------|---------|------------|
| v2 full-D MegaBlockChain| 0.454   | ~2.2M   | —          |
| v3 compact-band         | **0.428** | **~2.37M** | **0.00e+00** |

WHOLE DIV-free region (dead-FFN + 3 live-CAM blocks — the real per-step), K=8192:

| variant | us/step | steps/s | L∞ |
|---------|---------|---------|-----|
| full-D  | 9.74    | ~103K   | —   |
| compact | 10.06   | ~99K    | 1e-3 (fp32 live-CAM reorder, < nibble) |

Live-CAM cost in isolation (K=8192): block2 2.78 + block7 2.79 + block11 3.98 =
**9.55 us/step = ~98% of the whole step**. This is the wall.

## The honest gap named

| number                                  | source                        | value            |
|-----------------------------------------|-------------------------------|------------------|
| standalone fixture, rows-per-warp       | `_agent_persistent_occupancy_base` | 4.31 ns/step → **52 fps @2-GPU** |
| v3 dead-FFN chain, in-runtime           | `_agent_compactband_timing`   | 0.42 us/step → 2.37M steps/s |
| v3 WHOLE region, in-runtime             | `_agent_compactband_timing`   | ~9.7 us/step → **~100K steps/s** |

The fixture's `4.31 ns/step` assumes the block-0 ingest is a `~1.6 ns` per-row broadcast-
MAC over a compact `ConnectedBlock0` structure. The real model's block-0/live-CAM ingest
is a `softmax1` + ALiBi attention over the KV cache (`install_live_head_attention`),
`~2-4 us/block`. That is the `~2000×` gap between the fixture and the real whole-step. The
dead-FFN megablock — the piece that DOES port — is only `~0.42 us` of the `~9.7 us` step.

**The lever that would close it** (not in scope here, future): the standalone stack's 5th
lever, sorted-KV (address-SORTED store + `searchsorted` O(log S) + integer-CAM gather),
which collapses the live memory read `1796 ns → ~2 ns`. It is NOT wired into
`pf_speculative`'s live heads; the runtime's `direct_cam` path is the O(1) gather analog
but replaces the live blocks per-program from a resolved draft table (needs a real program
draft, not a synthetic fixture), so it was not isolated in this measurement.

## Byte-exact gate (the constraint)

- Cross-program harness (`test_c4_transformer_runtime`, K=16): **6 PASS, 1 GAP (doom), 0
  FAIL** with render kernels + compact-band ON — identical to v2, peak RSS 3.35 GB (lean).
- In-runtime verify (`_agent_v3_inruntime_fps`): selfemu + quine both **BYTE-EXACT** render
  OFF and ON (selfemu 48→72 steps/s; these tiny K=16 programs are dispatch-bound).
- Compact-band vs full-D (`test_compact_band_megablock`, real weights): **L∞ = 0.0**.
- Golden `fingerprint(code_size=32)` = `174ece66edff1bb5` — **UNCHANGED**.

## Memory / rate safety

Lean sparse-streaming load only (`build_compact_sparse_streaming`); peak RSS ≤ 3.4 GB,
resident VRAM 0.03 GB — never the 108 GB dense OOM. The `C4_FLASH_ATTN` Triton "Invalid
device id" quirk on this 2-GPU box is worked around by pinning `CUDA_VISIBLE_DEVICES=0`
for the Triton megablock kernels (the current-device context the JIT targets); bounded-KV
/ banded attention bound VRAM without flash.
