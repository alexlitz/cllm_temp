# Two-tier attention for the clever c4 VM: does it close the residual to 30 fps?

**Date:** 2026-08-08 · **Scope:** attention-traffic model + GPU ms/step + fps projection
for a TWO-TIER per-step memory-read scheme (register-local window + O(log N) structured
memory + freeing), vs O(N) scan and O(1) direct-CAM, on the render-reduced Doom frame
(358,058 steps). **Touches no build files** — c4 golden `174ece66` is unchanged (verified
before + after). Code: [`examples/clever_twotier_attn.py`](../examples/clever_twotier_attn.py).
Builds on the narrow+shallow clever VM ([`examples/clever_optimized_realtime.py`](../examples/clever_optimized_realtime.py)
`NarrowShapeLayer` + [`examples/clever_realtime_cells.py`](../examples/clever_realtime_cells.py)
`MemoryCAMCell`) and the ~10-12 fps residual from
[`docs/CLEVER_SHALLOW_RADIX.md`](CLEVER_SHALLOW_RADIX.md).

---

## TL;DR verdict

**The two-tier scheme fixes the RIGHT wall (the O(N) memory scan) but is NOT SUFFICIENT
alone to clear 30 fps on the whole step — because once the memory scan is removed, the
residual is dominated by the shallow-transformer STACK, not the memory read.**

- **In isolation**, the per-step memory read under two-tier is ~500-846 fps (bf16) — it
  turns the O(N) scan's catastrophic **0.5 fps at N=262K** into a non-issue. This is a
  **~1000x** lift on the memory-read term and is *necessary*.
- **Composed into the whole clever step** (a 15-layer narrow transformer stack + the
  memory read), two-tier gives **~15.6 fps bf16 / ~8.1 fps fp32** — the SAME as O(1)
  direct-CAM (~15.9 / ~8.3), and both **below 30 fps**. The remaining wall is the
  per-layer FFN+attention stack cost, exactly the "not depth, not batch, the per-layer
  full-transformer cost" residual noted in the task context.
- **Freeing is the load-bearing lever for the SCAN baseline** (676x, 262K→512 N_live) but
  is nearly irrelevant once you have structure: two-tier and direct-CAM are O(log N)/O(1),
  so shrinking N barely moves them.
- **Two-tier does NOT beat O(1) direct-CAM.** It ties it in the composed step (both ~16
  fps) and is slightly *slower* than direct-CAM in isolation (log-N hops are sequential
  vs CAM's single gather). Direct-CAM is the better memory-read primitive; two-tier's
  value is that it degrades gracefully and needs no perfect address decode.

| composed whole-step (15L + read), render fps | 262K | 32K | 4K | 512 | ≥30? |
|---|---:|---:|---:|---:|:--:|
| O(N) scan, bf16 | 0.5 | 3.8 | 10.5 | 15.3 | ❌ |
| O(1) direct-CAM, bf16 | 16.0 | 15.9 | 15.9 | 15.9 | ❌ |
| **TWO-TIER, bf16** | **15.6** | **15.6** | **15.7** | **15.6** | ❌ |
| O(N) scan, fp32 | 0.2 | 1.4 | 5.3 | 7.8 | ❌ |
| O(1) direct-CAM, fp32 | 8.3 | 8.3 | 8.2 | 8.2 | ❌ |
| **TWO-TIER, fp32** | **8.1** | **8.1** | **8.1** | **8.1** | ❌ |

All ms/step MEASURED on an **idle RTX A5000 (device 0)**, batched to saturation. fps is
the measured per-step lane throughput ÷ 358,058 steps — a **projection** to the frame,
labelled as such. The two-GPU column is the 1-GPU number ×2 (embarrassingly parallel over
independent verify-lanes; not separately measured — a **projection**).

---

## 1. The per-step HBM traffic model (the honest cost proxy)

At a saturating batch the per-step memory read is **bandwidth-bound**
(docs/CLEVER_DOOM_REALTIME.md §2: the clever cell tops out at 0.38% of fp32 peak → DRAM /
occupancy bound). So the **per-step HBM traffic (KB/step)** is the honest cost proxy. The
KV cache is one shared heap over the batch of concurrent verify-lanes, so the dominant
per-step term is the KV rows the step *reads*, once per step.

A stored heap row carries an address key + a value. The O(N) scan needs the full 8-nibble
one-hot match key resident (128 features) + the value lane; a compact CAM / tree node
decodes the address arithmetically and needs only a packed (addr, value) ≈ 2 elems/row.

**Per-step traffic (bf16, elem = 2 B):**

| N_live | O(N) scan | O(1) direct-CAM | two-tier (reg + log-N, hops) | scan/2-tier |
|---:|---:|---:|---:|---:|
| 262,144 | **66,048 KB** (64 MB) | 0.254 KB | **0.438 KB** (0.125 + 0.312, 5) | 150,967× |
| 32,768 | 8,256 KB | 0.254 KB | 0.375 KB (0.125 + 0.250, 4) | 22,016× |
| 4,096 | 1,032 KB | 0.254 KB | 0.312 KB (0.125 + 0.188, 3) | 3,302× |
| 512 | 129 KB | 0.254 KB | 0.312 KB (0.125 + 0.188, 3) | 413× |

(fp32 doubles every number; ratios identical.) The story is stark: the O(N) scan moves
**64 MB every step** at the full 262K heap — that is the massive per-step HBM cost the task
flags. O(1) direct-CAM is a flat **0.25 KB** regardless of N. The two-tier scheme is
**0.44 KB** at 262K (nearly as tiny as CAM), of which the register-local window is 0.125 KB
and the 5-hop O(log N) descent is 0.31 KB. Freeing shrinks scan **512×** (262K→512) but
barely touches CAM/two-tier (they are already N-independent / log-N).

## 2. Measured ms/step + fps — the per-step memory read in isolation

Real torch modules (`ScanAttention`, `DirectCAMAttention`, `TwoTierAttention` on the
narrow d_model=32 residual), batched to saturation, idle A5000:

| bf16, isolated read | 262K | 32K | 4K | 512 |
|---|---:|---:|---:|---:|
| O(N) scan (fps) | 0.6 | 5.4 | 36.0 | 382.4 |
| O(1) direct-CAM (fps) | 2596.6 | 2214.4 | 2504.7 | 2532.7 |
| **two-tier (fps)** | **504.9** | **666.5** | **726.4** | **724.2** |

The isolated memory read confirms the traffic model: the scan is DRAM-bound and collapses
to sub-1 fps at the full heap; direct-CAM and two-tier are ~500-2600 fps. **Direct-CAM is
~3-5× faster than two-tier in isolation** — its single indexed gather beats two-tier's
sequential log-N hops + windowed softmax. Freeing lifts the *scan* ~640× (262K→512) but is
nearly flat for the structured schemes.

## 3. The composed whole-step — where 30 fps actually lives

The memory read is ONE term inside a full clever VM step (framing + execute FFN + the
read). `ComposedStep` puts each memory scheme after a shallow **15-layer narrow clever
transformer stack** (`NarrowShapeLayer`: real ALiBi+softmax attn + SwiGLU FFN — the
per-layer full-transformer cost that IS the residual). This is the number the 30-fps
verdict rests on (see the TL;DR table).

Composed, **both** two-tier **and** direct-CAM cap at ~15.9 fps (bf16) / ~8.3 fps (fp32),
independent of N_live. The O(N) scan drags the whole step down to 0.5 fps at 262K but
recovers to ~15 fps only once N is freed to 512 (i.e. freeing alone rescues the scan up to
the stack's ceiling, but no further). **The stack, not the memory read, is the residual
wall once the scan is fixed.**

## 4. Per-component attribution (closing the ~2.5× residual from ~12 fps)

| lever | what it does | measured effect |
|---|---|---|
| **Freeing (eviction)** | N 262K → N_live | on O(N) scan: **676× (bf16)**, 0.6 → 382 fps. On CAM/two-tier: ~1.0× (they are N-independent). |
| **O(N) → O(log N) + register-local** (structure) | replace scan with tree + window | at 262K: **~893× (bf16)**, 0.6 → 505 fps isolated. Dominates when N is large and NOT freed. |
| **register-local window (tier 1)** | registers from a W=32 recent window | 0.125 KB/step of the 0.438 KB two-tier total (~29%); the rest is the log-N descent. Tiny and N-independent. |

**Which dominates?** For the *isolated memory-read* residual, **structure (O(log N) + reg)
and freeing are interchangeable** — either one takes the scan from 0.5 fps to the stack
ceiling. Structure does it *without* needing the working set to actually be small (it wins
even at the full 262K); freeing does it *without* needing a tree (it wins on the plain
scan). Two-tier bundles both, so it is robust to either the heap being large OR
un-freeable. But **neither closes the composed step to 30 fps** — that requires attacking
the 15-layer stack (fewer layers / larger radix / int8 / graph fusion — the levers in
docs/CLEVER_SHALLOW_RADIX.md + docs/CLEVER_OPTIMIZED_REALTIME.md), which is orthogonal to
the memory scheme.

## 5. Does two-tier beat plain O(1) direct-CAM?

**No — it ties in the composed step and loses in isolation.** Direct-CAM's single
address-decoded gather is the cheapest possible memory read (0.25 KB/step, N-independent,
~2500 fps isolated). Two-tier's log-N hops are sequential and its windowed register read
adds a softmax, so it is 3-5× slower isolated and equal once the stack dominates. Two-tier
would only *win* over direct-CAM where the address decode cannot be made exact/O(1) (a
CAM's one-hot match must be perfect); the tree degrades gracefully to O(log N) and the
window handles the hot recent registers without any decode. **Direct-CAM remains the
better memory-read primitive when the address decode is available** (it is — C4_DIRECT_CAM_*
is byte-exact in the production path).

## 6. Byte-exact spot-checks (all PASS)

- **register-local read** (windowed CAM over the W=32 recent rows, latest-write-wins):
  returns the correct recent register value for all registers. PASS.
- **O(log N) memory search** (radix-16 tree descent, `_btree_search`): hit returns the
  stored value (8000 rows resolved in 4 hops = 2000× fewer touches than a scan), miss
  returns 0. PASS.
- **freeing / eviction round**: after freeing 15,000 of 20,000 rows, a LIVE address still
  reads exact and a FREED address reads 0 (miss); only the 5,000 live rows remain resident.
  PASS.

These reuse the production-verified `MemoryCAMCell` (byte-exact CAM read) and a reference
tree/eviction, so the schemes are correctness-preserving; the model measures only their
per-step SHAPE cost.

## 7. Honest caveats

- **fps is a projection** (measured per-step lane throughput ÷ 358,058 steps); the 2-GPU
  column is ×2 (not separately measured).
- The **scan bench is batch-capped** at N ≥ 32K (the B×N score matrix would OOM), which
  slightly understates the scan's saturated throughput and makes its ms/step non-monotonic
  in the raw table — it does not change the verdict (scan is catastrophic regardless).
- The composed stack is a **15-layer `NarrowShapeLayer`** proxy for the radix-4096 step
  (~15 sequential layers); it lands at ~16 fps bf16, consistent with the ~10-12 fps
  context figure (slightly higher because the proxy layer is a touch lighter than the full
  radix model). The verdict (memory scheme fixes memory, stack is the residual wall) is
  robust to this.
- Golden `174ece66` verified unchanged before and after (the script only imports the
  read-only cell/layer classes; no build path is touched).
