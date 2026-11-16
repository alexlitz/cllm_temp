# #861 — GPU-vectorize the faithful-path eviction (C4_EVICT_GPU_VEC, default OFF)

2026-08-06.  Task: speed the GENUINE (`C4_FAITHFUL_ATTN_EVICT`) `verify_blocks`
gameplay path by GPU-vectorizing its eviction (`exact_evict`), on the premise that
the faithful step is ~70–78% host-side eviction.

## HEADLINE (honest): the eviction is NOT the bottleneck — it was already vectorized

The ~70–78%-host-side / eviction-dominated figure the task cites **predates commit
`a9b843a3` ("GPU-vectorize eviction (#895 culmination)")**, which is already in the
base tree.  #895 removed the dominant eviction host-sync wall — the per-block
`bool(dead.any())` early-exit (~242 syncs/round) — by batching the whole scheduled
drop into ONE `torch.isin` + a SINGLE `nonzero` in `evict_all_blocks_scheduled`.

Re-profiled on the current tree (`_agent_evict_profile_861.py`, real doom-scale
`nested_10x24` deep loop → 3949 steps, **113 528-row live cache**, `C4_PF_CFM=1`,
clean A5000, K=8192):

| bucket | µs/step | % of step |
|---|---|---|
| GPU-forward device compute (genuine O(cache) softmax scoring) | **4966** | **62.7 %** |
| HOST-side total | 2966 | 37.3 % |
| &nbsp;&nbsp;→ EVICTION host-loops (`exact_evict`) | **8.7** | **0.1 % of step (0.3 % of host)** |
| &nbsp;&nbsp;&nbsp;&nbsp;· drop_pos walk (`positions_new_at`) | 0.14 | — |
| &nbsp;&nbsp;&nbsp;&nbsp;· decision (`evict_all_blocks_scheduled`) | 7.7 | — |
| &nbsp;&nbsp;&nbsp;&nbsp;· `apply_keep_mask` compaction | 0.9 | — |

**Eviction is 0.1 % of the faithful step (0.3 % of the host side).**  The step is
62.7 % genuine GPU-forward softmax compute and the remaining ~37 % host side is
DECODE (the batched register `.cpu().tolist()` snap) + SCHEDULING (overlay assembly,
the one `.item()` accept-sync per forward) — NOT eviction.  Vectorizing the eviction
therefore caps the win at ~1.001× (Amdahl on a 0.1 % share).

## What `C4_EVICT_GPU_VEC` still does (built, gated, default OFF)

The lever finishes the residual host-side eviction glue #895 left:

* **Precompute** (once, at verify start, off the immutable liveness schedule) a flat
  DEVICE `drop_pos_all` long tensor — all drops concatenated in ascending-frame order
  — plus a `drop_cumlen` prefix-sum over the ascending-frame frontier.
* **Per round** the new-dead set becomes a pure device SLICE
  `drop_pos_all[cumlen[p0]:cumlen[p1]]` — no per-frame Python `list.extend`, no
  per-round `torch.as_tensor(list(...))` HtoD copy.  `evict_all_blocks_scheduled`
  already accepts a device tensor, so it skips the `list()`/`as_tensor` copy.

Byte-IDENTICAL survivor set (the flat tensor is the ascending-frame concat of the exact
per-frame `positions_new_at` lists).  Runtime-only, no weight authoring.

### MEASURED (K=8192, doom-scale, same harness)

| | OFF | GPU_VEC | delta |
|---|---|---|---|
| step | 7932 µs | 7964 µs | **0.996×** (noise) |
| eviction host-loops | 8.73 µs | 8.83 µs | ≈0 |
| final_ax | 10 | 10 | **BYTE-EXACT** |
| VRAM peak | 20.28 GB | 20.28 GB | fits 24 GB |

No measurable speedup — as predicted by the 0.1 % share.  **Genuine gameplay fps delta:
≈0** (the faithful `verify_blocks` path is ~7.9 ms/step ≈ 0.00035 fps at doom's 358 058
steps regardless of this lever — that ~3000×-too-slow path is why the separate
`C4_FAITHFUL_SINGLE_DISPATCH` fast fused path, ~2.6 µs/step ≈ 1 fps, exists).

## VERIFY

* **BYTE-EXACT (`_agent_evict_gpu_vec_verify.py`): PASS.**  GPU_VEC == OFF, L-inf=0
  (identical final_ax, accepted-step count, AND eviction survivor set —
  `max_cache_size` + `total_evicted`) on the whole DIV-free battery
  (add/sub/mul/div/mod/and/shl/eq/lt/lea/bz/bnz/jmp/jsr_lev/si_li), `loop_countdown60`
  (915 steps), the deep **`nested_12x60` loop (11 215 steps**, survivor set 322 349 live
  / 1 955 027 evicted — identical OFF vs VEC), and the `doom_FixedMul(big)` slice, at
  K=512 and K=2048.
* **GENUINENESS (scenario E): PASS.**  With `C4_EVICT_GPU_VEC=1` the planted-wrong-read
  (`mem[200]=66` true, draft claims 777 @201) is still CAUGHT/REJECTED at step 5
  (`got_ax=66` recomputed by the model's real query ≠ draft's 777).  The GPU-vec
  eviction does not weaken the genuine value read.
* **GOLDEN: `069cc32fa7cecfbceae448a7dbf6e2140b3db6cf6857c8accec5639b9c55c0ca` UNCHANGED**
  flags-OFF (`_fingerprint_build`).  Runtime-only, no weight authoring; the fingerprint
  does not read the flag.
* **VRAM**: 20.28 GB peak (K=8192 doom-scale, `exact_evict`), unchanged OFF vs ON, fits
  the 24 GB card.

## Honest one-line

Vectorizing the faithful-path eviction speeds the genuine path by **~0× (measured
0.996×)** — the eviction was already GPU-vectorized (#895) and is only 0.1 % of the
step; the new/remaining faithful-step bottleneck is the **genuine GPU-forward O(cache)
softmax compute (62.7 %)** with host-side DECODE+SCHEDULING (~37 %, of which eviction is
0.3 %).  The genuine gameplay speed lever is the fast fused single-dispatch, not the
eviction.
