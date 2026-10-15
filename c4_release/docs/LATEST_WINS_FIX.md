# LATEST-WINS FIX — the memory CAM's latest-write-wins is now carried by the BAKE

Branch `task-fixlw`. Fixes the INTERP_FITS05B finding (`docs/INTERP_FITS05B.md`,
"The honest gap"): the fits-0.5B memory CAM's latest-write-wins was **NOT
implemented by the baked weights** — it held only because the driver's store-log
COMPACTION removed duplicate-address frames before the bake ever saw them.

## The reproduced bug (pre-fix, measured)

Hand-built UNCOMPACTED stream (two same-address store frames, the state the
stock driver never produces), `#923` lean machine, mem-CAM head-0 logits at the
load query:

* older row `9@3`: **+8.6** logits, newer row `42@3`: **+9.8** — a RoPE-recency
  margin of **~1.1 logits** (all the position information RoPE gives at that
  spacing; not monotone at distance).
* softmax split **0.754 / 0.245** -> blended value **33.9** instead of the
  correct **42**.

## Why the obvious fixes are impossible (the design constraint)

* **Stronger RoPE recency** (`MEM_RECENCY > 8`): the same-address-adjacent
  margin must be in the decisive Δ≈40 class, but any additive recency term that
  large would exceed the ~24-logit cross-address budget — a *newer
  WRONG-address* store would out-score an *older exact match* (the historical
  ELIZA failure at `MEM_RECENCY=14`, ~24 logits, is exactly this). And RoPE
  kernels are fundamentally slope/aliasing-bounded: a bounded sum of cosines
  cannot be decisively monotone over an unbounded window.
* **Additive write-count term**: same budget arithmetic — a newer-wins margin of
  40/step needs a total swing ≥ 40 × (#rows), far above the near-miss
  suppression; any per-row scalar reward/penalty either poisons cross-address
  reads or destroys frequently-rewritten addresses.

## The fix: write-ordinal EXACT-MATCH classes (weight-side, position-independent)

The bake now treats the per-address **write ordinal** as part of the exact-match
KEY, so latest-wins is resolved by the softmax argmax with full exact-match
margins, not by a recency tiebreak:

1. **`MEM_ORD` band** (overlay, pure derived data — an append-only write
   counter, *not* dedup logic): each store row carries its per-address ordinal
   `o` = count of prior stores to the same address (capped at T=6) as a
   thermometer code.
2. **Stage 1 — ordinal-class probe heads** (`_bake_mem_ord_probes`, on the
   code-cam layer's completely-free GQA **group-1** K/V, heads 7..13): T+1
   probes; probe_t is a full exact-match (address, o==t) CAM (same ±G per-bit
   agreement, bias, load-enable gate, code-frame exclusion as the mem CAM) that
   writes `MEM_FLAG_t ≈ 1` on a load iff some row matches (addr, t).
3. **Stage 2 — `mem-ord-select` FFN** (1 new block, T+1=7 units, +49 U):
   priority-collapse `MEM_TSTAR_t = [t == max{t' : MEM_FLAG_t'}]` (one-hot; all
   flags 0 on non-load / ZFOD ⇒ TSTAR = 0 ⇒ ordinal lanes silent).
4. **Stage 3 — the memory CAM head 0** (`_bake_memory_cam`): its shared K keys
   `thermometer(o)` on 6 slow near-identity rotary lanes + an ordinal-bias lane
   (mirroring the address-bias structure); its **query keys the thermometer of
   the winning class read linearly from MEM_TSTAR**. The row with
   (address ∧ o == t*) is an exact match; a same-address row with a different
   ordinal sits **2·Gt²/√64 = 42.25 logits** below (Gt=13 — the established
   decisive class, e⁻⁴² ≈ 1e-18). The value path (VAL_NIB → AX band) is
   byte-identical to the historical head.

Cross-address behavior is preserved **exactly**: the address lanes are
untouched, and the ordinal sub-CAM shifts exact matches and near-misses by the
same +0.5·Gt² (≈ +10.6 logits absolute) — every cross-address GAP is unchanged
(near-miss suppression was and stays decisive; measured below).

**Class saturation** (documented residual): ordinals cap at T=6, so >7 rewrites
to one address inside a single window collapse into class 6 and fall back to
the recency tiebreak among the capped rows. The driver's store-log compaction
(`run_program` SI/SC) may keep running as **BELTS-AND-BRACES** (it also shrinks
the window below the cap) but is **NO LONGER LOAD-BEARING**.

## Measured, post-fix

`python -m c4_min.test_latest_wins_memcam` (uncompacted duplicates through the
real assembled forward):

| case | result | latest-row p | margin latest-vs-superseded |
|---|---|---|---|
| adjacent dup 9,42@3 → 42 (was 33.9) | **42 exact** | 1.000000 | **43.4** |
| 3-way 9,21,42@3 → 42 | **42 exact** | 1.000000 | **86.2** |
| far dup 9@3, 77@5, 42@3 → 42 | **42 exact** | 1.000000 | **43.9** |
| 7 writes (1 past cap) → 42 | **42 exact** | 1.000000 | 251.8 |
| single 42@3 (control) | 42 exact | — | — |
| ZFOD (never-stored addr) | **0 exact** | — | — |
| OLD exact 77@5 vs NEWER near-miss 22@7 | **77 exact** | — | — |

All margins ≥ the designed 42.25 (≥40 discipline); margins are
position-independent (adjacent == far-apart).

## Byte-exact gates (all with the fix)

* `_e2e_battery_916`: **42/42 programs, 246/246 steps, wide 10/10 + random
  400/400** — plus a NEW in-battery section: uncompacted duplicate-address
  latest-wins 6/6 (see `run_uncompacted_duplicates`). ALL BYTE-EXACT: True.
* `_e2e_floor_r16lean_916` (lean machine, full-32): 42/42, 246/246, full-32
  named 19/19 + random 800/800. ALL BYTE-EXACT.
* `_token_pipeline_whole_isa`: 42/42, 16/16 named full-32-bit + 400/400 random.
* CAM anatomy rows (`analysis/interp_fits05b/cam_anatomy.py`): register/code
  CAMs unchanged; mem-CAM decisions unchanged (exact-match logit shifts by the
  uniform +10.6 ordinal-agreement term, ZFOD/no-match/sink behavior identical).

## Cost ledger (honest)

* **CORE U (FFN units)**: 28,265 → **28,314** (+49: the `mem-ord-select`
  priority block, 7 units). Measured by `python -m c4_min._measure_full32_coreU`
  (C4_MEM_ORD_CLASSES=0 reproduces 28,265 / 139 blocks; the new default is
  28,314 / 140 blocks).
* **Attention nnz**: +285 (probe-head q/o rows + the shared group-1 K/V lanes +
  the mem-CAM ordinal key/query lanes) — attention weights, outside the FFN-U
  ledger.
* **Residual width**: +20 named dims (MEM_ORD 6 + MEM_FLAG 7 + MEM_TSTAR 7).
  The lean machine stays hidden=2944 (fits in the same 64-rounding); the fp64
  full build crosses one rounding boundary 2560 → 2624 (+1 head-group slot,
  still ≤ the stock ceiling? no — this build was already over stock; +64 dims).
* **Escape hatch**: `C4_MEM_ORD_CLASSES=0` restores the historical build
  byte-identically (compaction load-bearing again, 28,265 U / 139 blocks).

## Sibling fix (same commit)

`examples/clever_realtime_cells.py` `MemoryCAMCell.read` (the WAVE2 #12
falsification): under duplicate keys a plain argmax returned the FIRST (oldest)
write while the docstring claimed byte-identical latest-write-wins semantics.
The selection now takes the LAST occurrence of the max match score (rows are
appended in write order) — byte-neutral for every unique-key read. Verified:
`analysis/interpretability2/exp12_cam_counterfactuals.py` T2 now MATCH
(attention CAM returns 22 = latest, agreeing with the runtime CAM and the whole
VM); `examples/clever_fp64_whole_runtime.py` (20k DIV/MOD battery + 39-op
syscall program) and `examples/clever_fp64_blogspec_alu.py` (33,082-case ALU
battery) remain ALL BYTE-EXACT.
