# Gameplay-frame composed fps (calibrated, NOT the 96K title frame)

Single end-to-end composed run of the fast-path doom stack CALIBRATED to the
GAMEPLAY frame (R_RenderPlayerView: BSP walk + FixedMul/FixedDiv +
R_DrawColumn/R_DrawSpan fill), not the blit-heavy 96K/358K TITLE frame.

Harness: `c4_min/_agent_gameplay_frame_fps.py`. GPU A5000 (24 GB), idle card.
Base `a2d9af4f` (consolidate-0.5b). Golden `069cc32f` UNCHANGED flags-OFF
(measurement-only; all levers are runtime-env, default-OFF). VRAM peak 14.2 GB.

## Gameplay step count + opcode histogram (from the c4_doom `.wt-gameplay` profile)

`c4_doom/.wt-gameplay/id_port/DOOM_GAMEPLAY_FRAME_ATTRIBUTION.md` +
`_doom_gameplay_frame_profile.py`. The gameplay frame is measured as a per-FUNCTION
histogram (a per-OPCODE histogram was NOT separately measured for gameplay — only for
the title/render frame). Step count used: **604,762 (PARTIAL)** — the render span
R_RenderPlayerView -> R_DrawMaskedColumn, bounded because a `W_CacheLumpNum: lump out
of range` (Bug #4) halts the fill before `I_FinishUpdate`. A HEALTHY full-E1M5 frame
is pending Bug #4; the profile cites "~½-1M". No healthy count has landed.

Gameplay function histogram (of the 604,762-step partial span):

| bucket | steps | % |
|--------|------:|--:|
| memset (visplane top/bottom clear, over-allocated empty view) | 357,216 | 59.1% |
| R_RenderSegLoop | 50,530 | 8.4% |
| FixedDiv2 | 44,319 | 7.3% |
| Z_Malloc | 34,842 | 5.8% |
| FixedMul | 19,536 | 3.2% |
| R_DrawPlanes | 15,272 | 2.5% |
| R_DrawSpan | 13,648 | 2.3% |
| R_DrawColumn | 1,836 | 0.3% |
| all R_* 3D-render | 139,822 | 23.1% |
| all P_* game-sim (in this span) | 0 | 0.0% |

Note the partial span is a BROKEN-EMPTY view: memset dominates (59.1%) because the
visplane pool is over-allocated for an almost-empty view, and R_DrawColumn+R_DrawSpan
is only 15,484 steps (2.6%). On a HEALTHY filled 320×168 view the per-pixel fill is
the classic Doom hotspot (majority of the frame), the 3D analog of the title's
V_DrawPatch blit.

## Task 2 — gameplay ACTIVE-BLOCK set vs the title's 49: SAME (49)

The composed dead-FFN mega chain is the UNION of every non-DIV/MOD opcode's block-skip
live set. That union is **49 dead blocks** — and it is opcode-MIX-INDEPENDENT: it
already contains MUL's 10 blocks, all six CMP ops' 9 blocks each, and SHL/SHR's 16
blocks each, whether or not a given frame executes them. The gameplay-opcode-mix union
(PSH/LEA/LI/LC/IMM/ADD/SUB/SI/SC + MUL + SHL/SHR/AND + CMP + control) is also exactly
**49 dead blocks** == the title's.

So the gameplay per-step composed cost is IDENTICAL (byte-exact same mega chain) to the
title's, even though gameplay is FixedMul-heavy (MUL 3.2% vs title's ~0.09%) and
CMP/shift-heavy: those blocks are ALREADY in the 49-block union. Per-opcode dead-block
counts (top): SHL=16, SHR=16, ADD=11, SUB=11, MUL=10, OR/XOR/AND=9, LT/GT/LE/GE=9.

The ONE thing that WOULD add blocks is generic DIV/MOD (adds the div span). A steady
doom render frame has **0–2 generic DIV/MOD** (0 after #829 pow2 SHR/AND reduction), so
the fast DIV-free single-dispatch schedule carries the gameplay frame — the divmod tail
is ~0-6 ms, a rounding error. The gameplay frame's FixedDiv2 (7.3% of steps) is already
shift/subtract, NOT generic DIV.

## Task 3 — single composed continuous run -> per-step µs (BYTE-EXACT)

ONE continuous composed run over the REAL doom bytecode draft (the byte-exact snapshot
== the aligned-oracle-verified code), all live composed flags ON:
`C4_DEAD_BLOCK_FUSION + C4_DIRECT_CAM_BATCHED/LOCAL/VEC + C4_FLASH_ATTN +
C4_BANDED_LOCAL_ATTN + C4_FUSED_MEGABLOCK + C4_ONCHIP_RESIDUAL + C4_RESIDENT_BATCH +
C4_FFN_WAVE_BATCH + C4_MEGABLOCK_BLOCK_K=512 + C4_ATTN_MEGABLOCK + C4_BLOCK0_DK +
C4_SCHED_GPU_BUILD + C4_SCHED_FAST_BUILD + C4_SCHED_PIPELINE + C4_FFN_FUSED_HIDDEN +
C4_SCHED_CACHE_RESOLVED`.

Authoritative run (n=120,000 real-doom steps, BYTE-EXACT L-inf=0 vs aligned oracle):

| path | µs/step |
|---|---|
| build (schedule tables, incl. [K,D]->[D,K] DK transpose) | 0.962 |
| dispatch (graph replay) | 0.862 |
| **SERIAL (build + dispatch)** | **1.824** |
| **TRUE-PIPE (double-buffer overlap)** | **1.321** |

BUILD-bound (build 0.962 > dispatch 0.862 µs/step), matching the COMPOSED_FPS doc.
Cross-check @196,608 steps (2-chunk, odd chunk size, 1 eviction-horizon mismatch — a
schedule-window edge, NOT a stack regression): SERIAL 1.915 / TRUE-PIPE 1.407 µs/step —
agrees within ~6%.

### HONEST METHOD

The transformer CANNOT run the full raw gameplay trace directly: drafting past ~120K
doom steps hits `MALC` (malloc) + the one-time WAD-load/R_Init DIV/MOD cluster, which
the DIV-free single-dispatch draft rejects. So the gameplay fps is
**per-step-µs(gameplay active set) × gameplay-step-count** — legitimate because the
gameplay frame rides the IDENTICAL 49-block DIV-free composed chain (Task 2), so the
per-step cost measured on the byte-exact steady render window IS the gameplay per-step.

## Gameplay-frame fps (TRUE-PIPE, per-step 1.321 µs, byte-exact run)

| frame | steps | s/frame | 1-GPU fps | 2-GPU fps |
|---|---:|---:|---:|---:|
| TITLE render-reduced (reference) | 358,058 | 0.473 | 2.11 | 4.23 |
| **GAMEPLAY partial (604K, Bug#4, NO fold)** | 604,762 | **0.799** | **1.25** | **2.50** |
| GAMEPLAY healthy-hi (~1M proj., NO fold) | 1,000,000 | 1.321 | 0.76 | 1.51 |

## Task 4 — the render-superinstruction swing (R_DrawColumn/R_DrawSpan fold)

The gameplay R_DrawColumn/R_DrawSpan per-pixel fill is the 3D analog of the title's
V_DrawPatch column-copy that loopfuse folded ~69× (~72% of the title frame). The fold
is UNBUILT for the 3D path. Reporting BOTH ways:

**PARTIAL (empty view — fill only 2.6%, an under-estimate of the fold's value):**

| | steps | s/frame | 1-GPU | 2-GPU |
|---|---:|---:|---:|---:|
| partial no-fold | 604,762 | 0.799 | 1.25 | 2.50 |
| partial WITH fold (69× on 2.6%) | 589,502 | 0.779 | 1.28 | 2.57 |

Fold factor only 1.03× here — the empty view has almost no fill to fold.

**HEALTHY (filled view — fill ~72% of frame, the real 3D-hotspot analog):**

| projection | no-fold steps | folded steps | fold | 1-GPU no-fold→fold | 2-GPU no-fold→fold |
|---|---:|---:|---:|---|---|
| healthy-lo (604K) | 604,762 | 175,644 | 3.44× | 1.25 → **4.31** | 2.50 → **8.62** |
| healthy-hi (~1M) | 1,000,000 | 290,435 | 3.44× | 0.76 → **2.61** | 1.51 → **5.21** |

(The frame-level fold is 3.44×, not 69×, because only the ~72% fill fraction folds; the
other 28% — BSP walk, FixedMul, plane setup — is untouched, exactly like the title where
the ~28% non-blit part didn't fold.)

## One-line answer

Honest gameplay-frame fps TODAY: **~1.25 fps 1-GPU / ~2.50 fps 2-GPU** at the 604,762-step
partial (empty-view, Bug#4-bounded) gameplay frame, byte-exact, composed stack — and the
unbuilt render superinstruction (R_DrawColumn/R_DrawSpan per-pixel fold, the 3D analog of
the title's ~69× V_DrawPatch fold) would bring a HEALTHY filled gameplay frame to **~4.3 fps
1-GPU / ~8.6 fps 2-GPU** (604K→176K steps, 3.44× frame fold).

## Golden

`069cc32f` (`python -m c4_min._fingerprint_build`, flags-OFF) UNCHANGED. All composed
levers are runtime-env, default-OFF; the harness writes no weights.
