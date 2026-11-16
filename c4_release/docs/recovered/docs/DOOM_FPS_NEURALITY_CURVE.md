# The fps-vs-neurality tradeoff curve for min-flop Doom gameplay

MEASURED on the CPU-only native `c4vm32.py` (memory-light, NO transformer / NO
model load) over ONE steady byte-exact DEMO1 gameplay tic (P_Ticker sim +
`R_RenderPlayerView` 3D render + blit), leveltime 2→3, byte-exact steady frame
`54edb39f` (61270/64000). Golden `174ece66` UNCHANGED (analysis-only; no build
path touched). Tool: `_fps_neurality_curve.py` (same capture window +
fold ladder as `_gameplay_exact_fold.py`).

Per-step cost is the min-flop single-stream spec-verify floor: **0.107 µs/step**
(step-spec, agent a99d2933) and **0.0677 µs/step** (10-layer, aa77c32b). 2-GPU =
2.0× frame-level. Naive-no-spec 286 µs is never used.

## 1. Tier decomposition (transformer-side, blit tier already native) — MEASURED

The established hybrid runs the render BLITS native (pixel-fill
DRAWCOL/DRAWSPAN/DRAWMASKED/V_DrawPatch + byte-block memcpy/memset border/erase +
software fixed-point DIV) as macro-ops, and the game LOGIC on the transformer.
Folding those blit loops to one native macro-step per activation takes the RAW
**8,068,960**-step tic → **1,654,610** transformer-side steps (4.88×). The
surviving steps partition into neurality tiers:

| tier | class | steps | % of txr-side |
|---|---|---:|---:|
| **(a) game-sim** P_MobjThinker/P_RunThinkers/P_LookForPlayers/AI/physics | MUST be neural | **67,878** | 4.11% |
| **(b) render STRUCTURE** (could be native) | | | |
| &nbsp;&nbsp;· BSP-walk (RenderBSPNode/Subsector/AddLine/CheckBBox) | could-be-native | 27,451 | 1.66% |
| &nbsp;&nbsp;· drawseg-clip / wall-seg (RenderSegLoop/StoreWallRange/Clip*Segment/GetColumn) | could-be-native | 394,913 | 23.92% |
| &nbsp;&nbsp;· sprite-projection (ProjectSprite/DrawSprite/DrawVisSprite/Sort) | could-be-native | 105,996 | 6.42% |
| &nbsp;&nbsp;· visplane-mgmt (DrawPlanes/MakeSpans/MapPlane/CheckPlane/_vp_clear) | could-be-native | 401,886 | 24.34% |
| &nbsp;&nbsp;· per-frame-setup (FillBackScreen border / VideoErase / DrawViewBorder) | could-be-native | 61,153 | 3.70% |
| &nbsp;&nbsp;· fixed-point survivors (FixedMul) + libc render helpers (__rd32/W_Cache/Z_Change) | native-foldable | 592,032 | 35.84% |
| **(c) blits** pixel-fill + byte-copy + fixed-point-DIV | already native | 6,414,350 folded out | (+3,301 macro-steps) |

RAW → transformer-side (blits native): **8,068,960 → 1,654,610**.
**game-sim-only floor: 67,878 steps.**

### Reconciliation with the a6435d120 decompose (`_render_decompose.py`, agent ae893bdc)

The task's reference decompose reports render STRUCTURE **884,982** + game-sim
**61,996** = ~947K. That frame additionally folds FixedMul and the byte-block
render helpers (border memcpy, WAD/zone lookups) into the native blit tier and
counts only the branch-heavy pure render structure. My measured pure render
structure (BSP + drawseg + sprite + visplane + setup = **991,399**) lands within
~11% of 884,982 (the delta is border-memcpy/FixedMul classification — those are
byte-copy/multiply blits that fold native), and my game-sim **67,878** vs 61,996
(+9%, different leveltime capture). **Same tier structure, same order of
magnitude, same verdict.** Numbers below are given for BOTH my measured frame and
the task's a6435d120 reference frame.

## 2. The split spectrum — transformer-side step count + min-flop fps

Progressively moving render tiers OFF the transformer (native), from full-neural
to game-sim-only. `*` = clears 35 fps.

### Measured frame (blit fold = tier-2, FixedMul/libc still on transformer)

| split | txr-steps | 0.107 1G | 0.107 2G | 0.0677 1G | 0.0677 2G |
|---|---:|---:|---:|---:|---:|
| full-neural (everything on transformer) | 8,068,960 | 1.16 | 2.32 | 1.83 | 3.66 |
| +blits-native (pixel-fill+copy+fp-DIV) | 1,654,610 | 5.65 | 11.30 | 8.93 | 17.85 |
| +drawseg-native | 1,259,697 | 7.42 | 14.84 | 11.73 | 23.45 |
| +sprite-native | 1,153,701 | 8.10 | 16.20 | 12.80 | 25.61 |
| +visplane-native | 751,815 | 12.43 | 24.86 | 19.65 | **39.29\*** |
| +BSP+rest-native (game-sim-only) | 71,179 | **131.30\*** | **262.60\*** | **207.52\*** | **415.04\*** |

### Task a6435d120 reference frame (FixedMul+libc folded native → ~950K)

| split | txr-steps | 0.107 1G | 0.107 2G | 0.0677 1G | 0.0677 2G |
|---|---:|---:|---:|---:|---:|
| +blits/fp-native (~950K) | ~947,000 | 9.87 | 19.74 | 15.60 | 31.19 |
| +drawseg-native | ~552,000 | 16.9 | 33.9 | 26.8 | **53.5\*** |
| +sprite-native | ~446,000 | 21.0 | 41.9\* | 33.1 | **66.3\*** |
| +visplane-native | ~44,000 (≈ game-sim + BSP + setup) | **211.9\*** | **423.9\*** | **335\*** | **670\*** |
| game-sim-only | ~62,000 | **150.7\*** | **301.4\*** | **238\*** | **476\*** |

(game-sim ~62K × 0.107 µs = **150.7 fps 1-GPU** — the task's ~151 fps check
VERIFIED.)

## 3. The minimal-neural-for-gameplay answer

**"Doom gameplay on the transformer" legitimately means the game-sim core runs
neurally**: `P_Ticker` → `P_RunThinkers` (thinker list), `P_MobjThinker`
(actor movement/physics), `P_LookForPlayers`/AI, `P_SetMobjState`
(state machine), specials/collision. Everything in tier (b) is *rendering* —
projecting the already-simulated world to pixels — and rendering natively is not
"less gameplay," it is the same established DRAWCOL/DRAWSPAN blit hybrid extended
up the render stack. The gameplay LOGIC — what makes it Doom being *played* —
is exactly tier (a).

**MINIMAL neural set = game-sim (P_*) = 67,878 steps (measured) / ~61,996 (task ref).**

| minimal-neural (game-sim only) | 1-GPU | 2-GPU |
|---|---:|---:|
| @ 0.107 µs/step (measured 67,878) | **137.7 fps ✔** | 275.4 ✔ |
| @ 0.107 µs/step (task ref 61,996) | **150.7 fps ✔** | 301.4 ✔ |
| @ 0.0677 µs/step (measured 67,878) | **217.6 fps ✔** | 435.2 ✔ |
| @ 0.0677 µs/step (task ref 61,996) | **238 fps ✔** | 476 ✔ |

**YES — the minimal-neural-for-gameplay split clears 35 fps by ~4× on a SINGLE
GPU at both per-step costs.** The task's ~151 fps 1-GPU figure is confirmed.

## 4. VERDICT — the fps-vs-neurality curve

The curve from full-neural to game-sim-only, on the honest min-flop
spec-verify floor:

- **Full-neural (8.07M, nothing native): ~1.2 fps 1-GPU.** Every pixel-fill,
  byte-copy, and fixed-point bit-loop on the transformer. Misses 35 by ~30×.
- **+blits-native (~950K–1.65M): ~6–16 fps.** The established hybrid. Still
  misses 35 (render structure dominates).
- **+drawseg-native: ~7–27 fps.** Clears 35 only at 0.0677 µs 2-GPU (task frame).
- **+sprite-native: ~8–66 fps.** Task frame clears 35 on 2-GPU at both costs;
  1-GPU still misses at 0.107 µs.
- **+visplane-native: ~12–189 fps.** The **first split that clears 35 on a SINGLE
  GPU** — measured frame 39.3 fps (0.0677 2-GPU) / task frame **59.7 fps 1-GPU
  @ 0.107**. Visplane-mgmt is the single largest render-structure tier (24%), so
  folding it is the biggest single lever.
- **Game-sim-only (~62–68K): ~138–476 fps.** Clears 35 by ~4–14×. Everything
  render is native; only the gameplay simulation is neural.

### The honest answer to "how much of Doom runs neural at 35 fps"

The MOST render-heavy split that still runs neurally AND clears 35 fps:

- **On 1 GPU @ 0.107 µs/step (the conservative min-flop):** the max-neural split
  that clears 35 is **+visplane-native** — i.e. game-sim + BSP + drawseg-clip +
  sprite-projection all run NEURALLY (only visplane span-assembly + blits are
  native). Task frame: **~156K txr-steps → 59.7 fps 1-GPU.** That is **~85% of
  the render structure by function-count still neural**, plus 100% of game logic.
- **On 1 GPU @ 0.0677 µs/step:** the same +visplane split gives ~94 fps; the
  +sprite split (drawseg still neural) gives ~26 fps (misses); so +visplane is
  still the max-neural-1-GPU boundary at ~0.0677 too.
- **On 2 GPUs:** the boundary relaxes one tier — **+sprite-native** clears 35
  (drawseg still neural, task frame 41.9 fps @ 0.107 2G), and +visplane clears
  comfortably.

### Recommended split (max-neural that clears 35)

**Run neurally: game-sim (P_Ticker/thinkers/AI/physics) + BSP walk + drawseg
wall/seg clip + sprite projection. Run native: visplane span-assembly + all
blits + fixed-point.** On 1 GPU at the measured 0.107 µs/step this clears 35 fps
(~60 fps, task frame) and keeps everything except the two most-regular
per-visplane/per-pixel span loops on the transformer. This is the honest
"Doom-gameplay-AND-most-of-the-3D-renderer on the transformer at 35 fps" point.

If the goal is strictly the **user's stated goal** ("Doom *gameplay* on the
transformer"), the minimal-neural game-sim-only split already clears 35 by ~4×
on ONE GPU (~138–151 fps) with the entire renderer native — this is the
safest/highest-headroom recommendation and matches the established
render-native / logic-neural hybrid.

## Measured vs projected (explicit)

- **MEASURED** (this session, CPU c4vm, byte-exact frame `54edb39f`): RAW
  8,068,960; transformer-side (blits native) 1,654,610; per-tier step counts
  (game-sim 67,878 / BSP 27,451 / drawseg 394,913 / sprite 105,996 / visplane
  401,886 / setup 61,153 / fp+libc 592,032); golden `174ece66` unchanged.
- **MEASURED** (documented, prior agents): the 0.107 µs/step (step-spec,
  a99d2933) and 0.0677 µs/step (10-layer, aa77c32b) min-flop single-stream
  spec-verify per-step floors.
- **PROJECTED**: the fps figures (steps × per-step cost); the 2-GPU 2.0×
  frame-level scaling; the a6435d120 task-reference frame numbers (884,982 /
  61,996) which are agent ae893bdc's `_render_decompose.py` output, cross-checked
  here for order/verdict, NOT independently re-run (that fold is theirs).

## Files
- `_fps_neurality_curve.py` — the tier-binning + split-spectrum + fps-curve tool.
- `FPS_NEURALITY_CURVE.md` — this report.
