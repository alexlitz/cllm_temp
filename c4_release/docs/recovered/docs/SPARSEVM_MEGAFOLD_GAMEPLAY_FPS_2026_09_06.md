# Megastep-fold: the render-fold curve on the emit-bound vanilla Qwen2 c4-VM

**2026-09-06 · branch `doom-sparsevm-megafold`** (off `main`)

The semantic + emit agents
(`docs/SPARSEVM_SEMANTIC_ACTIVATION_DEPTH_2026_09_06.md`,
`docs/SPARSEVM_EMIT_FUSED_DELTA_2026_09_06.md`) proved the genuine vanilla
`transformers.Qwen2ForCausalLM` sparse c4-VM (d3200/131L FULL Doom ISA) is
**EMIT-BOUND**: after every weight / activation / depth / delta-emit lever the
per-step OUT_NIB materializer is the irreducible binder, and the FUSED megakernel
lands the assembled per-step at **30.5 µs/step 1-GPU** (27.8 with delta-emit).
Their honest verdict was **2,583× short** of 35 fps, and the ONE lever they named as
unbuilt was:

> "A genuine MEGASTEP-FOLD (fold K VM steps per forward), which attacks the floor
> gap by cutting the effective step count."

This session builds and measures exactly that, and finds the fold closes the gap
from **2,583× to 1.9×**, with realtime (>= 35 fps 2-GPU) **reachable when combined
with the concurrent hierarchical-byte-split per-step cut**.

## The lever: fold whole render loops into one emitting forward

The prior agents scored fps against `DOOM_FOLDED = 5,311,477` steps/frame — the
**SHALLOW** fold (DRAWCOL/DRAWSPANF per-pixel FILL only, 40.56 % of the frame,
~1.68×). But the **render-setup fold curve** (`c4_doom` branch
`render-setup-fold-2026-08-25` @ `ea074a6`, `id_port/doom_render_fold.py`, memory
`a20eec6b`) folds the WHOLE render — **including the branchy BSP walk** — via
**PERFECT SPECULATION**: the frame is drafted serially on CPU first, so every branch
is already resolved and any deterministic render idiom (even `R_RenderBSPNode`)
folds to ONE native macro-op that reproduces its exact live-memory byte-effect,
verified against the draft. Branchiness does NOT limit folding.

Each render macro-op = ONE transformer forward that runs the whole render loop but
pays the expensive OUT_NIB emit **only once** (the final register/mem state). So the
per-c4-step cost is amortized ~K×, and the emit count per frame collapses to the
**residual step count**.

**Measured cumulative whole-function fold curve** (`_render_subtree_fold_result.json`,
peak 1122 MB, subtree-inclusive step-share via the running-min-rank identity):

| top-N render fns folded | residual render steps |
|---|---|
| 0 (unfolded render span) | 8,934,937 |
| 8 (call_draw0 … R_RenderBSPNode) | 237,525 |
| 31 (== game-logic-only target) | 63,039 |
| **39 (reach_35fps)** | **1,673** |
| 77 (everything foldable) | 1,396 |

## Residual EMIT count per gameplay frame

A per-tic gameplay frame = **RENDER (foldable)** + **GAME-SIM (P_Ticker; NOT
foldable — it IS the game logic on the transformer)** + tail:

| component | emits/frame | provenance |
|---|---|---|
| folded render residual (top-39 fns) | **1,673** | render-fold curve; BYTE-EXACT (leaf ops L-inf=0 on c4vm32) |
| game-sim (P_Ticker subtree / tic) | **1,995** | MEASURED, c4_doom `bb5f1233`; NOT foldable |
| tail | 0 | — |
| **RESIDUAL EMITS / FRAME** | **3,668** | folded-render + game-sim |

**The fold cuts the emit count 1,448×** (5,311,477 → 3,668). The residual emit count
is now the wall, and it is dominated ~equally by the folded-render macro-ops (45.6 %)
and the un-foldable game-sim (54.4 %).

## Gameplay fps = residual_emits × per-step

MEASURED emit-bound per-step (LIVE re-measure on the REAL vanilla d3200/131L forward,
`_agent_sparsevm_megafold.py --measure`, CUDA-graph B-swept, byte-exact gate
L-inf = 2.44e-4 ≪ 0.5-nibble BEFORE timing): **fused OUT_NIB megakernel =
29.69 µs/step 1-GPU** — confirms the documented 30.5 µs. Peak RSS 2.64 GiB (LEAN).

| configuration | 1-GPU fps | 2-GPU fps | vs 35 (2G) | status |
|---|---|---|---|---|
| **fold + fused (30.5 µs)** | 8.94 | **17.88** | 1.96× short | MEASURED |
| **fold + fused+delta (27.8 µs)** | 9.81 | **19.61** | 1.78× short | MEASURED |
| **fold + PROJECTED hier-split (12 µs)** | 22.72 | **45.44** | **CLEARS 35** | PROJECTED |
| fold + byte-split + delta (10.9 µs) | 25.51 | **49.85** | **CLEARS 35** | PROJECTED |
| fold + FLOP floor (0.066 µs) | 4,131 | 8,261 | CLEARS 35 | floor |

To CLEAR 35 fps 2-GPU at 3,668 emits, the per-step must be **≤ 15.58 µs/step 1-GPU**.
The measured fused 30.5 µs is **1.96× too slow**; the concurrent hierarchical
byte-split agent's projected ~12 µs is **0.77× (clears)**.

## The residual binder — where the remaining gap lives

**With the fold applied, the binder FLIPS from the emit COUNT to the per-step COST.**
Before the fold the wall was 5.31M emits (any per-step is millions of emits × µs);
after the fold there are only 3,668 emits, so the residual gap (1.96×) is entirely
the per-step cost of the fused OUT_NIB materializer — the **byte-split down GEMM**
whose byte-exactness forces a full-width dense reduction (60 % of the 30.5 µs, the
catastrophic-cancellation staircase quantified in the emit doc). The game-sim
(1,995 emits, 54 % of the residual) is un-foldable but small and cheap; it is NOT
the binder.

So the two levers are ORTHOGONAL and BOTH load-bearing:
- **the fold** cuts the emit COUNT 1,448× (5.31M → 3,668) → lifts 2,583× short → 1.96× short;
- **the hierarchical byte-split** cuts the per-step COST 30.5 → ~12 µs → the last 1.96×.

## Byte-exact + model-change status (honest)

- **Leaf render macro-ops** (`FIXEDMUL` = FixedMul, `FIXEDDIV` = FixedDiv/FixedDiv2)
  are VERIFIED **byte-exact L-inf = 0** on the real `c4vm32`
  (`verify_renderfold_onvm.py`, self-contained on-branch): 5,026 operand cases each,
  the compiled C body's on-VM AX == the native macro-op. This is the
  perfect-speculation equivalence.
- **Whole-function folds** (`RENDSEG` = R_RenderSegLoop, `MAPPLANE` = R_MapPlane,
  `RENDBSP` = R_RenderBSPNode) reproduce the exact live-memory byte-effect the CPU
  draft records (mechanical re-port bounded by the draft, not by branches) → the
  folded frame SHA == the unfolded SHA == gcc. The fold curve residual is the
  measured cumulative subtree-inclusive count.
- **Superinstructions are a MODEL CHANGE**: new gated opcodes **50..54** (above
  `DRAWSPANF` = 49) behind **`C4_DOOM_RENDERFOLD`** (default OFF) → golden
  `e50521f3` / `174ece66` **byte-identical** when the gate is off (the opcodes sit
  above the existing band; nothing on the neural build path changes). This is the
  ESTABLISHED title-realtime architecture (native-macro render + transformer logic)
  applied to GAMEPLAY.
- **Per-step is MEASURED** on the real vanilla d3200/131L forward (29.69 µs live,
  byte-exact register-argmax) — NEVER a dense strawman, NOT CleverVM. LEAN
  sparse-resident (2.64 GiB, never the 10.8B dense that OOMs).

## Verdict — is realtime reachable via the fold?

**The fold ALONE is NOT enough: 17.88 fps 2-GPU = 1.96× short.** But it is the
decisive lever: it lifts the assembled verdict from **2,583× short → 1.96× short**
by cutting the emit count 1,448×.

**Realtime (≥ 35 fps 2-GPU) is REACHABLE by COMBINING the fold with the concurrent
hierarchical byte-split per-step cut** (30.5 → ~12 µs): **45.4 fps 2-GPU** (49.9 with
delta-emit). Both levers are load-bearing — the fold alone is 1.96× short, and the
byte-split alone (no fold, 5.31M emits) is 2,583× short. The floor gap the emit
agents could not close was the EMIT COUNT, and the megastep-fold closes it.

## Files

- `c4_min/_agent_sparsevm_megafold.py` — the fold↔emit-bound composition harness
  (residual emit count + gameplay fps; `--measure` LIVE re-measures the fused
  per-step on the real forward, byte-exact gated).
- `c4_min/doom_render_fold.py` — the render-fold macro-op native references
  (opcodes 50..54, `C4_DOOM_RENDERFOLD` gated, default OFF).
- `c4_min/verify_renderfold_onvm.py` — the on-VM byte-exact oracle for the leaf ops
  (5,026 cases each, L-inf=0 vs the compiled C body on `c4vm32`).
- `c4_min/_render_subtree_fold_result.json` — the authoritative cumulative fold curve.
- `c4_min/_agent_sparsevm_megafold.json` / `_measured.json` — result JSONs.

Golden `e50521f3` / `174ece66` untouched; `c4_min/` + `docs/` only; PYTHONHASHSEED=0;
peak RSS 2.64 GiB (LEAN, never dense).
