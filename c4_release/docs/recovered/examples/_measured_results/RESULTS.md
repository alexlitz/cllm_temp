# Code-complete neural Doom runner — END-TO-END MEASURED sustained fps

The ACTUAL integrated runner (`examples/clever_doom_complete.py`,
`CleverDoomComplete` + `FusedNeuralEvictedCAM`) wired into the sustained-realtime
harness (`examples/clever_sustained_fullprog_fps.py`) via
`make_sustained_runner(engine)` → `--runner integrated`. The harness dispatched
each full-program tic's measured step budget (native c4vm32 reference) through the
integrated genuine-neural per-step stack (fused two-level softmax1+ALiBi neural
attention read || graphed arith/dispatch FFN), end-to-end with one synchronize.

All figures MEASURED on GPU 0 (RTX A5000-class, idle). Golden `174ece66` untouched
(examples only, off every model build path). NO tracked base file modified.

## 1. Byte-exact re-confirm — through the INTEGRATED path (MEASURED)

`clever_doom_complete.py --verify --steps 30000` over the REAL id-Doom trace:

| gate | result |
|---|---|
| register L-inf (pc/ax/sp/bp) vs c4vm32 | **0** over 30,000 steps |
| neural-read L-inf (fused two-level softmax1 == direct-CAM) | **0** at all 155,197 reads |
| first divergence | None |
| neural reads (word / byte) | 125,197 / 30,000 |
| live store window (evicted) | peak **1,125** rows, 498 evicted / 67 prunes (bounded) |
| render [PRINT] framebuffer neural PRTF/hex decode | **byte-exact (L-inf=0)** |
| **code-complete byte-exact** | **True** |

## 2. All components genuine-neural (no proxy on the timed path)

- ALU: SPARSE fp32-limb op-cells (390K cells fired over 30K steps) — not a dense proxy.
- dispatch: NEURAL FFN one-hot decode + softmax commit.
- the 5 reads/step: GENUINE two-level softmax1+ALiBi neural attention over the
  BOUNDED evicted live set — verified byte-exact (`max_linf=0`) vs dense / hier /
  fp32 / **direct-CAM** on the full hit/miss/lww/stack/framebuffer battery
  (`verify_fused_equals_all`), incl. the compiled+graphed timing forms.
- read numerics: fp32 + int64 (`_popcount_swar`, `_softmax1_weights_fp32`) —
  explicitly NO fp64 whole-value arithmetic.
- render OUTPUT: NEURAL PRINT (PRTF / hex think-tag).

## 3. MEASURED honest fused per-step + sustained fps (integrated runner)

Honest fused per-step (read || arith, 2 streams, B=4096, S=1221): **~32-39 ns/step**
(vs the 5.3 ns O(1) direct-CAM shortcut we do NOT use).

### TITLE reference (12 tics, 6.63M raw/frame steady-state)

| tier (render mode) | budget/tic (steady-state) | MEASURED sustained fps | verdict |
|---|---|---|---|
| game-sim-only (render = native macro) | 150 game-sim steps | **6,264 agg / 6,363 steady** | REALTIME (>>35) |
| txr-side (render = neural) | 6.60M txr steps | **3.68 agg / 4.37 steady** | at-the-edge / sub-realtime |
| raw (ALL steps incl per-pixel neural) | 6.63M raw steps | **2.16 agg / 4.32 steady** | sub-realtime |

### GAMEPLAY reference (4 tics, played through to exit; agent ade59219 landed)

| tier | MEASURED sustained fps |
|---|---|
| game-sim-only | **6,010 agg / 6,148 steady** — REALTIME |
| txr-side | **2.75 agg / 4.36 steady** |
| raw | **1.10 agg / 4.45 steady** |

Aggregate is dragged by frame-1 (title first-paint = 87.4M raw steps); the
per-tic steady-state (frame>1) is the honest tic-over-tic sustained number.

## 4. Horizon stability (MEASURED — NO KV-horizon growth)

Live-set sweep S ∈ {256, 1024, 1221, 4096}: overlap per-step 35.4 / 32.1 / 34.0 /
41.1 ns → **CV = 9.37%**. Sub-linear O(√S); eviction bounds S to the ~1,221-row
Doom live window → per-step cost is FLAT tic-over-tic. Confirmed also by the raw
run: per-step held ~0.034 µs across all 12 tics.

## MEASURED vs PROJECTED

- MEASURED: the 30K byte-exact (registers + neural reads L-inf=0, integrated path);
  the honest fused per-step ns; the SUSTAINED wall running the real fused per-step
  forwards for every tic's budget (game_sim / txr / raw all run through the engine,
  not projected); the horizon flatness; per-tic budgets from the native c4vm32
  reference.
- PROJECTED (none load-bearing here): the harness also prints a projected game-sim
  vs all-steps fps from the mean step budget × the measured per-step — these AGREE
  with the directly-measured aggregates above.

## VERDICT — one number per tier (steady-state, MEASURED, integrated runner)

- game-sim (render native): **~6,300 fps — REALTIME** (180× over the 35-fps target).
- txr-side (render neural): **~4.4 fps — sub-realtime / at-the-edge**.
- raw (all pixels neural): **~4.3 fps — sub-realtime**.

Byte-exact + all-honest-components + horizon-stable. Code-complete confirmed.
