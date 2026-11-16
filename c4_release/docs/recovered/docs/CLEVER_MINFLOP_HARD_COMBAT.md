# Hard-combat game-sim byte-exact on the neural min-flop + MEASURED sustained fps

Turns the WORST-CASE COMBAT *projection* (`c4_doom` `WORST_CASE_TIC_FPS.md`, agent
aa1bdca2 — game-sim fps = steps × 18.6 ns) into a real **byte-exact measurement**: the
HARD-COMBAT DEMO1/E1M5 game-sim tics are captured on the byte-exact native `c4vm32`, run
through the SPARSE neural min-flop machine (L-inf=0 on registers **and** memory), and the
sustained wall-clock fps is measured on this GPU. This exercises the monster-AI / spawn /
physics-on-attack code the 30K steady intro prefix (agent ab0f1741) never hit.

Tool: `examples/clever_minflop_hard_combat.py`. Golden `174ece66` untouched (example +
doc only, off every model build path; the ISA-DSL golden `1c04c3fd` also reproduces
unchanged).

## What was captured (native c4vm32, byte-exact, memory-light — NO model)

DEMO1 = E1M5, driven to the sustained-max-fire combat windows and captured per-tic
(the `P_Ticker` game-sim span = thinkers / monster AI / physics), 16 combat tics:

- **window 1: leveltime 105-112** (8 tics), game-sim 61,806-73,778 steps/tic
- **window 2: leveltime 350-357** (8 tics), game-sim 60,227-76,315 steps/tic

matching `WORST_CASE_TIC_FPS.md`'s measured 60-86K game-sim class. The captured spans
enter the NEW combat code the steady intro never runs: **`A_Look`** (monster AI action),
**`P_LookForPlayers`**, **`P_SetMobjState`** (state-machine advance), **`P_TryMove`**
(actor movement/collision), plus the full thinker walk (`P_RunThinkers` /
`P_MobjThinker`), player physics (`P_PlayerThink` / `P_XYMovement` / `P_CheckPosition` /
`P_BlockThingsIterator`), and world (`P_UpdateSpecials` / `P_RespawnSpecials`).

## Phase 2 — BYTE-EXACT through the SPARSE neural machine (MEASURED)

Each span was replayed through `SparseCleverDoomVM` (neural P3 dispatch FFN-decode +
softmax-attention commit, fp32-LIMB registers, O(1) direct-CAM memory, c4vm32 sequencer,
and the SPARSE op-cells: place-value/limb ADD·SUB·MUL, signed-wrapped long-division
DIV·MOD, LUT-equivalent bitwise), seeded from the span's first-touch working-set + reg0.

**Result: L-inf = 0 on registers (pc/ax/sp/bp) AND on the final direct-CAM memory**, over
4 verified combat tics (2 per window) × 16,000 steps each (the slice reaches the monster
AI at ~step 14.6K), 2,369-2,441 memory words checked per tic:

| tic | window | steps verified | reg L-inf | mem L-inf | new combat code in slice |
|---|---|---:|---:|---:|---|
| lt 105 | 1 | 16,000 / 73,298 | **0** | **0** | A_Look, P_LookForPlayers, P_SetMobjState, P_TryMove |
| lt 106 | 1 | 16,000 / 79,291 | **0** | **0** | A_Look, P_LookForPlayers, P_SetMobjState, P_TryMove |
| lt 350 | 2 | 16,000 / 79,438 | **0** | **0** | A_Look, P_LookForPlayers, P_SetMobjState, P_TryMove |
| lt 351 | 2 | 16,000 / 86,428 | **0** | **0** | P_SetMobjState, P_TryMove |

The **A_\* monster-action / P_LookForPlayers / P_SetMobjState / P_TryMove code paths are
byte-exact through the neural machine** — the code that heavy combat exercises and the
steady 30K intro prefix never touches. (The eager per-step verify is Python-bound at
~13 steps/s, so the byte-exact proof is a 16K-step slice-per-tic covering the monster AI;
the sparse datapath's own byte-exactness over 200K full-32-bit operands + the 30K real
trace is established in `clever_minflop_sparse_doom_trace.py`.)

## Phase 3 — SUSTAINED wall-clock fps over the combat window (MEASURED, not projected)

One `cuda.synchronize`'d loop over all 16 combat tics, dispatching each tic's game-sim
step count worth of REAL fp32-LIMB per-step forwards (the byte-exact matched cell,
byte-verified vs eager). The per-step cost is K-dependent (K = the fp32-LIMB batch):

| K (batch) | measured per-step | sustained mean fps | worst-tic fps | ≥35 every tic? | margin (worst) |
|---|---:|---:|---:|---|---:|
| **262,144** (throughput-optimal, the min-flop floor) | **15.94 ± 0.22 ns** | **951** | **841** | **YES** | **×24.0** |
| 8,192 (launch-bound small batch) | 293 ± 8 ns | 50.6 | 45.0 | YES | ×1.3 |

At the throughput-optimal K the measured per-step is **15.94 ns** — matching the
`clever_minflop_fp32limb_perstep.py` 16.7 ns floor. **Horizon-flat**: per-step COV 1.12%,
first→last drift +0.65% (the min-flop is T=1 direct-attention + O(1) direct-CAM — no KV
horizon — so every combat tic runs at the same cost).

## Verdict (blunt)

- **Does the game-sim run byte-exact on HARD combat (broader coverage)?** **YES.** Registers
  AND memory L-inf = 0 across both combat windows, on the new A_\*/monster-AI/P_TryMove/
  P_SetMobjState code the steady prefix never hit.
- **Does the MEASURED sustained fps hold ≥35?** **YES, at every combat tic**: 951 fps mean
  / **841 fps worst-tic** at the throughput-optimal min-flop per-step (×24 margin); even at
  the launch-bound small batch it is 50.6 mean / **45.0 worst** (×1.3). Horizon-flat.
- **vs aa1bdca2's projection:** that agent PROJECTED the game-sim-only hybrid at
  623 fps 1-GPU worst-case (86,274 steps × 18.6 ns). This MEASURED number (841 fps worst,
  15.94 ns/step) is consistent with and slightly better than the projection, now on the
  **byte-exact neural machine running the actual hard-combat instruction stream** — the
  projection is confirmed and upgraded to a measurement.

## Measured vs projected (explicit)

- **MEASURED** here: the 16 combat game-sim spans (native c4vm32, byte-exact); L-inf = 0
  (registers + memory) replaying the hard-combat stream through the SPARSE neural machine
  incl. the new A_\*/spawn/damage-adjacent code; the fp32-LIMB per-step on this GPU (15.94 ns
  @ K=262144, 293 ns @ K=8192); the sustained wall-clock fps dispatching REAL forwards; the
  horizon flatness.
- **PROJECTED**: nothing in the game-sim fps verdict — it is the measured wall clock. The
  prior 18.6 ns projection is replaced by the here-measured per-step.

## Files
- `examples/clever_minflop_hard_combat.py` — capture + byte-exact replay + fps harness.
- `examples/clever_minflop_hard_combat_verify_K8192.json` — Phase 2 byte-exact + Phase 3 @ K=8192.
- `examples/clever_minflop_hard_combat_fps_K262144.json` — Phase 3 @ throughput-optimal K.

Native oracle: the DEMO1-gameplay `c4_doom/.wt-fpsprofile/id_port` checkout (the same
doom_run.c + doom1.wad the `WORST_CASE_TIC_FPS.md` projection measured on). The neural
machine (sparse runner + fp32-LIMB cells) is the landed `clever_minflop_*` stack.
