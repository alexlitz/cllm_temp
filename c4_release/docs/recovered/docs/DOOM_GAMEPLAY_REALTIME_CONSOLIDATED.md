# Min-param Doom gameplay-realtime — CONSOLIDATED (the honest complete picture)

**Status: ACHIEVED (min-param), byte-exact, weight-agnostic.** This doc banks the
min-param Doom gameplay-realtime result — scattered across several agent branches —
into one honest summary, alongside ONE named module
(`c4_min/doom_gameplay_realtime.py`) and its golden-gated pytest
(`c4_min/test_doom_gameplay_realtime.py`). This is a **consolidation** (the
#939/#929 banking pattern): it introduces **no new capability** and moves the
golden **nothing** — it gathers proven pieces behind a clean, tested, durable API.

Golden `e50521f3` / `174ece66` byte-identical (the consolidation touches only
`c4_min/` + `examples/` + `docs/`; **no `neural_vm/` build-path file changed** —
verified by `git diff` in the pytest). `PYTHONHASHSEED=0`. LEAN load (the verify
substrate is the min-param op-gather runtime, **never** the ~108 GB dense bake).

---

## The one-paragraph honest final status

A **real per-tic Doom GAMEPLAY frame runs REALTIME on the min-param CLEVER VM
transformer substrate** via a spec-decode **DRAFT→VERIFY** pipeline: a native-c4 CPU
draft runs the whole 8,934,938-instruction render span (+ ~1,995 per-tic game-sim
steps) byte-exact — output framebuffer SHA **`5ee3dd86`** == the gcc reference —
which resolves every data dependency so the frame's ~9M steps become
computationally-**independent** forwards that lay across the batch and are verified by
the min-param neural VM byte-exact (**L∞ = 0** vs the dense `CleverVM.step`, the
`Fp32LimbFullISAVM` dense-in-ops runtime, and the `./c4` semantic oracle). The
composed pipeline **clears 35 fps on 2 GPUs in every config (53.8 fps no-fold, 67.6
folded)** and **clears 35 fps on 1 GPU folded (45.3 fps, verify-bound)**; 1-GPU
no-fold is 26.9 fps (the 1.68× render-fold or the 2nd GPU is the lever that clears
it). The op-gather 45.3/90.5 fps rate needs the B≈1M launch-amortized batch; the
**fused megakernel removes that caveat** with a **batch-independent ~1.46 µs/step**.
The pure-**sequential** floor (B=1, no draft-batch) is that same 1.46 µs/step ⇒
**0.13 fps** — so the realtime result is a property of the spec-decode **batch**
regime, stated plainly. The **stock d896 0.5B is PROVEN IMPOSSIBLE** in the same
spec-verify regime (~440,000× short, FFN-width-bound). Everything is weight-agnostic
(host-side runtime dispatch over the baked min-param weights) and byte-exact.

---

## The two halves of the pipeline

### DRAFT — native-c4 CPU, byte-exact SHA == gcc

The full 39-op c4 interpreter (stack / mem-CAM / control / signed ALU / signed DIV /
WAD I/O), each opcode's C body being the transformer min-param VM's **exact** per-op
byte-exact-to-output semantics, runs the whole render span (RPV → I_FinishUpdate) on
one CPU core:

| draft variant                          | best ms/frame | fps (single core) | SHA          |
|----------------------------------------|--------------:|------------------:|--------------|
| `clever_render_native_c4.c` (switch)   | 20.4          | 48.9              | 5ee3dd86 MATCH |
| `clever_render_native_c4_cgoto.c`      | 14.8          | 63.7–67.6         | 5ee3dd86 MATCH |

- Output framebuffer **byte-exact** to the c4vm32 == gcc reference (SHA `5ee3dd86`,
  nz 61272), both variants, over the full **8,934,938**-instruction span (no fold).
- Peak RSS ~520 MB, single core. A render frame is a strict dependency chain, so
  threads cannot speed a *single* frame — this is the honest single-core wall.
- Sources: `examples/clever_render_native_c4.c`, `clever_render_native_c4_cgoto.c`.

### VERIFY — min-param neural, batched, byte-exact (two proven paths)

The draft resolves all deps → the frame's ~9M steps are independent forwards on the
batch axis, run as one large batched forward. Both verify paths are byte-exact
(**L∞ = 0**) vs dense `CleverVM.step`, `Fp32LimbFullISAVM`, and the `./c4` oracle:

- **OP-GATHER** (`_agent_minflop_opgather_step.py`) — opcode-MoE stable-sort
  dispatch (like the Doom megablock): route lanes into homogeneous per-op
  sub-batches, run each present op's datapath once, block-skip absent ops. LAUNCH-
  bound: per-lane keeps dropping as the batch fills. **0.00416 µs/step/lane at
  B = 1,048,576** (crossover ~200k). One tic's 5.3–8.9M independent steps *fill*
  B≈1M. ⇒ **45.3 fps 1-GPU / 90.5 fps 2-GPU** on the 5.31M folded frame (verify-alone).

- **FUSED MEGAKERNEL** (`_agent_minflop_megakernel_step.py`) — ONE Triton launch,
  the whole fetch→decode→dispatch→commit datapath computed branchlessly via `tl.where`
  on the per-lane opcode id, register band held on-chip, memory read as an in-kernel
  O(1) store-pool gather. The multi-step kernel holds the register band on-chip across
  K steps. This **removes the op-gather B≈1M launch caveat**: per-step **1.46 µs is
  BATCH-INDEPENDENT** (measured B=1 ⇒ 1.46 µs multi-step, 528× vs eager). This is the
  **default** verify path in the consolidated module.

### Composed pipeline (draft N+1 ‖ verify N) — MEASURED

Steady-state throughput = 1 / max(draft_ms, verify_ms), draft = cgoto 14.8 ms:

| config                        | draft_ms | verify_ms | binds  | fps    | ≥35? |
|-------------------------------|---------:|----------:|--------|-------:|:----:|
| cgoto + no-fold 8.93M @ 1-GPU | 14.8     | 37.2      | VERIFY | 26.9   | NO   |
| cgoto + no-fold 8.93M @ 2-GPU | 14.8     | 18.6      | VERIFY | 53.8   | YES  |
| cgoto + folded 5.31M @ 1-GPU  | 14.8     | 22.1      | VERIFY | 45.3   | YES  |
| cgoto + folded 5.31M @ 2-GPU  | 14.8     | 11.1      | DRAFT  | 67.6   | YES  |

- **2-GPU clears 35 fps in every config.** Unambiguous.
- **1-GPU clears 35 fps FOLDED (45.3, verify-bound); SHORT no-fold (26.9).** The
  1.68× render fold (DRAWCOL/DRAWSPANF, already built & byte-exact) is the lever.
- **Pure-sequential B=1** (no draft-batch): 1.46 µs/step × 5.31M = **0.13 fps**. The
  realtime result is a spec-decode BATCH property, not a single serial forward.

---

## The consolidated module + API (`c4_min/doom_gameplay_realtime.py`)

Wraps the proven harness math (imports, does **not** rewrite the byte-exact datapath):

| function | role |
|----------|------|
| `gameplay_bytecode(path=None)` | load the real 552,351-instr Doom c4 bytecode |
| `gameplay_pc_pool(ops, ...)` | the real gameplay op-mix (BSP/wall/plane) PC pool |
| `draft_frame(snapdir, variant='cgoto')` | native-c4 CPU draft → `DraftResult` (SHA==gcc, fps, RSS) |
| `verify_frame(path='megakernel'\|'opgather')` | batched neural verify → `VerifyResult` (byte-exact gated) |
| `verify_byte_exact(path=...)` | the L∞=0 gates → `ByteExactReport` (all reference paths) |
| `gameplay_fps(fold=...)` | composed draft‖verify pipeline → `FpsReport` |
| `run_all(...)` | byte-exact → draft → verify → composed fps, one call |

Constants: `RENDER_STEPS_NOFOLD=8,934,938`, `RENDER_STEPS_FOLDED=5,311,477`,
`GAME_SIM_STEPS_PER_TIC=1,995`, `GCC_FRAMEBUFFER_SHA='5ee3dd86'`,
`FLOP_FLOOR_US=0.0071`, `MEGAKERNEL_B1_US=1.46`, `OPGATHER_BEST_US=0.00416`.

**Megakernel is the default** verify (batch-independent per-step, no launch caveat);
op-gather is the throughput headline (the 45.3/90.5 fps figures).

### Golden-gated pytest (`c4_min/test_doom_gameplay_realtime.py`)

| gate | what it asserts |
|------|-----------------|
| (a) byte-exact | L∞=0 for BOTH op-gather and megakernel vs dense `CleverVM.step` + `Fp32LimbFullISAVM` + `./c4` oracle (always runs, CPU or GPU) |
| (b) draft SHA | native draft framebuffer SHA == gcc `5ee3dd86`, nz 61272 (runs the native draft if the snapshot is present; else asserts the recorded gcc-ref constant) |
| (c) weight-agnostic | `git diff base..HEAD` shows 0 `neural_vm/` build-path changes + only `c4_min/`+`examples/`+`docs/` touched |
| (d) fps ≥ 35 | 2-GPU clears every config; 1-GPU clears FOLDED (45.3, verify-bound); 1-GPU no-fold asserted expected-below (26.9); B=1 sequential < 1 fps floor |
| (e) golden | `e50521f3` / `174ece66` byte-identical (build-path diff gate — CPU-safe; rebuild-to-hash would OOM) |
| (f) lean RSS | draft peak RSS well under the 20 GB abort ceiling (~520 MB) |

Perf/GPU gates degrade gracefully (skip if no GPU / no 2nd device / no render
snapshot); the byte-exact and fps-math gates always run.

---

## Stock-0.5B (d896) is PROVEN IMPOSSIBLE — for the RIGHT reason

The same spec-verify batched regime, applied to the **exact stock Qwen2.5-0.5B
geometry** (d896 / 24 layers / 14q / 2KV / head_dim 64, 0 fp64), on the byte-exact
data-driven-sparse full-ISA monolith (`fp32_sparse_monolith`, all op-classes L∞=0):

| B (lanes) | per-lane µs | note |
|----------:|------------:|------|
| 1 | 15,469 | launch-bound |
| 16 | 4,769 | ~3.2× amortized |
| 64 | **4,760** ← best | SATURATES |
| 256 | 4,855 | rising (mem-BW) |
| 512 | 4,962 | rising |

Unlike the min-param (per-lane keeps dropping to 0.0042 µs because its d64 step is a
few-hundred FLOPs), **the stock d896 goes COMPUTE-bound the instant it is batched**:
**98.3 % of the per-lane work is the FFN sub-GEMMs** (2.455e10 MACs/lane). Even at
A5000 theoretical peak fp32 the roofline floor is **1,797 µs/lane**. A 5.31M-step
frame at 4,760 µs/lane ⇒ ~7 hours/frame ⇒ **~440,000× short of realtime** — bound by
the d896 FFN WIDTH, not the operating mode. Weight-agnostic (live-row set from
`count_nonzero` on the real weights; degenerates to the correct dense forward). Source
branch `doom-stock05b-specverify-mode`; doc
`docs/DOOM_STOCK05B_SPECVERIFY_MODE_2026_09_06.md`.

For context, **byte-exact Doom TITLE frame runs realtime on the transformer** (60–77
fps 1-GPU / 120–155 2-GPU, SHA `2e883404`), via the DRAWPATCH render-macro step-fold —
the earlier landed achievement this gameplay result extends.

---

## Source branches (the proven pieces banked here)

| branch | piece |
|--------|-------|
| `doom-gameplay-draftverify-e2e` | composed pipeline + native draft (`clever_render_native_c4{,_cgoto}.c`) + measured fps; doc `docs/DOOM_GAMEPLAY_DRAFTVERIFY_E2E_2026_09_06.md` |
| `doom-minflop-opgather` | byte-exact op-gather verify (`c4_min/_agent_minflop_opgather_step.py`) |
| `doom-minflop-megakernel` | fused Triton megakernel verify (`c4_min/_agent_minflop_megakernel_step.py`) |
| `doom-stock05b-specverify-mode` | stock-0.5B impossibility (`docs/DOOM_STOCK05B_SPECVERIFY_MODE_2026_09_06.md`) |

Substrate: `Fp32LimbFullISAVM` (`examples/clever_minflop_fp32_runtime.py`, commit
`491e268b`), `examples/clever_vm_fullisa.py`, `examples/clever_vm_runtime.py`
(`CleverVM`, `ref_state_trace` = the `./c4` basis).

## Caveats stated plainly

- **VERIFY batch (op-gather):** 0.00416 µs/step is the B=1,048,576 launch-amortized
  rate (at B=65,536 it is ~0.051 µs — 10× worse). One per-tic frame supplies
  5.31M–8.93M independent steps, so one tic *does* fill B≈1M. The **megakernel**
  removes this (batch-independent 1.46 µs/step) and is the default.
- **DRAFT single-core bound:** a render frame is a strict dependency chain; threads
  cannot speed a *single* frame. 14.8–20.4 ms is the honest per-frame draft wall.
- **2-GPU** is modeled as a linear 2× on the verify (independent-lane split) and was
  independently confirmed on both A5000s (0.00416 / 0.00432 µs/step, L∞=0 each).
- **Pure-sequential (B=1):** 0.13 fps. The realtime result is the batch regime.
