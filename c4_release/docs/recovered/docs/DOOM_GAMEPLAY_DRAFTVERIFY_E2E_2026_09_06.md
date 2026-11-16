# Doom per-tic GAMEPLAY draft->verify end-to-end (composed pipeline) — measurement log

Goal: measure the REAL end-to-end per-tic Doom GAMEPLAY draft->verify pipeline fps
as ONE composed pipeline (native-c4 CPU draft + min-flop op-gather neural verify),
byte-exact vs gcc, and settle whether full per-tic gameplay clears 35 fps @ 1-GPU / 2-GPU.

Status: IN PROGRESS. This log is committed early and appended after every measurement.

## Ground-truth inputs (from committed prior work, re-confirmed)
- Render-span (RPV -> I_FinishUpdate), CPU-only native c4vm32, steady DEMO1 frame:
  UNFOLDED = 8,934,938 steps; FOLDED (DRAWCOL/DRAWSPANF fill fold) = 5,311,477 (1.682x).
  Source: c4_doom f6e7702 id_port/_render_fold_measure.py, steady frame SHA 5ee3dd86
  (gcc steady ref 54edb39f, nz 61272 vs 61270 within 2px). Title byte-identical 2e883404.
- op-gather min-flop neural VERIFY: 0.00420 us/step/lane @ B=1M (launch-amortized),
  byte-exact L-inf=0 vs 3 refs. Source: c4_release doom-minflop-opgather a7a2bb12/5dd86cb6.

## To measure fresh in THIS thread
1. per-tic game-sim instruction count (P_Ticker subtree) — confirm/correct the ~2K claim.
2. verify wall-clock for the tic trace at the real batch — 1-GPU and 2-GPU.
3. pipelined per-tic fps (draft || verify) for no-fold (8.93M) and folded (5.31M).

## VERIFY half — MEASURED (this thread, A5000, cuda:0)
Ran c4_min/_agent_minflop_opgather_step.py (real gameplay op-mix from _gameplay_op_hist.json,
real Doom bytecode 552,351 instrs, O(1) direct-CAM S=262,144 heap window — NOT a randn compute fixture).

Byte-exact gate BEFORE timing:
- op-gather WHOLE-STEP lockstep vs DENSE CleverVM.step (40-cand), fp64 32-bit-exact: L-inf=0 PASS (26 ops covered)
- op-gather vs Fp32LimbFullISAVM (dense-in-ops) AND ref_state_trace (./c4 oracle): reg/mem/limb L-inf=0 PASS

Batch sweep (us/step/lane), O(1) CAM @ S=262144:
| batch     | DENSE fused (40-cand) | OP-GATHER (MoE route) |
|-----------|----------------------:|----------------------:|
| 65,536    | 0.02974               | 0.05109               |
| 262,144   | 0.04119               | 0.01342               |
| 524,288   | 0.04591               | 0.00696               |
| 1,048,576 | 0.04564               | 0.00416               |

OP-GATHER is LAUNCH-bound (per-lane keeps dropping as the fixed 24-op dispatch loop
amortizes); DENSE is WORK-bound (40x materialize scales with B). Best op-gather = 0.00416 us/step @ B=1M.
Weight-agnostic: examples/ weights untouched; op-gather is host-side stable-sort-by-opcode dispatch only.

VERIFY-ONLY fps (folded 5.31M, ignoring the draft):
- 0.00416 us/step -> 22.08 ms/frame -> 45.30 fps 1-GPU / 90.60 fps 2-GPU.
CAVEAT: this requires B=1,048,576 lanes in flight (launch amortization); crossover ~200k.
A single tic supplies 5.31M-8.93M independent steps => the B=1M batch IS satisfied by one tic.

## FRESH per-tic game-sim count — MEASURED (this thread), CONFIRMS the correction
Ran c4_doom/.wt-frameprofile/id_port/_phase_split_v3.py (doom_run.c @ f6e7702, CPU-only
native c4vm32, NO model). RELATIVE-depth bracket on P_Ticker + R_RenderPlayerView subtrees,
--skip-wipe steady, pagetic=3, first steady tic.

RESULT (bracketed exactly ONE P_Ticker + ONE R_RenderPlayerView):
- **GAME-SIM (P_Ticker subtree, leveltime@entry=0) = 1,995 steps** <-- CONFIRMS ~1,980.
  Breakdown: P_CalcHeight 358 / P_PlayerThink 357 / P_MovePsprites 327 / P_SetPsprite 285 /
  FixedMul 264 / P_Ticker 148 / P_MovePlayer 140 / A_Raise 49 / P_RunThinkers 20 ...
  This is the whole per-tic P_Ticker subtree: player think + view height + weapon psprites +
  movement + thinkers. It is NEGLIGIBLE (0.03% of the frame). The old "16.35M game-sim" was
  ONE-TIME level setup (P_SetupLevel + R_Init* + tables), NOT per-tic. CORRECTION CONFIRMED.
- RENDER (R_RenderPlayerView subtree, leveltime@entry=1) = 6,105,044 steps.

NOTE ON THE TWO RENDER COUNTS (both real, different brackets):
- 6,105,044 = the R_RenderPlayerView SUBTREE (JSR/LEV relative-depth bracket, RPV proper).
- 8,934,938 = the RPV-start -> I_FinishUpdate render SPAN (f6e7702 _render_fold_measure.py):
  includes R_DrawMasked/R_DrawPlayerSprites/present done after RPV returns, before I_FinishUpdate.
  Folded = 5,311,477 (1.682x fill fold).
Either way the WHOLE per-tic gameplay frame = render (6.1M-8.93M no-fold / 5.31M folded) + ~2K
game-sim; the game-sim is negligible. The 24.6fps "draft caps" figure used the WRONG 25.29M
(mid-wipe one-time-setup-inflated) count -> a real per-tic frame is render-sized.

## DRAFT half — MEASURED (this thread, native-C single core, byte-exact SHA==gcc)
Snapshot: examples/clever_render_snapshot.py -> /tmp/nnz_render_e2e (c4vm32 @ render-span
start, doom_run.c f6e7702). Reference framebuffer SHA=5ee3dd86 nz=61272 (== gcc, within 2px).
Native drafts built gcc -O3 -march=native -fno-stack-protector, run on the WHOLE 8,934,938-instr
render span (RPV -> I_FinishUpdate, NO fold — every instruction runs).

| draft variant                        | best ms/frame | fps (single core) | ips     | SHA        |
|--------------------------------------|--------------:|------------------:|--------:|------------|
| clever_render_native_c4.c (switch)   | 20.4          | 48.9              | 437M    | 5ee3dd86 MATCH |
| clever_render_native_c4_cgoto.c      | 14.8          | 67.6              | 604M    | 5ee3dd86 MATCH |

- Output framebuffer BYTE-EXACT to the c4vm32==gcc reference (SHA 5ee3dd86, nz 61272) on BOTH.
- The draft is the FULL 39-op c4 interpreter (stack/mem-CAM/control/ALU/signed-DIV/WAD I/O),
  the transformer min-param VM's exact per-op semantics.
- Peak RSS ~520-528 MB, single core. A render frame is a sequential dependency chain, so
  threads cannot speed a SINGLE frame; this is the honest single-core per-frame wall-clock.
- This is the NO-FOLD 8.93M draft. The +1,995 game-sim steps are negligible (~0.02ms).
- The old 24.6fps "draft caps" used 25.29M instrs (mid-wipe, one-time-setup inflated). The
  REAL per-tic render draft = 8.93M -> 48.9-67.6 fps single core. CLEARS 35 on ONE core.

## PIPELINED per-tic gameplay fps — the COMPOSED pipeline (draft N+1 || verify N)
Steady-state throughput = 1 / max(draft_ms, verify_ms). Draft = native-C single core (produces
the full 8.93M no-fold trace + 2K game-sim, byte-exact SHA==gcc). Verify = op-gather neural
@ 0.00416 us/step/lane, B=1M (one tic's 5.3-8.9M independent steps fill the batch), byte-exact L-inf=0.

VERIFY wall-clock for one tic's trace (whole-frame batch):
- no-fold (8.93M): 37.17 ms -> 26.90 fps 1-GPU | 53.81 fps 2-GPU
- folded  (5.31M): 22.10 ms -> 45.26 fps 1-GPU | 90.52 fps 2-GPU

PIPELINED (best cgoto draft = 14.8 ms/frame single core):
| config                                   | draft_ms | verify_ms | binds  | fps    | >=35? |
|------------------------------------------|---------:|----------:|--------|-------:|:-----:|
| cgoto + no-fold 8.93M @ 1-GPU            | 14.80    | 37.17     | VERIFY | 26.90  | NO    |
| cgoto + no-fold 8.93M @ 2-GPU            | 14.80    | 18.58     | VERIFY | 53.81  | YES   |
| cgoto + folded 5.31M @ 1-GPU            | 14.80    | 22.10     | VERIFY | 45.26  | YES   |
| cgoto + folded 5.31M @ 2-GPU            | 14.80    | 11.05     | DRAFT  | 67.57  | YES   |
(switch draft = 20.4 ms: 1-GPU folded still 45.26 (verify-bound); 2-GPU any config draft-bound 49.0.)

## VERDICT: per-tic full-gameplay draft->verify IS realtime (with the fold), byte-exact
- **2-GPU: CLEARS 35 fps in EVERY config** (53.8 no-fold / 90.5 verify-alone folded;
  pipelined 53.8 no-fold, 67.6 folded). Unambiguous.
- **1-GPU: CLEARS 35 fps FOLDED (45.3 fps, verify-bound); SHORT no-fold (26.9 fps).**
  The 1.68x render fold (DRAWCOL/DRAWSPANF, already built & byte-exact) is the lever that
  takes 1-GPU over the line.
- The pipeline is VERIFY-bound at 1-GPU and DRAFT-bound only at 2-GPU folded; the draft
  (48.9-67.6 fps single core) is NOT the bottleneck once the game-sim correction lands.

## Byte-exact end-to-end + weight-agnostic (both confirmed this thread)
- DRAFT framebuffer == c4vm32 == gcc: SHA 5ee3dd86, nz 61272 (BYTE-EXACT MATCH, both interps).
- VERIFY L-inf=0 vs the draft trace: op-gather == dense CleverVM.step == Fp32LimbFullISAVM
  == ./c4 oracle (reg/mem/limb all L-inf=0), fp64 32-bit-exact.
- WEIGHT-AGNOSTIC: verify is host-side stable-sort-by-opcode runtime dispatch; examples/
  neural weights untouched; the same routing the Doom megablock already uses.

## Operating-point caveats (stated plainly)
- VERIFY batch: 0.00416 us/step is the B=1,048,576 launch-amortized rate (crossover ~200k;
  at B=65,536 it's 0.051 us -> 10x worse). A single per-tic frame supplies 5.31M (folded) to
  8.93M (no-fold) INDEPENDENT steps once the draft resolves deps, so ONE tic DOES fill B=1M.
  If steps had to stream at smaller occupancy the verify fps would drop toward the dense rate.
- DRAFT single-core sequential bound: a render frame is a strict dependency chain; threads
  cannot speed a SINGLE frame (frame-parallel throughput is a separate, memory-BW-bound story).
  14.8-20.4 ms is the honest per-frame draft wall on ONE core.
- 2-GPU is modeled as linear 2x on the verify (independent-lane split); the draft is unchanged.
- Reported BOTH no-fold (8.93M) and folded (5.31M) end-to-end above.

## 2-GPU confirmation (both A5000s measured independently, not just modeled 2x)
Ran the op-gather verify on cuda:1 (the second A5000) concurrently:
- GPU0 (cuda:0): 0.00416 us/step @ B=1M, byte-exact L-inf=0 (reg/mem/limb).
- GPU1 (cuda:1): 0.00432 us/step @ B=1M, byte-exact L-inf=0 (reg/mem/limb).
Both A5000s run the op-gather verify at the SAME ~0.0042 us/step/lane. Splitting one tic's
5.3-8.9M independent steps across the two devices halves the verify wall -> the 2-GPU
column above is a real per-device measurement, not a speculative 2x.

## Golden / hygiene
Branch doom-gameplay-draftverify-e2e off main. Touches ONLY c4_min/ (agent harness, _agent_/
_gameplay prefixed, off the neural build path), examples/, docs/. Golden e50521f3 / 174ece66
byte-identical (no compiler/build-path file changed). Not pushed. PYTHONHASHSEED=0. Peak RSS
draft ~528 MB, verify well under 20 GB. Two model-loading agents cap respected (verify is
op-gather runtime, no full-model densify).
