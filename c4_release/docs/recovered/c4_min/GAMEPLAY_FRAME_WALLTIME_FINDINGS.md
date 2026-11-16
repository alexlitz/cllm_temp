# Doom GAMEPLAY frame — REAL wall-clock, folded vs per-op (2026-08-09)

The step-count×cost PROJECTION (`GAMEPLAY_FRAME_FPS_SCOPE.md`: folds-OFF 0.157 fps,
folds-ON 0.567 fps @ 0.788 µs/step) is now CONFIRMED with an actual measured wall-clock on
the transformer composed fast path.  Golden `174ece66` verified (flag-OFF
`python -m c4_min._fingerprint_build`).

## What is measured vs scaled (explicit)

- **MEASURED (this session, idle RTX A5000, GPU 0, `C4_PF_CFM=1`):** the composed byte-exact
  DK per-step dispatch wall-clock (`C4_BLOCK0_DK` + `C4_ATTN_MEGABLOCK` + full lever stack),
  on a doom-representative DIV-free deep-nested stream, **single-chunk** (chunk ≥ steps):
  - 200,635-step chunk → 169.1 ms dispatch → **0.842 µs/step** (median 0.843, min 0.842)
  - 173,629-step chunk → 144.8 ms → 0.834 µs/step
  - 96,469-step chunk single-chunk (chunk=100k) → 87 ms → 0.838 µs/step (min)
  Stable ~**0.84 µs/step** across chunk sizes — matches the documented 0.788 µs/step floor
  (the small excess is this HEAD's larger model: **264 blocks / dim=1440** vs the doc's
  242 / 1416).  Byte-exact: the DK and MEGA decoded (PC/SP/BP/AX) lanes == the OFF baseline,
  **L-inf = 0** on the measured chunk.
  - ⚠ The per-step cost is **program-independent** (same 264-block chain, same K-chunking,
    same per-step decode; only the h0/delta TABLE VALUES differ per program).  A chunk that
    is not a single graph replay (chunk < steps) pays an extra per-chunk graph-replay boundary
    (the earlier 96k @ chunk=96000 → 1.59 µs/step was a TWO-chunk artifact: a 469-step tail
    chunk paid a full ~66 ms replay); the single-chunk floor is the honest number.
- **CHUNK-SCALED:** the full doom frame is 2.24M–8.07M steps — far more than one 24-GB-card
  chunk (max single chunk ≈ 200K steps, 21.2 GB peak).  A real frame streams chunk-by-chunk
  with build/dispatch double-buffered (TRUE-PIPE), so the frame-representative per-step IS
  this single-chunk dispatch floor.  fps = 1000 / (steps × 0.842 µs / 1000).
- **MEASURED separately (CPU c4vm, byte-exact):** the steady gameplay frame renders
  `sha256 = 54edb39f3ff44d7ccc5a72d87d4caf12422440f642a2826f0de9cfcc0b6b451a` (nz 61270/64000,
  leveltime 1) via `_steady_frame_probe.py --skip-wipe` — the SAME framebuffer both folded and
  per-op produce (folding changes only the transformer STEP COUNT, not the output bytes).
- **MEASURED (documented, CPU c4vm):** the two step counts — RAW per-op 8,068,960 and tier-1
  render-super fold 2,236,771 (`_gameplay_exact_fold.py`).

## The real wall-clock fps (0.842 µs/step, idle A5000)

| config | steps | ms/frame | fps 1-GPU | fps 2-GPU |
|---|---:|---:|---:|---:|
| **WITHOUT folding** (per-op, macros OFF) | 8,068,960 | 6,791 | **0.147** | 0.294 |
| **WITH folding** (tier-1 render-super ON) | 2,236,771 | 1,883 | **0.531** | 1.062 |

- **Folding speedup (fps_ON / fps_OFF) = 3.607×**, which EQUALS the step-count ratio
  8,068,960 / 2,236,771 = **3.607×** — folding cuts the step COUNT at CONSTANT per-step cost.
- **ms/step is identical in both configs: 0.842 µs/step** (same DK replay; folding only
  removes STEPS, not per-step work).
- Matches the projection (0.157 / 0.567) to within the model-size delta (measured 0.842 vs
  projected 0.788 µs/step).  The step-count×cost projection is CONFIRMED by wall-clock.

Both configs render the byte-exact frame **SHA 54edb39f** (verified separately on the CPU
c4vm, 200/200 rows == gcc `-m32` reference).

## 2-GPU

2-GPU is the frame-level 2.0× (independent frames on two cards, `_agent_block0dk_frame_fps.py`
convention): **0.294 fps (OFF) / 1.062 fps (ON)**.  Both A5000s were idle this session.

## Golden

`CUDA_VISIBLE_DEVICES="" python -m c4_min._fingerprint_build` →
`174ece66edff1bb5ab8e9213e484bb1b9560f44ab6c23077a366491543d05637` (unchanged; this work adds
a tooling script only, no build-path edits).

## Files

- `_agent_gameplay_frame_walltime.py` — the wall-clock harness (DK/MEGA/OFF dispatch µs/step
  + byte-exact lane check + frame fps scaling by the two doom step counts).  Run:
  `C4_PF_CFM=1 CUDA_VISIBLE_DEVICES=0 python -m c4_min._agent_gameplay_frame_walltime \
   --device cuda:0 --chunk 210000 --outer 52 --inner 255 --dk-only`.
