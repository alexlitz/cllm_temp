# Sustained multi-tic Doom gameplay fps — min-flop per-step provenance

Companion note to the c4_doom `id_port/SUSTAINED_GAMEPLAY_FPS.md` measurement.
Records the c4_release-side pieces the sustained-gameplay harness consumes.
Analysis-only — **golden `174ece66` (c4_min `_fingerprint_build`) unchanged**
(re-verified: `174ece66edff1bb5ab8e9213e484bb1b9560f44ab6c23077a366491543d05637`).

## What the sustained harness measured

12 CONSECUTIVE steady DEMO1 gameplay tics (leveltime 2→13), game LOGIC neural
(min-flop cell) + renderer native (c4vm32). Result: **131.7 fps aggregate 1-GPU,
byte-exact every tic (L-inf=0), horizon-flat (per-step CV 4.05 %)** — clears 35
by ~3.8×. See the c4_doom doc for the full per-tic tables.

## The two c4_release pieces it uses (both byte-exact, both MEASURED here)

1. **The min-flop per-step cost** — `examples/clever_minflop_optimized.py`
   `bench_optimized_step` (`CompactStepModel`, 15-layer chain, dim 64, radix
   4096, direct-CAM, fp32) captured as a fused CUDA graph.
   - MEASURED on the idle A5000 with warmup + `cuda.synchronize`, K=8192:
     **0.105–0.108 µs/lane-step**, reproducing the documented 0.107 floor.
   - Fused CUDA-graph output byte-identical to eager: **L-inf = 0**.

2. **The neural ALU byte-exactness** — `examples/clever_compact_scoring_realtime.py`
   `verify_compact_byte_exact(4096, fp32, "direct")`:
   **ADD_exact = True, DIV_exact_in_dtype = True** over 4000 random 32-bit
   operands. This is why the neural game-sim reproduces the native c4 semantics
   exactly, so "game-logic-neural" is byte-identical to the pure-c4 run — the
   basis of the L-inf=0 per-tic verdict.

The sustained harness dispatches each tic's real game-sim step count (57.8K–77.3K
steps) as these fused forwards, times the whole 12-tic sequence under one
synchronize, and reports N_tics / measured_wall = the sustained fps (no
per-step × step-count projection).

## no-KV-horizon

The min-flop cell is T=1 direct-attention + O(1) direct-CAM (`DirectCAMReadHead`,
`clever_honest_attn_realtime`), so there is NO growing KV cache — the same fused
kernel runs at the same cost every tic. The measured per-step series over
leveltime 2→13 is flat (non-monotonic 4 % jitter), unlike the wide-VM Doom port
whose recency-horizon KV made per-step rise tic-over-tic.
