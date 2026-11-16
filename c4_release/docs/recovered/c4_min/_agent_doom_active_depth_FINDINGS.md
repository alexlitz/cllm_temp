# Doom-active FFN-chain depth + occupancy — RE-MEASURED (DIV cascade skipped)

Base `consolidate-0.5b` @ `e28935ba`. GPU: A5000 (24 GB, ~768 GB/s HBM, 6 MB L2).
Model: 242 blocks, recurrent-divmod, dense_kernel. Re-drives df226322's dep tooling
(`_agent_dep_map.py`) on doom's ACTIVE (DIV-free) opcode set, not the static 242-block
chain. Harness: `_agent_doom_active_depth.py`, `_agent_doom_depth_decompose.py`,
`_agent_doom_occupancy.py`, `_agent_doom_skip_byteexact.py`, `_agent_deadchain_count.py`,
`_step_block_skip_verify.py`.

## 1. Active blocks for doom + is the DIV cascade skipped?
- Total blocks 242; **238 dead-FFN** blocks in [cut=1,N).
- **DIV/MOD cascade span = 32 blocks** (`alu-div*`, span [33,64]) — NOT the ~186 the
  brief assumed. Those 32 dead blocks hold 2,178 W_down rows.
- Doom-active carry set (`divfree_carry_blocks`, DIV/MOD ops excluded) = **53 blocks**,
  of which **49 are dead-FFN** (the doom-active dead chain). 29 non-DIV/MOD opcodes;
  their live-block union = 52 blocks.
- **DIV-span dead blocks in the doom carry set = 0** → the DIV cascade is GENUINELY
  DROPPED for doom (the per-op block-skip carries it ONLY on a DIV/MOD step).
- Corpus proof (`_step_block_skip_verify`, ALL BYTE-EXACT, 29 ops): non-DIV/MOD ops
  apply ~28–40× FEWER blocks (add: 38 vs 1210); DIV/MOD apply 212 (5.7× — the cascade
  runs only there). So for doom's DIV-free render frame the cascade is skipped, byte-exact.

## 2. Dependency depth on the DOOM-ACTIVE chain
RAW read→write + WAR + WAW, over the surviving dead blocks (DIV + non-doom dropped):

| chain                         | blocks | waves | max parallel |
|-------------------------------|--------|-------|--------------|
| STATIC FULL (238)             | 238    | 205   | 3            |
| full minus DIV-span only      | 207    | 174   | 3            |
| **DOOM-ACTIVE (49)**          | 49     | **27**| **5**        |

- Static full = **205 waves / max 3** (reproduces df226322 exactly).
- **Doom-active = 27 waves / max parallel 5** — 13% of the static depth (178 waves shed),
  avg 1.85 blocks/wave.
- DECOMPOSITION: the DIV cascade alone contributes only **31 of the 205 waves**. Dropping
  just DIV → 174 (still deep). The 205→27 collapse is from dropping ALL 189 non-doom dead
  blocks, not primarily the DIV cascade. (The brief's premise that the DIV cascade drives
  the 202 depth is wrong; the additive residual across all 238 blocks does.)
- Work volume: doom-active touches 1,269 W_down rows = 21.7% of the full 5,859.

## 3. Occupancy + fps on the doom-active chain (measured, chunk=65536, block_k=64)
`MegaBlockChain.run()` timed as `precomputed_schedule` drives it:

| chain              | blocks | 2k µs/step | fused µs/step | ach GB/s | %HBM* |
|--------------------|--------|------------|---------------|----------|-------|
| **FULL-static**    | 238    | **1.664**  | 1.675         | 96.1     | 12.5% |
| **DOOM-active**    | 49     | **0.488**  | 0.493         | 112.2    | 14.6% |

\* achieved GB/s over the hidden-scratch bytes (92% of total traffic), /768.

- **The 1.116µs/1.724µs mega-chain baseline was measured on the FULL 238-block static
  chain** (dispatch-profile "238 blk" = 1.724µs; here 1.664µs — same number). It was
  NOT the doom-active chain. The `43% HBM` in df226322 §5 is a1796e16's fuller byte
  model (residual+gathers+hidden) — a different accounting from the 12.5% hidden-only
  achieved-BW here; the load-bearing µs/step baseline reconciles precisely.
- **Skipping DIV + non-doom blocks cuts the mega chain 3.41× (1.664 → 0.488 µs/step).**
- Fused-hidden = 2-kernel (byte-exact, L-inf 0); this chain is kernel-efficiency-bound
  (12–15% of peak BW), not BW-bound, so fused-hidden is a no-op at this K.
- VRAM peak: **4.28 GB**.

## 4. Verdict — reclaimable per-step headroom for doom
YES. The static-chain analysis (205 waves / 43% / 1.116µs) wrote off headroom the doom
DIV-free stream never pays. Whole-step (mega + live 0.69 + blk0 0.082 + decode 0.026 =
0.80µs non-chain, from the dispatch profile):

| config       | µs/step | s/frame (358,058) | fps 1-GPU | fps 2-GPU |
|--------------|---------|-------------------|-----------|-----------|
| FULL-static  | 2.462   | 0.8815            | 1.13      | 2.27      |
| DOOM-active  | **1.286**| **0.4604**       | **2.17**  | **4.34**  |

- The mega-chain skip is **already implemented** (`divfree_carry_blocks` /
  `install_fused_megablock(L=...)`); this is a real, byte-exact-on-doom 3.4× on the
  dead-FFN chain (the profile's 69%-of-dispatch term), ~1.9× on the whole step.
- The remaining per-step wall is now the LIVE-CAM blocks (0.69µs) + kernel efficiency
  (12–15% of peak), NOT dead-FFN depth. The 27-wave/max-5 doom-active depth is still
  serial-ish (the additive residual), so there's no additional byte-exact wave-parallel
  win beyond the block-skip (df226322's conclusion holds: 154-way needs correctness-
  breaking bus privatization).

## Golden / VRAM
- Flag-OFF golden UNCHANGED: `069cc32f`
  (`CUDA_VISIBLE_DEVICES="" python -m c4_min._fingerprint_build`). All scripts are pure
  tooling (no build-path writes).
- VRAM peak 4.28 GB (doom-occupancy run, chunk=65536).
