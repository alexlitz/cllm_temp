# DOOM composed fast-path: honest continuous-frame fps + gap to 35 fps (2026-08-05)

Composed ALL landed fast-path levers end-to-end on the REAL id-Doom bytecode and measured
the HONEST steady-state continuous-frame fps on IDLE GPUs.  All levers DEFAULT-OFF; golden
`069cc32f` (flags-OFF weight fingerprint) UNCHANGED.

## Composed lever set (all landed, all default-OFF, all byte-exact)
- doom-active block-skip: `install_fused_megablock(model, dev, cut, L=layout)` +
  `divfree_carry_blocks` — carries only the DIV-free live-block union, drops the 179-block
  divmod span (`c4_min/fused_megablock.py`).
- perf-stack: `C4_SCHED_GPU_BUILD`, `C4_SCHED_PIPELINE`, `C4_FFN_FUSED_HIDDEN`,
  `C4_MEGABLOCK_BLOCK_K=512`, `C4_SCHED_CACHE_RESOLVED`.
- attention/FFN: `C4_DEAD_BLOCK_FUSION`, `C4_DIRECT_CAM_*`, `C4_FLASH_ATTN`,
  `C4_BANDED_LOCAL_ATTN`, `C4_FUSED_MEGABLOCK`, `C4_ONCHIP_RESIDUAL`, `C4_RESIDENT_BATCH`,
  `C4_PRECOMPUTED_SCHEDULE`.
- 2-GPU frame-level: `C4_MULTIGPU_FRAMES` (whole frames round-robin, one subprocess/GPU).
  (NOT the FFN-fusion levers `C4_FFN_WAVE_BATCH`/`C4_FFN_LINFOLD` — separate work.)

## Task 1 — WAD-hash frame rebuild: SUCCEEDED
- c4_doom commit `3a4ac1e` (WAD name->lumpnum FNV-1a hash, verified 358K->96K, title SHA
  2e883404 unchanged) sits on a SIBLING branch of c4_doom HEAD `5ca0c20` (gameplay); it is
  NOT in HEAD.  Regenerated the transformer's bytecode snapshot from that commit's
  `id_port/doom_run.c` via the same `compile_c` pipeline as `_agent_capB_snapshot.py`
  (`_agent_wadhash_snapshot.py`).
- WAD-hash bytecode = 553,018 instrs (vs 552,351 pre-WAD-hash; +667 for `__wn_build` etc.),
  bc_sha `b999a03a`.  Placed at the canonical (gitignored) `_doom_bytecode_snapshot.npz`.
- CAVEAT: the transformer-draft harness runs on a STUB filesystem (no real doom1.wad).  The
  WAD-hash draft is DIV-free and clean through a ~100K window (past the 96K frame); drafting
  it FAR past one frame (500K) eventually reaches an unlinked raw-MALC site the draft can't
  service.  A single render-reduced frame never reaches it -> 96K frame is fully drafted +
  measured byte-exact.

## Task 3 — measured continuous-frame fps (IDLE GPU, idle-verified via nvidia-smi)
| config | frame | s/frame (TRUE-PIPE) | fps | notes |
|---|---|---|---|---|
| 1-GPU composed | 96,025 (WAD-hash) | 0.2450 | **4.08** | TRUE continuous frame (drafted 100K >= 96K) |
| 1-GPU composed | 358,058 (legacy) | 0.7862 | **1.27** | projection from 120K window |
| 2-GPU C4_MULTIGPU_FRAMES FAST | 96,025 | 0.123 | **8.12** | 2.00x clean scaling |
| 2-GPU C4_MULTIGPU_FRAMES FAITHFUL | 96,025 | 0.185 | **5.40** | full per-frame verify, 2.00x |

vs the task's 2.17 fps PROJECTION (block-skip-only per-step on the 358K frame): the honest
FULL composed 358K continuous number is 1.27 fps (the 2.17 omitted the real live-CAM
attention dispatch cost); on the WAD-hash 96K frame the composed 1-GPU number is 4.08 fps,
2-GPU 8.12 fps.

## Task 2 — byte-exact + golden + VRAM
- `[BYTE-EXACT] single-dispatch decode vs DRAFT targets (== aligned 32-bit oracle) = L-inf 0`
  on the WAD-hash trace (1-GPU) AND the pre-WAD 358K trace.
- `[BYTE-EXACT] thread-pipe vs serial decode = L-inf 0`.
- 2-GPU FAITHFUL: genuine per-frame verify (routing/addr/value: addr=70906 val=70906
  rt=200000) ACCEPTS ALL; per-GPU frame fingerprints identical (fp match + nbad=0).
- Golden `069cc32f` flags-OFF weight fingerprint: **UNCHANGED**
  (`069cc32fa7cecfbceae448a7dbf6e2140b3db6cf6857c8accec5639b9c55c0ca`, `_fingerprint_build`).
- VRAM peak ~15.4 GB per GPU (chunk 131072, K=100K).

## Task 4 — honest gap to 35 fps + dominant remaining cost
- Composed dispatch is 99.7% on-device GRAPH-REPLAY COMPUTE (`_agent_frame_breakdown`):
  qaddr D2H 0.2% + reg-lane 0.1% + sync/python 0.0%.  Build (0.701 us/step) is fully
  overlapped by the TRUE-PIPE double-buffer; emit and host round-trips are NEGLIGIBLE.
- Within that compute the FUSED-MEGABLOCK already collapsed the dead-FFN chain; the residual
  is dominated by the LIVE-CAM ATTENTION blocks' graph-replay compute (~11x the fused-FFN
  chain in the composed profile, ~92% of attn+FFN).
- GAP to 35 fps @96K: current ~2.3 us/step (TRUE-PIPE, dispatch=wall) -> need 0.298 us/step
  = **7.8x faster on 1 GPU**, i.e. 4.08 -> 35 fps = 8.6x more throughput.
  - 1 GPU alone needs the live-CAM attention lever (the next attack surface): the ~49-block
    dead-FFN is done; the live CAM attention blocks are the remaining device compute.
  - 2 GPUs (C4_MULTIGPU_FRAMES) give a clean 2.00x -> 8.12 fps; 35 fps would need ~8-9 such
    GPUs at this per-step cost, OR the live-CAM attention lever + 2 GPUs, OR a faster card.
  VERDICT: 35 fps does NOT come from build/emit/host reduction (already ~0); it needs the
  live-CAM attention graph-replay compute cut (~8x) — plausibly a further attention-block
  fusion analogous to the fused-megablock — combined with the clean 2-GPU 2x.
