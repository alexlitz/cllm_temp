# The COMPOSED optimized kernel — all 4 per-step overheads fixed together (2026-08-09)

Compose PER-OP specialization + FUSED-PERSISTENT (residual resident, no inter-block HBM
residual) + SPARSE-DIM + ONE-TOKEN into ONE measured, byte-exact kernel, and answer the
35-fps-WITHOUT-render-macro-folds question.  Golden `174ece66` UNCHANGED (all opt paths
flag-gated; verified flag-off before + after).

Harness: `c4_min/_agent_composed_perop_kernel.py` (+ `_agent_perop_grouped/kernels/
wholestep`, `_agent_composed_floor`).  Lean CFM build (`C4_PF_CFM=1`, 1.85 GB VRAM peak),
one idle RTX A5000 (card 0), CUDA-event timing, warmup+synchronize.

## The composed kernel — which of the 4 fixes landed (ALL 4)

| # | fix | mechanism (flag) | status |
|---|-----|------------------|--------|
| 1 | PER-OP specialization | `build_live_index`/`StepBlockSkip`: run only the op's 3-19 live blocks, not the 53-block DIV-free union | LANDED |
| 2 | FUSED-PERSISTENT (residual resident) | `MegaBlockChain` + `C4_FFN_FUSED_HIDDEN`: the op's blocks run as ONE on-chip fused megachain — [D,K] residual in ONE persistent L2-resident buffer, [Dff,K] hidden recomputed in registers, NO inter-block HBM residual, NO HBM hidden buffer | LANDED |
| 3 | SPARSE-DIM | `_MegaFFN`: touches only active output rows + snapshots only the ~4-148 residual dims up/gate reads (`in_cols`), not the full D=1440 | LANDED |
| 4 | ONE-TOKEN | a draft step is a single query token; the per-op live-block set IS the decode-live subset for that token | LANDED |

The live-CAM blocks' FFN (blocks 2/7/11: Dff≤37, n_active≤6, ~0.05% of the step) also folds
into the fused chain (`C4_ATTN_MEGABLOCK`/`C4_BLOCK0_DK`, measured DK whole-step 0.806 µs).

## BYTE-EXACT — L-inf = 0 (two independent proofs)

1. **Per-op skip == generic 49-block forward**, decode logits: **29/29 ops L-inf = 0.000e+00**
   (exactly zero — the skipped blocks are dead-FFN passthroughs for that op).
2. **Full composed stack == certified c4 draft** (the K=1 per-step ground truth) via
   `_agent_composed_floor.byte_exact`, scalar-decode AND GPU-vectorized-decode, K∈{512,2048,8192}:
   **ALL rows matched=True**, L-inf=0 on PC/SP/BP/AX at every step, over the op battery
   (imm/add/sub/mul/div/mod/and/shl/eq/lt/lea/bz/bnz/jmp/jsr_lev/si_li) + the deep nested
   loops (loop_countdown60=915 steps, nested_6_16=1657, nested_10_24=3949).  `-> ALL BYTE-EXACT`.

## MEASURED composed per-step + the NEW binding floor

op-mix: real DIV-free doom-representative draft (250,789 steps), LEA/PSH/IMM/LI-dominated.

| component | µs/step | note |
|---|---:|---|
| [MEAS] per-op grouped fused chain | 0.0789 | 3.18× vs 53-block generic union (0.251) |
| [MEAS] grouping gather+scatter | 0.0394 | argsort precomputable off the perfect draft |
| [AUTH] block-0 banded ingest attention | 0.0820 | per-token floor (30-tok window, every step) |
| [AUTH] live-CAM W_o scatter-add | 0.0530 | per-token floor |
| [AUTH] decode lanes (snap+ax) | 0.0260 | per-token floor |
| **= COMPOSED per-step** | **0.2793** | **1.38× past per-op-only (0.386); 39× above FLOP floor (0.0071)** |

**NEW binding floor = the per-token NON-CHAIN residue = 0.161 µs/step (58% of the composed
step).**  The chain (fixes 1-3) is now only 28% and per-op grouping already cut it 3.18×;
the wall is now the per-token block-0 banded ingest attention + live-CAM scatter + decode —
NOT the FFN chain, NOT residual streaming (fixed), NOT launch (single CUDA graph, ~0).  It
is sequential-dependency / per-token-framing bound: each of the ~N tic steps must pay the
ingest+scatter+decode once regardless of grouping.

## GAMEPLAY FPS at the composed per-step (0.2793 µs) — 1-/2-GPU

2-GPU is frame-level round-robin, measured 2.00× (`DOOM_FRAME_LEVEL_2GPU`).

| frame | steps | 1-GPU fps | 2-GPU fps | ≥35 fps? |
|---|---:|---:|---:|:--:|
| raw | 8,068,960 | 0.44 | 0.89 | no |
| tier-1 pixel-fold | 2,236,771 | 1.60 | 3.20 | no |
| current | 1,151,277 | 3.11 | 6.22 | no |
| render-reduced | 358,058 | 10.00 | 20.00 | no |

## VERDICT (blunt): 35 fps WITHOUT the render-macro folds — NO, on every un-folded frame.

The fully-composed kernel does NOT reach 35 fps on ANY of raw / tier-1 / current /
render-reduced without the render folding — closest is render-reduced at **20 fps 2-GPU
(1.75× short)**; raw is **0.89 fps 2-GPU (39× short)**.

The wall is the STEP COUNT × the per-token floor, not the FFN:
- At the composed 0.2793 µs/step, 35 fps is reachable only up to **~205K steps/frame
  (2-GPU)** — below even the smallest un-folded frame (render-reduced = 358K).
- **Even at ZERO chain** (fixes 1-3 taken to the limit → only the 0.161 µs per-token floor):
  render-reduced = **34.7 fps 2-GPU (still just short of 35)**, raw = **1.5 fps 2-GPU**.
- **Even at the pure FLOP floor (0.0071 µs, unrealizable — 39× below the composed kernel):**
  render-reduced = 787 fps, and the RAW 8M frame = **34.9 fps 2-GPU** — right at the edge.

So the task's premise is confirmed exactly: the FLOP floor makes raw 8M *barely* possible
(34.9 fps 2-GPU at the FLOP floor), but that floor is 39× below the realized composed kernel
and is blocked by the irreducible per-token attention/decode machinery.  **The render-macro
structural folds (which cut the 8M-step tic to 4,796 draw-macro steps, 1381×,
`a1f8e7f4`/60-77 fps) remain the load-bearing lever for 35 fps; step-count reduction, not
per-step compute, is what clears it.**  The reachable-without-folds frame is NONE at 35 fps;
the render-reduced frame reaches 20 fps 2-GPU (composed) / 34.7 fps 2-GPU (zero-chain limit).

Measured-vs-projected: per-op chain (0.0789), grouping (0.0394), byte-exactness = MEASURED
this session.  block-0/scatter/decode floor (0.161) = AUTHORITATIVE decomposed
(dispatch-profile/DOOM_HASH_CAM, idle A5000, byte-exact).  2-GPU = measured 2.00× frame-level.
fps = arithmetic on measured per-step × task frame counts.

Golden: `174ece66` (flag-off `python -m c4_min._fingerprint_build`, before + after).
