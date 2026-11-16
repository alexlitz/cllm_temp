# Vanilla-step (no render-macro) byte-exact Doom via speculative batched-verify — MEASURED

**Question:** does byte-exact Doom hit realtime with the VANILLA step definition (every VM
step a genuine transformer forward, render-macro ops DRAWPATCH/DRAWSPAN/DRAWCOL OFF), using
the perfect-draft SPECULATIVE batched-verify path?  The 60-77 fps title-frame result RELIED on
the DRAWPATCH render-macro folding the render loops (6.6M -> 4,796 steps, 1,381x).  Without it
the frame is the FULL trace: render-reduced 358,058 steps / raw 6,889,264 steps.

**Answer: NO.**  Vanilla-step byte-exact doom does NOT clear 30 fps on either frame, on 1-GPU
or 2-GPU.  It is ~30x short (render-reduced) to ~570x short (raw) even at the best measured
throughput.  The speculative batched-verify already captures the batch collapse (whole frame
in ONE graph replay, 100% acceptance on the perfect draft) — but the sparse dead-FFN chain is
**tile/occupancy-bound at ~25-32% HBM peak**, not bandwidth-bound, so batching does NOT recover
the 5-8.7x occupancy headroom the naive roofline suggests.  35 fps on the 358K render-reduced
frame is a **hard HBM-bandwidth impossibility** on one A5000 (~6x over the card's 768 GB/s).

## Measured (all byte-exact L-inf=0, memory-safe streaming build, golden 174ece66 intact)

Environment: 1-2x RTX A5000 (24 GB, 768 GB/s HBM), lean CFM streaming build (~15.2 GB VRAM
peak, no densification), 264-block dim-1464 doom-build.

### The speculation batch factor + acceptance (perfect draft)
The perfect draft (reference VM drafts the whole stream, zero forwards) is verified by the
composed single-dispatch precomputed schedule.  Because softmax1 is causal and every step-query
row sits at the end of its own frame, the whole DIV-free frame is verified in **ONE graph
replay (n_chunks=1 at chunk=131072)** — batch factor B = the whole batch (up to 131,072 steps
per dispatch).  **Acceptance = 100%** (0 mismatches / accepted == total): the tight
deterministic render loops draft perfectly, so the batched forward accepts the entire drafted
prefix.  Effective batched-forwards per frame = ceil(steps / 131072): **3 for the render-reduced
frame, ~53 for the raw frame** (the schedule build + one graph replay per chunk).

### Real-doom bytecode continuous fps (`_agent_doom_real_continuous.py`, pow2, 120k-step draft)
- REAL id-Doom bytecode (552,351 instrs), 120,000-step DIV-free trace, byte-exact vs draft
  (== independent aligned 32-bit oracle): **L-inf=0** (0 mismatches).
- dispatch **1.909 us/step**, build 3.143 us/step (BUILD-bound continuous), VRAM 15.2 GB.
- TRUE-PIPE (build(N+1) overlaps dispatch(N)) = ~max(build, dispatch).

| frame | steps | 1-GPU TRUE-PIPE | 1-GPU fps | 2-GPU fps | vs 30 fps |
|---|---|---|---|---|---|
| render-reduced | 358,058 | 1.019 s/frame | **0.98 fps** | ~1.66 fps (faithful) / 2.55 (fast) | **~31x short (1-GPU)** |
| raw            | 6,889,264 | 19.6 s/frame  | **0.05 fps** | ~0.10 fps | **~570x short (1-GPU)** |

### Frame-level 2-GPU (`_agent_frames_2gpu_fps.py`, fresh, byte-exact + genuine verify)
Render-reduced 358K frame, both A5000s, frame-level round-robin (whole frames -> distinct GPU):
- fast (draft-trusted):  1-GPU 1.289 fps -> **2-GPU 2.552 fps** (1.98x scaling)
- FAITHFUL single-dispatch: 1-GPU 0.838 fps -> **2-GPU 1.657 fps** (1.98x), genuine verify
  accepts all, per-GPU VRAM 16.6 GB.

### Occupancy headroom captured (`_agent_doom_occupancy.py` + BLOCK0_DK_FINDINGS.md)
Dead-FFN mega chain %HBM peak (the 94%-of-step cost), measured this build (K=65536, bk512):
- FULL-static 260-block chain: **32.4% HBM** (fused, 0.678 us/step)
- DOOM-active 49-block chain: **24.8% HBM** (fused, 0.237 us/step)

vs the theoretical low-batch floor (~11.5% at K=65536 in the pinned findings, ~8.7x from peak):
batching to K=131072 roughly DOUBLES chain %HBM (11.5% -> 22.4%), but the REAL whole-step path
does **not compound** (K=96,469 0.788 us/step vs K=192,919 0.817 us/step — slightly WORSE; L2
pressure + non-chain terms don't scale).  So batched-verify captures only **~2x of the ~8.7x**
headroom, then plateaus at ~25-32% HBM.  Root cause: tiny per-block work (median Dff=40, ~8
active W_down rows/block) + the ~27-wave sequential residual dependency -> latency/occupancy
bound, NOT byte-exactly improvable by any tile/persist/launch lever (persistent megakernel
REGRESSES 2-5x).

## Verdict — 30 fps for vanilla steps (no render-macro op)

| frame | 1-GPU | 2-GPU | 30 fps? |
|---|---|---|---|
| render-reduced (358K) | 0.98 fps (~31x short) | 1.66-2.55 fps (~12-18x short) | **NO** |
| raw (6.89M) | 0.05 fps (~570x short) | 0.10 fps (~285x short) | **NO** |

**35 fps on the render-reduced frame is a physics ceiling, not an engineering gap**: 358,058
steps x 371 KB/step x 35 = 4.6 TB/s, ~6x the A5000's 768 GB/s HBM.  Even at 100% HBM
saturation the ideal floor is ~5.8 fps (1-GPU) — still 5x under 30 fps.  Real-time
vanilla-step doom is a bigger-card / many-GPU statement (~11-18 A5000s at 2x/pair scaling), not
an optimization one.

**This is exactly why the DRAWPATCH render-macro is the load-bearing realtime lever:** it folds
the 358K/6.6M render steps to 4,796, making the frame short enough that the same per-step cost
crosses realtime.  Without the macro-op fold, the transformer genuinely executing every step
tops out at ~1-2.5 fps (1-2 GPU) on the render-reduced frame.

## Byte-exact + golden
- Real doom trace decode L-inf=0 vs draft (== aligned 32-bit oracle) at every PC/SP/BP/AX row,
  120,000 steps; thread-pipe vs serial dispatch L-inf=0.
- Golden flag-OFF fingerprint = **174ece66** (re-verified via `c4_min._fingerprint_build`,
  streaming memory-safe build — UNCHANGED).
- No build-path / weight edits; measurement harnesses only.
