# Doom through the real token-level network, batch-verified: status and first numbers

*[draft — AI-written, pending review]*

Branch `perf/doom-real-verify` (worktree `~/c4_wt/real-verify`, off `minflop-canonical` `51925de4`).
Target, per the owner's TESTING_CHECKLIST.md and GOALS.md "The rules": the 35-byte-token frame
network, 100% autoregressive, vanilla transformer (standard attention, SwiGLU, MoE routing by the
network's own gate), no external memory or logic (memory and code reads are attention over the KV
cache; proven-exact eviction allowed), causal, token input only, ONNX-exportable; base ISA
(19.09M steps per E1M1 frame); batch-verified teacher-forced on GPU.

## 1. Where the earlier work stands (two lines)

Every fps number in DOOM_REALTIME_CANONICAL / DOOM_GPU_VERIFIER / DOOM_REALTIME_2 is from a Rust/CUDA
port of the fp64 *state-vector* step (step_sel, flat byte memory, driver-side I/O); it satisfies none
of the checklist's network items, so none of those numbers is "the network verifying".
The new GPU batched teacher-forced verifier for the frame network is **not built yet**; this doc
records the first honest numbers and the build plan.

## 2. The four rows the owner asked for (same E1M1 frames 1–11, 12/12 frames == committed in every run)

| evaluator | verified fps | rate | checklist items satisfied | file |
|---|---|---|---|---|
| frame network (fp64 Doom build `cc937c27`, `batch_u.EvictBatchRunner`, numpy, 1 CPU thread, chunked teacher-forced verify, proven-exact eviction, per-head bucket candidate sets) | **not run on E1M1** (only the title program is wired on frames); *derived* from its measured title rate: ≈ 3.3·10⁻⁵ fps | **21.9K tokens/s = 626 steps/s** (measured, ongoing title run, step 7.53M; live KV 942,158 rows: 864,032 fetch + 78,087 memory) | 35-token frame, AR, causal, token input, attention reads over KV (no external memory), proven-exact eviction; NOT batched over lanes, NOT on GPU, MoE routing not used (dense SwiGLU cells, step-scoped skip), ONNX export not checked for this build | `results/frames_doom_fp64_progress_snapshot.json` |
| shipped fp64 package (state-vector, torch, CAM write log) on GPU | not re-measured on E1M1 here; earlier verify-only 1.44M accepted steps/s fp64, 660K fp32 (CANONICAL_FASTPATHS.md) | — | real package cells, all candidates, CAM write log; NOT the frame network, NOT token-level, host I/O | — |
| CUDA port, **step_all** (every candidate + one-hot commit), flat memory, 1 GPU | **0.17–0.18** (2 runs) | 27.2M accepted steps/s in-kernel | all candidates evaluated; flat memory, driver I/O, not the network | `results/gpu1_cells_all_r*.json` |
| CUDA port, **step_sel**-style `conv` (selected candidate only), flat memory, 1 GPU (the old numbers) | **6.70–6.81** (2 runs) | 180–182M accepted steps/s in-kernel | none of the network items | `results/gpu1_cells_conv_r*.json` |

So the selected-candidate shortcut alone bought ~6.7× in-kernel and ~38× end to end; the step_all
row is GPU-bound (and its wall is dominated by work outside the kernel: kernel busy 6–7% — not
diagnosed further).

## 3. Build plan for the GPU batched frame verifier (not started)

1. E1M1 on the frame network: the interactive image through `doom_frames` (fetch24 + ext_io, scripted
   key input via READ rows), reference stream == committed frames. Needed before any E1M1 fps.
2. Torch/CUDA port of `EvictBatchRunner`, batched over lanes: lane = segment from a verified
   checkpoint; KV prefix = shared prompt (fetch head: 864K code rows, a sorted key array) + the lane's
   live memory rows (base + earlier lanes' claimed rows, in-order acceptance as in the current
   overlay) + the lane's own rows. Per-head candidates by key (searchsorted / hash on the cam dims),
   windowed heads by role, then the real softmax1+ALiBi arithmetic on the candidates. Equality: the
   heads proofs (`fdoom-*-heads`, every non-selected weight underflows to exactly 0) and
   check_unbounded U1–U5 / eviction proofs; anything beyond them labelled "cheeky: tested only".
3. Rows sorted by role and opcode; FFN cells run as dense small matmuls per homogeneous group; MoE
   routing by the network's opcode gate (requires a build whose step cells are organised as experts —
   the current build evaluates all step cells, so this is a build change, not an evaluator change).
4. Mixed precision only where proven (the fp32 frame build's cells are proven exact at 24 bits; the
   fp64 build's non-dyadic reciprocal layers stay fp64 row-wise).
5. Gates: E1M1 frames == committed; plain token-by-token decode == batched on sampled segments
   (bit-identical tokens and residuals); tampers.

*Derived* scale of the problem: 19.09M steps × 35 = 668M tokens per E1M1 frame; 20 fps needs
13.4G tokens/s verified.
