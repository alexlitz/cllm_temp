# Doom through the real token-level network, batch-verified: status and first numbers

*[draft — AI-written, pending review]*

Branch `perf/doom-real-verify` (worktree `~/c4_wt/real-verify`, off `minflop-canonical` `51925de4`).
Target, per the owner's TESTING_CHECKLIST.md and GOALS.md "The rules": the 35-byte-token frame
network, 100% autoregressive, vanilla transformer (standard attention, SwiGLU, MoE routing by the
network's own gate), no external memory or logic (memory and code reads are attention over the KV
cache; proven-exact eviction allowed), causal, token input only, ONNX-exportable; base ISA
(19.09M steps per E1M1 frame); batch-verified teacher-forced on GPU.

**Wave 8 addendum (2026-12-19)** *[draft — AI-written, pending review]*: the faithful image `b0737433` now
also runs on the three runtime packages, under each package's own sound verifier (CPU, 3 workers):
* fp64 R: 26/26 scripted frames == native at 0.0127 frames/s, and walk_7 121/121 at 0.0137;
* mixed R: 26/26 at 0.00283;
* fp32 R: 26/26 at 0.00172.

Details are in DOOM_PORT_FIDELITY.md §5.5. These rows verify the packages' step code. They are **not**
"verified by the network": the token-level rows of this document and of FRAMES_DOOM_FAITHFUL.md are.

## 0. Status 2026-12-17 (evening)

The frame network batch-verifies Doom title chunks on GPU at **2.6–2.85M tokens/s (75–82K steps/s)
on one A5000 and 3.1–3.2M tokens/s (89–92K steps/s) on both**, token-for-token equal to the CPU
evaluator and to the reference, from the running fp64 Doom checkpoint. Derived E1M1 rate: 0.0048 fps.

### 0.1 E1M1 gameplay through the frame network (measured)

`c4_min/minparam_frames/e1m1_gpu.py`, base ISA, original image, fp64 frame build `cc937c27`,
cuda:1 (shared with another process, pid 609861, during the run). Start: the frame-0 checkpoint
seeded as tokens (21,464,730 seed tokens in 8.0 s on the GPU; cache 3.03M rows). Then
teacher-forced chunks of 2.1M tokens with the reference stream as the draft.

| | |
|---|---|
| tokens verified, every one equal to the reference | 2,003,735,965 (57,249,599 steps) |
| frames 1, 2, 3 | **3/3 == committed** (sha256 `794e7974…`) |
| wall from seeding | 1,925 s; frames at 647 / 1,310 / 1,925 s |
| **verified fps (frames 1–3)** | **0.00156** |
| time split | GPU 443 s per 672M tokens (1.52M tok/s under sharing; 3.8M tok/s uncontended on Doom title), Python reference draft ~30%, host token processing ~10% |

Derived (not measured): uncontended GPU and a native draft (the mirror) instead of the Python
reference: ~177 s per frame = 0.0057 fps; the lean image (332M tokens per frame) ~0.011 fps.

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

## 3. The GPU teacher-forced frame evaluator (M1–M3 so far)

Code: `c4_min/minparam_frames/gpu_frames.py` (v1, M1), `gpu_frames2.py` (v2 + TwoGpuRunner);
gates and timing: `analysis/real_verify/{m1_doom_check,profile_gpu}.py`. Network: the fp64 Doom frame
build `cc937c27` (feat/frames-doom, merged into this branch). Workload: Doom title, resumed from
the running `doom_run` checkpoint (emitted token 232,674,505 = step 6,647,843; live KV 942,158 rows:
864,032 code (fetch) rows, 78,087 memory rows, the rest register/frame rows), teacher-forced with
the reference token stream as the draft.

**The batch.** A teacher-forced verify of N consecutive steps is one long causal chunk: every row's
input token is the draft's, so every sublayer is evaluated over all 35·N rows at once and rows
interact only through attention. No per-lane KV seeding is needed; the cache at the chunk start is
the verifier's own accepted state, GPU-resident. (Per-lane seeding from VM checkpoints would need
the host to compute KV entries, which the rules forbid.)

### 3.1 Results (cuda:1, fp64; every gate run: tokens == CPU `EvictBatchRunner` == reference)

| version | chunk (tokens) | tok/s | steps/s | peak GPU memory | gate |
|---|---|---|---|---|---|
| CPU `EvictBatchRunner` (numpy, 1 thread), same chunks | 35K | 4.5–7.9K | 130–225 | — | reference |
| v1 (dense gathered matmuls, row-major) | 35K / 350K / 1.05M | 106K / 373K / 374K | 3.0K / 10.7K / 10.7K | 0.8 / 5.4 / 15.5 GiB | PASS (35K ×3) |
| v2 (lane-major, non-zeros only, K/V on support rows, Q on query rows) | 350K / 1.05M / 2.1M | 778K / 1.44M / **1.74M** | 22K / 41K / **49.7K** | — / — / 14.3 GiB | PASS (35K ×2) |
| v2 split in two halves (TwoGpuRunner), both halves on cuda:1 (correctness only) | 70K | 148K | 4.2K | 1.4 GiB | PASS (70K ×2, incl. the cache merge) |
| v2 on cuda:0 + cuda:1 (host-staged copies) | 2.1M | 2.07–2.21M | 59–63K | — | PASS (70K ×2) |
| v2 fp32 frame build `8b5d4fe1` (111 layers), cuda:1 | 1.05M / 2.1M | 1.26M / 1.67M | 36K / 48K | 6.3 / 12.4 GiB | PASS (35K ×2): tokens and **every** residual lane bit-identical |
| v2 + fused CUDA kernels (`cuda/splin.cu`), cuda:1 | 2.1M | **2.62–2.85M** | **75–82K** | 14.3 GiB | PASS (35K ×2) |
| v2 + fused kernels, cuda:0 + cuda:1 | 2.1M | **3.13–3.21M** | **89–92K** | — | PASS (70K) |

**Verified fps, derived** (E1M1 is not wired on frames yet): 92K steps/s ÷ 19.09M steps per frame =
**0.0048 fps** on both GPUs. 20 fps needs 382M steps/s = 13.4G tokens/s, ~4,200× the measured rate.

**What bounds it.** Per chunk of 1.05M tokens before the fused kernels (torch profiler, CUDA time
541 ms): index gathers 29%, sorted-scatter `index_put` 18%, elementwise mul/add 19%, the small
lookup matmuls (bmm/gemv) 17%, copies 7%, sorts 4%. The fused sparse-linear kernel removed the
gather/mul/add passes and the sort-based scatter. What remains per row: the 34 L4 gather heads and
the emission heads run on every row (34 of 35 rows are not step rows); every sublayer touches the
row's lanes; the eviction merge per chunk. Two GPUs give 1.13×: lock step per attention sublayer
with host-staged transfers (the direct peer copy between the two A5000s returns zeros on this box).
The fp32 build is no faster: it has 111 layers against 44.

Residuals: bit-identical to the CPU evaluator on every lane except LOGK_0..7, RECIP, QY (the fp64
log-sink reciprocal cells), which differ in the last bits because the summation order differs.

v2 time per 1.05M-token chunk (0.73 s): L4 attention (34 non-step gather heads over all rows)
0.21 s, eviction merge 0.08, FFN 41 0.055, L16 memory heads 0.05, unembed 0.04, every other
sublayer < 0.03.

### 3.2 Every shortcut, what it assumes, how it is discharged

| shortcut | assumption | discharged by |
|---|---|---|
| non-support rows never cached | their weight is exactly 0 for every query | proof-backed: `fdoom-fp64-heads` (check_heads: every head one-hot, all other weights underflow to exactly 0) |
| content (cam) heads look up only rows with the query's exact key | other keys' weights are exactly 0 | proof-backed: `fdoom-fp64-heads` (content terms exhaustive per byte) |
| rho > 0 heads: only rows within 800/rho + 1 of the latest candidate | older rows trail by > 800 logits, exp underflows to exactly 0 | proof-backed for dominated rows (check_unbounded U4, `fdoom-fp64-unbounded-check`); the 800-logit window argument is the CPU fast evaluator's (`core.Runner._window`), gated there — **tested** here for non-identical keys |
| eviction (D) dominance, (Z) zero words on the GPU | dropped rows weigh exactly 0 | proof-backed: FRAMES_UNBOUNDED_EVICTION.md, check_unbounded U4/U5 |
| hash of the cam key for grouping | — | exact key re-checked on every latest candidate; a collision raises (never silently accepted) |
| one long causal chunk instead of row-by-row | — | exact: the network is causal and teacher-forced inputs are known |
| v2 summation order (non-zeros only, any order) | dot products are exact in any order | proof-backed on the exact sublayers (dyadic weights, proven bounds: check_alu, MINPARAM_35BYTE_FRAMES.md §3); on LOGK/RECIP/QY by `fdoom-fp64-recip-bound` (gamma_n bounds, any order) + the ±1 corrector |
| 16 byte-memory heads share one lookup | their K/V projections are bit-identical | checked at build (`_share_key`) and per chunk when `check=True` |
| two-GPU split | b's rows see a's support entries before b's lookups | exact by construction (lock step per attention sublayer); gated on cuda:1+cuda:1 and on cuda:0+cuda:1 |
| fused sparse-linear kernel | same operations in the same order as the torch path (first term, then + each next term, then + bias; no FMA) | exact on dyadic sublayers in any order; gated bit-identical outside the reciprocal lanes |
| grouped flag-head lookup | one searchsorted over (head, position) keys equals the per-head lookup | identical arithmetic per (head, query); gated |

MoE routing (plan step 5) and E1M1 on frames (step 1) are the other agent's (feat/frames-e1m1-moe).

## 4. One long chunk vs token-seeded lanes (reconciliation with feat/frames-e1m1-moe)

Two ways to get parallelism for a teacher-forced verify:

* **One long causal chunk (this branch).** The verifier keeps ONE network context: the KV cache of
  every accepted row (with the proven-exact eviction). A chunk of N draft tokens is evaluated with
  every sublayer over all N rows at once; rows interact only through attention, causally. Nothing is
  seeded; the only host actions are choosing which tokens to feed at which positions (draft tokens,
  reserved input rows) and comparing the network's argmax with the draft. This is plain
  autoregressive decoding with the draft accepted when it equals the argmax (speculative decoding
  with a perfect draft) — every checklist item that holds for the network holds here.
* **Token-seeded lanes (e1m1_lanes).** Each lane rebuilds a context from a VM checkpoint: the program
  prefix, then one 35-token store frame per live memory word (613,276 frames = 21.46M tokens at
  E1M1 frame 0), a bridge frame, then the segment. The network computes every key itself from those
  tokens, and the lane is exact when its seed equals the true state. It is sound only if every
  lane's seed is tied to the previous lane's verified end state (the seed's memory and registers ==
  the memory the network's own accepted tokens wrote, C2-style chaining). The seed values come from
  a checkpoint, i.e. from outside the network; the chaining check is what makes them trusted.

Measured cost: seeding is 21.46M tokens per lane; one E1M1 frame is 672M tokens (original image),
332M (lean image). Seeded lanes pay ≥ 3–6% extra tokens per frame-sized segment and more for shorter
segments, plus the chaining check; one long chunk pays nothing. Both give full parallelism inside a
chunk. The checklist ("100% autoregressive, no external memory or logic, host computes no values")
is met directly by the long chunk; seeded lanes meet it only with the chaining argument, because
their seed tokens are host-chosen copies of a checkpoint. **This branch uses the long chunk**, and
seeds once (frame 0, 21.46M tokens, 8.0 s on the GPU) only to start the measurement without
re-running the 225M-step boot; the boot-to-frame-0 rows would otherwise be verified the same way.
Across the two GPUs, seeded lanes would avoid lock step; with the long chunk the two GPUs split each
chunk (§3.1: 1.13×), or would pipeline consecutive chunks by layer (not built).

## 5. Build plan (remaining)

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
