# Sound speculation on the three canonical models

*[draft — AI-written, pending review]*

Branch `perf/speculation-all` (worktree `.claude/worktrees/speculation-all`, off
`minflop-canonical` `cb88034c`), 2026-11-24. No stored weight was changed. Everything
here is an opt-in runner or harness.

**Conditions for every number.** One shared workstation (64 logical CPUs, 2× RTX A5000
24 GB). CPU load average was 35–136 throughout (other agents' jobs). GPU 0 was mostly
free for the 0.5B runs; GPU 1 carried 4–8 other compute processes during the fp64/fp32
runs. Each result JSON records loadavg and an `nvidia-smi` snapshot. Rates are tokens
or accepted steps divided by the wall time of a run that finished. Rates for the same
configuration varied up to about 2× between runs. Nothing below is projected. The one
full-Doom time is labelled *derived*.

## 1. Summary: plain vs speculative, per model and workload

"Plain" means the package's own loop: `run_ar` (stock HF forward, one token per forward)
for the 0.5B, and the shipped `step()` at B=1 for fp64/fp32. "Lean plain" is the opt-in
lean runner's one-token loop (`fast_qwen05b.py`), the previous fast path. "Spec" is the
sound speculative path from this branch.

### llmvm-qwen2.5-0.5b (35 tokens per VM step; all numbers for the canonical v1 weights, state dict `5bccf8bb…`)

| workload | device | plain (package) | lean plain | **spec** | output check |
|---|---|---|---|---|---|
| 3 programs, 5,183 tokens (corpus88 ids 425, 1046, 775) | GPU, B=1 | 19.3 tok/s (269 s) | 204 tok/s (CUDA graph, 25.4 s) | **968 tok/s** (graph, S=140, 5.35 s) | spec == package plain 3/3 token for token; == reference 3/3 |
| corpus88 (88 programs, 130,218 tokens) | GPU 0 | 2,955 s recorded validator run (shared GPU, 2026-11-23) | 1,060 s (22 lanes, graph) | **80.6 s, 1,616 tok/s** (22 lanes, S=140, graph) | **88/88 identical to the recorded plain AR streams**, 88/88 == reference |
| 1,096 corpus, the 1,053 programs ≤ 9,000 trace tokens (1,282,018 tokens, 36,599 steps) | GPU 0 | not run (≈14 h at 25 tok/s) | CPU 8×16 lanes: 3,019 s, 425 tok/s aggregate | **195 s, 6,569 tok/s** (64 lanes, S=140, rowblock 140, graph) | 1053/1053 == reference |
| same 1,053 programs | CPU, 6 processes × 1 thread, B=4 | — | 8 processes: 425 tok/s aggregate | about 540 tok/s aggregate (90 tok/s per process at load 72–115) | 1053/1053 == reference |
| 8 corpus88 programs (71–3,851 tokens, 6,483 tokens) | CPU 1 thread, B=1 | 3 tok/s (2026-11-23) | 69 tok/s | **283 tok/s (4.1×)**; 8–17× on programs ≤ 841 tokens, 3.1× on the 3,851-token one | 8/8 spec == lean plain, 8/8 == reference |
| 14 programs with compaction: the 8 beyond the 32,768 window (42K–293K tokens) + the 6 that diverge uncompacted (1,175,104 tokens) | CPU 1 thread per process, compaction at 9,000 tokens | — | 26–42 tok/s per process (longest, 293K tokens: 9,090 s) | **45–78 tok/s per process (longest: 5,895 s)** | **14/14 == reference** |
| 35 programs with 9,000–32,768 tokens, no compaction (500,970 tokens) | GPU 0, 8 lanes | — | 48.5 tok/s, 10,337 s (29/35) | 90 tok/s, 5,559 s: the 3 batches without a divergent program ran in 22–41 s each (2.8–3.5K tok/s); the 2 with divergent programs took 2,601 + 2,864 s (§2.4) | 29/35 == reference; the 6 others diverge at **the same tokens as the plain package loop** (16,086 ×5, 15,596) and pass under compaction (row above) |

### llmvm-fp64 (accepted VM steps/s; sound rule C0–C7 on every step)

| workload | plain `step()`, CPU | sound tier-2, serial chunks | **sound, pipelined** | gate |
|---|---|---|---|---|
| loop300k (7.2M steps), GPU graph B=4096 K=250 | 428 | 126K–386K (median 234K) | **C draft: 272K–496K (median 381K)**; Python draft 168K–459K | halt verified, all steps accepted |
| mulmod (4.35M), same | 375 | 273K–343K (median 279K) | **C draft: 243K–520K (median 511K)** | same |
| nested (2.5M), same | — | 281K–283K | C draft 295K–741K | same |
| shiftmix (3.7M), same | — | 142K | C draft 385K | same (after the pow2 fix, §3.3) |
| loop300k, CPU B=512 K=250 | 428 | 44.0K | 44.8K (Python draft) | window |
| 1,096 corpus (84,908 steps) | 457 (2026-11-23) | GPU graph 39.3K e2e / 386K verify | GPU 4 draft workers 46.2K e2e / 488K verify; CPU 22.8K | **1096/1096 programs, 84,908/84,908 steps, 1096/1096 exits** |
| self-host (oneliner / ifelse / loop; 19.8K–76.5K steps incl. 33–207 I/O steps) | 449 | — | CPU 7.3K–11.0K; GPU graph 8.5K–36.0K (I/O hybrid) | bytecode == host compiler, compiled exits correct, 3/3 |
| self-emulation depth 3 (1,437,850 steps, exit 15) | 469 (full run derived: 3,066 s) | — | **GPU graph 41 s (35K/s)**; CPU 290 s (4.95K/s) | pass; depth 2 and 5 ALU programs pass |
| **Doom, 41.5M → HALT (56,052,051 steps, 128,294 I/O steps)** | 427 measured (this load); the continuous run logs ~575 | — | **608 s, 92,174/s (CPU, 3 verifier + 1 draft process)** | all accepted, HALT verified, stdout sha `f2a03561…` == serial/native |
| Doom 10M window (41.5M–51.5M) | 427 | — | **125 s, 79,779/s (CPU)** | all accepted |

### llmvm-fp32

| workload | plain `step()`, CPU | sound tier-2, serial chunks | **sound, pipelined** | gate |
|---|---|---|---|---|
| shiftmix (3.7M), GPU graph B=16384 K=100 | 23 | 107K | **C draft 406K**; Python draft 173K | halt verified |
| loop300k (7.2M), same | 20 | — | C draft 315K | halt verified |
| loop300k, CPU B=512 K=100 | 20 | 8.9K | 8.6K | window |
| 1,096 corpus | 69 aggregate (8 slices, 2026-11-23) | — | GPU graph 21.2K e2e / 76.8K verify; CPU 3.4K | **1096/1096, 84,908/84,908 steps, 1096/1096 exits** |
| self-host (3 programs) | 23 | — | CPU 2.0K–2.6K; GPU 3.0K–5.8K | 3/3 bytecode == host, exits correct |
| self-emulation depth 3 | 22 | — | GPU graph 296 s (4.9K/s); CPU 1,382 s (1.04K/s) | pass, exit 15 |

## 2. llmvm-qwen2.5-0.5b: chunked draft→verify (`c4_min/spec_qwen05b.py`)

### 2.1 The rule and why the output is the model's own

Standard greedy speculative decoding on the lean runner (`c4_min/fast_qwen05b.py`,
non-zero-support execution of the stored weights):

1. The host holds the stream the **model** has emitted, e_0 … e_{n−1}. e_{n−1} is not yet
   in the KV cache.
2. A draft — here the reference interpreter's serialised trace, position-aligned, but any
   list of tokens is allowed — proposes d_n … d_{n+S−2}.
3. ONE causal forward over the chunk [e_{n−1}, d_n, …, d_{n+S−2}] at positions t … t+S−1:
   token ids only, the default causal mask (a query at position p sees keys ≤ p), the
   KV cache of the accepted prefix. p_i = argmax at chunk position i.
4. j = the number of leading i with p_i = d_{n+i}. Emit p_0 … p_j, i.e. d_n … d_{n+j−1}
   followed by the model's own token p_j. Keep the KV rows of chunk positions 0 … j;
   rows j+1 … S−1 are discarded (never visible: the next round writes those positions
   before attending, and the mask hides positions after the query).
5. Stop after a HALT token or at the token budget.

**Claim (exact arithmetic).** The emitted stream equals plain greedy decoding, for every
draft. *Proof.* Induction on emitted tokens. The chunk inputs before chunk position i are
e_{n−1}, d_n, …, d_{n+i−1}; for i ≤ j these equal e_{n−1}, e_n, …, e_{n+i−1} (the accepted
draft tokens are exactly the emitted tokens), and the cached rows are those of the emitted
prefix. A causal forward's output at position i depends only on inputs 0 … i. So p_i is
the argmax after [prompt, e_0 … e_{n+i−1}] — the token plain greedy emits there — for
every i ≤ j. Tokens are emitted only for i ≤ j. The draft decides only *how many* tokens
one forward yields (j+1 ≥ 1), never *which*. ∎ No token is draft-trusted: every accepted
token is a model argmax, including memory reads (attention over emitted MEM rows) — there
is no host lookup and no I/O in this model.

**Lanes** (`SpecLanes`): B programs advance in one static-shape round; acceptance (the
cumulative-product of matches), the HALT cut, the budget cut, the log write and the
position advance are computed on the device, so a round is one CUDA-graph replay and the
host reads back once per `sync` rounds. Every op is per lane (the O3 op-trace argument
of PROOF_OPTIMIZATIONS applies; the chunk adds a per-lane position axis and a per-lane
mask), so each lane is the B=1 rule above.

**Compaction** (`spec_longrun`): the landed frame-selection loop
(`autonomous_longrun.run_longrun`, rules R1–R4, re-prefill) with the one-token loop
replaced by speculative rounds. A round is capped so it never crosses the next frame
boundary at which the compaction trigger can fire (computed from the same trigger
expression; an assertion fails the run if a round ever crosses one), so every token is
computed in exactly the context the plain loop would use.

**Float caveat — the part that is not a theorem.** In float32 the chunked forward uses
different GEMM / softmax shapes than one-token decoding, and this model is exact only at
ulp resolution (`A5_CANONICAL_05B_BASIN.md`). The claim above therefore holds for "the
argmax of the chunked forward", which is not bit-identical to "the argmax of the
one-token forward". Token-for-token equality with the plain loop is **measured** on every
gate below, never assumed, and §2.4 shows a configuration where it fails.

### 2.2 Adversarial drafts (mirroring A0–A6 of PROOF_FASTPATH_SOUNDNESS)

`spec_qwen05b.py --stage adversarial` feeds wrong drafts to both engines (host B=1 and
lanes) and requires the output to equal plain greedy. Drafts, built from the honest
trace: A0 honest · A1 a store frame's value byte +1 (a wrong memory value, later read) ·
A2 AX += 0x100 at a frame start · A3 wrong boot SP byte in the first frame · A4 HALT
claimed after 2 frames · A5 a non-canonical vocabulary id (a generic row) mid-frame ·
A6 one step dropped (the rest of the draft misaligned) · A7 random VM tokens.

| run | programs | runs (program × draft × engine) | output == lean plain | output == **package** `run_ar` (stock HF, CPU) |
|---|---|---|---|---|
| queue `specall-05b-adversarial-cpu` (CPU, S=70) | corpus88 150 (div), 875 (mod), 1046, 0, 400, 800 | 96 | 96/96 | **96/96** — PASS |

Because the output equals plain greedy in every run while each wrong draft differs from
it, no wrong draft token was ever emitted; the draft only changed how many tokens each
forward yielded (A7: 9–18 draft tokens accepted per program, i.e. where random tokens
happened to equal the model's; A6 accepts again once the misaligned draft coincides).
Results: `analysis/speculation_all/results/q05b_adversarial_cpu.json`.

### 2.3 Gates and rates (every emitted token compared)

* **corpus88, GPU graph, 22 lanes, S=140**: 88/88 token streams identical to the
  recorded plain AR streams (`corpus88_divmod_endpark.json`, package HF loop on GPU,
  batch 4) and to the reference; 130,218 tokens in 80.6 s.
* **3 programs vs the package loop on GPU at B=1** (`--compare-plain`): 3/3 identical;
  968 vs 19.3 tok/s (50×) and vs 204 tok/s for the lean CUDA-graph one-token loop (4.7×).
* **1,096 corpus, programs ≤ 9,000 trace tokens (1,053)**: GPU 1053/1053 == reference
  (64 lanes, rowblock 140; 195 s); CPU 1053/1053 (6 processes × B=4, 1 thread).
* **1,096 corpus, 35 programs of 9,000–32,768 tokens, GPU 8 lanes**: 29/35 == reference; the
  6 others first differ at tokens 16,086 (five copies of rec_fib(7)) and 15,596 (id 746) —
  exactly where the plain package `run_ar` first differs (`q05b_plain_cpu_id727_16200tok.json`,
  `q05b_plain_cpu_id746.json`), i.e. the model's reach without compaction.
* **Compaction (`--stage longrun`, 9,000-token trigger, CPU 1 thread, host engine S=140)**:
  14/14 exact (the 8 programs beyond the window, 42K–293K tokens, 5–46 compactions each,
  and the 6 above, 1–3 compactions), 1,175,104 tokens, 45–78 tok/s per process at load
  ~110 vs 26–42 for lean compaction (CANONICAL_FASTPATHS). The compaction-boundary
  assertion never fired.
* **Whole 1,096 corpus**: 1,082 programs token-exact without compaction (1,053 + 29) and
  the other 14 with it — **1096/1096**, the same split as the lean path, all on v1.
* CPU B=1 bench (`--stage bench --bench-plain`, same process, back to back): 8 corpus88
  programs, plain lean 69 tok/s, spec 283 tok/s, 8/8 identical. Per-token cost at long
  context is attention FLOPs (a profile of one S=140 round at 2,285 positions: 73% in the
  attention bmm + softmax), which speculation does not reduce; it removes the per-token
  dispatch cost, so the gain is 8–17× on short programs and 3–4× at ~4K positions.

### 2.4 Shape dependence, measured — and the fix used

The model's DIV/MOD AX byte flips with the GEMM shape on GPU. With the dense
sub-matrix linears applied to all B·S rows at once, the speculative output differed from
plain on **189 of 1,053** corpus programs at B=64, S=140 (all DIV/MOD programs, all at
frame offset 6 = AX byte 0; `..._NOROWBLOCK_corpus1096_le9000tok.json`). A sweep over 64
DIV/MOD programs (`q05b_gpu_shape_sweep_divmod64.json`):

| B × S (rows per GEMM) | 1×140 | 8×140 | 22×140 | 64×35 | 16×35 | 32×140 | 64×70 | 64×140 |
|---|---|---|---|---|---|---|---|---|
| exact / 64, rows in one GEMM | 64 | 64 | 64 | 64 | **1** | **1** | **1** | **1** |
| exact / 64 with `--rowblock S` (GEMMs of exactly S rows) | | | | | 64 | 64 | 64 | 64 |

The failures are not monotone in the row count (16×35 fails, 64×35 passes), consistent
with cuBLAS kernel selection. `--rowblock S` applies every linear map to blocks of exactly
S rows, so the GEMM shape no longer depends on the lane count; with it every
configuration in the sweep and the full 1,053-program run is exact. This is a gated
configuration, not a theorem: it makes the verify shape B-invariant, not equal to the
one-token shape. CPU (CSR kernels) showed no flip in any run here.

**Draft-useless regime.** Where the model itself departs from the reference (the six
programs of §3a of CANONICAL_FASTPATHS, at tokens 16,086 / 15,596 without compaction), the
reference draft is rejected every round after that point and the lane advances one
token per S-token forward. Output is still the model's greedy stream; only the speed
drops.

## 3. llmvm-fp64 / llmvm-fp32: pipelined verify on the sound tier-2 core

Code: `analysis/speculation_all/pipelined_tier2.py`, `native_draft.c` / `native_draft.py`,
`io_hybrid.py`, `fast_c3.py`; small backward-compatible edits to
`analysis/specdecode/tier2_core.py`. Tables: `make_report_minparam.py` (generated from the
result JSONs).

### 3.1 What is overlapped

Three stages run concurrently:

* **DRAFT** (untrusted, its own process): the reference interpreter resumed chunk by
  chunk — the Python `machine_draft`, or a C draft (`native_draft.c`). Chunk c is SB·K+1
  steps: SB full segments plus a one-step tail segment whose seed is chunk c+1's start.
  It emits raw states and checkpoints only.
* **PACK** (trusted checking code, 1–4 processes): `SegmentPack.add_program` + `finalize`,
  i.e. the host half of the sound rule (C0, C2, C4, C5, C6, C7). For chunk c > 0, C0 is
  replaced by **C0′**: the chunk's first checkpoint (registers + non-zero memory) must
  equal chunk c−1's tail checkpoint exactly; this check runs in the main process.
* **VERIFY** (trusted, main process): `verify_pack` with the default sound rule (C1, C3,
  C6 on the lanes), B = SB+1 lanes per chunk, eager or CUDA graph.

### 3.2 Why it stays sound

Within a chunk, C0/C0′ + C1 + C2 + C3 give Theorem S of PROOF_FASTPATH_SOUNDNESS (Z3,
`fastpath-control-z3`): the accepted prefix equals the serial run from the chunk's start
state. That start state is chunk c−1's tail checkpoint. Chunk c−1 tied it to its
lane-computed state by C2 (registers) and C3 (memory) at the seam into the tail segment,
and C0′ ties chunk c's seed to that same checkpoint. Induction over chunks gives
"accepted global prefix = serial run from boot". A chunk with a short prefix stops
acceptance, and nothing after it counts. The draft only proposes.

**Programs with I/O** (self-host: the on-machine compiler reads stdin and printf's
bytecode). The run is cut into compute stretches separated by I/O steps. Each stretch is
lane-verified. **C3-END** ties the memory at each I/O op to the lane's computed memory.
The I/O step is executed by the package's own boundary code (`CompilerABINeuralIO.dispatch`,
one persistent instance, in program order), and the shipped step's commit is applied.
**C0″** ties the next stretch's start to that executor's output. stdout is the executor's,
never the draft's.

### 3.3 Defects found and fixed on the way

* **fp64 lanes on CUDA were not exact for SHL/bitwise.** CUDA fp64
  `torch.pow(2.0, n)` is inexact at n = 11, 21, 29, 31 (2^21 → 2097151.9999999998). As a
  result, 22,882 of 200,324 SHL/OR/AND/XOR results on CUDA differed from CPU.
  - This was a false *rejection*, not an unsound acceptance: C6 (canonical state) caught
    it, and shiftmix stopped at step 4,958.
  - Fix: the tier-2 fp64 copy takes powers of two from an exact CPU-built table, so CPU
    and CUDA are now bit-identical to the shipped CPU methods (`check_pow2_copy.py`).
    shiftmix now verifies to HALT.
  - The shipped package's own bitwise path has the same CUDA dependence. The package is
    not edited here and is CPU-default.
* **C3 bug fixed:** C3 now ignores lane writes past the end of a short segment. This was
  a false rejection.
* **C3 cost:** `fast_c3.py`, a sort-based seam-memory equality, agrees with the all-pairs
  version on 160,000 lanes and cuts depth-3 compare time from 151 s to 5 s.

### 3.4 Adversarial drafts (pipelined path)

`adversarial_pipelined.py`, fp64 and fp32. Every wrong draft is cut off at a correct
prefix of the serial run, and the honest drafts are accepted in full:

| case | fp64 prefix / check | fp32 prefix / check |
|---|---|---|
| A0 honest | 323, halt verified | 323, halt verified |
| A1 wrong store, read in a later segment | 16, C3 | 16, C3 |
| A1b same, same segment (control) | 321, C1 | 321, C1 |
| A2 register jump at a seam | 16, C2 | 16, C2 |
| A3 wrong boot checkpoint | 0, C0 | 0, C0 |
| A4 false halt claim | 32, C5 | 32, C5 |
| A5a / A5b non-canonical SP | 1 / 1, C6 | 6 (honest, accepted) / 4, C1 |
| A6 printf as a no-op | 10, C4 | 10, C4 |
| P7 chunk start ≠ previous tail (Python / C draft) | 48, C0′ | 48, C0′ |
| P8 register jump at a chunk boundary | 48, C2 | 48, C2 |
| P9 memory change at a chunk boundary | 48, C3 | 48, C3 |
| IO1 wrong post-I/O state | 30, C0″ | 30, C0″ |
| IO2 wrong memory at an I/O op | 59, C3-END | 59, C3-END |

Queue jobs: `specall-adversarial-pipelined-fp32` and `-fp32-v2` (v2 adds the C-draft
attacks), both PASS. `specall-spec-adversarial-fp64-regress` (the original
`spec_adversarial.py` after the `tier2_core.py` edits) also PASSES.

### 3.5 When pipelining pays

* **GPU, C draft:** about 1.6–1.8× over serial chunks (medians of 3 interleaved runs:
  loop300k 234K → 381K, mulmod 279K → 511K). With the Python draft the gain is small or
  negative under load, because a single Python draft at ~0.3–0.5M steps/s is the
  bottleneck.
* **CPU:** the verifier is the bottleneck, so pipelining is neutral (44.0K vs 44.8K).
* **Limit:** every segment is seeded from a full copy of memory. Large-memory programs
  (the 20.93M-step self-compile, Doom) are out of reach of this core. Doom uses its own
  verifier (§4).

## 4. Doom on llmvm-fp64: sound speculation over the rest of the run

Code: `analysis/speculation_all/doom/` (`doom_verify.py`, `doom_draft.py`,
`negative_controls.py`, `plain_serial.py`, `vendor/` = copies of the doom-minparam
scripts). The continuous serial run (`run_machine_bc`, worktree doom-minparam) was not
touched. Its own checkpoint at translated step 41,500,000 was copied read-only.

**Method**

* **Draft (untrusted):** the plain-bytes reference interpreter `bytecam.FlatM3`, seeded
  from the checkpoint. Per segment (K=200) it proposes per-step (PC, AX, SP, BP), its
  byte stores, its stdout and its open-file table. It runs at ~230–450K steps/s, so the
  runs below are verify-bound.
* **Lanes:** B=256 lanes, one batched instance of the shipped `Fp64WholeFullISAVM`.
  - Each lane step calls the package's own `CleverVM.step`, the same code object the
    serial run executes for non-I/O ops.
  - I/O ops run per lane through the serial run's own `DoomIOBC.dispatch`, committed as
    its I/O branch does.
  - Memory is byte-coherent per lane, via the same shim.

**Checks**

* **C0:** the checkpoint digest is recomputed before anything is accepted.
* **C1:** registers match at every step.
* **C2:** holds by construction. Each segment's seed registers are the previous step's
  state, which C1 already verified.
* **Memory seams:** each segment's starting memory is built by the *verifier* as
  checkpoint memory plus the draft's earlier byte stores, never a draft snapshot. Checking
  the draft's stores for each segment against the bytes the lane actually stored is then
  exact full-memory seam equality, the hypothesis of Theorem S.
* **I/O seams:** stdout chunks and the file table must also match.
* **C6:** registers must be integers, and every memory access of the selected op must
  lie in [0, 2^32−8].
* **One assumption is argued, not proven:** the shim always stores a 4-byte cell as the
  word composed from its bytes.

| run (CPU, 3 verifier processes + 1 draft process, 1 thread each, load 72–99) | steps | wall | accepted steps/s | result |
|---|---|---|---|---|
| 41.5M → HALT at 97,552,051 | 56,052,051 (128,294 lane-executed I/O steps, 128,001 PUTCHAR) | **608 s** | **92,174** | all accepted, HALT verified, stdout 135,377 bytes, sha `f2a03561113d068a` == the earlier full to-HALT run (`bytecam_chain_0_to_halt.json`) |
| 10M window 41.5M–51.5M | 10,000,000 | 125 s | 79,779 | all accepted (0 I/O steps) |
| 250K cross-check window | 250,000 | — | — | end digest `c3328b8f1e379a06` == the continuous serial run's own checkpoint at 41,750,000 |
| plain: shipped machine + shim, B=1 | 20,000 | 46.8 s | 427 (this load; the continuous run logs ~575) | end registers == draft |

**Whole program, boot → HALT, one run (2026-11-24, `doom_verify.py --boot`).**
- **Start state.** It is built inside the verifier by the same code the serial runner uses
  at step 0: `run_machine_bc.build`, the shipped machine plus shim loaded from the program
  image. Its digest (`0c400719…`) must equal the plain-bytes reference's boot digest.
- **No seeding.** No saved checkpoint and no digest-linked segments were used. It was one
  `doom_verify` process: the draft in the main process plus 4 verifier worker processes,
  1 thread each, CPU, load 93–98.

| steps | wall | accepted steps/s | I/O steps executed by lanes | result |
|---|---|---|---|---|
| **97,552,051 (0 → HALT)** | **1,150 s** | **84,792** | 129,457 | all accepted, HALT verified; verified stdout (135,377 B, sha `f2a03561…`) == the reference's stdout; title-frame line sha256 **`2e883404c9eb…`** (== golden); worker RSS ≤ 570 MiB |

The serial shipped machine runs at 427 steps/s under this load (~575 in the continuous
run). Derived: the same 97.55M steps would take 63 h at 427/s and 47 h at 575/s.
Result: `doom/results/boot_to_halt_cpu_w4.json`.

**Looping E1M1 image, from boot, every step checked (`doom/e1m1_verify.py`).**
The image is `doom_interactive_level32.c4img` (sha `34e412e3…`). Two things were added to
the doom_verify verifier:
1. The signed-divide translated stream (`translate_signed.py`). The machine's DIV/MOD are
   unsigned; the bridge code runs on the machine itself.
2. The interactive host rules of `doom_indefinite/common.py` (fd-0 input feed, frame
   detection) as checked seam state. The state is pending input, owed input, frame count,
   read count, and the current line's length and prefix. The draft proposes it at every
   segment start, and each lane must end in exactly the next segment's proposal
   (C3_seam_io).

The start state is built by the shipped machine from the image; C0 requires machine ==
reference boot digest. Frame hashes are computed from the verified stdout as
`common.Host` computes them, and compared with the committed c4vm32 reference.

| run (CPU, 7 verifier workers + 1 draft process, load 88–115) | steps | wall | accepted steps/s | frames | frame hashes |
|---|---|---|---|---|---|
| boot → frame 11, scripted keys (the committed 26-frame script) | 434,534,400 (1,541,525 lane-executed I/O steps) | 3,353 s | 129,604 (draft-bound: draft 139K/s) | **12** (frame 0 at 1,693 s; frames 1–11 every 145–160 s, ≈0.0067 fps) | **12/12 == committed c4vm32**; verified stdout == draft stdout |

Negative controls (`--tamper`, 1M steps from boot, each rejected where predicted):

| tamper | predicted step | rejected at | check |
|---|---|---|---|
| wrong signed quotient (AX after the first DIV) | 82 | 82 | C1 |
| wrong pending input byte at a seam | 600,000 | 600,000 | C3_seam_io |
| wrong frame count at a seam | 800,000 | 800,000 | C3_seam_io |
| honest | — | all 1M accepted | — |

The input-byte control tampers the claimed input-feed state at a seam. A tampered READ
result inside a segment (the input bytes written to memory) is covered by the existing
memory-delta control, but it was not run at an actual fd-0 READ: the first such READ
comes after frame 0, about 228M steps in.

**Measured vs derived.**
- Measured: the speculative verifier covered the remaining 56.05M steps in 608 s.
- Derived: those 56.05M steps at the serial run's ~575 steps/s would take about 27.1 h
  (rate × steps, not run).
- Not done: the first 41.5M steps were not re-verified speculatively.
- The whole 97.55M-step program was then run from boot (above): 1,150 s, measured.
- Pending: when the continuous run reaches 51.5M, its digest can be compared with the
  10M window's end digest `01867d51…`.

**Negative controls** (`negative_controls.py`, PASS). Each one is rejected at the
predicted step and check:

| tamper | rejected by |
|---|---|
| wrong AX in one step | C1 |
| wrong register at a seam | C1 |
| wrong stored byte | C3 memory |
| a byte the draft never stored | C3 memory |
| wrong printf output | C3 I/O |
| wrong AX after a printf | C1 |
| wrong file offset at a seam | C3 I/O |
| tampered checkpoint | refused (C0) |

The honest drafts are accepted in full. The three I/O controls start from a checkpoint
the draft produced at 61.47M, so they test rejection only. GPU was not used for Doom.

## 5. Proposed FEATURE_MATRIX text (not applied)

Columns: 0.5B · fp64 · fp32.

**Speculation (draft→verify)** / **Acceleration: draft → verify**:

* 0.5B: `Sound greedy speculative decoding on the lean runner (c4_min/spec_qwen05b.py,
  2026-11-24). The reference draft proposes; one causal chunk forward (input_ids only,
  default causal mask) verifies; the longest argmax-matching prefix plus the model's own
  next token is emitted. The output is the model's greedy stream by construction in exact
  arithmetic, and token-for-token equality with the plain loop is measured: corpus88 88/88
  identical to the recorded plain AR streams; 3/3 identical to the package run_ar on GPU;
  96/96 adversarial runs (7 wrong-draft kinds) identical to plain and package plain.
  1,096 corpus 1096/1096 (1,082 uncompacted incl. 1053/1053 ≤9,000 tokens on GPU and
  CPU; 14 with compaction); the 6 uncompacted misses diverge at the same tokens as plain. GPU B=1: 968 tok/s vs 19.3 package plain and 204 lean graph; GPU 64 lanes:
  6,569 tok/s on 1.28M tokens; CPU 1 thread: 283 vs 69 tok/s lean plain. Needs
  --rowblock on GPU (GEMM-shape DIV/MOD flips otherwise: 189/1,053 at B=64). Contended
  machine.`
* fp64: `Pipelined sound tier-2 (analysis/speculation_all/pipelined_tier2.py): the C
  draft, trusted packers and lane verifier run concurrently; chunk seams are tied by a
  1-step tail segment and C0′. GPU graph median 381K (loop300k) / 511K (mulmod) accepted
  steps/s, vs 234K / 279K for serial chunks and 428 / 375 for plain step(). 1,096 corpus
  1096/1096 (84,908 steps). Self-host 3/3 (I/O hybrid: shipped I/O executor, C3-END,
  C0″). Self-emulation depth 3 in 41 s on GPU (1,437,850 steps). Doom: 41.5M → HALT
  (56.05M steps incl. 128,294 I/O steps) verified in 608 s on CPU (92K/s vs 427–575
  serial), stdout sha == serial. Adversarial A0–A6, P7–P9, IO1–IO2 rejected at serial
  prefixes. CUDA fp64 pow(2,n) inexactness fixed in the tier-2 copy (exact table).`
* fp32: `Same pipeline: GPU graph 406K (shiftmix) / 315K (loop300k) with the C draft,
  vs 20–23 plain; 1,096 corpus 1096/1096; self-host 3/3; self-emulation depth 3 pass (GPU
  296 s, CPU 1,382 s); adversarial gate PASS (queue specall-adversarial-pipelined-fp32-v2).`

**Pipelined verify** (was "not ported" on all three): 0.5B `n/a as a separate stage —
the draft is the precomputed reference trace (≈2M steps/s), and the device-side
acceptance keeps rounds sync-free` · fp64 / fp32 `built (text above)`.

**Max full-ISA throughput** — append to the 0.5B cell: `speculative: 6,569 tok/s
(188 VM steps/s) over 1,053 corpus programs on one GPU, 968 tok/s at B=1; token-exact on
the gated sets.`

## 6. Caveats and what was not done

* The 0.5B equality with the plain loop is measured, not proven: chunked verification
  is a different float shape. It is gated per configuration: GPU `--rowblock S` with
  S ∈ {35, 70, 140}; CPU CSR at S ∈ {35, 70, 140}. Without rowblock, GPU B·S GEMMs
  flip DIV/MOD bytes.
* The 1,053-program ≤9,000-token set and the long sets are compared against the
  reference trace. The reference equals plain greedy on every program where plain was
  run: the 88, the 3 GPU programs, and the 8 CPU-bench programs. The full 1,096 was not
  run through the package's plain loop, which would take ≈14 h at 25 tok/s.
* After a genuine model divergence from the reference, the draft is useless and a lane
  advances one token per round. This was seen on the six programs of §2.4 without
  compaction.
* CPU 0.5B speculation is attention-FLOP-bound at long contexts (3–4× there).
* Lanes + compaction are not combined: compaction runs host-driven at B=1.
* fp64/fp32 rates varied up to about 2× between identical runs under this load.
  Medians of interleaved runs are quoted where available.
* **Build.** Every 0.5B number here is for **v1**, the canonical package weights (state
  dict `5bccf8bb…`, `weights/llmvm_qwen05b.sparse.npz`, builder
  `autonomous_qwen05b_divmod_endpark.py`). When this was finished, `rebuild/05b-v2` had a
  candidate (`2a1b0264…`) that fails one gate and is not swapped into the package
  (REBUILD_05B_V2.md). v1 therefore remains canonical. `--model-source` / `--npz` take a
  builder module and its sparse export, so v2 is gated by pointing at its files. The
  rowblock/S configuration must be re-gated for it.

## 7. Rerun

```bash
cd c4_release/c4_min
# 0.5B gates (GPU: dense + graph + rowblock; CPU default csr)
CUDA_VISIBLE_DEVICES=0 python spec_qwen05b.py --stage gate --set corpus1096 --device cuda:0 \
    --graph --batch 64 --S 140 --rowblock 140 --max-tokens 9000
python spec_qwen05b.py --stage gate --set corpus88 --batch 4 --S 140 --shard 0 6
python spec_qwen05b.py --stage adversarial --set corpus88 --ids 150 875 1046 0 400 800 --S 70 --compare-plain 1
python spec_qwen05b.py --stage longrun --set corpus1096 --S 140 --compact-tokens 9000
python spec_qwen05b.py --stage bench --bench-plain --set corpus88 --shard 0 11 --S 140
# a rebuilt 0.5B: add  --model-source <builder.py> --npz <its sparse export>
cd ../analysis/speculation_all
PYTHONHASHSEED=0 python pipelined_tier2.py long --machine fp64 --device cuda:0 --mode graph --B 4096 --K 250 --native
PYTHONHASHSEED=0 python pipelined_tier2.py corpus --machine fp64 --device cuda:0 --mode graph --B 4096 --K 64
python adversarial_pipelined.py --machine fp64
python make_report_minparam.py
python doom/doom_verify.py --help ; python doom/negative_controls.py
```
