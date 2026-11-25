# Status map: tests and proofs for every claim (2026-11-25)

*[draft — AI-written, pending review]*

This supersedes `STATUS_MAP_2026_11_23.md`, which is kept for its job table and history. Each
row is a `FEATURE_MATRIX.md` claim or a `COVERAGE_CHECKLIST.md` item. Sources: commits merged
into `minflop-canonical` up to 1053c4ca, queue verdicts in `~/c4_runs/proof_queue/done/`
(snapshot 2026-11-25 ~00:45 local), and the latest commits of in-flight branches (marked
**IN PROGRESS**). No new experiments were run for this map.

**Test words:** PASS (date, job or commit) · FAIL · STALE (the run was on other weights or code)
· IN PROGRESS (branch) · QUEUED · UNTESTED. **Proof words:** PROVEN (job, domain) · BATTERY ·
OPEN · REFUTED. TEST jobs report "PROVEN" in the queue; here they are written PASS.

## Builds under test

| model | build | status |
|---|---|---|
| llmvm-qwen2.5-0.5b | **v2**, state dict `8306321d…` (915,996 non-zeros), merged a07f1a1f; package `release/llmvm-qwen05b` 906e88d1 | not uploaded; v1 `5bccf8bb` recoverable |
| llmvm-fp64 | `hf_release/c4-vm-minflop` (v1, uploaded); **`c4-vm-minflop-v2`** (SP/BP wrap, merged de299fe8) | v2 swap pending owner |
| llmvm-fp32 | `release/llmvm-fp32` 218b8934 | not uploaded |

## Open defects and refutations (all models)

1. **0.5B divide is not token-order-invariant.** Under a legal fp32 summation order
   (positive-first or negative-first, products rounded), `mod_below` emits 0 instead of 254 at
   position 111. Jobs: `ca-cif-ordercex-divgate-posfirst/-negfirst`, REFUTED. Localized to L21
   `down_proj` (bee59e4e). CSR, COO, reversed COO and GPU orders pass. Fixing it needs a divide
   redesign (checklist G).
2. **0.5B divide pipeline is not value-exact in every order.** The L3 accumulator is 15 vs
   22.5 grid units (`ca-cif-internal-order-cex`). Item 1 shows the effect at token level.
3. **CIF assumption A5 is false for this machine's torch silu**, CPU and CUDA: silu(−88.72)
   returns −0.0 where A5 needs ≈ −2.6e-37 (`ca-cif-impl-cpu-2of8`, `ca-cif-impl-cuda`). The
   7 other CPU shards PASS. So the CIF certificates (battery 11/11 etc.) hold only for
   executions whose silu meets A5. The rule needs widening and a re-run.
4. **0.5B live-read age limit.** Reads of values written more than ~12K tokens earlier lose to
   the zero sink. Bracketed at [11,956, 12,070] (`PROOF_05B_MEMORY_READ_PATH.md`,
   `KV_EVICTION_05B.md`). Six rec_fib programs need compaction. Two fixes are IN PROGRESS:
   v3-memhead and v2-reach (rows Q22–Q23).
5. **Lane-verifier holes (Doom/E1M1)**: short rounds, fd basename, non-hex frame, Packer chunk
   label, I/O-hybrid stdout, `--resume` stale cells. All **FIXED** and regression-tested
   (`FIX_SPEC_VERIFIER_SOUNDNESS.md`; `svfix-cex-*` PASS). Re-runs: Doom boot→HALT, corpus,
   self-host, long runs, negative controls and fp32 self-emulation stand. **Still QUEUED:**
   E1M1 12 frames (`svfix-rerun-e1m1-12frames`) and fp64 self-emulation (`svfix-rerun-selfemu-fp64-r2`).
6. **fp64 v1 step horizon.** `ADJ -1; JMP 0` diverges at step 4,194,305; 524,285 steps are
   proven (`minparam-x4-long`, `ca-mpstep-compose`). **Fixed in v2** (no step bound,
   `fp64h-compose-v2`), but v1 is what is uploaded until the swap.
7. **fp64/fp32 DIV/MOD are unsigned.** Doom's signed divide is a driver-side translated helper
   (`DOOM_INDEFINITE_AND_SITE.md` §1.2).
8. Latent and variant-only: fp32 byte cell wrong from 2^24+1 (`bytemem-fp32`; variant, not
   shipped); fp64 lock-step `step()` batching with I/O lanes (`opt-minparam-lockstep-io-cex`,
   expected; guarded fail-closed since 11-23).

Resolved since 11-23: the 0.5B step-2 STK fault (v2, 464/464), the zero-sink horizon (v2 END
sinks, PROVEN), the phase horizon (v2, 32,767 PROVEN), the fetch reach (v2), the fp32 radix-16
digit-2 leak (v2), the unsound `verify_pack` (sound C0–C7 is the default), the own-forward
corner opcodes (`fixsv-ownforward-tv`), the census script (6a8a4af0), the shim wrap D1/D2
(installed, b6131e25), and U-BIT32 ("unknown", now PROVEN).

## llmvm-qwen2.5-0.5b (v2 unless stated)

| # | claim | test | proof | next |
|---|---|---|---|---|
| Q1 | shape, 494,032,768 dense / 915,996 non-zero, sha `8306321d` | PASS: `tests/test_v2_build.py`, package smoke 5/5 (REBUILD_05B_V2 §1, §6) | dump == fresh build (`05b-memread-*-v2d`) | — |
| Q2 | vanilla `transformers`, `input_ids` only, causal | PASS: package smoke + slow, CPU 6 / GPU 7 passed | structural | — |
| Q3 | 35 tokens per step; decode and fetch | PASS (all gates) | decode lemma; fetch for all 65,536 PCs, Δ and positions ≤ 32,767 PROVEN (`05bstep-*-v2d`) | — |
| Q4 | whole ISA except I/O | PASS via corpus | per-byte units 186 PROVEN cond. H_ROW; H_NOM PROVEN; SHL/SHR all 2^64; MUL column digits OPEN | H_ROW for all contexts |
| Q5 | DIV/MOD operands | **PASS**: 464/464 + 5,200/5,200 CPU+GPU; edge set 20,402/20,402 (967356b8) | radix-16 digits, L2 setup incl. FMA PROVEN; **token order invariance REFUTED** (defect 1) | divide redesign |
| Q6 | corpus 1,096 | **PASS** 1,096/1,096 on v1 through the package loop (96be2f83); v2 lean 1,082/1,088 uncompacted + 6/6 compacted; 8 beyond the window 6/8 at hand-off (REBUILD_05B_V2 §3) | BATTERY | finish v2's 2 longest with compaction |
| Q7 | per-trace order invariance (CIF) | box check PASS (`ca-cif-box-check`) | battery 11/11 PROVEN (`ca-cif-battery-r2`), conditional (defect 3); divide gate 19/31, edge grid 59/87; corpus88 QUEUED/RUNNING | widen A5 |
| Q8 | A5 summation-order flips | PASS: CSR/COO/rev-COO 0/6,089 (v1: COO 37) | see Q5, Q7 | — |
| Q9 | memory read path | PASS (`pshgap` 35/100/500) | parks, memcam, END zero sinks, phase compensation to 32,767 PROVEN (18 `05b-memread-*-v2d`); H1 PROVEN; latest-wins gaps ≥ 24 PROVEN, gaps 8–14 BATTERY 10/10 | — |
| Q10 | compaction | PASS (88/88 forced; 100,066-token run; long programs) | invariant Z3 + Lean G0–G6 PROVEN; census incl. H1 PROVEN (`05b-compaction-*-v2d`, `ca-mem05b-h1-nonkey-margin`) | ship the driver in the package |
| Q11 | KV eviction (opt-in) | PASS: 1,082/1,088; long runs; HF loop 3/3; bit check 76/76 (KV_EVICTION_05B) | dominance, policy code, Lean, fp32 underflow PROVEN (`kvevict05b-*`) | package module (proposed) |
| Q12 | throughput | v1 only: plain 19.3–25.0 tok/s GPU; lean 70 CPU; spec 968 B=1 / 6,569 at 64 lanes | lean exact-zero skip PROVEN on v2 | re-gate spec `--rowblock` on v2 (`ca-test-gpu-norowblock-v2`: no result line) |
| Q13 | self-host | **IN PROGRESS** (`feat/05b-selfhost-paging` 67713cd5): one-liner and if/else exact on v2-reach; loop not done | 43 `selfhost05b-*` PROVEN (paging, reach, init, ABI) | loop compile; owner decision on v2-reach |
| Q14 | emulation A–D | **IN PROGRESS** (`feat/05b-emulation` 6c56f301): code only | — | — |
| Q15 | I/O | **IN PROGRESS** (`feat/05b-io` 20d5f314): battery 5/5 lean + HF; corpus with I/O 960/960 so far | `io05b-p1/p2/p3-*` PROVEN | GPU gates queued (`io05b-gpu-gate-*`) |
| Q16 | Doom | **IN PROGRESS**: not reachable with this memory layout (1,048 exact steps) | — | needs a new memory representation |
| Q17 | SGD-stable | v1: NOT stable (A5_CANONICAL_05B_BASIN). v2: not stable; `bounded_decode` variant **IN PROGRESS** (a4928186) | — | — |
| Q18 | step anatomy, KV size | derived: 24 KiB per token stock; lean 511 floats per position (KV_EVICTION_05B) | — | — |
| Q19 | HF package | v2 dir prepared, smoke 5/5 | — | upload is an owner decision |
| Q20 | v3 memory head (age limit removed) | **IN PROGRESS** (`rebuild/05b-v3-memhead` bee59e4e): rec_fib 727 exact uncompacted | live hit wins at every age, positions ≤ 32,767 (`05b-memread-memcam-*-v3`, 16 PROVEN) | doc gates are placeholders |
| Q21 | spec decode | PASS on v1: 88/88 == plain AR; 1,096/1,096; 96/96 adversarial | PROVEN per CIF-certified program (subject to defect 3) | v2 re-gate |
| Q22 | train from random | **IN PROGRESS** (`train/byteexact-from-random` 4e1b1662): rung 1 (fp64 shape) 1,096/1,096 per step; rung 2 (0.5B shape) 0/77 | `tfr-masked-seed0-*`: unit, step and cmp shards PROVEN; div shards re-queued | — |

## llmvm-fp64

| # | claim | test | proof | next |
|---|---|---|---|---|
| F1 | 21 / 217 / 444; 182,784 dense | PASS (`test-minparam-census`; script fixed 6a8a4af0) | n/a | — |
| F2 | composed step | PASS via corpus | v1: PROVEN 172/172 + compose for 524,285 steps; v2: 36/36 ops + `fp64h-compose-v2`, no bound | v2 swap |
| F3 | step horizon | v1 FAIL at 4,194,305 (expected); v2 `fp64h-x4-long-v2` QUEUED | see F2 | — |
| F4 | fetch, CAM memory | PASS | PROVEN unbounded (`ca-mpstep-camfetch-r3`) | — |
| F5 | corpus 1,096 per step | PASS v1 (84,908/84,908); v2 `fp64h-corpus-perstep-s0..3` 1,096/1,096; fixed verifier `svfix-rerun-corpus-fp64` | BATTERY | — |
| F6 | self-host | PASS: three programs on v1 (11-23) and v2 (`fp64h-selfhost-*`); spec `svfix-rerun-selfhost-fp64` | BATTERY | — |
| F7 | own-forward 7/7 + post-fix gates | PASS (`test-fp64-ownforward-*`, `fixsv-ownforward-gate-*`) | emulator ≡ machine PROVEN (`fixsv-ownforward-tv`) | — |
| F8 | depth 2 / depth 3 | PASS (11-23; v2 `fp64h-selfemu-d2`); `fp64h-selfemu-d3`, `svfix-rerun-selfemu-fp64-r2` QUEUED | — | — |
| F9 | Doom boot→HALT, one process | **PASS** under the fixed verifier (`svfix-rerun-doom-boot-halt`) and on v2 (`fp64h-doom-boot-halt`) | shim word-cell invariant PROVEN on the verifier's domain (`ca-verify-shim-*`) | — |
| F10 | Doom E1M1 12 frames | PASS 11-24 on the pre-fix verifier (96a87267); fixed-verifier re-run QUEUED; negative controls re-PASS (`svfix-rerun-e1m1-neg`) | E1M1 seam PROVEN for event sequences ≤ 6 + Lean | wait for `svfix-rerun-e1m1-12frames` |
| F11 | serial plain continuous Doom run (extra evidence) | IN PROGRESS (not committed; `~/c4_runs/doom_fp64_continuous/`) | — | — |
| F12 | spec throughput | PASS (SPECULATION_ALL_MODELS §1) | pipelined verify PROVEN (Lean; 2^14-draft family EXH); Packer label fixed | — |
| F13 | browser demo | PASS: deployed copy E1M1 12/12, title, 6/6 tampers, fixed JS (7efa493c, not yet merged) | — | merge 7efa493c |
| F14 | stale Nov-13 artifacts | `ca-stale-gather-ffn-gpu`, `-fused-cells-gpu-r2`, `-sorted-kv-gpu`, `gaps-stale-deployed-fp64pkg`: PROVEN | `ca-stale-optpasses-fp64pkg-r2`, `-a1-interp-proof-rerun…` RUNNING | — |
| F15 | throughput 793–810 steps/s | PASS 11-18 (idle host); 220–400 under load 11-23 | n/a | re-bench when the host is idle |
| F16 | SGD research construction | PASS 11-23 | — | — |
| F17 | 35-byte-frame cells | **IN PROGRESS** (`feat/minparam-35byte-frames` 631285b5): 88/88, 1,096/1,096, battery 1,320/1,320 | `mpframes-fp64-*` PROVEN incl. stepcore Z3 | — |

## llmvm-fp32

| # | claim | test | proof | next |
|---|---|---|---|---|
| S1 | 26 / 332 / 2,418; 956,992 dense | PASS (`test-minparam-census`) | n/a | — |
| S2 | composed step, every number of steps | PASS via corpus | PROVEN (`ca-mpstep-step-fp32` 172/172 incl. PRTF, `ca-mpstep-compose`, units incl. U-BIT32) | — |
| S3 | corpus 1,096 per step | PASS (84,908/84,908; `svfix-rerun-corpus-fp32`) | lane datapath vs machine BATTERY | — |
| S4 | self-host, three programs | PASS (`test-fp32-selfhost-*`, b1ea3e3b, `svfix-rerun-selfhost-fp32`) | BATTERY | — |
| S5 | own-forward 7/7 | PASS (loopsum 33b9847f, divide, helpers post-fix) | generator TV proven on fp64 | re-run loopsum/divide on the fixed generator |
| S6 | depth 2 / depth 3 | PASS: depth 3 exit 15 under spec (fe145633; `svfix-rerun-selfemu-fp32` 7/7) | — | — |
| S7 | Doom | **IN PROGRESS** (`feat/fp32-doom-and-sgd` c8fc4652): boot→HALT 97.55M; E1M1 12/12 | negative controls PASS (`fp32doom-*`) | confirm the fixed-verifier `live` mask; merge |
| S8 | spec throughput 315K–406K | PASS | as fp64 (`svfix-pipe-adv-fp32` PASS) | — |
| S9 | SGD | **IN PROGRESS** (f34b37df): 1,096/1,096, recovers from σ=1e-3 | — | — |
| S10 | 35-byte-frame cells | **IN PROGRESS** (631285b5): 88/88, 1,096/1,096 | `mpframes-fp32-*` PROVEN except stepcore (RUNNING) | — |
| S11 | HF upload | packaged, 88/88 | — | owner decision |

## Proposed rows for other docs

None. This refresh applied the proposed texts from REBUILD_05B_V2 §5, SPECULATION_ALL_MODELS §5,
CANONICAL_FASTPATHS §6, KV_EVICTION_05B §8, PROOF_COMPLETE_ALL §8, FIX_FP64_HORIZON §8 and
WEB_CANONICAL_DEMO directly, in shortened form, to `FEATURE_MATRIX.md`.
