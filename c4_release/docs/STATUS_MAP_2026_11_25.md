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

**2026-12-05 integration refresh:** rows added in "Rows added 2026-12-05" below (from the
merged docs' proposed STATUS_MAP text); rows above that section still read as of 2026-11-25 —
where a 12-05 row covers the same claim, the 12-05 row wins.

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

## Rows added 2026-12-05 (integration of order-gaps, selfhost-levels, frames-unbounded) *[draft — AI-written, pending review]*

Proposed STATUS_MAP text from `SPEC_05B_EVERYWHERE.md` §9, `TRAIN_FOLLOWUPS.md` §4,
`REBUILD_05B_ORDER_GAPS.md` §7, `SELFHOST_LEVELS.md` §9, `REBUILD_05B_V5_UNBOUNDED.md` §8 + §10–11,
`FRAMES_UNBOUNDED_EVICTION.md` §8 and `SIGNED_DIVMOD.md` §8, applied as written (counts and caveats
unchanged), plus the integration checks run on `integrate/2026-12-05`.

### Builds (0.5B) reproduced at integration (CPU, `state_dict_sha256`, branch `integrate/2026-12-05`)

| build | expected | reproduced |
|---|---|---|
| v2 `build(version=2)` | `8306321d` | yes |
| v3 | `e7aad237` | yes |
| v4 | `3528187f` | yes |
| v4 + signed | `c92176ac` | yes |
| v4 + `fixes=('mul',)` | `a7339143` | yes |
| **v5 `build(version=5)`** | `b64acf40` | **NO: `ffb84d96`** — also on the unmodified `minflop-canonical` tip 73351d13; introduced by `e92c3261` (v5f anchor move + flag lane), whose parent `1044065d` builds `b64acf40`. The v5c gates/proofs (V5-1..V5-5) are on `b64acf40` |
| v5 (current builder) + `fixes=('mul',)` | — | `e3f2017c` (built only; no gates) |

### llmvm-qwen2.5-0.5b

| # | claim | status / test | proof level |
|---|---|---|---|
| S5-1 | `--rowblock` re-gate | PASS: no rowblock needed on v2/v3/v3+v4b (1,053/1,053; DIV/MOD sweep 64/64 ×3 shapes); v1 control 3/64 | TEST |
| S5-2 | 1,096 under spec | v2 1,082 + 14 compacted; v3 1,088 + 8; v3+v4b 1,088 + 8 (all 1,096/1,096) | TEST |
| S5-3 | adversarial (plain path) | 96/96 vs lean and package run_ar, on each of v2/v3/v3+v4b (localq `spec05b-adv-cpu-*`) | TEST |
| S5-4 | I/O under spec | asm 5/5 + 23 wrong drafts, argv 2/2, tool small 2/2 + 6 wrong drafts, hello + 4 wrong drafts, on all three I/O builds; corpus and C sets SPEC_05B_EVERYWHERE §4 | TEST |
| S5-5 | eviction + spec | corpus88 88/88 == plain evicting loop (v2, v3); loop_sum:37 == plain; adversarial 24/24; mutant caught | TEST |
| S5-6 | self-host / emulation under spec | v3+v4b one-liner + if/else exact; v3 one-liner exact; emulation A PASS, B 6/6 (v3+v4b) | TEST |
| OG-1 | MUL accumulators order-free exact, all a and b | PROVEN `ogmul-mul-order-free` (+ provenance) | PROVEN |
| OG-2 | CIF lemmas UNI / CLR / HULL (certifier) | box-check PASS (local, psh_add + si_li × 3 orders; queue `ogmul-cif-box-check`) | TEST |
| OG-3 | prompt-row interval blow-up (151 / 425 / 875 class) | closed: v4 divide + HULL; only memory reads remain | — |
| OG-4 | memory latest-wins (`chained` 196–199, 550/551 STK reads) | OPEN: a real F-sensitivity of the spline phase compensation; v5 design | OPEN |
| OG-5 | gates on a7339143 | 464/464, 5,200/5,200, edge 20,402/20,402, corpus88 88/88, I/O 5/5 + 5/5 + 2/2, literal-loop 12/12, corpus 1,096 lean 1,053/1,053 + 35/35, self-host one-liner exact (REBUILD_05B_ORDER_GAPS §5); CIF queue jobs `ogmul-cif-*` were pending at that doc's writing | TEST |
| V5-1 | anchor readouts (fetch L0 h5, memory L9 h0), every N in [33, 2^24) | PROVEN EXH `05b-v5c-readout-{fetch,memory}-{0..3}of4-r2` | PROVEN (on b64acf40) |
| V5-2 | memory CAM without recency: hit / zero sink at every N < 2^24, every age | PROVEN `05b-v5c-memcam` (given V5-1, E_RAW, eviction invariant) | PROVEN, conditional |
| V5-3 | FIXED selector bank under fp32 RoPE | PROVEN N < 12,582,912 (`05b-v5-selbank-00..11of16`); REFUTED from 12,917,856 (shard 12). v5h: `05b-v5hio-selbank-*` PROVEN 16/16 for every N < 2^24 | PROVEN / REFUTED |
| V5-4 | gates | 1,096/1,096; 1M ×2; 10M 2/2 exact (10,079,826 and 10,247,266 tokens); DIV/MOD 464 / 5,200 / edge 20,402/20,402; jump 10M 182/182, 14M 182/182; HF loop to 14M | TEST |
| V5-5 | eviction invariant (≤ 1 key per byte, a sink within 68) | runtime monitor, 0 stops; not machine-checked | — |
| V5-6 | v5h `04b4999c` gates (signed reference, eviction + spec) | 1,096/1,096; asm I/O 4/4; C stdout 5/6 at §10.6 (print_ints fixed by the signed-safe libc, §11.2); stdin 5/5; argv 1/1; self-host L1 one-liner and if/else exact (REBUILD_05B_V5_UNBOUNDED §10.6, §11.1) | TEST |
| V5-7 | v5i `b5c793ba` mid-run input | asm 5/5 incl. READ request; C stdin 6/6 incl. `interactive`; argv 1/1; L0 g0 veto has no separate proof (§11.3) | TEST |
| SD-1 | signed DIV/MOD (fp64 v3 / fp32 v2 / frames / 0.5B opt-in) | verdicts in `SIGNED_DIVMOD.md` §7 (snapshot 2026-11-25; many jobs were still queued then). Bridge obsolete for fp64 v3 (Doom title + E1M1 12/12 without it) | mixed (see §7) |
| F-train-v4 | 0.5B v4 SGD basin | v4 basin = v2 basin (~10 ulp-weights on divmod34; every failure a DIV/MOD program; AdamW recovery diverges); bounded_decode + v4 non-divide basin σ 1e-5; attribution: divide recurrence, early digit stages worst | BATTERY |
| F-train-unitwise | 0.5B unit-wise from random | 47.7 % of constrained FFN units exact (8,972 = canonical), composed 0/62 (diag 55/62, corpus-88 87/88); divide proofs REFUTED on the trained units; local data not exhaustive (3,450 never-fired, 6,393 inequality-only units) | REFUTED (divide units) |
| SH05-1 | self-host levels, 0.5B | L1 PASS (v3+io one-liner, 929,741 tokens); L2 does not fit; L3/L4 blocked by L2; L5a depth 1 PASS (5-, 7-, 22-step targets); L5b does not fit (SELFHOST_05B_LEVELS §0) | TEST |

### llmvm-fp64 / llmvm-fp32 (runtime R and frames F)

| # | claim | status / test | proof level |
|---|---|---|---|
| F6a / S4a | self-host L1, R and F, code+data | PASS 3/3 × 4 cells (`results/*_l1_local.json`, `frames_*_local.json`) | TEST (fixed set) |
| F6b / S4b | self-host L2, R | PASS fp64 and fp32: 22,455,206 verified steps, listing == host == seed | TEST (one run, every step verified) |
| F6c | self-host L3a/L3b/L4, R fp64 | PASS | TEST |
| S4c | self-host L3a, R fp32 | PASS; L3b/L4 not finished (run killed by reboot) | TEST |
| F6d | self-host L2, F fp64 | not finished (run killed by reboot): 210,000,000 tokens exact (6,000,000 steps), no mismatch | TEST (partial) |
| S4d | self-host L2, F fp32 | FAIL at token ~16.7M (2^24 positions), by design | — |
| F-train-fp32 | fp32 limb machine trained from random (masked) | 1096/1096, 84,908 steps; unit lemmas 18/18 PROVEN (`tfu-fp32-*`) | PROVEN (units) |
| FUB-1 | frame networks: arbitrary run length with bounded KV | done (merged 2026-12-05): 1096/1096 with eviction per build; long runs 3/3 exact (10,749,621 tokens; fp32 from row 12,777,216 to 23,528,457); U1–U5, heads, embed/unembed, stepcore PROVEN (`fub-*`) | PROVEN + TEST |
| FUB-2 | Doom on frames | blocked by the frame codec (16-bit instruction index, missing opcodes), not by the cache | — |
| INT-1 | integration check 2026-12-05 (CPU, merged code) | all 14 frame fingerprints reproduce (bounded, unbounded, signed, I/O); corpus 1,096 shard 0/16 signed 69/69 fp64 (`dee00d9b`) and fp32 (`997d312c`); shard 1/16 unbounded+eviction 69/69 fp64 (`a0edd29c`) and fp32 (`514959f5`); shard 2/16 bounded fp64 69/69; corpus88 fp32 unbounded+eviction from row 2^31+5 88/88; `check_unbounded` fp64 PROVEN; further rows in the integration report | TEST (sample) |
