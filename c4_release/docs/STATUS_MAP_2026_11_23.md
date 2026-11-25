# Status map — tests and proofs for every claim (2026-11-23)
*[draft — AI-written, pending review]*

> **Superseded by `STATUS_MAP_2026_11_25.md`** for current status. Kept unchanged below as a
> record of the 11-23 snapshot and its test-job table.

Snapshot **v6, 2026-11-23 22:25 local** (v1 18:30 … v5 21:45). 21 of 22 TEST jobs done, all PASS; one running. Rows = `FEATURE_MATRIX.md` rows + `COVERAGE_CHECKLIST.md`
items, one table per canonical model. Packages tested ("current"):

| model | package | build id |
|---|---|---|
| llmvm-fp64 | `hf_release/c4-vm-minflop` on `minflop-canonical` 8889f499 | code last changed 92360fc2 (11-16); code sha256 `80fd9ee6…` [^h] |
| llmvm-fp32 | `release/llmvm-fp32` 218b8934, `hf_release/c4-vm-minflop-fp32` | code last changed 16b533a2 (11-19); code sha256 `c1554e7a…` [^h] |
| llmvm-qwen2.5-0.5b | `release/llmvm-qwen05b` 3b550cc2, `hf_release/llmvm-qwen2.5-0.5b` | END-park, state-dict `5bccf8bb…ee09`; builder sources == `minflop-canonical` (a9127801, 11-23 11:06) [^h] |

Status words. **Test:** PASS (date, commit) · FAIL (first failure) · STALE (the passing run was on
weights/code that differ from the package) · RUNNING x% · QUEUED (in `~/c4_runs/proof_queue`, method
TEST) · UNTESTED. **Proof:** PROVEN (method, domain) · QUEUED · BATTERY-only · NONE · REFUTED / UNSOUND
(pointer). "today" = 2026-11-23.

## Summary

| | rows | PASS | FAIL | STALE | RUNNING | UNTESTED / n.a. | of the PASS rows, re-confirmed today on the current package |
|---|---|---|---|---|---|---|---|
| llmvm-qwen2.5-0.5b | 23 | 12 | 2 | 4 (Q13 rerun 72%, all pass) | 0 | 5 | Q1, Q2, Q3 (smoke 5/5), Q4 (package battery 11/11), Q14 (package 88/88) |
| llmvm-fp64 | 25 | 22 | 1 | 1 | 1 | 0 | F1, F4, F5 (6 of 7 gates incl. first `divide`), F6, F7, F16, F19 |
| llmvm-fp32 | 20 | 15 | 0 | 0 | 1 | 4 | S1, S4, S5, S8, S12, S15 (1096 + 88) |
| cross-cutting | 4 | 1 | 0 | 0 | 1 | 2 | — |

(Each row is counted once, by its most recent completed result; the last column lists PASS rows
whose backing test was re-run today against the current package. Proof results are in the tables, not counted here.)

**FAIL / REFUTED / UNSOUND, all models:**

1. **0.5B DIV/MOD real-operand battery: 7,368/7,832 programs exact (94.1%)** — every one of the 464
   failures is the same NON-divide fault: at step 2 the STK byte at frame offset 21 (6 cases: 22) is
   emitted as byte 0 instead of the low byte of `a` [^d1]. Shipped weights. (A worktree `fix-05b-step2-stk` exists — a fix appears to be in progress.)
2. **0.5B zero-sink read: REFUTED on the real model** — a load of a never-written byte is wrong once the
   nearest zero sink is ≥1,232 tokens back (35 consecutive store frames; `pshgap35` emits one wrong
   token, `pshgap34` exact) [^p-mem].
3. **0.5B phase-compensation horizon** — fitted to position 20k; error 6e-3 at 22k, 0.167 at 32,767;
   `loop_sum:34` goes wrong from token 24,661 (fits, not yet attributed) [^p-mem]. Live-write decay at
   ~11,400 tokens is predicted, unconfirmed.
4. **0.5B summation-order sensitivity** — under COO order 4 DIV/MOD rows leave the decode box (also A5:
   37/6,089 positions) [^p-r16]. fp16 0/11, bf16 4/11 on the battery (fast-path agent; not claims).
5. **fp64 step horizon (shipped fp64)** — `ADJ -1; JMP 0` diverges at step 4,194,305 (SP leaves the exact
   fp64 integer range); proven bound 524,285 steps for every program [^p-step].
6. **Spec-decode acceptance rule `verify_pack`: UNSOUND** — accepts 6 adversarial drafts (seam stores,
   seam register jumps, wrong boot checkpoint, false halt, non-canonical SP, I/O as no-op); memory and
   registers at segment seams are taken from the draft. Affects every fp64/fp32 spec-decode/CUDA-graph
   number verified only by that rule; `sound_verify` rejects all six (battery only) [^p-fast].
7. **Own-forward emulator ≠ machine** for SHR of a negative operand, SHL count ≥2^31, MOD divisor >32,768
   (harness bug; limits the fp64 6/6 and fp32 5/5 own-forward claims to programs avoiding them) [^p-fast].
8. **fp64 census script `examples/clever_fp64_machine_census.py` does not run** (imports a module absent
   from the tree: `examples.clever_fp64_blogspec_alu`); the matrix's source note 1 says "self-check
   passes". The numbers themselves reproduce via `fp64_vs_fp32_census_and_pythia_fit.py` (today).
9. Variant / shim only (not shipped): fp32 byte cell wrong from 2^24+1; Doom `bytecam.ByteCells` wrap
   bugs D1/D2 at the top of memory (no recorded Doom run reaches it; fix `bytecam_wrapfix.py` not
   installed) [^p-byte].
10. **0.5B step-composition hypothesis H_DEC violated** on a 334-program battery (decode-box violation
    up to 7.86 over 215,339 rows): the step-opcode proof's per-row hypothesis does not hold as stated,
    so the composition argument needs a different invariant (tokens were not reported wrong) [^p-step].
11. **0.5B radix-16 fp32 digit-2 scratch channel not bit-exact** (`radix16-fp32-small-d2`: channel 720
    = −1.6e-28 vs 0 at a=0, b=1): the silu-leak class of item 4; quotient unaffected [^p-r16].
12. **fp64 lock-step lane batching ≠ independent runs** once lanes desync around I/O (expected
    counterexample, `opt-minparam-lockstep-io-cex`) — matters only for batched harnesses [^p-opt].
13. Not a refutation: `minparam-units` reports REFUTED for U-BIT32 but the log says Z3 returned
    *unknown* — INCONCLUSIVE, mislabeled.
14. Ledger correction: `05b-compaction-lean-invariant` "REFUTED" was a build failure (rc=134); r2
    proved the same lemmas.

**Owner gap:** all 8 `glm/proof-*` agents died at start (Z.ai 429 insufficient balance; no commits, no
jobs) and `proof/optimizations` has no work — per-opcode 0.5B proofs (ADD/SUB, MUL, bit/shift,
cmp/branch, stack/frame — the target that owns FAIL 1), and the GLM fp64/fp32 step attempts have no
owner. (`proof/minparam-composed-step` covers fp64/fp32 step; its jobs are queued.)

## llmvm-qwen2.5-0.5b

| # | Claim (matrix/checklist) | Test status | Proof status | Next action |
|---|---|---|---|---|
| Q1 | Stock Qwen2.5-0.5B shape; 494,032,768 total / 881,546 non-zero; hash `5bccf8bb` | PASS today: pkg `tests/test_smoke.py` 5/5 (queue, 114 s CPU, 3b550cc2) [^q1] | PROVEN EXH: proof dump == fresh build, 389 arrays [^p-mem] | — |
| Q2 | Runs in vanilla `transformers`, real config, `input_ids` only | PASS today (smoke 5/5 incl. forward guard, `inputs_embeds` rejected) | NONE (structural) | — |
| Q3 | 35 byte tokens / step, one forward per token; AR loop | PASS (every validator; today smoke) | decode PROVEN EXH (69,123 pairs, any fp32 order); fetch PROVEN EXH (2^16 PCs) [^p-step] | — |
| Q4 | Whole ISA incl. in-model DIV/MOD: matrix says "not yet" | package battery 11/11 **PASS today** (GPU, 1,820 tokens; NB the battery has **no** DIV/MOD program — imm…loop, despite the test_slow docstring); divmod gate 34/34 PASS 11-23 a9127801 | radix-16 digit arithmetic PROVEN Z3 (saturated semantics, not fp32); L2 setup PROVEN EXH (all 2^32 b); fp32 small-d: d2 REFUTED bit-exactness (item 11), rest QUEUED; per-step composition BATTERY-only | matrix cell outdated → propose "composed in 35-token frame" |
| Q5 | Checklist A: composed DIV/MOD on a real operand battery | **FAIL** 7,368/7,832 (step-2 STK byte) [^d1] | — (stack/frame target unowned) | fix STK emission; finish battery (260K pairs) |
| Q6 | Self-host | UNTESTED (blocked: program is 51,065 prompt tokens; READ/PRTF unwired) | NONE | after corpus 100% |
| Q7 | Emulation A/B/C | n/a (not built) | NONE | after ISA complete |
| Q8 | SGD-stable: measured NOT stable (A5) | PASS 11-23 f6254a1f on 881,546 build (negative result) | NONE | cross-backend reproducibility UNTESTED |
| Q9 | Doom | UNTESTED (not attempted) | NONE | after self-host |
| Q10 | Proofs row: "128/128 regressions, 1,495 frames" | **STALE** (11-20 dd952deb, 506,297-nz pre-END-park build) | see Q3–Q5, Q13 | replace with proof list below |
| Q11 | Depth 24 / fits exact Qwen2.5-0.5B config | PASS today (smoke asserts config) | NONE needed | — |
| Q12 | Throughput 1.05 steps/s (early build) | **STALE** (pre-optimization build); today fast-path: lean CPU 1.0–1.5, GPU graph b22 3.5 steps/s on corpus88 [^q4] | n/a | fast-path agent RUNNING |
| Q13 | Corpus (full 1,096): matrix quotes 1,070/1,096 | **STALE** (pre-END-park); rerun **RUNNING 72%** (22:20): 794/794 pass so far (603 + 177 short + 14/31 long w/ compaction) [^q13] | NONE (battery) | wait: 75 short batches × ~450 s ≈ 9.4 h; 17 long × ~800 s ≈ 3.8 h |
| Q14 | 88-corpus 88/88 on END-park | **re-PASS today through the package** (`api.check` greedy loop, GPU): 88/88, 0 skipped, 130,130 frame tokens, 4,013 s; also ×3 fast-path runners [^q4]; first 11-23 a9127801 | NONE | — |
| Q15 | 450/451/750 long programs pass | PASS 11-23 a9127801 | NONE | — |
| Q16 | HF: local dir prepared, CPU smoke 5/5, not uploaded | PASS 11-23 (card) | n/a | push = owner decision |
| Q17 | Step anatomy: KV 24.54 KB/token, 683 positions | **STALE** (undated, pre-END-park) | n/a | re-measure on 5bccf8bb |
| Q18 | Accel: incremental decode (KV loop) | PASS (all validators) | NONE | — |
| Q19 | Accel: sparse kernels "run through dense forward" | PASS today (lean non-zero-support runner 88/88 + battery 11/11) [^q4]; matrix cell outdated | NONE | matrix update when fast-path lands |
| Q20 | Accel: long runs — compaction, 100,066-token program exact, 88/88 forced | PASS 11-23 8889f499; lean re-run 88/88 today [^q4] | invariant PROVEN Z3 + Lean (abstract machine, unbounded); real `select_frames` bounded n≤12 QUEUED; driver not in package [^p-comp] | ship driver in package |
| Q21 | Spec-decode / draft→verify | UNTESTED (nothing measured) | NONE | — |
| Q22 | Memory read path (CAM, parks) | UNTESTED as a dedicated test (exercised by Q13/Q14) | parks PROVEN EXH (59 heads × 32,768 pos); CAM match QUEUED (8 shards); zero sink **REFUTED** [^p-mem] | fix zero-sink horizon |
| Q23 | Long-context horizon (phase comp. to 20k; write decay ~11.4k) | **FAIL**-class: `loop_sum:34` wrong from token 24,661 [^p-mem] | analysis only | refit compensation past 32k |

## llmvm-fp64

| # | Claim | Test status | Proof status | Next action |
|---|---|---|---|---|
| F1 | 21 distinct / 217 stored / 444 unrolled; 182,784 dense d64 | PASS today (census script, research cells; vendor identity 15/15 [^p-gap]) | n/a | `clever_fp64_machine_census.py` broken (FAIL 8) |
| F2 | Full ISA incl. softmax1 log-sink divide | PASS via corpus (below) | own-forward emulator ≡ step PROVEN Z3 TV, 25 ops (DIV/MOD b≤32,768) [^p-fast]; composed step QUEUED [^p-step]; exhaustive divide (11-13) STALE re-run QUEUED [^p-gap] | — |
| F3 | Vanilla carrier: 86/88 on 3 gates (0.5B engine retargeted) | PASS 11-23 a28384f7 (`loop_sum_0/1` fail at step 377) | NONE | re-vendor END-park engine |
| F4 | Self-hosts: 20.93M steps 4-way; one-liner 19,815 steps | **PASS today** ×3: one-liner 19,815 steps; if/else 67,092 steps; while-loop 76,478 steps — bytecode == host mod 2^32, programs exit 42/10/45 [^f4]; 20.93M chain not re-run (~7 h) | NONE | — |
| F5 | Emulation A own-forward 6/6 (loop gate) | PASS 11-23 9b9c9469; **re-PASS today** straightline, branch, cmpmix, callchain; **first-ever PASS of `divide`** (59 rows + 19 writes, 616,810 machine steps); **loopsum re-PASS** (143 rows + 44 writes, 2,630,027 steps, 4,251 s); array RUNNING since 20:56 (12,295 s unloaded → ETA ~00:30–01:00) [^f5] | emulator ≡ machine PROVEN Z3 TV except 3 op corners — corners REFUTED concretely (`fastpath-ownforward-cex`, item 7) | add corner programs |
| F6 | Emulation B depth 2 (14,716 steps, new emulator) | **re-PASS today** (`tests/test_selfemu.py` 5/5 incl. stage B machine, 38 s); first 11-23 32931275 | NONE | — |
| F7 | Emulation C depth 3 (1,437,850 steps, exit 15) | **re-PASS today** (exit 15, 2,837 s, queue); first 11-23 32931275 | NONE | depth-3 ALU programs on machine UNTESTED |
| F8 | Emulation D host-embed (placement mechanisms; 14/14 in 0.5B) | PASS 11-23 a28384f7 | host placement re-run QUEUED [^p-gap] | — |
| F9 | SGD: full-ISA composed machine 1096/1096; wd>0 loses exactness ~16k steps | PASS 11-23 925c4567 (research construction, not the shipped cells) | NONE | — |
| F10 | Doom: 1M steps regs exact (legacy) | PASS (older); superseded by F11/F12 | — | — |
| F11 | Doom title, segment-parallel, 97.55M steps to HALT, sha 2e883404 | PASS 11-23 d20f5cf1 (driver-side shim, 47 segments) | shim REFUTED at top-of-memory wrap (D1/D2, unreached) [^p-byte] | install wrap fix |
| F12 | Checklist B: one continuous Doom run from step 0 | **RUNNING 12.6%** (22:20): 12,300,000 / 97,552,051 steps, no divergence, 446 steps/s → ~53 h left [^f12] | — | wait |
| F13 | Proofs row: exhaustive divide + Z3/Lean lemmas | Nov-13 artifacts **STALE** (predate G3/G4/G5 fixes) | re-runs QUEUED (`gaps-stale-*`) [^p-gap] | — |
| F14 | Step horizon (unstated in matrix) | **FAIL** at 4,194,305 steps on `ADJ -1; JMP 0` (item 5) | PROVEN bound 524,285 steps, all programs [^p-step] | state limit in matrix |
| F15 | Throughput 793–810 steps/s CPU B=1 | PASS 11-18 dfdef6b2; not re-measurable under load ~200 | n/a | re-bench on idle host |
| F16 | Corpus 1096/1096 exit+stdout (175 s) | **re-PASS today** 1096/1096 (217 s, queue job) and 88/88; first PASS 11-20 3ee723b5 | NONE | — |
| F17 | Per-step state 84,908/84,908 + memory every K=64 | PASS 11-23 06c1a8f8 (tier-2 core **and** stock `step()` B=1) | the tier-2 accept rule UNSOUND (item 6); the stock-step comparison is unaffected | re-run with `sound_verify` |
| F18 | HF uploaded | PASS (uploaded; not re-checked — no HF actions) | n/a | — |
| F19 | Self-host speed 19,815 steps / 45.4 s | PASS today 59 s under load ~200 (consistent) | n/a | — |
| F20 | Accel memory reads: exact sorted/dict lookup == softmax CAM | PASS via F16/F17 | CAM latest-wins inverts at ~400+ row same-address gap (W-C; compaction load-bearing) [^p-gap] | — |
| F21 | Byte-addressed cell variant (217→228) passes corpus + Doom window, no shim | PASS 11-23 d537a63c (variant, not shipped); corpus-wide audited run 700/1,096 in flight (doom-indef) | PROVEN Lean (refinement) + EXH (built gate, lists ≤5); sweeps QUEUED [^p-byte] | apply to package |
| F22 | Lane batching does not scale on CPU (496→81) | PASS 11-20 (negative) | lock-step lanes ≠ independent runs when lanes desync around I/O: REFUTED by concrete case (`opt-minparam-lockstep-io-cex`, expected) [^p-opt] | — |
| F23 | Draft→verify: 13,777 CPU; tier-2 224–501K; CUDA graphs 1.44M verify | PASS 11-23 06c1a8f8 (shared GPU) | **UNSOUND** accept rule (item 6); control-flow C0–C3 PROVEN Z3 (abstract); `_recip` bit-identity RUNNING (16 shards) [^p-fast] | re-measure with `sound_verify` |
| F24 | Checklist B: compact-cell verifier bridge (negative: 56.7K/s) | PASS 11-23 | NONE | signed DIV/MOD: doom-indef WIP gate 300 pairs (237 negative) ok on fp64, 60 on fp32 — unverified branch 805769b7 |
| F25 | Checklist B: early Doom segments vs fixed translator | PASS (opcode-34 audit) | n/a | — |

## llmvm-fp32

| # | Claim | Test status | Proof status | Next action |
|---|---|---|---|---|
| S1 | 26 distinct / 332 stored / 2,418 unrolled (39-op 412/2,498); 956,992 dense | PASS today (census) | n/a | — |
| S2 | Full ISA, long division, half-limb datapath | PASS via corpus | limb arithmetic 12 ops ∀2^64 PROVEN 11-13 (`INTERP_FP32LIMB_PROOF`) — STALE-by-date, re-run QUEUED; composed step QUEUED [^p-step] | — |
| S3 | Vanilla carrier lockstep vs fp32 machine 86/88 | PASS 11-23 a28384f7 | NONE | half-limb carrier not built |
| S4 | Self-host one-liner 19,815 steps / 463 s, bytecode identical | **re-PASS today** (`tests/test_selfhost.py`, 886 s, queue); first 11-19 8529c8c5 | NONE | — |
| S5 | Self-host at scale (if/else 45,219; loop 76,657): bytecode == host mod 2^32 | PASS 11-23 b1ea3e3b; **re-PASS today** on this map's if/else (67,092 steps, 34 words == host, exit 10; 2,646 s) | NONE | — |
| S6 | Emulation A own-forward 5/5 | PASS (11-21/22; array 36 h) | same harness corners (item 7) | — |
| S7 | Checklist C: own-forward loopsum + divide gates | **RUNNING** loopsum (other agent, since 13:31); the `divide` process has exited — its result was not found on disk (ask that agent) | — | wait |
| S8 | Emulation B depth 2: loop + 5 ALU programs | **re-PASS today** (4/4 incl. stage B on machine, 1,093 s); first 11-20 275eaafe | NONE | port new 27-op emulator |
| S9 | Emulation C depth 3 | UNTESTED (not attempted) | NONE | port rewritten emulator |
| S10 | Emulation D host-embed: static fit only | UNTESTED (queued per matrix) | NONE | — |
| S11 | SGD: "same family, not applied" | UNTESTED | NONE | — |
| S12 | Doom: 100,000 translated steps exact (28.6/s, 32 threads) | **re-PASS today** 100,000/100,000 steps, no divergence, stdout equal, 28.7 steps/s at 2 threads, 3,495 s (runner c229e6fe, limb cff4d9c3 — same as 11-21); first 11-21 9490844b | NONE | — |
| S13 | Doom: byte shim window across doom step 22,050,000 (14,665 steps) | PASS 11-23 | fp32 shim proof QUEUED [^p-byte] | chain from step 0 |
| S14 | Throughput 43.1–44.5 steps/s | PASS 11-18; not re-measurable under load | n/a | — |
| S15 | Corpus 1096/1096 exit+stdout (2,307 s) | **re-PASS today** 1096/1096 (3,313 s) and 88/88; first 11-21 218b8934 | NONE | — |
| S16 | Per-step 84,908/84,908 (tier-2 + stock step) | PASS 11-23 06c1a8f8 | tier-2 accept rule UNSOUND (item 6) | — |
| S17 | HF: packaged, verified 88/88, not uploaded | PASS (package) | n/a | push = owner decision |
| S18 | Spec-decode tier-2: 660K verify / 252K e2e | PASS 11-23 (shared GPU) | UNSOUND accept rule (item 6) | re-measure with `sound_verify` |
| S19 | Lane batching negative (43→20 at B=256) | PASS 11-20 | n/a | — |
| S20 | Byte cell at fp32 (variant) | n/a | **REFUTED** from 2^24+1 (variant only) [^p-byte] | needs limb split if adopted |

## Cross-cutting (checklist E)

| Item | Test status | Proof | Next |
|---|---|---|---|
| RL phrasing generalization 91.1% / 94.0% | PASS 11-23 (not closed: 13/130 held-out templates fail) | NONE | — |
| Spec-decode at the 12.5k wall (450/451-class) | UNTESTED | NONE | — |
| Newton divide unit 260K battery (standalone, NOT the composed VM's divider) | **RUNNING 50%** (22:20): 32/64 shards, 130,000/130,000 exact [^nd] | edge set 10,201/10,201 (earlier) | wait |
| Blog code-block tidying | open (not a test) | — | — |

## Proposed edits to FEATURE_MATRIX.md / COVERAGE_CHECKLIST.md (not applied)

- 0.5B "Whole ISA" cell: DIV/MOD IS composed in the strict 35-token frame (9f4b5873; gate 34/34); open
  item is the real-operand battery FAIL 1, not composition.
- 0.5B "Proofs" cell: replace "128/128 regressions" (pre-END-park) with the proof list in Q3–Q5/Q20/Q22.
- 0.5B "Max throughput" and "Step anatomy": mark as measured on a pre-END-park build.
- fp64/fp32 spec-decode cells: note the `verify_pack` acceptance rule is unsound (item 6) until re-run
  with `sound_verify`.
- fp64 source note 1: `clever_fp64_machine_census.py` no longer runs; cite
  `fp64_vs_fp32_census_and_pythia_fit.py`.
- fp64: add the step horizon (4,194,305 steps worst case; 524,285 proven for every program).
- Checklist A: add the 464-failure STK-emission defect under "composed DIV/MOD battery".

## Test jobs (`analysis/status_map/jobs.py`, queue method TEST)

CPU at 2 threads unless marked GPU; timeouts = measured rate × items with a ×2–3 load margin. Logs:
`~/c4_runs/proof_queue/logs/test-*.log`.

| job | state | timeout | result / cost basis |
|---|---|---|---|
| fp64-corpus88 | PASS 11-23 18:21 | 600 s | 31 s — fp64-corpus88 passed (1 passed in 23.34s) |
| fp64-corpus1096 | PASS 11-23 18:47 | 1,200 s | 227 s — full corpus 1096/1096 exit+stdout exact vs reference; 217s |
| fp64-selfhost-ifelse | PASS 11-23 18:25 | 900 s | 244 s — self-host ifelse: 67092 machine steps, bytecode == host (34 words mod 2^32), compiled program exits 10; 236s |
| fp64-selfhost-loop | PASS 11-23 18:46 | 1,200 s | 199 s — self-host loop: 76478 machine steps, bytecode == host (39 words mod 2^32), compiled program exits 45; 191s |
| fp64-selfemu-depth2 | PASS 11-23 20:16 | 7,200 s | 38 s — fp64-selfemu-depth2 passed (5 passed in 33.74s) |
| fp64-selfemu-depth3-machine | PASS 11-23 21:09 | 14,400 s | 2837 s — fp64-depth3-machine passed (DEPTH-3 SELF-EMULATION PASS) |
| fp64-ownforward-straightline | PASS 11-23 20:15 | 3,600 s | 250 s — fp64-ownforward-straightline passed (straightline: PASS (real 21 steps; emulator 108548 machine-steps, 242s wa |
| fp64-ownforward-branch | PASS 11-23 20:14 | 3,600 s | 262 s — fp64-ownforward-branch passed (branch: PASS (real 21 steps; emulator 108204 machine-steps, 252s wall; trace == |
| fp64-ownforward-cmpmix | PASS 11-23 20:21 | 5,400 s | 529 s — fp64-ownforward-cmpmix passed (cmpmix: PASS (real 35 steps; emulator 234124 machine-steps, 521s wall; trace == |
| fp64-ownforward-callchain | PASS 11-23 20:25 | 7,200 s | 638 s — fp64-ownforward-callchain passed (callchain: PASS (real 39 steps; emulator 283518 machine-steps, 630s wall; tr |
| fp64-ownforward-loopsum | PASS 11-23 22:06 | 21,600 s | 4256 s — fp64-ownforward-loopsum passed (loopsum: PASS (real 143 steps; emulator 2630027 machine-steps, 4251s wall; tra |
| fp64-ownforward-array | RUNNING | 43,200 s | 12,295 s unloaded |
| fp64-ownforward-divide | PASS 11-23 21:16 | 43,200 s | 1163 s — fp64-ownforward-divide passed (divide: PASS (real 59 steps; emulator 616810 machine-steps, 1155s wall; trace = |
| fp32-corpus88 | PASS 11-23 20:13 | 3,600 s | 203 s — fp32-corpus88 passed (1 passed in 195.83s (0:03:15)) |
| fp32-corpus1096 | PASS 11-23 21:12 | 10,800 s | 3318 s — full corpus 1096/1096 exit+stdout exact vs reference; 3313s |
| fp32-selfhost-oneliner | PASS 11-23 20:24 | 3,600 s | 889 s — fp32-selfhost passed (1 passed in 885.78s (0:14:45)) |
| fp32-selfhost-ifelse | PASS 11-23 21:03 | 10,800 s | 2653 s — self-host ifelse: 67092 machine steps, bytecode == host (34 words mod 2^32), compiled program exits 10; 2646s |
| fp32-selfemu-depth2 | PASS 11-23 21:08 | 21,600 s | 1096 s — fp32-selfemu-depth2 passed (4 passed in 1093.37s (0:18:13)) |
| fp32-doom-100k | PASS 11-23 21:38 | 21,600 s | 3495 s — fp32-doom-100k passed (  "ok": true,) |
| minparam-census | PASS 11-23 18:18 | 900 s | 42 s — census fp64 21/217/444, fp32 26/332/2418 |
| q05b-smoke | PASS 11-23 20:14 | 5,400 s | 124 s — q05b-smoke passed (5 passed in 114.21s (0:01:54)) |
| q05b-battery-gpu | PASS 11-23 21:12 | 7,200 s | 94 s — battery shard 0/1: 11 passed, 0 skipped of 11 (1820 frame tokens, 84s) on weights 5bccf8bbd5c2 |
| q05b-corpus88-gpu | PASS 11-23 22:19 | 21,600 s | 4021 s — corpus88 shard 0/1: 88 passed, 0 skipped of 88 (130130 frame tokens, 4013s) on weights 5bccf8bbd5c2 |

## Footnotes

[^h]: Code sha256 = `analysis/status_map/corpus_pkg.py` hash over the package module's .py/.c/.c4/.json
files. 0.5B: `build_manifest.json` source sha256s equal the current `c4_min/*` files (checked today);
the 88/88, 34/34 and compaction runs used that builder.
[^q1]: `pytest tests/test_smoke.py -k "shape or imm_halt"`: 2 passed in 68.7 s, CPU, today, pkg-05b 3b550cc2.
[^q4]: Fast-path agent (worktree canonical-fastpaths 49bb6372, `analysis/canonical_fastpaths/*.json`, today):
battery 11/11 on lean CPU, dense lanes CPU and float64; corpus88 88/88 lean CPU (8 shards), lean CPU with
compaction (8 shards), GPU graph lanes B=22 (1,061 s); longrun lean every-20 compaction 88/88 (4 shards).
These are optimized runners, not the package's `api.check` loop.
[^q13]: Other agent (worktree agent-a7c54ce40b737324d), `/tmp/corpus1096_endpark_plain603.json`: 603/603
pass, 15,724/15,724 state steps; `/tmp/corpus1096_plain_short.log` (462 remaining, GPU 0 OOM retries
seen) and `/tmp/corpus1096_compact_long.log` (31 long programs, 39,831 steps, compaction).
[^d1]: `worktrees/vm-div-battery/c4_release/analysis/autonomous_qwen05b/vm_divmod_battery_{uniform,log}.jsonl`
(harness e777ce92, END-park module, token-only batched loop, CUDA): uniform 3,616/4,032, log 3,752/3,800
programs; stopped 16:47 at 7,832 of 520,000 programs (260K pairs × DIV, MOD). Example: DIV a=0x8577F162,
b=0xF17C7848, step 2 offset 21 STK token 100000 vs 100098.
[^f4]: `analysis/status_map/selfhost_pkg.py --src oneliner|ifelse|loop` on the fp64 package, today 18:05 (direct) and queue jobs `test-fp64-selfhost-ifelse/-loop` (logs in `~/c4_runs/proof_queue/logs/`). These if/else and loop sources are this map's own, not the fp32 recheck's (45,219 / 76,657 steps).
[^f5]: `c4_min/ownforward/gen_emulator.py` (last changed 32931275) `--only <prog>`; the `divide` entry has
never been run on fp64 (opt-in).
[^f12]: `~/c4_runs/doom_fp64_continuous/progress.json` 23:16 UTC: no divergence, 0 restarts.
[^nd]: `/tmp/dv/b64_*.json`, other agent; shards of 64.
[^p-mem]: `proof/05b-memory-read-path` aaa56c10, `PROOF_05B_MEMORY_READ_PATH.md` (uncommitted in worktree).
[^p-step]: `proof/05b-step-opcodes` 3418d671 `PROOF_05B_STEP_OPCODES.md`; minparam:
`proof/minparam-composed-step` 70fbb22b `PROOF_MINPARAM_COMPOSED_STEP.md` (step horizon; jobs
`minparam-step-fp64/-fp32`, `-div64-s0..7`, `-x4-long` queued).
[^p-r16]: `proof/05b-radix16-divide` b310b3bf `PROOF_05B_RADIX16_DIVIDE.md`.
[^p-comp]: `proof/05b-compaction` 12424088 `PROOF_05B_COMPACTION.md` (uncommitted in worktree).
[^p-fast]: `proof/fastpath-soundness` 95f2c7a7 `PROOF_FASTPATH_SOUNDNESS.md`.
[^p-byte]: `proof/bytecell-and-shim` 147e23b3 `PROOF_BYTE_MEMORY.md`.
[^p-opt]: queue job `opt-minparam-lockstep-io-cex` (cwd `…/analysis/proof_optimizations`, owner `proof/optimizations`).
[^p-gap]: `proof/coverage-gaps-and-ledger` 73bfef1a `PROOF_LEDGER_2026_11_23.md`, `PROOF_COVERAGE_GAPS.md`.
