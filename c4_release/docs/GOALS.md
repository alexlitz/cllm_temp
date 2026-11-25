# llmvm campaign — goals, status, and the single source of truth (audited 2026-11-21 UTC; status table refreshed 2026-11-25)

*[draft — pending review: shipped-runtime ledger corrections]*

Everything measured; nothing projected. Cells/claims move only with a run behind them.
Related docs: `FEATURE_MATRIX.md` (per-model matrix), `CANONICAL_MODELS.md` (the three +
rules), `STATE_OF_LLMVM_2026_11_25.md` (one-page summary), `VARIANTS_INDEX.md` (lineages), `AUTONOMOUS_QWEN05B.md` / `AUTONOMOUS_DIVIDE_05B.md`
(build playbooks). AI-written prose is tagged *\[draft — pending review\]*.

## The rules (user directives, standing)

1. **32-bit everything** — registers, addresses, memory values. No `& 0xFF` semantics.
2. **Causal + token input** — no bidirectional masks, no `inputs_embeds` overlays, no
   host-computed values (incl. the divide reciprocal Rq).
3. **35-byte-token step frame** (5 regs × marker+4 bytes, MEM marker+4+4, STEP_END).
4. **Full c4 ISA in-model**, **self-host** (on-machine cc), **self-emulate**, **fit a
   named standard LLM host** (novel configs allowed) — for every canonical model.
5. **Measure, don't project.** Publish only end-to-end measured numbers.
6. Vanilla implementations (stock Qwen2 code, mostly zeros) for each kept model.
7. min-flop is the canonical basis; optimizations found elsewhere get translated back.

## The canonical three: status against the rules (2026-11-25) *[draft — AI-written, pending review]*

Sources and footnotes are in `FEATURE_MATRIX.md`; per-claim status is in
`STATUS_MAP_2026_11_25.md`. IN PROGRESS means an unmerged agent branch.

| model | full ISA | self-host | self-emu | Doom | 35B frame | in-model divide | fits |
|---|---|---|---|---|---|---|---|
| llmvm-qwen2.5-0.5b (v2 `8306321d`) | yes, except I/O (I/O IN PROGRESS); corpus 1,096/1,096 | IN PROGRESS: one-liner + if/else exact (v2-reach, paging) | IN PROGRESS (code only) | not reachable yet (memory layout) | **yes** | radix-16 in frame; **not order-invariant** (REFUTED) | is the 0.5B config |
| llmvm-fp64 | yes; composed step PROVEN (v2: no step bound) | **yes** | **A 7/7, depth 2, depth 3** | **boot→HALT verified in one process; E1M1 12/12** (fixed-verifier re-run pending) | IN PROGRESS (frame cells) | yes (log-sink); unsigned | static: ProtGPT3-MSA |
| llmvm-fp32 | yes; composed step PROVEN for every number of steps | **yes** | **A 7/7, depth 2, depth 3** | IN PROGRESS: boot→HALT + E1M1 12/12 | IN PROGRESS (frame cells) | yes (long division); unsigned | static: APT3-275M |

Next, in order: (1) the 0.5B divide redesign for order invariance, plus a memory-head pick (v3
vs v2-reach) and the v3 package; (2) merge the 0.5B I/O and self-host branches; (3) 0.5B
emulation; (4) owner decisions: HF uploads, the fp64 v2 swap; (5) fp32 Doom merge; (6) blog
update. Detail: `COVERAGE_CHECKLIST.md` §G.

## Historical status (audited 2026-11-21; kept for provenance, superseded by the table above)

| model | self-host | self-emu | Doom | throughput | in-model Rq | 35B frame | fits |
|---|---|---|---|---|---|---|---|
| llmvm-qwen2.5-0.5b (canonical) | blocked on build | blocked on build | blocked on build | blocked on build | standalone 24L DIV/MOD: 61/61; strict-frame composition pending | measured token gates | is the 0.5B config |
| llmvm-fp64 | **yes** (20.93M steps, 4-way) | ISA depth 2; **5/5 default own-forward programs passed** | **1M translated steps, PC/AX/SP/BP exact** (423/s); stdout lengths only | **793–810/s** CPU | yes (log-sink) | vanilla build TBD | ProtGPT3-MSA 21M +4 |
| llmvm-fp32 | **yes** (19,815 steps, identical bytecode) | loop + **5 ALU programs**; **1 own-forward program passed**, battery still active | **100K transitions exact on audited registers/halt/stdout** (28.59/s) | **43.1–44.5/s** CPU | yes (long division) | vanilla build TBD | APT3-275M-Base +4 |
| llmvm-qwen2-doom-gamelogic (retired 11-23) | blocked (overlay driver) | step-function microbenchmark evidence | logic decode-exact; **2.85 fps component-based estimate**, integrated frame unmeasured | 17.43 µs/host c4-step | yes | 46-nibble → 35B owed | none (136 L deep) |

## Goal list (ordered; text audited 2026-11-21, historical; see the 2026-11-25 table above)

### G1 — Autonomous 0.5B VM
- **Frozen centered-parking composition (`b0e16c9b`, results `92014ee1`):
  88/88 corpus programs byte-exact**, all 3,718 frames / 130,218 checked tokens,
  63,764 physical forwards over 29 batches, 1,584.69 seconds generation time.
  The separate retained-ISA/DIV/MOD gate passes **169/169** programs,
  1,747 frames / 61,314 tokens. Both use the stock 24-layer, 494,032,768-parameter
  model with 894 residual channels and at most 4,102 FFN units. This checkpoint
  combines exact normalization, unsigned DIV/MOD, memory phase compensation,
  and a parking-query rotation bounded to positions 0–20,000; its longest
  measured corpus input plus output is 16,135 positions. All 71 original
  baseline passes retain identical token streams; all 17 original nonpasses
  now pass. Saved complete traces, dual-reference postrun checks, and source
  manifests are in `AUTONOMOUS_COMBINED_VM.md` and `combined_completion.json`.
  These results are separate from the newer END-park release and its operand
  battery; they do not certify arbitrary operands or unbounded history.
- **1,096-program full corpus (2026-11-21): 1,070/1,096 byte-exact (97.6%)**
  through the genuine AR loop on the phasecomp build — the same seeded
  generator as the fp64 (1,096/1,096, 175 s) and fp32 runs; 655,634 physical
  forwards, 22,208.6 s GPU. All 1,096 runnable (zero unsupported). **All 26
  non-passes fail at steps 357-360 (~12.5k positions) — one positional wall,
  two families**: loop_sum ×10, loop_countdown ×3 (step 359), rec_fib ×13
  (timeouts diverging at the wall). Zero scattered or logic failures.
  Report: `analysis/autonomous_qwen05b/corpus1096_phasecomp.json`.
- **88-program C corpus with the full ISA (2026-11-21, @ 85ce9aec): 86/88
  byte-exact** through the genuine AR loop (input_ids only, default causal
  mask). Plain divmod build 85/88 (69,397 forwards / 134,522 tokens); the
  phasecomp wrapper (channel 894) 86/88 (64,013 / 131,556 / 1,819 s), also
  passing the divmod CUDA gate 34/34. The two loop_sum failures (450/451)
  share one root: the step-357 memory read at identical index 12,516
  (~12.9k positions) reads 0x00 post-compensation vs 0xF4 aliased garbage
  pre-compensation — the CAM's positional address/recency machinery at ~13k
  positions, which the phase-compensation checkpoint explicitly scopes out
  (recency-lane redesign = remaining work). Reports:
  `analysis/autonomous_qwen05b/corpus88_divmod_{plain,phasecomp}.json`.
- **Measured normalized checkpoint:** **135/135 programs, 1,574 complete frames,
  55,225 emitted sequence tokens and 24,530 completed physical forwards**. Every byte,
  marker, zero non-store field and final stop token matches the reference.
  This includes 44 comparison/bitwise/LEA, 23 MUL/shift, 27 byte-memory,
  eight history, 27 original B1, and six cross-page fetch programs.
- Stock unchanged geometry: **494,032,768 dense / 810,178 nonzero parameters**,
  891/896 residual dimensions, maximum 3,688/4,864 FFN units. Peak recorded RSS
  3,326.35 MiB. Exact normalization fixes same-address overwrite score drift.
  The source-identical coverage manifest combines a 131-pass invocation,
  interrupted by CUDA OOM, with four passing fetch continuations; the original
  partial report and allocation failure are preserved.
- Byte memory now covers unaligned LI, byte-preserving SC, signed LC, overlapping
  stores, independent missing-byte zeros, address wrap, same-step SI/SC-to-STK
  forwarding, and ENT allocation wrap. A small recency quadrature repairs
  equal-address overwrite selection; the failed phase-only repair is preserved.
- Sixteen encoded fetch-index bits replace the old low-byte match. Measured
  programs reach index 767. The longest fetch fixture has 6,295 total positions
  but executes only three frames; the longest history fixtures have 71 frames
  and 3,091 positions. Neither number is a universal history-capacity guarantee.
- Corrected sum15 remains 14 frames, AX=15 (push 1–4, load 5, add four times).
- Validation: 43 fast VM/fetch/byte-oracle tests passed, one optional GPU pytest
  skipped because the separate full CLI GPU gate supplies that evidence. The
  compiled arithmetic CPU gate passes 2,419 cases; corpus executor tests pass 8/8.
- The first full corpus attempt on the earlier unanchored source records
  **71 pass / 4 mismatch / 2 timeout / 11 unsupported**. One timeout has an
  exact observed prefix; the other already contains a wrong return PC. See
  `AUTONOMOUS_CORPUS88_BASELINE.md`. The normalized model and other repairs
  require separate corpus reruns; readiness alone remains zero model passes.
- Isolated phase correction passes nine programs, including all 296 frames /
  10,361 tokens of corpus 750. Centered BOS parking repairs the long-loop
  first-divergence probe. Their combined generated-token checks are in progress.
- **Next:** measure corpus/history limits; strict-frame DIV/MOD and remaining
  full-ISA interfaces; self-host, own-forward self-emulation and Doom. No
  completed full-ISA or corpus claim.
- Evidence: `analysis/autonomous_qwen05b/integrated_normanchor_coverage.json`,
  the retained `integrated_byte_isa_history.json`,
  `corpus88_integrated_readiness.json`, `docs/AUTONOMOUS_BYTE_MEMORY_PLAN.md`,
  `AUTONOMOUS_ARITHMETIC_CHECKPOINT.md`, `AUTONOMOUS_FETCH16.md` and
  `AUTONOMOUS_CORPUS88_READINESS.md`. Earlier 79-program evidence remains preserved.

### G2 — Causal in-model divide (feeds G1)
- **Isolated strict-frame DIV checkpoint:** `522a63e1`, integrated as
  `074fb448`, passes **16/16 genuine-token programs**, 83 frames, 2,921
  sequence tokens and 985 physical forwards. It uses the normal 35-token
  frame, unchanged stock 494,032,768-parameter geometry, 893 residual channels
  and at most 4,000 FFN units. Divisor zero, full-width quotients and chained
  DIV are covered. Its **128/128 retained-opcode regression also passes**:
  52,453 sequence tokens and 23,302 physical forwards. Canonical builder
  promotion and MOD remain pending.
- A newer CPU component splits divisors at 256 to leave layers for MOD byte
  decoding: **797/797** quotient/remainder cases, followed by **3,241/3,241**
  independent boundary cases. This is synthetic-residual evidence, not tokens.
  See `AUTONOMOUS_DIVIDE_INTEGRATED.md` and
  `AUTONOMOUS_DIVMOD_BYTE_SCHEDULE.md`.
- Branch `codex/divide-next`, checkpoint `08b68083`, integrated as `80470a8a`.
- **Measured now:** **61/61 complete 250-token traces and quotient/remainder
  pairs exact**, including zero divisors, exact-multiple neighbors and seeded
  cases. Actual stock model: **24 layers, 494,032,768 parameters**,
  896/896 residual channels and at most 4,526/4,864 FFN units. One batch of 61
  uses 250 physical forwards (15,250 emitted sequence tokens). Build plus run:
  27.77 s; peak RSS 3.20 GiB. CPU arithmetic/trace guards: 25 passed.
- The retained reciprocal-only checkpoint passes 51/51 exact 191-token traces
  with reciprocals within one, after three Newton iterations.
- The preceding two-iteration report retains its measured failures: 48/48
  arithmetic traces exact, 44/48 reciprocals within one, worst error five.
- **Next:** complete the strict-frame retained-opcode regression and MOD
  integration; the 250-token standalone extension cannot be inserted into
  that contract. No full DIV/MOD VM or 200k-pair battery claim.
- Evidence: `docs/AUTONOMOUS_DIVIDE_05B.md` and
  `docs/results/autonomous_divide05b_divmod.json`.

### G3 — Doom and self-emulation on the shipped machines
- **fp64:** 1,000,000 translated steps, PC/AX/SP/BP identical every step,
  2,363.2 seconds / 423 steps/s. The legacy runner reports stdout lengths of
  98 B each but does not compare their contents or halt-state equality.
  The completed log has no early-halt line. The prior 500K run remains a separate
  774.4-second / 646-steps/s measurement (`docs/DOOM_ON_MINPARAM_SHIPPED.md`).
- **fp32:** 100,000 translated transitions (63,358 source + 36,642 inserted),
  PC/AX/SP/BP/halt/stdout exact at each transition; 3,497.580 seconds,
  28.591 steps/s, 686.875 MiB peak RSS. Its JSON records **32 configured Torch
  threads**, unlike the one-thread 10K run. No I/O opcode executed; stdout is
  empty and the machine remains unhalted at the limit. Four runner regression
  tests passed again during this audit. This remains an init prefix, with no
  completed frame or full-memory equivalence result.
- **fp32 ISA self-emulation:** recovered log covers the loop plus five ALU
  programs, with six expected exits and halts (4,649–29,341 outer steps).
  No timing inferred. The matching source is
  preserved at `275eaafe` on `release/llmvm-fp32`; its recovery-time hash matches
  the evidence. The original process did not record a launch-time hash.
- **Own-forward, completion audit at 2026-11-21 01:35 UTC:** fp64 completed
  **5/5 default programs**, 315 trace rows and 107 ordered writes exact;
  5,546,666 emulator steps, 9,917 s summed rounded gate wall time. `loopsum`
  was skipped. The fp32 job remains active with one pass (straightline:
  21 trace rows, 9 writes, 108,548 emulator steps, 4,182 s rounded wall time).
  PASS requires trace/write-log equality and emulator halt. Final fp64 evidence:
  `analysis/campaign_audit/results/ownforward_fp64_complete_20261121.json`.
- **fp64 full corpus:** 1,096/1,096 expected exit/reference stdout checks passed
  in 175 s, as recorded by the committed package log. This is not a per-step
  full-state corpus trace; the full-run launch script was not preserved.
- Evidence: `docs/DOOM_ON_MINPARAM_FP32.md` and `c4_min/doom_minparam/results/`.
  Audited source hashes and recovered/partial logs:
  `analysis/campaign_audit/results/campaign_audit_20261121.json`.
- **Next:** collect the active fp32 own-forward verdict; add byte-coherent
  memory for the later WAD parse and demonstrate a complete frame. The legacy
  fp64 runner also needs actual stdout and halt comparisons before claiming them.

### G3b — Vanilla min-param carrier experiment
- Repaired checkpoint `7fed329d`, integrated as `e32bdbf1`.
- Stock Qwen2 reduced-vocabulary prototype: **25/25 complete-token programs
  pass in both float32 and float64**, with identical emitted-token hashes.
  Each dtype covers 170 frames / 5,975 B1 forwards, at most 640 total positions.
- The repair fixes ENT, nested-call return storage, seed startup, full-address
  matching and full-word LI/SI. Geometry is unchanged: 264,771,456 dense /
  122,435 nonzero parameters, 866/896 dimensions, at most 3,331/3,392 FFN units.
- This is not a translation of the canonical 217/332-parameter cells; the
  float64-parameter run still uses stock float32 RMSNorm arithmetic.
- Byte-coherent memory, long history, full ISA and corpus conformance remain open.
- Evidence: `docs/VANILLA_MINPARAM_QWEN2.md` and
  `analysis/vanilla_minparam/controlflow_word_{fp32,fp64}.json`. The original
  failed baseline and earlier eight-program results remain preserved.

### G4 — d3200 gamelogic completion
- **GPU 1 components measured; integrated frame throughput remains unmeasured.**
  The 2.85-fps folded-gameplay estimate combines current contended FFN/lm_head
  timings with September fused-SDPA attention, multiplied by 3,668 folded emits
  (`docs/D3200_GLOGIC_FPS_2026_11_21.md`). It is not one measured end-to-end run.
  Remaining: integrated frame timing, self-host on the autonomous substrate,
  and 46-nibble → 35-byte frame conversion. GPU 1 avoids the GPU-0 reboot dependency.

### G5 — Blog finalization (draft in the Obsidian vault)
- **Done:** host-driven disclosure (4 passages + models-section para); Doom
  optimizations section from committed numbers only; checkpoint-draft numbers cited;
  AI-written passages tagged draft.
- **Remaining:** 15 elaboration TODOs (list in the draft); claim-by-claim audit of the
  219 claim lines; update LLM sections to the final canonical list after G1/G2 land;
  81-tics claim refresh after the DEMO1 merge.

### G6 — Release mechanics
- llmvm-fp32: push to HF (private) — READY, awaiting user go.
- DEMO1 gameplay lineage → c4_doom byod-build merge (repo has no remote; backup push
  recommended).
- Decide: delete 8-bit `llmvm-minimal` / `llmvm-minparam-runtime` HF repos (user call).
- GitHub `alexlitz/llmvm` public repo (user call).
- GPU-0 reboot is not required for the GPU-1 G4 path.

## Completed milestones (audited through 2026-11-21 UTC)

- fp32 self-host: on-machine cc, bytecode identical to host (19,815 steps).
- fp64 + fp32 ISA self-emulation: earlier 20,489-step loop; the extended interpreter's
  loop uses 29,341 outer steps. These are different interpreter revisions.
- fp64 self-emulation extended to the 21-opcode ALU battery (incl. two's-complement).
- fp32 Doom: **100,000 translated transitions** checked at 28.591/s; loop plus
  five-program ISA ALU log recovered and source preserved.
- fp64 Doom: **1,000,000 translated steps**, PC/AX/SP/BP exact at 423/s
  (2,363.2 s); stdout lengths both 98 B, content equality not checked.
- fp64 corpus: **1,096/1,096**, expected exits and reference stdout, 175 s
  (`hf_release/c4-vm-minflop/tests/corpus_full_1096_run.log`).
- llmvm-fp32 package: 88/88 corpus, census re-verified, self-host + self-emu gates.
- Honesty sweep: docs `2aa95816`, HF cards `702132d3`, blog passages tagged.
- Autonomous VM: 128/128 programs / 1,495 full frames / 52,453 sequence tokens
  exact in the combined instruction/byte-memory/history/fetch gate; unchanged
  stock geometry and 35-token frames.
- Divide: 61/61 exact standalone quotient/remainder traces on the actual
  24-layer stock model; strict 35-token VM composition remains pending.

## Working agreements that are load-bearing

- Forks resume from committed heads; WIP committed on every crash (nothing lost through
  6 router-limit deaths so far).
- One root cause per cycle; first-divergence (step, row, dim) in every commit; gates
  re-run after every change; one clean revert per failed attempt.
- No claim without a run; harness bugs get called out as harness bugs (the frame-slicer
  and the probe-rule lessons).
- RSS ≤ 8GB, never dense; PYTHONHASHSEED=0; no gh CLI; never bare `git stash`.

- (2026-11-21) reduced-vocabulary carrier repair: 25/25 complete-token programs
  in each dtype. This supersedes the earlier incomplete control-flow gate;
  it does not establish equivalence to the minimal-cell implementations.

- (2026-11-23) d3200 G4: fresh spot-gate FAILS on real Doom operands (61/143 vs the 32-bit oracle; kernel==dense 137/163); no verified Doom evidence on this lineage; fps figures are component throughput only (contended rerun 3.0-3.2 fps by per-step arithmetic); uncontended rerun (D1) still open. See D3200_GLOGIC_FPS_2026_11_21.md.

- (2026-11-23) d3200 G4: the FULL forward (genuine driver) is also wrong on values above 0xFF — 11/19 synthetic, 37/76 real Doom operand states; the build fails the 32-bit rule and cannot have run Doom game logic byte-exact. Recommendation pending user decision: drop d3200 from the canonical four.

- (2026-11-23) **d3200 removed from the canonical set** (user decision). Canonical models are now three: llmvm-qwen2.5-0.5b, llmvm-fp64, llmvm-fp32. G4 is closed as retired.

- (2026-11-24/25) 0.5B v2 landed (a07f1a1f): step-2 fault fixed, 32,767 phase and fetch
  horizon, END zero sinks, FMA-exact divide setup; corpus 1,096/1,096 (v1 package loop);
  speculation on all three models; fp64 Doom boot→HALT in one verified process; fp64 v2 package
  (SP/BP wrap); KV eviction; proof campaign `PROOF_COMPLETE_ALL.md`; verifier soundness fixes.
  Divide order counterexample found (`ca-cif-ordercex-divgate-*`).
