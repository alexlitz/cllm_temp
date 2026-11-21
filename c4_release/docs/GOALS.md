# llmvm campaign — goals, status, and the single source of truth (audited 2026-11-21 UTC)

*[draft — pending review: shipped-runtime ledger corrections]*

Everything measured; nothing projected. Cells/claims move only with a run behind them.
Related docs: `FEATURE_MATRIX.md` (per-model matrix), `CANONICAL_MODELS.md` (the four +
rules), `VARIANTS_INDEX.md` (lineages), `AUTONOMOUS_QWEN05B.md` / `AUTONOMOUS_DIVIDE_05B.md`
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

## The canonical four + status vs the rules

| model | self-host | self-emu | Doom | throughput | in-model Rq | 35B frame | fits |
|---|---|---|---|---|---|---|---|
| llmvm-qwen2.5-0.5b (canonical) | blocked on build | blocked on build | blocked on build | blocked on build | standalone 24L DIV/MOD: 61/61; strict-frame composition pending | measured token gates | is the 0.5B config |
| llmvm-fp64 | **yes** (20.93M steps, 4-way) | ISA depth 2; **5/5 default own-forward programs passed** | **1M translated steps, PC/AX/SP/BP exact** (423/s); stdout lengths only | **793–810/s** CPU | yes (log-sink) | vanilla build TBD | ProtGPT3-MSA 21M +4 |
| llmvm-fp32 | **yes** (19,815 steps, identical bytecode) | loop + **5 ALU programs**; **1 own-forward program passed**, battery still active | **100K transitions exact on audited registers/halt/stdout** (28.59/s) | **43.1–44.5/s** CPU | yes (long division) | vanilla build TBD | APT3-275M-Base +4 |
| llmvm-qwen2-doom-gamelogic | blocked (overlay driver) | step-function microbenchmark evidence | logic decode-exact; **2.85 fps component-based estimate**, integrated frame unmeasured | 17.43 µs/host c4-step | yes | 46-nibble → 35B owed | none (136 L deep) |

## Goal list (ordered)

### G1 — Autonomous 0.5B VM
- The latest combined checkpoint is on canonical `minflop-canonical`; the
  earlier 27-program checkpoint `8c568870` remains preserved.
- **Measured now:** **79/79 programs, 1,020 complete frames, 35,779 emitted
  sequence tokens and 18,244 physical forwards**, every token exact, including
  markers, all memory fields and clean halt. This combines 44 comparison,
  bitwise and LEA programs, eight history fixtures and the original 27 B1 cases.
  Stock unchanged 0.5B config: 494,032,768 dense / 423,392 nonzero parameters,
  889 bands; at most 3,455 FFN units per layer. Peak RSS 3,271.56 MiB.
- **Repairs:** 32-bit address phases and full-word LI/SI; stack zero fill and
  recency/sink balance; ENT/ADJ/JSR/LEV and nested calls; explicit seed-to-PC
  transition so program data cannot cause a premature initial HALT.
- **New repairs:** recent emitted-zero memory sinks, stronger role-query
  positional selection and marker-safe previous-operand copies. Both formerly
  failing 71-frame memory-history cases now pass in the combined build.
- **Later integrated milestones:** MUL/SHL/SHR passed 50/50 isolated programs
  (23 arithmetic plus 27 B1 regressions); 16-bit fetch passed six programs
  reaching index 767. Their combined smoke passes 12/12 programs, 101 frames,
  with the earlier memory/history repairs retained. This later smoke is not a
  rerun of all 79 programs. Evidence: `integrated_arithmetic_fetch_smoke.json`.
- **Corrected sum15:** push 1–4, load 5, add four times, halt: **14 frames**,
  AX=15. The older five-push description computes 19 and is superseded.
- **Validation:** 28 fast VM tests passed; the optional GPU pytest was skipped
  because the separate complete CLI GPU gate supplied the measured evidence.
- **Limits:** measured traces total at most 3,091 prompt+output tokens. The CAM
  still has a finite RoPE horizon. The later fetch patch matches 16 encoded
  index bits and passes a 6,295-token prompt+output case with only three
  executed frames; that does not establish an equally long state history.
  The word-at-address oracle does not certify byte-coherent overlap.
- **Next:** finite-history/fetch design; LC/SC byte-coherent memory;
  full coupled regression; compose corrected divide; the
  88-program corpus through the genuine loop; full-ISA throughput, self-host,
  self-emulation and Doom. No completed full-ISA claim.
- Evidence: `docs/AUTONOMOUS_MEMORY_HISTORY.md`,
  `docs/AUTONOMOUS_ISA_EDGE_CHECKPOINT.md` and
  `analysis/autonomous_qwen05b/integrated_isa_history.json`.

### G2 — Causal in-model divide (feeds G1)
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
- **Next:** composition with the VM's strict 35-token frame; the 250-token
  standalone extension cannot simply be inserted into that contract. No
  integrated VM DIV/MOD or 200k-pair battery claim.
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
- Checkpoint `0ba60101`, integrated as `ec3231b9`.
- Stock Qwen2 reduced-vocabulary prototype: 264,771,456 dense parameters,
  116,492 nonzero. Eight programs / 43 frames / 1,513 forwards pass in each
  tested parameter dtype. The 4-vs-0x10004 alias is reproduced in both.
- This is not a translation of the canonical 217/332-parameter cells; the
  float64-parameter run still uses stock float32 RMSNorm arithmetic.
- Evidence and remaining scope: `docs/VANILLA_MINPARAM_PROTOTYPE.md`.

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
- Autonomous VM: 79/79 programs / 1,020 full frames / 35,779 sequence tokens
  exact in the combined instruction/history gate, including high-address
  word memory, nested calls, signed comparisons, bitwise operations and LEA.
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

- (2026-11-21) vanilla-minparam 35B build: forward-guard PASS, 9/11 byte-exact + 10/11 lockstep vs the shipped fp64 machine (func/loop open).
