# llmvm campaign — goals, status, and the single source of truth (2026-11-20)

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
| llmvm-qwen2.5-0.5b (canonical) | blocked on build | blocked on build | blocked on build | blocked on build | partial Newton prototype (88L) | measured short token gates | is the 0.5B config |
| llmvm-fp64 | **yes** (20.93M steps, 4-way) | **yes** (21-op depth-2 battery) | **500K translated steps byte-exact** (646/s) | **793–810/s** CPU | yes (log-sink) | vanilla build TBD | ProtGPT3-MSA 21M +4 |
| llmvm-fp32 | **yes** (19,815 steps, identical bytecode) | **yes** (loop + recovered six-program ALU battery) | **10K transitions exact on audited registers/halt/stdout** (31.76/s) | **43.1–44.5/s** CPU | yes (long division) | vanilla build TBD | APT3-275M-Base +4 |
| llmvm-qwen2-doom-gamelogic | blocked (overlay driver) | **yes** (step-fn level) | logic byte-exact; **fps unmeasured** (GPU-0 reboot owed) | 17.43 µs/emu-step | yes | 46-nibble → 35B owed | none (136 L deep) |

## Goal list (ordered)

### G1 — Autonomous 0.5B VM
- Branch `autonomous/qwen05b-base-wip`, checkpoint **8c568870**; implementation,
  validator, tests and source-hashed result imported into canonical.
- **Measured now:** **27/27 programs, 172 complete frames, 6,047 forwards**, every
  emitted token exact, including markers, all memory fields and clean halt.
  Stock unchanged 0.5B config: 494,032,768 dense / 423,018 nonzero parameters,
  889 bands; at most 3,332 FFN units per layer. Peak RSS 3,273.65 MiB.
- **Repairs:** 32-bit address phases and full-word LI/SI; stack zero fill and
  recency/sink balance; ENT/ADJ/JSR/LEV and nested calls; explicit seed-to-PC
  transition so program data cannot cause a premature initial HALT.
- **Corrected sum15:** push 1–4, load 5, add four times, halt: **14 frames**,
  AX=15. The older five-push description computes 19 and is superseded.
- **Validation:** 19 fast tests passed; the optional GPU pytest was skipped
  because the separate complete CLI GPU gate supplied the measured evidence.
- **Limits:** measured traces total at most 640 prompt+output tokens. The CAM
  still has a finite RoPE horizon; instruction fetch still matches eight index
  bits. The word-at-address oracle does not certify byte-coherent overlap.
- **Next:** finite-history/fetch design; LC/SC byte-coherent memory;
  comparison/bitwise/remaining ISA gates; compose corrected divide; the
  88-program corpus through the genuine loop; full-ISA throughput, self-host,
  self-emulation and Doom. No completed full-ISA claim.
- Evidence: `docs/AUTONOMOUS_QWEN05B_RESUME.md` and
  `analysis/autonomous_qwen05b/cam32_word_gate.json`.

### G2 — Causal in-model divide (feeds G1)
- Branch `autonomous/divide-05b`, checkpoint `188697a1`; selected standalone files
  integrated into canonical at `5906ff3d`.
- **Measured now:** 16/16 exact 70-token Newton arithmetic traces, but only **11/16**
  reciprocals within one. Actual model: **88 layers, 1,448,425,344 parameters**;
  38.57 seconds including build; 6.73 GiB peak RSS. CPU guards: 13 passed.
- **Next:** repair fractional seed-byte decoding; additional reciprocal refinement;
  quotient/remainder and zero-divisor behavior; 24-layer composition and VM token
  integration. No completed DIV/MOD or 200k-pair battery claim.
- Evidence: `docs/AUTONOMOUS_DIVIDE_05B.md` and its JSON report.

### G3 — Doom and self-emulation on the shipped machines
- **fp64:** 500K translated steps, pc/AX/SP/BP identical every step, 646 steps/s,
  774 seconds wall (`docs/DOOM_ON_MINPARAM_SHIPPED.md`).
- **fp32:** 10,000 translated transitions (6,557 source + 3,443 inserted),
  pc/AX/SP/BP/halt/stdout exact at each transition; 314.907 seconds,
  31.755 steps/s, 804.02 MiB peak RSS. Four runner regression tests passed.
  This is an init prefix, not a completed frame or full-memory equivalence result.
- **fp32 self-emulation:** recovered six-program ALU log has all six expected exits
  and halts (4,649–29,341 steps). No timing inferred. The matching source is
  preserved at `275eaafe` on `release/llmvm-fp32`; its recovery-time hash matches
  the evidence. The original process did not record a launch-time hash.
- Evidence: `docs/DOOM_ON_MINPARAM_FP32.md` and `c4_min/doom_minparam/results/`.
- **Next:** byte-coherent memory for the later WAD parse and a complete frame;
  neither is established by the prefix check.

### G3b — Vanilla min-param carrier experiment
- Checkpoint `0ba60101`, integrated as `ec3231b9`.
- Stock Qwen2 reduced-vocabulary prototype: 264,771,456 dense parameters,
  116,492 nonzero. Eight programs / 43 frames / 1,513 forwards pass in each
  tested parameter dtype. The 4-vs-0x10004 alias is reproduced in both.
- This is not a translation of the canonical 217/332-parameter cells; the
  float64-parameter run still uses stock float32 RMSNorm arithmetic.
- Evidence and remaining scope: `docs/VANILLA_MINPARAM_PROTOTYPE.md`.

### G4 — d3200 gamelogic completion
- **fps MEASURED 2026-11-21 on GPU 1** (no reboot needed): ≈2.9 fps 1-GPU contended /
  4.1 uncontended prior (10.5 floor), folded-gameplay throughput, decode-exact
  (`docs/D3200_GLOGIC_FPS_2026_11_21.md`). Remaining: self-host on the autonomous
  substrate, 46-nibble → 35-byte frame conversion.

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
- GPU-0 reboot for G4.

## Completed milestones (2026-11-19/20, all with runs)

- fp32 self-host: on-machine cc, bytecode identical to host (19,815 steps).
- fp64 + fp32 self-emulation (depth 2): 20,489-step loop program, byte-exact 3 ways.
- fp64 self-emulation extended to the 21-opcode ALU battery (incl. two's-complement).
- fp32 Doom: 10,000 translated transitions checked; six-program self-emulation ALU log recovered and source preserved.
- fp64 Doom: 30K steps byte-exact at 857 steps/s, extended to **500K translated steps (~318K doom steps) byte-exact at 646 steps/s** (774 s wall, 2026-11-20).
- llmvm-fp32 package: 88/88 corpus, census re-verified, self-host + self-emu gates.
- Honesty sweep: docs `2aa95816`, HF cards `702132d3`, blog passages tagged.
- Autonomous VM: 27/27 short programs / 172 full frames / 6,047 forwards exact,
  including full-word high-address memory and nested calls (8c568870).
- Divide: current 16/16 exact Newton traces, reciprocal accuracy 11/16; prior
  multiply/seed milestone counts are historical and not a completed-divider gate.

## Working agreements that are load-bearing

- Forks resume from committed heads; WIP committed on every crash (nothing lost through
  6 router-limit deaths so far).
- One root cause per cycle; first-divergence (step, row, dim) in every commit; gates
  re-run after every change; one clean revert per failed attempt.
- No claim without a run; harness bugs get called out as harness bugs (the frame-slicer
  and the probe-rule lessons).
- RSS ≤ 8GB, never dense; PYTHONHASHSEED=0; no gh CLI; never bare `git stash`.

- (2026-11-21) fp64 Doom 1M translated steps byte-exact (423/s contended; stdout equal).
- (2026-11-21) vanilla-minparam 35B build: forward-guard PASS, 9/11 byte-exact + 10/11 lockstep vs the shipped fp64 machine (func/loop open).
