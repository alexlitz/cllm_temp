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
| llmvm-qwen2.5-0.5b (canonical) | blocked on build | blocked on build | blocked on build | blocked on build | yes (standalone 18L) | ✓ defined | is the 0.5B config |
| llmvm-fp64 | **yes** (20.93M steps, 4-way) | **yes** (21-op depth-2 battery) | **30K steps byte-exact** (857/s) | **793–810/s** CPU | yes (log-sink) | vanilla build TBD | ProtGPT3-MSA 21M +4 |
| llmvm-fp32 | **yes** (19,815 steps, identical bytecode) | **yes** (loop program) | not run (~10× slower + adapter) | **43.1–44.5/s** CPU | yes (long division) | vanilla build TBD | APT3-275M-Base +4 |
| llmvm-qwen2-doom-gamelogic | blocked (overlay driver) | **yes** (step-fn level) | logic byte-exact; **fps unmeasured** (GPU-0 reboot owed) | 17.43 µs/emu-step | yes | 46-nibble → 35B owed | none (136 L deep) |

## Goal list (ordered)

### G1 — Autonomous 0.5B VM (THE critical path; everything 0.5B-shaped waits on it)
- Branch `autonomous/qwen05b-base-wip`, worktree `.claude/worktrees/agent-a7c54ce40b737324d`.
- **Done:** substrate in stock `Qwen2ForCausalLM` (real 0.5B config, tied embeddings,
  494M/412K-nnz); literal generate() loop; forward-guard test; fetch CAM from prompt
  tokens; memory CAM over emitted MEM rows; gates green: `imm_halt` 2/2, `imm3` 4/4,
  `imm_edge` 4/4, `jmp` 3/3; PSH STK exact, SP 3/4 bytes; wraparound-CIN algebra proven
  (131,072/131,072) with pieces b–c committed inert; 24-layer dependency map closed.
- **Next:** finish piece d/e (NADD suppress; WIP `1478a2cb`) → PSH milestone → BZ →
  ADD → SUB → LI → SI → ENT → LEV → JSR → multi-op programs (sum-1..5; call chain).
- **Then (stage 2):** compose the divide unit (G2); 8-bit→32-bit widening (fetch index,
  memcam address, MEM absorb — mapped in the doc); MUL/DIV/MOD; the 88-program corpus
  sample through the genuine loop; conformance gate (`vanilla05b_conformance`) passes;
  measured steps/s; then fill the whole 0.5B matrix column.

### G2 — Causal in-model divide (feeds G1)
- Branch `autonomous/divide-05b`, worktree `.claude/worktrees/autonomous-divide`.
- **Done:** substrate (token-only, causal, 0.5B shape); borrow chain 74/74; log-sink 1/b
  to 4.6e-6; exact integer multiply 72/72 through the AR loop; Newton **seed 73/73**
  (worst ±2.0); 0 preamble tokens.
- **Next:** finish NIBV-lane fix (WIP `af7225ae`) → Newton steps 1–2 (gate each against
  its convergence bound) → finals (q·b, rem, ±1 snap, emission) → edge set → ≥200k
  random-pair battery → 54→≤24-layer phase-sharing consolidation (battery re-run) →
  interface doc for G1 composition.

### G3 — Doom on the shipped machines (extends today's fp64 result)
- **Done:** fp64 30K real Doom steps, pc/AX/SP/BP identical every step, 857 steps/s
  (`docs/DOOM_ON_MINPARAM_SHIPPED.md`, commits `d4c4deb8`+`197fe278` on canonical).
- **Next:** fix the driver crash (`str.decode` on `str` in rd_str — harness bug, killed
  the 11M-step continuation at 16:48 Nov 19; NOTHING claimed from that run) → extend the
  byte-exact run (300K steps ≈ 6 min at 857/s) → fp32 Doom smoke (register-halves
  adapter) → optionally the byte-coherent CAM shim (designed) if the title frame is
  ever wanted on this machine.

### G4 — d3200 gamelogic completion
- fps end-to-end (OWED: GPU-0 reboot — GPU0 DRM nodes wedged), self-host on the
  autonomous substrate, 46-nibble → 35-byte frame conversion.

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
- fp64 Doom: 30K steps byte-exact at 857 steps/s, extended to **500K translated steps (~318K doom steps) byte-exact at 646 steps/s** (774 s wall, 2026-11-20).
- llmvm-fp32 package: 88/88 corpus, census re-verified, self-host + self-emu gates.
- Honesty sweep: docs `2aa95816`, HF cards `702132d3`, blog passages tagged.
- Autonomous VM: first byte-exact step (imm_halt 2/2), JMP 3/3, PSH 3-of-4 bytes.
- Divide: multiply 72/72, seed 73/73.

## Working agreements that are load-bearing

- Forks resume from committed heads; WIP committed on every crash (nothing lost through
  6 router-limit deaths so far).
- One root cause per cycle; first-divergence (step, row, dim) in every commit; gates
  re-run after every change; one clean revert per failed attempt.
- No claim without a run; harness bugs get called out as harness bugs (the frame-slicer
  and the probe-rule lessons).
- RSS ≤ 8GB, never dense; PYTHONHASHSEED=0; no gh CLI; never bare `git stash`.
