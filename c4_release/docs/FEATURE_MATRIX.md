# llmvm feature matrix — canonical models (ledger audit 2026-11-21 UTC)

All variants listed are **32-bit** (the release rule). Measured results, derived
estimates and untested entries are labeled separately. Sources are in the notes
under the table.

Release rules for the canonical three (decided 2026-11-19): each model must run the
**full c4 ISA**, **self-host** (compile C via its own system-prompt compiler, on the
machine), **self-emulate** (run an interpreter of itself), use the **35-byte-token step
frame**, and **fit inside named standard LLM hosts** (novel configs allowed — the fit
row lists them specifically). Cells not yet at a rule say so. *\[draft — AI-written,
pending review\]*

| | **llmvm-qwen2.5-0.5b** (canonical) | **llmvm-fp64** | **llmvm-fp32** |
|---|---|---|---|
| Family | LLM-shaped (stock Qwen2) | min-param | min-param |
| Word size | 32-bit | 32-bit | 32-bit |
| Shape | Stock Qwen2.5-0.5B: hidden 896, 24 L, 14q/2kv, head 64, FFN 4,864, vocabulary 151,936, tied embeddings | 444 unrolled / 217 stored / 21 distinct values | 2,418 unrolled / 332 stored / 26 distinct (31-op core); 2,498 unrolled with the 39-op I/O head |
| Parameters: total (dense) | **494,032,768** in the autonomous carrier | 182,784 as a vanilla d64 decoder unrolled to its 6-layer deepest chain (42,240 weight-tied) | 956,992 as a vanilla d64/32L decoder |
| **Parameters: non-zero** (separate from dense totals above) | **915,996** in the v2 release build (state-dict `8306321d…`, 2026-11-24; v1 `5bccf8bb…` 881,546 recoverable); 455,808 of these are three normalisation-anchor columns written on every embedding row, so ~425.7K excluding them (the earlier 423,018 was a previous checkpoint) | **217 stored / 444 unrolled** | **332 stored / 2,418 unrolled** (39-op build: 412 / 2,498) |
| Number format | float32 | one float64 per value | float32 half-limbs |
| Runs in vanilla `transformers` code with the REAL Qwen2.5-0.5B config | **yes, for the measured 128-program subset**; config and tied weights asserted by the token validator. Full-ISA conformance remains unfinished | **2026-11-23: the runnable vanilla carrier is the 0.5B engine itself with a retargeted token base** (real Qwen2.5-0.5B shape; 359,733,120 dense / 281,982 non-zero at vocab 2,048). 88-corpus **86/88** on all three gates — 32-bit reference, lockstep with the shipped fp64 machine, lockstep with the shipped fp32 machine (3,938/4,070 steps); the two failures are `loop_sum_0/1` at step 377, the long-context wall of the engine version it vendored (pre END-park). Not a d64 min-param-shaped model. `VANILLA_MINPARAM_QWEN2.md` | same single carrier (float32, byte tokens); passes lockstep against the shipped fp32 machine 86/88. A separate half-limb-datapath build was not made |
| Step format | **35 byte tokens per VM step**, one stock forward per emitted token | one machine step per instruction | same |
| Program enters via | Program and seed as prompt tokens; thereafter only the model's own emitted tokens | host loader, or **compiler as system prompt** | host loader |
| Whole ISA incl. in-model DIV/MOD | **Yes — composed** (radix-16 long-division DIV/MOD inside the 35-token VM step, 9f4b5873; divmod gate 34/34; full ISA except READ/PRTF).  ⚠ **2026-11-23 operand battery (0.5B): 7,368/7,832 random-operand DIV/MOD programs pass; all 464 failures are a stack-byte fault at step 2 (frame offset 21/22, STK emitted as 0) BEFORE the divide runs — value-dependent, ~10% of uniform operands; root cause under investigation (`fix/05b-step2-stk-byte`). The divide itself: digit steps PROVEN by Z3 on the real weights under exact-arithmetic semantics (`radix16-ses-z3`); fp32 not bit-exact (silu leak ≤ 6.6e-9 limb units, within margin). | yes (softmax1 log-sink divide) | yes (long division) |
| How the step executes | Literal causal autoregressive loop with `input_ids` and KV cache; reference runs only after generation | designed cells; runtime partly exact-arithmetic shortcuts (divide + bitwise run neural units) | runtime is exact-arithmetic shortcuts |
| Self-hosts | not yet; pending complete autonomous ISA and corpus gates | **yes**: 20.93M steps, byte-exact 4 ways | **yes** (2026-11-19): on-machine cc 19,815 steps / 463 s CPU, bytecode identical to host compiler, compiled program runs correct (gate `tests/test_selfhost.py`) **2026-11-23 recheck:** on larger programs too (if/else: 45,219 machine steps; loop: 76,657) the machine's bytecode equals the host compiler's word for word once both are read as 32-bit values; the earlier 'different codegen' note was a signed-vs-unsigned comparison error. The machine's output also carries 4 zero data bytes the host omits |
| **Emulation A — own-forward** (a program ON the machine computes the NETWORK's own step function; the user's priority definition) | not built (needs complete ISA; port plan queued) | **6/6 with the loop gate (2026-11-23):** loopsum 143/143 rows + 44/44 writes exact, 2,630,027 emulator steps, 5,437 s (`analysis/ownforward/fp64_loop_battery_2026_11_23.log`). Earlier default battery 5/5: straightline, branch, cmpmix, array and callchain; 315 PC/SP/BP/AX rows and 107 ordered writes exact, emulator halt required. 5,546,666 emulator steps / 9,917 s summed rounded gate wall time; opt-in loopsum skipped. See `OWNFORWARD_SELFEMU.md`  ✅ **FIXED 2026-11-23 (dbe81b77): generator corrected; Z3 proves all 29 emulator opcodes equal the machine over the full 32-bit range (`fixsv-ownforward-tv`); fp64 gates re-pass. History:** emulator ≠ machine for SHL/SHR with negative or signed operands (`-8>>1`, `5<<-1`) and DIV/MOD with divisor > 32,768 (`70000%40000`)**; proven equal for the other 25 opcodes on the stated domain. The passed gates never exercise those cases. | **5/5 gates byte-exact on the limb machine** (loopsum opt-in-skipped): straightline 21/21+9/9 · branch 21/21+8/8 · cmpmix 35/35+11/11 · array 199/199+63/63 (4,857,002 steps, 36 h) · callchain 39/39+16/16 (283,518 steps); ~24,300 machine-steps per emulated step (array) ≈ 0.0018 emulated-steps/s at native 43 st/s |
| **Emulation B — ISA depth 2** (machine runs a C interpreter of its own compiled bytecode) | n/a (build in flight) | **yes**: 137 emulated instr in 29,341 machine steps — **3.7–3.8 emulated/s** vs base 793–810/s, **slowdown ~214×**; ALU battery same class **Update 2026-11-23:** with the rewritten 27-opcode emulator the depth-2 sum program takes 14,716 machine steps (was 29,341); the fp32 package still carries the old emulator | **yes:** loop plus five ALU programs, expected exits and halts; loop uses 29,341 outer steps. Recovered log has no timing, so no throughput inferred (`fp32_selfemu_alu_recovered.json`) |
| **Emulation C — ISA depth 3** (interpreter interpreting the interpreter) | n/a | **yes (2026-11-23):** the emulator interpreting the emulator interpreting the sum program returns exit 15 on the fp64 machine in 1,437,850 machine steps (same count as the reference engine, ~55 min). Needed a rewrite of the emulator as a complete compiler-ABI interpreter (27 opcodes, one address-keyed memory, loads the data segment); the old 21-opcode version silently skipped ADJ/BNZ/LC/LEV/NOP/SC. Depth-3 on the five ALU programs: reference engine only | not attempted |
| **Emulation D — host-embed** (VM as a sub-network inside another LLM) | — | placement mechanisms executed on ProtGPT3-MSA/APT3 (depth-zero exact, MoE→dense 3.1e-6, padded head 4.1e-5), but no runnable carrier fits them; in-host execution done only in Qwen2.5-0.5B (14/14, host outputs destroyed) | static fit only; queued |
| **SGD-stable** (byte-exact weights as a stable training attractor) | **measured, not stable** (A5, `docs/A5_CANONICAL_05B_BASIN.md`): the canonical endpark weights were not built from the bounded-LUT primitives, and their static basin is about **ten non-zero weights moved by one float32 ulp** (34/34 in 5 of 5 seeds; ~85 weights: 4 of 5 seeds; ~890: mean 28.6/34; all 881,546: 0/34). 0/34 at every σ of the 1e-5…1e-2 grid under both noise models. First to break: tied embedding/LM head, `gate_proj`, `down_proj`, and decoder layer 23; `q_proj`, `k_proj` and the final norm tolerate one ulp everywhere. One recovery run (hinge loss, gradient on the non-zero support) diverged, 33/34 → 0/34. Exactness also depends on float summation order (same weights via a COO matmul: 37 of 6,089 positions wrong). CPU only (GPUs full); basin measured on the CSR execution and confirmed on the dense stock forward | **FULL 31-OP ISA + COMPOSED MACHINE** (`sgd/full-isa-attractor`, `docs/SGD_FULLISA_ATTRACTOR.md`, E2 update 2026-11-23): read-out 100% byte-exact at every T, GD-preserved; with **private key lanes** the full-ISA static basin returns to the 6-op subset's 3e-4 (shared lanes 2e-4) and recovery from σ=1e-3 and 3e-3 is 100%. **Composed stepping machine** (PC/AX/SP/BP + CAM memory, every next-state byte through the bounded LUT; plumbing lanes fixed): autoregressive byte-exact on the **full corpus 1096/1096**, 50/50 stratified gate, 42/42 supplementary (all 31 ops); static basin 5e-4 private / 1e-4 shared; private recovers 50/50 from σ=1e-3 in every trial at lr ≤1e-4 (recovered weights 1096/1096), not from 3e-3. **Negative:** with weight decay on, exactness is lost past ≈16k steps (decay reaches the LUT snap boundary; AdamW lr 1e-3 → 0/50, SGD diverges); wd=0 holds. Plus the #914 graft into stock Qwen2.5-0.5B-Instruct (320/320 byte-exact, RL-stable with an architectural decouple) | same construction family, not yet applied |
| **Doom** | not tested | **1,000,000 translated steps**, PC/AX/SP/BP identical each step; 2,363.2 s / 423 steps/s. Legacy runner reports stdout lengths of 98 B each, but does not compare contents or halt-state equality. No frame or full-memory result from that run. **2026-11-23, with a DRIVER-SIDE byte-coherent memory shim and ABI translation (neither is a designed cell): the whole title run, segment-parallel** — 47 processes, each started from a reference checkpoint, boundary state digests linked, together covering all **97,552,051 translated steps (67,768,103 doom) to HALT**; PC/AX/SP/BP/halt every step + full memory/stdout; final stdout sha == native oracle's, title framebuffer line `2e883404`; 282–442 steps/s per process, 66.8 CPU-hours. Not one continuous execution (longest continuous shimmed run from step 0: 3,584,000 steps). Unshimmed, the machine first goes wrong at doom step 22,052,517 (a byte→word load), not in the WAD parse (`DOOM_ON_MINPARAM_SHIPPED.md` §B6) **2026-11-24: whole Doom program from boot to HALT in ONE continuous process under sound speculate-and-verify: 97,552,051 steps, all accepted by the fp64 machine, HALT verified, stdout (135,377 bytes) equal to the reference, 1,150 s wall (84.8K accepted steps/s, CPU, 4 workers, contended)** — byte-coherent memory per lane (driver-side shim); one shim assumption argued, not proven. `analysis/speculation_all/doom/results/boot_to_halt_cpu_w4.json`. **2026-11-24: GAMEPLAY — the looping E1M1 image from boot, 12 frames, every step verified by the fp64 machine under sound speculation: 434,534,400 steps, 12/12 frames equal the committed c4vm32 hashes, stdout equal, 3,353 s wall (129.6K steps/s, CPU, 7 workers, contended); signed divide via translated stream, input feed + frame drain as checked seam state; tamper tests (signed quotient, input byte, frame drain) rejected.** `analysis/speculation_all/doom/results/e1m1_boot_12frames_w7.json`. ⚠ **2026-11-24: the proof agent found soundness holes in the speculation verifiers used for these Doom runs** (draft-chosen short rounds leak a lane's stores across the seam; incomplete fd seam state for subdirectory OPEN paths; LiteHost vs Host on malformed frame lines) and in the pipelined tier-2 Packer (trusts the draft's chunk label). **Update 2026-11-25:** all six holes fixed (`fix/spec-verifier-soundness`, merged); boot->HALT re-run under the fixed verifier PASSES (queue `svfix-rerun-doom-boot-halt`), corpus/self-host/long/adversarial re-runs pass; E1M1 12-frame re-run pending. | **100,000 translated steps (63,358 source + 36,642 inserted)**, PC/AX/SP/BP/halt/stdout exact; 3,497.580 s / **28.591 verified steps/s**, 686.875 MiB peak RSS, **32 configured Torch threads**. Empty stdout, no I/O opcode in this prefix; no frame or full-memory result (`fp32_doom_100000.json`, commit `9490844b`) **2026-11-23, with the driver-side byte shim:** small-C gate passes; a Doom window across the first byte→word load (from a checkpoint at doom step 22,050,000, 14,665 translated steps) matches the reference at every step; without the shim fp32 diverges at doom step 22,052,517 |
| Proofs | 128/128 full-token program regressions, 1,495 frames; not full ISA or unbounded-memory certification | exhaustive divide check + Z3/Lean lemmas | fp32-limb proof doc |
| **Depth** (layers; effective depth for looped builds) | **24** (the stock 0.5B depth; byte pipeline exactly fits — the carry rides emitted tokens, not layer depth) | **6** vanilla (deepest chain; looped = 1 shared block × 6 = effective 6) | **32** vanilla (the long-division depth) |
| Max full-ISA throughput (measured, machine held fixed) | **1.05 steps/s (36.7 tok/s)** measured on GPU 1 for sum15 through the genuine AR loop — early pre-optimization build, 24/25-program battery | **793–810 steps/s** (CPU, 1 thread, B=1) | **43.1–44.5 steps/s** (CPU, 1 thread, B=1). Separately, a related min-param compact cell (dense 10-layer — the machine that actually ran the 30K Doom trace byte-exact): **0.101–0.123 µs/step** on random operands |
| Step frame (release rule: 35 byte tokens) | **35 byte tokens**, measured in the autonomous loop | n/a today — runtime has no token frame; the vanilla Qwen2 build will adopt 35B | n/a today — same |
| Fits inside (specific standard models, novel configs allowed) | The autonomous subset uses the **exact Qwen2.5-0.5B config**; full-ISA composition is still required | **No runnable carrier fits ProtGPT3-MSA or APT3-275M** (2026-11-23): the carrier needs 894 residual dims, 24 layers, 4,102 FFN units, 14 heads; ProtGPT3-MSA is short on every axis and APT3 on hidden/FFN/heads. Those were static fits of the d64 census shapes. Executed instead: the carrier written into the real Qwen2.5-0.5B checkpoint runs 14/14 short corpus programs byte-exact through the host's forward; the host's own outputs are destroyed (every layer overwritten) | same finding as fp64 (one shared carrier) |
| **Corpus (full 1,096)** | **1,096/1,096 (2026-11-23) on the lean sparse runner, every token checked:** 1,082 without compaction (1,053 CPU lanes + 29 GPU CUDA-graph lanes) + 14 with compaction (8 longer than the 32,768 window, 6 that fail at ~16K tokens without it — the package's plain `run_ar` fails at the same tokens). **Package's literal generate loop: 1,096/1,096 (2026-11-24)** — 1,065 plain (603 + 462, every token compared) + 31 long programs with compaction; results in `analysis/corpus1096_05b/`. `CANONICAL_FASTPATHS.md` | **1096/1096** exit + stdout (175 s CPU, package log) **and per-step state trace: 84,908/84,908 steps exact on (pc,AX,SP,BP), memory checked at every K=64 checkpoint (48,223 cells, 0 mismatches)** via the tier-2 core and the stock step() (2026-11-23) | **1096/1096** exit + stdout (2,307 s CPU, package log) **and per-step state trace 84,908/84,908 steps exact** (tier-2 core + stock step(), 2026-11-23) |
| Hugging Face (private) | local release directory prepared 2026-11-23 (`hf_release/llmvm-qwen2.5-0.5b`, 1.5 MB sparse weights + deterministic build, CPU smoke 5/5); NOT uploaded | uploaded (self-contained package) | packaged + verified 88/88 on `release/llmvm-fp32`, not yet uploaded |
| **Doom frame throughput** *\[draft — AI-written, pending review\]* | none — no frame completed; title blocked on the build | None as a rate — one title frame was completed segment-parallel (47 processes, 66.8 CPU-hours summed, driver-side shim); that is a correctness result, not a throughput | None — the 100K-transition run covers an initialization prefix; no frame completed |
| **Self-host speed** *\[draft — AI-written, pending review\]* | blocked on the build | full chain **20.93M steps**, 4-way byte-exact; one-liner on-machine cc **19,815 steps / 45.4 s** measured | one-liner on-machine cc **19,815 steps / 463 s** measured (43 steps/s class); scales linearly with source size |
| **Step anatomy** *\[draft — AI-written, pending review\]* | **35 tokens per VM step**, one forward per token; **KV cache measured 24.54 KB/token = 0.859 MB per step** (683 positions at halt — cache is small; horizon concerns are RoPE reach, not memory); complete output including final HALT checked by `validate_autonomous_qwen05b.py` | no token stream (runtime); the vanilla Qwen2 build will carry 35 tokens/step | same |
| **Acceleration: incremental decode** *\[draft — AI-written, pending review\]* | KV-cache token-by-token loop (the plain `generate()` inner loop); several programs batched per forward in the validators | n/a (tensor runtime, one machine step per call) | n/a (same) |
| **Acceleration: memory reads** *\[draft — AI-written, pending review\]* | none beyond attention itself (memory is content-addressed attention over emitted MEM rows) | runtime evaluates the designed CAM cell through an exact sorted/dict lookup (an arithmetic shortcut checked equal to the cell's code). Latest-write-wins and zero-on-miss come from the cell's code (exact address match + hard argmax picking the last matching row), not from a softmax over its 10 stored weights — a literal softmax averages duplicate writes and returns a wrong row's value on a miss [^mem] Byte-addressed variant built 2026-11-23 (`BYTECELL_MEMORY.md`): +11 stored weights (217→228), each word read becomes 4 byte reads; runs Doom's byte→word loads with no driver shim; not yet in the shipped package; its read is the same exact-match + hard-argmax select, not its softmax [^mem] | same, on half-limbs (same cell code [^mem]) |
| **Acceleration: lane batching** *\[draft — AI-written, pending review\]* | not measured | lock-step batching does NOT scale on CPU (496 → 81 steps/s at B=256); segment-parallel lanes do (below) | same negative (43 → 20 steps/s at B=256) |
| **Acceleration: draft → verify** *\[draft — AI-written, pending review\]* | teacher-forced verify being built and measured now (agent in flight) | checkpoint spec-decode: 13,777 accepted steps/s CPU; sync-free GPU core (device-resident state and bounded write-log memory, one readback per segment) 224–501K verify | same core: up to 660K verify / 252K end to end ✅ **FIXED 2026-11-23 (dbe81b77): sound acceptance (C0–C7) is now the default; all 6 adversarial drafts rejected; full corpus accepted per step; sound-rule verify throughput (contended) fp64 341K graph / 108K corpus GPU, fp32 48.6K / 16.2K — end-to-end 0.81–0.99× the old rule. History:** the earlier rule was UNSOUND against an arbitrary draft — memory reads and seam registers are draft-trusted; 6 constructed wrong drafts accepted (queue `fastpath-adversarial`). Throughput figures above are for that rule; a sound rule (checks C0–C7) is proven at control level (`fastpath-control-z3`) but not yet the shipped default or re-timed. `PROOF_FASTPATH_SOUNDNESS.md` (proof/fastpath-soundness) |
| **Acceleration: CUDA graphs** *\[draft — AI-written, pending review\]* | not attempted | verify step captured and replayed: up to 1.44M accepted steps/s verify-only; end to end 140–346K, bound by the Python draft | captured without changes |
| **Acceleration: sparse / gathered kernels** *\[draft — AI-written, pending review\]* | weights are ~0.09% non-zero but run through the stock dense forward | n/a (hundreds of weights) | n/a |
| **Acceleration: model-change folds** *\[draft — AI-written, pending review\]* | none | none | none |
| **Acceleration: long runs** *\[draft — AI-written, pending review\]* | **context compaction by frame selection (2026-11-23):** host re-selects already-emitted frames verbatim (creates no token, computes no value); 100,066-token program exact (3× the 32,768 window, 12 compactions, context ≤ 8,969); 88/88 with compaction forced. On-machine compile still blocked (program is 51,065 prompt tokens; READ/PRTF unwired; ~765 live cells vs ~100–250 horizon). `AUTONOMOUS_VM_LONGRUN.md` | Doom verified as digest-linked parallel segments (not one continuous process) | serial only so far |
| **Speculation (draft→verify)** *\[draft — AI-written, pending review\]* | planned consumer (stage 2); nothing measured | **end-to-end measured: stock harness 13,777 accepted-steps/s @B=256 CPU (27× over serial); SYNC-FREE TIER on a shared GPU 1 (2026-11-23, 0 divergences throughout): verify-only up to 1.44M accepted-steps/s with CUDA-graph replay (capture now works), end-to-end 140–346K accepted-steps/s (bound by the Python draft); full 1,096 corpus 1096/1096 programs / 84,908 steps per-step exact + memory at every checkpoint; the compact cell measured as a verifier at 57K (slower than this tier)**. Compact-cell verifier: 0.101–0.123 µs/step batched. Measured 2026-11-20 on the SHIPPED fp64 runtime itself (CPU): batching does **not** scale there — 496 steps/s at B=1 falling to 81/s at B=256 (8 threads no better: 200/64) — the fast figure belongs to the compact cell, not this runtime | **tier-2 core measured on the fp32 machine (2026-11-23): verify up to 660K accepted-steps/s, end-to-end up to 252K (graph replay, shared GPU 1), 0 divergences; full 1,096 corpus 1096/1096 per-step exact** ✅ **FIXED 2026-11-23 (dbe81b77): sound acceptance (C0–C7) is now the default; all 6 adversarial drafts rejected; full corpus accepted per step; sound-rule verify throughput (contended) fp64 341K graph / 108K corpus GPU, fp32 48.6K / 16.2K — end-to-end 0.81–0.99× the old rule. History:** the earlier rule was UNSOUND against an arbitrary draft — memory reads and seam registers are draft-trusted; 6 constructed wrong drafts accepted (queue `fastpath-adversarial`). Throughput figures above are for that rule; a sound rule (checks C0–C7) is proven at control level (`fastpath-control-z3`) but not yet the shipped default or re-timed. `PROOF_FASTPATH_SOUNDNESS.md` (proof/fastpath-soundness) |

**d3200 removed from the canonical set (2026-11-23).** The wide Qwen2 game-logic build
(`llmvm-qwen2-doom-gamelogic`, hidden 3,200, 147 layers) is retired to the legacy list: through
its genuine forward it does not carry register values above one byte (11/19 on its own synthetic
battery, 37/76 on real Doom operand states), its memory is 8-bit, it is host-driven, and every
fps / self-emulation figure it had was a timing of that unverified step. Evidence:
`D3200_GLOGIC_FPS_2026_11_21.md`. Its kernel techniques (sparse megakernel, per-opcode gather,
fused attention, byte-split emit) are recorded as candidates to port to the 0.5B.

Legacy / not canonical (for reference): the #923 token pipeline (a per-token fit, not a runnable
model), the 8-bit builds, the retired purpose-built Qwen2 Doom model, the nibble VM (measured
Doom title 57.8 fps), the 1096 compiler-DSL model.

## How the min-param runtimes execute (2026-11-18 audit) *\[draft — AI-written, pending review\]*

The min-param machines are *defined* by designed weight cells (attention + softmax1, SiLU/SwiGLU
MLPs, a CAM memory cell) — those are what the census counts and the proofs cover. The memory
cell's latest-write-wins and zero-on-miss behaviour is in its selection code (exact address match,
hard argmax over the last matching row), not in a softmax over its stored weights [^mem]. The runtimes
evaluate the same functions with exact arithmetic shortcuts checked equal to the cells; only the
fp64 divide (softmax1 sink) and bitwise (SiLU) units run as neural units on the step path. The
browser WebGPU "min-flop verify" shader is a GPU interpreter with the fp32 machine's arithmetic, no
weights. A fully vanilla implementation of each (a stock Qwen2 decoder, mostly zeros) is the fix
in progress; the 0.5B-config one is to be canonical.

[^mem]: *\[draft — AI-written, pending review; 2026-11-24, chore/shim-doompage-cleanups\]*
    Memory on **llmvm-fp64 / llmvm-fp32** (and the byte-cell variant): the CAM cell stores 10
    weights, but its read semantics — the latest write to an address wins, and an address never
    written reads 0 — come from the cell's code: an exact-match gate on the address score
    (score == 8 nibbles) and a hard argmax that takes the last matching row, falling back to 0.
    Read as a literal softmax over those weights, the cell is wrong: two writes 5 then 7 to one
    address read 6.0, and a query that matches no row reads 5 instead of 0
    (`docs/PROOF_OPTIMIZATIONS.md` O1′, `analysis/proof_optimizations/results/cam_literal_softmax_cex.txt`). The byte cell's
    softmax (temperature 40, no recency term) likewise reads 1.5 for writes 1 then 2; its built
    read uses the hard argmax (`docs/PROOF_BYTE_MEMORY.md`, "The softmax and the latest-wins
    margin"). A softmax realisation would need a write-ordinal key and a much higher temperature
    (design lemma `bytemem-margin`, not built). This is **not** the case for
    llmvm-qwen2.5-0.5b, whose memory is attention over emitted MEM rows in its stock weights.

## How they relate

- **Families.** *Min-param* (also called min-flop in older docs) is the hand-built "clever"
  c4 VM: every weight designed, as few as possible. The 8-bit d64 reference runtime
  (`llmvm-minparam-runtime`) is also min-param but is excluded here by the 32-bit rule.
  *LLM-shaped* builds express the machine inside stock Qwen2 blocks. The *nibble VM* is the
  older hand-built transformer that carries the measured Doom title result.

- **fp64 and fp32 min-flop are the same machine design** with different number formats:
  fp64 holds each 32-bit value in one float64 (smallest, simplest units); fp32 splits it
  into half-limbs so it runs in pure float32.
- **The Qwen2 builds express the machine as a standard LLM** (stock attention + MLP
  blocks). The current autonomous carrier uses the exact 0.5B config for a tested
  subset. The older full-ISA overlay build is a separate implementation; the d3200
  builds are wider so Doom's full ISA fits with room for speed work.
- **Doom vs game logic:** both d3200. The Doom build adds render superinstructions
  (opcodes 50–54, a model change); the game-logic build has no folding and uses only
  optimizations that stay exact on any weights.
- **The token pipeline** is the only one inside the stock 0.5B dimensions, but its divide
  takes 1/b from the host.

## Sources
Audit snapshots and source hashes for the shipped-runtime rows are preserved in
`analysis/campaign_audit/results/campaign_audit_20261121.json`. Own-forward
results in that original snapshot are partial observations. The later
`ownforward_fp64_complete_20261121.json` records the fp64 5/5 default-battery
completion; the fp32 job remains active with one reported pass. The fp32 Doom JSON records 32 configured Torch threads; the historical
one-thread throughput row is a separate benchmark. The D3200 frame-throughput
entry combines component measurements from different runs.

1. `examples/clever_fp64_machine_census.py`, run 2026-11-18 (self-check passes).
2. `docs/FP64_VS_FP32_AND_PYTHIA_FIT.md`.
3. `docs/recovered/docs/FULLISA_MONOLITH_PARAMCOUNT_2026_09_06.md`, `FULLISA_MONOLITH_2026_09_05.md`.
4. `docs/FITS05B_LEAN_DIVIDE_REPORT.md`; host 1/b: `c4_min/_token_pipeline_divmod.py:392`.
5. `docs/TRANSPILER_M5_REPORT.md`.
6. `docs/recovered/docs/SELFEMU_NATIVE_EFF_QWEN_2026_09_06.md`.
7. `docs/recovered/docs/SELFEMU_MINFLOP_DOOMRT_2026_09_05.md`.
8. `docs/recovered/docs/DOOM_MINFLOP_TITLE_REALTIME_2026_09_06.md`.
9. `docs/INTERP_FP32LIMB_PROOF.md`.
10. `analysis/bench_variants/bench_cpu.py` → `cpu_2026_11_18.json`: 4 programs (arith, loop to 1000,
    recursive fib(15), bubble sort of 20), 25–35,523 steps each, run to HALT, all byte-identical to
    the Python c4 interpreter (which runs the same programs at ~2.2M steps/s). fp64 793–810 steps/s;
    fp32 43.1–44.5 steps/s. CPU, torch 2.10, 1 thread, B=1 (no batching).

## Resumed prototype evidence (2026-11-21)

The repaired reduced-vocabulary vanilla carrier passes **25/25 programs in each
of its float32 and float64-parameter builds**, with identical emitted-token hashes
(170 frames / 5,975 B1 forwards per build). It has 264,771,456 dense / 122,435
nonzero parameters, 866 residual dimensions and at most 3,331 FFN units. ENT,
nested-call storage and full-address word-memory fixes replace the earlier failing
baseline. The maximum measured total context is 640 positions; byte coherence,
long history and full ISA remain open. This prototype does not fill the canonical
minimal-cell translation cells; stock RMSNorm still uses float32 arithmetic.
See `VANILLA_MINPARAM_QWEN2.md` and the two `controlflow_word_*.json` reports.

The current causal Newton prototype emits 51/51 exact 191-token arithmetic
traces and all 51 reciprocals meet the within-one target. It uses the actual
stock 24 layers / 494,032,768 parameters, with three emitted Newton iterations.
The single batch uses 191 physical forwards for 9,741 sequence tokens. Full
DIV/MOD and composition with the VM remain unfinished; see
`AUTONOMOUS_DIVIDE_05B.md`. The earlier 88-layer result is historical.
2026-11-23: the standalone Newton unit's (q, r) battery is COMPLETE — 260,000/260,000
byte-exact (200,000 uniform + 60,000 log-uniform) plus the 10,201-pair edge set, CUDA fp32
only (`autonomous/divide-05b` 6f549084). It is still not the divide the canonical 0.5B uses.

The autonomous stock-config word-memory checkpoint is documented in
`AUTONOMOUS_QWEN05B_RESUME.md`; its historical limits are preserved there. The later 128-program combined
gate adds 16-bit fetch, byte-coherent memory and arithmetic; finite history
and strict-frame DIV/MOD still prevent a full-ISA claim.

The combined instruction/history gate passes **79/79 programs, 1,020 frames,
35,779 sequence tokens and 18,244 physical forwards**. It includes both formerly
failing 71-frame history cases (3,091 prompt+output tokens each), with finite
history and byte-memory limits still explicit. See `AUTONOMOUS_MEMORY_HISTORY.md`
and `analysis/autonomous_qwen05b/integrated_isa_history.json`.

The later standalone divider passes **61/61 complete 250-token traces and exact
quotient/remainder pairs**, with 250 physical forwards for one batch of 61. It
uses the same stock 24-layer geometry, but its arithmetic extension does not
fit the VM's strict 35-token frame; composition is still open. See
`docs/results/autonomous_divide05b_divmod.json` and `AUTONOMOUS_DIVIDE_05B.md`.

The latest combined gate passes **128/128 programs, 1,495 frames, 52,453
sequence tokens and 23,302 physical forwards**. All emitted fields and final
stops are checked. The exact stock carrier uses 506,297 nonzero parameters,
889 dimensions and at most 3,688 FFN units; peak RSS 3,323.79 MiB. Earlier
79-program and 12-program reports remain historical checkpoints. Evidence:
`analysis/autonomous_qwen05b/integrated_byte_isa_history.json`. The corpus
readiness report still claims zero model passes; 11 DIV/MOD sources are unsupported.
