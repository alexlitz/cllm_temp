# llmvm feature matrix — canonical models (ledger audit 2026-11-21 UTC)

All variants listed are **32-bit** (the release rule). Measured results, derived
estimates and untested entries are labeled separately. Sources are in the notes
under the table.

Release rules for the canonical four (decided 2026-11-19): each model must run the
**full c4 ISA**, **self-host** (compile C via its own system-prompt compiler, on the
machine), **self-emulate** (run an interpreter of itself), use the **35-byte-token step
frame**, and **fit inside named standard LLM hosts** (novel configs allowed — the fit
row lists them specifically). Cells not yet at a rule say so. *\[draft — AI-written,
pending review\]*

| | **llmvm-qwen2.5-0.5b** (canonical) | **llmvm-fp64** | **llmvm-fp32** | **llmvm-qwen2-doom-gamelogic** |
|---|---|---|---|---|
| Family | LLM-shaped (stock Qwen2) | min-param | min-param | LLM-shaped (stock Qwen2) |
| Word size | 32-bit | 32-bit | 32-bit | **fails the 32-bit rule as built** (2026-11-23 full-forward gate: register values above 0xFF are not carried — IMM loads the immediate 77/78 for values ≤0xFF and 0/65 above; memory addresses and values are 8-bit; code addresses 12-bit) |
| Shape | Stock Qwen2.5-0.5B: hidden 896, 24 L, 14q/2kv, head 64, FFN 4,864, vocabulary 151,936, tied embeddings | 444 unrolled / 217 stored / 21 distinct values | 2,418 unrolled / 332 stored / 26 distinct (31-op core); 2,498 unrolled with the 39-op I/O head | hidden 3,200; **147 L / NLIVE=1145 as built today on minflop-canonical** (the 136 L / NLIVE=1181 figures are the September build) |
| Parameters: total (dense) | **494,032,768** in the autonomous carrier | 182,784 as a vanilla d64 decoder unrolled to its 6-layer deepest chain (42,240 weight-tied) | 956,992 as a vanilla d64/32L decoder | 11,234,380,672 |
| **Parameters: non-zero** (separate from dense totals above) | **881,546** in the END-park release build (state-dict hash `5bccf8bb…`); 455,808 of these are three normalisation-anchor columns written on every embedding row, so ~425.7K excluding them (the earlier 423,018 was a previous checkpoint) | **217 stored / 444 unrolled** | **332 stored / 2,418 unrolled** (39-op build: 412 / 2,498) | **296,309** FFN (shipped COO; attention/embedding nnz not in that file) |
| Number format | float32 | one float64 per value | float32 half-limbs | float32 |
| Runs in vanilla `transformers` code with the REAL Qwen2.5-0.5B config | **yes, for the measured 128-program subset**; config and tied weights asserted by the token validator. Full-ISA conformance remains unfinished | **2026-11-23: the runnable vanilla carrier is the 0.5B engine itself with a retargeted token base** (real Qwen2.5-0.5B shape; 359,733,120 dense / 281,982 non-zero at vocab 2,048). 88-corpus **86/88** on all three gates — 32-bit reference, lockstep with the shipped fp64 machine, lockstep with the shipped fp32 machine (3,938/4,070 steps); the two failures are `loop_sum_0/1` at step 377, the long-context wall of the engine version it vendored (pre END-park). Not a d64 min-param-shaped model. `VANILLA_MINPARAM_QWEN2.md` | same single carrier (float32, byte tokens); passes lockstep against the shipped fp32 machine 86/88. A separate half-limb-datapath build was not made | stock Qwen2 class, own geometry |
| Step format | **35 byte tokens per VM step**, one stock forward per emitted token | one machine step per instruction | same | 46-token nibble frame |
| Program enters via | Program and seed as prompt tokens; thereafter only the model's own emitted tokens | host loader, or **compiler as system prompt** | host loader | emitted-token loop |
| Whole ISA incl. in-model DIV/MOD | **not yet** in the autonomous carrier; byte-coherent memory, arithmetic/shifts, control flow and comparison/bitwise/LEA subset tested. Separate stock 24-layer DIV/MOD prototype passes 61/61 exact 250-token traces and quotient/remainder pairs; strict 35-token VM composition pending | yes (softmax1 log-sink divide) | yes (long division) | **no** — the genuine driver (`run_program_vanilla`, real attention/RMSNorm/lm_head) scores AX+SP+BP right on 11/19 of its synthetic battery and 37/76 real Doom operand states; ADD, LEA, SI, ADJ, ENT, JSR 0/5 each; MUL/DIV compute correctly but the next step damages the result. See `D3200_GLOGIC_FPS_2026_11_21.md` |
| How the step executes | Literal causal autoregressive loop with `input_ids` and KV cache; reference runs only after generation | designed cells; runtime partly exact-arithmetic shortcuts (divide + bitwise run neural units) | runtime is exact-arithmetic shortcuts | Qwen2 forward with overlays; host keeps store log, 8-bit addresses |
| Self-hosts | not yet; pending complete autonomous ISA and corpus gates | **yes**: 20.93M steps, byte-exact 4 ways | **yes** (2026-11-19): on-machine cc 19,815 steps / 463 s CPU, bytecode identical to host compiler, compiled program runs correct (gate `tests/test_selfhost.py`) **2026-11-23 recheck:** on larger programs too (if/else: 45,219 machine steps; loop: 76,657) the machine's bytecode equals the host compiler's word for word once both are read as 32-bit values; the earlier 'different codegen' note was a signed-vs-unsigned comparison error. The machine's output also carries 4 zero data bytes the host omits | same blocker as the 0.5B: today's d3200 driver is overlay-based; retest on the autonomous substrate |
| **Emulation A — own-forward** (a program ON the machine computes the NETWORK's own step function; the user's priority definition) | not built (needs complete ISA; port plan queued) | **5/5 default programs passed:** straightline, branch, cmpmix, array and callchain; 315 PC/SP/BP/AX rows and 107 ordered writes exact, emulator halt required. 5,546,666 emulator steps / 9,917 s summed rounded gate wall time; opt-in loopsum skipped. See `OWNFORWARD_SELFEMU.md` | **5/5 gates byte-exact on the limb machine** (loopsum opt-in-skipped): straightline 21/21+9/9 · branch 21/21+8/8 · cmpmix 35/35+11/11 · array 199/199+63/63 (4,857,002 steps, 36 h) · callchain 39/39+16/16 (283,518 steps); ~24,300 machine-steps per emulated step (array) ≈ 0.0018 emulated-steps/s at native 43 st/s | **Microbenchmark only, step unverified:** 57,367 host c4-steps/s (17.43 µs/host step, September megakernel) × 1,982 host steps per emulated instruction = 28.9 emulated instructions/s. The underlying step fails the 2026-11-23 real-operand oracle gate (61/143), so this is a cost estimate, not a demonstrated emulation |
| **Emulation B — ISA depth 2** (machine runs a C interpreter of its own compiled bytecode) | n/a (build in flight) | **yes**: 137 emulated instr in 29,341 machine steps — **3.7–3.8 emulated/s** vs base 793–810/s, **slowdown ~214×**; ALU battery same class **Update 2026-11-23:** with the rewritten 27-opcode emulator the depth-2 sum program takes 14,716 machine steps (was 29,341); the fp32 package still carries the old emulator | **yes:** loop plus five ALU programs, expected exits and halts; loop uses 29,341 outer steps. Recovered log has no timing, so no throughput inferred (`fp32_selfemu_alu_recovered.json`) | n/a (different artifact) |
| **Emulation C — ISA depth 3** (interpreter interpreting the interpreter) | n/a | **yes (2026-11-23):** the emulator interpreting the emulator interpreting the sum program returns exit 15 on the fp64 machine in 1,437,850 machine steps (same count as the reference engine, ~55 min). Needed a rewrite of the emulator as a complete compiler-ABI interpreter (27 opcodes, one address-keyed memory, loads the data segment); the old 21-opcode version silently skipped ADJ/BNZ/LC/LEV/NOP/SC. Depth-3 on the five ALU programs: reference engine only | not attempted | n/a |
| **Emulation D — host-embed** (VM as a sub-network inside another LLM) | — | placement mechanisms executed on ProtGPT3-MSA/APT3 (depth-zero exact, MoE→dense 3.1e-6, padded head 4.1e-5), but no runnable carrier fits them; in-host execution done only in Qwen2.5-0.5B (14/14, host outputs destroyed) | static fit only; queued | none fits |
| **SGD-stable** (byte-exact weights as a stable training attractor) | **measured, not stable** (A5, `docs/A5_CANONICAL_05B_BASIN.md`): the canonical endpark weights were not built from the bounded-LUT primitives, and their static basin is about **ten non-zero weights moved by one float32 ulp** (34/34 in 5 of 5 seeds; ~85 weights: 4 of 5 seeds; ~890: mean 28.6/34; all 881,546: 0/34). 0/34 at every σ of the 1e-5…1e-2 grid under both noise models. First to break: tied embedding/LM head, `gate_proj`, `down_proj`, and decoder layer 23; `q_proj`, `k_proj` and the final norm tolerate one ulp everywhere. One recovery run (hinge loss, gradient on the non-zero support) diverged, 33/34 → 0/34. Exactness also depends on float summation order (same weights via a COO matmul: 37 of 6,089 positions wrong). CPU only (GPUs full); basin measured on the CSR execution and confirmed on the dense stock forward | **FULL 31-OP ISA + COMPOSED MACHINE** (`sgd/full-isa-attractor`, `docs/SGD_FULLISA_ATTRACTOR.md`, E2 update 2026-11-23): read-out 100% byte-exact at every T, GD-preserved; with **private key lanes** the full-ISA static basin returns to the 6-op subset's 3e-4 (shared lanes 2e-4) and recovery from σ=1e-3 and 3e-3 is 100%. **Composed stepping machine** (PC/AX/SP/BP + CAM memory, every next-state byte through the bounded LUT; plumbing lanes fixed): autoregressive byte-exact on the **full corpus 1096/1096**, 50/50 stratified gate, 42/42 supplementary (all 31 ops); static basin 5e-4 private / 1e-4 shared; private recovers 50/50 from σ=1e-3 in every trial at lr ≤1e-4 (recovered weights 1096/1096), not from 3e-3. **Negative:** with weight decay on, exactness is lost past ≈16k steps (decay reaches the LUT snap boundary; AdamW lr 1e-3 → 0/50, SGD diverges); wd=0 holds. Plus the #914 graft into stock Qwen2.5-0.5B-Instruct (320/320 byte-exact, RL-stable with an architectural decouple) | same construction family, not yet applied | not tested |
| **Doom** | not tested | **1,000,000 translated steps**, PC/AX/SP/BP identical each step; 2,363.2 s / 423 steps/s. Legacy runner reports stdout lengths of 98 B each, but does not compare contents or halt-state equality. No frame or full-memory result from that run. **2026-11-23, with a DRIVER-SIDE byte-coherent memory shim and ABI translation (neither is a designed cell): the whole title run, segment-parallel** — 47 processes, each started from a reference checkpoint, boundary state digests linked, together covering all **97,552,051 translated steps (67,768,103 doom) to HALT**; PC/AX/SP/BP/halt every step + full memory/stdout; final stdout sha == native oracle's, title framebuffer line `2e883404`; 282–442 steps/s per process, 66.8 CPU-hours. Not one continuous execution (longest continuous shimmed run from step 0: 3,584,000 steps). Unshimmed, the machine first goes wrong at doom step 22,052,517 (a byte→word load), not in the WAD parse (`DOOM_ON_MINPARAM_SHIPPED.md` §B6) | **100,000 translated steps (63,358 source + 36,642 inserted)**, PC/AX/SP/BP/halt/stdout exact; 3,497.580 s / **28.591 verified steps/s**, 686.875 MiB peak RSS, **32 configured Torch threads**. Empty stdout, no I/O opcode in this prefix; no frame or full-memory result (`fp32_doom_100000.json`, commit `9490844b`) **2026-11-23, with the driver-side byte shim:** small-C gate passes; a Doom window across the first byte→word load (from a checkpoint at doom step 22,050,000, 14,665 translated steps) matches the reference at every step; without the shim fp32 diverges at doom step 22,052,517 | **cannot have run Doom game logic byte-exact.** Full forward on real Doom operand states: 37/76 (13/14 when every value fits a byte, 24/62 otherwise); FFN-only band 61/143; code window 4,096 instructions vs Doom's 553,730; fetch PC supplied by the driver. The September 136-layer build was not re-run (shares the 8-bit decode and memory addressing; its behaviour above 0xFF is unmeasured). See `D3200_GLOGIC_FPS_2026_11_21.md` |
| Proofs | 128/128 full-token program regressions, 1,495 frames; not full ISA or unbounded-memory certification | exhaustive divide check + Z3/Lean lemmas | fp32-limb proof doc | carry exhaustive over 65,537 values |
| **Depth** (layers; effective depth for looped builds) | **24** (the stock 0.5B depth; byte pipeline exactly fits — the carry rides emitted tokens, not layer depth) | **6** vanilla (deepest chain; looped = 1 shared block × 6 = effective 6) | **32** vanilla (the long-division depth) | **147** as built today (136 = September build) |
| Max full-ISA throughput (measured, machine held fixed) | **1.05 steps/s (36.7 tok/s)** measured on GPU 1 for sum15 through the genuine AR loop — early pre-optimization build, 24/25-program battery | **793–810 steps/s** (CPU, 1 thread, B=1) | **43.1–44.5 steps/s** (CPU, 1 thread, B=1). Separately, a related min-param compact cell (dense 10-layer — the machine that actually ran the 30K Doom trace byte-exact): **0.101–0.123 µs/step** on random operands | **17.43 µs per host c4-step** is an FFN-megakernel timing on the September build; per the 2026-11-23 spot-gate that step is NOT oracle-verified on real operands — treat as a kernel microbenchmark, not a verified-step rate |
| Step frame (release rule: 35 byte tokens) | **35 byte tokens**, measured in the autonomous loop | n/a today — runtime has no token frame; the vanilla Qwen2 build will adopt 35B | n/a today — same | 46-token nibble frame today → to move to 35B |
| Fits inside (specific standard models, novel configs allowed) | The autonomous subset uses the **exact Qwen2.5-0.5B config**; full-ISA composition is still required | **No runnable carrier fits ProtGPT3-MSA or APT3-275M** (2026-11-23): the carrier needs 894 residual dims, 24 layers, 4,102 FFN units, 14 heads; ProtGPT3-MSA is short on every axis and APT3 on hidden/FFN/heads. Those were static fits of the d64 census shapes. Executed instead: the carrier written into the real Qwen2.5-0.5B checkpoint runs 14/14 short corpus programs byte-exact through the host's forward; the host's own outputs are destroyed (every layer overwritten) | same finding as fp64 (one shared carrier) | none in the top-10k zoo (11.23B dense, 136 L deep) — would need a ≥136-layer host |
| **Corpus (full 1,096)** | **FULL 1,096-corpus: 1,070/1,096 programs (97.6%) through generate() — but only 51,056 / 80,524 steps (63.4%) exact before first divergence, because the 26 failures are the longest programs; quote both.** A pass means every emitted frame token (PC, AX, SP, BP, STK, MEM marker/address/value, END) matched the reference trace, i.e. full machine state at every step — 655,634 forwards / 22,209 s (6.2 h) GPU, all 1,096 runnable; EVERY one of the 26 non-passes fails at steps 357-360 (~12.5k positions) = the single multi-mechanism positional wall (park decay fixed at probe level, phase drift compensated to ~10.4k, cmp-emission open) — zero scattered/logic failures; the residual closes via the rope-lane audit or the re-anchor protocol (quantified payoff: 26 programs, one mechanism class). 88-sample: 86/88 on the same build. **2026-11-23: the END-anchored-park build closes the wall — 88/88 byte-exact** (63,764 forwards / 130,218 checked tokens, 450/451/750 pass; divmod CUDA gate 34/34 on this build); root = every dead-query park scores cos(θ₂₁·position) against the single BOS key and crosses ZERO at 13,603 tokens, fixed by also parking on the per-frame END key (≤35 tokens back; no new channels, no frame change). 1,096 rerun on this build in flight, with per-step state verdicts | **1096/1096** exit + stdout (175 s CPU, package log) **and per-step state trace: 84,908/84,908 steps exact on (pc,AX,SP,BP), memory checked at every K=64 checkpoint (48,223 cells, 0 mismatches)** via the tier-2 core and the stock step() (2026-11-23) | **1096/1096** exit + stdout (2,307 s CPU, package log) **and per-step state trace 84,908/84,908 steps exact** (tier-2 core + stock step(), 2026-11-23) | not run |
| Hugging Face (private) | local release directory prepared 2026-11-23 (`hf_release/llmvm-qwen2.5-0.5b`, 1.5 MB sparse weights + deterministic build, CPU smoke 5/5); NOT uploaded | uploaded (self-contained package) | packaged + verified 88/88 on `release/llmvm-fp32`, not yet uploaded | placeholder (held) |
| **Doom frame throughput** *\[draft — AI-written, pending review\]* | none — no frame completed; title blocked on the build | None as a rate — one title frame was completed segment-parallel (47 processes, 66.8 CPU-hours summed, driver-side shim); that is a correctness result, not a throughput | None — the 100K-transition run covers an initialization prefix; no frame completed | **No gameplay-frame number exists.** The 2.85 / 4.1 fps figures are component assemblies of an FFN-stack timing whose step is not oracle-verified (2026-11-23). One integrated frame-sized run was recorded (draft + host band build + FFN verify + emit, contended GPU 1): **1,995 real Doom steps in 577–998 ms; 3,668 steps in 1,457–1,800 ms**; host band build is 70–96% of it; op-gather guard falls back on ~7.5% of steps; oracle agreement inside the runs 955/1,995 and 1,463/3,668. Not a gameplay frame: no gameplay trace, no Doom code in the model, no attention/RMSNorm/lm_head, step not oracle-exact |
| **Self-host speed** *\[draft — AI-written, pending review\]* | blocked on the build | full chain **20.93M steps**, 4-way byte-exact; one-liner on-machine cc **19,815 steps / 45.4 s** measured | one-liner on-machine cc **19,815 steps / 463 s** measured (43 steps/s class); scales linearly with source size |
| **Step anatomy** *\[draft — AI-written, pending review\]* | **35 tokens per VM step**, one forward per token; **KV cache measured 24.54 KB/token = 0.859 MB per step** (683 positions at halt — cache is small; horizon concerns are RoPE reach, not memory); complete output including final HALT checked by `validate_autonomous_qwen05b.py` | no token stream (runtime); the vanilla Qwen2 build will carry 35 tokens/step | same | 46 tokens per VM step today → 35 owed |
| **Acceleration: incremental decode** *\[draft — AI-written, pending review\]* | KV-cache token-by-token loop (the plain `generate()` inner loop); several programs batched per forward in the validators | n/a (tensor runtime, one machine step per call) | n/a (same) | KV-cache decode exists in the driver; step not verified on real operands |
| **Acceleration: memory reads** *\[draft — AI-written, pending review\]* | none beyond attention itself (memory is content-addressed attention over emitted MEM rows) | runtime evaluates the designed softmax CAM through an exact sorted/dict lookup (an arithmetic shortcut checked equal to the cell) Byte-addressed variant built 2026-11-23 (`BYTECELL_MEMORY.md`): +11 stored weights (217→228), each word read becomes 4 byte reads; runs Doom's byte→word loads with no driver shim; not yet in the shipped package | same, on half-limbs | sparse CAM heads; unverified |
| **Acceleration: lane batching** *\[draft — AI-written, pending review\]* | not measured | lock-step batching does NOT scale on CPU (496 → 81 steps/s at B=256); segment-parallel lanes do (below) | same negative (43 → 20 steps/s at B=256) | spec-decode batch in the megakernel; unverified |
| **Acceleration: draft → verify** *\[draft — AI-written, pending review\]* | teacher-forced verify being built and measured now (agent in flight) | checkpoint spec-decode: 13,777 accepted steps/s CPU; sync-free GPU core (device-resident state and bounded write-log memory, one readback per segment) 224–501K verify | same core: up to 660K verify / 252K end to end | — |
| **Acceleration: CUDA graphs** *\[draft — AI-written, pending review\]* | not attempted | verify step captured and replayed: up to 1.44M accepted steps/s verify-only; end to end 140–346K, bound by the Python draft | captured without changes | September megakernel used graph replay; unverified step |
| **Acceleration: sparse / gathered kernels** *\[draft — AI-written, pending review\]* | weights are ~0.09% non-zero but run through the stock dense forward | n/a (hundreds of weights) | n/a | sparse COO megakernel, op-gather, activation-gather, hierarchical byte split, delta emit, fused attention — all timings only, on a step that fails the real-operand check |
| **Acceleration: model-change folds** *\[draft — AI-written, pending review\]* | none | none | none | render superinstructions exist only on the retired purpose-built Doom lineage and the legacy nibble VM (DRAWPATCH 1,381× step fold; title 57.8 fps) — neither is canonical |
| **Acceleration: long runs** *\[draft — AI-written, pending review\]* | context limited to 32,768 positions; long-run protocol being designed (agent in flight) | Doom verified as digest-linked parallel segments (not one continuous process) | serial only so far | — |
| **Speculation (draft→verify)** *\[draft — AI-written, pending review\]* | planned consumer (stage 2); nothing measured | **end-to-end measured: stock harness 13,777 accepted-steps/s @B=256 CPU (27× over serial); SYNC-FREE TIER on a shared GPU 1 (2026-11-23, 0 divergences throughout): verify-only up to 1.44M accepted-steps/s with CUDA-graph replay (capture now works), end-to-end 140–346K accepted-steps/s (bound by the Python draft); full 1,096 corpus 1096/1096 programs / 84,908 steps per-step exact + memory at every checkpoint; the compact cell measured as a verifier at 57K (slower than this tier)**. Compact-cell verifier: 0.101–0.123 µs/step batched. Measured 2026-11-20 on the SHIPPED fp64 runtime itself (CPU): batching does **not** scale there — 496 steps/s at B=1 falling to 81/s at B=256 (8 threads no better: 200/64) — the fast figure belongs to the compact cell, not this runtime | **tier-2 core measured on the fp32 machine (2026-11-23): verify up to 660K accepted-steps/s, end-to-end up to 252K (graph replay, shared GPU 1), 0 divergences; full 1,096 corpus 1096/1096 per-step exact** | measured on the nibble-VM stack (non-canonical): **10–14× wall, 63.6× fewer forwards**; drafts: Rust **665M steps/s**, WASM **~105M steps/s**; browser checkpoint+segment-verify e2e **18–20 fps** dev CPU, byte-exact L∞=0 (`docs/PERF_LADDER_FINAL.md`, `BROWSER_C4_PLAYGROUND.md`) |

Legacy / not canonical (for reference): the #923 token pipeline (a per-token fit, not a runnable
model), the 8-bit builds, the retired purpose-built Qwen2 Doom model, the nibble VM (measured
Doom title 57.8 fps), the 1096 compiler-DSL model.

## How the min-param runtimes execute (2026-11-18 audit) *\[draft — AI-written, pending review\]*

The min-param machines are *defined* by designed weight cells (attention + softmax1, SiLU/SwiGLU
MLPs, softmax memory) — those are what the census counts and the proofs cover. The runtimes
evaluate the same functions with exact arithmetic shortcuts checked equal to the cells; only the
fp64 divide (softmax1 sink) and bitwise (SiLU) units run as neural units on the step path. The
browser WebGPU "min-flop verify" shader is a GPU interpreter with the fp32 machine's arithmetic, no
weights. A fully vanilla implementation of each (a stock Qwen2 decoder, mostly zeros) is the fix
in progress; the 0.5B-config one is to be canonical.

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
