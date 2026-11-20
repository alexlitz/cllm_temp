# llmvm feature matrix — canonical models (2026-11-20)

All variants listed are **32-bit** (the release rule). Every number is measured; anything
not measured or not tested says so. Sources are in the notes under the table.

Release rules for the canonical four (decided 2026-11-19): each model must run the
**full c4 ISA**, **self-host** (compile C via its own system-prompt compiler, on the
machine), **self-emulate** (run an interpreter of itself), use the **35-byte-token step
frame**, and **fit inside named standard LLM hosts** (novel configs allowed — the fit
row lists them specifically). Cells not yet at a rule say so. *\[draft — AI-written,
pending review\]*

| | **llmvm-qwen2.5-0.5b** (canonical) | **llmvm-fp64** | **llmvm-fp32** | **llmvm-qwen2-doom-gamelogic** |
|---|---|---|---|---|
| Family | LLM-shaped (stock Qwen2) | min-param | min-param | LLM-shaped (stock Qwen2) |
| Word size | 32-bit | 32-bit | 32-bit | 32-bit |
| Shape | Stock Qwen2.5-0.5B: hidden 896, 24 L, 14q/2kv, head 64, FFN 4,864, vocabulary 151,936, tied embeddings | 444 unrolled / 217 stored / 21 distinct values | 2,418 unrolled / 332 stored / 26 distinct (31-op core); 2,498 unrolled with the 39-op I/O head | hidden 3,200, 136 L |
| Parameters: total (dense) | **494,032,768** in the autonomous carrier | 182,784 as a vanilla d64 decoder unrolled to its 6-layer deepest chain (42,240 weight-tied) | 956,992 as a vanilla d64/32L decoder | 11,234,380,672 |
| **Parameters: non-zero** (separate from dense totals above) | **423,018** in the autonomous word-memory checkpoint (`cam32_word_gate.json`) | **217 stored / 444 unrolled** | **332 stored / 2,418 unrolled** (39-op build: 412 / 2,498) | **296,309** FFN (shipped COO; attention/embedding nnz not in that file) |
| Number format | float32 | one float64 per value | float32 half-limbs | float32 |
| Runs in vanilla `transformers` code with the REAL Qwen2.5-0.5B config | **yes, for the measured short-program subset**; config and tied weights asserted by the token validator. Full-ISA conformance remains unfinished | **fp64 BUILT (novel config: vocab 2,048 / hidden 896 / FFN 3,392 / 24L / 14q-2kv / rope 1e6 / tied): 264,771,456 dense / 116,492 nnz (628 distinct)** — stock Qwen2ForCausalLM, forward-guard PASS, 35B frames, program-as-prompt; 9/9 wired programs byte-exact vs the 32-bit ref, **11/11 lockstep vs the shipped fp64 machine**, 14/14 wired-op corpus; ~0.074 steps/s CPU (open: func BP byte-2, loop STK row; MUL/DIV await the divide unit; fp32 variant + host-embed next) | n/a — vanilla build to add | stock Qwen2 class, own geometry |
| Step format | **35 byte tokens per VM step**, one stock forward per emitted token | one machine step per instruction | same | 46-token nibble frame |
| Program enters via | Program and seed as prompt tokens; thereafter only the model's own emitted tokens | host loader, or **compiler as system prompt** | host loader | emitted-token loop |
| Whole ISA incl. in-model DIV/MOD | **not yet** in the autonomous carrier; word-memory/arithmetic/control-flow subset tested. Separate Newton prototype is 88 layers with incomplete reciprocal accuracy | yes (softmax1 log-sink divide) | yes (long division) | yes |
| How the step executes | Literal causal autoregressive loop with `input_ids` and KV cache; reference runs only after generation | designed cells; runtime partly exact-arithmetic shortcuts (divide + bitwise run neural units) | runtime is exact-arithmetic shortcuts | Qwen2 forward with overlays; host keeps store log, 8-bit addresses |
| Self-hosts | not yet; pending complete autonomous ISA and corpus gates | **yes**: 20.93M steps, byte-exact 4 ways | **yes** (2026-11-19): on-machine cc 19,815 steps / 463 s CPU, bytecode identical to host compiler, compiled program runs correct (gate `tests/test_selfhost.py`) | same blocker as the 0.5B: today's d3200 driver is overlay-based; retest on the autonomous substrate |
| **Emulation A — own-forward** (a program ON the machine computes the NETWORK's own step function; the user's priority definition) | not built (needs complete ISA; port plan queued) | **yes, Phase-1 datapath, machine-run byte-exact**: straightline 21/21+9/9 writes, branch 21/21+8/8, cmpmix 35/35+11/11 (traces + ordered write-logs == the real machine, mod-2³²); array/loopsum equal in exact-semantics simulation, machine runs in flight; scope = the designed-cell forms computable in integer math (CodeCAM fetch, softmax1+ALiBi CAM decision, one-hot decode, literal mul-add commit) — SiLU-form bitwise exceeds 32-bit fixed-point resolution at S=4096 BY DESIGN (documented wall); slowdown **5,027–6,547 machine-steps per emulated step (~5,000–6,500×)** ≈ 0.12–0.16 emulated-steps/s | not built (fp32 port plan documented) | **yes, measured**: 28.9 emulated-instr/s (=17.43 µs each); host base 57,367 c4-steps/s; **slowdown 1,982×** (23,454 c4-instr per emulated forward, byte-exact) |
| **Emulation B — ISA depth 2** (machine runs a C interpreter of its own compiled bytecode) | n/a (build in flight) | **yes**: 137 emulated instr in 29,341 machine steps — **3.7–3.8 emulated/s** vs base 793–810/s, **slowdown ~214×**; ALU battery same class | **yes**: same 29,341 steps at 43.4/s — **0.20 emulated/s**, slowdown ~214× | n/a (different artifact) |
| **Emulation C — ISA depth 3** (interpreter interpreting the interpreter) | n/a | attempted 2026-11-20, **failed twice** (template sizing fixed, then a deeper bug) — recorded, not claimed | not attempted | n/a |
| **Emulation D — host-embed** (VM as a sub-network inside another LLM) | — | static fit only (1,80 checkpoints, axis-exact); **execution validation fork queued** | static fit only; queued | none fits |
| **SGD-stable** (byte-exact weights as a stable training attractor) | not the production build | **FULL 31-OP ISA SCALED** (2026-11-20, `sgd/full-isa-attractor` @ e9b499a1, `docs/SGD_FULLISA_ATTRACTOR.md`): 100% byte-exact at every T ∈ {10..60}, PRESERVED under AdamW+SGD at lr 1e-3/1e-4 (grad 0, no NaN); attractor basin 1e-4 = 500× wider than #907 but 3× narrower than the 6-op subset — the narrowing is lane-sharing coupling (decision family resists at σ=1e-3: LE/LT/GT mirrored lanes); plus the #914 graft into stock Qwen2.5-0.5B-Instruct (320/320 byte-exact, RL-stable with an architectural decouple) | same construction family, not yet applied | not tested |
| **Doom** | not tested | **1,000,000 translated steps (~637K real doom steps) byte-exact on the shipped machine** — (pc, AX, SP, BP) identical at every step, stdout equal, 423 steps/s sustained over 2,363 s (contended CPU; 646/s in the clean 500K run), via a gated ABI translation (`docs/DOOM_ON_MINPARAM_SHIPPED.md`); title frame BLOCKED: 114.9M-step init (~57 h at that rate) + the WAD parse needs byte-write→word-read, which the value-per-slot CAM cannot compose (byte-coherent CAM shim designed, not built) | **50,000 translated steps (~31.9K real doom steps)**, audited pc/AX/SP/BP/halt/stdout exact, 0 divergence; 1,737 s wall (~28.8 verified steps/s incl. lockstep replica), 802 MiB RSS (`docs/DOOM_ON_MINPARAM_FP32.md`; result JSON `results/fp32_doom_50000.json`, commit 31d1bd85). Init prefix only; no completed frame or full-memory claim | game logic byte-exact; **fps not measured** |
| Proofs | Full-token short-program regressions; not full ISA or unbounded-memory certification | exhaustive divide check + Z3/Lean lemmas | fp32-limb proof doc | carry exhaustive over 65,537 values |
| **Depth** (layers; effective depth for looped builds) | **24** (the stock 0.5B depth; byte pipeline exactly fits — the carry rides emitted tokens, not layer depth) | **6** vanilla (deepest chain; looped = 1 shared block × 6 = effective 6) | **32** vanilla (the long-division depth) | **136** |
| Max full-ISA throughput (measured, machine held fixed) | **1.05 steps/s (36.7 tok/s)** measured on GPU 1 for sum15 through the genuine AR loop — early pre-optimization build, 24/25-program battery | **793–810 steps/s** (CPU, 1 thread, B=1) | **43.1–44.5 steps/s** (CPU, 1 thread, B=1). Separately, a related min-param compact cell (dense 10-layer — the machine that actually ran the 30K Doom trace byte-exact): **0.101–0.123 µs/step** on random operands | **17.43 µs per emulated step** (self-emulation); per-step microbenchmarks only |
| Step frame (release rule: 35 byte tokens) | **35 byte tokens**, measured in the autonomous loop | n/a today — runtime has no token frame; the vanilla Qwen2 build will adopt 35B | n/a today — same | 46-token nibble frame today → to move to 35B |
| Fits inside (specific standard models, novel configs allowed) | The autonomous subset uses the **exact Qwen2.5-0.5B config**; full-ISA composition is still required | ProtGPT3-MSA (dense-formula 21.0M / actual checkpoint 109.1M — MoE; needs 1,268 dims); Supra2-Medium-Instruct (25.4M); Viveka-34M; baby-llama-58m; TIPO-100M. **Constructions execution-validated 2026-11-20** on ProtGPT3-MSA + APT3 (`docs/ZOO_HOST_EMBED_VALIDATION.md`): depth-zero identity exact (0.0), MoE→dense 3.1e-6, padded 8-dim head + W_q-rescale + norm-width compensation == manual 4.1e-5, RoPE buffer settable. Full VM-in-host corpus run still owed (needs the vanilla weight build) | APT3-275M-Base (275.7M, needs 4,143 dims); YuE-s2-1B-general; Ouro-2.6B | none in the top-10k zoo (11.23B dense, 136 L deep) — would need a ≥136-layer host |
| Hugging Face (private) | placeholder | uploaded (self-contained package) | packaged + verified 88/88 on `release/llmvm-fp32`, not yet uploaded | placeholder (held) |
| **Doom fps (measured end to end)** *\[draft — AI-written, pending review\]* | none — no frame completed; title blocked on the build | none — 500K-step run covers init only; a title frame needs 114.9M steps (~57 h at 646/s) | none | **measured 2026-11-21 on GPU 1** (`docs/D3200_GLOGIC_FPS_2026_11_21.md`): folded-gameplay throughput ≈ **2.9 fps 1-GPU contended** / 4.1 uncontended prior (10.5 at the attention FLOP floor); 2-GPU prior 8.3/23.1; per-step×3,668-emits spec-decode batch, model-change fold path, decode-exact. Legacy/adjacent measured numbers: nibble VM title **57.8 fps**; browser WASM E1M1 draft **23 fps**; browser checkpoint pipeline **18–20 fps** dev CPU (all non-canonical carriers — see `docs/DOOM_REALTIME_ACHIEVED.md`, `BROWSER_C4_PLAYGROUND.md`) |
| **Self-host speed** *\[draft — AI-written, pending review\]* | blocked on the build | full chain **20.93M steps**, 4-way byte-exact; one-liner on-machine cc **19,815 steps / 45.4 s** measured | one-liner on-machine cc **19,815 steps / 463 s** measured (43 steps/s class); scales linearly with source size |
<<<<<<< HEAD
| **Step anatomy** *\[draft — AI-written, pending review\]* | **35 tokens per VM step**, one forward per token; **KV cache measured 24.54 KB/token = 0.859 MB per step** (683 positions at halt — cache is small; horizon concerns are RoPE reach, not memory); complete output including final HALT checked by `validate_autonomous_qwen05b.py` | no token stream (runtime); the vanilla Qwen2 build will carry 35 tokens/step | same | 46 tokens per VM step today → 35 owed |
| **Speculation (draft→verify)** *\[draft — AI-written, pending review\]* | planned consumer (stage 2); nothing measured | **end-to-end measured: 13,777 accepted VM-steps/s @B=256 (27× over the 489–521 serial baseline; 0 divergences over 597K verified steps; the B=2048 run verified 1.79M steps byte-exact), verify-bound, GPU worse as-is (per-step readback sync)**. Compact-cell verifier: 0.101–0.123 µs/step batched. Measured 2026-11-20 on the SHIPPED fp64 runtime itself (CPU): batching does **not** scale there — 496 steps/s at B=1 falling to 81/s at B=256 (8 threads no better: 200/64) — the fast figure belongs to the compact cell, not this runtime | same family verify role; not separately timed | measured on the nibble-VM stack (non-canonical): **10–14× wall, 63.6× fewer forwards**; drafts: Rust **665M steps/s**, WASM **~105M steps/s**; browser checkpoint+segment-verify e2e **18–20 fps** dev CPU, byte-exact L∞=0 (`docs/PERF_LADDER_FINAL.md`, `BROWSER_C4_PLAYGROUND.md`) |
=======
| **Step anatomy** *\[draft — AI-written, pending review\]* | **35 tokens per VM step**, one forward per token; complete output including final HALT checked by `validate_autonomous_qwen05b.py` | no token stream (runtime); the vanilla Qwen2 build will carry 35 tokens/step | same | 46 tokens per VM step today → 35 owed |
| **Speculation (draft→verify), measured end-to-end** *\[draft — AI-written, pending review\]* | planned consumer (stage 2); nothing measured | **yes — 13,777 accepted VM-steps/s at B=256** (checkpoint spec-decode: Python draft + B verify lanes + per-step byte-exact acceptance; 0 divergences over 597K verified steps) vs the 489–521 serial baseline = **~27×**; verify-bound; GPU worse as-is and NOT readback-bound (deferred-readback ruled it out; per-step Python/kernel dispatch dominates — `docs/SPECDECODE_E2E_THROUGHPUT.md`). Context: the compact cell verifies at 0.101–0.123 µs/step batched; lock-step VM batching on this runtime does not scale (496→81/s B=1→256) — lane-parallel segment verify does | same scheme applies (limb-split seeding); not run | nibble-VM stack (non-canonical): **10–14× wall, 63.6× fewer forwards**; drafts: Rust **665M steps/s**, WASM **~105M steps/s**; browser checkpoint+segment-verify e2e **18–20 fps** dev CPU, byte-exact L∞=0 (`docs/PERF_LADDER_FINAL.md`, `BROWSER_C4_PLAYGROUND.md`) |
>>>>>>> 8384d3cf (docs: speculation row — GPU penalty is dispatch-bound (readback ruled out by measurement))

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

## Resumed prototype evidence (2026-11-20)

The reduced-vocabulary vanilla carrier passes eight short programs in each of its
float32 and float64-parameter builds (43 frames / 1,513 forwards per build). It has
264,771,456 dense / 116,492 nonzero parameters and retains the 8-bit address alias.
It does not fill the canonical min-param vanilla-build cells; stock RMSNorm still
uses float32 arithmetic. See `VANILLA_MINPARAM_PROTOTYPE.md`.

The causal Newton prototype now emits 16/16 exact arithmetic traces, but only
11/16 reciprocals meet its accuracy target. It uses 88 layers / 1,448,425,344
parameters. Full DIV/MOD and 24-layer integration remain unfinished; see
`AUTONOMOUS_DIVIDE_05B.md`.

The autonomous stock-config word-memory checkpoint is documented in
`AUTONOMOUS_QWEN05B_RESUME.md`; its finite positional horizon, eight-bit instruction
fetch and missing byte-coherent memory prevent a full-ISA or corpus claim.
