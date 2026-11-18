# llmvm feature matrix (2026-11-18)

All variants listed are **32-bit** (the release rule). Every number is measured; anything
not measured or not tested says so. Sources are in the notes under the table.

| | **llmvm-fp64** (min-flop, fp64) | **min-flop fp32** | **Qwen2, 0.5B hidden/depth** | **Qwen2 0.5B token pipeline** | **Qwen2 d3200 Doom (retired)** | **Qwen2 d3200 game logic** | **nibble VM** |
|---|---|---|---|---|---|---|---|
| Family | **min-param** (clever VM) | **min-param** (clever VM) | LLM-shaped (Qwen2) | LLM-shaped (Qwen2) | LLM-shaped (Qwen2) | LLM-shaped (Qwen2) | nibble VM |
| HF repo (private) | `llmvm-fp64` | — | `llmvm-qwen2.5-0.5b` (placeholder) | — | retired (no HF repo) | `llmvm-qwen2-doom-gamelogic` (held) | — |
| Architecture | designed cells; **runtime is partly arithmetic shortcuts** (divide = softmax1 sink, bitwise = SiLU units; fetch/add/mul/compare/memory = exact arithmetic, one-hot dispatch) | designed cells; **runtime is arithmetic shortcuts** (no SiLU/softmax on the step path) | stock `Qwen2ForCausalLM` | Qwen2-sized blocks, multi-token | stock `Qwen2ForCausalLM` geometry | stock `Qwen2ForCausalLM` geometry | hand-built transformer |
| Size | 444 unrolled / 217 stored / 21 distinct values [1] | 2,563 unrolled ALU core; 4,891 full 39-op [2] | hidden 896, 24 L, FFN 17,534; 1.18B dense, 457,520 nonzero [3] | per token: d 411, FFN 1,124, ≤24 L [4] | hidden 3,200, 131 L | hidden 3,200, 136 L | 264 blocks, d 1,464 [8] |
| Number format | one float64 per value | float32 half-limbs | float32 | float32 nibbles | float32 | float32 | float32 nibbles |
| Fits stock Qwen2.5-0.5B dims | n/a | n/a | **no** (FFN 3.6× wider) | **yes** | no | no | n/a |
| Whole ISA incl. MUL/DIV/MOD in-model | yes | yes | yes | yes, but **1/b supplied by the host** [4] | yes | yes | yes |
| Divide method | softmax1 log-sink reciprocal + ±1 | 32-round long division | self-built reciprocal table (18 L) [3] | host 1/b + ±1 | see source | see source | see source |
| Program enters via | host loader, or **compiler as system prompt** | host loader | baked into an attention head per program (prompt-based build planned) | tokens | host loader | host loader | host loader |
| Self-hosts (compiler compiles itself on it) | **yes**: 20.93M steps, byte-exact 4 ways [5] | not tested | not tested | not tested | not tested | not tested | not tested |
| Runs itself (a c4 VM emulating the machine on the machine) | not tested | not tested | not tested | not tested | not tested | **yes**: 17.43 µs per emulated step, measured [6] | **yes**, measured [7] |
| Doom | not tested | used as a byte-exact reference when verifying Doom gameplay steps | per-step 15.1 ms measured; no frame timed | not tested | gameplay byte-exact; **fps not measured** | game logic byte-exact; **fps not measured** | **title 57.8 fps, measured end to end** [8] |
| Proofs | exhaustive divide check (all 2³²−1 divisors) + Z3/Lean lemmas + interpretability ground truth | fp32-limb proof doc [9] | byte-exact batteries | byte-exact batteries | carry exhaustive over 65,537 values | carry exhaustive over 65,537 values | byte-exact batteries |
| CPU speed (this machine, 1 thread, measured) [10] | **~800 steps/s** | **~43 steps/s** | not measured | not measured | not measured | not measured | not measured |

## How the min-param runtimes execute (2026-11-18 audit)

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
  blocks). The 0.5B-hidden build is the full ISA at the 0.5B's width and depth; the d3200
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
