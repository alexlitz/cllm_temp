# VANILLA_MINPARAM_QWEN2 — the min-param machine as a stock Qwen2ForCausalLM

Status 2026-11-20 (measured only; branch `vanilla/minparam-qwen2`, worktree
`.claude/worktrees/vanilla-minparam`). This fills the feature-matrix
"vanilla build to add" cells for llmvm-fp64 (fp32 pending).

## What it is

`c4_min/vanilla_minparam.py` — a stock `Qwen2ForCausalLM`, weights ~all zeros,
executing the c4 machine CAUSALLY from token input only: program as prompt
tokens, one fixed 35-byte-token step frame (5 regs × marker+4 bytes, MEM
marker+4+4, STEP_END), state round-tripping through emitted tokens, greedy
decode via the literal `model(input_ids=tok, past_key_values=cache)` + argmax
loop. Derived from the autonomous 0.5B engine (`autonomous/qwen05b-base-wip`
@4ef70481) with the machinery intact.

## Config (novel, allowed by the release rules)

`Qwen2Config(vocab_size=2048, hidden_size=896, intermediate_size=3392,
num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2,
head_dim=64, rope_theta=1e6, rms_norm_eps=1e-6, tie_word_embeddings=True)`.
Hidden/depth/heads match the 0.5B geometry because the carriage machinery
needs 872 of 896 residual dims and all 24 layers; vocab and FFN are shrunk
(FFN 3,392 = measured max-units/layer 3,364 + margin).

Census (measured from the built model): **264,771,456 dense params /
116,492 non-zero (0.044%) / 628 distinct values**.

## Gates (all measured this session; `c4_min/gate_vanilla_minparam.py`)

1. **Forward guard PASS** — a spy on `Qwen2Model.forward` asserts the AR loop
   never passes `inputs_embeds` and never a non-trivial `attention_mask`.
2. **Byte-exact vs the 32-bit reference**: imm 4/4, imm_halt 2/2, psh_add 5/5,
   add32 5/5 (full-width carry), sub32 5/5 (two's complement), jmp 3/3,
   bz_taken 3/3, bz_not 4/4, si_li 7/7. Corpus: **14/14** of the wired-op
   shortest corpus programs (10 more skipped: DIV/MUL/MOD not wired — the
   divide unit composes later; skip is explicit, not a failure).
3. **Lockstep vs the SHIPPED fp64 runtime machine** (Fp64WholeFullISAVM,
   per-step PC/AX/SP/BP): **11/11** of the above incl. loop 10/10 (stack-top
   exposed by gate 2 only; the machine's STK is not a register).

Open (first divergences): `func` — JSR/ENT/LEV chain: **SP route FIXED this
session** (see below), remaining defect = BP byte-2 emits +1 (a B/CIN leak on
the BP rows; map in the commit messages). `loop` — STK row only (9/10 vs ref).

## Root causes fixed this session

- **The TB→IMM1→IMM2P increment chain was same-layer dead**: every unit read
  a band the same layer's FFN writes (found by probing: OPB=ENT and TB₀=1
  fire, IMM1 stays 0). Replaced by `IMM2Q = 4·imm + 3` — a pure wiring from
  the IMMB embedding band (X=IMM2|3; complement-alone gives −(4imm+4)); the
  old chain's bands (TB/IMM1, 64 dims) were removed.
- **ENT's explicit carry-in unit made SP′ exactly +1** (observed 65529 vs
  65528); removed — with X=4imm+3 the complement already carries the −4.

## Speed (measured)

CPU (this dev machine, fp32, one thread-pool): **~0.074 VM steps/s** (52
steps in 702 s over the 11-program battery incl. builds), 35 tokens per step,
one forward per token. Not yet GPU-timed.

## What this fills / what remains

Fills: vanilla-impl row (fp64), step-frame row (35B, live), the
program-as-prompt and causal/token-only columns for the min-param family.
Remains: JSR/ENT/LEV BP byte (one B/CIN leak), loop STK row, MUL/DIV/MOD
(awaiting the divide unit), fp32 variant, host-embedding into the named zoo
hosts (coordinate with `docs/ZOO_HOST_EMBED_VALIDATION.md` recipes), GPU
timing.
