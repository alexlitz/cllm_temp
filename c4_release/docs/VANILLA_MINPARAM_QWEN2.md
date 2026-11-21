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

Open (first divergences): `func` now **4/4 in machine lockstep** (PC/AX/SP/BP
exact through JSR→ENT→LEV→HALT; 10/10 total) and byte-exact vs ref on every
field except the STK value row (ref stk=65536, build emits 1). `loop` — STK
row only (9/10 vs ref, 10/10 vs machine — NOTE the machine has no STK
register, so machine-lockstep never compared it). **Adjudicated 2026-11-21**
per the ISA rule (stack downward; STK = mem[sp] post-step): an independent
hand-trace agrees with the REF at every step incl. the diverging step 9
(stk=0; the build emitted 6 — the value the SI just stored at address 0).
**Precise cause found: the mem-CAM matches only 8 address bits** (n_mem=8
match lanes; the engine's flagged 8-bit width map). The query 65536 and the
store at 0 alias on the matched bits, the wrong row exact-matches, and the
recency term correctly picks the latest such row. This is the documented
widening item (n_mem 8→16), owned by the widening pass — the parent build's
16-bit attempt and its revert signatures are in ITS doc; not re-attempted
here. func's STK gap (old-BP on
STK rows) is separately designed (dedicated prev-BP copy head).

## Root causes fixed this session

- **The TB→IMM1→IMM2P increment chain was same-layer dead**: every unit read
  a band the same layer's FFN writes (found by probing: OPB=ENT and TB₀=1
  fire, IMM1 stays 0). Replaced by `IMM2Q = 4·imm + 3` — a pure wiring from
  the IMMB embedding band (X=IMM2|3; complement-alone gives −(4imm+4)); the
  old chain's bands (TB/IMM1, 64 dims) were removed.
- **ENT's explicit carry-in unit made SP′ exactly +1** (observed 65529 vs
  65528); removed — with X=4imm+3 the complement already carries the −4.
- **BP double-write**: ENT sat in BOTH the BP default list (A=PREVB at L3)
  and the BP-ENT override (A=CPSPB at L4) → A = old-BP + SP' (the observed
  131064). ENT removed from the default list.
- **MADDR high bytes same-layer-dead**: the r≥1 routes read SPPB2 (an
  L5-attention band) at L4. Moved to L5 → MADDR/MVAL byte-exact.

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


## Phase-CAM widening attempt (2026-11-21, WIP preserved)

Ported the VM fork's nibble-pair recipe (32-bit address identity; 8 rope pairs
x one base-16 digit as (cos, sin) at Q-rows (p, p+HALFH); sink at sqrt(7.96)xGm
with the BOS recency baseline; LUT units with 2/3-coefficients on the +-1.5
pattern bands). Preserved at `c4_min/_widen/vanilla_minparam_phasecam_wip.py`
(reverted from live; the tree is back to the 10/10-machine-lockstep state,
re-verified). Measured during the attempt: **store-side key phases decode
EXACTLY** (the PSH store at 65532 read back as 0xfffc from the residual
bands), and **si_li's loads passed 7/7 in machine lockstep** (AX=65 read from
mem[0x30]) — the phase CAM finds exact stores. Remaining defect, precisely
scoped: the QUERY-side LUT units mis-encode (probe: STK-row MQB decodes
0x111111 where 65536 = digit-3-at-nibble-2 expected; zero-digits decode as 1;
junk on non-query rows) — and both heads needed LEV-only gating on the legacy
8-bit head's GATE and REC lanes (it otherwise attends stale stores recency-only
and poisons LMV). Next session: fix the query LUTs (suspect the silu-gain
scaling of the (cos, sin) write coefficients vs the decode), re-gate loop
(its STK case is the adjudicated one), then corpus/fp32/host-embed.


## 2026-11-21 (2): PHASE CAM COMPLETE + corpus blocker named

- **The phase CAM landed clean** (5072409e): 32-bit address identity via 8
  rope pairs x base-16 digit (cos, sin); legacy 8-bit head kept for LEV
  (LEV-gated on GATE and REC). Full battery **10/11 vs ref, 11/11 machine
  lockstep** — loop 10/10 BOTH gates (the adjudicated STK case CLOSED),
  si_li 7/7. Config: hidden 960 (band headroom), FFN 3,392, vocab 2,048.
  Root cause of the first attempt's failure: the original port left the OLD
  raw copy_units filling MQB alongside the LUTs (double-fill) — the rebuild
  replaced every fill.
- **Corpus blocker, precisely named (bd2964e0 state, 0/24)**: compiled
  programs push a WIDE value in the prologue (the argv pointer 98312) and
  the STK row emits only its low nibble (8) — the multi-byte push dies at
  byte 1. My carrier forked the parent engine at 4ef70481, BEFORE the
  parent completed the wraparound-carry machinery (their pieces d/e, sum15
  milestone, 86/88 corpus). **Next session's first task is mechanical:
  port the parent's post-4ef70481 wraparound completion** (their commits
  2b347acc..89696d78) into this carrier, then the corpus gate.
- PB4S (STK-ENT old-BP row) reverted twice with an identical corruption
  signature — L6-head interplay; needs its own probe session. func remains
  4/4 machine-lockstep with only that STK value row open.
