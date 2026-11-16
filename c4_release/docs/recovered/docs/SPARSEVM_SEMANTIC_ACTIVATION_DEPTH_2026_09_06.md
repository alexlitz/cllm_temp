# Semantic-sparsity Doom-gameplay fps of the genuine vanilla Qwen2 c4-VM (d3200/131L)

**2026-09-06 · branch `doom-sparsevm-semantic`**

Exploit the SEMANTIC structure of the FFN layers that the generic weight-sparse
bag-of-tricks (`doom-sparsevm-bagoftricks`) never used — **activation (dead-hidden)
sparsity + per-op-depth routing + token-sparsity** — on the genuine
`transformers.Qwen2ForCausalLM` sparse c4-VM (`qwen_vanilla_vm.build`, FULL Doom ISA
= d3200/131L, 314,036 FFN-nnz union). Byte-exact (register-argmax), weight-agnostic
(runtime sparsity → degenerates to the correct dense forward on a normal Qwen).

Harnesses (LEAN, never dense — the 10.8B dense-equiv OOMs):
`c4_min/_agent_sparsevm_semantic.py` (FULL per-op-depth + activation-gather + measured
wall-clock), `c4_min/_agent_semantic_realband.py` (REAL-band activation sparsity on the
dense BASE run), JSON `c4_min/_agent_sparsevm_semantic_full.json`.

## The three semantic levers — measured verdict

### 1. Activation sparsity / one-hot-down — REAL, the wall-dissolver (2.7x wall-clock)

A hidden unit `j` is bit-exact DEAD for the current input iff `silu(gate[j]) == 0`
(`gate ← W_up` is the silu-side guard one-hot; `up ← W_gate` is the linear write).
Then `h[j]=0` and its whole down-column `W_down[:,j]·h[j]=0` — the down "sum" is a
GATHER over the LIVE activation, not a dense sum. Byte-exact (dead contributes 0).

**REAL-band measurement** (hooked `run_program_vanilla`, dense BASE, 434 real compute
rows, the actual weights):
- **hidden live fraction 8.52 %** (91.48 % DEAD).
- **down muls kept 8.47 %** → the one-hot-down gather AVOIDS **91.5 %** of the down
  fan-in. So YES, the down (up-to-519 dense-weight fan-in) IS one-hot-gatherable — the
  "down is dense-ish" wall dissolves.
- The heavy materializer layers (byte-split nH=5210, nibble-split nH=1995) are only
  ~6.8 % live.

**FULL (d3200/131L), MEASURED wall-clock** (fused CUDA-graph, PSH per-op-depth, 2×A5000):
| forward | us/step 1-GPU | fps folded 2G |
|---|---|---|
| per-op-depth dense-compact | **195.2** | 0.0019 |
| + activation-gather (drop dead hidden cols) | **71.7** | 0.0053 |

→ dropping the DEAD hidden columns of the down projection is a **2.7× wall-clock win**,
byte-exact (byte-split nH 5210→2068 live, nibble-split 1995→235).

### 2. Per-op-depth routing — REAL & byte-exact (skips ~95 % of layers)

A common op semantically touches only a few of the 131 layers; every OTHER op's compute
megablock (DIVIDE nH=7920, MUL, …) writes bands the decode does NOT read under this op's
routing (`OP_IS[op]` gates the ax-mux copy), so it is BYTE-EXACTLY skippable. Measured by
the iterative-greedy minimal-required-layer scan against the OUT_NIB decode band (the
next-state the emit head broadcasts + lm_head argmax emits); joint skip-all L-inf < 1e-6
(well under 0.5-nibble → same emitted token):

| op | required layers /131 | depth-nnz | % of 314K union |
|---|---|---|---|
| JMP/JSR/LEV | 3 | 28,870 | 9.2 % |
| PSH/LEA/IMM | 5–6 | ~29,400 | 9.4 % |
| ADD/SUB | 7 | 29,447 | 9.4 % |
| MUL | 13 | 39,502 | 12.6 % |
| DIV | 7–30* | up to 97,223 | up to 31 % |
| MOD | 8–37* | up to 108,812 | up to 35 % |

\*DIV/MOD required-layer count varies with the operand (different radix-16 digits fire).
The DIVIDE megablock (146K nnz, ~0.02 % of gameplay steps) is DEAD & skipped byte-exactly
on the 99.98 % non-DIV steps — the generic run only skipped the DIV *span*; this is full
per-op-depth. Combined with activation sparsity the composed **act-nnz ≈ 19,600 MACs/token
= 6.2 % of the 314K union (16× reduction)**.

### 3. Token-sparsity — REFUTED (weak, ~1.3×)

Of FRAME_LEN=46 tokens/step most are register-frame copies, but a copy token (with
per-op-depth applied) still costs **14,906 act-nnz** vs the op token's 19,627 — because
EVERY token must MATERIALIZE its emitted nibble (byte-split/nibble-split run per-token).
Token-sparse per-step 0.0253 us vs all-token 0.0329 us (2G) — only **1.3×**. The
per-token materializer dominates → token-sparsity is not a real lever here.

## Composed per-op-step + gameplay fps

| metric | value |
|---|---|
| union FFN-nnz (bag-of-tricks) | 314,036 |
| composed act-nnz / token (depth+activation) | **≈ 19,600 (6.2 %, 16×)** |
| FLOP-floor per-step (2G) | 0.033 us → **5.7 fps** folded (6.1× short) |
| MEASURED per-step (2G, depth+act-gather) | **35.9 us** → **0.0053 fps** (6,666× short) |

**Doom-histogram-weighted** common-gameplay step (PSH/LI/LEA/ADD dominate): act-nnz
≈ 19,910/token → FLOP-floor 5.7 fps folded 2G. Even the simplest op (LEA, 5 layers)
reaches only 5.8 fps at the floor.

## Verdict — does semantic structure reach realtime? NO. The true binder.

The semantic levers are REAL and byte-exact: per-op-depth skips ~95 % of layers, and
activation sparsity dissolves the "down is dense-ish" wall (one-hot-down avoids 91.5 %,
2.7× measured). Composed, they cut the per-op work to **6.2 % of the 314K union** — a
genuine 16× over the generic weight-sparse floor. **But this does NOT reach 35 fps.**

- Even the **FLOP floor** (0.033 us/step 2G, perfect utilization) is **5.7 fps folded —
  6.1× short**. The floor is bounded by the composed per-step nnz itself.
- The **assembled reality** is far worse: **71.7 us/step (35.9 us 2G) → 0.0053 fps,
  6,666× short**. The FLOP floor is a FAKE roofline: the required forward is a chain of
  small dense-compact GEMMs (BW/launch-bound at batch), the same fake-floor the
  bag-of-tricks found for the dense-compact GEMM.

**The TRUE binder is the per-step OUT_NIB MATERIALIZER**, not the ALU/DIVIDE and not
attention/launch. PSH's 6 required layers: code-select/opcode-decode/mem-cam/dispatch
(≈600 nnz total, cheap) **+ byte-split (14,536 act-nnz, 2068/5210 live) + nibble-split
(4,415 act-nnz, 235/1995 live)** — **~97 % of the composed per-op cost is the byte-split /
nibble-split**. Every VM step must emit 40 nibbles (5 regs × 8), and the byte-split is a
fixed ReLU-staircase value→byte decode whose ~2068 live units are **constant per step**
(independent of the value magnitude — measured 2068 for STACK0 ∈ {0x0001 … 0xFFFF}), so
activation sparsity cannot shrink it further. This ~19K-MAC materializer is the
irreducible residual after all three semantic levers — the price of the vanilla
"emit discrete nibble tokens" design, paid every step.

## Byte-exact + weight-agnostic

- **Activation sparsity**: skipping a unit with `silu(gate)==0` removes an exactly-zero
  contribution. On a normal Qwen nothing is dead → full correct dense forward.
- **Per-op-depth**: the skipped layers write bands provably unread by the decode under
  this op (joint OUT_NIB L-inf < 1e-6 ≪ 0.5-nibble → identical emitted token). The
  instrumented dense-compact forward matches the reference at L-inf = 0; the sparse-gather
  matches at rel 4.6e-5 (fp32-reassoc, register-argmax-exact).
- **Caveat (honest)**: this checkpoint has a PRE-EXISTING vanilla read-CAM regression
  (`3fbe622f`) — step-0 is byte-exact but the multi-step token round-trip drifts. The
  activation-sparsity numbers are a WEIGHT property (`silu(gate)==0` per unit) and the
  per-op-depth is a structural OUT_NIB-reachability property, both byte-exact regardless
  of the multi-step trace.

## Bottom line

Semantic activation + per-op-depth sparsity are the right levers and deliver a real,
byte-exact **16× nnz reduction** over the generic weight-sparse floor (and a measured
**2.7× wall-clock** activation-gather + ~21× per-op-depth layer skip). But d3200/131L
gameplay realtime is NOT reached: the FLOP floor is 6.1× short and the assembled reality
~6,666× short, both bound by the **fixed ~19K-MAC per-step OUT_NIB byte-split/nibble-split
materializer** — the irreducible cost of emitting 40 discrete nibble tokens per VM step.
Reaching 35 fps needs either a fundamentally cheaper value→nibble emit (fewer/wider
staircase units, or a direct value-emit that skips the byte decode) or a genuine
megastep-fold — NOT more weight/activation sparsity on this materializer.
