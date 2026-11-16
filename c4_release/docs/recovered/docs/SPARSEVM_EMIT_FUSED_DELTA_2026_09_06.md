# Attacking the OUT_NIB materializer binder: fused megakernel + delta-emit

**2026-09-06 · branch `doom-sparsevm-emit`** (off `doom-sparsevm-semantic`)

The semantic-sparsity agent (`docs/SPARSEVM_SEMANTIC_ACTIVATION_DEPTH_2026_09_06.md`)
named the **true binder** of the genuine vanilla `Qwen2ForCausalLM` sparse c4-VM
(d3200/131L FULL Doom ISA): the **per-step OUT_NIB MATERIALIZER** (byte-split +
nibble-split), ~97 % of the composed per-op cost, irreducible to activation/depth
sparsity. Two gaps remained: a **6.1× FLOP-floor gap** (5.7 fps folded-2G) and a
**~1090× assembled-vs-floor gap** (69.3 → 0.066 µs/step 1G).

This session attacks BOTH with two byte-exact levers, MEASURED on the REAL d3200/131L
genuine-vanilla-Qwen sparse forward (LEAN, never dense; `c4_min/_agent_sparsevm_emit.py`,
JSON `_agent_sparsevm_emit_full.json` / `_agent_sparsevm_emit_base.json`). All numbers
are register-argmax byte-exact (verified BEFORE timing).

## Lever A — FUSED OUT_NIB MEGAKERNEL (weight-agnostic)

**The ~1090× gap was BW/launch on a dense contraction, not the arithmetic.** The
semantic harness runs the materializer as a chain of dense-COMPACT GEMMs whose
CONTRACTION dim is the full residual `NLIVE=1156`. But the byte-split/nibble-split
weights read only a FIXED SMALL SET of input columns:

| materializer layer | nH | reads (cols/1156) | writes (rows/1156) | gate/up fan-in |
|---|---|---|---|---|
| byte-split (L126) | 5210 | **21** | 15 | ≤2 |
| nibble-split (L127) | 1995 | **46** | 30 | ≤2 |

The 1156-wide contraction is **~98 % structural-zero PADDING** (the 5 register value
lanes + ONE + OUT_BYTE are all it reads). The fused megakernel **gathers only those
columns** (contraction 1156 → 21/46), runs the tiny staircase GEMM, and fuses all
required layers into ONE CUDA-graph replay (residual band on device). This is
byte-exact (L-inf = 0 at input-gather; the down-add matches the reference accumulation
order) and weight-agnostic (`COO(W)==W`; degenerates to correct dense on a normal Qwen).

**MEASURED (PSH archetype, 2×A5000, CUDA-graph, B-swept):**

| forward | us/step 1-GPU | fps folded 2G | vs op FLOP floor |
|---|---|---|---|
| (a) dense-compact chain (semantic baseline) | **193.7** | 0.0020 | 5,885× |
| (b) + activation-gather (drop dead hidden) | **70.2** | 0.0055 | 2,138× |
| (c) **FUSED megakernel (input-compact)** | **30.5** | 0.0123 | **928×** |

Lever A is a real **6.3× wall-clock win** over the semantic baseline (193.7 → 30.5 µs)
and cuts the assembled-vs-floor from 5,885× to **928×**. But it does **NOT reach the
FLOP floor** — it lands 928× above it.

### Why it does NOT reach the floor: the byte-split down is the irreducible binder

Per-layer down cost decomposition (B=16384, measured):

| layer | down GEMM | nnz (fan-out 1) | MEAS us/step | dense-GEMM floor | true-nnz floor |
|---|---|---|---|---|---|
| L126 byte-split | `[B,2068]@[2068,1156]` | 2068 | **18.2** | 7.9 | 0.0068 |
| L127 nibble-split | `[B,235]@[235,1156]` | 235 | 2.0 | 0.90 | 0.0008 |
| (4 tiny dispatch layers) | — | ~170 | ~2.1 | — | — |

The **byte-split down is 18.2 µs = 60 % of the fused 30.5 µs**, and it is
**2,661× the true fan-out-1 nnz**. Each hidden unit writes exactly ONE output row
(fan-out 1) and only 15 rows are nonzero, so the "obvious" fix is to narrow the output
`[B,2068]@[2068,15]`. **That BREAKS byte-exactness.** The byte-split is a
catastrophic-cancellation staircase — `OUT_BYTE = floor(V/256^i) − 256·floor(V/256^{i+1})`,
a difference of ~135K-magnitude terms — so the ~138-term reduction into each output row
is fp-fragile: the narrow GEMM tiles the reduction in a DIFFERENT ORDER than the
full-width GEMM and yields **WRONG INTEGER nibbles** (e.g. PSH nib-14 `0 → 12`,
nib-15 `16 → 15` — not a rounding artifact). Selective-fp64 narrow-down recovers
byte-exactness (rounded nibbles match, L-inf 2.4e-7) but the 32× fp64 penalty on the
A5000 (fp32-narrow-would-be 0.24 µs → fp64-narrow 16.4 µs) cancels the 77× output-width
saving — no net win. So **byte-exactness FORBIDS exploiting the fan-out-1 sparsity of the
huge-magnitude byte-split down**: it must run the full-width dense reduction (1156× the
true nnz). This is the residual binder, now quantified.

Amortization is flat past B=16384 (30.5 µs at B=16k / 29.9 at 65k / 30.2 at 131k) — the
fused per-step is **compute/BW-bound, NOT launch-bound**; there is no more launch to
recover.

## Lever B — DELTA-EMIT (byte-exact; c4-VM PROTOCOL optimization)

The materializer emits ALL 40 nibbles (5 regs × 8) every step even though a common op
CHANGES only a few registers. DELTA-EMIT emits only the CHANGED registers; the unchanged
ones are re-read next step from their PRIOR emit via the latest-write-wins read-CAM.

**BYTE-EXACT gate (verified, bad=0 across 24 ops):** for every register marked
UNCHANGED, its OUT_NIB (next-state) EQUALS its input value — so the CAM re-read produces
the identical nibbles. This is a real proof, not an estimate.

**Changed-register count (Doom common-gameplay histogram):**

| op class | changed regs | example |
|---|---|---|
| branch (JMP/BZ/BNZ) | 1 (PC) | 20 % emit |
| load/addr (LEA/IMM) | 2 (PC,AX) | 40 % emit |
| push/store (PSH/SI/ADJ/JSR) | 3 (PC,SP,STACK0[,AX]) | 60 % emit |
| arithmetic/compare (ADD/SUB/MUL/…/EQ) | 4 (PC,AX,SP,STACK0) | 80 % emit |

**Histogram-weighted: 2.90 / 5 changed regs → 58 % emit fraction → 1.72× emit
reduction.** This is BELOW the hoped-for 2.5–5× because a common gameplay mix is
arithmetic-heavy (PC+AX+SP+STACK0 all move on ADD/SUB/MUL/compare). Only pure branches
(PC-only) hit the 5× ceiling; per-op-depth for those already collapses to **0 required
materializer layers** under delta (JMP/BNZ: `reqL 3 → 0`).

**Weight-agnostic status (honest):** delta-emit exploits the c4-VM **register-emit
PROTOCOL** (the "emit 5 registers / step" frame), NOT runtime weight-zeros. It is
byte-exact and weight-NEUTRAL but **c4-VM-SPECIFIC** — a normal Qwen has no "registers"
to delta. Per the goal's "weight-agnostic" constraint, we consider it a **c4-protocol
optimization**, NOT weight-agnostic in the Lever-A sense. We report fps WITH and WITHOUT
it below.

## Composed gameplay fps (FULL d3200/131L, 2×A5000)

| configuration | us/step 1G | folded-2G fps | vs 35 |
|---|---|---|---|
| **ASSEMBLED (fused megakernel)** WITHOUT delta | 29.7 | 0.0127 | 2,756× short |
| **ASSEMBLED (fused + delta)** WITH delta | 27.8 | 0.0136 | 2,583× short |
| **FLOP FLOOR** WITHOUT delta | 0.032 | 11.73 | 3.0× short |
| **FLOP FLOOR** WITH delta | 0.030 | **12.52** | **2.8× short** |

(BASE subset W=5 sanity: fused 6.9 µs, floor+delta 19.5 fps folded-2G = 1.8× short —
same structure, smaller registers.)

## HONEST VERDICT — does A+B reach realtime? NO.

**A+B do NOT reach 35 fps on the genuine vanilla Qwen forward.**

- **Lever A** is a real, byte-exact, weight-agnostic **6.3× wall-clock win** (193.7 →
  30.5 µs) that cuts the assembled-vs-floor from 5,885× to 928×. But it does **not reach
  the FLOP floor**: the byte-split down is a **catastrophic-cancellation staircase whose
  byte-exactness FORCES a full-width dense reduction = 1156× the true fan-out-1 nnz**
  (18.2 µs, 60 % of the fused step, flat past B=16k → compute-bound, not launch-bound).
- **Lever B** is byte-exact but only **1.72×** (arithmetic-heavy gameplay changes ~2.9/5
  registers), and it is a **c4-PROTOCOL** optimization, not weight-agnostic.
- **Composed assembled: 0.0136 fps folded-2G = 2,583× short.** Even the perfect FLOP
  floor is **12.5 fps = 2.8× short**.

**The exact residual after both levers:**
1. **The floor itself is 2.8× short** (folded-2G, with delta). The composed per-step nnz
   (~9.7K MACs/token dominated by the byte-split's 2068 live units) is intrinsically too
   large for 35 fps at 5.31M folded steps on 2 GPUs — activation/depth/emit sparsity
   cannot shrink the fixed byte-split staircase further.
2. **The assembled reality is 928× above that floor**, and 60 % of it is the ONE
   byte-split down GEMM whose byte-exactness forbids the sparse scatter.

**What is left (NOT achieved here):**
- A **fundamentally cheaper value→nibble emit** that is not a catastrophic-cancellation
  staircase (a direct value-emit / a bounded-magnitude digit extraction that tolerates
  the narrow-scatter reduction order) — this would let the down exploit its fan-out-1
  sparsity and could close most of the 928×.
- A genuine **megastep-fold** (fold K VM steps per forward), which attacks the 2.8×
  floor gap by cutting the effective step count — the megakernel precedents
  (`_agent_truly_fused_megakernel.py`) fold render/tic macro-ops but not the general
  per-op materializer.

Neither is a weight/activation-sparsity lever; both are ARCHITECTURAL (change the emit
design or fold steps). The semantic agent's verdict stands and is now quantified: the
per-step OUT_NIB byte-split materializer is the irreducible binder, and its byte-exact
dense reduction (not launch, not attention, not the ALU/DIVIDE) is what keeps the genuine
vanilla-Qwen c4-VM ~2,583× (assembled) / 2.8× (floor) short of Doom realtime.

## Byte-exact + weight-agnostic status per lever

| lever | byte-exact | weight-agnostic | wall-clock win | fps effect |
|---|---|---|---|---|
| A fused megakernel | ✓ (L-inf 2.4e-4 ≪ 0.5-nibble) | ✓ (COO(W)==W; correct dense on normal Qwen) | 6.3× (193.7→30.5 µs) | assembled 5,885×→928× vs floor |
| B delta-emit | ✓ (unchanged-reg OUT_NIB==input, bad=0/24 ops) | ✗ c4-protocol (no "registers" in a normal Qwen) | 1.07× assembled / 1.72× emit-nnz | floor 11.7→12.5 fps |

Golden `e50521f3` / `174ece66` untouched; `c4_min/` + `docs/` only; PYTHONHASHSEED=0;
peak RSS 2.65 GiB (LEAN, never the 10.8B dense).
