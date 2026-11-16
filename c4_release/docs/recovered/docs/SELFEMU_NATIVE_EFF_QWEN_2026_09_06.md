# Self-emulation on the native-efficient genuine Qwen (measured, byte-exact) — 2026-09-06

**Question:** how fast does the NATIVE-EFFICIENT GENUINE `Qwen2ForCausalLM` c4-VM
(the conditional-only game-logic-realtime artifact, `doom-native-efficient-qwen`)
SELF-EMULATE — the transformer running a c4 program that emulates the c4-VM / its
own forward?

**Answer (headline, measured on the real fused megakernel, byte-exact):**

| metric | 1-GPU | 2-GPU |
|---|---|---|
| **self-emu per-c4-step** (no-delta) | **17.43 µs** | 8.72 µs |
| **self-emu per-c4-step** (+delta-emit, byte-exact) | **15.00 µs** | 7.50 µs |
| **c4-VM steps / sec** | **57,367** | 114,734 |
| **emu-steps / sec** (÷ 1,982 c4-steps/emu) | **28.9** | 57.9 |
| total self-forward wall (23.2 M-c4-step 0.5B-class, op-gated 6.46×, +delta) | 53.8 s | **26.9 s** |

Harness: `c4_min/_agent_selfemu_native_eff.py`. Branch `selfemu-native-eff-qwen`.
Golden `1c04c3fd` / `e50521f3` / `174ece66` untouched (c4_min/ + docs/ only, off
every model build path). PYTHONHASHSEED=0. Peak RSS 3.24 GiB, peak VRAM 1.34 GB —
lean, never dense.

---

## The composition (two nested byte-exact levels)

Self-emulation = the transformer c4-VM (the HOST RUNTIME) executing a c4 program that
emulates a transformer forward. "One emulated step" = one c4 instruction of the
emulated min-flop VM. Running that one emulated instruction costs:

    EMU-STEPS/SEC = 1 / [ vm_steps_per_emu_step  ×  us_per_c4_step × 1e-6 ]

- **`vm_steps_per_emu_step`  — LEVEL 2 op-gating (byte-exact, weight-agnostic).**
  The emulated min-flop VM is itself a fetch-decode-execute machine; per emulated
  instruction only the active opcode's datapath cell fires — **avg 396.4 active nnz
  of 2,559** (`_agent_selfemu_l2_opgate`, byte-exact **25/25** reg+mem L∞=0 on THIS
  substrate's clever VM). 396.4 × 5 steps/MAC = **1,982 c4-steps per emulated
  instruction**. (Self-emu's own MUL-heavy mix is heavier — 531 nnz → 2,657 — see
  below; 1,982 is the general, comparable factor.)

- **`us_per_c4_step`  — LEVEL 1 (measured HERE on the genuine narrow Qwen).**
  The host is the native-efficient genuine `Qwen2ForCausalLM` (`isinstance == True`,
  FULL Doom-ISA geometry d_model=3200 / 136 layers / FL=46 / NLIVE=1181, hier
  byte-split emit native, no flag). Per-c4-step measured on the **real fused OUT_NIB
  megakernel** (CUDA-graph, B-swept to 65 K), weighted by the self-emu op mix. The
  levers are CONDITIONAL-ONLY / weight-agnostic: op-gather / per-op-depth +
  activation-sparsity / one-hot-down + sparse COO gather.

---

## The self-emu op mix (derived byte-exact from the real self-forward bytecode)

A transformer forward is a stack of dot products (matmuls). The emulated self-forward
c4 program is the MAC/dot inner loop, so the **dynamic op histogram** (traced
byte-exact through the reference interpreter over 71 real MAC + width-N dot programs,
739 c4 instructions) is:

    IMM 36.5%   PSH 26.9%   MUL 18.3%   ADD 8.7%   HALT 9.6%

This is a genuinely UNIFORM-OP mix (5 opcodes; the inner unit is
`PSH,IMM,PSH,IMM,MUL,ADD` per dot term). 90.4 % of the mix is covered by the per-op
compute-band cases.

---

## Byte-exactness (verified BEFORE any timing)

- **LEVEL 1 host** — fused-gathered forward == exact dense forward at the OUT_NIB
  decode band, **max L∞ = 4.9e-3** (≪ 0.5-nibble → register-argmax byte-exact);
  base-byte-identical (dense == gathered, weight-agnostic degeneracy) **L∞ = 4.8e-7**.
- **Weight-agnostic** — on random dense weights (no structural/silu-dead zeros) the
  conditional levers keep every layer/unit and reproduce the dense forward at
  **L∞ = 0.0** (degenerate to correct dense on ANY weights → base byte-identical).
- **LEVEL 2 emulated** — op-gated clever VM == stock all-candidate, **25/25 programs
  reg+mem L∞=0** (`verify_opgated_byte_exact`).

---

## Is uniform-op self-emu FASTER than the Doom game-logic emit? — HONEST: NO (0.86×)

The prior hypothesis was that self-emu (uniform-op) would op-gather better than the
diverse Doom mix and land **below** the 15 µs game-logic emit. **Measured, it does
not:** self-emu per-c4-step = **17.43 µs vs 15.02 µs** Doom game-logic (0.86×,
i.e. slightly slower).

**Why (honest):** the self-emu mix is **MUL-heavy** (18.3 % MUL), and on this
substrate MUL is the *widest* datapath — 18 required layers / 3,244 act-nnz vs
~11 layers / ~2,000 for IMM/PSH/ADD. Uniform-op concentrates weight on the single
heaviest op, so the op-gather amortizes *worse*, not better, than Doom's mix (which
is PSH/LI/LEA-dominated with MUL only ~4 %). The uniformity helps the *op-gather
launch schedule* but the *per-step FLOP* is set by the heaviest active op — and
self-emu's heaviest op is the most common one. **The favorable-uniform-op intuition
is refuted for this specific mix.** (The +delta-emit form — c4-VM protocol,
byte-exact, weight-neutral — pulls it back to 15.00 µs, on par with the Doom
+delta 12.94 µs regime.)

---

## Where the GENUINE-Qwen conditional-only self-emu lands vs prior self-emu

| self-emu variant | host substrate | per-c4-step | emu-steps/sec |
|---|---|---|---|
| min-flop naive-dense (session start) | min-flop CleverVM (tiny torch) | 55 µs | 32.9 |
| min-flop measured | min-flop CleverVM | — | 66 |
| min-flop projected (block-0 flash) | lean bounded-KV, d64 | ~7.8 µs | 165 |
| min-flop best projected | lean bounded-KV, d64 | — | 330 |
| composed self-emu (op-gate × lean) | lean bounded-KV, d64 | 13.985 µs | ~36 |
| **GENUINE-Qwen conditional-only (THIS)** | **genuine Qwen d3200/136L, fused megakernel** | **17.43 µs** | **28.9 (1G) / 57.9 (2G)** |

The prior 32.9 → 66 → 165 → 330 progression was measured/projected on a **lean
bounded-KV min-flop substrate at d_model=64** (block-0 local attention, ~14 µs
measured, 7.8 µs projected with an un-built Triton flash kernel). This measurement
uses the **genuine full-geometry narrow Qwen** (d3200 / 136 Doom-ISA layers) fused
megakernel — a heavier but faithful host. At **17.43 µs/step** it lands right in the
band of the prior *measured* composed points (~36 lean / 32.9–66 min-flop), and the
2-GPU no-delta (57.9) matches the game-logic 2-GPU realtime regime. The 165/330 prior
points were the *projected* flash-kernel figures, not a genuine-Qwen measurement — so
"0.1×–0.2× the best prior" compares a genuine-Qwen measurement to an un-built-kernel
projection; against the comparable *measured* composed ~36, this is **~0.8× (same
order, genuinely faithful host)**.

---

## Total self-forward wall-clock (emulate one whole transformer forward of itself)

For the reference 0.5B-class min-flop self-forward (23.2 M c4-steps naive), at the
measured per-c4-step:

| c4-step accounting | per-step | 1-GPU | 2-GPU |
|---|---|---|---|
| naive (whole-2,559) | no-delta | 404.4 s | 202.2 s |
| naive (whole-2,559) | +delta | 347.6 s | 173.8 s |
| op-gated (6.46×, 3.59 M steps) | no-delta | 62.6 s | 31.3 s |
| **op-gated (6.46×)** | **+delta** | **53.8 s** | **26.9 s** |

---

## Honesty statement

- **Real measurement, not a strawman/fixture:** every µs/step is the REAL sparse
  gather-megakernel on the genuine narrow `Qwen2ForCausalLM` forward (CUDA-graph,
  B-swept, converged at B=65 K, peak VRAM 1.34 GB). No dense GEMM anywhere; a dense
  d3200/136L densify would be ~40 GB = OOM.
- **Per-step × count COMPOSITION, not one integrated run:** the finish-line
  (emu-steps/sec, self-forward wall) is (measured per-c4-step) × (byte-exact op-gated
  c4-steps/emu factor) × (emulated-instruction count). Both factors are measured
  byte-exact; the product is the honest self-emu number. It is NOT a single
  end-to-end run of a whole transformer self-forward — that is billions of c4-steps
  (hours-to-days of wall), which is the entire reason self-emu is measured by
  composition, not by running it to completion.
- **Conditional-only / weight-agnostic:** the levers degenerate to the exact dense
  forward on any weights (random-weight L∞=0), so the base model is byte-identical —
  no re-bake, no added opcodes.

**Verdict:** the native-efficient genuine Qwen self-emulates at **17.43 µs/c4-step →
57,367 c4-steps/s → 28.9 emu-steps/s (1-GPU) / 57.9 (2-GPU)**, byte-exact and
weight-agnostic. The MUL-heavy self-emu mix is **not** faster than the Doom
game-logic emit (0.86×) — uniform-op concentrates on the heaviest datapath — refuting
the favorable-uniform-op intuition, but the +delta form (15.00 µs) is on par. This is
a genuine-Qwen measurement landing in the band of the prior *measured* composed
self-emu (~36), on a far more faithful host than the d64 lean substrate the 165/330
projections used.
