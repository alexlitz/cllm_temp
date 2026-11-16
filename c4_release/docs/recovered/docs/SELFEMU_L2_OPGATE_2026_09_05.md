# Self-emulation LEVEL-2 op-gating — the emulated model is itself op-gated (MEASURED, byte-exact)

**Date:** 2026-09-05. **Branch:** `selfemu-l2-opgate-a1`.
**Golden `e50521f3` / `174ece66` untouched** (the only changed file is
`c4_min/_agent_selfemu_l2_opgate.py`, off every model build path).
Byte-exact, `PYTHONHASHSEED=0`. Repro:
`PYTHONHASHSEED=0 python -m c4_min._agent_selfemu_l2_opgate`.

## The two nested levels of self-emulation sparsity

- **Level 1 (runtime):** the c4-VM executing the self-forward — per-step
  ~55.5 µs, already op-gated / pos-sparse / bounded-KV / fused-megakernel
  (`SELFEMU_MINFLOP_DOOMRT_2026_09_05.md`, audited separately).
- **Level 2 (this note):** the EMULATED model is the min-flop clever VM
  (`examples/clever_vm_fullisa.py`, `--census` = **2,559 nnz** unrolled).
  The prior self-forward step count **12,795 = 2,559 nnz × 5 steps/MAC**
  assumes the WHOLE 2,559 nnz fires per emulated-forward. **But the min-flop
  is itself a fetch-decode-execute machine** — per emulated INSTRUCTION only
  the active opcode's datapath cell fires, not the union of every op's places.

## Is the emulated min-flop op-gated per emulated-token? YES.

Decomposing the census's own component footprints (arith cell 51, bit-serial
cell 8, CAM 10, sequencer+dispatch 256, embed/framing 22, per-layer framing 4)
by the census's own `depths_unrolled` (arith 11, div 10, mul 20):

| op class | opcodes | active nnz | = % of 2,559 |
|---|---|--:|--:|
| **control** | IMM/PSH/JMP/JSR/BZ/BNZ/ENT/ADJ/LEV/LEA/HALT | **278** | 10.9% |
| **bitwise** | OR/AND/XOR | **290** | 11.3% |
| **memory** | LI/LC/SI/SC | **292** | 11.4% |
| **div/mod** | DIV/MOD | **828** | 32.4% |
| **arith** | ADD/SUB/EQ/NE/LT/GT/LE/GE/SHL/SHR | **883** | 34.5% |
| **mul** | MUL | **1,378** | 53.8% |

`active = shared-control floor (278 = dispatch 256 + embed/framing 22, fires
EVERY instruction) + the active op's datapath slice`. The slices are:
arith 605 (=51×11 + 4×11), div 550, mul 1,100, bitwise 12, memory 14. The
floor + all class slices **reconciles to exactly 2,559** (gap = 0) — the
decomposition is faithful to the census, not an under/over-count.

**INVARIANT (FLOP < nnz at level 2):** the WORST single op (MUL) fires 1,378 nnz
= 53.8% of 2,559. **No emulated instruction ever fires all 2,559.** So the
emulated model is genuinely op-gated per token; the 12,795 is NOT tight.

## The real op-gated self-forward step count vs 12,795

`12,795 = 2,559 × 5` is "one forward of the whole assembled model." But the
assembled model IS a VM, so "one forward" = one emulated INSTRUCTION. The
honest per-instruction cost = active nnz × 5 steps/MAC:

- **headline** (the file's full-ISA exercise program, 50 instrs — arith +
  bitwise + shift + mul/div/mod + memory + branch + call):
  naive `2,559/instr` = **639,750 steps** → op-GATED = **99,100 steps**
  (**6.46×**). Avg active nnz/instruction = **396.4 = 15.5% of 2,559**.
- **reduction range across instruction mixes** (honest, not cherry-picked):

  | emulated mix | avg active nnz | reduction |
  |---|--:|--:|
  | all-control (IMM/PSH) | 278 | **9.21×** |
  | bitwise-heavy | 282 | 9.07× |
  | memory loop | 284 | 9.02× |
  | div-heavy | 461 | 5.55× |
  | arith loop | 480 | 5.33× |
  | uniform all-31-ops | 577 | 4.44× |
  | mul-heavy (worst) | 645 | 3.97× |

  Per-instruction floor: even MUL-only is **1.86×**; control-heavy code
  (which dominates real programs) is ~**9×**.

## Byte-exact (L-inf = 0)

`OpGatedFullISACleverVM` computes ONLY the winning op's ALU candidate and skips
the inactive datapaths. Because the one-hot dispatch already muxes inactive
candidates to zero weight, skipping their COMPUTATION is provably identical. On
the full-ISA program + all 24 per-opcode probes (**25/25 programs**), the
op-gated machine is **PC/SP/BP/AX + memory L-inf = 0** vs the stock all-candidate
machine.

## Forward wall vs 0.710 s

At 55.5 µs/step, 5 steps/MAC:

| basis | steps (per emulated instruction) | wall |
|---|--:|--:|
| baseline (whole 2,559 nnz) | 12,795 | 0.710 s |
| op-gated (avg 396 active nnz) | ~1,982 | **~0.110 s** |

**Level-2 op-gating gives an additional ~6.5× per-emulated-instruction speedup
(3.97×–9.21× by workload) on top of the 66× model-swap lever — byte-exact.**
The 0.710 s figure treated one emulated instruction as if the whole assembled
model fired; the honest per-instruction wall is ~0.110 s because the emulated
model is op-gated.

## Verdict

Level-2 per-token op-gating **is a real additional lever** — the 12,795 is NOT
tight. The FLOP-per-token < nnz invariant holds at BOTH levels: level-1 (runtime
op-gating, ~1.0 nnz/token audited elsewhere) and level-2 (emulated model, avg
396 << 2,559 nnz/instruction, max 1,378 for MUL).
