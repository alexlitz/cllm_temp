# Compact-arith re-baking on the exact-stock-0.5B full-ISA Doom forward — the last lever tested

**Branch** `doom-05b-compactarith-opus48` (off `fp32-fullisa-monolith-opus48`)
**Date** 2026-09 · exact stock Qwen2.5-0.5B (d896 / 24L / 14q / 2KV / hd64, non-looping, 0 float64)
**Golden `e50521f3` / `174ece66` untouched** (only `c4_min/` monolith + runtime compute-path files; no `unified_compiler` build change). LEAN load, never dense, `PYTHONHASHSEED=0`, RSS ≤ 7.8 GB.

## The hypothesis tested

The full-ISA monolith's compute ops fire a dense **~17,534-live-row FFN GEMM** (L7=17,534
for ADD/SUB, L19=15,794 for MUL/LI). The hypothesis: this is a WIDE-LUT arith baking; re-bake
the arith COMPACTLY (like the min-flop VM's ~hundreds-of-units gadget) into the stock d896/24L
geometry → the per-op FFN gather drops ~35× → the 218 µs ceiling → ~6 µs → realtime title.

## What the 17,534 actually IS (the decisive finding)

**The 17,534 intermediate width is set by the DIVIDE stages, NOT the arith.** Measured off the
assembled model:

| FFN expert | units | note |
|---|---|---|
| **divide stage 0** (recip a·Rq schoolbook LUT) | **17,280** | physical **L2** — DIV/MOD only |
| **divide stage 5** (q_hi·b schoolbook LUT) | **15,360** | physical **L7** — co-located host |
| mul-stage-2 (wide staircase over lin∈[0,7425]) | 15,786 | the wide MUL LUT |
| shift (boxcar LUT over a+256·b) | 5,664 | |
| bitwise (radix-16 LUT ×3 ops) | 2,376 | |
| arith ADD/SUB (staircase over a+b) | 2,174 | |
| mul-stage-1 (3 nibble-product staircases) | 1,435 | |

`intermediate_size = 17,534` = `max(divstage0 17,280 + dispatch, divstage5 15,360 + arith 2,174, …)`.
**L7 is "fully dense" because the ARITH expert (2,174) is CO-LOCATED with divide stage 5 (15,360).**
Stubbing ALL of arith/mul/shift/bitwise to ~50 units drops `intermediate_size` only **17,534 →
17,285 (1.4 %)** — the divide reciprocal LUT (L2 = 17,280) is the floor. **Compacting the arith
cannot make `inter` small; the DIVIDE is the wide baking, and it does not compact (it is the
reciprocal-CAM schoolbook the head-node divide needs to fit d896/24L).**

## What compact re-baking + RELOCATION CAN do (and it is byte-exact)

The real lever is not `inter` (padded by the divide) but the **per-op-gated live-row set**. In the
base build the hot ops co-locate with divide-dense hosts, so op-gating still runs a ~15k-row layer:
ADD→L7(17,534), MUL/LI→L19(15,794). This build (`C4_FULLISA_COMPACT_RELOCATE=1`):

1. **Compact MUL** — replaces the 15,786-unit wide mul-stage-2 staircase with the nibble
   **schoolbook** split (`fp32_compact_experts`): `res_lo=(a0·b0)%16`, `res_hi=(⌊a0·b0/16⌋+a0·b1+a1·b0)%16`,
   the res_hi staircase over the SCRATCH range [0,464] not [0,7425]. **MUL 17,221 → 2,632 units (6.5×)**,
   byte-exact in-model (validated over the full-ISA battery + a random-operand stress).
2. **Relocate** the hot compute experts (arith/shift/bitwise/mul1/mul2) OFF the divide-dense host
   stages onto SMALL divide hosts, forcing only the coldest op (branch-cond BZ/BNZ, 0.6 % of Doom)
   onto the one unavoidable dense host (stage 5). Discovered live-layer sets (byte-exact ablation):
   * **ADD/SUB → [0,1,4,21,22,23]** (L4 = 2,203 rows, was L7 = 17,534)
   * **MUL → [0,1,3,11,21,22,23]** (L3 = 2,981 + L11 = 1,031, was L19 = 15,794)
   * **LI → [0,1,21,22,23]** (no dense layer at all)

**Byte-exact:** the full-ISA `--verify` PASSES (per-op-class + real combined MUL/SUB/BNZ/PRTF
program `[42,33]` + CFM-large + DIV-via-recip, L-inf=0). The op-gating invariant (op-gated == full
sparse) is **130/130 byte-exact** on the relocated build; the 5 FULL-vs-ref misses are the SAME
PRE-EXISTING SHIFT operand-edge cases the base monolith has. D_used 892→894 (2 scratch dims), still
d896 / 24L / 0 float64.

## Measured per-op ms/step + Doom fps (A5000, CUDA-graph, byte-exact vs full sparse)

| op-class | BASE ms/step (wide, L7/L19 dense) | COMPACT+RELOCATE ms/step | speedup |
|---|---|---|---|
| ADD / SUB | 2.10 | **1.16** | **1.8×** |
| MUL | 2.24 | **1.48** | 1.5× |
| LI | 2.16 | **0.87** | 2.5× |
| IMM / PSH / SI (floor) | 0.77 | 0.87 | ~1× |
| **weighted (Doom op-mix)** | **1.19** | **0.99** | **1.2×** |

| frame | steps | BASE fps | COMPACT+RELOCATE fps | gap-to-35 |
|---|---|---|---|---|
| title_folded | 4,796 | 0.176 | **0.211** | **166×** |
| render_reduced | 358,058 | 0.0024 | 0.0028 | 12,399× |
| gameplay_folded | 5,311,477 | 0.00016 | 0.00019 | 183,924× |

## THE VERDICT — Doom realtime is NOT reachable via compact-arith re-baking. SUBSTRATE-BLOCKED.

The compact-arith hypothesis was **partially right about the FFN and decisively wrong about the
wall**:

- ✅ The wide-LUT arith DOES compact + relocate byte-exact: ADD's dominant FFN GEMM dropped
  **17,534 → 2,203 rows**, MUL's **15,794 → ~4,000 rows**, and per-op ms/step fell (ADD 2.10→1.16).
- ❌ But this only moved the **weighted per-step 1.19 → 0.99 ms** and **title fps 0.176 → 0.211**
  (still **166× short of 35 fps**). It did NOT deliver the hoped ~35× → 6 µs.

**Why it doesn't reach realtime — two hard floors compact-arith cannot touch:**

1. **`intermediate_size` stays 17,285** (the DIVIDE reciprocal LUT, L2 = 17,280) — compact arith
   cannot shrink it below the divide. This is irrelevant to op-gated ADD (op-gating skips L2), but
   it means the substrate is inherently a d896×17k FFN geometry.
2. **The irreducible per-step floor is ~0.87 ms** = the **5 layers live for EVERY op**
   (fetch L0/L1 + emit-tail L21/L22/L23). Even after the arith FFN is compacted away, ADD =
   0.87 (floor) + ~0.29 (its 2,203-row arith GEMM) = 1.16 ms. **The floor is ATTENTION-bound,
   not FFN-bound** — MEASURED by zeroing the FFN on the 5 floor layers (eager, S=136):
   full 8.55 ms → FFN-off 7.19 ms, so the **FFN GEMM is only 16 % of the per-step and
   attention + norm + launch is 84 %**. Those 5 layers each carry a full d896 attention over the
   S≈100 register/code/memory frame, which the compact-arith lever does not reduce at all.
   **0.87 ms/step (graph) is 145× over the ~6 µs realtime title threshold.**

**Conclusion (the goal-as-stated is not reachable on the actual stock Qwen-0.5B via this lever).**
Compact-arith re-baking is a real, byte-exact **1.2× per-step win** for Doom's op-mix and correctly
identifies that the 17,534 arith GEMM was over-wide — but the 17,534 was set by the DIVIDE, and the
binding constraint was never the arith FFN width: it is the **d896 fetch+emit attention floor
(~0.87 ms/step)** every op pays. The exact stock-0.5B geometry has a ~0.8–0.9 ms/step attention
floor (~140–145× over realtime) that no arith re-baking removes. Closing the gap needs a DIFFERENT
substrate axis (fewer/narrower layers, a shorter attention sequence, a macro-step-fold that batches
many VM ops per forward, or an integer-CAM emit that bypasses the d896 emit attention) — the same
verdict the op-gating and data-driven-sparsity levers reached, now confirmed with the arith itself
compacted away.

## Files

- `c4_min/fp32_compact_experts.py` — the compact nibble-schoolbook MUL (17,221 → 2,632 units, byte-exact).
- `c4_min/fp32_fullisa_monolith.py` — `build_fullisa_monolith(compact_relocate=…)` / `C4_FULLISA_COMPACT_RELOCATE=1`
  (default OFF → base build byte-identical, D_used 892 / inter 17,534).
- `c4_min/fp32_sparse_monolith.py`, `fp32_opgate_monolith.py`, `_opgate_bench.py`, `_opgate_discover.py`,
  `_opgate_live_index.json` — the byte-exact sparse + op-gated runtime + the relocated live-index (measured here).
