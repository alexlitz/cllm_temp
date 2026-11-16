# Self-emulation fused-MAC: 5 steps/MAC → 1, op-gated 1,980 → 396 (5×)

2026-09-05 · branch `selfemu-fusedmac-op4b` · golden `e50521f3` / `174ece66`
untouched (CPU-only selfhost tool + the default-OFF `C4_MEM_OPERAND` gadget; no
build-path / weight change).

## The lever

The min-flop self-forward is MAC-heavy. Currently each multiply-accumulate
`acc = acc + a*b` is computed as **MUL + ADD** — the op-gated min-flop charges
**5 VM-steps/MAC** (two operand pushes + MUL + ADD + accumulator move; operands
frame-resident, no reload). Over the op-gated **396 active nnz** per emulated
step that is `396 × 5 = 1,980` VM-steps/emulated-step (the task's ~1,982
headline), and at the measured **15.32 µs/VM-step** = ~33 emulated-steps/sec.

The **byte-exact fused-MAC** already exists in the repo:
`c4_min/nibble_mem_operand.py` — the `C4_MEM_OPERAND` `MAC [a],[b]` opcode. Its
forward folds the **two operand CAM reads + the nibble-schoolbook MUL + the
32-bit carry-chain accumulate** into ONE `model.forward` (the two reads run in
the instruction's early blocks and feed the late-block multiply-accumulate).
That is **1 step/MAC**, byte-exact vs `ref_interpret_mac` and numpy.

## What was done

`c4_min/selfhost/measure_fused_mac_selfemu.py` (new, CPU-only) grounds the whole
chain and wires the fused MAC into the self-forward's sparse-matmul dot:

1. **op-gated MAC op-count** (structural, per element):
   full-load MUL+ADD = 8/MAC, **op-gated MUL+ADD = 5/MAC** (the min-flop's 5),
   **fused MAC = 1/MAC** (one model.forward), constant at every dot length.

2. **byte-exact at 32-bit min-flop precision** — the min-flop MUL is a
   nibble-limb schoolbook masked to `0xFFFFFFFF` (`_mul_halves` in
   `clever_minflop_fp32_runtime.py`), so a MAC is
   `acc = (acc + (a*b & 0xFFFFFFFF)) & 0xFFFFFFFF`. The fused MAC computes
   **exactly** that. Verified 500/500 random dots with 16.16-style operands
   (products up to 2³²⁺; 2,268 MACs had a product **≥ 2²⁴**, the fp32-exact
   ceiling — the INTEGER nibble datapath clears it): **L-inf = 0**.

3. **wire into the self-forward MATMUL** — a sparse-matmul output element is a
   COO dot over the row's nnz nonzeros, `y = Σ_j vals[j]·x[idx[j]]`; over
   pre-gathered `(val, x_at_idx)` pairs this IS a length-nnz MAC stream. The
   fused form is one `MAC [val],[x]` per nonzero → **nnz** model.forwards for a
   dot, vs `5·nnz` (op-gated) / `76·nnz` (full-C4 draft VM). Verified 200/200
   byte-exact vs numpy at 32-bit.

4. **re-count** the op-gated VM-steps/emulated-step.

## Result

| quantity | before (MUL+ADD) | after (fused MAC) |
|---|---|---|
| steps/MAC | **5** | **1** |
| op-gated VM-steps/emulated-step (396 nnz) | **1,980** | **396** |
| emulated-steps/sec @ 15.32 µs/step | **33** | **165** |

**5.0× fewer VM-steps/emulated-step**, byte-exact (L-inf = 0, fused == MUL+ADD
including products > 2²⁴). ~33 → ~165 emulated-steps/sec — inside the task's
150–325 target band.

## Real byte-exact steps/MAC floor + honesty

- **The floor is 1 step/MAC, byte-exact** — no fp-precision extra cost. The
  fused MAC is INTEGER (nibble-limb), not fp32, so unlike the native-fp32 FMACC
  (`native_fp32_vm.dot_kernel_tight_reg`, 4/MAC but only *value*-exact ~1e-5,
  and losing low bits past the 2²⁴ silu ceiling) the integer fused MAC stays
  **byte-exact at 32-bit including the >2²⁴ range**. So 1/MAC, not a 4/MAC fp
  floor.
- **No discrete-token round-trip surcharge**: the accumulator is carried in AX
  across MACs in the frame (the two operands are CAM-read by address from the
  frame, never re-emitted as tokens between MACs), so a length-N dot is N fused
  steps, not N + round-trip.
- **On-device**: the 1-step byte-exactness is already proven through the real
  `model.forward` at 8-bit by the existing `c4_min.measure_fused_mac_vs_bytecode`
  (8 steps/MAC bytecode → 1 fused, byte-exact vs the same `ref_interpret_mac`
  oracle == numpy). The 32-bit *range* exactness is the reference above — the
  datapath is the SAME width (`MUL_RES` 8 nibbles = 32-bit, `MAC_SUM_RES` 8
  nibbles = 32-bit), so the 8-bit model run validates the WIRING and the
  reference validates the RANGE.
- **OOM caveat (measured 2026-09-05)**: `build_mem_operand_model` is a FRESH
  FULL bake (not the sparse-resident streaming load) and **densifies to ~50 GB
  RSS** — the `--with-model` hook is memory-guarded (skips unless
  `C4_FUSEDMAC_ALLOW_DENSE_MODEL=1`). Do NOT run it under a memory-constrained
  fleet.

Run: `PYTHONHASHSEED=0 python -m c4_min.selfhost.measure_fused_mac_selfemu`
