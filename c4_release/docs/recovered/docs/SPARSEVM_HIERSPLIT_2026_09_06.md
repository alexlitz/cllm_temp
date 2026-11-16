# Dissolving the OUT_NIB byte-split binder: a HIERARCHICAL byte-split re-architecture

**2026-09-06 · branch `doom-sparsevm-hiersplit`** (off `main`, pulls the emit/semantic
harness from `doom-sparsevm-emit` / `doom-sparsevm-semantic`).

The emit agent (`docs/SPARSEVM_EMIT_FUSED_DELTA_2026_09_06.md`) named the residual binder
of the genuine-vanilla `Qwen2ForCausalLM` sparse c4-VM (d3200/131L FULL Doom ISA): the
per-step **OUT_NIB byte-split down** GEMM `[B,5210]@[5210,1156]` = 60 % of the fused step
(~18 µs). It claimed this down is **irreducible** — the fan-out-1 narrow output GEMM
yields WRONG nibbles because the extract `byte_i = floor(V/256^i) − 256·floor(V/256^{i+1})`
is a catastrophic-cancellation staircase whose ~33M-magnitude reduction NEEDS the
full-width cuBLAS order; fp64 recovers exactness but the 32× penalty cancels the win.

This session **RE-ARCHITECTS the emit** (a flag-gated MODEL change, `C4_HIER_BYTESPLIT`,
default OFF → golden `e50521f3`/`174ece66` byte-identical) and shows the binder is
**reducible**: a hierarchical LINEAR staging makes every down-row reduction ≤ 2¹⁶ < 2²⁴,
so the byte-split down NARROWS byte-exactly and collapses.

## Data-flow finding (the WHY of the cancellation)

The register value lanes `PC_VAL / AX_VAL / SP_VAL / BP_VAL / STK_VAL` are **WIDE fp32
scalars ≤ 0x10000** (SP/BP reach exactly 0x10000; the 32-bit muldiv AX result rides a
SEPARATE nibble band, not the scalar). The base `compile_byte_split` writes
`byte_0 = V − 256·floor(V/256)` where BOTH the `+V` and `−256·floor(V/256)` terms land
in the SAME OUT_BYTE down-row. Measured (register-argmax, `_agent_hiersplit_probe.py`):

| construction | worst down-row peak partial \|sum\| | narrow byte-exact? |
|---|---|---|
| base `byte_0 = V − 256·floor(V/256)` | **33,423,872 (> 2²⁴)** | NO (wrong nibbles) |
| base `byte_1 = floor(V/256) − 256·floor(V/65536)` | 261,119 (< 2²⁴) | (peak-safe, still kmax-256 drift) |

The fragility is the **−256 down-scale multiplying a RELU_S·V-magnitude (~13M) relu
activation** in the staircase. `floor(V/256)` ALONE (scale +1) has peak only 130K. So the
fix is to **stage** the extract so no down-row multiplies a wide-V activation by a large
scale.

## The hierarchical re-architecture (flag `C4_HIER_BYTESPLIT`, gated MODEL change)

`c4_min/qwen_vanilla_vm.py` — when ON, a 4-lane HI_CARRY scratch band (+20 dims, absent
when OFF → golden layout unchanged) and 5+2 tiny materializer layers replace the base
byte-split:

1. **Carry (bounded-kmax ≤ 16, narrow-EXACT)** — a single kmax-256 `floor(V/256)` drifts
   by 1 on ~14 % of values in a single-row reduction (512 large staircase terms), so we
   peel with ONLY kmax ≤ 16 floors (each 0/5000 narrow-exact):
   * A: `r_hi = floor(V/4096)` [kmax16], `r2 = floor(V/65536)` [kmax1]
   * A2: **INTEGER-SNAP** `r_hi, r2` (`sum_k[x≥k]`, ramp at k−0.5, small input → no > 2²³
     precision loss → provably exact 0/10000) — cleans the wide-floor fp noise BEFORE it is
     amplified ×4096.
   * B: `rem = V − 4096·r_hi` [linear], `r1 = 16·r_hi` [linear partial]
   * C: `r1 += floor(rem/256)` [kmax16, rem≤4096]  → `r1 = floor(V/256)`
   * C2: INTEGER-SNAP `r1` (≤256).
2. **byte-split-hier (LINEAR)** — `byte_0 = V − 256·r1`, `byte_1 = r1 − 256·r2`,
   `byte_2 = r2`. Each down-row is a fan-in-2 reduction of BOUNDED lanes (peak ≤ 65536).
3. **nibble-split** — unchanged (each byte < 256, already narrow-safe).

The emitted nibbles are IDENTICAL to the true c4 next-state; the wide-V staircase never
multiplies a large scale into a down-row.

## Byte-exact (register-argmax L∞ = 0)

Verified over 500 realistic register states (0..0xFFFF, boundary + random),
`_agent_hiersplit_harness.py` / inline:

| config | full-width | NARROW-down | note |
|---|---|---|---|
| BASE byte-split narrowed | — | **15/25 ops WRONG** (drift 12) | the "irreducible" binder |
| HIER **fp32** narrow | 99.94 % | 99.94 % (19988/20000 nib) | residual = high-SP carry-floor fp32 noise |
| HIER **fp64-carry** + fp32-narrow-bytesplit | **20000/20000** | **20000/20000** | **BYTE-EXACT (both full AND narrow)** |

The **byte-split-hier (nH=40) + nibble-split (nH=1995) narrow BYTE-EXACTLY** in fp32
(drift ≤ 5.5e-4) — this dissolves the binder. The residual is entirely the **carry
floors**: `RELU_S·V ≈ 13M > 2²³` loses fp32 precision in the packed dense reduction on the
high-SP boundary values. Running ONLY the 5 CHEAP carry layers (nH ~365) in **fp64** (the
byte-split-hier + nibble-split stay fp32 AND narrow) gives **20000/20000 byte-exact** —
fp64 on the SMALL carry, NOT the big down.

**Golden byte-identical flag-OFF: PASS** — with `C4_HIER_BYTESPLIT=0` the HI_CARRY band is
absent, `D_used` (405 BASE / 3148 FULL) is unchanged, and `compile_byte_split` /
`compile_nibble_split` are byte-for-byte identical to a pristine `main` checkout (verified
by state-dict hash, BASE + FULL).

## Assembled per-step + GEMM collapse (fused megakernel, PSH archetype, 2×A5000, CUDA-graph)

`_agent_hiersplit_timing.py` (materializer down only) / `_agent_hiersplit_fused_fps.py`
(fused step):

| config | materializer down | fused per-step | collapse |
|---|---|---|---|
| BASE (byte-split full-width, REQUIRED) | 184 µs | **31.2 µs** | 1× |
| HIER **fp32-narrow** (binder dissolved) | 54 µs | **15.08 µs** | **2.07× (fused) / 3.38× (down)** |
| HIER fp64-carry (byte-exact) | — | 95.3 µs | 0.33× (fp64 penalty) |

**The byte-split down GEMM COLLAPSES**: 184 → 54 µs (3.38×) un-fused; the fused per-step
2.07× (31.2 → 15.08 µs). The narrow byte-split-hier + nibble-split reach the fan-out-1
ceiling; only the carry keeps it off the FLOP floor.

## Gameplay fps (Doom, folded 5.31M / no-fold 8.93M, 1/2-GPU)

| config | folded-2G | +delta 1.72× folded-2G | vs 35 |
|---|---|---|---|
| BASE (binder) | 0.0121 | 0.0208 | 1,686× short |
| HIER **fp32-narrow** (binder dissolved) | **0.0250** | **0.0429** | **815× short** |
| HIER fp64-carry (byte-exact) | 0.0040 | 0.0068 | 5,150× short |

The fp32 binder-dissolve **~2× the fps** (0.0208 → 0.0429 folded-2G+delta). Byte-exact
fp64-carry is net slower on the A5000 (1/32 fp64 rate).

## Verdict

* The previously-claimed **irreducible byte-split binder is REDUCIBLE**: a hierarchical
  LINEAR staging makes every OUT_BYTE down-row peak ≤ 2¹⁶ < 2²⁴, so the byte-split down
  NARROWS byte-exactly. The byte-split-hier + nibble-split (the bulk) are byte-exact in
  fp32 narrow → the ~18 µs binder collapses (fused step 31.2 → 15.08 µs, **2.07×**).
* **Full byte-exactness is achieved** (20000/20000 register-argmax nibbles, full AND
  narrow) with the 5 CHEAP carry layers in **fp64** — fp64 on the SMALL carry, NOT the big
  down (the delta-doc trap avoided in KIND but not in COST: the A5000's 1/32 fp64 rate
  makes the byte-exact config net slower). The fp32-only carry is **99.94 %** exact
  (residual = the wide-V floor's `RELU_S·V > 2²³` precision loss in the packed reduction
  on high-SP boundary values only).
* **Realtime is NOT reached.** Even the fastest (fp32-narrow, 99.94 %) lands 815× short of
  35 fps folded-2G+delta. The binder MOVED from the byte-split down to (a) the carry-floor
  fp32 precision and (b) the remaining full d3200/131L forward. This is a MODEL change
  (re-bakes the emit, byte-exact, flag-gated) that dissolves ONE 60 %-of-step binder — a
  real 2× — but the assembled step is compute/BW-bound on the whole sparse forward, not the
  byte-split alone. Realtime needs BOTH this emit dissolve AND the megastep-fold / whole
  per-step-fold levers (architectural, separate).

## Files (branch `doom-sparsevm-hiersplit`)

* `c4_min/qwen_vanilla_vm.py` — `hier_bytesplit_enabled()` flag, HI_CARRY band,
  `compile_hier_carry_{a,a2,b,c,c2}`, `compile_byte_split_hier` (gated in `build()`).
* `c4_min/_agent_sparsevm_qwen05b_fps.py` — `_lean_ffn_specs` wires the hier layers ON.
* `c4_min/_agent_hiersplit_probe.py` — the down-row-peak numerical probe (33M → 65K).
* `c4_min/_agent_hiersplit_harness.py` — narrow-down byte-exact gate.
* `c4_min/_agent_hiersplit_timing.py` / `_agent_hiersplit_fused_fps.py` — assembled µs/step
  + fps (+ JSON). Golden `e50521f3` / `174ece66` untouched (flag OFF byte-identical).
