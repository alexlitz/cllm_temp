# WS-B: MUL / bitwise (MUL/AND/OR/XOR/SHL/SHR) at ≤24L per-op — op-gating, MEASURED

**Verdict: the 6 MUL/bitwise ops are already ≤24 layers/step per-op under OP-GATING.
No dedicated result band, no gated-write overlay, no width regression was needed.**
The reported 32L (config M, `C4_NO_DIVIDE`, d1024) is the **cross-op UNION** height,
not any single op's active depth.

## The cheap hypothesis was correct

Config M builds ALL 6 ops in ONE stage-packed model. The c4 ISA is an
**op-routed MoE**: each physical layer hosts stage-k of *every* op-family as an
`OP_IS`-gated expert, and a step only lights its OWN op's expert (the others' silu
gates fire on a different `OP_IS` one-hot; their RES bands are disjoint scratch the
active op never reads). So the 32L is `frame + UNION(all per-op family columns)` —
SHL/SHR's ~12-layer tight-shift column stacks *serially* with MUL's ~8-layer Wallace
column because the two columns are not overlaid in the union. But **no single op
traverses both columns.**

## Per-op op-gated depth (MEASURED, not cited)

Measured two independent ways, in exact agreement:
1. Off the ASSEMBLED config M model (32L/d1024): count the physical layers whose
   family set intersects the op's lit families (`_wsb_perop_depth.py --build`).
2. By REBUILDING the compute plan with only the op's families kept — genuine
   op-gating made physical, others' inert experts removed (`--opgated`, and the
   `C4_WSB_OP_SLICE=<OP>` build flag).

| op  | n_stored (op-gated) | ≤24L | d_model | float64 | non-looping | byte-exact | witness |
|-----|--------------------:|:----:|--------:|--------:|:-----------:|:----------:|---------|
| MUL | **21** | ✓ | 1024 | 0 | ✓ (21==21) | ✓ | autoregressive `used_ie=False` (≤8-bit) + teacher-forced MUL_RES datapath (full 32-bit, 212 cases Linf=0) |
| AND | **15** | ✓ | 1024 | 0 | ✓ (15==15) | ✓ | autoregressive `used_ie=False` |
| OR  | **15** | ✓ | 1024 | 0 | ✓ (15==15) | ✓ | autoregressive `used_ie=False` |
| XOR | **15** | ✓ | 1024 | 0 | ✓ (15==15) | ✓ | autoregressive `used_ie=False` |
| SHL | **21** | ✓ | 1024 | 0 | ✓ (21==21) | ✓ | autoregressive `used_ie=False` |
| SHR | **23** | ✓ | 1024 | 0 | ✓ (23==23) | ✓ | autoregressive `used_ie=False` |

`used_ie=False` is the STRONG witness: the whole autoregressive loop round-trips
the emitted register nibble tokens. All test results are ≤8 bits so they avoid the
config-B-shared >8-bit multi-byte-AX frame-emission limit; MUL's full 32-bit
datapath (incl `0xFFFFFFFF * 0xFFFFFFFF`) is byte-exact via the teacher-forced
`MUL_RES` witness (`fp32_finish_verify.run_mul_datapath`, 212 cases, Linf=0).

## Why op-gating alone suffices (no dedicated result band needed)

The brief hypothesized the remaining blocker was serialization through a shared AX
result band, fixable with a dedicated band. The MEASURED root is adjacent but
different: in the SINGLE stacked model the shift column and the MUL column can't
overlay because both read/write the **shared operand registers** `AX` (dims 16–23)
and `STACK0` (dims 64–71) — MUL reads `AX` (operand B) that the shift path writes,
and the shift path reads `STACK0` that MUL writes. The `_plan_packing._independent`
guard is *conservative*: it treats every write as live, so this cross-RAW forces
the two columns onto separate layers.

But that RAW is a **false dependency under op-gating**: on a MUL step the shift
blocks don't fire (gated on `OP_IS[SHL]/OP_IS[SHR]` = 0), so they never actually
write `AX`/`STACK0`; and vice-versa. Because no single op's step traverses both
columns, no dedicated band is required — the per-op depth is already ≤24. The
`C4_WSB_OP_SLICE` build makes this concrete and PROVES it byte-exact: with the
other ops' experts removed, each op is byte-exact at its op-gated ≤24L depth.

## Single unified ≤24L model — the honest boundary

A SINGLE model holding all 6 ops still stores 32L, because the conservative
`_independent` guard won't overlay the shift and MUL columns. Overlaying them in
one model would require a **gating-aware** overlay that recognizes the colliding
`AX`/`STACK0` writes as `OP_IS`-mutually-exclusive (so at most one fires per step).
That is sound in principle (the per-op slice is its proof), but the operand
round-trip is CROSS-STEP (operand prep on the PSH step, MUL read on the MUL step),
which a single-forward disjoint-write/RAW check does not capture — so a
battery-checked-only gated overlay carries real byte-exactness risk. Per the brief
("needs the gating proven, not just battery-checked"), that unified-model overlay
is deliberately NOT shipped here. The deliverable — all 6 ops byte-exact at ≤24L/step
via op-gating — is met by the per-op op-gated build.

## Reproduce (MEASURED this run)

```
cd c4_release
export PYTHONHASHSEED=0
# per-op op-gated depth (CPU-cheap, no bake):
C4_NO_DIVIDE=1 C4_FUSE_WRAPPER=1 python -m c4_min._wsb_perop_depth --opgated
# per-op byte-exact autoregressive decode at its op-gated depth (one op / process):
C4_NO_DIVIDE=1 C4_FUSE_WRAPPER=1 C4_WSB_OP_SLICE=MUL python -m c4_min._wsb_opslice_verify
#   ... =AND =OR =XOR =SHL =SHR
# full config M assembled plan + per-op active depth:
C4_NO_DIVIDE=1 C4_FUSE_WRAPPER=1 python -m c4_min._wsb_perop_depth --build
```

## Byte-neutrality

`C4_WSB_OP_SLICE` DEFAULT unset → the full 6-op config M build is byte-IDENTICAL
(HEAD vs edited both `state_dict_sha256 = 6a621008e824be6a` at 32L/d1024). Golden
fingerprint `174ece66` UNCHANGED (`python -m c4_min._fingerprint_build`). Change is
`c4_min/` + `docs/` only, additive.
