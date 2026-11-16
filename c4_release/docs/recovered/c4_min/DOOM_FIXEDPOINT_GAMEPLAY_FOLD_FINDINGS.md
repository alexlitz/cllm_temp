# Native fixed-point fold — validated on the REAL byte-exact Doom gameplay frame

`c4_min/doom_fixedpoint.py` fuses Doom's software 16.16 `FixedMul` / `FixedDiv`
→ native `FIXEDMUL` (42) / `FIXEDDIV` (43) ops (gate `C4_DOOM_FIXEDPOINT`,
default OFF → golden `069cc32f` / build fingerprint `174ece66` intact). This
records the END-TO-END validation of that native op on the actual byte-exact
Doom gameplay bytecode (not just the synthetic battery).

Driver lives out-of-git in the doom tree: `c4_doom/id_port/_fixedpoint_fold.py`
(CPU-only `c4vm32.py`, memory-light, NO transformer) + `FIXEDPOINT_FOLD.md`.

## The fold on the real gameplay bytecode

The `substitute_intrinsics` peephole (`JSR FixedMul ; ADJ 2 → <FIXEDMUL> ; NOP`,
length-preserved) is applied to the compiled steady gameplay tic via the
`c4vm32._toolcalls` native-JSR-intercept path: each `JSR` into a recognised
FixedMul / FixedDiv2 / FixedDiv slot dispatches to a native handler backed by
`doom_fixedpoint.fixed_mul` / `fixed_div2_48bit` / `fixed_div` and costs ONE VM
step instead of running the subroutine body.

## Byte-exact (L-inf = 0) over the ACTUAL frame operand ranges

Every `(a,b)` the steady tic passes through the fixed-point functions is captured
and run through BOTH (i) the REAL compiled subroutine body of the byte-exact image
(on-VM ground truth) and (ii) the `doom_fixedpoint` native reference:

- **L-inf = 0, 0 mismatches over 458 unique operand pairs** (444 FixedMul, 5
  FixedDiv, 5 FixedDiv2, 4 __udiv).
- Real 16.16 ranges: FixedMul args `-1,702,313,408 .. 268,435,088`; FixedDiv args
  `0 .. 2,267,568` — negatives, sign-magnitude negate, overflow-guard regime and
  the `>>16` / `<<16` scaling all reproduced exactly.

## Byte-exact FRAME under the fold

The steady 3D gameplay frame renders **SHA-256 `54edb39f…` byte-exact** (nz
61270/64000) with the fold ON — the whole 64000-byte framebuffer bit-identical to
the un-folded golden and the gcc `-m32` reference.

## Measured step reduction (one steady gameplay tic, 0.842 µs/step)

| level | steps | fps |
|---|---:|---:|
| RAW (un-folded) | 8,068,960 | 0.147 |
| tier-1 (pixel-fill + memcpy + memset) | 2,236,771 | 0.531 |
| **tier-1 + CORE fixed-point fold** (FixedMul + FixedDiv2 + FixedDiv) | **1,615,794** | **0.735** |
| tier-1 + FULL sw-fixed-point (+ __udiv) | 1,569,202 | 0.757 |

- FixedDiv2's 48-iteration bit long-division loop is the dominant lever
  (456,985 steps/tic, 102 calls), collapsed to one native DIV step.
- FixedMul: 157,872 steps/tic (1,794 calls). FixedDiv guard: 2,652. __udiv: 38,528.
- CORE fold removes **620,977** steps/tic (2,236,771 → 1,615,794, 1.384×); FULL
  fold removes **667,569** (→ 1,569,202, 1.425×, the ~1.59M tier-2 figure).

Golden build fingerprint `174ece66` UNCHANGED (native ops gated OFF on the build
path; `python -m c4_min._fingerprint_build`).
