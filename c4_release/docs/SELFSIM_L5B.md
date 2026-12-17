# SELFSIM_L5B — the frame network evaluating its own stored weights, bit for bit

*[draft — AI-written, pending review]*

Branch `feat/selfsim-l5b` (worktree `~/c4_wt/selfsim-l5b`, off `minflop-canonical` 35d78334).
Level L5b of `SELFHOST_LEVELS.md` §1: the machine runs a C program that evaluates the
network's actual stored weights with the network's float operations, every intermediate
value bit-equal to a named reference forward; the simulated network runs a target program,
checked token by token against the real network. Code: `c4_min/selfsim_l5b/`.
No stored weight and no package file was changed.

Status is kept in §0; stages S0–S4 as in the task.

## 0. Status

| stage | fp64 frame network | fp32 frame network |
|---|---|---|
| S1 soft float (library, native gates) | **PASS** (§1.2) | **PASS** (§1.2) |
| S0 named forward == shipped evaluator (tokens) | in progress | in progress |
| S2 forward in c4 C, native, soft == hw bit for bit | in progress | in progress |
| S3 on the reference VM / on the machine | — | — |
| S4 the network on itself | — | — |

## 1. Soft-float library (shared; also used by the C4-C ONNX runtime work)

### 1.1 API

Files: `c4_min/selfsim_l5b/softfloat.c` (the library, c4 C subset), `exp64.c` (the named exp,
over the library), `softfloat.h` (prototypes for native gcc users only). The source uses only
32-bit `int` (two's complement, wrapping), pointers, `while`/`if`; no globals, no `char`, no
`/` or `%` (the frame ABI's DIV is unsigned), arithmetic `>>`. c4 / `compiler32` has no
prototypes and ignores `#` lines, so a c4 program **concatenates** `softfloat.c` (then
`exp64.c`) in front of its own source; functions are defined before use. Natively:
`#include "softfloat.c"`, compile with `-fwrapv`.

Values: binary64 = `int[2]` = {low word, high word} (the little-endian layout of a `double`);
binary32 = one `int` holding the bit pattern. Rounding: round-to-nearest-even only.
Subnormals, signed zeros and infinities are exact IEEE-754; every NaN result is the default
quiet NaN (`0x7FF80000:00000000`, `0x7FC00000`) — payloads are not propagated.

| function | meaning |
|---|---|
| `f64_add(r,a,b)`, `f64_sub(r,a,b)`, `f64_mul(r,a,b)`, `f64_div(r,a,b)` | `*r = a op b` (binary64); `r` may alias `a` or `b` |
| `f64_lt(a,b)`, `f64_eq(a,b)` | IEEE `<`, `==` (false on NaN; `-0 == +0`) |
| `f64_iszero(a)`, `f64_isnan(a)` | predicates |
| `f64_from_int(r,i)` | exact `(double) i` |
| `f64_to_int(a)` | `(int) a`, truncation; defined for \|a\| < 2^31 |
| `f64_to_f32(a)` → int | binary64 → binary32, RNE (incl. subnormal / overflow) |
| `f32_to_f64(r,a)` | exact |
| `f32_add/sub/mul/div(a,b)` → int | binary32 |
| `f32_lt(a,b)`, `f32_eq(a,b)`, `f32_isnan(a)` | |
| `f32_from_int(i)` → int | `(float) i`, RNE |
| `exp64(r,x,T)` | the named exp: fdlibm 5.3 `e_exp.c` (= Java `StrictMath.exp`), every float op of the fdlibm source one library call in source order; `T` = 24 words scratch, `r` must not alias `x` |
| `exp32(x,T)` → int | `(float) exp64((double) x)`; `T` = 20 words scratch |
| `lsr`, `ult`, `clz32` | helpers: logical shift right, unsigned `<`, count leading zeros |

Algorithms: Berkeley SoftFloat 3 structure (`roundPackToF64/F32`, `normRoundPack…`,
`addMags`, `subMags`); multiplication by 14-bit limbs (binary64, 16 `MUL`s) / 12-bit limbs
(binary32); division by restoring long division (54 / 25 quotient bits + sticky).

### 1.2 Native gates (gcc, x86-64 SSE2 hardware as oracle, `-O2 -fwrapv -ffp-contract=off`)

`sf_gate.c` (results in `c4_min/selfsim_l5b/results/sf_gate_*.txt`); NaN results compare as
"both NaN".

| gate | operands | failures |
|---|---|---|
| `random` binary64: add, sub, mul, div, lt, eq, f64→f32, to_int | 20,001,352 operand pairs (9 operand classes: any pattern, specials, subnormals, close exponents, cancellation, sparse mantissas, near overflow / underflow) | **0** |
| `random` binary32: add, sub, mul, div, lt, eq | 20,000,000 pairs (both orders) | **0** |
| `random` int → binary64 / binary32 | 10,000,000 | **0** |
| `f32unary` (exhaustive) f32→f64, int32→f32 | all 2^32 bit patterns | **0** |
| `f32grid` (exhaustive on a grid) binary32 add, sub, mul, div, lt, eq | all 4,294,967,296 ordered pairs of a 65,536-value grid (both signs × 256 exponents × 128 mantissa patterns) | **0** |

Mutation check (the gate discriminates): removing the ties-to-even step (binary64 /
binary32), the multiply sticky bit, or the division sticky bit gives 70 – 36,615 failures
on 100,000 pairs.

**Named exp** (`exp_gate.c` + `ExpRef.java`, Java 17 `StrictMath.exp`): see §2.2.

## 2. S0 — the named reference forward

(in progress)
