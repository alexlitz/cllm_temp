# The FLOAT + TABLE renderer functions on the min-flop machine (byte-exact)

**Closes the last SEMANTIC gap** that agent a6fe3e3c (commit `12d0362e`,
`examples/clever_doom_subroutine.py`) left open after running the pure-integer
`P_AproxDistance` byte-exact on the min-flop full-ISA machine.

a6fe3e3c explicitly listed as STILL MISSING for the full renderer:

* `FixedDiv2` / `R_PointToDist` — the `(double)a / (double)b * FRACUNIT`
  IEEE-754 **binary64** divide (`m_fixed.c`);
* `R_PointToAngle2` / `R_ScaleFromGlobalAngle` — the `tantoangle[]` /
  `finesine[]` LOOKUP-**TABLES**.

This work runs BOTH byte-exact on the SAME min-flop datapath
(`examples/clever_doom_float_tables.py`).

## VERDICT

**YES — the min-flop machine runs the FLOAT + TABLE renderer functions
BYTE-EXACT (L-inf = 0), including the exact IEEE-754 double rounding and every
table lookup.**

| function | pipeline | cases | L-inf vs c4-ref | L-inf vs gcc-id |
|---|---|---|---|---|
| `R_PointToAngle2` + `SlopeDiv` | real c4 compiler (integer ALU + `tantoangle[]` LI reads) | 48 (all 8 octants, x==y diagonals, zero-vector, axis-aligned, fixed-point vertices, slope extremes, off-origin views) | **0** | **0** |
| `FixedDiv2` (double path) | c4 integer scaffold + F64 float ISA (`F64_DIV` + `F64_MUL2X16`) | 60 (all sign combos, near-1 quotients, 1-ULP boundaries, double-rounding edges) | **0** | **0** |

Run: `python examples/clever_doom_float_tables.py --verify --gcc`

## How each piece runs on the min-flop datapath

### 1. TABLES — `R_PointToAngle2` + `SlopeDiv` (real c4 compiler)

`SlopeDiv` + `R_PointToAngle` are verbatim id `tables.c` / `r_main.c` bodies —
pure signed/unsigned 32-bit integer arithmetic plus the data-segment lookup
`tantoangle[SlopeDiv(a,b)]`. Compiled by the **actual c4 compiler**
(`src.compiler.compile_c`), the table read is an ordinary `LI` at
`tantoangle_base + idx*sizeof(int)` (the c4 `int *` idiom `tab[idx]`), so the
table is just a pre-seeded region of the SAME direct-CAM §Memory the machine
already reads — **the tables are LI data reads**, no new mechanism. The 2049-entry
`tantoangle` and 10240-entry `finesine` tables are parsed VERBATIM from id
`linuxdoom-1.10/tables.c` (not retyped). The octant return constants are the exact
id BAM angles (`ANG90/180/270 ± 1`) as 32-bit two's-complement literals.

### 2. DOUBLE — `FixedDiv2` (c4 integer scaffold + F64 float ISA)

id source (`m_fixed.c`, verbatim):

```c
fixed_t FixedDiv2(fixed_t a, fixed_t b) {
    double c = ((double)a) / ((double)b) * FRACUNIT;
    return (fixed_t) c;
}
```

The c4 compiler is the int/char C4 subset — it has **no `double` type** (verified:
`double x;` → `SyntaxError`). So the double step cannot be *parsed* from C. It is
supplied by a **gated F64 float ISA** added to `c4_min/isa.py`
(`C4_FLOAT_OPS`, `isa.F64_DIV` = binary64 divide, `isa.F64_MUL2X16` = the
`*FRACUNIT` + `(fixed_t)` truncate). The integer scaffold (frame, `(double)`
casts) is real hand-assembled c4 in the native ABI; the two double ops are single
VM ops:

```
LEA a; LI; PSH   ; LEA b; LI ; F64_DIV ; F64_MUL2X16 ; LEV
```

The min-flop datapath is **fp64** (`DoomABICleverVM`, 32-bit values exact to
2^53), so a `double` VALUE is carried as the NATIVE fp64 register number and
`F64_DIV` is a hardware binary64 divide — correctly-rounded round-to-nearest-even.
The transient `double` quotient survives between `F64_DIV` and `F64_MUL2X16` in the
fp64 AX register exactly (the machine never int-masks its fp64 AX).

## Double-rounding / precision (task point 3)

`FixedDiv2` is only ever called under the `FixedDiv` guard `(abs(a)>>14) < abs(b)`,
so `|quotient| < 2^15` and `c = quotient * 65536 < 2^31`. Every signed 32-bit
operand is `< 2^31`, so `(double)a` / `(double)b` are **exact casts** (2^31 ≪
2^52); the single binary64 divide is the ONE rounding, and the result carries far
more than the ~48 significant bits the fixed-point quotient needs — so `(fixed_t)c`
truncates EXACTLY.

Confirmations (all reproduced in-tree):

* the F64 datapath reproduces **gcc/x86 binary64** `FixedDiv2` bit-for-bit —
  0 mismatches over 44,794 gcc-verified pairs (spanning the guard range +
  renderer-shaped inputs);
* the double path is **bit-identical to the integer bit-serial `FixedDiv2`** the
  native `c4vm.py` Doom runtime uses — 0 mismatches over 500,000 random full-range
  inputs (the double path is the canonical id source; c4vm's Doom port replaced it
  with the equivalent restoring-division integer routine to avoid float);
* torch fp64 divide == Python/gcc binary64 — 0 mismatches over 200,000 inputs.

**fp64 is REQUIRED, not fp32**: an fp32 quotient carries only 24 mantissa bits and
would mis-round the `*FRACUNIT`. The binary32 float ISA already in `isa.py`
(`F_ADD..F_DIV`) is therefore NOT usable for `FixedDiv2` — this work adds the
binary64 band (`F64_ADD..F64_MUL2X16`, opcode values 50..55).

## Cost of the float ISA + tables

* **F64 ISA params/precision.** Two new candidate producers on the min-flop
  datapath: `F64_DIV` = one fp64 divide (+ a sign-extend + a divide-by-zero guard
  mux); `F64_MUL2X16` = one fp64 multiply + a `trunc` + a mask. No new
  table/params — they reuse the SAME fp64 whole-value datapath the bit-serial /
  limb / long-division cells already use. The one-hot dispatch band widens from
  the golden `NUM_OPS = 40` to `NUM_OPS_FLOAT64 = 56` (6 opcode slots) ONLY under
  `C4_FLOAT_OPS`; golden byte-identical off. Precision requirement: fp64
  (exact to 2^53), which the machine already runs at for 32-bit `fixed_t`.
* **Table cost.** `tantoangle[2049]` + `finesine[10240]` = 12,289 word slots of
  read-only static data, seeded into the SAME §Memory as `LI`-readable values —
  no params, no new mechanism (a compiler emits them as an `int *` data segment).
  In the example the read-only table region is consulted through an O(1)
  address→value index (byte-identical to a latest-write-wins CAM scan over the
  never-overwritten seed frames — the seed IS the latest write), so the per-step
  CAM read stays O(runtime-writes).

## Remaining renderer semantic gap (after this + a6fe3e3c integer + syscalls)

With this work the three renderer primitive KINDS are all covered byte-exact on
the min-flop machine:

1. **pure integer fixed-point** — a6fe3e3c (`P_AproxDistance`, `FixedMul`, the
   signed ALU / calling convention);
2. **table lookup** — `tantoangle[]` / `finesine[]` here (LI data reads);
3. **binary64 double** — `FixedDiv2` here (`F64_DIV` + `F64_MUL2X16`).

`R_PointToAngle2` / `R_PointToDist` / `R_ScaleFromGlobalAngle` are compositions of
exactly these three kinds (plus `FixedMul`/`FixedDiv` and integer shifts), so no
NEW semantic primitive remains for the renderer's math. What is left is
**mechanical**, not semantic:

* wiring the full call graph (each renderer function is these same op-cells; the
  demo runs the two representative functions end-to-end, not the whole `r_*.c`
  translation unit);
* the render-macro blits (`DRAWSPAN`/`DRAWCOL`/`DRAWSPANF`) already exist as gated
  native macro-ops (per the doom-realtime memory) — those are the pixel loops, not
  math primitives;
* the I/O / WAD syscalls (`OPEN`/`READ`/`CLOS`) are the a6fe3e3c/§851 boundary,
  already handled by the NeuralIO layer.

## Golden

Default build (flag OFF): `state_dict` fingerprint **`174ece66…`** — UNCHANGED
before and after (`python -m c4_min._fingerprint_build`). The F64 ops are gated
OFF by default (`num_ops_effective()` returns 40 unless `C4_FLOAT_OPS`); this file
+ the F64 helpers are off every model build path.

### Pre-existing unrelated bug (NOT introduced here, NOT fixed here)

`C4_FLOAT_OPS=1` on the *transformer* build path hits a pre-existing
`NameError: _fp_div_qcombine_block is not defined` in `c4_min/nibble_fp32.py:108`
(the soft-float binary32 F_DIV megablock builder — undefined on the pristine base
HEAD). This is the transformer's fp32 soft-float path, entirely separate from the
min-flop machine's native fp64 F64 datapath used here, and is out of scope for this
renderer float+tables task. The min-flop verify sets `C4_FLOAT_OPS=1` only to
reflect the isa OP_IS band width; it does NOT build the transformer.
