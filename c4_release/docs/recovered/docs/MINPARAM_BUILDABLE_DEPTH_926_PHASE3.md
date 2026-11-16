# #926 Phase 3 — decode reconciliation + the buildable fixes, MEASURED (not accounted)

Phase 2 measured the constructed byte-exact whole ISA at **108** (canonical) and floated an
"exact-seed 67" that dropped the refine.  Phase 3 does three things the honesty gate demanded:
BUILD both decode forms and DIFF them over full-32-bit; BUILD each fix as real fp64 FFN
blocks and MEASURE the constructed ASAP-DAG depth + byte-exact N/N on a BOUNDARY stress (not
a lucky sample); and RETRACT the optimistic phase-2 numbers that the boundary stress refutes.

All depths are the ASAP longest-path over the RAW/WAR/WAW hazard DAG of the ACTUAL assembled
blocks (`_asap_schedule_921.asap_depth`).  Byte-exact is checked by RUNNING the assembled
fp64 FFN blocks vs `nibble_muldivmod.div32/mod32/mul32` (== `isa.interpret`).  Tools:
`c4_min/_decode_reconcile_926.py`, `_divmod_fixes_926.py`, `_mul_compress_926.py`,
`_base_recip_compress_916.py`, `_whole_isa_926_phase3.py`.  Golden 174ece66 UNTOUCHED (all
five are OFF every model build path).  Peak RSS 2.83 GB (< 4 GB).

## 1. DECODE RECONCILIATION — settled: the 17-block wide decode is NOT byte-exact

Built FOUR scalar->nibble decode forms as real fp64 FFN blocks and diffed vs the exact
integer decompose over 620 full-32-bit scalars (edges + random):

| decode form | ASAP depth | fp64 byte-exact | verdict |
|---|---|---|---|
| **A serial running-remainder** (ext→snap→reduce ×8, canonical) | **24** | **620/620** | **BYTE-EXACT** |
| B parallel wide (8 clipped-prefix extracts + 1 snap; `_asap` pdec) | 3 | 4/620 | WRONG at feasible width |
| B2 parallel TRUE-digit (subtract-higher, 8 indep + 1 snap) | 3 | 8/620 | WRONG at feasible width |
| C chunked/limbed (16-bit limb split → per-limb 4-nibble parallel) | 3 | 5/620 | WRONG at feasible width |

**The 17-block / parallel "wide byte-decode QF→q" is NOT byte-exact.**  Its 27,851/27,851
came from a fp64 NUMERICAL check where `torch.floor` does the extract in hardware (O(1)); as
a bounded-width FFN staircase the low nibble is a `2^28`-teeth sawtooth (proven in
`_wide_collapse_921`).  The clipped form (kmax bounded) returns `0xf0` for `0xff` (the digit
is the CLIPPED prefix, not the DIGIT); the true-digit form needs the width-infeasible
`2^32`-teeth `floor(v/16^c)`.  **The TRUE minimal byte-exact decode is the 24-layer serial
running-remainder chain** — this is a DATA dependency (nibble c's reduce feeds nibble c-1's
extract), which infinite width cannot collapse.  ae1b0e8c-phase-2's 24-26 is right; the
aaf32d4e "17-block wide decode" is the width-free ACCOUNTING form, refuted as a build.

## 2. THE FIXES — BUILT + MEASURED (byte-exact on a BOUNDARY stress, not a lucky sample)

### FIX 1 — verify-without-q-decode (scalar q·b) — **HELD**
The schoolbook `q·b` verify reads the quotient NIBBLES.  Replacing it with a SCALAR
`QB = QSC·b` (both scalars, product < 2^34, fp64-exact — verified err=0) removes BOTH
nibble schoolbooks (first-pass + refine-pass) from the critical path.  The scalar QB is byte
exact; the verify+correct run entirely on scalars.  **Result: byte-exact 9176/9176 on the
boundary+random stress; divmod depth 92 (in-model recip) / 88 (exact-seed), down from 100.**

### FIX 2 — drop the refine re-decode — **REFUTED (and it refutes the phase-2 "67")**
Dropping the refine re-decode fails the DECODE-BOUNDARY family (e.g. `1599/100`: `QF=15.99`,
`floor(QF−0.5)=15` is correct but the c=1 nibble half-fires at the 15.5 threshold because
`QREM=15.49` sits inside the 0.02 sharp ramp → the first decode yields a FRACTIONAL `QSC=15.712`).
The `±1` integer correct CANNOT fix a fractional quotient; only a RE-DECODE re-floors it (the
re-decode of the refined scalar lands its fraction far from the boundary).  This is
INDEPENDENT of reciprocal precision (2/3/4/6 Newton and the host-EXACT `1/b` seed ALL fail
the same `1599/100` case).  **Measured: drop-refine = 1336/1342 (FAILS); refine-kept =
1342/1342 (byte-exact).**  The phase-2 "exact-seed 60 divmod / 67 whole ISA, byte-exact
415/415" was a LUCKY 415-sample — it is **NOT byte-exact** on the boundary stress
(6/795 fail).  **The refine re-decode is load-bearing; 60/67 is RETRACTED.**

### FIX 3 — compress base 16→4-5 (microcode-CAM) — **HELD (buildable)**
The #916 microcode-CAM fold (opcode one-hot BAKED into the code-CAM value, keyed on
`bits(PC)`) BUILDS the base at **5 conservative / 4 aggressive**, byte-exact: opcode-decode
41/41 (exhaustive), microcode-CAM read 64/64 programs, execute+writeback 4000/4000.  The
in-tree FFN-per-stage base is 16.  The compressed reciprocal stalls at **4** (not 3): the
`1/b` table READ is off-by-one on 2/200010 cases → a `±1` correct layer is mandatory.

### FIX 4 — compress MUL 8→3 (wide partials + carry-lookahead) — **HELD on depth, width-INFEASIBLE**
16 independent 8-bit-limb partials (1 wide layer) + a base-256 carry-lookahead (1) +
recompose (1) = **3 layers, byte-exact 811/811** (vs `nibble_muldivmod.mul32`).  BUT the
depth-3 carry block is **30,736 hidden units** (columns reach 2^18 → kmax 1024/column ×8) —
OVER every stock intermediate (0.5B 4864 … 72B ~29568).  The WIDTH-FEASIBLE MUL is the
in-tree 8-block (max 1124 units).  Same pattern as the decode: parallel is shallow but
width-infeasible.  MUL is OFF the DIV critical path anyway (DIV is the deepest op).

## 3. ASSEMBLED MINIMAL WHOLE ISA — constructed ASAP DAG depth, byte-exact DIV

| build | stored | ASAP depth | greedy UB | stock-Qwen2.5 fit |
|---|---|---|---|---|
| phase-2 canonical (base16 + MUL8 + divmod100) | 153 | **108** | 142 | NONE (>80) |
| **FIX1 in-model** (base16 FFN + MUL8 + FIX1-divmod92) | 145 | **100** | 134 | NONE (>80) |
| **FIX1 exact-seed** (base16 FFN + MUL8 + FIX1-divmod88) | 140 | **95** | 129 | NONE (>80) |
| CAM-fold base(5) + FIX1 in-model divmod | — | **~97** | — | NONE (>80) |
| CAM-fold base(5) + FIX1 exact-seed divmod | — | **~93** | — | NONE (>80) |

Stock Qwen2.5: 0.5B=24, 1.5B/7B=28, 3B=36, 14B=48, 32B=64, 72B=80.

**The minimal constructed byte-exact whole-ISA depth after the fixes is ~95-100** (FIX1
held; FIX2 refuted; base/MUL compressions are off the DIV path or width-infeasible).  It
fits **NO stock Qwen2.5** — the deepest is 72B=80.  The 108→ gap closed by FIX1 is
**8-13 layers** (108 → 100 in-model / 95 exact-seed / ~93 CAM-fold), NOT down to the 25/67
accounting.  Stock Qwen fit is achievable ONLY via the orthogonal token-pipeline
sequence-axis slicing (0.5B, ≤24 layers/token, ~6 forwards/DIV; phase-2 re-verified
42/42 programs byte-exact) — trading depth for forwards/step, NOT the single-stack depth.

## 4. RESIDUAL HARD FLOOR — the irreducible serial decode

The byte-exact divmod has **THREE serial 24-layer decodes** on the critical path:
`q-decode → refine RE-decode → output decode (DIV/MOD overlap)` = **72 layers of pure
serial decode**, + reciprocal (~5-9) + scalar verify/correct/finalize (~7-11) = the MEASURED
**88 (exact-seed) / 92 (in-model)** divmod floor.  The 3-decode count is IRREDUCIBLE:
dropping any decode (drop-refine → 2 decodes) fails the boundary family.  Each decode is a
24-layer data-dependency chain that infinite width cannot collapse (§1).  **That serial
decode is the residual hard truth: ~72 of the ~95 whole-ISA layers are pure nibble decode.**

## Bottom line

- Decode reconciliation SETTLED: **serial 24-layer decode is byte-exact; the 17-block wide
  decode is NOT** (4-8/620 at feasible width — a width-infeasible sawtooth).
- **FIX1 (scalar verify) HELD** byte-exact 9176/9176 → divmod 92/88, whole ISA 100/95.
- **FIX2 (drop refine) REFUTED** — the refine re-decode is load-bearing (boundary family);
  the phase-2 "exact-seed 60/67 byte-exact 415/415" is **RETRACTED** (lucky sample).
- **FIX3 (base 16→5) HELD** buildable (microcode-CAM, byte-exact); recip stalls at 4.
- **FIX4 (MUL 8→3) HELD on depth** but the depth-3 carry is ~30k-wide (over stock
  intermediate); width-feasible MUL is 8, and MUL is off the DIV path.
- **Whole ISA ~95-100 (CAM-fold ~93), fits NO stock Qwen2.5.**  108→ gap closed = 8-15
  layers, not to 25/67.  Residual hard floor = 3 serial 24-layer decodes = ~72 of the ~95.

Golden 174ece66 UNTOUCHED (neural-build-path diff vs base is empty).  Peak RSS 2.83 GB.
