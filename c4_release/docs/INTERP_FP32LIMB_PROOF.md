# INTERP_FP32LIMB_PROOF — exactness lemmas for the fp32-limb runtime (W-A6)

`analysis/interp_fp32limb/proof_limbs.py` (this doc +
`analysis/interp_fp32limb/results/proof_limbs.json` are its artifacts).
Subject: `examples/clever_minflop_fp32_runtime.py` — the **fp32 16-bit-half
limb datapath** of the min-flop machine (`Fp32LimbFullISAVM` + the
module-level half-limb primitives + the limb cells it imports from
`examples/clever_fp32_fullops.py` and `BitSerialBitwise`).  Coverage-sheet
row: A6 in `INTERP_PROOF_COVERAGE.md`.  Sister doc: `INTERP_PROOF.md` (the
fp64-whole 12-op machine; its lemmas do NOT transfer — different arithmetic
path, as A6 states).

**What "proof" means here** — same honest scope as `INTERP_PROOF.md`:
numerical-analysis standard, not Lean.  Every primitive is exhausted over its
full enumerable domain; compositions are proven component-wise (an IEEE-754
binary32 op on exactly-representable integers whose exact result is < 2^24 is
exact) and confirmed on adversarial batteries that exercise every
wrap/carry/borrow path; the two transcendental touchpoints (`torch.silu` in
the §593 product gate, `torch.pow(2,·)`) run on FINITE enumerable domains,
exhausted with the real ops and stated as axioms (the transcendental
boundary).  The schematic is an INDEPENDENT re-implementation of every
primitive in numpy float32 — validated against a Fraction-based
round-to-nearest-even oracle (L0a) — and cross-checked against the runtime's
own torch implementations on every battery, so the lemmas are about the
runtime, not just the model of it.

## The central question: limb products ≈ 2^32 vs fp32's 2^24 ceiling

A 16×16 half-limb product can reach (2^16−1)² ≈ 2^32 ≫ 2^24, fp32's
exact-integer ceiling.  The runtime never forms one:

* **MUL** splits operands to **base-256 limbs** (`_byte_limbs_of_halves`):
  every byte product a·b ≤ 255² = 65,025 < 2^16.  The §593 SwiGLU gate
  computes it as `(silu(S·a) + silu(−S·a))·b/S` with the power-of-two scale
  S = 4096 = 2^12: S·a is exact scaling, and the single fp32 multiply
  (S·a)·b = 2^12·(a·b) has ≤ 17 significand bits (a·b < 2^16), so it is
  EXACTLY representable and rounds to itself (L0c exhaustes all 65,536 byte
  pairs of the real torch gate; L9a re-runs it).  Column sums ≤ 4·65,025 =
  260,100 < 2^18 < 2^24 → every fp32 add in the schoolbook and the carry
  resolve (`v/256`, `floor`, `v − 256·floor`) is exact (L0b/L9b exhaust every
  reachable column value).  No scalar > 2^24 ever exists.
* **DIV/MOD multiply nothing**: the half-limb restoring division is
  shift-left-1 / compare / subtract-with-borrow only — every intermediate is
  an integer < 2^17 (machine-checked invariant, L10).
* **SHL** is MUL by 2^n (`_pow2_halves` exact for n ∈ [0,31], zero for
  n ∈ [32,63]; L8 exhausts the runtime's full count domain [0,64)).
* **ADD/SUB/mask/compare** are half-wise with carry/borrow, all intermediates
  < 2^17 (L3/L4/L5/L6).

## The lemmas

**L0 — IEEE binary32 model.** numpy float32 arithmetic is bit-identical to an
independent Fraction-based round-to-nearest-even oracle on a boundary-rich
add/sub/mul battery, and torch CPU float32 is bit-identical to numpy on the
runtime's whole elementwise set (+ − × ÷2^k, floor).  Integer-sum/product
exactness below 2^24 exhausted (all a,b < 4096 adds; all byte products; the
scaled gate product; all a < 2^18 ÷ 2^k).  *Method: oracle + exhaustive
subdomains.*  This is the composition rule every later lemma leans on.

**L1 — split/join.** `_split32`/`_join32_int` round-trip ALL 2^32 values
(chunked) exactly; halves are exact fp32.  Runtime scalar round-trip on a
boundary+random sample.

**L2 — fold16.** `x − 2^16·floor(x/2^16) == x mod 2^16` for every integer x in
[−2^17−2, 2^17+2] — the full domain the runtime can present it (half ±
carry/borrow).  Schematic and runtime agree everywhere on it.

**L3 — add32 (carry).** Two-plane exhaustion: the lo plane over ALL 2^32
(alo,blo) pairs (exact sum, carry ∈ {0,1}, folded lo), the hi plane over ALL
2^32 (ahi,bhi) pairs × carry ∈ {0,1} (through the exhausted fold16).  Carry
is a pure function of the lo plane, so the two planes cover **all 2^64
operand pairs** (the INTERP_PROOF L3 style).  Composed 32-bit battery
(edge×edge + 2^20 random) vs `(a+b) mod 2^32`, schematic AND runtime.

**L4 — sub32 (borrow).** Same two-plane structure, including the negative-hi
fold path (the two's-complement wrap).  Covers all 2^64 pairs.

**L5 — mask_halves.** For every power-of-two-minus-one mask 2^k−1, k ∈ [0,32]
(the runtime's masks 0xFF/0xFFFF/0xFFFFFFFF included), both halves, all 2^16
values per half: `x − 2^k·floor(x/2^k)` (and the fold16 special cases) equal
`& mask`.  Runtime cross-check per mask.

**L6 — comparisons.** fp32 `==/≥/<` equal integer comparisons on the full
pairwise sweep of [0, 2^17]² (the compare-exactness axiom — comparisons never
round).  Composed `_eq_halves`/`_ge_u32_halves`/`_ge_s32_halves` vs python
ints on boundary² + 2^20 random 32-bit pairs, schematic and runtime.

**L7 — bit-serial bitwise.** The peel `floor(x/2^k) mod 2` over ALL x ∈
[0,2^16) × k ∈ [0,32); the 1-bit op over its full {0,1}² domain through the
REAL torch cell (including the §593 SwiGLU product gate — trivially exact on
bits, verified); the composed cell vs python on boundary² + 2^20 random
pairs; AND verified by a full 2^32 separability sweep.  Per-bit separability
(bits never interact) + exhausted peel + exhausted gate ⇒ **AND/OR/XOR exact
for all 2^64 pairs**.

**L8 — pow2 halves.** All n ∈ [0,64) — the runtime's full shift-count domain
(`clamp(AX&0xFFFF, max=63)`): 2^n as halves exact for n ≤ 31, 0 for n ≥ 32.
`torch.pow(2.0, k)` exact for every k ≤ 31 (axiom, exhausted).

**L9 — MUL.** (a) the §593 SwiGLU byte gate over ALL 65,536 byte pairs with
the real torch op — exactly a·b, and the silu saturation axioms
(silu(S·a) = S·a, silu(−S·a) = ±0 for every a ∈ [0,256); the transcendental
boundary, finite domain); (b) carry-resolve over every reachable column value
(< 2^18); (c) the limb schoolbook vs the exact python 64-bit product on
byte-boundary⁴×⁴ structured operands + 2^21 random + an all-hi-half sweep —
schematic and runtime (`_mul_halves`).  With L0: **MUL exact for all 2^64
pairs** — byte products exhausted, column sums < 2^24, carries exhausted.

**L10 — DIV/MOD.** Primitives full-plane (shl1-or-bit lo/hi planes, bit
extraction); the composed restoring division vs python `divmod` on boundary²
+ 2^21 random + every divisor < 2^16 × boundary dividends (and the transpose),
schematic and runtime (`_divmod_halves`), with the invariant "every
intermediate is an integer < 2^17" ASSERTED per iteration (measured peak
|intermediate| = 65,536 = 2^16 across the whole sweep — a 256× margin under
the 2^24 ceiling), and d = 0 → q = r = 0.  **DIV/MOD exact for all pairs** by
the invariant + restoring-division induction.

**L11 — SHL/SHR composed.** All n ∈ [0,64) × 16 boundary values (+ random):
EXACTNESS (schematic == runtime) holds everywhere; CORRECTNESS vs the ideal
`floor(v_signed/2^n)` / `(v·2^n) & mask` holds on ALL of n ∈ [0,64) — since
the G1 fix the former gap (v < 0, n ∈ [32,64)) returns the c4/gcc sign-fill
(censused: every former-gap pair matches the ideal; the domain was grown, not
the check weakened).

**L12 — LC sign-extend.** All 256 bytes × widths {8,16,32}: the sub32-based
two's-complement + mask equals the reference.

**L13 — framing ops.** The runtime's OWN candidate table
(`_candidates`) over adversarial register states (all wrap corners: PC/SP/BP/AX
from a boundary set × imm from a boundary set, adversarial memory): every
channel (pc/sp/bp/ax/wa/wv) of IMM/LEA/PSH/LI/LC/SI/SC/JMP/BZ/BNZ/JSR/ENT/
ADJ/LEV vs a python-int reference.  All framing arithmetic is compositions of
L3/L4/L5/L6 primitives → exact.

**L14 — the half-limb CAM.** `torch.round` is the identity on every integer
< 2^17; adversarial write/read sequences (latest-write-wins, ZFOD 0) match a
python-dict oracle.  The CAM's arithmetic content (round + int64 key pack) is
exact.

**W — divergence witnesses (executed, verbatim; both machines + c4/gcc
reference).**  The limb machine and the fp64 whole-value machine AGREE on the
506-step syscall battery, and — since the G1-G4 fixes (2026-11-13) — every
witnessed fork case agrees too: **0 of 12 witnessed cases diverge** (the
witnesses are kept verbatim as executable regression evidence; pre-fix, 9 of
12 diverged).  The fp64 machine's own wide MUL inexactness (G5,
`0xFFFFFFFF·0xFFFFFFFF → 0x00000000`, the 8-limb recompose exceeding 2^53) is
closed by the width-limb recompose in `_mul_candidate`; where the machines
had disagreed on wide MUL, the limb machine was the correct one.

## Per-op verdict table (the 12 min-flop ops, limb datapath)

| op | lemmas | method | result | gap |
|---|---|---|---|---|
| ADD | L0, L3 | two-plane exhaustion (lo: all 2^32 pairs; hi: all 2^32 × carry) | **exact ∀ 2^64 pairs** | none |
| SUB | L0, L4 | two-plane exhaustion (borrow, incl. negative-hi wrap) | **exact ∀ 2^64 pairs** | none |
| MUL | L0, L9 | §593 byte gate all 65,536 pairs (real torch); columns < 2^24; carries exhausted | **exact ∀ 2^64 pairs** | none (the fp64 whole machine is the inexact one at wide operands — W) |
| AND / OR / XOR | L7 | peel all 2^16 × 32 k; gate {0,1}²; separability (AND full 2^32 sweep) | **exact ∀ 2^64 pairs** | none |
| SHL | L8, L9, L11 | = MUL by 2^n; pow2 n∈[0,64) exhausted | **exact ∀ pairs**; == (v<<n)&2^32 for the whole 32-bit AX count (counts ≥ 32 → 0) | none (G2 fixed 2026-11-13: the count is the whole AX as-is, was AX & 0xFFFF) |
| SHR | L8, L10, L11 | magnitude + ceil-trick divmod, sign-reapply | **exact ∀ pairs**; == floor(v_s/2^n) on ALL n∈[0,64) (sign-fill for v<0, n≥32) | none (G1 fixed: n≥32 ∧ v<0 → width-mask sign-fill, was 0; G2 fixed: whole-AX count) |
| EQ | L6 | compare-exactness sweep [0,2^17]² + composed | **exact ∀ 2^64 pairs** | none |
| LT/GT/LE/GE/NE | L6 | same | **exact ∀ pairs**; SIGNED 32-bit order (c4/gcc) | none (G3 fixed 2026-11-13: the base fp64 machine's CMP now folds signed at the fixed 2^31 bit; byte-identical under the 8/16-bit fold) |
| DIV | L10 | primitives full-plane; integer-range invariant induction | **exact ∀ pairs** (d=0 → 0 convention) | none |
| MOD | L10 | same | **exact ∀ pairs** (d=0 → 0) | none |
| framing (IMM/LEA/PSH/LI/LC/SI/SC/JMP/BZ/BNZ/JSR/ENT/ADJ/LEV) | L1–L6, L13, L14 | runtime candidate table vs python reference | exact (compositions of exhausted primitives) | none (G4 fixed 2026-11-13: the base fp64 machine's JSR ret-addr is now masked to the register width, matching the limb machine / c4 full-width store) |
| join/split + half-limb CAM | L1, L14 | all 2^32 values; adversarial CAM sequences | exact | none |

"Exact" = every fp32 intermediate in the computation is an exactly
representable integer: ZERO rounding anywhere, for every 32-bit operand pair.
Semantic agreement with the c4 reference is a separate column — all ops
except the gaps below agree with the c4/gcc reference on their stated
domains.

## Residual gaps (stated honestly; all witnessed executable in W)

* **G1 — SHR sign-fill, (v < 0, n ∈ [32,64)).  FIXED 2026-11-13 (limb →
  sign-fill).**  `_shr_halves`' divmod-by-0 guard returned q=0 for the
  2^n = 0 divisor, so a negative v shifted to **0x00000000** where c4/gcc and
  the fp64 machine give the sign-fill 0xFFFFFFFF (witness: SHR(0x80000000,
  n=40) → limb 0x0, fp64/c4 0xFFFFFFFF).  Authoritative semantics: c4.c
  `a = *sp++ >> a` on a SIGNED long long — n ∈ [32,64) is well-defined there
  and sign-fills (executed gcc witness: 0x80000000 >> 40 = 0xFFFF…FF); the
  ISA refs (`isa.py::interpret`, `ref_interpret`) take the count as-is with
  Python's sign-filling `>>`.  Fix (compute-path, `examples/
  clever_minflop_fp32_runtime.py::_shr_halves` + the proof schematic): when
  n ≥ 32 and v < 0 the result is the width-mask all-ones (v ≥ 0 keeps 0).
  L11's correctness domain grew to ALL n ∈ [0,64) — the former-gap pairs are
  censused and MUST match the ideal (the check was strengthened, not
  weakened).
* **G2 — shift counts ≥ 2^16.  FIXED 2026-11-13 (limb → whole-AX count).**
  The limb runtime took the count from the LOW half only
  (`clamp(AX & 0xFFFF, max=63)`), so AX = 0x10000 shifted by 0 (the identity)
  where c4 uses AX as-is and the fp64 machine's clamp-to-width gives the same
  collapsed result (witness: SHL(0x12345678, AX=0x10000) → limb v, fp64/c4 0).
  Authoritative semantics: `isa.py::interpret` / `ref_interpret` compute
  `(v << ax)` / `(sv >> ax)` with the count AS-IS; BLOG_SPEC's `AX = pop <<
  AX` has no masking; c4.c likewise (the C corner count ≥ width is UB — x86
  hardware masks it mod 32/64, which the ISA refs deliberately do NOT adopt).
  For counts ≥ 32 the as-is semantics collapse (SHL → 0, SHR → sign-fill), so
  the fix maps a nonzero high half onto the ≥ 32 bucket (sentinel 63) and
  keeps the exact count from the low half.  Compute-path only; the 8-bit
  machine (high half always 0) is unchanged.
* **G3 — CMP order at 32-bit.  FIXED 2026-11-13 (base fp64 machine → signed).**
  The limb machine compares SIGNED (genuine c4 `int` order, matching gcc);
  the fp64 whole-value machine inherited the base CleverVM's UNSIGNED compare
  and disagreed on every sign-crossing operand pair (witness: GE(0x80000000, 1)
  → limb 0 (= c4), fp64 1).  Authoritative semantics: c4.c `a = *sp++ < a` on
  SIGNED ints (gcc -m32 confirms: GE(0x80000000,1)=0, LT(1,0x80000000)=0);
  `isa.py::interpret` and `nibble_pure_forward_complete.ref_interpret` fold at
  the FIXED 2^31 sign bit; BLOG_SPEC labels its branch ops "signed".  Fix
  (compute-path, `examples/clever_vm_runtime.py`): the base CMP now folds
  v/AX by −2^32 when ≥ 2^31 before LT/GT/LE/GE — the identity below 2^31, so
  the 8/16-bit fold keeps the unchanged unsigned byte order (8-bit battery
  byte-exact; 506-step syscall battery L-inf=0 vs both oracles).  The
  deployed `Fp64WholeFullISAVM` already carried an equivalent signed override;
  the base fix makes it redundant (removed with G4).
* **G4 — JSR return-address mask.  FIXED 2026-11-13 (base fp64 machine →
  width mask).**  The fp64 base machine hard-masked the stored return address
  to 0xFF while the limb machine masks to the register width; they coincided
  only for code images < 256 instructions (witness at index 300: limb stored
  0x12D, fp64 stored 0x2D).  Authoritative semantics: c4.c `*--sp = (int)(pc +
  1)` stores the FULL return address (executable witness: reference c4
  returns correctly from a call site at code index ~600 — 120-statement
  filler program prints 4362 / exit 0 — while the same c4 with the store
  masked `& 0xFF` SEGFAULTS on it); the 32-bit reference traces mask to
  `0xFFFFFFFF`; BLOG_SPEC says "push PC".  Fix (compute-path,
  `examples/clever_vm_runtime.py`): `wVAL[JSR] = fp_mask(i_idx + 1, m)` —
  masked to the register WIDTH, which at `m == MASK8` is the unchanged byte
  mask (the 8-bit machine is byte-identical).  The deployed
  `Fp64WholeFullISAVM` already carried an equivalent width override; it is
  deleted as redundant (the deployed machine inherits the fixed base).
* **G5 — the fp64 baseline's own wide-MUL inexactness.  FIXED 2026-11-13.**
  `_mul_candidate` in the fp64 machine recomposed the 64-bit limb product
  into ONE fp64 scalar (> 2^53 for large operands) before masking, so e.g.
  MUL(0xFFFFFFFF, 0xFFFFFFFF) → 0x00000000 there, while the limb machine
  returns the exact 0x00000001 (= c4).  Fix (compute-path): recompose only
  the limbs below the value width (< 2^40 < 2^53, every recombination
  intermediate fp64-exact; the full limb schoolbook still drives the
  dispatch).  The W witness now reads 0x1 on all three (limb == fp64 == c4).
* **G6 — device/transcendental boundary.**  All lemmas are CPU (torch CPU +
  numpy float32, bit-identical on the used op set by L0e).  The silu/pow
  axioms are exhausted on their FINITE domains (a ∈ [0,256) at S=4096; bits;
  n ∈ [0,64)) with the real CPU ops.  On CUDA the elementwise ops are the
  same IEEE-754 binary32, but `silu`/`pow` go through libdevice — NOT
  machine-checked here.  The required property (sigmoid(x) == 1.0 exactly for
  x ≥ 4096, i.e. exp(−x) underflowing below 2^−149, and pow(2, k) exact for
  k ≤ 31) holds for any conforming binary32 implementation, but the CUDA
  claim is an inference, not a check.
* **G7 — scope.**  This is the arithmetic layer.  The end-to-end 506-step
  syscall byte-exactness (limb vs fp64 vs reference oracle, 0 fp64-tripwire
  hits) remains the example's own battery — re-verified green in this
  worktree alongside this proof run.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
    python analysis/interp_fp32limb/proof_limbs.py \
        --json analysis/interp_fp32limb/results/proof_limbs.json   # full, ~32 min
CUDA_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
    python analysis/interp_fp32limb/proof_limbs.py --quick          # smoke, ~15 s
```

Committed full run (post G1-G4/G5 fixes, 2026-11-13): **ALL 15 lemmas PASS,
99,576,252,605 checks** (~10^11; torch 2.10.0+cu128 CPU / numpy 2.2.6), wall
≈ 31 min, RSS peak 1.74 GB (chunked, array-native — no `.tolist()`).  The W
witnesses are **0-of-12 divergent** — every fork case (G1/G2/G3 shifts and
compares, G5 wide MUL) agrees limb == fp64 == c4; L11 censuses its 2,245
former-gap pairs (v < 0, n ≥ 32) and every one matches the ideal sign-fill.
Failures are reported verbatim and abort the run non-zero; nothing is ever
weakened to pass.
