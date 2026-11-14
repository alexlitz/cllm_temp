# INTERP_PROOF — a mechanized proof layer for the min-flop 12-op machine

`analysis/interp_proof.py` (this doc + `results/interp_proof.json` are its
artifacts). Subject: `analysis/interp_sae/minflop_machine.py` — the composed
§-construction machine (§591 SiLU add/sub, §593 SwiGLU mul + per-bit
products, §574 zero detector, §600 carry chain, §555 magic floor, §653
softmax1 log-sink reciprocal, §597 shift), the canonical interp substrate.

**What "proof" means here (honest scope).** This is the numerical-analysis
standard of machine-checked proof, not a Lean/Coq formalization: every
component is exhausted over its FULL input domain wherever enumerable; where
the operand-pair space is 2^64, the proof is compositional (each output is a
fixed sum of per-component terms whose dust is exhausted over the
component's full domain, plus an IEEE-754 rounding bound on the final sum);
the one transcendental component (§653) is exact in real arithmetic by
construction, with its fp64 error exhausted/measured and fed into a margin
lemma. Each lemma below names its method; `interp_proof.json` records the
counts. Float semantics: fp64, IEEE-754 round-to-nearest-even, torch CPU
ops (same as every committed run).

## fp32-limb (W-A6)

The fp32 16-bit-half **limb runtime** (`Fp32LimbFullISAVM`) is a different
arithmetic path with its own exactness lemmas: see
[`INTERP_FP32LIMB_PROOF.md`](INTERP_FP32LIMB_PROOF.md)
(`analysis/interp_fp32limb/proof_limbs.py`) — all 12 ops exact ∀ pairs, gaps
G1-G7 (SHR sign-fill, shift counts ≥ 2^16, signed-vs-unsigned CMP order,
JSR mask, the fp64 baseline's own wide-MUL inexactness, device boundary)
stated and witnessed.

## The lemmas

**L1 — exact SiLU linearity (P1).** `silu(x) == x` for every fp64 `x ≥ 36`
(σ(x) rounds to exactly 1.0 once `exp(−x) < 2⁻⁵³`, i.e. `x ≥ ⌈53·ln2⌉ = 37`;
boundary scanned to 128 against the analytic threshold), and `silu(x) ==
−0.0` exactly for `x ≤` the exp-underflow point (≈ −746) — which is why the
−SCALE neg-half units (arg ≤ −10⁶) are exactly dead, the arc's P1 finding.
*Method: threshold scan + analytic bound.* This makes every §591/§574/§593 unit exactly linear (or zero) on its
designed operating range — the reason the constructions are arithmetic, not
approximations.

**L2 — §591 byte columns (P2).** For every byte pair (u,v) ∈ 0..255² and
every column k: `h[add_bk]/S` rounds to exactly `u+v` and `h[sub_bk]/S` to
exactly `u+255−v`, with pre-snap dust (from the non-dyadic /255 lanes) ≤ 5.7e−14
(524,288 exhaustive cases). *Method: exhaustive 2¹⁶ per column, through the machine's own
weight rows.*

**L3 — §600 carry chain (P3).** The 4-step chain over snapped integer byte
sums is exact integer arithmetic in fp64 (every intermediate < 2⁵³), and
`addv + cout·2³² == a + b` identically. *Method: per-position exhaustion
over (byte, byte, carry) = 2¹⁶·2 per position; the four columns are
independent, so this covers all 2⁶⁴ operand pairs. Together with L2 this
PROVES ADD for every pair.*

**L4 — stream purity (P4).** The MLP writes only dims {52,53,54,57,59} and
attention only {40..49} — machine-checked from the weight matrices, no
sampling. Hence the bit lanes (24..39), operand images (12..15, 50, 51), op
one-hot (0..11) and the sink value (48) reach the readout EXACTLY as
embedded. *Method: matrix support.*

**L5 — image exactness (P5).** `a/2³²`, the signed image `aₛ/2³²`, and the
bit lanes are EXACT for every 32-bit value (all divisions by powers of two;
the two's-complement fold is one exact subtraction). *Method: exhausted
over all 2³² values in 2²⁴ chunks.* With L4 this proves LT, SHL, SHR and the
DIV operand path for every input.

**L6 — §593 bit products (P6).** `silu(S·b) + silu(−S·b) == S·b` exactly for
both bit values (S ≥ 36 by L1), so every per-bit product is the exact AND
and the dyadic place-value recombine (< 2³²) is exact. *Method: 2×2
exhaustion + L4/L5.* With the integer layer-2 ingest this PROVES AND, OR,
XOR for all 2⁶⁴ pairs.

**L7 — §593 half-product dust (P7).** For the three units ll/lh/hl, the
contribution in P-units equals the true half-product with dust bounded by
the EXHAUSTED maximum over all 2¹⁶ × 2¹⁶ half pairs (the machine's own
arg/gate computation replicated on its weight rows; silu exact by L1):
per-term dust ≤ 4.8e−7 (ll) / 0.03125 (lh, hl), sum + ≤ 2 final roundings at
ulp(2⁵⁰) = 2⁻³ gives total ≤ 0.3125 < 0.5 (2³² pairs per term, exhaustive). *Method: full outer-product exhaustion, 2³² pairs per
term.* This PROVES MUL for all 2⁶⁴ pairs: the integer snap always recovers
the true low-32 product.

**L8 — §574 zero detector (P8).** The triple's second difference is
`≈ 1.0 > ½` at d = 0 and exactly `±0.0` for every |d| ≥ 1 (each arg has
magnitude ≥ ZS·2³² ≫ 36, the L1-linear region; second difference of a
linear function is 0). *Method: verified at d = −64..64 + boundary/sign
patterns; linearity beyond is L1.* PROVES EQ for all pairs.

**L9 — §653 reciprocal (P9).** In REAL arithmetic `sinkval = 1/b` exactly:
`denom = exp(−mx)(1 + Σⱼ nibⱼ·16ʲ) = exp(−mx)·b` by the nibble
decomposition of b−1. In fp64 the relative error `ε_r = |r·b − 1|` is
≤ 2.11e−15, EXHAUSTED over every divisor b ∈ [1, 2³²) — 4,294,967,295
divisors, 0 exceptions (the `--full` run; wall 2,322 s).

**L10 — DIV/MOD margin (P10).** Given L9: `|qf − a/b| ≤ 2³²(ε_r + 3·2⁻⁵³) =
1.0e−5 ≪ 0.5` (at the measured ε_r; 20k worst-ε simulations, 0 escapes). The magic floor `((x−0.5)+2⁵²)−2⁵²` computes
round-to-nearest of `x−0.5` exactly in range (ulp(2⁵²) = 1), so the initial
q lands in {q−1, q, q+1}; the ±1 correctors compare `qi·b` vs `a` in exact
int64 arithmetic — and `qi·b ≤ a + b < 2³³` can NEVER overflow int64
(because the correctors only evaluate q within ±1 of a//b ≤ a/b).
*Method: margin arithmetic + 20k worst-ε spot simulation.* PROVES DIV and
MOD for all pairs with b ≥ 1 (the documented domain; b = 0 is outside the
sink's specification).

**L11 — SUB via the dim-53 bus.** Each sub column's dust is exhausted in L2;
the bus value is a 4-term sum of exact-after-snap integers with denominators
2³² (values ≤ 2³³), so the total dust ≤ Σ|dustₖ| + 3 roundings at
ulp(2³³) ≈ [bound] ≪ 0.5. Subsumed by the P2 artifact + this arithmetic —
PROVES SUB for all pairs. (Checked in P11 end-to-end.)

**P11 — end-to-end cross-check.** The composed machine on a fresh 200k
mixed battery (all 12 ops, uniform + adversarial): L-inf 0. The lemmas
prove this must hold; the check confirms the implementation is the lemmas'
subject.

## Optimizer passes (W-B)

The deployed optimizer passes (docs/OPTIMIZER.md) have their own proof layer
with the same standard: **[`INTERP_OPT_PROOF.md`](INTERP_OPT_PROOF.md)**
(`analysis/interp_optimizer/proof_passes.py`) — P3 magic-fold ∀ via a
re-exhausted ε_r + margin + Z3, MUL_LEAN ∀ 2⁶⁴, MEM_ORD exhaustive
latest-wins enumeration + Z3.

## Result table

| op | proof | lemmas |
|---|---|---|
| ADD | all 2⁶⁴ pairs | L1, L2, L3 |
| SUB | all 2⁶⁴ pairs | L1, L2, L11 (P11-checked) |
| MUL | all 2⁶⁴ pairs | L1, L7 (exhausted per-term dust) |
| AND/OR/XOR | all 2⁶⁴ pairs | L4, L5, L6 |
| EQ | all pairs | L1, L8 |
| LT | all pairs | L4, L5 |
| SHL/SHR | all pairs, imm clamped to [0,31] | L4, L5 |
| DIV/MOD | all pairs, b ≥ 1 | L9 (full/sampled), L10 |

Caveats, stated: (1) the fp64 op semantics are torch-CPU implementations —
the proof holds for exactly those (all committed results use them); (2)
DIV's L9 default run is sampled (2²⁴ + adversarial); run `--full` for the
complete 2³² divisor sweep; (3) this is mechanized numerical proof with
exhaustion + IEEE-754 ulp arithmetic, not a formal-verification-system
artifact.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python analysis/interp_proof.py          # ~20 min
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python analysis/interp_proof.py --full   # + the 2^32 divisor sweep
```

## Lean (W-Lean)

`analysis/interp_lean.lean` restates the **T1 integer composition layer**
(the same lemmas `interp_z3.py` proves by UNSAT) as Lean 4 **core-only**
symbolic theorems — no mathlib, zero `sorry`, zero `native_decide`; the
trusted automation is core `omega` (Presburger + literal div/mod), `simp`,
kernel `decide`, and explicit `Nat` rewriting.  Statements are over
`Nat`; where the SMT form uses signed `Int` subtraction/mod, the faithful
lift-by-2^32 reading is stated and both wrap regimes are proved.
`#print axioms` on every theorem lists only `[propext, Classical.choice,
Quot.sound]` (Lean's standard axioms — no `sorryAx`).

- **`byteAt` helpers** — `byteAt x k = x / 256^k % 256` with
  `byteAt_lt` (digits < 256), `byteAt_zero`, `byteAt_shift`
  (digit k of `x/256` is digit k+1 of `x`: positional-numeral coherence).
- **`ripple_spec` + `carry_chain` (§600)** — the n-column base-256
  ripple-carry chain over byte decompositions is exact for every n:
  assembled + final-carry · 256^n = a + b + c, carry ∈ {0,1}. At n = 4
  (256^4 = 2^32): the 4-byte chain assembles to exactly `(a+b) % 2^32`
  and the final carry IS the wrap bit `(a+b) / 2^32` (= 1 iff
  `a+b ≥ 2^32`), for every 32-bit pair — proved by induction on the
  digit count, instantiating the Z3 carry-chain certificate.
- **`twos_complement_sub` (§591)** — `a + (2^32 - 1 - b) + 1 ≡
  a - b (mod 2^32)` for every 32-bit pair, with the `no_wrap`
  (`= a - b` when b ≤ a) and `wrap` (`= 2^32 - (b-a) > 0` when a < b)
  regimes pinned.
- **`half_expand` + `mul_decompose_aux` + `mul_decompose` (§593)** —
  with `al = a % 2^16`, `ah = a / 2^16` (same for b):
  `al·bl + (al·bh + ah·bl)·2^16 ≡ a·b (mod 2^32)` for ALL a, b — the
  high half-product lands at weight 2^32 and vanishes. (Z3 splits this
  into the 16-bit block lemma + vanishing term; `mul_decompose_aux` is
  the same statement over an arbitrary split, so both are one lemma.)
- **`div_corrector_aux` + `div_corrector` (§555/L10)** — for every a and
  b ≥ 1, any candidate quotient within ±1 of `a/b` is repaired by the
  comparison corrector (`if qh·b > a then qh−1 else if (qh+1)·b ≤ a
  then qh+1 else qh`) to EXACTLY `a/b`, and `a − corr·b` is EXACTLY
  `a % b`.  This is the exact-arithmetic half of DIV/MOD; the margin
  half (initial q lands within ±1) is Z3's A2-conditional lemma.
- **`signed_lt`** — comparing the two's-complement images
  (`toSigned32`, case split at 2^31) equals the hardware signed compare:
  equal sign bits (a/2^31 = b/2^31) compare unsigned, and sign bit 1 vs 0
  always compares less.

Scope honesty: this wave covers the T1 *integer* lemmas listed above
(the coverage sheet's ADD/SUB/MUL/LT/DIV-corrector rows).  NOT yet in
Lean: the AND/OR/XOR bit-recombination, the 32 concrete-k SHL/SHR
bridges, the T2/T3 fp64 layers (IEEE-754 reasoning needs a float
formalization, not core `Nat`/`Int`), and the transcendental boundary.
(The fp64 layers were subsequently added: T2 + lanes in W-LeanFP below;
signed arithmetic, the DIV margin composition and the T3 SiLU columns in
W-Lean2 at the end of this document.)

Reproduce: `lean analysis/interp_lean.lean` (toolchain
`leanprover--lean4---v4.36.0-rc2`; if elan has no default toolchain
configured, call `~/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean`
directly).

## Lean fp64 layer (W-LeanFP)

`analysis/interp_lean_fp.lean` closes the "T2/T3 fp64 layers need a float
formalization" gap above with a **minimal IEEE-754 binary64 formalization
in Lean 4 core** (no mathlib — its float support is insufficient; zero
`sorry`, zero `native_decide`; trusted automation = `omega`, `simp`/`dsimp`,
kernel `decide` incl. `decide +kernel`, explicit `Nat` rewriting).  Compiles
clean with the real binary in ~19 s; `#print axioms` on every headline
theorem lists only `[propext, Classical.choice, Quot.sound]`.

**The model (scope, stated).** A nonneg binary64 magnitude is a `Nat` at
scale 2^-1074 (the subnormal quantum): `n` denotes `n·2^-1074`, so "1" is
2^1074, "0.5" is 2^1073, "2^52" is 2^1126.  `ulpOf n = 2^(log2 n − 52)`
(truncating `Nat` subtraction makes the grid 1 below 2^52 — which IS the
IEEE subnormal grid, so **subnormals and zero are covered exactly**, for
free).  `IsFp n := ulpOf n ∣ n` (representable).  `rneRat N D` is the
nearest integer to the exact rational `N/D`, ties to even; `flRat N D =
rneRat N (D·ulp)·ulp` is RNE of `N/D` to the grid of its binade — this
models every correctly-rounded IEEE op on nonneg operands whose exact
result is `N/D` (`fl(a+b) = flRat (a+b) 1`, `fl(a·b) = flRat (a·b) 2^1074`,
`fl(a/b) = flRat (a·2^1074) b`); `fl n = flRat n 1`.  Reals are not in core,
so there is no real-number embedding: "the exact value" is always carried
as a dyadic `Nat` or a rational pair.  A bit-level `Fp64` structure
(sign / 11-bit biased exponent / 52-bit mantissa, `bits < 2^64`) is bridged
to the model by `mag`, with `Fp64.mag_isFp` (every encoding's magnitude is
`IsFp`) and `Fp64.ofMag_mag` (every `IsFp n < 2^2098` is some encoding's
magnitude): the model's representable set is exactly the finite binary64
magnitudes.  **Not modelled**: signs of arithmetic results (all lemmas are
over magnitudes; RNE is sign-symmetric but this is a scope limit), overflow
to ∞ (the model keeps rounding above 2^1024; everything here is < 2^52·255),
NaN.

**Model fidelity is an external check, not a theorem.** Lean cannot certify
that `flRat` IS the hardware's rounding; `analysis/interp_lean_fp_check.py`
re-implements the model in Python ints and compares it bit-for-bit with
numpy float64 (`interp_sae/results/interp_lean_fp_check.json`): all 256 + 16
lane quotients and products, the magic floor on 80,812 cases (20,524 exact
ties, binade edges), and +, −, ×, ÷ on ~100k random normal and subnormal
operands incl. 2,000 constructed exact ties — 0 mismatches.  This is the
only thing the Lean theorems depend on OUTSIDE Lean, and it is a
definition-fidelity check, not a proof step (no Lean theorem has a
hypothesis discharged by it).

**Inventory — fully proved (symbolic, ∀, no finite case split):**

- `rneRat_exact` (round of an integer is the identity), `rneRat_err` (the
  generic half-unit bound `|rne·D − N| ≤ D/2`), `rneRat_of_lt_half` /
  `rneRat_of_gt_half` / `rneRat_near` (within half a unit of `m` on either
  side → rounds to `m`), `rneRat_add_mul` (adding an even multiple of the
  unit commutes with RNE: tie parity preserved), `rneRat_le`.
- `fl_exact` — **rounding fact 1**: `IsFp n → fl n = n`.
- `fl_near_same_binade` — **rounding fact 2** (textbook form): `v` in `r`'s
  binade, `|v − r| < ulp/2` → `fl v = r`.  `fl_near` — the position-free
  form: `|v − r| < ulp(r)/4` → `fl v = r` (quarter because when `r = 2^L`
  and `v < r`, `v` sits in the finer binade below).  `fl_of_nearFp` — the
  sharp disjunction of the two (`NearFp`, decidable).
- `flRat_err` — generic `|flRat N D − N/D| ≤ ulp/2`.
- `isFp_of_dvd_pow` (a multiple of 2^k below 2^(k+53) is representable),
  `Fp64.mag_isFp`, `Fp64.mag_lt`, `Fp64.ofMag_mag`, `Fp64.bits_lt`.
- **§555 magic floor (mirrors `interp_z3` T2, which Z3 proved in its
  IEEE-754 theory):** `magic_floor` — for every representable `x ∈ [1, 2^51)`,
  `fl(fl(fl(x − 0.5) + 2^52) − 2^52) = roundToIntegral(RNE, fl(x − 0.5))`
  (`rti`), via `half_sub_exact` (`x − 0.5` is exact), `magic_floor_step`
  (`fl(y + 2^52) = rti y + 2^52`: the `+2^52` lands in the grid-1 binade
  and `rneRat_add_mul` keeps the even-tie parity), and `isFp_of_dvd_pow`
  (the final `−2^52` is exact).  `magic_floor_fp64` restates it for a
  bit-level `Fp64` encoding.
- `lane_roundtrip_of_near` — for any `c ∈ [1, 2^53)` and ANY `q` with
  `NearFp (den·q) c`: `fl(den·q) = c`.

**Inventory — fully proved, symbolic lemma + kernel-decided finite
hypothesis (NOT externally layered):** `byte_lane_roundtrip` —
`fl(255·fl(c/255)) = c` for every `c ∈ [0, 255]` (the L2/P2 lane fact) —
and `nib_lane_roundtrip` (`fl(15·fl(c/15)) = c`, `c ∈ [0, 15]`).  The
nearness hypothesis `byte_lane_near` / `nib_lane_near` is discharged INSIDE
Lean by `decide +kernel` (kernel GMP evaluation of the model's 255 / 15
quotients at scale 2^1074; ~10 s), so the round-trip theorems carry no
external hypothesis.  Why it cannot be derived symbolically: the generic
`flRat_err` bound gives `|255·q − c| ≤ 255·ulp(c/255)/2 ≈ 2^-46`, far above
the half ulp of small `c` (2^-53 at `c = 1`); the actual quotients satisfy
nearness only through the binary structure of 1/255 and 1/15, and tightly
— the companion check measures max `|255·q − c| = 0.9922` of a half ulp,
112/255 lanes exceed the quarter ulp, and `c = 1` falls BELOW its binade
(`255·fl(1/255) = 1 − 2^-56`), which is exactly why `NearFp` is the
half-ulp/quarter-ulp disjunction.  (The brief allowed a hypothesis-layered
form verified in Python; it was not needed — the Python artifact's role is
model fidelity only.)

**Inventory — hypothesis-layered on external verification:** none.

**Inventory — not attempted:** signed operands / `−0.0`; overflow, ∞, NaN;
the DIV margin composition (L10's `|qf − a/b| < ½` depends on the
transcendental A2 sinkval bound — the same boundary as Z3's T3); the T3
SiLU-column lemmas (A1); any statement that the torch ops ARE `flRat`
(that is the companion check's job, by construction unprovable in Lean).
(Of these, signed operands / `−0.0`, the DIV margin composition and the
T3 SiLU columns are closed by W-Lean2, "Lean extension" at the end of this
document; overflow/∞/NaN and the torch-ops-ARE-`flRat` statement remain
out of scope by construction.)

Reproduce: `~/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean
analysis/interp_lean_fp.lean` (~19 s) and
`python analysis/interp_lean_fp_check.py` (~3 s, numpy only).

## fp columns in Z3, second attempt (W-Z3FP)

`analysis/interp_z3_fp2.py` → `analysis/interp_sae/results/interp_z3_fp2.json`
(`interp_z3.py` untouched). Subject: the three **T3 fp64 column lemmas**
that `interp_z3.py` states in Z3's IEEE-754 theory and TIMES OUT on
(240 s, default solver): for every byte pair (u,v), with xᵤ = fl(u/255),
C = 255e6, S = 1e6, under axiom A1 (silu(x) = x for x ≥ 36, silu(0) = 0;
exhausted in L1):

- **add-col** `|fl(silu(fl(fl(C·xᵤ) + fl(C·xᵥ))) / S) − (u+v)| < 0.1`
- **sub-col** `|fl(silu(fl(fl(fl(C·xᵤ) + fl(−C·xᵥ)) + C)) / S) − (u+255−v)| < 0.1`
- **mul-half** `|fl(fl(silu(fl(C·xᵤ)) · fl(255·xᵥ)) / S) − u·v| < 1e-3`

**Verdict: all three PROVEN (22/22 lemmas unsat, wall 2,243 s, Z3 5.4.1,
one CPU thread, peak RSS < 1 GB).** Each column ends in a `CHAIN` lemma
whose conclusion is interp_z3's statement verbatim except that u, v are
`BitVec(8)` instead of `Int` with 0 ≤ u,v ≤ 255 (the identical domain, as
a sort — Z3's fpa2bv/SAT path handles BV→FP conversion; the Int↔BV bridge
forces the SMT core).

**What closed it: decomposition (primary); one bare SAT pipeline also
closes the single query (secondary, portfolio below).** The single
query asks the bit-blasted SAT instance to reason about four chained
roundings (÷255, ×255e6, +, ÷1e6) with a free 53-bit mantissa at every
intermediate; the default solver, the `qffp` tactic and the original Int
encoding never finish it within 20 min. In
`interp_z3_fp2.py` every rounding step is its own lemma over a FRESH fp64
constant standing for the previous result, constrained by EXACTLY the
previous lemma's conclusion — the same Python function (`lane_up_concl`,
`sum_concl`, `sub1_concl`, `sub2_concl`, `prod_concl`) builds a lemma's
conclusion and the next lemma's hypothesis, so the chaining is syntactic.
With the intermediate pinned to an interval of a few ulps, bit-blasting
ONE fp operation is cheap — including `fpDiv` with a free numerator, the
step expected to be the wall. The `CHAIN` lemma then asserts the ground
instances of every step on the ACTUAL chain terms plus the negated
original claim; Z3 refutes it by unit propagation (0.0 s) — modus ponens
checked by the solver on the real terms, no abstraction. The step times
(committed run, `qffp` tactic unless noted):

| step | ADD | SUB | MUL (half) |
|---|---|---|---|
| 1 lane | lane-up: `|fl(C·fl(u/255)) − u·1e6| ≤ 2⁻²⁵`, u=0 → +0 (10.9 s) | lane-neg: `|fl(−C·fl(v/255)) + v·1e6| ≤ 2⁻²⁵`, v=255 → −C, v=0 → −0 (15.9 s) | gate round-trip `fl(255·fl(v/255)) == v` EXACT (11.2 s) |
| 2 | sum: free tᵤ,tᵥ ⊢ `|fl(tᵤ+tᵥ) − (u+v)·1e6| ≤ 2⁻²³`, u=v=0 → +0 (270.5 s) | sum1: free tᵤ,tₙ ⊢ `|fl(tᵤ+tₙ) − (u−v)·1e6| ≤ 2⁻²³`, (0,255) → −C (584.0 s) | bridge: free tᵤ ⊢ tᵤ = +0 ∨ tᵤ ≥ 36 (0.3 s) |
| 3 | bridge: free s ⊢ s = +0 ∨ s ≥ 36 (0.4 s) | sum2: free s₁ ⊢ `|fl(s₁+C) − (u+255−v)·1e6| ≤ 2⁻²²`, (0,255) → +0 (213.9 s) | prod: free tᵤ ⊢ `|fl(tᵤ·v) − u·v·1e6| ≤ 2⁻¹⁶` (224.7 s) |
| 4 | div: free s ⊢ `|fl(s/S) − (u+v)| < 0.1` (190.9 s) | bridge (0.3 s); div: free s ⊢ `|fl(s/S) − (u+255−v)| < 0.1` (134.8 s) | div: free p ⊢ `|fl(p/S) − u·v| < 1e-3` (584.0 s) |
| 5 silu-elim [A1] | (s = +0 ∨ s ≥ 36) → silu(s) = s, default solver, quantifier instantiation (0.0 s) | same (0.0 s) | same on tᵤ (0.0 s) |
| 6 compose | silu(s) = s ∧ bnd(fl(s/S)) → bnd(fl(silu(s)/S)) on the real fpDiv terms (0.2 s) | same (0.2 s) | + gate equality g = v (0.4 s) |
| CHAIN | interp_z3 add-col (0.0 s) | interp_z3 sub-col (0.0 s) | interp_z3 mul-half (0.0 s) |

Bound discipline: the lane bound 2⁻²⁵ covers the measured maximum 2⁻²⁶
(exactly 1 ulp at 7 of the 256 bytes, the L2 "dust"); each ε (2⁻²⁵, 2⁻²³,
2⁻²², 2⁻¹⁶) is exactly representable at EVERY centre of its domain
(checked statically in `main()`, 2¹⁶ cases), so `within(x, c, ε)` reads
literally as c−ε ≤ x ≤ c+ε, and all are ≪ the 0.1·S / 1e-3·S margins.
Zero-exactness is carried explicitly (u=v=0 → s = +0; u=0, v=255 → s = +0)
because an interval abstraction alone would lose it and A1 needs exactly
+0 or ≥ 36. A1 is used in ONE place per column (the silu-elim lemma).

Non-vacuity (`--sanity`, recorded in the JSON): every step lemma's
hypothesis set is SATISFIABLE (so no lemma is proven from a contradictory
pin), and the deliberately FALSE variant — lane bound tightened to 2⁻²⁷,
below the 1-ulp dust — comes back SAT with the counterexample u = 133,
where Python fp64 confirms fl(C·fl(133/255)) − 133e6 = 2⁻²⁶. The solver
is tracking the rounding, not refuting vacuously.

**Portfolio on the UNDECOMPOSED lemmas (`--portfolio`; every
observation is kept, append-only, in `interp_z3_fp2_portfolio_*.json`
with the host load it ran under — Z3's timeout is wall-clock).**

| config (encoding / solver), budget | host load | add-col | sub-col | mul-half |
|---|---|---|---|---|
| orig-int (interp_z3 verbatim: Int u,v, silu UF + A1) / default, 1200 s | 3-5 solver procs | unknown 1200.7 s | unknown 1200.6 s | unknown 1200.8 s |
| orig-int / default, 1200 s (re-run) | idle (2 procs) | unknown 1200.3 s | — | — |
| bv8-linear (u,v BV8, silu := id) / `qffp` tactic, 1200 s | 3-5 procs | unknown 1200.7 s | unknown 1200.7 s | unknown 1200.7 s |
| bv8-linear / `qffp`, 1200 s (re-run) | idle (2 procs) | unknown 1200.3 s | — | — |
| bv8-uf (u,v BV8, silu UF + A1) / default, 900 s | 3-5 procs | unknown 900.4 s | unknown 900.7 s | unknown 900.7 s |
| bv8-linear / `smt` core tactic, 600 s | 5 procs | unknown 600.2 s | unknown 600.2 s | unknown 600.2 s |
| bv8-linear / explicit `simplify→propagate-values→fpa2bv→simplify→bit-blast→sat`, 600 s | 5 procs | unknown 600.2 s | unknown 600.2 s | **unsat 570.2 s** |
| same pipeline, 1200 s | idle (2 procs) | **unsat 401.4 s** | **unsat 473.6 s** | — |
| same pipeline, 600 s (re-run) | idle (2 procs) | **unsat 420.4 s** | **unsat 483.0 s** | — |

Tactic verdict, stated exactly: the bare `fpa2bv → bit-blast → sat`
pipeline (NOT the packaged `qffp` tactic) closes all three undecomposed
lemmas in their linear-region form in 400-570 s on an idle host; the
same two add/sub queries timed out at 600 s when five solver processes
shared the host (the wall-clock timeout, not the solver — the idle
re-runs reproduce the proofs under the same budget). `qffp` and the
original Int encoding do NOT close add-col in 20 min even on the idle
host, so those two walls are real: the Int↔BV bridge / SMT-core path,
and `qffp`'s extra preprocessing on this instance. (The `bv8-linear`
form replaces silu by the identity — valid under A1 + bridge — so these
attempts isolate the fp rounding chain itself.) The decomposition is
the robust certificate: every step is a far smaller SAT instance
(≤ 584 s each under 3-process load), auditable step by step, and
independent of pipeline choice.

Honest scope: (i) the only statement change is the u,v sort (Int → BV8);
(ii) the fp model is interp_z3's — each product rounded separately, then
the sum, then `fpDiv` by S (the machine's ADD snap is `.div(SCALE)`; the
MUL path's /S is a `W_down` multiply by fl((1/S)·pv/2³²) in
`minflop_machine.py`, so the mul-half lemma is interp_z3's statement,
proven as stated); (iii) these are solver certificates (UNSAT), not
proof objects — same standard as the rest of the Z3 layer.

Reproduce: `PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python
analysis/interp_z3_fp2.py` (~40 min, CPU); portfolio:
`python analysis/interp_z3_fp2.py --portfolio --budget 1200`.

## solver-limited entries, second attempt (W-Z3R)

`analysis/interp_z3_r2.py` → `analysis/interp_sae/results/interp_z3_r2.json`
(`interp_z3.py` untouched).  Subject: the three entries `interp_z3.py` t1()
left solver-limited, re-encoded per the W-Z3FP lesson — Int↔BV bridges and
the SMT core are the wall; pure-BV statements (and, for the multiplier,
Int-side composition algebra) are not.  Method: validity by UNSAT; every
attempt (verdict, wall time, host load) recorded append-only in the JSON;
every family carries a deliberate FALSE variant that must come back SAT.

**1. shr — CLOSED, all 32 shift amounts.**  The original encoding computes
floor(signed/2^k) in Int (magnitude + ceil correction), wraps in Int, and
compares to `BV2Int(Int2BV(ai,32) >> k)` — three Int↔BV bridges per query.
CONTROL (the original encoding re-run verbatim, 90 s/lemma): k=0 PROVEN
(0.1 s), k=1..16 all unknown (90 s each), k=17 PROVEN 79.9 s, k=24 17.6 s,
k=31 0.2 s — the committed run's boundary (k ≥ 17 closes, small quotients;
k ≤ 16 does not) reproduced per-k.  The pure-BV statement of the same fact:

    Extract(31,0, SignExt(32,A) >>a k)  ==  A >>a k          (shr-wrap[k])

SMT-LIB defines `bvashr` as floor-division by 2^shift on the two's
complement value, so the wide (BV64) ashr IS floor(signed/2^k) and the
Extract IS the "+wrap" (mod-2^32 truncation) — the two statements are
equivalent BY CONSTRUCTION, and each side's reasoning is discharged in its
home theory:

- `shr-floor-char[k]` (BV64): q = s >>a k satisfies 2^k·q ≤ₛ s <ₛ 2^k·(q+1)
  — the floor characterization of `bvashr` itself, in pure BV;
- `shr-floor-unique[k]`: that sandwich has at most one q (guarded with
  `BVMulNoOverflow/Underflow` — UNguarded, the wrapping BV64 products admit
  spurious sandwiches and the harness caught the first draft SAT);
- `int-ceil[k]` + `int-neg-floor[k]` (pure Int, no BV): the machine's
  magnitude/correction formula equals floor on the negative side,
  `−If(mag%2^k==0, mag/2^k, mag/2^k+1) == (−mag)/2^k` (z3 Int div is floor
  for positive divisors), and the correction term is the ceil identity.

**32/32 shr-wrap[k] — including all 17 that were open (k=0..16) — prove in
≤ 0.1 s each on the DEFAULT solver** (plus 32 floor-char + 32 unique + 62
Int-side lemmas, likewise ≤ 0.1 s).  The wall was the encoding, not the
mathematics.  Sanity: shr-wrap[k=16] against LOGICAL shift comes back SAT
with a negative-A counterexample, as it must.

**2. lt — CLOSED.**  The Lean `signed_lt` sign decomposition in PURE BV (no
Int bridge), against THREE independent signed-compare oracles:

    Or(And(sa==sb, bvult(A,B)), And(sa!=sb, sa==1))  ==  bvslt(A,B)

with (i) z3's own `bvslt` (the term PARSED from SMT-LIB text, so the oracle
is independent of z3py's operator construction — see the trap note), (ii)
the flip-MSB construction (invert bit 31 of both, then unsigned compare),
(iii) the 33-bit subtract (bit 32 of `sext₁(A)−sext₁(B)`, the true
difference's sign).  All three lemmas + both oracle cross-checks:
UNSAT, 0.0 s each.  TRAP NOTE (documented in interp_z3.py's comment,
re-confirmed here): on BitVec args z3py's `A < B`/`A <= B` build bvslt/
bvsle (SIGNED, AST kind 0x416) while `z3.ULT/ULE` are the unsigned ones —
the two print identically as `A < B`.  Sanity: the WRONG oracle this wave's
first draft used — sign-extend both operands and compare UNSIGNED — comes
back SAT (it maps negatives ABOVE positives); counterexample recorded.  The
earlier Int-bridge encoding (`interp_z3.py` §6) was the obstacle, exactly as
its comment predicted ("do not re-add this lemma without a pure-BV oracle").

**3. mul-32x32 (the ZW3b class) — frontier charted precisely; the monolithic
blast remains open at 32 bits; coverage is complete without it.**

- **Erratum found in interp_z3.py's `mul-vanish`** (`analysis/interp_z3.py`
  lines 106-107): the NAME says `(ah*bh) << 32 == 0` but the BODY shifts by
  16 — and the encoded statement is FALSE: re-run VERBATIM it returns SAT in
  0.7 s with counterexample A=0xFFFF0000, B=0x00010000 (ah·bh=65535,
  <<16 = 0xFFFF0000 ≠ 0).  The intended fact is true and trivial: the two
  corrected forms — `(ah*bh) <<u 32 == 0` in BV32 (SMT-LIB bvshl: shift ≥
  width → 0; the form `proof_deployed.py` T1c already used) and
  `Extract(31,0, ZeroExt32(ah·bh) << 32) == 0` in BV64 — both prove in 0.0 s.
  (The erratum is harmless to every committed claim: mul-block[16] + the
  corrected vanishing + L7 carry the MUL coverage.)
- **Karatsuba-shaped decomposition, closed:** `blk8` (8-bit operands, 4-bit
  halves — one level below interp_z3's blk16) 0.2 s; the SPLIT ALGEBRA in
  pure Int with abstract pinned block products — 16-bit split
  (`(al+2^16·ah)·(bl+2^16·bh) ≡ Pll + 2^16·(Plh+Phl) mod 2^32`, pins
  `Pij := ai·bj`) and byte split (16 pins, the 10 surviving i+j ≤ 3 terms) —
  0.0 s and 0.2 s; `bridge8` — the BV block multiplier equals the Int block
  product, `BV2Int(ZeroExt24(x8)·ZeroExt24(y8)) == xi·yi` with
  `xi=BV2Int(x8)` — 0.0 s (the one Int↔BV meeting point, 8 bits wide, is
  cheap; it is the 32-bit-wide bridge that is the wall).  Sanity: blk8 with
  the wrong shift and compose-int with a wrong pin both SAT.
- **The monolithic width ladder** (`mono[w]`: the half-split composed
  expression == the monolithic `A*B` product, all BV): 8 bits 0.2-0.3 s,
  12 bits 77.6-91.7 s (default and bare bit-blast pipeline), 16 bits
  UNKNOWN at 300 s (interp_z3 encoding re-run), 600 s default and 600 s
  bare — i.e. the 16-bit instance (interp_z3's committed `mul-block[16]`,
  budget 300 s) sits exactly ON the solver cliff: it closed in the committed
  run, and does not re-close under today's host load (load 100-230 during
  these attempts; z3's timeout is wall-clock; two seed-varied bare-pipeline
  retries, sat.random_seed 7/42 at 900 s under load ~100, also time out —
  the committed close was the lucky edge of the cliff, not a robust width).
  20 and 24 bits: unknown at
  600 s under both pipelines; 28 bits: unknown at 900 s under both; 32
  bits: unknown at 1500 s (bare pipeline), 1500 s (default), 900 s
  (`qffpbv`), 602 s (`qfbv`).  Nothing at ≥ 16 bits closes today; the
  frontier is a WIDTH cliff at 12 < w ≤ 16 for z3 5.4.1 single-threaded —
  the classic hard-SAT multiplier-equivalence class (CDCL has no short
  resolution proofs for structurally different multipliers; the W-Z3FP
  portfolio's bare-pipeline trick does NOT help here because there is no
  rounding chain to decompose — both circuits are exact).
- **Why the residual is purely cosmetic:** the machine's MUL coverage needs
  exactly (a) each fp half-product term exact (L7, exhausted 2^32 outer
  products, dust 0.0), (b) the integer recombine ≡ a·b mod 2^32 — which is
  the SPLIT ALGEBRA (pure Int, 0.0 s here; also Lean `mul_decompose`,
  machine-checked, and `proof_deployed` T1c), plus (c) the vanishing hh
  term (corrected form, 0.0 s).  The monolithic 32×32 BV blast asks the
  SAT solver to re-derive (b)+(c) structurally through two full multiplier
  circuits — the one statement with no solver-independent coverage role.

**Final table** (all attempts in `interp_z3_r2.json`; times are wall-clock
under host load 100-260 — load recorded per attempt):

| entry | encoding | pipeline | verdict | time |
|---|---|---|---|---|
| shr-wrap[k=0..31] | pure BV (BV64 ashr + truncate vs BV32 ashr) | default | 32/32 PROVEN | ≤0.1 s each |
| shr-floor-char[k=0..31] | pure BV64 | default | 32/32 PROVEN | ≤0.1 s each |
| shr-floor-unique[k=0..31] | pure BV64 + no-overflow guards | default | 32/32 PROVEN | 0.1 s each |
| int-ceil / int-neg-floor[k=1..31] | pure Int | default | 62/62 PROVEN | 0.0 s each |
| shr-orig CONTROL k=0 | Int floor-div + BV2Int bridge (interp_z3 verbatim) | default | PROVEN | 0.1 s |
| shr-orig CONTROL k=1..16 | same | default | 16× unknown | 90 s each |
| shr-orig CONTROL k=17 / 24 / 31 | same | default | PROVEN | 79.9 / 17.6 / 0.2 s |
| lt decomp == bvslt (native, parsed SMT-LIB) | pure BV | default | PROVEN | 0.0 s |
| lt decomp == flip-MSB unsigned compare | pure BV | default | PROVEN | 0.0 s |
| lt decomp == 33-bit subtract sign | pure BV | default | PROVEN | 0.0 s |
| lt oracle cross-checks (2) | pure BV | default | 2/2 PROVEN | 0.0 s |
| mul blk8 (8-bit operands, 4-bit halves) | pure BV | default | PROVEN | 0.2 s |
| mul blk16 (= mono16; interp_z3 mul-block[16] restated) | pure BV | default | unknown | 300 s (budget) |
| mul vanish-orig VERBATIM (interp_z3 body) | pure BV | default | **SAT — ERRATUM** (counterexample recorded) | 0.7 s |
| mul vanish-fix (overshoot / BV64) ×2 | pure BV | default | 2/2 PROVEN | 0.0 s |
| mul compose-int (16-split; byte-split) | pure Int, abstract pins | default | 2/2 PROVEN | 0.0 / 0.2 s |
| mul bridge8 (BV block mult == Int product) | BV+Int bridge, 8-bit | default | PROVEN | 0.0 s |
| mul mono8 / mono12 | pure BV | default + bare | 4/4 PROVEN | 0.2-91.7 s |
| mul mono16 | pure BV | default + bare | unknown ×2 | 600 s each |
| mul mono16 seed probes | pure BV | bare + sat.random_seed 7 / 42 | 2× unknown | 900 s each (load ~100) |
| mul mono20 / mono24 | pure BV | default + bare | 4× unknown | 600 s each |
| mul mono28 | pure BV | default + bare | 2× unknown | 900 s each |
| mul mono32 (the ZW3b class) | pure BV | bare / default / qffpbv / qfbv | 4× unknown | 1500 / 1500 / 900 / 602 s |
| sanities (shr-vs-lshr, wrong lt oracle, wrong blk8 shift, wrong compose pin) | — | default | 4/4 SAT as expected | ≤0.4 s |

Tally: 290 attempt records in `interp_z3_r2.json`, 259 met expectation —
the 31 exceptions are exactly the 16 original-encoding shr controls (k =
1..16) and the 15 monolithic-ladder/mono32/blk16 unknowns recorded verbatim
above; peak solver-process RSS 172 MB.

Honest scope: (i) solver certificates (UNSAT/SAT), not proof objects — same
standard as the rest of the Z3 layer; (ii) the mono-ladder timings are
upper bounds under load — proofs that close under load 100-260 close at
least as fast idle, and the five observed timeouts at 16 bits (300 s
re-run, 600 s × 2 pipelines, 900 s × 2 seeds) are the committed-run vs
today contrast noted above; (iii) the pure-BV shr
statement's equivalence to interp_z3's Int statement is by construction
(SMT-LIB bvashr/floor semantics + BV2Int bijection), witnessed by the
floor-characterization and uniqueness lemmas on the BV side and the
ceil/neg-floor lemmas on the Int side — the two theories are never bridged
inside one query.

Reproduce (CPU, one solver thread per process):
`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 python analysis/interp_z3_r2.py`
(fast stages ~6 min incl. the 300 s blk16 attempt);
`--only shr-control --control-budget 90` (~30 min);
`--only mul-ladder` (~70 min at the caps);
`--only mul-mono32 --mono32-budget 1500` (~75 min);
`--only mul16-seed` (~30 min).

## Lean extension (W-Lean2)

`analysis/interp_lean2.lean` extends the Lean layer in the three directions
the two earlier waves left as "not attempted": **signed binary64
arithmetic**, the **DIV/MOD margin composition**, and the **T3 SiLU
columns under A1**.  Core only (no mathlib), zero `sorry`, zero
`native_decide`, zero compiler warnings; trusted automation = `omega`,
`simp`/`dsimp`, kernel `decide`, explicit `Nat`/`Int` rewriting.  It
`import`s `interp_lean` (`toSigned32`, `divCorrector`, `div_corrector`,
`signed_lt`) and `interp_lean_fp` (`rneRat`/`flRat`/`fl`, `IsFp`, `ulpOf`,
`Fp64`, `rti`, `laneQ`), so the two companions are compiled to `.olean`
first; `analysis/interp_lean_build.sh` does exactly that (scratch dir
`/tmp/c4_lean_olean`, nothing written into the repo) and runs all three
files in ~14 s wall.  `#print axioms` on every headline theorem lists only
`[propext, Classical.choice, Quot.sound]` (several list a subset).  80
theorems in total: **73 fully proved, 7 hypothesis-layered** (3 on H_L10,
4 on A1), inventory below.

**The signed model.** `SFp` = sign bit + magnitude, the magnitude being a
W-LeanFP `Nat` at scale 2^-1074.  IEEE-style signed zero: `+0 = ⟨false,0⟩`
and `−0 = ⟨true,0⟩` are distinct values, `toInt` maps both to 0, and
compare (`lt`/`eq`) goes through `toInt`, so `−0 = +0` and neither is
`< 0`.  Every operation is "round the exact signed result" — RNE is
sign-symmetric, so the magnitude is `fl |exact|` and the sign is the exact
sign — with the IEEE RNE zero-sign rules: an exact-zero sum is `−0` iff
both addends are `−0` (`x − x = +0`, `(−0)+(−0) = −0`, `(−0)+(+0) = +0`),
a product's sign is the XOR even for zeros (`(−C)·(+0) = −0`), and
`roundToIntegral` preserves the sign (`rti(−0.5) = −0`).  All of these are
pinned as theorems (`sub_self`, `add_negZero_*`, `mul_neg_posZero`,
`lane_neg_zero`, `magicQ_lt_half`).  **Not modelled:** overflow to ∞ and
NaN (every value in the constructions is < 2^52·2^28); model fidelity for
the signed ops is not separately re-checked in Python (the magnitude path
IS the W-LeanFP `fl` that `interp_lean_fp_check.py` certifies; the sign
rules are the IEEE text).

**Inventory — fully proved (symbolic, ∀, no external hypothesis), 73:**

- *Rounding facts added to the nonneg model (19):* `rneRat_ge`,
  `rneRat_cancel` / `flRat_cancel` (RNE is scale-invariant), `fmul_const`
  (× an exactly-representable integer constant `c` is `fl(c·x)`),
  `fdiv_const` (÷ an integer constant `M` is `flRat x M`), `flRat_exact`
  (a representable exact rational rounds to itself), `rneRat_zero` /
  `flRat_zero` / `fl_zero`, `fl_err` (`|fl n − n| ≤ ulp/2`),
  `ulpOf_le_of_lt` (ulp bound from a binade bound), `fl_pos`,
  `fl_le_pow2` (rounding never crosses a power of two), **`fl_le_of_le_fp`**
  (monotonicity against a representable upper bound), `isFp_int`,
  `isFp_pow2`, `fl_int`, `rti_int`, `rti_half` (`rti 0.5 = 0`, tie to
  even).
- *Signed algebra and signed-zero semantics (24):* `toInt_pos/neg/mk`,
  `add_comm`, the seven `±0` theorems, `sub_self`, `mul_neg_posZero`,
  **`mul_neg_left`** (sign symmetry of the rounded product), `round_ofNat`
  / `round_negNat`, the five sign-pattern lemmas for `add`
  (`add_pos_pos`, `add_pos_neg_ge/lt`, `add_neg_pos_ge/lt`),
  `toInt_round_neg_iff`, **`sub_toInt_neg_iff`** — the machine's
  `(x − y) < 0` test decides `toInt x < toInt y` for ANY signed pair with
  no exactness hypothesis (the sign of a rounded nonzero difference is the
  exact sign, and `fl` of a positive magnitude is positive).
- *Two's-complement image fold on the Fp64 encoding, §L5 (10):*
  `ofNat32` (the fp64 encoding of a 32-bit word, via `Fp64.ofMag`),
  `fold32` = the machine's `where(a ≥ 2^31, fl(a − 2^32), a)`;
  `fold32_eq` (closed form: sign bit = bit 31, magnitude =
  `|toSigned32 a|`; the fp64 subtraction is exact), **`fold32_toInt`**
  (`toInt (fold32 a) = toSigned32 a · 2^1074` for every 32-bit `a`),
  `fold32_sign`, `fold32_mag`, `fold32_mag_lt`, `toFp64` + `toFp64_bits_sign`
  (bit 63 of a re-encoded value is its sign), **`fold32_bits_sign`** (over
  the 64-bit pattern: the folded encoding's IEEE sign bit is bit 31 of
  `a`).
- *Signed compare (4):* **`fold32_lt_iff`** (the `SFp` order on the folds
  is `toSigned32` order), **`fold32_lt_hw`** (composed with interp_lean's
  `signed_lt`: the hardware sign-bit-then-unsigned predicate), `img32` +
  `img32_toInt` (the actual dims-50/51 images `a_s/2^32` are EXACT:
  `toSigned32 a · 2^1042`), **`machine_lt`** (the machine's
  `(asign − bsign) < 0` on the images is the two's-complement compare).
- *§591 negative-lane products (3):* `lane_pos`, **`lane_neg`**
  (`fl(−C·fl(v/255)) = −fl(C·fl(v/255))` exactly: same magnitude, sign bit
  set), `lane_neg_zero` (`(−C)·(+0) = −0`).
- *DIV chain in the signed model (8):* `magic_floor_step'` /
  `half_sub_exact'` (W-LeanFP's magic floor with its lower bound relaxed to
  0 / 0.5), `isFp_rti`, `neg_pos_eq`, `magicQ` = the machine's
  `rti(((qf − 0.5) + 2^52) − 2^52)` with every op signed RNE;
  `magicQ_ge_half` (for `qf ≥ ½` it is the nonneg §555 floor
  `rti(qf − ½)`), `magicQ_spec_ge`, **`magicQ_lt_half`** (for `qf < ½` the
  intermediate `fl(qf − 0.5)` is NEGATIVE, `+2^52` lands on `2^52 − ½` or
  `2^52`, `−2^52` gives exactly `−½` or `+0`, `rti` maps both to a zero —
  `−0` or `+0` — so the integer is 0), **`machineQ_spec`** (for EVERY
  representable `qf < 2^51` the chain's value is nonneg and exactly the
  integer `machineQ qf` — the int64 cast is exact — and that integer
  satisfies the round property `qi ≤ qf ≤ qi + 1`).
- *SiLU-column scaffolding (5):* `div_pos_S`, **`lane_bound`** (the
  symbolic form of the interp_z3_fp2 "lane-up" step:
  `|255·fl(u/255) − u| ≤ 255·2^-53`, from the generic `flRat_err`),
  `laneQ_zero`, `laneQ_255` (`fl(255/255) = 1` exactly),
  **`snap_of_margin`** (`|r − n| < 0.1 → rti r = n`).

**Inventory — hypothesis-layered on external verification, 7:**

- **`div_margin` [H_L10]** — interp_z3's T3/A2 lemma, in Lean.  The
  hypothesis parameter is `|qf − a/b| ≤ 1e-5`, stated exactly over `Nat`
  as `10^5·|qf·b − a·2^1074| ≤ b·2^1074` (two inequalities); conclusion:
  any integer `qi` with `qi·2^1074 ≤ qf ≤ (qi+1)·2^1074` (the round property
  `|qi − (qf − ½)| ≤ ½`) is in `{q−1, q, q+1}`, `q = a/b`.  Proved by case
  analysis with the products `qi·b`, `q·b`, `qf·b` as `omega` atoms.
- **`div_mod_exact` [H_L10]** and **`div_mod_exact_fp64`** — the
  composition: for every `a < 2^32`, `1 ≤ b < 2^32` and every
  representable fp64 quotient estimate `qf` (resp. encoding `f`) satisfying
  H_L10, `divCorrector a b (machineQ qf) = a / b` and
  `a − divCorrector·b = a % b`.  This is `machineQ_spec` → `div_margin` →
  interp_lean's `div_corrector`, i.e. **DIV and MOD exact for all pairs in
  Lean, modulo H_L10 only**.  *External verification of H_L10:* it is the
  L10 margin `2^32(ε_r + 3·2^-53) ≤ 1e-5` over the L9 reciprocal bound
  `ε_r = |r·b − 1| ≤ 2.11e-15`, exhausted over all 2^32 − 1 divisors by
  `analysis/interp_proof.py --full` (P9/P10 above; wall 2,322 s), plus the
  20k worst-ε spot simulation.  Lean does not and cannot discharge it (the
  sink value is transcendental); this is the same boundary Z3's T3 draws.
- **`add_col` [A1]** / **`add_col_snap`** and **`sub_col` [A1]** /
  **`sub_col_snap`** — interp_z3's T3 add-col / sub-col statements in the
  model, for EVERY byte pair: the column output is a nonneg value within
  0.1 of `u+v` (resp. `u+255−v`), and the integer snap `rti` recovers the
  integer exactly.  `silu : SFp → SFp` is a hypothesis-constrained
  function; A1 := (`x.sign = false → x ≥ 36 → silu x = x`) ∧
  (`x.mag = 0 → silu x = x`, i.e. `silu(±0) = ±0`).  A1 is L1 above
  (threshold scan + analytic bound, `σ(x)` rounds to 1 once `exp(−x) <
  2^-53`); the negative-dead clause of Z3's A1 is not needed.  The proofs
  are **fully symbolic** — generic `flRat_err` half-ulp bounds at each
  rounding (lane ÷255, ×C, ±, +C bias, ÷S) with each intermediate's ulp
  bounded from its binade (`ulpOf_le_of_lt`), then one `omega` per column
  — no per-lane kernel evaluation, unlike the W-LeanFP lane round-trips.
  The sub column needs the signed model: for `tu < tv` the intermediate is
  the negative `−fl(tv − tu)`, and the `+C` bias returns a nonneg value
  because `fl(tv − tu) ≤ C` exactly (`v = 255` gives `tv = C` exactly via
  `laneQ_255`; `v ≤ 254` gives `tv < C` from the bounds; this is the
  `fl_le_of_le_fp` use).  The two exact-zero cases Z3FP had to carry
  explicitly — `u = v = 0` and `(u, v) = (0, 255)`, pre-activation exactly
  `+0` — fire the second A1 clause.  The 0.1 margins are loose: the
  generic bounds the proof carries are lane 2^-53, product < 2^-24, sum
  < 2^-22, final output ≈ 2^-42 (all at the integer scale), i.e. ~2^38
  below the 0.1 snap margin; interp_z3_fp2's step bounds (2^-25, 2^-23)
  are tighter because they use the measured lane dust, which the symbolic
  proof does not need.

**Inventory — not attempted:** overflow to ∞, NaN; the §653 transcendental
(H_L10 stays a hypothesis); the T3 mul-half lemma and the §574 zero
detector (not requested; mul-half is the same symbolic pattern); the L11
SUB bus composition and the AND/OR/XOR / SHL/SHR bridges (still Z3/
exhaustion only); a Python fidelity check of the SIGNED ops against numpy
(the W-LeanFP check covers the magnitude rounding, which is the only
numerical content — the sign rules are definitional).

Reproduce: `analysis/interp_lean_build.sh` (compiles `interp_lean.lean`,
`interp_lean_fp.lean` to `.olean` with `--root=analysis`, then
`LEAN_PATH=… lean analysis/interp_lean2.lean`; ~14 s wall, single thread,
core toolchain `leanprover--lean4---v4.36.0-rc2`).
