/-
  interp_lean2.lean — Lean 4 CORE extension of the min-flop machine's proof
  layer (wave W-Lean2).  Imports `interp_lean` (integer composition layer:
  `toSigned32`, `divCorrector`, `div_corrector`, `signed_lt`) and
  `interp_lean_fp` (the W-LeanFP nonneg binary64 model: `rneRat`, `flRat`,
  `fl`, `IsFp`, `ulpOf`, `Fp64`, `rti`, `laneQ`).

  Zero `sorry`, zero `native_decide`, no mathlib.  Trusted automation:
  `omega`, `simp`/`dsimp`, kernel `decide`, explicit `Nat`/`Int` rewriting.

  ===========================================================================
  WHAT THIS FILE ADDS (scope stated honestly)
  ===========================================================================
  0. Extra rounding facts on the W-LeanFP model: `rneRat_ge`,
     `rneRat_cancel`/`flRat_cancel` (RNE is scale-invariant — multiplying or
     dividing by an exactly-representable integer constant is `fl` of the
     exact integer multiple / `flRat` by the integer), `flRat_exact`,
     `fl_zero`, `fl_pos`, `fl_le_pow2`, `fl_le_of_le_fp` (monotonicity
     against a representable bound), `ulpOf_le_of_lt`, `fl_err`.

  1. SIGNED binary64 values.  `SFp` = sign bit + magnitude (magnitude in the
     W-LeanFP model: a `Nat` at scale 2^-1074).  IEEE-style signed zero:
     `+0 ≠ −0` as values, but `toInt (+0) = toInt (−0) = 0`, so compare
     treats them equal.  Operations are "round the exact signed result"
     (RNE is sign-symmetric, so the magnitude is `fl |exact|` and the sign
     is the sign of the exact result), with the IEEE RNE zero-sign rule:
     an exact-zero sum is −0 iff both addends are −0 (`x − x = +0`), and a
     product's sign is always the XOR (`(−C)·(+0) = −0`).
       * `fold32` — the machine's §L5 two's-complement ingest
         `where(a ≥ 2^31, fl(a − 2^32), a)` on the fp64 encoding of a
         32-bit word: `fold32_toInt` (= `toSigned32 a`, exactly),
         `fold32_sign`, `fold32_bits_sign` (the folded encoding's IEEE sign
         BIT is bit 31 of `a`).
       * signed compare: `fold32_lt_iff` / `fold32_lt_hw` (the `SFp` order
         on the folds is `toSigned32` order is the hardware predicate of
         `signed_lt`), `sub_toInt_neg_iff` (the machine's `(x − y) < 0`
         test on ANY signed pair decides `x < y` — no exactness needed,
         because the sign of a rounded nonzero difference is the exact
         sign and `fl` of a positive magnitude is positive), `img32` /
         `machine_lt` (the actual dims-50/51 images `a_s/2^32`, exact, and
         their difference test).
       * §591 negative-lane products: `mul_neg_left` (sign symmetry),
         `lane_pos` / `lane_neg` (the sub column's `fl(−C·fl(v/255))` is
         exactly `−fl(C·fl(v/255))`), `lane_neg_zero` (`(−C)·(+0) = −0`).

  2. DIV/MOD margin composition (mirrors `interp_z3.py` T3/A2 + T1 #7).
     `div_margin`: GIVEN the hypothesis-parameter
       H_L10 : |qf − a/b| ≤ 1e-5      (stated over Nat: 10^5·|qf·b − a·2^1074| ≤ b·2^1074)
     any integer `qi` with `|qi − (qf − ½)| ≤ ½` is in `{q−1, q, q+1}`.
     `magicQ` is the machine's `rti(((qf − 0.5) + 2^52) − 2^52)` computed
     in the SIGNED model (for `qf < ½` the intermediate `qf − 0.5` is
     negative and the chain ends in `−0` or `+0`); `magicQ_spec` proves the
     chain's integer satisfies the round property for EVERY representable
     `qf < 2^51`.  `div_mod_exact` composes with `div_corrector`: DIV and
     MOD are exact for all `a < 2^32`, `1 ≤ b < 2^32` — hypothesis-layered
     on H_L10 only.  H_L10 is the L10 margin `2^32(ε_r + 3·2^-53) ≤ 1e-5`
     over the L9 reciprocal bound `ε_r ≤ 2.11e-15`, EXHAUSTED over all
     2^32 − 1 divisors by `analysis/interp_proof.py --full` (P9/P10,
     `docs/INTERP_PROOF.md` L9/L10); Lean does not and cannot discharge it
     (the sink value is transcendental).

  3. §591 SiLU columns under A1 (mirrors `interp_z3.py` T3/A1 and the
     `interp_z3_fp2.py` chain).  `silu : SFp → SFp` is a hypothesis-
     constrained function: A1 = `silu x = x` for `x ≥ 36` and for `x = ±0`
     (L1, exhausted externally by threshold scan).  `add_col` / `sub_col`
     prove, for EVERY byte pair, that the column output is within 0.1 of
     the integer `u+v` / `u+255−v` (the interp_z3 statements verbatim, in
     the model), fully SYMBOLICALLY from the generic `flRat_err` bounds
     (no per-lane kernel evaluation) — plus the zero-exactness cases
     `u = v = 0` and `(u, v) = (0, 255)` where the argument is exactly `+0`
     and the second A1 clause fires.  `add_col_snap` / `sub_col_snap`: the
     integer snap `rti` recovers the integer exactly.

  NOT modelled / not attempted: overflow to ∞, NaN (every value here is
  < 2^52·2^28); the §653 transcendental (H_L10 is a hypothesis); that the
  torch ops ARE these definitions (`analysis/interp_lean_fp_check.py` is
  the model-fidelity check; signed ops here are the same `fl` on the
  magnitude with the IEEE sign rules, not separately re-checked).

  Build (core only, no lake):
    LEAN=~/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean
    mkdir -p /tmp/c4_lean_olean
    $LEAN --root=analysis -o /tmp/c4_lean_olean/interp_lean.olean    analysis/interp_lean.lean
    $LEAN --root=analysis -o /tmp/c4_lean_olean/interp_lean_fp.olean analysis/interp_lean_fp.lean
    LEAN_PATH=/tmp/c4_lean_olean $LEAN analysis/interp_lean2.lean
  (`analysis/interp_lean_build.sh` runs exactly this; ~14 s wall, 1 thread.)

  Theorem count: 80 — 73 fully proved, 7 hypothesis-layered (div_margin,
  div_mod_exact, div_mod_exact_fp64 on H_L10; add_col, add_col_snap,
  sub_col, sub_col_snap on A1).  Inventory: docs/INTERP_PROOF.md
  "Lean extension (W-Lean2)".
-/
import interp_lean
import interp_lean_fp

set_option exponentiation.threshold 2200

-- ---------------------------------------------------------------------------
-- 0. Extra rounding facts on the nonneg model
-- ---------------------------------------------------------------------------

/-- RNE never rounds below the floor quotient. -/
theorem rneRat_ge (N D : Nat) : N / D ≤ rneRat N D := by
  unfold rneRat
  split
  · exact Nat.le_refl _
  · split
    · omega
    · split <;> omega

/-- RNE is scale-invariant: `rne (cN / cD) = rne (N / D)`. -/
theorem rneRat_cancel (c N D : Nat) (hc : 0 < c) : rneRat (c * N) (c * D) = rneRat N D := by
  unfold rneRat
  rw [Nat.mul_div_mul_left N D hc, Nat.mul_mod_mul_left]
  have h1 : (2 * (c * (N % D)) < c * D) ↔ (2 * (N % D) < D) := by
    rw [Nat.mul_left_comm 2 c, Nat.mul_lt_mul_left hc]
  have h2 : (c * D < 2 * (c * (N % D))) ↔ (D < 2 * (N % D)) := by
    rw [Nat.mul_left_comm 2 c, Nat.mul_lt_mul_left hc]
  simp only [h1, h2]

/-- `flRat` is scale-invariant (the exact rational is unchanged, so is the
    binade and the grid). -/
theorem flRat_cancel (c N D : Nat) (hc : 0 < c) : flRat (c * N) (c * D) = flRat N D := by
  unfold flRat
  rw [Nat.mul_div_mul_left N D hc, Nat.mul_assoc, rneRat_cancel c N (D * ulpOf (N / D)) hc]

/-- Multiplying by an exactly-representable integer constant `c` (the fp64
    value `c` is `c·2^1074` at scale) is `fl` of the exact integer multiple. -/
theorem fmul_const (c x : Nat) : flRat (c * 2 ^ 1074 * x) (2 ^ 1074) = fl (c * x) := by
  have h : c * 2 ^ 1074 * x = 2 ^ 1074 * (c * x) := by
    rw [Nat.mul_right_comm, Nat.mul_comm]
  have := flRat_cancel (2 ^ 1074) (c * x) 1 (Nat.two_pow_pos _)
  rw [Nat.mul_one] at this
  rw [h]
  exact this

/-- Dividing by an exactly-representable positive integer constant `M` is
    `flRat` by the integer. -/
theorem fdiv_const (x M : Nat) : flRat (x * 2 ^ 1074) (M * 2 ^ 1074) = flRat x M := by
  rw [Nat.mul_comm x, Nat.mul_comm M]
  exact flRat_cancel (2 ^ 1074) x M (Nat.two_pow_pos _)

theorem rneRat_zero (D : Nat) : rneRat 0 D = 0 := by
  unfold rneRat
  simp

theorem flRat_zero (D : Nat) : flRat 0 D = 0 := by
  unfold flRat
  rw [Nat.zero_div, rneRat_zero, Nat.zero_mul]

theorem fl_zero : fl 0 = 0 := flRat_zero 1

/-- An exact rational that is representable rounds to itself. -/
theorem flRat_exact (N D : Nat) (hD : 0 < D) (h : D ∣ N) (hfp : IsFp (N / D)) :
    flRat N D = N / D := by
  unfold flRat
  unfold IsFp at hfp
  obtain ⟨k, hk⟩ := hfp
  have hN : N = D * ulpOf (N / D) * k := by
    rw [Nat.mul_assoc, ← hk, Nat.mul_comm, Nat.div_mul_cancel h]
  have hpos : 0 < D * ulpOf (N / D) := Nat.mul_pos hD (ulpOf_pos _)
  have hdvd : D * ulpOf (N / D) ∣ N := ⟨k, hN⟩
  rw [rneRat_exact N _ hpos hdvd]
  rw [← Nat.div_div_eq_div_mul]
  exact Nat.div_mul_cancel ⟨k, hk⟩

/-- Generic `fl` error: `|fl n − n| ≤ ulp(n)/2`. -/
theorem fl_err (n : Nat) : 2 * fl n ≤ 2 * n + ulpOf n ∧ 2 * n ≤ 2 * fl n + ulpOf n := by
  have h := flRat_err n 1 (by decide)
  simp only [Nat.one_mul, Nat.div_one] at h
  exact h

/-- Below `2^(L+1)` the grid is at most `2^(L−52)`. -/
theorem ulpOf_le_of_lt {v L : Nat} (h : v < 2 ^ (L + 1)) : ulpOf v ≤ 2 ^ (L - 52) := by
  unfold ulpOf gridExp
  apply Nat.pow_le_pow_right (by decide)
  rcases Nat.eq_zero_or_pos v with h0 | hpos
  · rw [h0, Nat.log2_zero]; exact Nat.zero_le _
  · have := (Nat.log2_lt (by omega)).mpr h
    omega

/-- `fl` of a positive magnitude is positive. -/
theorem fl_pos {v : Nat} (hv : 0 < v) : 0 < fl v := by
  unfold fl flRat
  simp only [Nat.div_one, Nat.one_mul]
  have hg : ulpOf v ≤ v := by
    unfold ulpOf gridExp
    calc 2 ^ (Nat.log2 v - 52) ≤ 2 ^ Nat.log2 v :=
          Nat.pow_le_pow_right (by decide) (Nat.sub_le _ _)
      _ ≤ v := Nat.log2_self_le (by omega)
  have h1 : 1 ≤ v / ulpOf v := (Nat.le_div_iff_mul_le (ulpOf_pos v)).mpr (by omega)
  have h2 := rneRat_ge v (ulpOf v)
  exact Nat.mul_pos (by omega) (ulpOf_pos v)

/-- Rounding never crosses a power of two from below. -/
theorem fl_le_pow2 {v M : Nat} (h : v < 2 ^ M) : fl v ≤ 2 ^ M := by
  rcases Nat.eq_zero_or_pos v with h0 | hpos
  · rw [h0, fl_zero]; exact Nat.zero_le _
  · unfold fl flRat
    simp only [Nat.div_one, Nat.one_mul]
    have hL : Nat.log2 v < M := (Nat.log2_lt (by omega)).mpr h
    have hdvd : ulpOf v ∣ 2 ^ M := by
      unfold ulpOf gridExp
      exact Nat.pow_dvd_pow 2 (by omega)
    have hle := rneRat_le v (ulpOf v)
    have hq : v / ulpOf v * ulpOf v ≤ v := Nat.div_mul_le_self v (ulpOf v)
    have hdvd2 : ulpOf v ∣ v / ulpOf v * ulpOf v := Nat.dvd_mul_left _ _
    have hgap := dvd_lt_add_le hdvd2 hdvd (by omega)
    calc rneRat v (ulpOf v) * ulpOf v ≤ (v / ulpOf v + 1) * ulpOf v :=
          Nat.mul_le_mul_right _ hle
      _ = v / ulpOf v * ulpOf v + ulpOf v := by rw [Nat.add_mul, Nat.one_mul]
      _ ≤ 2 ^ M := hgap

/-- Monotonicity against a representable upper bound: `v ≤ r`, `r`
    representable → `fl v ≤ r`. -/
theorem fl_le_of_le_fp {v r : Nat} (hvr : v ≤ r) (hr : IsFp r) : fl v ≤ r := by
  rcases Nat.eq_zero_or_pos v with h0 | hpos
  · rw [h0, fl_zero]; exact Nat.zero_le _
  · have hv1 : 2 ^ Nat.log2 v ≤ v := Nat.log2_self_le (by omega)
    have hv2 : v < 2 ^ (Nat.log2 v + 1) := Nat.lt_log2_self
    rcases Nat.lt_or_ge r (2 ^ (Nat.log2 v + 1)) with hr1 | hr1
    · have hrL : Nat.log2 r = Nat.log2 v := log2_eq_of_bounds (by omega) hr1
      have hg : ulpOf r = ulpOf v := by unfold ulpOf gridExp; rw [hrL]
      unfold IsFp at hr
      rw [hg] at hr
      unfold fl flRat
      simp only [Nat.div_one, Nat.one_mul]
      have hle := rneRat_le v (ulpOf v)
      have hq : v / ulpOf v * ulpOf v ≤ v := Nat.div_mul_le_self v (ulpOf v)
      have hdvd2 : ulpOf v ∣ v / ulpOf v * ulpOf v := Nat.dvd_mul_left _ _
      rcases Nat.lt_or_ge (v / ulpOf v * ulpOf v) r with hlt | hge
      · have hgap := dvd_lt_add_le hdvd2 hr hlt
        calc rneRat v (ulpOf v) * ulpOf v ≤ (v / ulpOf v + 1) * ulpOf v :=
              Nat.mul_le_mul_right _ hle
          _ = v / ulpOf v * ulpOf v + ulpOf v := by rw [Nat.add_mul, Nat.one_mul]
          _ ≤ r := hgap
      · have hveq : v / ulpOf v * ulpOf v = v := by omega
        have hex : ulpOf v ∣ v := ⟨v / ulpOf v, by rw [Nat.mul_comm]; exact hveq.symm⟩
        rw [rneRat_exact v (ulpOf v) (ulpOf_pos v) hex, hveq]
        exact hvr
    · exact Nat.le_trans (fl_le_pow2 hv2) hr1

/-- Integers below `2^53` are representable (at scale: `c·2^1074`). -/
theorem isFp_int {c : Nat} (hc : c < 2 ^ 53) : IsFp (c * 2 ^ 1074) := by
  apply isFp_of_dvd_pow (k := 1074) (Nat.dvd_mul_left _ _)
  rw [Nat.pow_add, Nat.mul_comm]
  exact (Nat.mul_lt_mul_left (Nat.two_pow_pos _)).mpr hc

/-- Powers of two are representable. -/
theorem isFp_pow2 (k : Nat) : IsFp (2 ^ k) := by
  apply isFp_of_dvd_pow (k := k) (Nat.dvd_refl _)
  exact Nat.pow_lt_pow_right (by decide) (by omega)

/-- `fl` of an integer below `2^53` is exact. -/
theorem fl_int {c : Nat} (hc : c < 2 ^ 53) : fl (c * 2 ^ 1074) = c * 2 ^ 1074 :=
  fl_exact (isFp_int hc)

/-- `rti` (round to integral) of an integer is the identity. -/
theorem rti_int (n : Nat) : rti (n * 2 ^ 1074) = n * 2 ^ 1074 := by
  unfold rti
  rw [rneRat_exact _ _ (Nat.two_pow_pos _) (Nat.dvd_mul_left _ _),
    Nat.mul_div_cancel _ (Nat.two_pow_pos _)]

/-- `rti 0.5 = 0`: the tie goes to the even integer 0. -/
theorem rti_half : rti (2 ^ 1073) = 0 := by
  unfold rti rneRat
  have h2 : 2 ^ 1073 % 2 ^ 1074 = 2 ^ 1073 := Nat.mod_eq_of_lt (by omega)
  have h3 : 2 ^ 1073 / 2 ^ 1074 = 0 := Nat.div_eq_of_lt (by omega)
  rw [h2, h3]
  simp

-- ---------------------------------------------------------------------------
-- 1. Signed binary64 values
-- ---------------------------------------------------------------------------

/-- A signed binary64 value: sign bit + magnitude (W-LeanFP model, scale
    2^-1074).  `+0 = ⟨false, 0⟩`, `−0 = ⟨true, 0⟩` are distinct values. -/
structure SFp where
  sign : Bool
  mag  : Nat
deriving DecidableEq

namespace SFp

/-- The signed value (as an `Int` at scale).  `−0` and `+0` both map to 0. -/
def toInt (x : SFp) : Int := if x.sign then -(x.mag : Int) else (x.mag : Int)

def posZero : SFp := ⟨false, 0⟩
def negZero : SFp := ⟨true, 0⟩
/-- A nonneg magnitude as a positive-signed value. -/
def pos (m : Nat) : SFp := ⟨false, m⟩

/-- Negation flips the sign bit (exact; `−(+0) = −0`). -/
def neg (x : SFp) : SFp := ⟨!x.sign, x.mag⟩

/-- RNE of an exact nonzero signed value: sign of the exact value, `fl` of
    its magnitude (RNE is sign-symmetric). -/
def round (z : Int) : SFp := ⟨decide (z < 0), fl z.natAbs⟩

/-- IEEE addition (RNE): round the exact sum; an exact-zero sum is `−0`
    iff both addends are `−0` (so `x + (−x) = +0`). -/
def add (x y : SFp) : SFp :=
  if toInt x + toInt y = 0 then ⟨x.sign && y.sign, 0⟩ else round (toInt x + toInt y)

/-- IEEE subtraction `x − y = x + (−y)`. -/
def sub (x y : SFp) : SFp := add x (neg y)

/-- IEEE multiplication: sign is the XOR (always, incl. zeros), magnitude
    is the rounded exact product `|x|·|y| / 2^1074`. -/
def mul (x y : SFp) : SFp := ⟨x.sign ^^ y.sign, flRat (x.mag * y.mag) (2 ^ 1074)⟩

/-- IEEE division (`y ≠ 0`): sign XOR, magnitude `fl(|x|·2^1074 / |y|)`. -/
def div (x y : SFp) : SFp := ⟨x.sign ^^ y.sign, flRat (x.mag * 2 ^ 1074) y.mag⟩

/-- IEEE roundToIntegral (RNE), sign-preserving (`rti(−0.5) = −0`). -/
def rtiS (x : SFp) : SFp := ⟨x.sign, rti x.mag⟩

/-- IEEE compare: `−0 = +0`. -/
def lt (x y : SFp) : Prop := toInt x < toInt y
def eq (x y : SFp) : Prop := toInt x = toInt y

instance : Decidable (lt x y) := by unfold lt; infer_instance
instance : Decidable (eq x y) := by unfold eq; infer_instance

-- basic algebra of the signed value

theorem toInt_pos (m : Nat) : toInt (pos m) = (m : Int) := by
  simp [toInt, pos]

theorem toInt_neg (x : SFp) : toInt (neg x) = -toInt x := by
  rcases x with ⟨s, m⟩
  cases s <;> simp [toInt, neg]

theorem toInt_mk (s : Bool) (m : Nat) : toInt ⟨s, m⟩ = if s then -(m : Int) else (m : Int) := rfl

theorem add_comm (x y : SFp) : add x y = add y x := by
  unfold add
  rw [Int.add_comm, Bool.and_comm]

-- IEEE signed-zero semantics, pinned

theorem negZero_ne_posZero : negZero ≠ posZero := by decide
theorem eq_negZero_posZero : eq negZero posZero := by decide
theorem not_lt_negZero_posZero : ¬ lt negZero posZero := by decide
theorem not_lt_posZero_negZero : ¬ lt posZero negZero := by decide
theorem add_negZero_negZero : add negZero negZero = negZero := by decide
theorem add_negZero_posZero : add negZero posZero = posZero := by decide
theorem add_posZero_negZero : add posZero negZero = posZero := by decide
theorem neg_posZero : neg posZero = negZero := rfl

/-- `x − x = +0` for every `x` (incl. `(−0) − (−0) = +0`). -/
theorem sub_self (x : SFp) : sub x x = posZero := by
  unfold sub add
  rw [toInt_neg, Int.add_right_neg, ite_eq_left rfl]
  unfold neg posZero
  simp

/-- `(−x)·(+0) = −0`: the product sign is the XOR even for zeros. -/
theorem mul_neg_posZero (x : SFp) (hx : x.sign = true) : mul x posZero = negZero := by
  unfold mul posZero negZero
  simp [hx, flRat_zero]

/-- Sign symmetry of the rounded product. -/
theorem mul_neg_left (x y : SFp) : mul (neg x) y = neg (mul x y) := by
  rcases x with ⟨s, m⟩
  rcases y with ⟨t, n⟩
  cases s <;> cases t <;> rfl

-- the rounded signed sum, by sign pattern

theorem round_ofNat (m : Nat) : round (m : Int) = pos (fl m) := by
  unfold round pos
  simp

theorem round_negNat (m : Nat) (hm : 0 < m) : round (-(m : Int)) = ⟨true, fl m⟩ := by
  unfold round
  rw [SFp.mk.injEq]
  refine ⟨decide_eq_true (by omega), ?_⟩
  simp

theorem add_pos_pos (m n : Nat) : add (pos m) (pos n) = pos (fl (m + n)) := by
  have ht : toInt (pos m) + toInt (pos n) = ((m + n : Nat) : Int) := by
    simp [toInt, pos]
  unfold add
  rw [ht]
  split
  · rename_i h
    have h0 : m + n = 0 := by omega
    simp [pos, h0, fl_zero]
  · exact round_ofNat (m + n)

/-- positive + negative, `n ≤ m`: the result is `+fl(m − n)` (incl. `+0` at
    `m = n`). -/
theorem add_pos_neg_ge (m n : Nat) (h : n ≤ m) :
    add (pos m) ⟨true, n⟩ = pos (fl (m - n)) := by
  have ht : toInt (pos m) + toInt ⟨true, n⟩ = ((m - n : Nat) : Int) := by
    simp [toInt, pos]; omega
  unfold add
  rw [ht]
  split
  · rename_i h0
    have h1 : m - n = 0 := by omega
    simp [pos, h1, fl_zero]
  · exact round_ofNat (m - n)

/-- positive + negative, `m < n`: the result is `−fl(n − m)`. -/
theorem add_pos_neg_lt (m n : Nat) (h : m < n) :
    add (pos m) ⟨true, n⟩ = ⟨true, fl (n - m)⟩ := by
  have ht : toInt (pos m) + toInt ⟨true, n⟩ = -((n - m : Nat) : Int) := by
    simp [toInt, pos]; omega
  unfold add
  rw [ht, ite_eq_right (by omega)]
  exact round_negNat (n - m) (by omega)

theorem add_neg_pos_ge (m n : Nat) (h : n ≤ m) :
    add ⟨true, n⟩ (pos m) = pos (fl (m - n)) := by
  rw [add_comm]; exact add_pos_neg_ge m n h

theorem add_neg_pos_lt (m n : Nat) (h : m < n) :
    add ⟨true, n⟩ (pos m) = ⟨true, fl (n - m)⟩ := by
  rw [add_comm]; exact add_pos_neg_lt m n h

/-- The sign of a rounded nonzero sum is the exact sign, and its magnitude
    is positive — so the machine's `(x − y) < 0` test is exact on ANY pair. -/
theorem toInt_round_neg_iff (z : Int) (hz : z ≠ 0) : toInt (round z) < 0 ↔ z < 0 := by
  unfold round toInt
  have hp := fl_pos (v := z.natAbs) (by omega)
  simp only
  split
  · rename_i h
    simp only [decide_eq_true_eq] at h
    omega
  · rename_i h
    simp only [decide_eq_true_eq] at h
    omega

theorem sub_toInt_neg_iff (x y : SFp) : toInt (sub x y) < 0 ↔ toInt x < toInt y := by
  unfold sub add
  rw [toInt_neg]
  split
  · rename_i h
    rcases x with ⟨s, m⟩
    rcases y with ⟨t, n⟩
    cases s <;> cases t <;> simp [toInt] at h ⊢ <;> omega
  · rename_i h
    rw [toInt_round_neg_iff _ h]
    omega

-- ---------------------------------------------------------------------------
-- 1a. The two's-complement image fold on the fp64 encoding (§L5)
-- ---------------------------------------------------------------------------

/-- The fp64 encoding of a 32-bit word (exact: `a < 2^53`). -/
def ofNat32 (a : Nat) (ha : a < 2 ^ 32) : Fp64 :=
  Fp64.ofMag (a * 2 ^ 1074) (by omega)

theorem ofNat32_mag (a : Nat) (ha : a < 2 ^ 32) : (ofNat32 a ha).mag = a * 2 ^ 1074 :=
  Fp64.ofMag_mag _ _ (isFp_int (by omega))

theorem ofNat32_sign (a : Nat) (ha : a < 2 ^ 32) : (ofNat32 a ha).sign = false := by
  unfold ofNat32 Fp64.ofMag
  split <;> rfl

/-- An `Fp64` encoding as a signed value. -/
def _root_.Fp64.toSFp (f : Fp64) : SFp := ⟨f.sign, f.mag⟩

theorem ofNat32_toSFp (a : Nat) (ha : a < 2 ^ 32) : (ofNat32 a ha).toSFp = pos (a * 2 ^ 1074) := by
  unfold Fp64.toSFp pos
  rw [ofNat32_sign, ofNat32_mag]

/-- The machine's §L5 ingest: `a_s = where(a ≥ 2^31, a − 2^32, a)` on the
    fp64 encoding of the 32-bit word (`minflop_machine.py` embed). -/
def fold32 (a : Nat) (ha : a < 2 ^ 32) : SFp :=
  if a < 2 ^ 31 then (ofNat32 a ha).toSFp
  else sub (ofNat32 a ha).toSFp (pos (2 ^ 32 * 2 ^ 1074))

/-- The fold in closed form: the sign bit is bit 31 and the magnitude is
    `|toSigned32 a|` (the fp64 subtraction `a − 2^32` is EXACT: its result
    is an integer of magnitude ≤ 2^31 < 2^53). -/
theorem fold32_eq (a : Nat) (ha : a < 2 ^ 32) :
    fold32 a ha = ⟨decide (2 ^ 31 ≤ a), (toSigned32 a).natAbs * 2 ^ 1074⟩ := by
  unfold fold32 toSigned32
  rw [ofNat32_toSFp]
  split
  · rename_i h
    unfold pos
    rw [SFp.mk.injEq]
    refine ⟨(decide_eq_false (by omega)).symm, ?_⟩
    omega
  · rename_i h
    unfold sub
    have hn : neg (pos (2 ^ 32 * 2 ^ 1074)) = ⟨true, 2 ^ 32 * 2 ^ 1074⟩ := by
      unfold neg pos; rfl
    rw [hn, add_pos_neg_lt _ _ (by omega)]
    have he : 2 ^ 32 * 2 ^ 1074 - a * 2 ^ 1074 = (2 ^ 32 - a) * 2 ^ 1074 := by
      rw [Nat.sub_mul]
    rw [he, fl_int (by omega), SFp.mk.injEq]
    refine ⟨(decide_eq_true (by omega)).symm, ?_⟩
    omega

/-- **fold32_toInt.**  The folded fp64 value IS the two's-complement image
    `toSigned32 a` (at scale), for every 32-bit `a`. -/
theorem fold32_toInt (a : Nat) (ha : a < 2 ^ 32) :
    toInt (fold32 a ha) = toSigned32 a * 2 ^ 1074 := by
  rw [fold32_eq]
  unfold toInt toSigned32
  simp only
  split
  · rename_i h
    simp only [decide_eq_true_eq] at h
    rw [ite_eq_right (by omega)]
    omega
  · rename_i h
    simp only [decide_eq_true_eq] at h
    rw [ite_eq_left (by omega)]
    omega

theorem fold32_sign (a : Nat) (ha : a < 2 ^ 32) : (fold32 a ha).sign = decide (2 ^ 31 ≤ a) := by
  rw [fold32_eq]

theorem fold32_mag (a : Nat) (ha : a < 2 ^ 32) :
    (fold32 a ha).mag = (toSigned32 a).natAbs * 2 ^ 1074 := by
  rw [fold32_eq]

theorem fold32_mag_lt (a : Nat) (ha : a < 2 ^ 32) : (fold32 a ha).mag < 2 ^ 2098 := by
  rw [fold32_mag]
  unfold toSigned32
  split <;> omega

/-- Re-encode a signed value as an `Fp64` (sign bit + the magnitude's
    exponent/mantissa fields). -/
def toFp64 (x : SFp) (h : x.mag < 2 ^ 2098) : Fp64 :=
  ⟨x.sign, (Fp64.ofMag x.mag h).exp, (Fp64.ofMag x.mag h).mant,
   (Fp64.ofMag x.mag h).exp_lt, (Fp64.ofMag x.mag h).mant_lt⟩

/-- The sign bit (bit 63) of any re-encoded value is its sign. -/
theorem toFp64_bits_sign (x : SFp) (h : x.mag < 2 ^ 2098) :
    (toFp64 x h).bits / 2 ^ 63 = if x.sign then 1 else 0 := by
  unfold toFp64 Fp64.bits
  have he := (Fp64.ofMag x.mag h).exp_lt
  have hm := (Fp64.ofMag x.mag h).mant_lt
  simp only
  split <;> omega

/-- **fold32_bits_sign.**  Over the 64-bit pattern: the IEEE sign BIT of the
    folded encoding is bit 31 of the 32-bit word. -/
theorem fold32_bits_sign (a : Nat) (ha : a < 2 ^ 32) :
    (toFp64 (fold32 a ha) (fold32_mag_lt a ha)).bits / 2 ^ 63 = a / 2 ^ 31 := by
  rw [toFp64_bits_sign, fold32_sign]
  split
  · rename_i h; simp only [decide_eq_true_eq] at h; omega
  · rename_i h; simp only [decide_eq_true_eq] at h; omega

-- ---------------------------------------------------------------------------
-- 1b. Signed compare
-- ---------------------------------------------------------------------------

/-- The signed order on the folds is the two's-complement order. -/
theorem fold32_lt_iff (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) :
    lt (fold32 a ha) (fold32 b hb) ↔ toSigned32 a < toSigned32 b := by
  unfold lt
  rw [fold32_toInt, fold32_toInt]
  omega

/-- **fold32_lt_hw.**  ... and therefore the hardware sign-bit-then-unsigned
    predicate (`signed_lt`, interp_lean). -/
theorem fold32_lt_hw (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) :
    lt (fold32 a ha) (fold32 b hb)
      ↔ ((a / 2147483648 = b / 2147483648 ∧ a < b)
          ∨ (a / 2147483648 = 1 ∧ b / 2147483648 = 0 ∧ b < a)) :=
  (fold32_lt_iff a b ha hb).trans (signed_lt a b ha hb)

/-- The machine's residual image `a_s / 2^32` (dims 50/51): the fold divided
    by the fp64 constant `2^32`. -/
def img32 (a : Nat) (ha : a < 2 ^ 32) : SFp := div (fold32 a ha) (pos (2 ^ 32 * 2 ^ 1074))

/-- The image is EXACT: `toSigned32 a · 2^-32` (at scale: `· 2^1042`). -/
theorem img32_toInt (a : Nat) (ha : a < 2 ^ 32) :
    toInt (img32 a ha) = toSigned32 a * 2 ^ 1042 := by
  unfold img32 div
  rw [fold32_eq]
  simp only [pos, Bool.xor_false]
  have hs : (toSigned32 a).natAbs ≤ 2 ^ 31 := by unfold toSigned32; split <;> omega
  have hmag : flRat ((toSigned32 a).natAbs * 2 ^ 1074 * 2 ^ 1074) (2 ^ 32 * 2 ^ 1074)
      = (toSigned32 a).natAbs * 2 ^ 1042 := by
    rw [fdiv_const]
    have hd : 2 ^ 32 ∣ (toSigned32 a).natAbs * 2 ^ 1074 :=
      Nat.dvd_trans (Nat.pow_dvd_pow 2 (by decide)) (Nat.dvd_mul_left _ _)
    have hq : (toSigned32 a).natAbs * 2 ^ 1074 / 2 ^ 32 = (toSigned32 a).natAbs * 2 ^ 1042 := by
      rw [show (2 : Nat) ^ 1074 = 2 ^ 1042 * 2 ^ 32 by rw [← Nat.pow_add],
        ← Nat.mul_assoc, Nat.mul_div_cancel _ (Nat.two_pow_pos _)]
    rw [flRat_exact _ _ (Nat.two_pow_pos _) hd (by rw [hq]; apply isFp_of_dvd_pow (k := 1042) (Nat.dvd_mul_left _ _); omega)]
    exact hq
  rw [hmag]
  unfold toInt toSigned32
  simp only
  split
  · rename_i h; simp only [decide_eq_true_eq] at h; rw [ite_eq_right (by omega)]; omega
  · rename_i h; simp only [decide_eq_true_eq] at h; rw [ite_eq_left (by omega)]; omega

/-- **machine_lt.**  The machine's LT: `(asign − bsign) < 0` on the images is
    the two's-complement compare (hence `signed_lt`'s hardware predicate). -/
theorem machine_lt (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) :
    toInt (sub (img32 a ha) (img32 b hb)) < 0 ↔ toSigned32 a < toSigned32 b := by
  rw [sub_toInt_neg_iff, img32_toInt, img32_toInt]
  omega

-- ---------------------------------------------------------------------------
-- 1c. §591 negative-lane products
-- ---------------------------------------------------------------------------

/-- The fp64 constant `C = SCALE·255 = 255e6` (exact). -/
def Cfp : SFp := pos (255000000 * 2 ^ 1074)
/-- The fp64 constant `S = SCALE = 1e6` (exact). -/
def Sfp : SFp := pos (1000000 * 2 ^ 1074)

/-- The add column's positive lane `fl(C · fl(u/255))`. -/
theorem lane_pos (u : Nat) :
    mul Cfp (pos (laneQ 255 u)) = pos (fl (255000000 * laneQ 255 u)) := by
  unfold mul Cfp pos
  simp only [Bool.xor_false]
  rw [fmul_const]

/-- **lane_neg (§591 sub).**  The sub column's negative lane
    `fl(−C · fl(v/255))` is exactly `−fl(C · fl(v/255))`: the same magnitude
    as the positive lane with the sign bit set. -/
theorem lane_neg (v : Nat) :
    mul (neg Cfp) (pos (laneQ 255 v)) = ⟨true, fl (255000000 * laneQ 255 v)⟩ := by
  rw [mul_neg_left, lane_pos]
  rfl

/-- `(−C) · (+0) = −0` at the zero lane. -/
theorem lane_neg_zero : mul (neg Cfp) (pos (laneQ 255 0)) = negZero := by
  rw [lane_neg]
  unfold laneQ
  rw [Nat.zero_mul, flRat_zero, Nat.mul_zero, fl_zero]
  rfl

-- ---------------------------------------------------------------------------
-- 2. DIV/MOD margin composition  (mirrors interp_z3 T3/A2 + T1 #7)
-- ---------------------------------------------------------------------------

/-- The W-LeanFP `magic_floor_step` without its (unused) lower bound: for
    EVERY `y < 2^51`, `fl(y + 2^52) = rti y + 2^52`. -/
theorem magic_floor_step' {y : Nat} (h2 : y < 2 ^ 1125) :
    fl (y + 2 ^ 1126) = rti y + 2 ^ 1126 := by
  rw [fl_eq_of_bounds (L := 1126) (by omega) (by omega)]
  rw [show (1126 : Nat) - 52 = 1074 from rfl]
  have ha : y + 2 ^ 1126 = y + 2 ^ 1074 * 2 ^ 52 := by rw [← Nat.pow_add]
  rw [ha, rneRat_add_mul y (2 ^ 1074) (2 ^ 52) (Nat.two_pow_pos _) (by decide)]
  unfold rti
  rw [Nat.add_mul, ← Nat.pow_add]

/-- `x − 0.5` is exact for every representable `x ∈ [0.5, 2^51)` (W-LeanFP
    proved it from 1; the sub-1 binades have grid ≤ 2^-53 ∣ 0.5 too). -/
theorem half_sub_exact' {x : Nat} (hx : IsFp x) (h1 : 2 ^ 1073 ≤ x) (h2 : x < 2 ^ 1125) :
    fl (x - 2 ^ 1073) = x - 2 ^ 1073 := by
  apply fl_exact
  have hx0 : x ≠ 0 := by omega
  have hL1 : 1073 ≤ Nat.log2 x := (Nat.le_log2 hx0).mpr h1
  have hL2 : Nat.log2 x < 1125 := (Nat.log2_lt hx0).mpr h2
  unfold IsFp ulpOf gridExp at hx
  have hd1 : 2 ^ (Nat.log2 x - 52) ∣ 2 ^ 1073 := Nat.pow_dvd_pow 2 (by omega)
  have hd : 2 ^ (Nat.log2 x - 52) ∣ x - 2 ^ 1073 := Nat.dvd_sub hx hd1
  apply isFp_of_dvd_pow hd
  have : x < 2 ^ (Nat.log2 x + 1) := Nat.lt_log2_self
  rw [show Nat.log2 x - 52 + 53 = Nat.log2 x + 1 by omega]
  omega

/-- `rti y` is representable for `y < 2^51`. -/
theorem isFp_rti {y : Nat} (h2 : y < 2 ^ 1125) : IsFp (rti y) := by
  unfold rti
  apply isFp_int
  have := rneRat_le y (2 ^ 1074)
  omega

/-- The machine's quotient integerization (`minflop_machine.py` readout):
    `q = rti(((qf − 0.5) + 2^52) − 2^52)`, every op signed fp64 RNE.  For
    `qf < 0.5` the first difference is NEGATIVE — this is why the chain lives
    in the signed model. -/
def magicQ (qf : Nat) : SFp :=
  rtiS (sub (add (sub (pos qf) (pos (2 ^ 1073))) (pos (2 ^ 1126))) (pos (2 ^ 1126)))

theorem neg_pos_eq (m : Nat) : neg (pos m) = ⟨true, m⟩ := by
  unfold neg pos; rfl

/-- `qf ≥ 0.5`: the chain is the nonneg §555 magic floor, `rti(qf − 0.5)`. -/
theorem magicQ_ge_half {qf : Nat} (hfp : IsFp qf) (h1 : 2 ^ 1073 ≤ qf) (h2 : qf < 2 ^ 1125) :
    magicQ qf = pos (rti (qf - 2 ^ 1073)) := by
  unfold magicQ sub
  rw [neg_pos_eq, neg_pos_eq, add_pos_neg_ge _ _ h1, half_sub_exact' hfp h1 h2, add_pos_pos,
    magic_floor_step' (by omega), add_pos_neg_ge _ _ (by omega), Nat.add_sub_cancel,
    fl_exact (isFp_rti (by omega))]
  unfold rtiS pos
  rw [SFp.mk.injEq]
  refine ⟨rfl, ?_⟩
  show rti (rneRat (qf - 2 ^ 1073) (2 ^ 1074) * 2 ^ 1074) = rneRat (qf - 2 ^ 1073) (2 ^ 1074) * 2 ^ 1074
  exact rti_int _

theorem magicQ_spec_ge {qf : Nat} (hfp : IsFp qf) (h1 : 2 ^ 1073 ≤ qf) (h2 : qf < 2 ^ 1125) :
    ∃ n : Nat, toInt (magicQ qf) = ((n * 2 ^ 1074 : Nat) : Int)
      ∧ n * 2 ^ 1074 ≤ qf ∧ qf ≤ n * 2 ^ 1074 + 2 ^ 1074 := by
  refine ⟨rneRat (qf - 2 ^ 1073) (2 ^ 1074), ?_, ?_⟩
  · rw [magicQ_ge_half hfp h1 h2, toInt_pos]
    rfl
  · have h := rneRat_err (qf - 2 ^ 1073) (2 ^ 1074) (Nat.two_pow_pos _)
    omega

/-- `qf < 0.5`: the chain passes through the NEGATIVE value `fl(qf − 0.5)`,
    `+2^52` lands on `2^52 − 0.5` or `2^52`, `−2^52` gives exactly `−0.5` or
    `+0`, and `rti` maps both to a zero (`−0` or `+0`): the integer is 0. -/
theorem magicQ_lt_half {qf : Nat} (h : qf < 2 ^ 1073) : toInt (magicQ qf) = 0 := by
  unfold magicQ sub
  rw [neg_pos_eq, neg_pos_eq, add_pos_neg_lt _ _ h]
  have hm1a : 0 < fl (2 ^ 1073 - qf) := fl_pos (by omega)
  have hm1b : fl (2 ^ 1073 - qf) ≤ 2 ^ 1073 := fl_le_of_le_fp (by omega) (isFp_pow2 1073)
  generalize fl (2 ^ 1073 - qf) = m1 at *
  rw [add_neg_pos_ge _ _ (by omega)]
  have hw : fl (2 ^ 1126 - m1) = 2 ^ 1126 - 2 ^ 1073 ∨ fl (2 ^ 1126 - m1) = 2 ^ 1126 := by
    rw [fl_eq_of_bounds (L := 1125) (by omega) (by omega)]
    rw [show (1125 : Nat) - 52 = 1073 from rfl]
    have hge := rneRat_ge (2 ^ 1126 - m1) (2 ^ 1073)
    have hle := rneRat_le (2 ^ 1126 - m1) (2 ^ 1073)
    have hq1 : 2 ^ 53 - 1 ≤ (2 ^ 1126 - m1) / 2 ^ 1073 := by omega
    have hq2 : (2 ^ 1126 - m1) / 2 ^ 1073 ≤ 2 ^ 53 - 1 := by omega
    omega
  generalize fl (2 ^ 1126 - m1) = w at *
  rcases hw with hw | hw
  · rw [add_pos_neg_lt _ _ (by omega)]
    have : 2 ^ 1126 - w = 2 ^ 1073 := by omega
    rw [this, fl_exact (isFp_pow2 1073)]
    unfold rtiS
    rw [rti_half]
    decide
  · rw [add_pos_neg_ge _ _ (by omega)]
    have : w - 2 ^ 1126 = 0 := by omega
    rw [this, fl_zero]
    simp [rtiS, toInt, pos, rti, rneRat_zero]

/-- The integer the machine's `int64` cast reads off the chain (`q.to(int64)`). -/
def machineQ (qf : Nat) : Nat := (magicQ qf).toInt.toNat / 2 ^ 1074

/-- **magicQ_spec / machineQ_spec.**  For EVERY representable `qf < 2^51`
    the chain's value is (nonneg and) exactly the integer `machineQ qf` at
    scale (so the int64 cast is exact), and that integer satisfies the round
    property `|qi − (qf − ½)| ≤ ½`, i.e. `qi ≤ qf ≤ qi + 1`. -/
theorem machineQ_spec {qf : Nat} (hfp : IsFp qf) (h2 : qf < 2 ^ 1125) :
    toInt (magicQ qf) = ((machineQ qf * 2 ^ 1074 : Nat) : Int)
      ∧ machineQ qf * 2 ^ 1074 ≤ qf ∧ qf ≤ machineQ qf * 2 ^ 1074 + 2 ^ 1074 := by
  unfold machineQ
  rcases Nat.lt_or_ge qf (2 ^ 1073) with h | h
  · rw [magicQ_lt_half h]
    refine ⟨?_, ?_, ?_⟩ <;> omega
  · obtain ⟨n, hn, hlo, hhi⟩ := magicQ_spec_ge hfp h h2
    rw [hn, Int.toNat_natCast, Nat.mul_div_cancel _ (Nat.two_pow_pos _)]
    exact ⟨rfl, hlo, hhi⟩

/-- **div_margin (interp_z3 T3/A2, hypothesis-layered).**  Hypothesis
    parameter `H_L10`: `|qf − a/b| ≤ 1e-5`, stated exactly over `Nat` as
    `10^5·|qf·b − a·2^1074| ≤ b·2^1074` (`qf` is the fp64 quotient estimate
    at scale 2^-1074).  Conclusion: ANY integer `qi` with `qi ≤ qf ≤ qi + 1`
    (the round property `|qi − (qf − ½)| ≤ ½`) lies in `{q−1, q, q+1}`,
    `q = a / b`.  H_L10 is discharged OUTSIDE Lean: `interp_proof.py` L9
    (`|r·b − 1| ≤ 2.11e-15`, exhausted over all 2^32 − 1 divisors, `--full`)
    + L10 (`2^32(ε_r + 3·2^-53) ≤ 1e-5`). -/
theorem div_margin (a b qf qi : Nat) (hb : 1 ≤ b)
    (H_L10 : 100000 * (qf * b) ≤ 100000 * (a * 2 ^ 1074) + b * 2 ^ 1074
           ∧ 100000 * (a * 2 ^ 1074) ≤ 100000 * (qf * b) + b * 2 ^ 1074)
    (hqi : qi * 2 ^ 1074 ≤ qf ∧ qf ≤ qi * 2 ^ 1074 + 2 ^ 1074) :
    qi + 1 = a / b ∨ qi = a / b ∨ a / b + 1 = qi := by
  have hdiv := Nat.mod_add_div a b
  have hmod := Nat.mod_lt a (by omega : 0 < b)
  generalize a / b = q at *
  generalize a % b = r at *
  have e1 : qi * b * 2 ^ 1074 ≤ qf * b := by
    have := Nat.mul_le_mul_right b hqi.1
    rw [Nat.mul_right_comm] at this; exact this
  have e2 : qf * b ≤ qi * b * 2 ^ 1074 + 2 ^ 1074 * b := by
    have := Nat.mul_le_mul_right b hqi.2
    rw [Nat.add_mul, Nat.mul_right_comm] at this; exact this
  have ea : a * 2 ^ 1074 = r * 2 ^ 1074 + q * b * 2 ^ 1074 := by
    rw [← hdiv, Nat.add_mul, Nat.mul_comm b q]
  rcases Nat.lt_or_ge (q + 1) qi with hgt | hle
  · exfalso
    have h1 : (q + 2) * b ≤ qi * b := Nat.mul_le_mul_right b (by omega)
    rw [Nat.add_mul] at h1
    have h1' : (q * b + 2 * b) * 2 ^ 1074 ≤ qi * b * 2 ^ 1074 := Nat.mul_le_mul_right _ h1
    rw [Nat.add_mul] at h1'
    omega
  · rcases Nat.lt_or_ge (qi + 1) q with hlt | hge
    · exfalso
      have h1 : (qi + 2) * b ≤ q * b := Nat.mul_le_mul_right b (by omega)
      rw [Nat.add_mul] at h1
      have h1' : (qi * b + 2 * b) * 2 ^ 1074 ≤ q * b * 2 ^ 1074 := Nat.mul_le_mul_right _ h1
      rw [Nat.add_mul] at h1'
      omega
    · omega

/-- **div_mod_exact (hypothesis-layered on H_L10).**  For every `a < 2^32`,
    `1 ≤ b < 2^32` and every representable fp64 quotient estimate `qf`
    satisfying H_L10, the machine's pipeline — signed magic floor + `rti`
    + int64 cast (`machineQ`) + the exact-arithmetic ±1 corrector
    (`divCorrector`, interp_lean) — yields EXACTLY `a / b`, and the
    remainder `a − q·b` is EXACTLY `a % b`. -/
theorem div_mod_exact (a b qf : Nat) (ha : a < 2 ^ 32) (hb : 1 ≤ b) (hb2 : b < 2 ^ 32)
    (hfp : IsFp qf)
    (H_L10 : 100000 * (qf * b) ≤ 100000 * (a * 2 ^ 1074) + b * 2 ^ 1074
           ∧ 100000 * (a * 2 ^ 1074) ≤ 100000 * (qf * b) + b * 2 ^ 1074) :
    divCorrector a b (machineQ qf) = a / b
      ∧ a - divCorrector a b (machineQ qf) * b = a % b := by
  have hq : qf < 2 ^ 1125 := by
    have h1 : qf ≤ qf * b := Nat.le_mul_of_pos_right qf hb
    omega
  obtain ⟨_, hlo, hhi⟩ := machineQ_spec hfp hq
  exact div_corrector a b _ hb (div_margin a b qf _ hb H_L10 ⟨hlo, hhi⟩)

/-- The same for an actual binary64 encoding `f` of the quotient estimate. -/
theorem div_mod_exact_fp64 (a b : Nat) (f : Fp64) (ha : a < 2 ^ 32) (hb : 1 ≤ b) (hb2 : b < 2 ^ 32)
    (H_L10 : 100000 * (f.mag * b) ≤ 100000 * (a * 2 ^ 1074) + b * 2 ^ 1074
           ∧ 100000 * (a * 2 ^ 1074) ≤ 100000 * (f.mag * b) + b * 2 ^ 1074) :
    divCorrector a b (machineQ f.mag) = a / b
      ∧ a - divCorrector a b (machineQ f.mag) * b = a % b :=
  div_mod_exact a b f.mag ha hb hb2 f.mag_isFp H_L10

-- ---------------------------------------------------------------------------
-- 3. §591 SiLU columns under A1  (mirrors interp_z3 T3/A1 + interp_z3_fp2)
-- ---------------------------------------------------------------------------

/-- **A1 (L1, exhausted externally).**  `silu x = x` for every fp64 `x ≥ 36`
    and `silu(±0) = ±0`.  `silu` is otherwise unconstrained. -/
def A1 (silu : SFp → SFp) : Prop :=
  (∀ x : SFp, x.sign = false → 36 * 2 ^ 1074 ≤ x.mag → silu x = x)
  ∧ (∀ x : SFp, x.mag = 0 → silu x = x)

/-- The add column's pre-activation `fl(fl(C·xu) + fl(C·xv))`, `xu = fl(u/255)`
    (the `add_bk` unit's `x @ W_up^T`). -/
def addColArg (u v : Nat) : SFp :=
  add (mul Cfp (pos (laneQ 255 u))) (mul Cfp (pos (laneQ 255 v)))

/-- The add column's output `silu(arg) / S`. -/
def addCol (silu : SFp → SFp) (u v : Nat) : SFp := div (silu (addColArg u v)) Sfp

/-- The sub column's pre-activation `fl(fl(fl(C·xu) + fl(−C·xv)) + C)` (the
    `sub_bk` unit: `+C·xu − C·xv` row plus the `+C` bias). -/
def subColArg (u v : Nat) : SFp :=
  add (add (mul Cfp (pos (laneQ 255 u))) (mul (neg Cfp) (pos (laneQ 255 v)))) Cfp

/-- The sub column's output `silu(arg) / S`. -/
def subCol (silu : SFp → SFp) (u v : Nat) : SFp := div (silu (subColArg u v)) Sfp

/-- Division of a nonneg value by the constant `S = 1e6`. -/
theorem div_pos_S (m : Nat) : div (pos m) Sfp = ⟨false, flRat m 1000000⟩ := by
  unfold div Sfp pos
  rw [fdiv_const]
  rfl

/-- Lane bound (generic): `|255·fl(u/255) − u| ≤ 255·2^-53` (half the grid
    below 1) — this is the symbolic form of the interp_z3_fp2 "lane-up" step. -/
theorem lane_bound (u : Nat) (hu : u < 256) :
    2 * (255 * laneQ 255 u) ≤ 2 * (u * 2 ^ 1074) + 255 * 2 ^ 1022
      ∧ 2 * (u * 2 ^ 1074) ≤ 2 * (255 * laneQ 255 u) + 255 * 2 ^ 1022 := by
  unfold laneQ
  have h := flRat_err (u * 2 ^ 1074) 255 (by decide)
  have hb : u * 2 ^ 1074 / 255 < 2 ^ 1075 := by omega
  have hulp : ulpOf (u * 2 ^ 1074 / 255) ≤ 2 ^ 1022 := ulpOf_le_of_lt (L := 1074) hb
  omega

theorem laneQ_zero : laneQ 255 0 = 0 := by
  unfold laneQ; rw [Nat.zero_mul, flRat_zero]

theorem laneQ_255 : laneQ 255 255 = 2 ^ 1074 := by
  unfold laneQ
  have hq : 255 * 2 ^ 1074 / 255 = 2 ^ 1074 := Nat.mul_div_cancel_left _ (by decide)
  rw [flRat_exact _ _ (by decide) (Nat.dvd_mul_right _ _) (by rw [hq]; exact isFp_pow2 1074)]

/-- The snap: within 0.1 of an integer → `rti` is that integer. -/
theorem snap_of_margin {r n : Nat}
    (h1 : 10 * r < 10 * (n * 2 ^ 1074) + 2 ^ 1074)
    (h2 : 10 * (n * 2 ^ 1074) < 10 * r + 2 ^ 1074) :
    rti r = n * 2 ^ 1074 := by
  unfold rti
  rw [rneRat_near r (2 ^ 1074) n (Nat.two_pow_pos _) (by omega) (by omega)]

/-- **add_col [A1] (interp_z3 T3 add-col, in the model).**  For every byte
    pair, the add column's output is a nonneg value within 0.1 of `u + v`.
    Fully symbolic: generic `flRat_err` half-ulp bounds at each of the four
    roundings (lane ÷255, ×C, +, ÷S), with the ulp of each intermediate
    bounded from its binade; A1 fires because the pre-activation is
    ≥ 1e6 − 2^-23 ≥ 36 unless `u = v = 0`, where it is exactly `+0`. -/
theorem add_col (silu : SFp → SFp) (hA1 : A1 silu) (u v : Nat) (hu : u < 256) (hv : v < 256) :
    (addCol silu u v).sign = false
      ∧ 10 * (addCol silu u v).mag < 10 * ((u + v) * 2 ^ 1074) + 2 ^ 1074
      ∧ 10 * ((u + v) * 2 ^ 1074) < 10 * (addCol silu u v).mag + 2 ^ 1074 := by
  obtain ⟨A1a, A1z⟩ := hA1
  have hLu := lane_bound u hu
  have hLv := lane_bound v hv
  unfold addCol addColArg
  rw [lane_pos, lane_pos, add_pos_pos]
  have hxu0 : u = 0 → laneQ 255 u = 0 := by intro h0; rw [h0]; exact laneQ_zero
  have hxv0 : v = 0 → laneQ 255 v = 0 := by intro h0; rw [h0]; exact laneQ_zero
  generalize hxu : laneQ 255 u = xu at *
  generalize hxv : laneQ 255 v = xv at *
  have hTu := fl_err (255000000 * xu)
  have hTv := fl_err (255000000 * xv)
  have hbu : 255000000 * xu < 2 ^ 1102 := by omega
  have hbv : 255000000 * xv < 2 ^ 1102 := by omega
  have hgu : ulpOf (255000000 * xu) ≤ 2 ^ 1049 := ulpOf_le_of_lt (L := 1101) hbu
  have hgv : ulpOf (255000000 * xv) ≤ 2 ^ 1049 := ulpOf_le_of_lt (L := 1101) hbv
  generalize htu : fl (255000000 * xu) = tu at *
  generalize htv : fl (255000000 * xv) = tv at *
  have hS := fl_err (tu + tv)
  have hbs : tu + tv < 2 ^ 1103 := by omega
  have hgs : ulpOf (tu + tv) ≤ 2 ^ 1050 := ulpOf_le_of_lt (L := 1102) hbs
  generalize hs : fl (tu + tv) = s at *
  rcases Nat.eq_zero_or_pos (u + v) with h0 | hpos
  · have hxu' : xu = 0 := hxu0 (by omega)
    have hxv' : xv = 0 := hxv0 (by omega)
    have htu' : tu = 0 := by rw [← htu, hxu', Nat.mul_zero, fl_zero]
    have htv' : tv = 0 := by rw [← htv, hxv', Nat.mul_zero, fl_zero]
    have hs' : s = 0 := by rw [← hs, htu', htv', fl_zero]
    rw [hs', A1z _ rfl, div_pos_S, flRat_zero]
    refine ⟨rfl, ?_, ?_⟩ <;> dsimp only <;> omega
  · have h36 : 36 * 2 ^ 1074 ≤ s := by omega
    rw [A1a _ rfl h36, div_pos_S]
    have hR := flRat_err s 1000000 (by decide)
    have hbr : s / 1000000 < 2 ^ 1083 := by omega
    have hgr : ulpOf (s / 1000000) ≤ 2 ^ 1030 := ulpOf_le_of_lt (L := 1082) hbr
    refine ⟨rfl, ?_, ?_⟩ <;> dsimp only <;> omega

/-- **add_col_snap.**  The integer snap `rti` of the add column is exactly
    `u + v` (the L2/P2 statement, now a theorem under A1). -/
theorem add_col_snap (silu : SFp → SFp) (hA1 : A1 silu) (u v : Nat) (hu : u < 256) (hv : v < 256) :
    rti (addCol silu u v).mag = (u + v) * 2 ^ 1074 := by
  obtain ⟨_, h1, h2⟩ := add_col silu hA1 u v hu hv
  exact snap_of_margin h1 h2

/-- **sub_col [A1] (interp_z3 T3 sub-col, in the model).**  For every byte
    pair, the sub column's output is a nonneg value within 0.1 of
    `u + 255 − v`.  The intermediate `fl(C·xu) + fl(−C·xv)` is signed: when
    `tu < tv` it is the negative `−fl(tv − tu)`, and the `+C` bias brings it
    back to a nonneg value because `fl(tv − tu) ≤ C` exactly (`v = 255` gives
    `tv = C` exactly, `v ≤ 254` gives `tv < C` by the bounds).  The exact-zero
    case `(u, v) = (0, 255)` has pre-activation exactly `+0`. -/
theorem sub_col (silu : SFp → SFp) (hA1 : A1 silu) (u v : Nat) (hu : u < 256) (hv : v < 256) :
    (subCol silu u v).sign = false
      ∧ 10 * (subCol silu u v).mag < 10 * ((u + 255 - v) * 2 ^ 1074) + 2 ^ 1074
      ∧ 10 * ((u + 255 - v) * 2 ^ 1074) < 10 * (subCol silu u v).mag + 2 ^ 1074 := by
  obtain ⟨A1a, A1z⟩ := hA1
  have hLu := lane_bound u hu
  have hLv := lane_bound v hv
  unfold subCol subColArg
  rw [lane_pos, lane_neg]
  have hxu0 : u = 0 → laneQ 255 u = 0 := by intro h0; rw [h0]; exact laneQ_zero
  have hxv255 : v = 255 → laneQ 255 v = 2 ^ 1074 := by intro h0; rw [h0]; exact laneQ_255
  generalize hxu : laneQ 255 u = xu at *
  generalize hxv : laneQ 255 v = xv at *
  have hTu := fl_err (255000000 * xu)
  have hTv := fl_err (255000000 * xv)
  have hbu : 255000000 * xu < 2 ^ 1102 := by omega
  have hbv : 255000000 * xv < 2 ^ 1102 := by omega
  have hgu : ulpOf (255000000 * xu) ≤ 2 ^ 1049 := ulpOf_le_of_lt (L := 1101) hbu
  have hgv : ulpOf (255000000 * xv) ≤ 2 ^ 1049 := ulpOf_le_of_lt (L := 1101) hbv
  have htvC : fl (255000000 * xv) ≤ 255000000 * 2 ^ 1074 := by
    rcases Nat.lt_or_ge v 255 with hv' | hv'
    · omega
    · rw [hxv255 (by omega), fl_int (by decide)]
      exact Nat.le_refl _
  generalize htu : fl (255000000 * xu) = tu at *
  generalize htv : fl (255000000 * xv) = tv at *
  unfold Cfp
  rcases Nat.lt_or_ge tu tv with hlt | hge
  · -- negative intermediate `−fl(tv − tu)`
    rw [add_pos_neg_lt _ _ hlt]
    have hD := fl_err (tv - tu)
    have hbd : tv - tu < 2 ^ 1102 := by omega
    have hgd : ulpOf (tv - tu) ≤ 2 ^ 1049 := ulpOf_le_of_lt (L := 1101) hbd
    have hdC : fl (tv - tu) ≤ 255000000 * 2 ^ 1074 :=
      fl_le_of_le_fp (by omega) (isFp_int (by decide))
    generalize hd : fl (tv - tu) = d at *
    rw [add_neg_pos_ge _ _ hdC]
    have hS := fl_err (255000000 * 2 ^ 1074 - d)
    have hbs : 255000000 * 2 ^ 1074 - d < 2 ^ 1102 := by omega
    have hgs : ulpOf (255000000 * 2 ^ 1074 - d) ≤ 2 ^ 1049 := ulpOf_le_of_lt (L := 1101) hbs
    generalize hs : fl (255000000 * 2 ^ 1074 - d) = s at *
    rcases Nat.eq_zero_or_pos (u + 255 - v) with h0 | hpos
    · -- (u, v) = (0, 255): exactly +0
      have hxu' : xu = 0 := hxu0 (by omega)
      have hxv' : xv = 2 ^ 1074 := hxv255 (by omega)
      have htu' : tu = 0 := by rw [← htu, hxu', Nat.mul_zero, fl_zero]
      have htv' : tv = 255000000 * 2 ^ 1074 := by rw [← htv, hxv', fl_int (by decide)]
      have hd' : d = 255000000 * 2 ^ 1074 := by
        rw [← hd, htv', htu', Nat.sub_zero, fl_int (by decide)]
      have hs' : s = 0 := by rw [← hs, hd', Nat.sub_self, fl_zero]
      rw [hs', A1z _ rfl, div_pos_S, flRat_zero]
      refine ⟨rfl, ?_, ?_⟩ <;> dsimp only <;> omega
    · have h36 : 36 * 2 ^ 1074 ≤ s := by omega
      rw [A1a _ rfl h36, div_pos_S]
      have hR := flRat_err s 1000000 (by decide)
      have hbr : s / 1000000 < 2 ^ 1083 := by omega
      have hgr : ulpOf (s / 1000000) ≤ 2 ^ 1030 := ulpOf_le_of_lt (L := 1082) hbr
      refine ⟨rfl, ?_, ?_⟩ <;> dsimp only <;> omega
  · -- nonneg intermediate `+fl(tu − tv)` (forces `v ≤ u`, so `u+255−v ≥ 255`)
    rw [add_pos_neg_ge _ _ hge]
    have hD := fl_err (tu - tv)
    have hbd : tu - tv < 2 ^ 1102 := by omega
    have hgd : ulpOf (tu - tv) ≤ 2 ^ 1049 := ulpOf_le_of_lt (L := 1101) hbd
    generalize hd : fl (tu - tv) = d at *
    rw [add_pos_pos]
    have hS := fl_err (d + 255000000 * 2 ^ 1074)
    have hbs : d + 255000000 * 2 ^ 1074 < 2 ^ 1103 := by omega
    have hgs : ulpOf (d + 255000000 * 2 ^ 1074) ≤ 2 ^ 1050 := ulpOf_le_of_lt (L := 1102) hbs
    generalize hs : fl (d + 255000000 * 2 ^ 1074) = s at *
    have h36 : 36 * 2 ^ 1074 ≤ s := by omega
    rw [A1a _ rfl h36, div_pos_S]
    have hR := flRat_err s 1000000 (by decide)
    have hbr : s / 1000000 < 2 ^ 1083 := by omega
    have hgr : ulpOf (s / 1000000) ≤ 2 ^ 1030 := ulpOf_le_of_lt (L := 1082) hbr
    refine ⟨rfl, ?_, ?_⟩ <;> dsimp only <;> omega

/-- **sub_col_snap.**  The integer snap of the sub column is exactly
    `u + 255 − v`. -/
theorem sub_col_snap (silu : SFp → SFp) (hA1 : A1 silu) (u v : Nat) (hu : u < 256) (hv : v < 256) :
    rti (subCol silu u v).mag = (u + 255 - v) * 2 ^ 1074 := by
  obtain ⟨_, h1, h2⟩ := sub_col silu hA1 u v hu hv
  exact snap_of_margin h1 h2

end SFp

-- ---------------------------------------------------------------------------
-- Axiom audit: every theorem must list only [propext, Classical.choice,
-- Quot.sound] — never sorryAx / Lean.ofReduceBool.
-- ---------------------------------------------------------------------------
#print axioms flRat_cancel
#print axioms fl_le_of_le_fp
#print axioms SFp.sub_self
#print axioms SFp.mul_neg_posZero
#print axioms SFp.fold32_toInt
#print axioms SFp.fold32_bits_sign
#print axioms SFp.fold32_lt_hw
#print axioms SFp.sub_toInt_neg_iff
#print axioms SFp.machine_lt
#print axioms SFp.lane_neg
#print axioms SFp.lane_neg_zero
#print axioms SFp.magicQ_lt_half
#print axioms SFp.machineQ_spec
#print axioms SFp.div_margin
#print axioms SFp.div_mod_exact
#print axioms SFp.div_mod_exact_fp64
#print axioms SFp.add_col
#print axioms SFp.add_col_snap
#print axioms SFp.sub_col
#print axioms SFp.sub_col_snap
