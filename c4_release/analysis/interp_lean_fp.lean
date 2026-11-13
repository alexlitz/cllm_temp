/-
  interp_lean_fp.lean — Lean 4 CORE mechanization of the min-flop machine's
  fp64 layer (wave W-LeanFP).  Companion to `interp_lean.lean` (the integer
  composition layer); mirrors `interp_z3.py` tier T2 (§555 magic floor) and
  the `interp_proof.py` L2/P2 byte-lane round-trip.

  Zero `sorry`, zero `native_decide`, no mathlib.  Trusted automation:
  `omega`, `simp`/`dsimp`, kernel `decide` (incl. `decide +kernel`, which
  is the same kernel evaluation without the elaborator pre-pass), explicit
  `Nat` rewriting.

  ===========================================================================
  THE MODEL (scope stated honestly)
  ===========================================================================
  A nonnegative IEEE-754 binary64 magnitude is modelled as a `Nat` at the
  scale 2^-1074 (the subnormal quantum): the Nat `n` denotes the real
  n · 2^-1074.  "1" is 2^1074, "0.5" is 2^1073, "2^52" is 2^1126.

  * `ulpOf n = 2^(log2 n - 52)` is the binary64 grid spacing at `n`
    (truncating Nat subtraction makes the grid 1 below 2^52 — which IS the
    IEEE subnormal grid, so subnormals and zero are covered exactly, not
    approximated).
  * `IsFp n := ulpOf n ∣ n` — `n` is a representable magnitude.
  * `rneRat N D` — the nearest integer to the exact rational N/D, ties to
    even (the integer-level RNE).
  * `flRat N D` — round-to-nearest-even of the exact rational N/D to the
    binary64 grid of its binade: `rneRat N (D·ulp) · ulp`.  This models
    every correctly-rounded IEEE operation on nonneg operands whose exact
    result is N/D: `fl (a+b) = flRat (a+b) 1`, `fl (a·b) = flRat (a·b) 2^1074`,
    `fl (a/b) = flRat (a·2^1074) b`.  `fl n := flRat n 1`.
  * `Fp64` — the sign / 11-bit biased exponent / 52-bit mantissa triple
    with its 64-bit pattern `bits`; `mag` is its magnitude in the model.
    `mag_isFp` + `ofMag_mag` prove: the model's representable set equals
    exactly the finite binary64 magnitudes (every encoding is `IsFp`, every
    `IsFp n < 2^2098` is encodable).

  NOT modelled (none is used by the constructions proved here): the sign of
  arithmetic results (all lemmas are over magnitudes / nonneg operands —
  RNE is sign-symmetric, so this is a presentation choice, but it is a
  scope limit), overflow to ∞ (the model keeps rounding above 2^1024; every
  value here is < 2^52·255), NaN, and the real-number embedding itself
  (reals are not in core; "the exact rational N/D" is carried as the pair).
  Fidelity of the DEFINITIONS to hardware RNE is checked externally by
  `analysis/interp_lean_fp_check.py` against numpy float64 (that check is
  what certifies the model, not a theorem).

  ===========================================================================
  THEOREM INVENTORY (see docs/INTERP_PROOF.md "Lean fp64 layer")
  ===========================================================================
  Fully proved (symbolic, ∀):
    rneRat_exact / rneRat_err / rneRat_of_lt_half / rneRat_of_gt_half /
    rneRat_near / rneRat_add_mul / rneRat_le          integer RNE facts
    fl_exact                                           round of representable = id
    fl_near_same_binade                                within ulp/2, same binade → that value
    fl_near                                            within ulp/4 of ANY representable → that value
    flRat_err                                          generic |fl(N/D) − N/D| ≤ ulp/2
    isFp_of_dvd_pow, Fp64.mag_isFp, Fp64.ofMag_mag     representability
    half_sub_exact, magic_floor_step, magic_floor_y,
    magic_floor, magic_floor_fp64                      §555 magic floor (T2)
    fl_of_nearFp, lane_roundtrip_of_near               fl(den·q) = c  GIVEN NearFp (den·q) c
  Fully proved (symbolic lemma + kernel-decided finite hypothesis):
    byte_lane_near (255 cases) → byte_lane_roundtrip   fl(255·fl(c/255)) = c, c ∈ [0,255]
    nib_lane_near  (15 cases)  → nib_lane_roundtrip    fl(15·fl(c/15))  = c, c ∈ [0,15]
  Not attempted: signed operands, overflow/NaN, the transcendental (§653)
  boundary, the T3 SiLU-column lemmas.

  Toolchain: Lean (version 4.36.0-rc2), core only.
-/

-- the file's literals go up to 2^2098; lift simp/whnf's literal-power guard
set_option exponentiation.threshold 2200

-- ---------------------------------------------------------------------------
-- 0. Integer round-to-nearest-even of an exact rational
-- ---------------------------------------------------------------------------

/-- The nearest integer to the exact rational `N/D` (`D > 0`), ties to
    even.  `N % D` against `D/2` decides the direction; a tie keeps the
    even quotient. -/
def rneRat (N D : Nat) : Nat :=
  if 2 * (N % D) < D then N / D
  else if D < 2 * (N % D) then N / D + 1
  else if N / D % 2 = 0 then N / D else N / D + 1

/-- Rounding an integer (exactly representable value) is the identity. -/
theorem rneRat_exact (N D : Nat) (hD : 0 < D) (h : D ∣ N) : rneRat N D = N / D := by
  unfold rneRat
  rw [Nat.mod_eq_zero_of_dvd h]
  rw [ite_eq_left (by omega)]

/-- The round is never more than one above the floor quotient. -/
theorem rneRat_le (N D : Nat) : rneRat N D ≤ N / D + 1 := by
  unfold rneRat
  split
  · omega
  · split
    · omega
    · split <;> omega

/-- Generic half-unit error bound: `|rneRat N D · D − N| ≤ D/2`, i.e.
    `2·(D·rne) ≤ 2N + D` and `2N ≤ 2·(D·rne) + D`.  This is the ONLY bound
    that holds for every input; the lane theorems below need a sharper,
    input-specific one (which is why they are kernel-decided per lane). -/
theorem rneRat_err (N D : Nat) (hD : 0 < D) :
    2 * (D * rneRat N D) ≤ 2 * N + D ∧ 2 * N ≤ 2 * (D * rneRat N D) + D := by
  have h1 := Nat.mod_add_div N D
  have h2 := Nat.mod_lt N hD
  unfold rneRat
  split
  · omega
  · split
    · rw [Nat.mul_add_one]; omega
    · split
      · omega
      · rw [Nat.mul_add_one]; omega

/-- A value strictly less than half a unit ABOVE the integer `m` rounds to `m`. -/
theorem rneRat_of_lt_half (N D m r : Nat) (hD : 0 < D) (hN : N = D * m + r)
    (hr : 2 * r < D) : rneRat N D = m := by
  have hq : N / D = m := by
    rw [hN, Nat.mul_add_div hD, Nat.div_eq_of_lt (by omega), Nat.add_zero]
  have hm : N % D = r := by
    rw [hN, Nat.mul_add_mod]
    exact Nat.mod_eq_of_lt (by omega)
  unfold rneRat
  rw [hq, hm, ite_eq_left hr]

/-- A value strictly less than half a unit BELOW the integer `m` rounds to `m`. -/
theorem rneRat_of_gt_half (N D m d : Nat) (hD : 0 < D) (hN : N + d = D * m)
    (hd : 0 < d) (hd2 : 2 * d < D) : rneRat N D = m := by
  obtain ⟨m', rfl⟩ : ∃ m', m = m' + 1 := by
    refine ⟨m - 1, ?_⟩
    rcases m with _ | m
    · simp at hN; omega
    · omega
  have hN' : N = D * m' + (D - d) := by
    rw [Nat.mul_add_one] at hN; omega
  have hq : N / D = m' := by
    rw [hN', Nat.mul_add_div hD, Nat.div_eq_of_lt (by omega), Nat.add_zero]
  have hmod : N % D = D - d := by
    rw [hN', Nat.mul_add_mod]
    exact Nat.mod_eq_of_lt (by omega)
  unfold rneRat
  rw [hq, hmod, ite_eq_right (by omega), ite_eq_left (by omega)]

/-- **Two-sided nearness.**  If `N/D` lies strictly within half a unit of
    the integer `m` (`|N/D − m| < 1/2`, stated as `2·D·m < 2N + D` and
    `2N < 2·D·m + D`), the RNE round is `m`. -/
theorem rneRat_near (N D m : Nat) (hD : 0 < D)
    (hlo : 2 * (D * m) < 2 * N + D) (hhi : 2 * N < 2 * (D * m) + D) :
    rneRat N D = m := by
  rcases Nat.lt_or_ge N (D * m) with h | h
  · exact rneRat_of_gt_half N D m (D * m - N) hD (by omega) (by omega) (by omega)
  · exact rneRat_of_lt_half N D m (N - D * m) hD (by omega) (by omega)

/-- Adding an EVEN integer multiple of the unit commutes with RNE (the
    tie-to-even parity is preserved).  This is the magic-floor engine. -/
theorem rneRat_add_mul (N D a : Nat) (hD : 0 < D) (ha : a % 2 = 0) :
    rneRat (N + D * a) D = rneRat N D + a := by
  have hq : (N + D * a) / D = N / D + a := Nat.add_mul_div_left N a hD
  have hm : (N + D * a) % D = N % D := Nat.add_mul_mod_self_left N D a
  unfold rneRat
  rw [hq, hm]
  split
  · rfl
  · split
    · omega
    · split <;> split <;> omega

-- ---------------------------------------------------------------------------
-- 1. The binary64 grid, representability, and `fl`
-- ---------------------------------------------------------------------------

/-- Grid exponent at magnitude `v` (scale 2^-1074): `log2 v − 52`,
    truncating to 0 below 2^52 (the subnormal floor). -/
def gridExp (v : Nat) : Nat := Nat.log2 v - 52

/-- The binary64 grid spacing (ulp) at magnitude `v`. -/
def ulpOf (v : Nat) : Nat := 2 ^ gridExp v

theorem ulpOf_pos (v : Nat) : 0 < ulpOf v := Nat.two_pow_pos _

/-- `n` is a representable binary64 magnitude: a multiple of its own ulp. -/
def IsFp (n : Nat) : Prop := ulpOf n ∣ n

/-- RNE round of the exact rational `N/D` (`D > 0`) to the binary64 grid
    of its binade.  The grid is read off the floor `N/D` (exact for every
    value ≥ 1 at this scale; below it the grid is 1 regardless). -/
def flRat (N D : Nat) : Nat :=
  rneRat N (D * ulpOf (N / D)) * ulpOf (N / D)

/-- RNE round of an exact (integer-at-scale) value. -/
def fl (n : Nat) : Nat := flRat n 1

-- log2 helpers (core gives the two characterizing iffs)

theorem log2_eq_of_bounds {n L : Nat} (hlo : 2 ^ L ≤ n) (hhi : n < 2 ^ (L + 1)) :
    Nat.log2 n = L := by
  have hn : n ≠ 0 := by have := Nat.two_pow_pos L; omega
  have h1 := (Nat.le_log2 hn).mpr hlo
  have h2 := (Nat.log2_lt hn).mpr hhi
  omega

theorem log2_mul_pow {c k : Nat} (hc : c ≠ 0) : Nat.log2 (c * 2 ^ k) = Nat.log2 c + k := by
  apply log2_eq_of_bounds
  · rw [Nat.pow_add]
    exact Nat.mul_le_mul_right _ (Nat.log2_self_le hc)
  · rw [Nat.add_right_comm, Nat.pow_add]
    exact Nat.mul_lt_mul_of_pos_right Nat.lt_log2_self (Nat.two_pow_pos k)

theorem ulpOf_eq_of_bounds {v L : Nat} (hlo : 2 ^ L ≤ v) (hhi : v < 2 ^ (L + 1)) :
    ulpOf v = 2 ^ (L - 52) := by
  unfold ulpOf gridExp
  rw [log2_eq_of_bounds hlo hhi]

/-- `fl` at a known binade is RNE to the binade's grid. -/
theorem fl_eq_of_bounds {v L : Nat} (hlo : 2 ^ L ≤ v) (hhi : v < 2 ^ (L + 1)) :
    fl v = rneRat v (2 ^ (L - 52)) * 2 ^ (L - 52) := by
  unfold fl flRat
  simp only [Nat.div_one, Nat.one_mul]
  rw [ulpOf_eq_of_bounds hlo hhi]

/-- Representability workhorse: a multiple of `2^k` below `2^(k+53)` is a
    binary64 magnitude (its ulp divides `2^k`). -/
theorem isFp_of_dvd_pow {n k : Nat} (h : 2 ^ k ∣ n) (hn : n < 2 ^ (k + 53)) : IsFp n := by
  unfold IsFp ulpOf gridExp
  rcases Nat.eq_zero_or_pos n with h0 | hpos
  · rw [h0]; exact Nat.dvd_zero _
  · have hL : Nat.log2 n < k + 53 := (Nat.log2_lt (by omega)).mpr hn
    exact Nat.dvd_trans (Nat.pow_dvd_pow 2 (by omega)) h

/-- Between two multiples of `a`, the gap is at least `a`. -/
theorem dvd_lt_add_le {a b c : Nat} (hb : a ∣ b) (hc : a ∣ c) (h : b < c) : b + a ≤ c := by
  have h1 : a ∣ c - b := Nat.dvd_sub hc hb
  have h2 : a ≤ c - b := Nat.le_of_dvd (by omega) h1
  omega

-- ---------------------------------------------------------------------------
-- 2. The two rounding facts every downstream lemma uses
-- ---------------------------------------------------------------------------

/-- **Rounding fact 1.**  Rounding an exactly-representable value is the
    identity. -/
theorem fl_exact {n : Nat} (h : IsFp n) : fl n = n := by
  unfold fl flRat
  simp only [Nat.div_one, Nat.one_mul]
  rw [rneRat_exact n (ulpOf n) (ulpOf_pos n) h]
  exact Nat.div_mul_cancel h

/-- **Rounding fact 2 (same binade, half ulp).**  If `v` and the
    representable `r` share the binade `[2^L, 2^(L+1))` and `|v − r| < ulp/2`
    (ulp = 2^(L−52)), then `fl v = r`. -/
theorem fl_near_same_binade {v r L : Nat} (hr : IsFp r)
    (hrlo : 2 ^ L ≤ r) (hrhi : r < 2 ^ (L + 1))
    (hvlo : 2 ^ L ≤ v) (hvhi : v < 2 ^ (L + 1))
    (hlo : 2 * r < 2 * v + 2 ^ (L - 52)) (hhi : 2 * v < 2 * r + 2 ^ (L - 52)) :
    fl v = r := by
  rw [fl_eq_of_bounds hvlo hvhi]
  have hg : ulpOf r = 2 ^ (L - 52) := ulpOf_eq_of_bounds hrlo hrhi
  unfold IsFp at hr
  rw [hg] at hr
  obtain ⟨k, hk⟩ := hr
  generalize hG : 2 ^ (L - 52) = g at hk hlo hhi ⊢
  have hgpos : 0 < g := by rw [← hG]; exact Nat.two_pow_pos _
  rcases Nat.lt_or_ge v r with hvr | hvr
  · rw [rneRat_of_gt_half v g k (r - v) hgpos (by omega) (by omega) (by omega)]
    rw [hk, Nat.mul_comm]
  · rw [rneRat_of_lt_half v g k (v - r) hgpos (by omega) (by omega)]
    rw [hk, Nat.mul_comm]

/-- **Rounding fact 2 (any position, quarter ulp).**  If `v` lies strictly
    within a QUARTER ulp of the representable `r` (ulp taken at `r`), then
    `fl v = r` — with no binade side condition.  The quarter is what makes
    the statement uniform: when `r = 2^L` is the bottom of its binade and
    `v < r`, `v` sits in the finer binade below (grid ulp/2), where
    quarter-ulp is exactly the half-grid needed.  (`54 ≤ log2 r` keeps the
    quarter ulp integral; all constructions sit at log2 ≥ 1074.) -/
theorem fl_near {v r : Nat} (hr : IsFp r) (hL : 54 ≤ Nat.log2 r)
    (hlo : r < v + 2 ^ (Nat.log2 r - 54)) (hhi : v < r + 2 ^ (Nat.log2 r - 54)) :
    fl v = r := by
  generalize hLdef : Nat.log2 r = L at hL hlo hhi
  have hr0 : r ≠ 0 := by
    intro h0
    rw [h0, Nat.log2_zero] at hLdef
    omega
  have hrlo : 2 ^ L ≤ r := hLdef ▸ Nat.log2_self_le hr0
  have hrhi : r < 2 ^ (L + 1) := hLdef ▸ Nat.lt_log2_self
  have e52 : 2 ^ (L - 52) = 2 ^ (L - 54) * 4 := by
    rw [show L - 52 = (L - 54) + 2 by omega, Nat.pow_add]
  have e53 : 2 ^ (L - 53) = 2 ^ (L - 54) * 2 := by
    rw [show L - 53 = (L - 54) + 1 by omega, Nat.pow_add]
  have eL : 2 ^ L = 2 ^ (L - 53) * 2 ^ 53 := by
    rw [← Nat.pow_add]; congr 1; omega
  have eL1 : 2 ^ (L + 1) = 2 ^ L * 2 := Nat.pow_succ 2 L
  have hg : ulpOf r = 2 ^ (L - 52) := ulpOf_eq_of_bounds hrlo hrhi
  have hdvd_r : 2 ^ (L - 52) ∣ r := by
    have := hr; unfold IsFp at this; rw [hg] at this; exact this
  have hdvd_L : 2 ^ (L - 52) ∣ 2 ^ L := Nat.pow_dvd_pow 2 (by omega)
  have hdvd_L1 : 2 ^ (L - 52) ∣ 2 ^ (L + 1) := Nat.pow_dvd_pow 2 (by omega)
  have hrtop : r + 2 ^ (L - 52) ≤ 2 ^ (L + 1) := dvd_lt_add_le hdvd_r hdvd_L1 hrhi
  rcases Nat.lt_or_ge v r with hvr | hvr
  · rcases Nat.lt_or_ge (2 ^ L) r with hpow | hpow
    · -- r is not the bottom of its binade: v is still in binade L
      have hgap := dvd_lt_add_le hdvd_L hdvd_r hpow
      exact fl_near_same_binade hr hrlo hrhi (by omega) (by omega) (by omega) (by omega)
    · -- r = 2^L: v is in binade L−1 with grid 2^(L−53), and r = 2^(L−53)·2^53
      have hreq : r = 2 ^ L := by omega
      have hL1 : 2 ^ (L - 1 + 1) = 2 ^ L := by congr 1; omega
      have hLm : 2 ^ (L - 1) = 2 ^ (L - 54) * 2 ^ 53 := by
        rw [← Nat.pow_add]; congr 1; omega
      rw [fl_eq_of_bounds (L := L - 1) (by omega) (by rw [hL1]; omega)]
      rw [show L - 1 - 52 = L - 53 by omega]
      rw [rneRat_of_gt_half v (2 ^ (L - 53)) (2 ^ 53) (r - v) (Nat.two_pow_pos _)
            (by omega) (by omega) (by omega)]
      rw [Nat.mul_comm, ← Nat.pow_add, hreq]
      congr 1; omega
  · -- v ≥ r: v stays in binade L (r + ulp ≤ 2^(L+1))
    exact fl_near_same_binade hr hrlo hrhi (by omega) (by omega) (by omega) (by omega)

/-- Generic half-ulp bound for `flRat`: the rounded quotient is within
    `ulp/2` of the exact rational `N/D` (ulp at the exact value's binade):
    `2·D·fl ≤ 2N + D·ulp` and `2N ≤ 2·D·fl + D·ulp`. -/
theorem flRat_err (N D : Nat) (hD : 0 < D) :
    2 * (D * flRat N D) ≤ 2 * N + D * ulpOf (N / D)
      ∧ 2 * N ≤ 2 * (D * flRat N D) + D * ulpOf (N / D) := by
  unfold flRat
  have hpos : 0 < D * ulpOf (N / D) := Nat.mul_pos hD (ulpOf_pos _)
  have h := rneRat_err N (D * ulpOf (N / D)) hpos
  have e : D * (rneRat N (D * ulpOf (N / D)) * ulpOf (N / D))
      = D * ulpOf (N / D) * rneRat N (D * ulpOf (N / D)) := by
    rw [Nat.mul_comm (rneRat _ _), ← Nat.mul_assoc]
  rw [e]
  exact h

-- ---------------------------------------------------------------------------
-- 3. The binary64 bit-level triple and its bridge to the model
-- ---------------------------------------------------------------------------

/-- IEEE-754 binary64: sign, 11-bit biased exponent, 52-bit mantissa. -/
structure Fp64 where
  sign : Bool
  exp  : Nat
  mant : Nat
  exp_lt  : exp < 2048
  mant_lt : mant < 2 ^ 52

namespace Fp64

/-- The 64-bit pattern `sign | exp | mant`. -/
def bits (f : Fp64) : Nat := (if f.sign then 2 ^ 63 else 0) + f.exp * 2 ^ 52 + f.mant

theorem bits_lt (f : Fp64) : f.bits < 2 ^ 64 := by
  unfold bits
  have := f.exp_lt
  have := f.mant_lt
  split <;> omega

/-- Finite iff the exponent field is not all-ones (2047 = Inf/NaN). -/
def IsFinite (f : Fp64) : Prop := f.exp ≠ 2047

/-- Magnitude in the model (scale 2^-1074): subnormal/zero when `exp = 0`,
    else the hidden-bit significand times `2^(exp − 1)`. -/
def mag (f : Fp64) : Nat :=
  if f.exp = 0 then f.mant else (2 ^ 52 + f.mant) * 2 ^ (f.exp - 1)

/-- Every binary64 encoding's magnitude is representable in the model. -/
theorem mag_isFp (f : Fp64) : IsFp f.mag := by
  unfold mag
  have hm := f.mant_lt
  split
  · apply isFp_of_dvd_pow (k := 0)
    · rw [Nat.pow_zero]; exact Nat.one_dvd _
    · omega
  · apply isFp_of_dvd_pow (k := f.exp - 1) (Nat.dvd_mul_left _ _)
    rw [Nat.add_comm (f.exp - 1) 53, Nat.pow_add]
    exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.two_pow_pos _)

/-- Finite encodings have magnitude below `2^2098` (= 2^1024 at scale). -/
theorem mag_lt (f : Fp64) (hf : f.IsFinite) : f.mag < 2 ^ 2098 := by
  unfold mag
  have hm := f.mant_lt
  have he := f.exp_lt
  unfold IsFinite at hf
  split
  · omega
  · calc (2 ^ 52 + f.mant) * 2 ^ (f.exp - 1) < 2 ^ 53 * 2 ^ (f.exp - 1) :=
          Nat.mul_lt_mul_of_pos_right (by omega) (Nat.two_pow_pos _)
      _ ≤ 2 ^ 53 * 2 ^ 2045 :=
          Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) (by omega))
      _ = 2 ^ 2098 := by rw [← Nat.pow_add]

/-- Encode a representable magnitude below `2^2098`. -/
def ofMag (n : Nat) (hn : n < 2 ^ 2098) : Fp64 :=
  if h : n < 2 ^ 52 then ⟨false, 0, n, by decide, h⟩
  else ⟨false, Nat.log2 n - 51, n / 2 ^ (Nat.log2 n - 52) - 2 ^ 52,
        by have := (Nat.log2_lt (by omega)).mpr hn; omega,
        by
          have h1 : n / 2 ^ (Nat.log2 n - 52) < 2 ^ 53 := by
            rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← Nat.pow_add]
            have h52 : 52 ≤ Nat.log2 n :=
              (Nat.le_log2 (by omega)).mpr (Nat.le_of_not_lt h)
            rw [show 53 + (Nat.log2 n - 52) = Nat.log2 n + 1 by omega]
            exact Nat.lt_log2_self
          omega⟩

/-- Every representable magnitude below `2^2098` is some encoding's
    magnitude — with `mag_isFp`: representable ⇔ finite binary64. -/
theorem ofMag_mag (n : Nat) (hn : n < 2 ^ 2098) (h : IsFp n) : (ofMag n hn).mag = n := by
  unfold ofMag
  split
  · simp [mag]
  · rename_i hge
    have h52 : 52 ≤ Nat.log2 n := (Nat.le_log2 (by omega)).mpr (Nat.le_of_not_lt hge)
    unfold mag
    dsimp only
    rw [ite_eq_right (by omega)]
    rw [show Nat.log2 n - 51 - 1 = Nat.log2 n - 52 by omega]
    have hq : 2 ^ 52 ≤ n / 2 ^ (Nat.log2 n - 52) := by
      rw [Nat.le_div_iff_mul_le (Nat.two_pow_pos _), ← Nat.pow_add,
        show 52 + (Nat.log2 n - 52) = Nat.log2 n by omega]
      exact Nat.log2_self_le (by omega)
    rw [Nat.add_sub_cancel' hq]
    unfold IsFp ulpOf gridExp at h
    exact Nat.div_mul_cancel h

end Fp64

-- ---------------------------------------------------------------------------
-- 4. §555 magic floor  (mirrors interp_z3 T2)
-- ---------------------------------------------------------------------------

/-- IEEE `roundToIntegral(RNE)` at scale: nearest multiple of 2^1074 (= 1),
    ties to the even integer. -/
def rti (y : Nat) : Nat := rneRat y (2 ^ 1074) * 2 ^ 1074

/-- `x − 0.5` is exact for every representable `x ∈ [1, 2^51)` (its ulp is
    ≤ 2^-2 and divides 0.5). -/
theorem half_sub_exact {x : Nat} (hx : IsFp x) (h1 : 2 ^ 1074 ≤ x) (h2 : x < 2 ^ 1125) :
    fl (x - 2 ^ 1073) = x - 2 ^ 1073 := by
  apply fl_exact
  have hx0 : x ≠ 0 := by omega
  have hL1 : 1074 ≤ Nat.log2 x := (Nat.le_log2 hx0).mpr h1
  have hL2 : Nat.log2 x < 1125 := (Nat.log2_lt hx0).mpr h2
  unfold IsFp ulpOf gridExp at hx
  have hd1 : 2 ^ (Nat.log2 x - 52) ∣ 2 ^ 1073 := Nat.pow_dvd_pow 2 (by omega)
  have hd : 2 ^ (Nat.log2 x - 52) ∣ x - 2 ^ 1073 := Nat.dvd_sub hx hd1
  apply isFp_of_dvd_pow hd
  have : x < 2 ^ (Nat.log2 x + 1) := Nat.lt_log2_self
  rw [show Nat.log2 x - 52 + 53 = Nat.log2 x + 1 by omega]
  omega

/-- The engine: adding 2^52 to `y ∈ [0.5, 2^51)` lands in the binade
    `[2^52, 2^53)` whose grid is 1, so `fl (y + 2^52) = rti y + 2^52`
    (ties to even survive because 2^52 is even). -/
theorem magic_floor_step {y : Nat} (h1 : 2 ^ 1073 ≤ y) (h2 : y < 2 ^ 1125) :
    fl (y + 2 ^ 1126) = rti y + 2 ^ 1126 := by
  rw [fl_eq_of_bounds (L := 1126) (by omega) (by omega)]
  rw [show (1126 : Nat) - 52 = 1074 from rfl]
  have ha : y + 2 ^ 1126 = y + 2 ^ 1074 * 2 ^ 52 := by rw [← Nat.pow_add]
  rw [ha, rneRat_add_mul y (2 ^ 1074) (2 ^ 52) (Nat.two_pow_pos _) (by decide)]
  unfold rti
  rw [Nat.add_mul, ← Nat.pow_add]

/-- **magic_floor (§555 / T2).**  For every representable `x ∈ [1, 2^51)`:
    `((x − 0.5) + 2^52) − 2^52`, each operation RNE-rounded, equals
    `roundToIntegral(RNE, x − 0.5)`.  All three facts are used: `x − 0.5`
    is exact (`half_sub_exact`), the `+2^52` is RNE to the integer grid
    with even-tie parity preserved (`magic_floor_step`), and the final
    `−2^52` is exact because an integer `< 2^51` is representable
    (`isFp_of_dvd_pow`). -/
theorem magic_floor_y {y : Nat} (h1 : 2 ^ 1073 ≤ y) (h2 : y < 2 ^ 1125) :
    fl (fl (y + 2 ^ 1126) - 2 ^ 1126) = rti y := by
  rw [magic_floor_step h1 h2, Nat.add_sub_cancel]
  apply fl_exact
  unfold rti
  apply isFp_of_dvd_pow (k := 1074) (Nat.dvd_mul_left _ _)
  have hle := rneRat_le y (2 ^ 1074)
  have hq : y / 2 ^ 1074 < 2 ^ 51 := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← Nat.pow_add]
    exact h2
  calc rneRat y (2 ^ 1074) * 2 ^ 1074 ≤ 2 ^ 51 * 2 ^ 1074 :=
        Nat.mul_le_mul_right _ (by omega)
    _ < 2 ^ (1074 + 53) := by
        rw [← Nat.pow_add]
        exact Nat.pow_lt_pow_right (by decide) (by decide)

theorem magic_floor {x : Nat} (hx : IsFp x) (h1 : 2 ^ 1074 ≤ x) (h2 : x < 2 ^ 1125) :
    fl (fl (fl (x - 2 ^ 1073) + 2 ^ 1126) - 2 ^ 1126) = rti (fl (x - 2 ^ 1073)) := by
  rw [half_sub_exact hx h1 h2]
  exact magic_floor_y (by omega) (by omega)

/-- The same statement for an actual binary64 encoding `f` with magnitude
    in `[1, 2^51)` (the `IsFp` side condition is discharged by `mag_isFp`). -/
theorem magic_floor_fp64 (f : Fp64) (h1 : 2 ^ 1074 ≤ f.mag) (h2 : f.mag < 2 ^ 1125) :
    fl (fl (fl (f.mag - 2 ^ 1073) + 2 ^ 1126) - 2 ^ 1126) = rti (fl (f.mag - 2 ^ 1073)) :=
  magic_floor f.mag_isFp h1 h2

-- ---------------------------------------------------------------------------
-- 5. Lane round-trips  fl(den · fl(c/den)) = c   (interp_proof L2/P2)
-- ---------------------------------------------------------------------------

/-- The fp64 quotient `fl (c / den)` at scale: RNE of the exact rational
    `c·2^1074 / den`. -/
def laneQ (den c : Nat) : Nat := flRat (c * 2 ^ 1074) den

/-- **The sharp "v rounds to r" condition** (decidable, so it can be
    kernel-evaluated per lane): EITHER `v` shares `r`'s binade and lies
    strictly within half an ulp (the textbook condition), OR `v` lies
    strictly within a quarter ulp on either side (what is needed when
    `r = 2^L` and `v < r` falls into the finer binade below).  Ties are
    excluded (strict), so this is exactly `fl v = r` minus the tie cases,
    and it is the weakest hypothesis `fl_of_nearFp` can discharge
    uniformly.  Why not the quarter-ulp form alone: the actual byte-lane
    quotients violate it on 112/255 lanes (the companion check reports
    max |255·q − c| = 0.9922 of a half ulp), while the same-binade half-ulp
    form alone fails at c = 1 (255·fl(1/255) = 1 − 2^-56 < 1 = 2^0). -/
abbrev NearFp (v r : Nat) : Prop :=
  (2 ^ Nat.log2 r ≤ v
      ∧ 2 * r < 2 * v + 2 ^ (Nat.log2 r - 52) ∧ 2 * v < 2 * r + 2 ^ (Nat.log2 r - 52))
    ∨ (r < v + 2 ^ (Nat.log2 r - 54) ∧ v < r + 2 ^ (Nat.log2 r - 54))

/-- `NearFp v r` suffices for `fl v = r` (for representable `r ≥ 2^54`). -/
theorem fl_of_nearFp {v r : Nat} (hr : IsFp r) (hL : 54 ≤ Nat.log2 r) (h : NearFp v r) :
    fl v = r := by
  rcases h with ⟨hvlo, hlo, hhi⟩ | ⟨hlo, hhi⟩
  · have hr0 : r ≠ 0 := by
      intro h0
      rw [h0, Nat.log2_zero] at hL
      omega
    have hrlo : 2 ^ Nat.log2 r ≤ r := Nat.log2_self_le hr0
    have hrhi : r < 2 ^ (Nat.log2 r + 1) := Nat.lt_log2_self
    have hg : ulpOf r = 2 ^ (Nat.log2 r - 52) := ulpOf_eq_of_bounds hrlo hrhi
    have hdvd_r : 2 ^ (Nat.log2 r - 52) ∣ r := by
      have := hr; unfold IsFp at this; rw [hg] at this; exact this
    have hdvd_L1 : 2 ^ (Nat.log2 r - 52) ∣ 2 ^ (Nat.log2 r + 1) := Nat.pow_dvd_pow 2 (by omega)
    have hrtop := dvd_lt_add_le hdvd_r hdvd_L1 hrhi
    exact fl_near_same_binade hr hrlo hrhi hvlo (by omega) hlo hhi
  · exact fl_near hr hL hlo hhi

/-- **Conditional lane round-trip.**  For any integer `c ∈ [1, 2^53)` and
    ANY `q` with `NearFp (den·q) c`, `fl (den·q) = c`.  This is the whole
    rounding analysis; what it does NOT give is the nearness itself — the
    generic `flRat_err` yields only `|den·q − c| ≤ den·ulp(c/den)/2 ≈ 2^-46`
    for den = 255, which is NOT below the half ulp of a small `c` (2^-53 at
    c = 1).  Nearness holds for the actual quotients only because of the
    binary structure of 1/255 and 1/15, so it is decided per lane below. -/
theorem lane_roundtrip_of_near {den c q : Nat} (hc1 : 1 ≤ c) (hc2 : c < 2 ^ 53)
    (h : NearFp (den * q) (c * 2 ^ 1074)) :
    fl (den * q) = c * 2 ^ 1074 := by
  have hc0 : c ≠ 0 := by omega
  have hL : Nat.log2 (c * 2 ^ 1074) = Nat.log2 c + 1074 := log2_mul_pow hc0
  have hr : IsFp (c * 2 ^ 1074) := by
    apply isFp_of_dvd_pow (k := 1074) (Nat.dvd_mul_left _ _)
    rw [Nat.pow_add, Nat.mul_comm]
    exact (Nat.mul_lt_mul_left (Nat.two_pow_pos _)).mpr hc2
  exact fl_of_nearFp hr (by omega) h

/-- The nearness hypothesis for the 255 byte lanes, decided by kernel
    evaluation of the model (`decide +kernel`: Nat GMP arithmetic in the
    kernel; no `native_decide`).  Cross-checked against numpy float64 by
    `analysis/interp_lean_fp_check.py` (model fidelity, not provability). -/
theorem byte_lane_near : ∀ c, c < 256 → 1 ≤ c → NearFp (255 * laneQ 255 c) (c * 2 ^ 1074) := by
  decide +kernel

/-- **byte_lane_roundtrip (L2/P2).**  For every byte `c ∈ [0, 255]`:
    `fl (255 · fl (c / 255)) = c`.  (`c = 0` is the trivial exact case.) -/
theorem byte_lane_roundtrip (c : Nat) (hc : c < 256) :
    fl (255 * laneQ 255 c) = c * 2 ^ 1074 := by
  rcases Nat.eq_zero_or_pos c with h0 | hpos
  · subst h0; decide +kernel
  · exact lane_roundtrip_of_near hpos (by omega) (byte_lane_near c hc hpos)

/-- Nibble lanes: the nearness hypothesis for `c/15`, 15 cases. -/
theorem nib_lane_near : ∀ c, c < 16 → 1 ≤ c → NearFp (15 * laneQ 15 c) (c * 2 ^ 1074) := by
  decide +kernel

/-- **nib_lane_roundtrip.**  For every nibble `c ∈ [0, 15]`:
    `fl (15 · fl (c / 15)) = c`. -/
theorem nib_lane_roundtrip (c : Nat) (hc : c < 16) :
    fl (15 * laneQ 15 c) = c * 2 ^ 1074 := by
  rcases Nat.eq_zero_or_pos c with h0 | hpos
  · subst h0; decide +kernel
  · exact lane_roundtrip_of_near hpos (by omega) (nib_lane_near c hc hpos)

-- ---------------------------------------------------------------------------
-- Axiom audit: every theorem should list only Lean's standard axioms
-- ([propext, Classical.choice, Quot.sound]) — never sorryAx / ofReduceBool.
-- ---------------------------------------------------------------------------
#print axioms rneRat_near
#print axioms fl_exact
#print axioms fl_near
#print axioms flRat_err
#print axioms Fp64.mag_isFp
#print axioms Fp64.ofMag_mag
#print axioms magic_floor
#print axioms magic_floor_fp64
#print axioms fl_of_nearFp
#print axioms lane_roundtrip_of_near
#print axioms byte_lane_roundtrip
#print axioms nib_lane_roundtrip
