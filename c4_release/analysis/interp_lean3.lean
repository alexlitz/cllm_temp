/-
  interp_lean3.lean — Lean 4 CORE mechanization of the cells INTERP_PROOF_COVERAGE
  §A1 left as "LEAN ❌" on 2026-11-13 (wave W-Lean3, 2026-11-23):

    bitwise_and / bitwise_or / bitwise_xor   §593 per-bit products + place-value
                                             recombine == Nat `&&&` / `|||` / `^^^`
    shl_place_value                          §597 SHL: (a * 2^k) mod 2^32 == (a <<< k) mod 2^32
    shr_arith / shr_arith_bitvec             §597 SHR: floor(signed/2^k) (+2^32 wrap)
                                             == sign-fill form == BitVec.sshiftRight
    hat_zero_detect / eq_via_signed_diff     §574 EQ: second-difference hat is the
                                             indicator of d = 0 (piecewise-linear
                                             model, see scope note) and a = b iff the
                                             signed-image difference is 0
    round_candidate / div_round_exact        the CURRENT A1 DIV path: `q = round(qf)`
                                             (the §555 magic floor was removed from
                                             minflop_machine.py after the 11-13
                                             proofs) feeds the ±1 corrector
    byte_recombine / bit_recombine /         stream images: place-value round trips
    signed_image_roundtrip / frame_select    and one-hot dispatch select
    fp64_mul16_exact / fp64_sub32_exact      the two Z3 FP instances left `unknown`
    run_induction / run_observable           per-step agreement ==> whole-run agreement

  Same discipline as interp_lean.lean: zero `sorry`, zero `native_decide`, no
  mathlib; only `omega`, `simp`, `decide`, explicit rewriting.

  SCOPE NOTE (transcendental boundary, unchanged): the machine's EQ unit uses
  SiLU, not ReLU.  `hat_zero_detect` proves the piecewise-linear skeleton; the
  SiLU instance is exactly the skeleton whenever every argument has magnitude
  ≥ 36 or the argument triple is (+E, 0, −E) (interp_proof L1/L8, exhausted).
  "Stream purity" as a statement about the weight matrices' support is a finite
  matrix fact checked by interp_proof P4; what is proven here is the arithmetic
  content of the images that pass through (round trips), not the support census.
-/

import interp_lean
import interp_lean_fp

-- ---------------------------------------------------------------------------
-- 1. Bitwise ops: §593 per-bit products + place-value recombine
-- ---------------------------------------------------------------------------

/-- §593 bit product recombine: `Σ_{i<n} 2^i · (a_i · b_i)`.-/
def andRec : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | n + 1, a, b => (a % 2) * (b % 2) + 2 * andRec n (a / 2) (b / 2)

/-- OR lane: `a_i + b_i − a_i·b_i` recombined.-/
def orRec : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | n + 1, a, b => (a % 2 + b % 2 - (a % 2) * (b % 2)) + 2 * orRec n (a / 2) (b / 2)

/-- XOR lane: `a_i + b_i − 2·a_i·b_i` recombined.-/
def xorRec : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | n + 1, a, b => (a % 2 + b % 2 - 2 * ((a % 2) * (b % 2))) + 2 * xorRec n (a / 2) (b / 2)

theorem bit_cases (x : Nat) : x % 2 = 0 ∨ x % 2 = 1 := by omega

/-- Per-bit truth tables (the 2×2 exhaustion of interp_proof P6, symbolically).-/
theorem bit_and_mul (a b : Nat) : (a &&& b) % 2 = (a % 2) * (b % 2) := by
  have h : (a &&& b) % 2 ^ 1 = (a % 2 ^ 1) &&& (b % 2 ^ 1) := Nat.and_mod_two_pow
  simp only [Nat.pow_one] at h
  rw [h]
  rcases bit_cases a with ha | ha <;> rcases bit_cases b with hb | hb <;> rw [ha, hb] <;> decide

theorem bit_or_form (a b : Nat) : (a ||| b) % 2 = a % 2 + b % 2 - (a % 2) * (b % 2) := by
  have h : (a ||| b) % 2 ^ 1 = (a % 2 ^ 1) ||| (b % 2 ^ 1) := Nat.or_mod_two_pow
  simp only [Nat.pow_one] at h
  rw [h]
  rcases bit_cases a with ha | ha <;> rcases bit_cases b with hb | hb <;> rw [ha, hb] <;> decide

theorem bit_xor_form (a b : Nat) :
    (a ^^^ b) % 2 = a % 2 + b % 2 - 2 * ((a % 2) * (b % 2)) := by
  have h : (a ^^^ b) % 2 ^ 1 = (a % 2 ^ 1) ^^^ (b % 2 ^ 1) := Nat.xor_mod_two_pow
  simp only [Nat.pow_one] at h
  rw [h]
  rcases bit_cases a with ha | ha <;> rcases bit_cases b with hb | hb <;> rw [ha, hb] <;> decide

theorem pow_succ_two (n : Nat) : 2 ^ (n + 1) = 2 * 2 ^ n := by
  rw [Nat.pow_succ, Nat.mul_comm]

theorem andRec_spec : ∀ n a b, a < 2 ^ n → b < 2 ^ n → andRec n a b = a &&& b := by
  intro n
  induction n with
  | zero =>
    intro a b ha hb
    simp only [Nat.pow_zero] at ha hb
    have ha0 : a = 0 := by omega
    subst ha0
    simp [andRec]
  | succ k ih =>
    intro a b ha hb
    rw [pow_succ_two] at ha hb
    have e := ih (a / 2) (b / 2) (by omega) (by omega)
    have hd : (a &&& b) / 2 = a / 2 &&& b / 2 := Nat.and_div_two
    have hm := bit_and_mul a b
    show (a % 2) * (b % 2) + 2 * andRec k (a / 2) (b / 2) = a &&& b
    rw [e, ← hd, ← hm]
    omega

theorem orRec_spec : ∀ n a b, a < 2 ^ n → b < 2 ^ n → orRec n a b = a ||| b := by
  intro n
  induction n with
  | zero =>
    intro a b ha hb
    simp only [Nat.pow_zero] at ha hb
    have ha0 : a = 0 := by omega
    have hb0 : b = 0 := by omega
    subst ha0; subst hb0
    simp [orRec]
  | succ k ih =>
    intro a b ha hb
    rw [pow_succ_two] at ha hb
    have e := ih (a / 2) (b / 2) (by omega) (by omega)
    have hd : (a ||| b) / 2 = a / 2 ||| b / 2 := Nat.or_div_two
    have hm := bit_or_form a b
    show (a % 2 + b % 2 - (a % 2) * (b % 2)) + 2 * orRec k (a / 2) (b / 2) = a ||| b
    rw [e, ← hd, ← hm]
    omega

theorem xorRec_spec : ∀ n a b, a < 2 ^ n → b < 2 ^ n → xorRec n a b = a ^^^ b := by
  intro n
  induction n with
  | zero =>
    intro a b ha hb
    simp only [Nat.pow_zero] at ha hb
    have ha0 : a = 0 := by omega
    have hb0 : b = 0 := by omega
    subst ha0; subst hb0
    simp [xorRec]
  | succ k ih =>
    intro a b ha hb
    rw [pow_succ_two] at ha hb
    have e := ih (a / 2) (b / 2) (by omega) (by omega)
    have hd : (a ^^^ b) / 2 = a / 2 ^^^ b / 2 := Nat.xor_div_two
    have hm := bit_xor_form a b
    show (a % 2 + b % 2 - 2 * ((a % 2) * (b % 2))) + 2 * xorRec k (a / 2) (b / 2) = a ^^^ b
    rw [e, ← hd, ← hm]
    omega

/-- **bitwise_and (§593).**  For every 32-bit pair, the 32 per-bit products
    recombined at place value 2^i are exactly `a AND b`.-/
theorem bitwise_and (a b : Nat) (ha : a < 4294967296) (hb : b < 4294967296) :
    andRec 32 a b = a &&& b :=
  andRec_spec 32 a b (by simpa using ha) (by simpa using hb)

/-- **bitwise_or (§593).**  `Σ 2^i (a_i + b_i − a_i b_i) = a OR b`.-/
theorem bitwise_or (a b : Nat) (ha : a < 4294967296) (hb : b < 4294967296) :
    orRec 32 a b = a ||| b :=
  orRec_spec 32 a b (by simpa using ha) (by simpa using hb)

/-- **bitwise_xor (§593).**  `Σ 2^i (a_i + b_i − 2 a_i b_i) = a XOR b`.-/
theorem bitwise_xor (a b : Nat) (ha : a < 4294967296) (hb : b < 4294967296) :
    xorRec 32 a b = a ^^^ b :=
  xorRec_spec 32 a b (by simpa using ha) (by simpa using hb)

/-- The bus identities the machine's OR/XOR lanes rely on, at word level:
    `a OR b = a + b − (a AND b)` and `a XOR b = a + b − 2 (a AND b)`.-/
theorem recs_add : ∀ n a b, a < 2 ^ n → b < 2 ^ n →
    orRec n a b + andRec n a b = a + b ∧ xorRec n a b + 2 * andRec n a b = a + b := by
  intro n
  induction n with
  | zero =>
    intro a b ha hb
    simp only [Nat.pow_zero] at ha hb
    simp [orRec, andRec, xorRec]
    omega
  | succ k ih =>
    intro a b ha hb
    rw [pow_succ_two] at ha hb
    obtain ⟨e1, e2⟩ := ih (a / 2) (b / 2) (by omega) (by omega)
    simp only [orRec, andRec, xorRec]
    rcases bit_cases a with h1 | h1 <;> rcases bit_cases b with h2 | h2 <;>
      rw [h1, h2] <;> simp <;> omega

theorem or_add_and (a b : Nat) (ha : a < 4294967296) (hb : b < 4294967296) :
    (a ||| b) + (a &&& b) = a + b ∧ (a ^^^ b) + 2 * (a &&& b) = a + b := by
  have h := recs_add 32 a b (by simpa using ha) (by simpa using hb)
  rw [bitwise_or a b ha hb, bitwise_and a b ha hb, bitwise_xor a b ha hb] at h
  exact h

-- ---------------------------------------------------------------------------
-- 2. Shifts (§597)
-- ---------------------------------------------------------------------------

/-- **shl_place_value (§597).**  SHL is multiplication by the place value,
    truncated: for every `a` and every shift count.-/
theorem shl_place_value (a k : Nat) :
    (a * 2 ^ k) % 4294967296 = (a <<< k) % 4294967296 := by
  rw [Nat.shiftLeft_eq]

/-- Two's-complement signed reading (definitionally interp_lean.toSigned32).-/
def sgn32 (x : Nat) : Int :=
  if x < 2147483648 then (x : Int) else (x : Int) - 4294967296

/-- The machine's SHR readout: `floor(a_s / 2^k)`, then `+2^32` if negative.-/
def shrMachine (a k : Nat) : Int :=
  let q := sgn32 a / ((2 ^ k : Nat) : Int)
  if q < 0 then q + 4294967296 else q

/-- Hardware arithmetic shift right in sign-fill form: logical shift of the
    pattern, plus the `k` copies of the sign bit on top.-/
def shrFill (a k : Nat) : Nat :=
  a / 2 ^ k + (if a < 2147483648 then 0 else 4294967296 - 2 ^ (32 - k))

theorem k_cases (k : Nat) (hk : k < 32) :
    k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 ∨
    k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 ∨ k = 14 ∨ k = 15 ∨ k = 16 ∨ k = 17 ∨ k = 18 ∨
    k = 19 ∨ k = 20 ∨ k = 21 ∨ k = 22 ∨ k = 23 ∨ k = 24 ∨ k = 25 ∨ k = 26 ∨ k = 27 ∨
    k = 28 ∨ k = 29 ∨ k = 30 ∨ k = 31 := by omega

/-- **shr_arith (§597).**  For every 32-bit pattern `a` and EVERY shift count
    `k ∈ [0, 31]` (all 32 — including the k ≤ 16 instances whose Int/BV bridge
    encoding timed out in Z3), the machine's floor-of-signed-image readout is
    exactly the sign-fill arithmetic shift.-/
theorem shr_arith (a k : Nat) (ha : a < 4294967296) (hk : k < 32) :
    shrMachine a k = (shrFill a k : Int) := by
  unfold shrMachine shrFill sgn32
  rcases k_cases k hk with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h |
      h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;>
    subst h <;> simp only [Nat.reducePow, Nat.reduceSub] <;>
    split <;> split <;> omega

/-- The sign-fill form IS the hardware operation: `BitVec.sshiftRight` on the
    32-bit pattern (Lean core's definition of arithmetic shift right).-/
theorem shrFill_bitvec (a k : Nat) (ha : a < 4294967296) (hk : k < 32) :
    ((BitVec.ofNat 32 a).sshiftRight k).toNat = shrFill a k := by
  have hmod : a % 4294967296 = a := Nat.mod_eq_of_lt ha
  rcases k_cases k hk with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h |
      h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;>
    subst h <;>
    simp only [shrFill, BitVec.sshiftRight, BitVec.toInt, BitVec.toNat_ofNat, BitVec.toNat_ofInt,
      Nat.reducePow, Nat.reduceSub, hmod, Int.shiftRight_eq_div_pow] <;>
    split <;> split <;> omega

/-- **shr_arith_bitvec.**  Machine SHR readout == hardware `sshiftRight`.-/
theorem shr_arith_bitvec (a k : Nat) (ha : a < 4294967296) (hk : k < 32) :
    shrMachine a k = (((BitVec.ofNat 32 a).sshiftRight k).toNat : Int) := by
  rw [shrFill_bitvec a k ha hk]
  exact shr_arith a k ha hk

-- ---------------------------------------------------------------------------
-- 3. EQ (§574 zero detector)
-- ---------------------------------------------------------------------------

/-- ReLU on the integers (the saturated-SiLU skeleton).-/
def relu (x : Int) : Int := if x < 0 then 0 else x

/-- **hat_zero_detect (§574).**  The second difference
    `relu(S·d + E) − 2·relu(S·d) + relu(S·d − E)` of a scaled integer `d`
    equals `E` at `d = 0` and `0` at every other integer, whenever the scale
    dominates the offset (`0 < E ≤ S`; the machine has S = 10^4·2^32-scaled,
    E = 10).  Dividing by `K = E` gives the 0/1 indicator read at threshold 0.5.-/
theorem hat_zero_detect (S E d : Int) (hE : 0 < E) (hS : E ≤ S) :
    relu (S * d + E) - 2 * relu (S * d) + relu (S * d - E) = if d = 0 then E else 0 := by
  unfold relu
  by_cases h0 : d = 0
  · subst h0
    simp only [Int.mul_zero, ite_true]
    split <;> split <;> split <;> omega
  · rw [if_neg h0]
    by_cases hp : 0 < d
    · have h1 : S * 1 ≤ S * d := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
      rw [Int.mul_one] at h1
      generalize S * d = u at h1 ⊢
      split <;> split <;> split <;> omega
    · have hn : d ≤ -1 := by omega
      have h1 : S * d ≤ S * (-1) := Int.mul_le_mul_of_nonneg_left hn (by omega)
      rw [Int.mul_neg, Int.mul_one] at h1
      generalize S * d = u at h1 ⊢
      split <;> split <;> split <;> omega

/-- **eq_via_signed_diff.**  The detector's input `d = a_s − b_s` (difference
    of the signed images) vanishes exactly when the 32-bit patterns are equal.-/
theorem eq_via_signed_diff (a b : Nat) (ha : a < 4294967296) (hb : b < 4294967296) :
    sgn32 a - sgn32 b = 0 ↔ a = b := by
  unfold sgn32
  split <;> split <;> omega

/-- **eq_exact.**  Composition: the (skeleton) detector output is `E` iff a = b.-/
theorem eq_exact (S E : Int) (a b : Nat) (hE : 0 < E) (hS : E ≤ S)
    (ha : a < 4294967296) (hb : b < 4294967296) :
    (relu (S * (sgn32 a - sgn32 b) + E) - 2 * relu (S * (sgn32 a - sgn32 b))
        + relu (S * (sgn32 a - sgn32 b) - E) = E) ↔ a = b := by
  rw [hat_zero_detect S E _ hE hS, ← eq_via_signed_diff a b ha hb]
  by_cases h : sgn32 a - sgn32 b = 0
  · simp [h]
  · simp only [if_neg h]
    constructor
    · intro h2; omega
    · intro h2; exact absurd h2 h

-- ---------------------------------------------------------------------------
-- 4. DIV on the CURRENT A1 path: q = round(qf), then the ±1 corrector
-- ---------------------------------------------------------------------------

/-- **round_candidate.**  If an integer `n` is within distance < 1 of the real
    quotient `a/b` (in cross-multiplied form: `|n·b − a| < b`), then `n` is
    `a / b` or `a / b + 1`.  `n = round(qf)` satisfies the premise whenever
    `|qf − a/b| < 1/2` (interp_proof L9/L10: ≤ 2^32·(ε_r + 3·2^-53) < 0.4).-/
theorem round_candidate (a b n : Nat) (hb : 1 ≤ b)
    (hlo : a < n * b + b) (hhi : n * b < a + b) :
    n = a / b ∨ n = a / b + 1 := by
  have hdm : b * (a / b) + a % b = a := Nat.div_add_mod a b
  have hr : a % b < b := Nat.mod_lt a (by omega)
  rw [Nat.mul_comm] at hdm
  generalize hq : a / b = q at hdm ⊢
  generalize a % b = r at hdm hr
  -- n ≥ q : otherwise n + 1 ≤ q gives (n+1)*b ≤ q*b ≤ a
  have h1 : q ≤ n := by
    apply Nat.le_of_not_lt
    intro hlt
    have : (n + 1) * b ≤ q * b := Nat.mul_le_mul_right b hlt
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  -- n ≤ q + 1 : otherwise (q+2)*b ≤ n*b < a + b
  have h2 : n ≤ q + 1 := by
    apply Nat.le_of_not_lt
    intro hlt
    have : (q + 2) * b ≤ n * b := Nat.mul_le_mul_right b hlt
    rw [Nat.add_mul] at this
    omega
  omega

/-- **div_round_exact.**  Rounded candidate + the ±1 corrector of
    interp_lean.lean (`divCorrector`) == exact DIV and MOD, for all `a` and all
    `b ≥ 1`.  This is the theorem about the code now in
    `minflop_machine.readout` (`q = qf.round()`), replacing the role the §555
    `magic_floor` lemma played for the pre-2026-11-14 code.-/
theorem div_round_exact (a b n : Nat) (hb : 1 ≤ b)
    (hlo : a < n * b + b) (hhi : n * b < a + b) :
    divCorrector a b n = a / b ∧ a - divCorrector a b n * b = a % b := by
  apply div_corrector a b n hb
  rcases round_candidate a b n hb hlo hhi with h | h
  · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr h.symm)

-- ---------------------------------------------------------------------------
-- 5. Stream images: place-value round trips + one-hot dispatch
-- ---------------------------------------------------------------------------

/-- **byte_recombine.**  The four byte lanes of the embed carry the whole word.-/
theorem byte_recombine (a : Nat) (ha : a < 4294967296) :
    a % 256 + 256 * (a / 256 % 256) + 65536 * (a / 65536 % 256)
      + 16777216 * (a / 16777216 % 256) = a := by
  omega

/-- `Σ_{i<n} 2^i · bit_i(a)`.-/
def bitRec : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, a => a % 2 + 2 * bitRec n (a / 2)

/-- **bit_recombine.**  Bit lanes recombine to the value (any width).-/
theorem bit_recombine : ∀ n a, a < 2 ^ n → bitRec n a = a := by
  intro n
  induction n with
  | zero => intro a ha; simp only [Nat.pow_zero] at ha; simp [bitRec]; omega
  | succ k ih =>
    intro a ha
    rw [pow_succ_two] at ha
    have e := ih (a / 2) (by omega)
    show a % 2 + 2 * bitRec k (a / 2) = a
    rw [e]; omega

/-- **signed_image_roundtrip.**  The signed image determines the pattern:
    `a = a_s mod 2^32` (so every readout that consumes dims 50/51 sees `a`).-/
theorem signed_image_roundtrip (a : Nat) (ha : a < 4294967296) :
    sgn32 a % 4294967296 = (a : Int) ∧ -2147483648 ≤ sgn32 a ∧ sgn32 a < 2147483648 := by
  unfold sgn32
  split <;> omega

/-- Dot product of two lists (the mux: Σ_j w_j · v_j).-/
def dot : List Int → List Int → Int
  | w :: ws, v :: vs => w * v + dot ws vs
  | _, _ => 0

/-- One-hot vector of length `n` with the 1 at index `i`.-/
def oneHot : Nat → Nat → List Int
  | _, 0 => []
  | 0, n + 1 => 1 :: List.replicate n 0
  | i + 1, n + 1 => 0 :: oneHot i n

theorem dot_zeros : ∀ (vs : List Int) (n : Nat), dot (List.replicate n 0) vs = 0 := by
  intro vs
  induction vs with
  | nil => intro n; cases n <;> simp [dot, List.replicate]
  | cons v vs ih =>
    intro n
    cases n with
    | zero => simp [dot, List.replicate]
    | succ m => simp [dot, List.replicate, ih m]

/-- **frame_select.**  One-hot dispatch is exact: `Σ_j [j = i]·v_j = v_i` for
    every candidate list and every in-range op index (the 12-way mux at n = 12).-/
theorem frame_select : ∀ (vs : List Int) (i : Nat) (h : i < vs.length),
    dot (oneHot i vs.length) vs = vs[i] := by
  intro vs
  induction vs with
  | nil => intro i h; simp at h
  | cons v vs ih =>
    intro i h
    cases i with
    | zero => simp [dot, oneHot, dot_zeros]
    | succ j =>
      have hj : j < vs.length := by simpa using h
      simp [dot, oneHot, ih j hj]

-- ---------------------------------------------------------------------------
-- 6. The Z3 FP instances left open on 2026-11-13 (A5 T2a fpSub[32], T2b fpMul[16]):
--    closed in the W-LeanFP binary64 model (magnitudes in units of 2^-1074)
-- ---------------------------------------------------------------------------

/-- Every integer below 2^53 is a binary64 value: rounding it is the identity.-/
theorem fp64_int_exact (n : Nat) (hn : n < 2 ^ 53) : fl (n * 2 ^ 1074) = n * 2 ^ 1074 := by
  apply fl_exact
  apply isFp_of_dvd_pow (k := 1074) (Nat.dvd_mul_left _ _)
  have h : (2 : Nat) ^ (1074 + 53) = 2 ^ 53 * 2 ^ 1074 := by rw [Nat.pow_add, Nat.mul_comm]
  rw [h]
  exact Nat.mul_lt_mul_of_pos_right hn (Nat.two_pow_pos _)

/-- **fp64_mul16_exact** (closes T2b fp64-mul-exact[16], Z3 `unknown` at 300 s):
    the correctly rounded binary64 product of two 16-bit integers is the exact
    product (it is an integer < 2^32 < 2^53).-/
theorem fp64_mul16_exact (u v : Nat) (hu : u < 65536) (hv : v < 65536) :
    fl (u * v * 2 ^ 1074) = u * v * 2 ^ 1074 := by
  apply fp64_int_exact
  have h1 : u * v ≤ 65535 * 65535 := Nat.mul_le_mul (by omega) (by omega)
  have h2 : (65535 : Nat) * 65535 < 2 ^ 53 := by decide
  omega

/-- §593 half-product terms at full width: two 16-bit halves AND the place-value
    shift by 2^16 stay exact.-/
theorem fp64_half_product_exact (u v : Nat) (hu : u < 65536) (hv : v < 65536) :
    fl (u * v * 65536 * 2 ^ 1074) = u * v * 65536 * 2 ^ 1074 := by
  apply fp64_int_exact
  have h1 : u * v ≤ 65535 * 65535 := Nat.mul_le_mul (by omega) (by omega)
  have h2 : (65535 : Nat) * 65535 * 65536 < 2 ^ 53 := by omega
  have h3 : u * v * 65536 ≤ 65535 * 65535 * 65536 := Nat.mul_le_mul_right 65536 h1
  exact Nat.lt_of_le_of_lt h3 h2

/-- **fp64_sub32_exact** (closes T2a fpSub[32]): the magnitude of the difference
    of two 32-bit integers is a binary64 value (sign is carried separately and
    exactly by IEEE-754 sign-magnitude), so the rounded difference is exact.-/
theorem fp64_sub32_exact (u v : Nat) (hu : u < 4294967296) (hv : v < 4294967296) :
    fl ((u - v) * 2 ^ 1074) = (u - v) * 2 ^ 1074 ∧ fl ((v - u) * 2 ^ 1074) = (v - u) * 2 ^ 1074 := by
  have h2 : (4294967296 : Nat) < 2 ^ 53 := by decide
  constructor <;> apply fp64_int_exact <;> omega

-- ---------------------------------------------------------------------------
-- 7. The induction the deployed-machine proof STATES (A5 "whole-machine", 🟡):
--    per-step agreement on an invariant set ==> agreement of every finite run
-- ---------------------------------------------------------------------------

/-- `n`-fold iteration of a step function.-/
def iter {S : Type} (f : S → S) : Nat → S → S
  | 0, s => s
  | n + 1, s => iter f n (f s)

/-- **run_induction.**  If the machine step `f` equals the reference step `g` on
    every state satisfying an invariant `I` that the reference preserves, then
    from any state in `I` the two runs agree after every number of steps, and the
    invariant still holds.  This is the composition step of
    docs/INTERP_DEPLOYED_PROOF.md, mechanized; the per-step hypothesis `hstep`
    is what the per-op lemmas supply (and what the I/O syscalls do NOT yet
    supply — those remain battery-only).-/
theorem run_induction {S : Type} (f g : S → S) (I : S → Prop)
    (hstep : ∀ s, I s → f s = g s) (hinv : ∀ s, I s → I (g s)) :
    ∀ n s, I s → iter f n s = iter g n s ∧ I (iter g n s) := by
  intro n
  induction n with
  | zero => intro s hs; exact ⟨rfl, hs⟩
  | succ k ih =>
    intro s hs
    have e : f s = g s := hstep s hs
    show iter f k (f s) = iter g k (g s) ∧ I (iter g k (g s))
    rw [e]
    exact ih (g s) (hinv s hs)

/-- Observational form: any observable of the run (exit code, output bytes)
    agrees.-/
theorem run_observable {S O : Type} (f g : S → S) (I : S → Prop) (obs : S → O)
    (hstep : ∀ s, I s → f s = g s) (hinv : ∀ s, I s → I (g s)) (n : Nat) (s : S) (hs : I s) :
    obs (iter f n s) = obs (iter g n s) := by
  rw [(run_induction f g I hstep hinv n s hs).1]

#print axioms bitwise_and
#print axioms bitwise_or
#print axioms bitwise_xor
#print axioms or_add_and
#print axioms shl_place_value
#print axioms shr_arith
#print axioms shrFill_bitvec
#print axioms shr_arith_bitvec
#print axioms hat_zero_detect
#print axioms eq_via_signed_diff
#print axioms eq_exact
#print axioms round_candidate
#print axioms div_round_exact
#print axioms byte_recombine
#print axioms bit_recombine
#print axioms signed_image_roundtrip
#print axioms frame_select
#print axioms fp64_int_exact
#print axioms fp64_mul16_exact
#print axioms fp64_half_product_exact
#print axioms fp64_sub32_exact
#print axioms run_induction
#print axioms run_observable
