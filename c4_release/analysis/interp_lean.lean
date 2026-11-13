/-
  interp_lean.lean — Lean 4 CORE mechanization of the min-flop machine's
  integer composition layer (wave W-Lean).

  Subject + method mirror `analysis/interp_z3.py` tier T1: the same
  unconditional integer lemmas, here as symbolic Lean proofs instead of
  Z3 UNSAT certificates.  Zero `sorry`, zero `native_decide`; the only
  trusted automation are `omega` (Presburger + literal div/mod, part of
  core), `simp`, `decide` (kernel evaluation of closed numerals), and
  explicit `Nat` rewriting.  No mathlib.

  Statements are over `Nat` (the machine's words are nonneg bit
  patterns); where Z3 uses SMT `Int` subtraction/mod (Euclidean, may be
  negative), the faithful `Nat` reading "lift the subtrahend by 2^32
  first" is used and the case analysis is proved alongside.

  Theorems (W-Lean checklist):
    carry_chain          §600 ripple-carry adder == (a+b) mod 2^32 + cout
    twos_complement_sub  §591 sub via a + (~b) + 1
    mul_decompose        §593 half-product decomposition == (a*b) mod 2^32
    div_corrector        ±1 quotient corrector == a/b, remainder == a%b
    signed_lt            two's-complement order == signed 32-bit compare

  Toolchain: Lean (version 4.36.0-rc2), core only.
-/

-- ---------------------------------------------------------------------------
-- Byte helpers (§593 bit lanes use the same div/mod scaffolding)
-- ---------------------------------------------------------------------------

/-- The k-th base-256 digit of `x`: `x / 256^k % 256`.-/
def byteAt (x k : Nat) : Nat := x / 256 ^ k % 256

theorem byteAt_lt (x k : Nat) : byteAt x k < 256 := by
  unfold byteAt
  exact Nat.mod_lt (x / 256 ^ k) (by omega)

theorem byteAt_zero (x : Nat) : byteAt x 0 = x % 256 := by
  simp [byteAt, Nat.pow_zero, Nat.div_one]

/-- Successive halving commutes with digit selection: digit `k` of the
    high part is digit `k+1` of the whole (positional-numeral coherence).-/
theorem byteAt_shift (x k : Nat) : byteAt (x / 256) k = byteAt x (k + 1) := by
  simp only [byteAt, Nat.div_div_eq_div_mul]
  congr 1
  simp [Nat.pow_succ, Nat.mul_comm]

-- ---------------------------------------------------------------------------
-- 1. carry_chain — the §600 4-byte ripple-carry adder
-- ---------------------------------------------------------------------------

/-- One step of the chain: column sum `s` splits into digit `s % 256`
    and carry `s / 256`.  `ripple n a b c` walks `n` columns of the byte
    decompositions of `a` and `b` (column `k` reads `byteAt a k`: by
    `byteAt_shift`, `k` divisions by 256 then `% 256` selects exactly
    `byteAt a k`), returning the assembled low `n`-digit sum and the
    final carry.-/
def ripple (n a b c : Nat) : Nat × Nat :=
  match n with
  | 0 => (0, c)
  | k + 1 =>
    let s := a % 256 + b % 256 + c
    let p := ripple k (a / 256) (b / 256) (s / 256)
    (s % 256 + 256 * p.1, p.2)

/-- Positional-numeral lemma: the ripple chain over `n` base-256 digits
    is exact — assembled + carry * 256^n = a + b + c, the carry stays in
    {0,1}, and the assembled part is an `n`-digit number.  Proved by
    induction on the digit count (the "generalized pieces" of the Z3
    carry-chain certificate).-/
theorem ripple_spec : ∀ n a b c, a < 256 ^ n → b < 256 ^ n → c ≤ 1 →
    (ripple n a b c).1 + (ripple n a b c).2 * 256 ^ n = a + b + c
      ∧ (ripple n a b c).2 ≤ 1
      ∧ (ripple n a b c).1 < 256 ^ n := by
  intro n
  induction n with
  | zero =>
    intro a b c ha hb hc
    simp only [Nat.pow_zero] at ha hb
    have hr : ripple 0 a b c = (0, c) := by rfl
    rw [hr]
    omega
  | succ k ih =>
    intro a b c ha hb hc
    have hp : (256 : Nat) ^ (k + 1) = 256 * 256 ^ k := by
      rw [Nat.pow_succ, Nat.mul_comm]
    rw [hp] at ha hb
    -- column sum and recursion
    have hs : ripple (k + 1) a b c =
        ((a % 256 + b % 256 + c) % 256
            + 256 * (ripple k (a / 256) (b / 256) ((a % 256 + b % 256 + c) / 256)).1,
         (ripple k (a / 256) (b / 256) ((a % 256 + b % 256 + c) / 256)).2) := by
      simp only [ripple]
    rw [hs]
    have hda : a / 256 < 256 ^ k := by omega
    have hdb : b / 256 < 256 ^ k := by omega
    have hcs : (a % 256 + b % 256 + c) / 256 ≤ 1 := by omega
    obtain ⟨e1, e2, e3⟩ :=
      ih (a / 256) (b / 256) ((a % 256 + b % 256 + c) / 256) hda hdb hcs
    -- fold the carry product into a single atom, then omega over the
    -- digit/carry/quotient atoms (all terms are linear once u is atomic)
    rw [hp]
    rw [Nat.mul_left_comm]
    generalize hu : (ripple k (a / 256) (b / 256) ((a % 256 + b % 256 + c) / 256)).2
      * 256 ^ k = u at e1 ⊢
    constructor
    · omega
    constructor
    · omega
    · omega

/-- **carry_chain (§600).**  For every 32-bit pair `a b`, the 4-column
    ripple-carry chain over their byte decompositions (column 0: low
    bytes + carry 0; column k: `byteAt a k + byteAt b k + carry`) assembles
    to exactly `(a + b) % 2^32`, and the chain's final carry is the wrap
    bit: it equals `(a + b) / 2^32` (equivalently, is 1 iff `a + b ≥ 2^32`)
    and 0 otherwise.  Instantiates `ripple_spec` at n = 4 (256^4 = 2^32);
    covers all 2^64 operand pairs, unconditionally.-/
theorem carry_chain (a b : Nat) (ha : a < 4294967296) (hb : b < 4294967296) :
    (ripple 4 a b 0).1 = (a + b) % 4294967296
      ∧ (ripple 4 a b 0).2 = (a + b) / 4294967296
      ∧ ((ripple 4 a b 0).2 = 1 ↔ 4294967296 ≤ a + b) := by
  have hp : (256 : Nat) ^ 4 = 4294967296 := by decide
  rw [← hp] at ha hb ⊢
  obtain ⟨e1, e2, _⟩ := ripple_spec 4 a b 0 ha hb (by omega)
  rw [hp] at e1 ⊢
  refine ⟨?_, ?_, ?_⟩ <;> omega

-- ---------------------------------------------------------------------------
-- 2. twos_complement_sub — §591 SUB via a + (~b) + 1
-- ---------------------------------------------------------------------------

/-- **twos_complement_sub (§591).**  For every 32-bit pair, computing
    `a + (~b) + 1` with `~b = 2^32 - 1 - b` and truncating to 32 bits
    yields the modular difference `a - b (mod 2^32)` — stated in `Nat` as
    `(a + 2^32 - b) % 2^32` (lift by the modulus before the truncated
    subtraction), which is the SMT-`Int` `(a - b) % 2^32` image.  The two
    corollaries pin the value in each wrap regime.-/
theorem twos_complement_sub (a b : Nat) (ha : a < 4294967296) (hb : b < 4294967296) :
    (a + (4294967296 - 1 - b) + 1) % 4294967296 = (a + 4294967296 - b) % 4294967296 := by
  omega

theorem twos_complement_sub_no_wrap (a b : Nat) (ha : a < 4294967296) (hb : b ≤ a) :
    (a + (4294967296 - 1 - b) + 1) % 4294967296 = a - b := by
  omega

theorem twos_complement_sub_wrap (a b : Nat) (ha : a < b) (hb : b < 4294967296) :
    (a + (4294967296 - 1 - b) + 1) % 4294967296 = 4294967296 - (b - a) ∧ 4294967296 - (b - a) > 0 := by
  omega

-- ---------------------------------------------------------------------------
-- 3. mul_decompose — §593 half-product decomposition
-- ---------------------------------------------------------------------------

/-- Pure-`Nat` expansion of `(2^16*ah + al) * (2^16*bh + bl)` into the
    low product, the two cross half-products, and the vanishing `2^32`
    term.  No automation beyond distributivity/associativity rewrites
    (this is the one genuinely nonlinear step of the layer).-/
theorem half_expand (w x y z : Nat) :
    (65536 * x + w) * (65536 * y + z)
      = w * z + (w * y + x * z) * 65536 + 4294967296 * (x * y) := by
  -- full distribution of the left product
  have d1 : (65536 * x + w) * (65536 * y + z)
      = 65536 * x * (65536 * y) + w * (65536 * y) + (65536 * x * z + w * z) := by
    rw [Nat.mul_add, Nat.add_mul, Nat.add_mul]
  -- monomial normalization: pull the place-value constant out front
  have d2 : 65536 * x * (65536 * y) = 4294967296 * (x * y) := by
    rw [Nat.mul_assoc, Nat.mul_left_comm x 65536 y, ← Nat.mul_assoc,
      show (65536 : Nat) * 65536 = 4294967296 from by decide]
  have d3 : w * (65536 * y) = 65536 * (w * y) := Nat.mul_left_comm w 65536 y
  have d4 : 65536 * x * z = 65536 * (x * z) := Nat.mul_assoc 65536 x z
  have d5 : (w * y + x * z) * 65536 = 65536 * (w * y) + 65536 * (x * z) := by
    rw [Nat.mul_comm (w * y + x * z) 65536, Nat.mul_add]
  rw [d1, d2, d3, d4, d5]
  omega

/-- General form of §593 MUL over an explicit half split: any `a = 2^16*ah + al`,
    `b = 2^16*bh + bl` has `(al*bl + (al*bh + ah*bl)*2^16) % 2^32 = (a*b) % 2^32`. -/
theorem mul_decompose_aux (a b al ah bl bh : Nat)
    (ha : a = 65536 * ah + al) (hb : b = 65536 * bh + bl) :
    (al * bl + (al * bh + ah * bl) * 65536) % 4294967296 = (a * b) % 4294967296 := by
  have h := half_expand al ah bh bl
  rw [ha, hb, h]
  generalize al * bl = u
  generalize al * bh + ah * bl = v
  generalize ah * bh = w
  omega

/-- **mul_decompose (§593).**  With `al = a % 2^16`, `ah = a / 2^16` (same
    for `b`), the three-term half-product sum `al*bl + (al*bh + ah*bl)*2^16`
    is congruent to the full product modulo 2^32, for ALL `a b` — the
    high half-product `ah*bh` lands at weight 2^32 and vanishes.  (Z3
    proves the 16-bit block lemma + vanishing term separately; here both
    are the same statement at n = 2.)-/
theorem mul_decompose (a b : Nat) :
    ((a % 65536) * (b % 65536)
        + ((a % 65536) * (b / 65536) + (a / 65536) * (b % 65536)) * 65536) % 4294967296
      = (a * b) % 4294967296 :=
  mul_decompose_aux a b (a % 65536) (a / 65536) (b % 65536) (b / 65536)
    (by omega) (by omega)

-- ---------------------------------------------------------------------------
-- 4. div_corrector — §555/L10 ±1 quotient corrector
-- ---------------------------------------------------------------------------

/-- The DIV corrector: nudge a candidate quotient back onto the true
    one by comparing `qh * b` against `a` in exact arithmetic.-/
def divCorrector (a b qh : Nat) : Nat :=
  if qh * b > a then qh - 1
  else if (qh + 1) * b ≤ a then qh + 1
  else qh

/-- Core corrector lemma over the division data `(q, r)` taken as atoms
    (`r + q*b = a`, `r < b`): any candidate in `{q-1, q, q+1}` is repaired
    to exactly `q`, and the repaired remainder is exactly `r`.  Each case
    is decided by `omega` once the `(qh+1)*b` products are distributed
    and the products `q*b`, `qh*b` are read as single atoms.-/
theorem div_corrector_aux (a b q qh r : Nat)
    (hr : r + q * b = a) (hr2 : r < b)
    (h : qh + 1 = q ∨ qh = q ∨ q + 1 = qh) :
    (if qh * b > a then qh - 1 else if (qh + 1) * b ≤ a then qh + 1 else qh) = q
      ∧ a - (if qh * b > a then qh - 1
               else if (qh + 1) * b ≤ a then qh + 1 else qh) * b = r := by
  rcases h with h | h | h
  · -- candidate one too small: the `+1` branch always fires
    subst h
    rw [Nat.add_mul, Nat.one_mul] at hr
    have hv : (if qh * b > a then qh - 1
                 else if (qh + 1) * b ≤ a then qh + 1 else qh) = qh + 1 := by
      rw [Nat.add_mul, Nat.one_mul]
      split
      · omega
      · split
        · omega
        · omega
    rw [hv, Nat.add_mul, Nat.one_mul]
    omega
  · -- candidate exact: both corrections are spurious
    subst h
    have hv : (if qh * b > a then qh - 1
                 else if (qh + 1) * b ≤ a then qh + 1 else qh) = qh := by
      rw [Nat.add_mul, Nat.one_mul]
      split
      · omega
      · split
        · omega
        · omega
    rw [hv]
    omega
  · -- candidate one too big: the `-1` branch always fires
    subst h
    have hv : (if (q + 1) * b > a then q + 1 - 1
                 else if (q + 1 + 1) * b ≤ a then q + 1 + 1 else q + 1) = q := by
      rw [Nat.add_mul, Nat.one_mul]
      split
      · omega
      · split
        · omega
        · omega
    rw [hv]
    omega

/-- **div_corrector (§555/L10).**  For every `a` and every `b ≥ 1` (the
    machine's documented DIV domain), a candidate quotient within ±1 of
    `a / b` is repaired by the comparison corrector to EXACTLY `a / b`,
    and the resulting `a - corr*b` is EXACTLY `a % b`.  Together with the
    Z3/interp_proof margin lemma (initial `q` lands within ±1), this is
    the exact-arithmetic half of DIV/MOD.-/
theorem div_corrector (a b qh : Nat) (hb : 1 ≤ b)
    (h : qh + 1 = a / b ∨ qh = a / b ∨ a / b + 1 = qh) :
    divCorrector a b qh = a / b ∧ a - divCorrector a b qh * b = a % b := by
  unfold divCorrector
  exact div_corrector_aux a b (a / b) qh (a % b)
    (by rw [Nat.mul_comm]; exact Nat.mod_add_div a b)
    (Nat.mod_lt a (by omega)) h

-- ---------------------------------------------------------------------------
-- 5. signed_lt — two's-complement image ordering == signed compare
-- ---------------------------------------------------------------------------

/-- Two's-complement signed reading of a 32-bit pattern: bit 31 is the
    sign, the rest is magnitude (case split at 2^31).-/
def toSigned32 (x : Nat) : Int :=
  if x < 2147483648 then (x : Int) else (x : Int) - 4294967296

/-- **signed_lt.**  For every 32-bit pair, comparing the two's-complement
    images (`toSigned32`, the machine's exact §L5 signed image) is the
    same predicate as the sign-bit-then-unsigned comparison the hardware
    LT performs: equal sign bits (a/2^31 = b/2^31) compare as unsigned,
    and a set sign bit (1 vs 0) always compares less.-/
theorem signed_lt (a b : Nat) (ha : a < 4294967296) (hb : b < 4294967296) :
    (toSigned32 a < toSigned32 b)
      ↔ ((a / 2147483648 = b / 2147483648 ∧ a < b)
          ∨ (a / 2147483648 = 1 ∧ b / 2147483648 = 0 ∧ b < a)) := by
  unfold toSigned32
  split <;> split <;> omega



