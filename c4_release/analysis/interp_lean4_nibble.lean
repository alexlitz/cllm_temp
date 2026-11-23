/-
  interp_lean4_nibble.lean — the NIBBLE (radix-16) carry chain, self-contained
  (no imports, Lean 4 core only; also valid under Mathlib for the hosted checker).

  The 0.5B token machine and the nibble runtimes add 32-bit words as 8 base-16
  digit columns with a ripple carry (and SUB as a + ~b + 1 with carry-in 1).
  interp_lean.lean proved the BYTE (base-256, 4-column) chain; this file is the
  base-16, 8-column analogue plus the "carry into nibble k iff all lower nibbles
  are 0xF" increment fact used by the +offset carry units.

    nripple_spec        ∀ n, a,b < 16^n, c ≤ 1: assembled + carry·16^n = a+b+c,
                        carry ≤ 1, assembled < 16^n
    nibble_carry_chain  8 columns: result = (a+b+c) mod 2^32, carry = (a+b+c) / 2^32
    nibble_sub          SUB via a + (2^32-1-b) + 1 on the chain = (a + 2^32 - b) mod 2^32
    nibble_digit        column k of the result is digit k of (a+b+c) mod 2^32
    inc_carry_iff       a + 1 carries out of the low k nibbles iff a mod 16^k = 16^k - 1

  Scope: integer (digit-level) semantics of the chain. That the neural units
  produce these digits exactly is a per-model float/argmax fact proved (or not)
  elsewhere; this file is the composition step.
-/

def nripple (n a b c : Nat) : Nat × Nat :=
  match n with
  | 0 => (0, c)
  | k + 1 =>
    let s := a % 16 + b % 16 + c
    let p := nripple k (a / 16) (b / 16) (s / 16)
    (s % 16 + 16 * p.1, p.2)

theorem nripple_spec : ∀ n a b c, a < 16 ^ n → b < 16 ^ n → c ≤ 1 →
    (nripple n a b c).1 + (nripple n a b c).2 * 16 ^ n = a + b + c
      ∧ (nripple n a b c).2 ≤ 1
      ∧ (nripple n a b c).1 < 16 ^ n := by
  intro n
  induction n with
  | zero =>
    intro a b c ha hb hc
    simp only [Nat.pow_zero] at ha hb
    have hr : nripple 0 a b c = (0, c) := by rfl
    rw [hr]
    omega
  | succ k ih =>
    intro a b c ha hb hc
    have hp : (16 : Nat) ^ (k + 1) = 16 * 16 ^ k := by
      rw [Nat.pow_succ, Nat.mul_comm]
    rw [hp] at ha hb
    have hs : nripple (k + 1) a b c =
        ((a % 16 + b % 16 + c) % 16
            + 16 * (nripple k (a / 16) (b / 16) ((a % 16 + b % 16 + c) / 16)).1,
         (nripple k (a / 16) (b / 16) ((a % 16 + b % 16 + c) / 16)).2) := by
      simp only [nripple]
    rw [hs]
    have hda : a / 16 < 16 ^ k := by omega
    have hdb : b / 16 < 16 ^ k := by omega
    have hcs : (a % 16 + b % 16 + c) / 16 ≤ 1 := by omega
    obtain ⟨e1, e2, e3⟩ :=
      ih (a / 16) (b / 16) ((a % 16 + b % 16 + c) / 16) hda hdb hcs
    rw [hp]
    rw [Nat.mul_left_comm]
    generalize hu : (nripple k (a / 16) (b / 16) ((a % 16 + b % 16 + c) / 16)).2
      * 16 ^ k = u at e1 ⊢
    constructor
    · omega
    constructor
    · omega
    · omega

theorem nibble_carry_chain (a b c : Nat) (ha : a < 4294967296) (hb : b < 4294967296)
    (hc : c ≤ 1) :
    (nripple 8 a b c).1 = (a + b + c) % 4294967296
      ∧ (nripple 8 a b c).2 = (a + b + c) / 4294967296 := by
  have hp : (16 : Nat) ^ 8 = 4294967296 := by decide
  rw [← hp] at ha hb ⊢
  obtain ⟨e1, e2, e3⟩ := nripple_spec 8 a b c ha hb hc
  rw [hp] at e1 e3 ⊢
  constructor <;> omega

theorem nibble_sub (a b : Nat) (ha : a < 4294967296) (hb : b < 4294967296) :
    (nripple 8 a (4294967296 - 1 - b) 1).1 = (a + 4294967296 - b) % 4294967296 := by
  have h := (nibble_carry_chain a (4294967296 - 1 - b) 1 ha (by omega) (by omega)).1
  rw [h]
  omega

/-- digit k (k < 8) of the chain result is digit k of the 32-bit sum. -/
theorem nibble_digit (a b c k : Nat) (ha : a < 4294967296) (hb : b < 4294967296)
    (hc : c ≤ 1) :
    (nripple 8 a b c).1 / 16 ^ k % 16 = (a + b + c) % 4294967296 / 16 ^ k % 16 := by
  rw [(nibble_carry_chain a b c ha hb hc).1]

/-- carry out of the low k nibbles of a + 1 happens exactly when they are all 0xF. -/
theorem inc_carry_iff (a k : Nat) :
    (a % 16 ^ k + 1) / 16 ^ k = 1 ↔ a % 16 ^ k = 16 ^ k - 1 := by
  have hpos : 0 < 16 ^ k := Nat.pow_pos (by decide)
  have hlt : a % 16 ^ k < 16 ^ k := Nat.mod_lt a hpos
  generalize a % 16 ^ k = r at hlt ⊢
  generalize 16 ^ k = P at hpos hlt ⊢
  constructor
  · intro h
    have h1 : P ≤ r + 1 := by
      apply Nat.le_of_not_lt
      intro hl
      rw [Nat.div_eq_of_lt hl] at h
      exact absurd h (by decide)
    omega
  · intro h
    have : r + 1 = P := by omega
    rw [this, Nat.div_self hpos]

#print axioms nripple_spec
#print axioms nibble_carry_chain
#print axioms nibble_sub
#print axioms nibble_digit
#print axioms inc_carry_iff
