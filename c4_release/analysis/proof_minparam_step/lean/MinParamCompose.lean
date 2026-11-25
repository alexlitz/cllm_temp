/-
  Composition theorem for the min-param machines (llmvm-fp64 / llmvm-fp32).

  The per-step simulation lemma (one shipped machine step commutes with one
  reference step under the abstraction `alpha`, and preserves the invariant) is
  established by the Z3 step proofs (proof_step.py, queue verdicts) together with
  the unit lemmas.  This file proves, with Lean 4 core only (no Mathlib), that
  the per-step lemma implies whole-trace equality:

  * `sim_all`      : unbounded (fp32: the invariant is preserved by every step);
  * `sim_bounded`  : with a measure `m` (fp64: max(|SP|,|BP|)) that may grow by at
                     most `G` per step and must stay `<= B`, from a start with
                     `m s <= T`, every run of `n` steps with `T + n*G <= B` agrees;
  * `fp64_horizon` : the concrete fp64 numbers: T = 2^22 (STACK_TOP),
                     G = 2^34 + 8, B = 2^53 - 2^35 give n = 524,285 steps, and
                     524,286 is not covered by this argument (`fp64_horizon_tight`).
-/
namespace MinParamCompose

def iter {α : Type} (f : α → α) : Nat → α → α
  | 0, s => s
  | n + 1, s => iter f n (f s)

theorem sim_all {M R : Type} (stepM : M → M) (stepR : R → R) (alpha : M → R)
    (Inv : M → Prop)
    (h : ∀ s, Inv s → alpha (stepM s) = stepR (alpha s) ∧ Inv (stepM s)) :
    ∀ n s, Inv s → alpha (iter stepM n s) = iter stepR n (alpha s) ∧ Inv (iter stepM n s) := by
  intro n
  induction n with
  | zero => intro s hs; exact ⟨rfl, hs⟩
  | succ k ih =>
    intro s hs
    obtain ⟨h1, h2⟩ := h s hs
    obtain ⟨e, i⟩ := ih (stepM s) h2
    refine ⟨?_, i⟩
    show alpha (iter stepM k (stepM s)) = iter stepR k (stepR (alpha s))
    rw [e, h1]

theorem sim_bounded {M R : Type} (stepM : M → M) (stepR : R → R) (alpha : M → R)
    (Inv : M → Prop) (m : M → Nat) (B G : Nat)
    (h : ∀ s, Inv s → m s ≤ B →
      alpha (stepM s) = stepR (alpha s) ∧ Inv (stepM s) ∧ m (stepM s) ≤ m s + G) :
    ∀ n s T, Inv s → m s ≤ T → T + n * G ≤ B →
      alpha (iter stepM n s) = iter stepR n (alpha s) := by
  intro n
  induction n with
  | zero => intro s T _ _ _; rfl
  | succ k ih =>
    intro s T hs hm hb
    have hk : (k + 1) * G = k * G + G := Nat.succ_mul k G
    have hmB : m s ≤ B := by
      generalize k * G = P at hk hb
      omega
    obtain ⟨h1, h2, h3⟩ := h s hs hmB
    have hT : m (stepM s) ≤ T + G := by omega
    have hb' : (T + G) + k * G ≤ B := by
      generalize k * G = P at hk hb ⊢
      omega
    have e := ih (stepM s) (T + G) h2 hT hb'
    show alpha (iter stepM k (stepM s)) = iter stepR k (stepR (alpha s))
    rw [e, h1]

/-- fp64 constants: STACK_TOP = 2^22, per-step growth 2^34 + 8, bound 2^53 - 2^35. -/
theorem fp64_horizon : 4194304 + 524285 * 17179869192 ≤ 9007164895002624 := by decide

theorem fp64_horizon_tight : ¬ (4194304 + 524286 * 17179869192 ≤ 9007164895002624) := by decide

theorem fp64_constants :
    4194304 = 2 ^ 22 ∧ 17179869192 = 2 ^ 34 + 8 ∧ 9007164895002624 = 2 ^ 53 - 2 ^ 35 := by decide

/-- The fp64 instance: any machine/reference pair satisfying the per-step lemma
    with these constants agrees for the first 524,285 steps from a state with
    max(|SP|,|BP|) <= STACK_TOP. -/
theorem fp64_trace {M R : Type} (stepM : M → M) (stepR : R → R) (alpha : M → R)
    (Inv : M → Prop) (m : M → Nat)
    (h : ∀ s, Inv s → m s ≤ 9007164895002624 →
      alpha (stepM s) = stepR (alpha s) ∧ Inv (stepM s) ∧ m (stepM s) ≤ m s + 17179869192) :
    ∀ s n, Inv s → m s ≤ 4194304 → n ≤ 524285 →
      alpha (iter stepM n s) = iter stepR n (alpha s) := by
  intro s n hs hm hn
  apply sim_bounded stepM stepR alpha Inv m 9007164895002624 17179869192 h n s 4194304 hs hm
  have h1 := fp64_horizon
  have h2 : n * 17179869192 ≤ 524285 * 17179869192 := Nat.mul_le_mul_right _ hn
  exact Nat.le_trans (Nat.add_le_add_left h2 4194304) h1

end MinParamCompose

#print axioms MinParamCompose.sim_all
#print axioms MinParamCompose.sim_bounded
#print axioms MinParamCompose.fp64_trace
