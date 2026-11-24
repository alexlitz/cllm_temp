import Mathlib

/-!
Algebraic lemmas behind the 0.5B lean runner's work skipping (real arithmetic).

* `dedup_first_argmax`: scoring only the non-generic vocabulary rows plus the lowest generic
  row g0 preserves the first-maximum argmax (torch.argmax returns the first maximal index),
  provided all generic rows have equal logits.
* `sum_drop_zero_weights`: dropping terms whose weight is exactly zero leaves a linear map's
  value unchanged (real arithmetic; in floating point only the summation order changes).
* `swiglu_dead_unit`: a SwiGLU unit with zero gate pre-activation, or zero up value,
  contributes 0.
-/

/-- `i` is the first maximiser of `f` over the finite index set `S`. -/
def IsFirstArgmax (f : ℕ → ℝ) (S : Finset ℕ) (i : ℕ) : Prop :=
  i ∈ S ∧ (∀ j ∈ S, f j ≤ f i) ∧ (∀ j ∈ S, j < i → f j < f i)

theorem firstArgmax_unique (f : ℕ → ℝ) (S : Finset ℕ) (i k : ℕ)
    (hi : IsFirstArgmax f S i) (hk : IsFirstArgmax f S k) : i = k := by
  obtain ⟨hiS, hi1, hi2⟩ := hi
  obtain ⟨hkS, hk1, hk2⟩ := hk
  rcases lt_trichotomy i k with h | h | h
  · have a := hk2 i hiS h
    have b := hi1 k hkS
    linarith
  · exact h
  · have a := hi2 k hkS h
    have b := hk1 i hiS
    linarith

theorem dedup_first_argmax (f : ℕ → ℝ) (V G : Finset ℕ) (g0 : ℕ)
    (hG : G ⊆ V) (hg0 : g0 ∈ G) (hmin : ∀ g ∈ G, g0 ≤ g)
    (hconst : ∀ g ∈ G, f g = f g0) (i : ℕ) (hi : IsFirstArgmax f V i) :
    IsFirstArgmax f ((V \ G) ∪ {g0}) i := by
  obtain ⟨hiV, h1, h2⟩ := hi
  have hsub : (V \ G) ∪ {g0} ⊆ V := by
    intro x hx
    rw [Finset.mem_union, Finset.mem_sdiff, Finset.mem_singleton] at hx
    rcases hx with ⟨h, _⟩ | h
    · exact h
    · rw [h]; exact hG hg0
  refine ⟨?_, fun j hj => h1 j (hsub hj), fun j hj hlt => h2 j (hsub hj) hlt⟩
  by_cases hiG : i ∈ G
  · have heq : i = g0 := by
      rcases (hmin i hiG).lt_or_eq with h | h
      · exfalso
        have a := h2 g0 (hG hg0) h
        rw [hconst i hiG] at a
        exact lt_irrefl _ a
      · exact h.symm
    rw [Finset.mem_union, Finset.mem_singleton]
    exact Or.inr heq
  · rw [Finset.mem_union, Finset.mem_sdiff]
    exact Or.inl ⟨hiV, hiG⟩

/-- the deduplicated argmax, mapped back, is THE full-vocabulary first argmax -/
theorem dedup_argmax_eq (f : ℕ → ℝ) (V G : Finset ℕ) (g0 : ℕ)
    (hG : G ⊆ V) (hg0 : g0 ∈ G) (hmin : ∀ g ∈ G, g0 ≤ g)
    (hconst : ∀ g ∈ G, f g = f g0) (i k : ℕ) (hi : IsFirstArgmax f V i)
    (hk : IsFirstArgmax f ((V \ G) ∪ {g0}) k) : k = i :=
  firstArgmax_unique f _ k i hk (dedup_first_argmax f V G g0 hG hg0 hmin hconst i hi)

theorem sum_drop_zero_weights (s t : Finset ℕ) (w x : ℕ → ℝ) (hst : t ⊆ s)
    (hz : ∀ i ∈ s, i ∉ t → w i = 0) :
    ∑ i ∈ s, w i * x i = ∑ i ∈ t, w i * x i := by
  symm
  apply Finset.sum_subset hst
  intro i hi hnt
  rw [hz i hi hnt, zero_mul]

noncomputable def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))

theorem swiglu_dead_unit (g u : ℝ) (h : g = 0 ∨ u = 0) : silu g * u = 0 := by
  rcases h with h | h
  · simp [silu, h]
  · simp [h]
