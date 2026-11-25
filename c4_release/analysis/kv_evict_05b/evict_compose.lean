/-
KV eviction composition lemma (docs/KV_EVICTION_05B.md), Lean 4 core, no Mathlib.

Fix one query. Entries are cache positions e < N with fp32 scores s e (any integer scale: the
lemma only uses order and addition).  `present e` says e is still in the cache when the query is
evaluated; `dropped e` = not present.  Every drop was justified by one of the two proven rules:
  * tail rule:  some present entry p has  s p >= s e + T  (the query's own tail, never dropped);
  * pair rule:  some NEWER entry n (e < n < N; present or itself dropped) has  s n >= s e + T.
Claim: then every dropped entry is beaten by T (T >= 0) by some PRESENT entry, i.e. the softmax
row max is at least s e + T, so (with T = 104.5 nats and softmax_underflow.py) its weight is 0.
Proof: strong induction on N - e (pair dominators are strictly newer, entries are bounded).
-/

theorem dominated_by_present
    (N : Nat) (s : Nat → Int) (T : Int) (hT : 0 ≤ T) (present : Nat → Bool)
    (just : ∀ e, e < N → present e = false →
      (∃ p, p < N ∧ present p = true ∧ s e + T ≤ s p) ∨
      (∃ n, e < n ∧ n < N ∧ s e + T ≤ s n)) :
    ∀ e, e < N → present e = false → ∃ p, p < N ∧ present p = true ∧ s e + T ≤ s p := by
  -- induction on k = N - e
  have key : ∀ k, ∀ e, N - e = k → e < N → present e = false →
      ∃ p, p < N ∧ present p = true ∧ s e + T ≤ s p := by
    intro k
    induction k using Nat.strongRecOn with
    | _ k ih =>
      intro e hk he hd
      cases just e he hd with
      | inl h => exact h
      | inr h =>
        obtain ⟨n, hen, hnN, hsn⟩ := h
        cases hpn : present n with
        | true => exact ⟨n, hnN, hpn, hsn⟩
        | false =>
          have hlt : N - n < k := by omega
          obtain ⟨p, hpN, hpp, hsp⟩ := ih (N - n) hlt n rfl hnN hpn
          refine ⟨p, hpN, hpp, ?_⟩
          have : s e + T ≤ s n := hsn
          omega
  intro e he hd
  exact key (N - e) e rfl he hd

/-- The dominator beats every dropped entry by T, and T ≥ 0 makes the dropped entry never the
row maximum: the maximum over present entries is ≥ s e + T ≥ s e. -/
theorem dropped_not_max
    (N : Nat) (s : Nat → Int) (T : Int) (hT : 0 ≤ T) (present : Nat → Bool)
    (just : ∀ e, e < N → present e = false →
      (∃ p, p < N ∧ present p = true ∧ s e + T ≤ s p) ∨
      (∃ n, e < n ∧ n < N ∧ s e + T ≤ s n))
    (e : Nat) (he : e < N) (hd : present e = false) :
    ∃ p, p < N ∧ present p = true ∧ s e ≤ s p := by
  obtain ⟨p, hp, hpp, hs⟩ := dominated_by_present N s T hT present just e he hd
  exact ⟨p, hp, hpp, by omega⟩

#print axioms dominated_by_present
#print axioms dropped_not_max
