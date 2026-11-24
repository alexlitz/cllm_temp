/-
Frame-selection compaction for the 0.5B long-run protocol: the invariant and
its preservation, for unbounded history length.  Lean 4 core only (no Mathlib).
Mirrors analysis/proof_05b_compaction/compaction_z3.py lemma for lemma.

  L        frames emitted so far (emission indices 1..L; 0 is the seed frame)
  st i     frame i is a true store frame
  wr i a   store frame i writes byte address a
  lw a     latest writer of a (0 = never written)
  inC / inK  membership of the context before / after a selection
  pred i   stream predecessor of i in a context (0 = seed)
The model fetches the opcode of a context frame through its stream
predecessor's PC, so it sees the class of frame `pred i + 1`.
-/
namespace Compaction

structure Inv (L : Nat) (st : Nat → Prop) (lw : α → Nat) (inX : Nat → Prop) : Prop where
  j0  : ∀ i, inX i → 1 ≤ i ∧ i ≤ L
  j0l : 1 ≤ L → inX L
  j1  : 2 ≤ L → inX (L - 1)
  j2  : ∀ i, inX i → st i → 1 < i → inX (i - 1)
  j3  : ∀ p, (p = 0 ∨ inX p) → p < L → ¬ inX (p + 1) → ¬ st (p + 1)
  j4  : ∀ a, 1 ≤ lw a → inX (lw a)

/-- What `select_frames` guarantees (rules R1 with tail ≥ 2, R2, R3, R4, seed). -/
structure Closure (L : Nat) (st : Nat → Prop) (lw : α → Nat) (inC inK : Nat → Prop) : Prop where
  sub   : ∀ i, inK i → inC i
  last  : 1 ≤ L → inK L
  tail2 : 2 ≤ L → inC (L - 1) → inK (L - 1)
  r2    : ∀ a, 1 ≤ lw a → inC (lw a) → inK (lw a)
  r3    : ∀ i, inK i → st i → 1 < i → inC (i - 1) → inK (i - 1)
  r4    : ∀ i, inK i → inC (i + 1) → st (i + 1) → inK (i + 1)
  seed  : inC 1 → st 1 → inK 1

/-- G3: selection preserves the invariant. -/
theorem select_preserves {α : Type} {L : Nat} {st : Nat → Prop} {lw : α → Nat}
    {inC inK : Nat → Prop}
    (hI : Inv L st lw inC) (hC : Closure L st lw inC inK) : Inv L st lw inK where
  j0  := fun i h => hI.j0 i (hC.sub i h)
  j0l := hC.last
  j1  := fun h => hC.tail2 h (hI.j1 h)
  j2  := fun i hk hs hi => hC.r3 i hk hs hi (hI.j2 i (hC.sub i hk) hs hi)
  j3  := by
    intro p hp hpL hnk hs
    by_cases hc : inC (p + 1)
    · cases hp with
      | inl h0 =>
        subst h0
        exact hnk (hC.seed hc hs)
      | inr hk => exact hnk (hC.r4 p hk hc hs)
    · exact hI.j3 p (hp.elim Or.inl (fun hk => Or.inr (hC.sub p hk))) hpL hc hs
  j4  := fun a h => hC.r2 a h (hI.j4 a h)

/-- G5: the driver's R3 assertion (predecessor of a kept store is in the context). -/
theorem r3_pred_present {α : Type} {L : Nat} {st : Nat → Prop} {lw : α → Nat}
    {inC inK : Nat → Prop}
    (hI : Inv L st lw inC) (hC : Closure L st lw inC inK)
    (i : Nat) (hk : inK i) (hs : st i) (hi : 1 < i) : inC (i - 1) :=
  hI.j2 i (hC.sub i hk) hs hi

/-- Stream predecessor: largest context index below i, or 0. -/
structure IsPred (inX : Nat → Prop) (pred : Nat → Nat) : Prop where
  lt   : ∀ i, 1 ≤ i → pred i < i
  mem  : ∀ i, 1 ≤ i → pred i = 0 ∨ inX (pred i)
  gap  : ∀ i j, 1 ≤ i → pred i < j → j < i → ¬ inX j

/-- G1a: in an invariant context the store-ness the model computes for a frame
(through its stream predecessor's PC) is its true store-ness. -/
theorem eff_store_eq {α : Type} {L : Nat} {st : Nat → Prop} {lw : α → Nat}
    {inX : Nat → Prop} {pred : Nat → Nat}
    (hI : Inv L st lw inX) (hP : IsPred inX pred) (k : Nat) (hk : inX k) :
    st (pred k + 1) ↔ st k := by
  have hk1 := (hI.j0 k hk).1
  have hkL := (hI.j0 k hk).2
  have hlt := hP.lt k hk1
  by_cases hf : pred k + 1 = k
  · rw [hf]
  · have hlt2 : pred k + 1 < k := by omega
    have hn : ¬ inX (pred k + 1) := hP.gap k (pred k + 1) hk1 (by omega) hlt2
    have h1 : ¬ st (pred k + 1) := hI.j3 (pred k) (hP.mem k hk1) (by omega) hn
    have h2 : ¬ st k := by
      intro hs
      have hin : inX (k - 1) := hI.j2 k hk hs (by omega)
      exact hP.gap k (k - 1) hk1 (by omega) (by omega) hin
    exact ⟨fun h => absurd h h1, fun h => absurd h h2⟩

/-- G1b: a context store frame is faithful. -/
theorem store_faithful {α : Type} {L : Nat} {st : Nat → Prop} {lw : α → Nat}
    {inX : Nat → Prop} {pred : Nat → Nat}
    (hI : Inv L st lw inX) (hP : IsPred inX pred) (k : Nat) (hk : inX k) (hs : st k) :
    pred k + 1 = k := by
  have hk1 := (hI.j0 k hk).1
  have hlt := hP.lt k hk1
  apply Classical.byContradiction
  intro hf
  have hin : inX (k - 1) := hI.j2 k hk hs (by omega)
  exact hP.gap k (k - 1) hk1 (by omega) (by omega) hin

/-- G1c: the last frame is faithful (its END row decides HALT correctly). -/
theorem last_faithful {α : Type} {L : Nat} {st : Nat → Prop} {lw : α → Nat}
    {inX : Nat → Prop} {pred : Nat → Nat}
    (hI : Inv L st lw inX) (hP : IsPred inX pred) (hL : 1 ≤ L) : pred L + 1 = L := by
  have hlt := hP.lt L hL
  apply Classical.byContradiction
  intro hf
  have hin : inX (L - 1) := hI.j1 (by omega)
  exact hP.gap L (L - 1) hL (by omega) (by omega) hin

/-- History facts about the latest-writer map. -/
structure Hist (L : Nat) (st : Nat → Prop) (wr : Nat → α → Prop) (lw : α → Nat) : Prop where
  isw  : ∀ a, 1 ≤ lw a → st (lw a) ∧ wr (lw a) a
  max  : ∀ i a, 1 ≤ i → i ≤ L → st i → wr i a → i ≤ lw a

/-- G2: read equivalence.  For every byte address the context holds the true
latest writer as an effective key, no effective key for that address is more
recent, and a never-written address has no effective key at all. -/
theorem read_equiv {α : Type} {L : Nat} {st : Nat → Prop} {wr : Nat → α → Prop} {lw : α → Nat}
    {inX : Nat → Prop} {pred : Nat → Nat}
    (hI : Inv L st lw inX) (hP : IsPred inX pred) (hH : Hist L st wr lw) (a : α) :
    (1 ≤ lw a → inX (lw a) ∧ st (pred (lw a) + 1) ∧ wr (lw a) a) ∧
    (∀ k, inX k → st (pred k + 1) → wr k a → 1 ≤ lw a ∧ k ≤ lw a) := by
  constructor
  · intro h
    have hin := hI.j4 a h
    exact ⟨hin, (eff_store_eq hI hP _ hin).mpr (hH.isw a h).1, (hH.isw a h).2⟩
  · intro k hk he hw
    have hs : st k := (eff_store_eq hI hP k hk).mp he
    have hb := hI.j0 k hk
    have := hH.max k a hb.1 hb.2 hs hw
    omega

/-- G4: appending the next emitted frame preserves the invariant. -/
theorem append_preserves {α : Type} {L : Nat} {st : Nat → Prop} {lw lw' : α → Nat}
    {inC : Nat → Prop}
    (hI : Inv L st lw inC) (hlw : ∀ a, lw' a = L + 1 ∨ lw' a = lw a) :
    Inv (L + 1) st lw' (fun i => inC i ∨ i = L + 1) where
  j0  := by
    intro i h
    cases h with
    | inl h => have := hI.j0 i h; omega
    | inr h => omega
  j0l := fun _ => Or.inr rfl
  j1  := by
    intro h
    have hL : 1 ≤ L := by omega
    have : L + 1 - 1 = L := by omega
    rw [this]
    exact Or.inl (hI.j0l hL)
  j2  := by
    intro i h hs hi
    cases h with
    | inl h => exact Or.inl (hI.j2 i h hs hi)
    | inr h =>
      subst h
      have hL : 1 ≤ L := by omega
      have : L + 1 - 1 = L := by omega
      rw [this]
      exact Or.inl (hI.j0l hL)
  j3  := by
    intro p hp hpL hn hs
    have hn1 : ¬ inC (p + 1) := fun h => hn (Or.inl h)
    have hne : p + 1 ≠ L + 1 := fun h => hn (Or.inr h)
    have hp' : p = 0 ∨ inC p := by
      cases hp with
      | inl h => exact Or.inl h
      | inr h =>
        cases h with
        | inl h => exact Or.inr h
        | inr h => omega
    exact hI.j3 p hp' (by omega) hn1 hs
  j4  := by
    intro a h
    cases hlw a with
    | inl h1 => exact Or.inr h1
    | inr h1 => rw [h1] at h ⊢; exact Or.inl (hI.j4 a h)


/-- G6 (sink distance): the maximal run of store frames ending at the last frame L,
together with the non-store frame p just before it, is entirely in an Inv context.
Since kept frames are contiguous 35-token blocks, the distance from the next query
to the nearest zero sink (row 33 of frame p, or BOS when p = 0) is the same as in
the full history: compaction never moves the nearest sink further back. -/
theorem sink_run_kept {α : Type} {L : Nat} {st : Nat → Prop} {lw : α → Nat}
    {inX : Nat → Prop} (hI : Inv L st lw inX) (p : Nat) (hp : p ≤ L)
    (hst : ∀ j, p < j → j ≤ L → st j) :
    ∀ k, k ≤ L - p → 1 ≤ L - k → inX (L - k) := by
  intro k
  induction k with
  | zero => intro _ h1; simpa using hI.j0l (by omega)
  | succ k ih =>
    intro hk h1
    have hi : inX (L - k) := ih (by omega) (by omega)
    have hs : st (L - k) := hst (L - k) (by omega) (by omega)
    have h := hI.j2 (L - k) hi hs (by omega)
    have e : L - k - 1 = L - (k + 1) := by omega
    rw [e] at h
    exact h

/-- G0: the empty history satisfies the invariant. -/
theorem base {α : Type} (st : Nat → Prop) (lw : α → Nat) (h0 : ∀ a, lw a = 0) :
    Inv 0 st lw (fun _ => False) where
  j0  := fun _ h => h.elim
  j0l := fun h => by omega
  j1  := fun h => by omega
  j2  := fun _ h _ _ => h.elim
  j3  := fun _ _ h _ _ => by omega
  j4  := fun a h => by have := h0 a; omega

#print axioms select_preserves
#print axioms eff_store_eq
#print axioms store_faithful
#print axioms last_faithful
#print axioms read_equiv
#print axioms append_preserves
#print axioms base
#print axioms sink_run_kept
end Compaction
