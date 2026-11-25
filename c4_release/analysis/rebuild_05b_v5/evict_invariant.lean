/-
  v5 memory-key eviction invariant (abstract policy), Lean 4 core only.

  The host processes store events (address, key row) in emission order and keeps a map
  `latest : address -> row`.  On a new event (a, r) the previous latest row of `a` becomes dead
  and is evicted; every other cached key stays.  We prove, by induction over the event list:

    * `kept_unique`  : at most one cached key per address;
    * `kept_latest`  : the cached key of an address is the row of its LAST event;
    (kept_latest also gives completeness: an address with an event has its last row cached, and an
     address without one has none.)

  The cache is modelled as the list of rows the policy keeps after each step (`step`), not as the
  closed form, so the theorems are about the incremental policy the runner implements.
-/

def lastRow : List (Nat × Nat) → Nat → Option Nat
  | [], _ => none
  | (b, r) :: es, a =>
    match lastRow es a with
    | some x => some x
    | none => if b = a then some r else none

/-- incremental cache: list of (address, row) kept after processing the events left to right -/
def step (cache : List (Nat × Nat)) (e : Nat × Nat) : List (Nat × Nat) :=
  (cache.filter (fun c => c.1 != e.1)) ++ [e]

def run : List (Nat × Nat) → List (Nat × Nat)
  | es => es.foldl step []

theorem mem_step (cache : List (Nat × Nat)) (e c : Nat × Nat) :
    c ∈ step cache e ↔ (c ∈ cache ∧ c.1 ≠ e.1) ∨ c = e := by
  unfold step
  simp [List.mem_append, List.mem_filter]

/-- the invariant: at most one entry per address -/
def Uniq (cache : List (Nat × Nat)) : Prop :=
  ∀ c d, c ∈ cache → d ∈ cache → c.1 = d.1 → c = d

theorem uniq_step (cache : List (Nat × Nat)) (e : Nat × Nat) (h : Uniq cache) :
    Uniq (step cache e) := by
  intro c d hc hd hcd
  rw [mem_step] at hc hd
  rcases hc with ⟨hc, hce⟩ | hc <;> rcases hd with ⟨hd, hde⟩ | hd
  · exact h c d hc hd hcd
  · subst hd; exact absurd hcd hce
  · subst hc; exact absurd hcd.symm hde
  · rw [hc, hd]

theorem uniq_foldl (es : List (Nat × Nat)) (cache : List (Nat × Nat)) (h : Uniq cache) :
    Uniq (es.foldl step cache) := by
  induction es generalizing cache with
  | nil => simpa using h
  | cons e es ih => exact ih (step cache e) (uniq_step cache e h)

theorem kept_unique (es : List (Nat × Nat)) : Uniq (run es) := by
  unfold run
  exact uniq_foldl es [] (by intro c d hc; simp at hc)

/-- the entry kept for address a after the events is exactly the row of a's LAST event (lastRow
scans the tail first), and none is kept for an address never written (cache starts empty) -/
theorem foldl_latest (es : List (Nat × Nat)) :
    ∀ (cache : List (Nat × Nat)) (a r : Nat),
      ((a, r) ∈ es.foldl step cache ↔
        (lastRow es a = some r ∨ (lastRow es a = none ∧ (a, r) ∈ cache))) := by
  induction es with
  | nil => intro cache a r; simp [lastRow]
  | cons e es ih =>
    intro cache a r
    rw [List.foldl_cons, ih (step cache e) a r, mem_step]
    obtain ⟨b, s⟩ := e
    cases hl : lastRow es a with
    | some x => simp [lastRow, hl]
    | none =>
      by_cases hb : b = a
      · subst hb
        simp [lastRow, hl]
        constructor
        · intro h; exact h.symm
        · intro h; exact h.symm
      · have hb' : a ≠ b := fun h => hb h.symm
        simp [lastRow, hl, hb, hb']

theorem kept_latest (es : List (Nat × Nat)) (a r : Nat) :
    (a, r) ∈ run es ↔ lastRow es a = some r := by
  unfold run
  rw [foldl_latest es [] a r]
  simp

#print axioms kept_unique
#print axioms kept_latest
