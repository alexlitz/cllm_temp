/-
  Seam soundness of a segment-lane verifier with EXTERNAL (host / file) state.

  S : serial full states   (registers, shim memory, interactive Host + stdout buffer, open files)
  L : lane states          (registers, byte memory, ext = (fd table, next_fd, LiteHost.state()))
  F : serial step, G : lane step, abs : S -> L the abstraction (alpha on the host part).
  sim : G (abs s) = abs (F s)          -- lane step refines the serial step on abstracted states
  obs : obsL (abs s) = obsS s          -- what the draft is compared against (PC, AX, SP, BP, output)

  Draft (untrusted): seeds `seed i` of segment i, claimed observations `d t`.
  Checks: C0  seed 0 = abs boot
          C1  every step j < K of every passing segment i < m matches the draft
          C23 seam i -> i+1 (i < m): the next seed equals the lane's state after K steps
              (registers by construction + C1, memory by C3, ext by C3_seam_io)
          and a partial segment m whose first p (< K... or any p <= K) steps pass C1.
  Theorem: every accepted step t (1 <= t <= m*K + p) equals the serial machine.
-/

def iter {α : Type} (f : α → α) : Nat → α → α
  | 0, a => a
  | n + 1, a => iter f n (f a)

theorem iter_succ' {α : Type} (f : α → α) (n : Nat) (a : α) :
    iter f (n + 1) a = f (iter f n a) := by
  induction n generalizing a with
  | zero => rfl
  | succ n ih => show iter f (n + 1) (f a) = f (iter f (n + 1) a); rw [ih]; rfl

theorem iter_add {α : Type} (f : α → α) (n k : Nat) (a : α) :
    iter f (n + k) a = iter f k (iter f n a) := by
  induction k with
  | zero => rfl
  | succ k ih => rw [← Nat.add_assoc, iter_succ', ih, iter_succ']

theorem iter_sim {S L : Type} (F : S → S) (G : L → L) (abs : S → L)
    (sim : ∀ s, G (abs s) = abs (F s)) (n : Nat) (s : S) :
    iter G n (abs s) = abs (iter F n s) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih => show iter G n (G (abs s)) = abs (iter F n (F s)); rw [sim, ih]

theorem seeds_serial {S L : Type} (F : S → S) (G : L → L) (abs : S → L)
    (sim : ∀ s, G (abs s) = abs (F s)) (boot : S) (K m : Nat) (seed : Nat → L)
    (C0 : seed 0 = abs boot)
    (C23 : ∀ i, i < m → seed (i + 1) = iter G K (seed i)) :
    ∀ i, i ≤ m → seed i = abs (iter F (i * K) boot) := by
  intro i
  induction i with
  | zero => intro _; rw [Nat.zero_mul]; exact C0
  | succ i ih =>
    intro h
    rw [C23 i (by omega), ih (by omega), iter_sim F G abs sim, ← iter_add]
    congr 2
    rw [Nat.succ_mul]

theorem seam_sound {S L O : Type} (F : S → S) (G : L → L) (abs : S → L)
    (obsS : S → O) (obsL : L → O)
    (sim : ∀ s, G (abs s) = abs (F s)) (obs : ∀ s, obsL (abs s) = obsS s)
    (boot : S) (K m p : Nat) (hp : p ≤ K) (seed : Nat → L) (d : Nat → O)
    (C0 : seed 0 = abs boot)
    (C1 : ∀ i, i < m → ∀ j, j < K → obsL (iter G (j + 1) (seed i)) = d (i * K + j + 1))
    (C1p : ∀ j, j < p → obsL (iter G (j + 1) (seed m)) = d (m * K + j + 1))
    (C23 : ∀ i, i < m → seed (i + 1) = iter G K (seed i)) :
    ∀ t, 1 ≤ t → t ≤ m * K + p → d t = obsS (iter F t boot) := by
  intro t h1 h2
  have hs := seeds_serial F G abs sim boot K m seed C0 C23
  -- write t = i*K + j + 1 with either i < m, j < K, or i = m, j < p
  by_cases hk : K = 0
  · subst hk
    have : p = 0 := by omega
    subst this; rw [Nat.mul_zero] at h2; omega
  · have hK : 0 < K := Nat.pos_of_ne_zero hk
    let i := (t - 1) / K
    let j := (t - 1) % K
    have ht : t = i * K + j + 1 := by
      have := Nat.div_add_mod (t - 1) K
      simp only [i, j]; rw [Nat.mul_comm]; omega
    have hj : j < K := Nat.mod_lt _ hK
    by_cases hi : i < m
    · rw [ht, ← C1 i hi j hj, hs i (by omega), iter_sim F G abs sim, obs, ← iter_add]
      simp only [Nat.add_assoc]
    · have him : i = m := by
        have : i ≤ m := by
          apply Nat.le_of_not_lt; intro hlt
          have : (m + 1) * K ≤ i * K := Nat.mul_le_mul_right K hlt
          rw [Nat.succ_mul] at this; omega
        omega
      have hjp : j < p := by rw [him] at ht; omega
      rw [ht, him, ← C1p j hjp, hs m (Nat.le_refl m), iter_sim F G abs sim, obs, ← iter_add]
      simp only [Nat.add_assoc]

/-- Without C23 at a seam the conclusion fails (the hole a short round opens):
    a seed that is NOT the lane's end state can make an accepted observation wrong. -/
theorem seam_needed : ¬ (∀ (seed : Nat → Nat) (d : Nat → Nat),
    seed 0 = 0 → (∀ j, j < 1 → (iter Nat.succ (j + 1) (seed 0)) = d (0 * 1 + j + 1)) →
    (∀ j, j < 1 → (iter Nat.succ (j + 1) (seed 1)) = d (1 * 1 + j + 1)) →
    d 2 = iter Nat.succ 2 0) := by
  intro h
  have := h (fun i => if i = 0 then 0 else 5) (fun t => if t = 1 then 1 else 6) rfl
    (by intro j hj; have : j = 0 := by omega
        subst this; rfl)
    (by intro j hj; have : j = 0 := by omega
        subst this; rfl)
  simp [iter] at this

#print axioms seam_sound
#print axioms seam_needed
