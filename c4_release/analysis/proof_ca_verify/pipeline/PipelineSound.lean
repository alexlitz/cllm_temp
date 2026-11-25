/-
  Soundness of the PIPELINED checkpoint verifier (analysis/speculation_all/pipelined_tier2.py
  with the per-chunk sound rule of analysis/specdecode/tier2_core.py), for ANY step function
  and ANY draft.  Core Lean 4, no Mathlib.

  Objects
    σ           machine state (registers + memory [+ external state])
    reg, mem    projections that jointly determine the state (hypothesis `ext`)
    G           the serial stock step (FullISACleverVM.step: I/O intercept, else CleverVM.step)
    F           the lane step (CleverVM.step on the lane memory object)
    io r        "the op fetched at r's PC is not lane-executable" (C4's LANE_OPS test)
    agree       ¬ io (reg s) → G s = F s     (S3/S4 of PROOF_FASTPATH_SOUNDNESS + C6)
  One chunk (one verify_pack program): segment seeds cp i (draft checkpoints, untrusted),
  draft rows d t (registers after step t, untrusted), verified prefix p, K steps/segment.
    C1  i*K+j < p, j < K  →  d (i*K+j) = reg (F^(j+1) (cp i))           (lanes vs draft)
    C23 (i+1)*K < p        →  reg (cp (i+1)) = d (i*K+(K-1))              (C2)
                              ∧ mem (cp (i+1)) = mem (F^K (cp i))         (C3)
    C4  t < p              →  ¬ io (pre t),  pre 0 = reg (cp 0), pre (t+1) = d t
  (in tier2_core a C2/C3 failure of seam i sets the segment's first failure to K, i.e. the
  program prefix to (i+1)*K, hence the guard "(i+1)*K < p").
  Pipeline: chunk c has SB full segments + a 1-step tail segment; chunks c < C are fully
  verified (p = SB*K+1) and contribute SB*K steps each; chunk C contributes a ≤ p_C steps.
    C0   cp_0 0 ≡ boot                      (registers and memory)
    C0'  cp_(c+1) 0 ≡ cp_c SB  for c < C    (decided with the VERIFIER's chunk counter c)
  Theorem `pipeline_sound`: every accepted draft row is the serial machine's registers at
  that global step:  d_c t = reg (G^(c*(SB*K)+t+1) boot).  Corollary `pipeline_state`:
  the lane state of every accepted step IS the serial state, so its memory write and its
  (absent) I/O request are the serial machine's.
-/
namespace CAVerify

def iter {σ : Type} (F : σ → σ) : Nat → σ → σ
  | 0, s => s
  | n+1, s => iter F n (F s)

theorem iter_succ' {σ : Type} (F : σ → σ) (n : Nat) (s : σ) :
    iter F (n+1) s = F (iter F n s) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    show iter F (n+1) (F s) = F (iter F (n+1) s)
    rw [ih (F s)]
    rfl

theorem iter_add {σ : Type} (F : σ → σ) (a b : Nat) (s : σ) :
    iter F (a + b) s = iter F b (iter F a s) := by
  induction a generalizing s with
  | zero => simp [iter]
  | succ n ih =>
    have h : n + 1 + b = (n + b) + 1 := by omega
    rw [h]
    show iter F (n + b) (F s) = iter F b (iter F n (F s))
    exact ih (F s)

structure Mach (σ R Mm : Type) where
  F : σ → σ
  G : σ → σ
  reg : σ → R
  mem : σ → Mm
  io : R → Prop
  ext : ∀ a b, reg a = reg b → mem a = mem b → a = b
  agree : ∀ s, ¬ io (reg s) → G s = F s

variable {σ R Mm : Type}

def pre (M : Mach σ R Mm) (cp : Nat → σ) (d : Nat → R) : Nat → R
  | 0 => M.reg (cp 0)
  | t+1 => d t

structure ChunkOK (M : Mach σ R Mm) (K : Nat) (cp : Nat → σ) (d : Nat → R) (p : Nat) : Prop where
  c1 : ∀ i j, j < K → i*K + j < p → d (i*K + j) = M.reg (iter M.F (j+1) (cp i))
  c2 : ∀ i, (i+1)*K < p → M.reg (cp (i+1)) = d (i*K + (K-1))
  c3 : ∀ i, (i+1)*K < p → M.mem (cp (i+1)) = M.mem (iter M.F K (cp i))
  c4 : ∀ t, t < p → ¬ M.io (pre M cp d t)

/-- Inside one verified chunk: every lane state is the serial state, seeds included. -/
theorem chunk_lanes (M : Mach σ R Mm) (K : Nat) (hK : 0 < K) (cp : Nat → σ) (d : Nat → R)
    (p : Nat) (h : ChunkOK M K cp d p) (boot : σ) (P : Nat)
    (h0 : cp 0 = iter M.G P boot) :
    ∀ i, i*K < p → (cp i = iter M.G (P + i*K) boot) ∧
      (∀ j, j ≤ K → i*K + j ≤ p → iter M.F j (cp i) = iter M.G (P + i*K + j) boot) := by
  intro i
  induction i with
  | zero =>
    intro hp
    have hseed : cp 0 = iter M.G (P + 0*K) boot := by simp [h0]
    refine ⟨hseed, ?_⟩
    intro j
    induction j with
    | zero => intro _ _; simp [iter, h0]
    | succ j ihj =>
      intro hjK hjp
      have ih := ihj (by omega) (by omega)
      have hpre : M.reg (iter M.F j (cp 0)) = pre M cp d (0*K + j) := by
        cases j with
        | zero => simp [iter, pre]
        | succ j' =>
          have e : 0*K + (j'+1) = (0*K + j') + 1 := by omega
          rw [e]
          show M.reg (iter M.F (j'+1) (cp 0)) = d (0*K + j')
          exact (h.c1 0 j' (by omega) (by omega)).symm
      have hnio : ¬ M.io (M.reg (iter M.F j (cp 0))) := by
        rw [hpre]; exact h.c4 _ (by omega)
      rw [iter_succ', ih, ← M.agree _ (by rw [← ih]; exact hnio),
        ← iter_succ' M.G (P + 0*K + j) boot]
      rfl
  | succ i ih =>
    intro hp
    have hiK : i*K < p := by rw [Nat.succ_mul] at hp; omega
    obtain ⟨_, hlane⟩ := ih hiK
    have hp' : (i+1)*K < p := hp
    have hend : iter M.F K (cp i) = iter M.G (P + i*K + K) boot :=
      hlane K (Nat.le_refl K) (by rw [Nat.succ_mul] at hp; omega)
    have hreg : M.reg (cp (i+1)) = M.reg (iter M.F K (cp i)) := by
      rw [h.c2 i hp']
      have := h.c1 i (K-1) (by omega) (by rw [Nat.succ_mul] at hp; omega)
      rw [this]
      have e : K - 1 + 1 = K := by omega
      rw [e]
    have hseed : cp (i+1) = iter M.G (P + (i+1)*K) boot := by
      rw [M.ext _ _ hreg (h.c3 i hp'), hend, Nat.succ_mul]
      congr 1
      omega
    refine ⟨hseed, ?_⟩
    intro j
    induction j with
    | zero => intro _ _; simp [iter, hseed]
    | succ j ihj =>
      intro hjK hjp
      have ih2 := ihj (by omega) (by omega)
      have hpre : M.reg (iter M.F j (cp (i+1))) = pre M cp d ((i+1)*K + j) := by
        cases j with
        | zero =>
          -- the seam: pre ((i+1)K) = d (iK + K-1) = reg (cp (i+1))   (C2)
          have e : (i+1)*K + 0 = (i*K + (K-1)) + 1 := by rw [Nat.succ_mul]; omega
          rw [e]
          show M.reg (cp (i+1)) = d (i*K + (K-1))
          exact h.c2 i hp'
        | succ j' =>
          have e : (i+1)*K + (j'+1) = ((i+1)*K + j') + 1 := by omega
          rw [e]
          show M.reg (iter M.F (j'+1) (cp (i+1))) = d ((i+1)*K + j')
          exact (h.c1 (i+1) j' (by omega) (by omega)).symm
      have hnio : ¬ M.io (M.reg (iter M.F j (cp (i+1)))) := by
        rw [hpre]; exact h.c4 _ (by omega)
      rw [iter_succ', ih2, ← M.agree _ (by rw [← ih2]; exact hnio),
        ← iter_succ' M.G (P + (i+1)*K + j) boot]
      rfl

/-- Inside one verified chunk: every verified draft row is the serial registers. -/
theorem chunk_rows (M : Mach σ R Mm) (K : Nat) (hK : 0 < K) (cp : Nat → σ) (d : Nat → R)
    (p : Nat) (h : ChunkOK M K cp d p) (boot : σ) (P : Nat)
    (h0 : cp 0 = iter M.G P boot) :
    ∀ t, t < p → d t = M.reg (iter M.G (P + t + 1) boot) := by
  intro t ht
  have hdm := Nat.div_add_mod t K
  have hml := Nat.mod_lt t hK
  have hcomm : t / K * K = K * (t / K) := Nat.mul_comm _ _
  have hiK : (t / K) * K < p := by omega
  obtain ⟨_, hl⟩ := chunk_lanes M K hK cp d p h boot P h0 (t / K) hiK
  have e : (t / K) * K + t % K = t := by omega
  have hc1 := h.c1 (t / K) (t % K) hml (by omega)
  rw [e] at hc1
  rw [hc1, hl (t % K + 1) (by omega) (by omega)]
  congr 2
  omega

/-- A full chunk (p = SB*K+1) ties its tail checkpoint cp SB to the serial state. -/
theorem chunk_tail (M : Mach σ R Mm) (K SB : Nat) (hK : 0 < K) (cp : Nat → σ) (d : Nat → R)
    (h : ChunkOK M K cp d (SB*K+1)) (boot : σ) (P : Nat)
    (h0 : cp 0 = iter M.G P boot) :
    cp SB = iter M.G (P + SB*K) boot :=
  (chunk_lanes M K hK cp d (SB*K+1) h boot P h0 SB (by omega)).1

structure PipeOK (M : Mach σ R Mm) (K SB : Nat) (boot : σ) (cp : Nat → Nat → σ)
    (d : Nat → Nat → R) (C pC : Nat) : Prop where
  c0 : M.reg (cp 0 0) = M.reg boot ∧ M.mem (cp 0 0) = M.mem boot
  c0' : ∀ c, c < C → M.reg (cp (c+1) 0) = M.reg (cp c SB) ∧ M.mem (cp (c+1) 0) = M.mem (cp c SB)
  full : ∀ c, c < C → ChunkOK M K (cp c) (d c) (SB*K+1)
  last : ChunkOK M K (cp C) (d C) pC

theorem pipeline_starts (M : Mach σ R Mm) (K SB : Nat) (hK : 0 < K) (boot : σ)
    (cp : Nat → Nat → σ) (d : Nat → Nat → R) (C pC : Nat)
    (h : PipeOK M K SB boot cp d C pC) :
    ∀ c, c ≤ C → cp c 0 = iter M.G (c*(SB*K)) boot := by
  intro c
  induction c with
  | zero => intro _; simp [iter]; exact M.ext _ _ h.c0.1 h.c0.2
  | succ c ih =>
    intro hc
    have hs := ih (by omega)
    have ht := chunk_tail M K SB hK (cp c) (d c) (h.full c (by omega)) boot _ hs
    have hc0 := h.c0' c (by omega)
    rw [M.ext _ _ hc0.1 hc0.2, ht, Nat.succ_mul]

/-- MAIN THEOREM: every accepted row (chunks c < C: rows t < SB*K; chunk C: rows t < a,
    a ≤ pC) equals the serial stock machine's registers after global step c*(SB*K)+t. -/
theorem pipeline_sound (M : Mach σ R Mm) (K SB : Nat) (hK : 0 < K) (boot : σ)
    (cp : Nat → Nat → σ) (d : Nat → Nat → R) (C pC a : Nat) (ha : a ≤ pC)
    (h : PipeOK M K SB boot cp d C pC) :
    ∀ c t, ((c < C ∧ t < SB*K) ∨ (c = C ∧ t < a)) →
      d c t = M.reg (iter M.G (c*(SB*K) + t + 1) boot) := by
  intro c t hct
  cases hct with
  | inl hl =>
    exact chunk_rows M K hK (cp c) (d c) (SB*K+1) (h.full c hl.1) boot _
      (pipeline_starts M K SB hK boot cp d C pC h c (by omega)) t (by omega)
  | inr hr =>
    obtain ⟨rfl, hta⟩ := hr
    exact chunk_rows M K hK (cp c) (d c) pC h.last boot _
      (pipeline_starts M K SB hK boot cp d c pC h c (Nat.le_refl _)) t (by omega)

/-- Corollary (data): the lane STATE (registers, memory, any external state in σ) before
    every accepted step is the serial state, so the step's memory write and I/O request —
    any function of the pre-state — are the serial machine's; and no accepted lane step is
    an I/O step (C4). -/
theorem pipeline_state (M : Mach σ R Mm) (K SB : Nat) (hK : 0 < K) (boot : σ)
    (cp : Nat → Nat → σ) (d : Nat → Nat → R) (C pC : Nat)
    (h : PipeOK M K SB boot cp d C pC) {W : Type} (write : σ → W) :
    ∀ c i j, ((c < C ∧ i*K + j < SB*K+1) ∨ (c = C ∧ i*K + j < pC)) → j < K →
      iter M.F j (cp c i) = iter M.G (c*(SB*K) + i*K + j) boot ∧
      write (iter M.F j (cp c i)) = write (iter M.G (c*(SB*K) + i*K + j) boot) := by
  intro c i j hc hj
  have key : iter M.F j (cp c i) = iter M.G (c*(SB*K) + i*K + j) boot := by
    cases hc with
    | inl hl =>
      have hs := pipeline_starts M K SB hK boot cp d C pC h c (by omega)
      exact ((chunk_lanes M K hK (cp c) (d c) (SB*K+1) (h.full c hl.1) boot _ hs i
        (by omega)).2 j (by omega) (by omega))
    | inr hr =>
      obtain ⟨rfl, hp⟩ := hr
      have hs := pipeline_starts M K SB hK boot cp d c pC h c (Nat.le_refl _)
      exact ((chunk_lanes M K hK (cp c) (d c) pC h.last boot _ hs i (by omega)).2 j
        (by omega) (by omega))
  exact ⟨key, by rw [key]⟩

/-- Why the chunk index must be the verifier's own: if chunk 1 may be checked against
    `boot` (C0) instead of chunk 0's tail (C0'), the replay of chunk 0 passes every check
    and its rows are claimed at global steps SB*K.. — a concrete instance where the
    claimed row is not the serial one (2-state machine, K = SB = 1). -/
def toyM : Mach Bool Bool Unit where
  F := not
  G := not
  reg := id
  mem := fun _ => ()
  io := fun _ => False
  ext := by intro a b h _; exact h
  agree := by intro _ _; rfl

theorem relabel_replay_unsound :
    ∃ (cp : Nat → Nat → Bool) (d : Nat → Nat → Bool),
      ChunkOK toyM 1 (cp 0) (d 0) 2 ∧ ChunkOK toyM 1 (cp 1) (d 1) 2 ∧
      cp 0 0 = false ∧ cp 1 0 = false ∧      -- both chunks pass C0 against boot = false
      d 1 0 ≠ toyM.reg (iter toyM.G (1*(1*1) + 0 + 1) false) := by
  refine ⟨fun _ i => if i = 0 then false else true, fun _ t => if t = 0 then true else false,
    ?_, ?_, rfl, rfl, ?_⟩
  · refine ⟨?_, ?_, ?_, ?_⟩
    · intro i j hj hp
      have : j = 0 := by omega
      subst this
      have : i = 0 ∨ i = 1 := by omega
      cases this with
      | inl h => subst h; decide
      | inr h => subst h; decide
    · intro i hp
      have : i = 0 := by omega
      subst this; decide
    · intro i _; rfl
    · intro t _ h; exact h
  · refine ⟨?_, ?_, ?_, ?_⟩
    · intro i j hj hp
      have : j = 0 := by omega
      subst this
      have : i = 0 ∨ i = 1 := by omega
      cases this with
      | inl h => subst h; decide
      | inr h => subst h; decide
    · intro i hp
      have : i = 0 := by omega
      subst this; decide
    · intro i _; rfl
    · intro t _ h; exact h
  · decide

end CAVerify

#print axioms CAVerify.pipeline_sound
#print axioms CAVerify.pipeline_state
#print axioms CAVerify.relabel_replay_unsound
