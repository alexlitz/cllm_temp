/-
  Whole-run composition theorem for the 35-token frame networks (llmvm-fp64-frames).
  docs/COMPOSITION_THEOREM.md.  Lean 4 core only (no Mathlib).  [draft -- AI-written, pending review]

  What this file proves.  Given the ROW-INTERFACE FACTS `Facts` about a network (eight named
  statements, each the conclusion of existing per-component proofs on the real weights plus the
  glue checks of check_compose.py; see the doc for the record of each), the autoregressive token
  stream of the network equals the reference VM's frame stream for N steps, for every program
  and every N within the stated bounds, and the token after the frame of a HALT step is HALT.

  What Lean checks here (nothing below is assumed):
    * the induction over steps and, inside a step, over the 35 emitted tokens (each token is fed
      back and becomes context: well-formedness of the context is preserved by every emitted
      token);
    * memory: "attention read = latest matching store row in the token history, else 0"
      (Facts.mem_hit / mem_miss) equals the reference VM's memory function (`mem_log`);
    * the operand invariant: the frame's STK field equals mem[SP] of the reference VM
      (`regs_inv`), so the step core's left operand (read from the previous frame) is the
      reference's `word(sp)`; and the new STK field ("own write wins, else mem[SP']") is
      mem'[SP'];
    * the age of every memory read is within the horizon when 35*N <= H;
    * halting: the token after the frame of the HALT step is HALT, and no earlier frame is
      followed by HALT.

    * `Model.model_facts`: the hypothesis set `Facts` is satisfiable (a decoding network that
      replays `core` satisfies all of it, for every `core` and `prog`), so the theorem is not
      vacuous.

  What is NOT in this file: the facts themselves (float evaluation of the real weights).  They are
  hypotheses (the fields of `Facts`); `#print axioms` at the end shows the theorem uses no axiom
  beyond Lean's own.

  Words are an abstract type `W` (32-bit words in the instance); the only word operations the
  composition needs are equality, the constant 0, SP_INIT, and x + 4 (the LEV read address).
  The per-opcode semantics is the abstract function `core` (= check_alu.spec_step in the
  instance): the same `core` is used by the reference VM and by Facts.core, so the composition
  is independent of the ALU.
-/
namespace FrameCompose

inductive Tok where
  | byte (b : Nat)
  | mark (k : Nat)        -- 0 PC, 1 AX, 2 SP, 3 BP, 4 STK
  | mst | mnp | endT | seed | halt
  | other (n : Nat)       -- prompt-only tokens (BOS, MIN, opcodes)
  deriving DecidableEq

structure Frame (W : Type) where
  pc : W
  ax : W
  sp : W
  bp : W
  stk : W
  store : Bool
  ma : W
  mv : W

structure CoreOut (W : Type) where
  pc : W
  ax : W
  sp : W
  bp : W
  store : Bool
  ma : W
  mv : W
  halt : Bool

/-- Everything that is fixed for one run: the word operations, the ISA step, the program. -/
structure Machine (W I : Type) where
  bt : W → Nat → Nat                -- byte j of a word (frame codec)
  zero : W
  spInit : W
  add4 : W → W
  /-- core ins pc ax sp bp stk rdAx rdBp rdBp4 (check_alu.spec_step) -/
  core : I → W → W → W → W → W → W → W → W → CoreOut W
  wired : I → Prop                  -- the 30 opcodes of the base build
  prog : W → Option I               -- instruction whose index is the given word
  L : Nat                           -- rows of the prompt before the seed frame (BOS, entries, SEED)
  PT : Nat → Tok                    -- those prompt tokens
  ageOK : Nat → Prop                -- memory-read distances (rows) the memory heads are proven for

section
variable {W I : Type} [DecidableEq W]
set_option linter.unusedSectionVars false

def regOf (f : Frame W) (k : Nat) : W :=
  if k = 0 then f.pc else if k = 1 then f.ax else if k = 2 then f.sp else if k = 3 then f.bp
  else f.stk

/-- The 35 tokens of a frame (codec.frame_tokens / seed_frame_ids); `last` is END, or SEED for
    the seed frame. -/
def ftok (M : Machine W I) (f : Frame W) (last : Tok) (e : Nat) : Tok :=
  if e < 25 then
    (if e % 5 = 0 then Tok.mark (e / 5) else Tok.byte (M.bt (regOf f (e / 5)) (e % 5 - 1)))
  else if e = 25 then (if f.store then Tok.mst else Tok.mnp)
  else if e < 30 then Tok.byte (M.bt f.ma (e - 26))
  else if e < 34 then Tok.byte (M.bt f.mv (e - 30))
  else last

def lastOf (t : Nat) : Tok := if t = 0 then Tok.seed else Tok.endT

def base (M : Machine W I) (t : Nat) : Nat := M.L + 35 * t
def stepRow (M : Machine W I) (t : Nat) : Nat := M.L + 35 * t + 34

def spells (M : Machine W I) (S : Nat → Tok) (b : Nat) (f : Frame W) (last : Tok) : Prop :=
  ∀ e, e < 35 → S (b + e) = ftok M f last e

/-- Syntactic well-formedness of the context up to the end of frame t. -/
def WF (M : Machine W I) (S : Nat → Tok) (t : Nat) : Prop :=
  (∀ r, r < M.L → S r = M.PT r) ∧ ∀ i, i ≤ t → ∃ f, spells M S (base M i) f (lastOf i)

def seedFrame (M : Machine W I) : Frame W :=
  { pc := M.zero, ax := M.zero, sp := M.spInit, bp := M.spInit, stk := M.zero,
    store := false, ma := M.zero, mv := M.zero }

/-- The next frame and the HALT flag the step row computes from the gathered previous frame `g`,
    the fetched instruction and the memory reads `rd` (check_alu's claims, incl. the STK' rule). -/
def stepFrame (M : Machine W I) (ins : I) (g : Frame W) (rd : W → W) : Frame W × Bool :=
  let o := M.core ins g.pc g.ax g.sp g.bp g.stk (rd g.ax) (rd g.bp) (rd (M.add4 g.bp))
  ({ pc := o.pc, ax := o.ax, sp := o.sp, bp := o.bp,
     stk := if o.store = true ∧ o.ma = o.sp then o.mv else rd o.sp,
     store := o.store, ma := o.ma, mv := o.mv }, o.halt)

/-- The network as the composition sees it: the emitted token and four families of internal
    values at the step row of frame t (the row whose input is the frame's END / SEED). -/
structure Net (W I : Type) where
  net : (Nat → Tok) → Nat → Tok            -- argmax token emitted at row r
  G : (Nat → Tok) → Nat → Frame W          -- gathered previous frame (+ this row's memory key)
  FI : (Nat → Tok) → Nat → Option I        -- fetch head result
  RD : (Nat → Tok) → Nat → W → W           -- memory-head read at an address
  OUT : (Nat → Tok) → Nat → Frame W × Bool -- next-frame lanes, HALT_NEXT

/-- THE TRUST BASE: the row-interface facts.  Each field names the existing proofs it restates
    (docs/COMPOSITION_THEOREM.md section 3 gives records, exact hypotheses and remaining gaps). -/
structure Facts (M : Machine W I) (N : Net W I) : Prop where
  /-- F-GATHER (embedding E1, marker head + role decode E2, frame-family heads dmax 34 / gap 35):
      at the step row of a well-formed context the gathered fields are the previous frame's. -/
  gather : ∀ S t f, WF M S t → spells M S (base M t) f (lastOf t) → N.G S t = f
  /-- F-FETCH (program-entry gathers dmax 6 / gap 8, fetch head exact match, unique keys). -/
  fetch : ∀ S t, WF M S t → N.FI S t = M.prog (N.G S t).pc
  /-- F-MEM hit (memory heads: latest matching key wins; keys sit at step rows, 35 rows apart). -/
  mem_hit : ∀ S t i a, WF M S t → i ≤ t → (N.G S i).store = true → (N.G S i).ma = a →
      (∀ j, i < j → j ≤ t → ¬((N.G S j).store = true ∧ (N.G S j).ma = a)) →
      M.ageOK (35 * (t - i)) → N.RD S t a = (N.G S i).mv
  /-- F-MEM miss (softmax1 sink: a never-written address reads exactly 0). -/
  mem_miss : ∀ S t a, WF M S t →
      (∀ i, i ≤ t → ¬((N.G S i).store = true ∧ (N.G S i).ma = a)) → N.RD S t a = M.zero
  /-- F-CORE (check_alu + check_recip: every wired opcode, all 32-bit inputs). -/
  core : ∀ S t ins, WF M S t → N.FI S t = some ins → M.wired ins →
      N.OUT S t = stepFrame M ins (N.G S t) (N.RD S t)
  /-- F-EMIT, first token of the run (the seed frame's step row; HALT_IN = 0 because VALID = 0 at
      the prompt's first SEED row). -/
  emit0_seed : ∀ S, WF M S 0 → N.net S (stepRow M 0) = Tok.mark 0
  /-- F-EMIT at a later step row: PC marker, or HALT when the frame that just ended was produced
      by a HALT step (emit head + HALT relay + unembedding E4). -/
  emit0 : ∀ S t ins, WF M S (t + 1) → N.FI S t = some ins → M.wired ins →
      N.net S (stepRow M (t + 1)) = if (N.OUT S t).2 = true then Tok.halt else Tok.mark 0
  /-- F-EMIT at the other 34 rows (emit head dmax 34 / gap 35, emit select E3, unembedding E4). -/
  emitk : ∀ S t ins k, WF M S t → N.FI S t = some ins → M.wired ins → k < 34 →
      (∀ j, j ≤ k → S (base M (t + 1) + j) = ftok M (N.OUT S t).1 Tok.endT j) →
      N.net S (base M (t + 1) + k) = ftok M (N.OUT S t).1 Tok.endT (k + 1)

/-- The autoregressive loop (run.generate): the prompt is given, every later token is the
    network's own argmax at the previous row. -/
def IsRun (M : Machine W I) (N : Net W I) (S : Nat → Tok) : Prop :=
  (∀ r, r < M.L → S r = M.PT r) ∧ spells M S (base M 0) (seedFrame M) Tok.seed ∧
  ∀ r, stepRow M 0 ≤ r → S (r + 1) = N.net S r

/-! ### The reference VM (validate_autonomous_corpus88.reference) -/

structure VM (W : Type) where
  pc : W
  ax : W
  sp : W
  bp : W
  mem : W → W

def upd (m : W → W) (a v : W) : W → W := fun x => if x = a then v else m x

def vmOut (M : Machine W I) (ins : I) (s : VM W) : CoreOut W :=
  M.core ins s.pc s.ax s.sp s.bp (s.mem s.sp) (s.mem s.ax) (s.mem s.bp) (s.mem (M.add4 s.bp))

def vmNext (o : CoreOut W) (s : VM W) : VM W :=
  { pc := o.pc, ax := o.ax, sp := o.sp, bp := o.bp,
    mem := if o.store = true then upd s.mem o.ma o.mv else s.mem }

/-- the trace entry of the reference: registers, stk = word(sp), the store row -/
def frameOf (o : CoreOut W) (s' : VM W) : Frame W :=
  { pc := s'.pc, ax := s'.ax, sp := s'.sp, bp := s'.bp, stk := s'.mem s'.sp,
    store := o.store, ma := o.ma, mv := o.mv }

def ref (M : Machine W I) : Nat → VM W
  | 0 => { pc := M.zero, ax := M.zero, sp := M.spInit, bp := M.spInit, mem := fun _ => M.zero }
  | k + 1 => match M.prog (ref M k).pc with
    | some ins => vmNext (vmOut M ins (ref M k)) (ref M k)
    | none => ref M k

def refFrame (M : Machine W I) : Nat → Frame W
  | 0 => seedFrame M
  | k + 1 => match M.prog (ref M k).pc with
    | some ins => frameOf (vmOut M ins (ref M k)) (ref M (k + 1))
    | none => seedFrame M

def refHalt (M : Machine W I) (k : Nat) : Bool :=
  match M.prog (ref M k).pc with
  | some ins => (vmOut M ins (ref M k)).halt
  | none => false

/-- The reference run is inside the theorem's domain for its first n steps: the PC addresses an
    instruction, the opcode is wired, and no step before the last one is HALT. -/
def RunOK (M : Machine W I) (n : Nat) : Prop :=
  ∀ k, k < n → ∃ ins, M.prog (ref M k).pc = some ins ∧ M.wired ins ∧
    (k + 1 < n → refHalt M k = false)

/-! ### Reference-side lemmas -/

theorem regs_inv (M : Machine W I) (n : Nat) (hok : RunOK M n) :
    ∀ k, k ≤ n → (refFrame M k).pc = (ref M k).pc ∧ (refFrame M k).ax = (ref M k).ax ∧
      (refFrame M k).sp = (ref M k).sp ∧ (refFrame M k).bp = (ref M k).bp ∧
      (refFrame M k).stk = (ref M k).mem (ref M k).sp := by
  intro k hk
  cases k with
  | zero => simp [refFrame, ref, seedFrame]
  | succ j =>
    obtain ⟨ins, hp, _, _⟩ := hok j (by omega)
    simp [refFrame, ref, hp, frameOf]

def hit (M : Machine W I) (k : Nat) (a : W) : Prop :=
  (refFrame M k).store = true ∧ (refFrame M k).ma = a

/-- The reference memory is the latest store row of the frame stream, else 0. -/
theorem mem_log (M : Machine W I) (n : Nat) (hok : RunOK M n) (a : W) :
    ∀ t, t ≤ n →
      (∃ i, i ≤ t ∧ hit M i a ∧ (∀ j, i < j → j ≤ t → ¬ hit M j a) ∧
        (ref M t).mem a = (refFrame M i).mv) ∨
      ((∀ i, i ≤ t → ¬ hit M i a) ∧ (ref M t).mem a = M.zero) := by
  intro t
  induction t with
  | zero =>
    intro _
    refine Or.inr ⟨?_, ?_⟩
    · intro i hi
      have h0 : i = 0 := by omega
      subst h0
      simp [hit, refFrame, seedFrame]
    · simp [ref]
  | succ t ih =>
    intro ht
    obtain ⟨ins, hp, _, _⟩ := hok t (by omega)
    have hF : refFrame M (t + 1) = frameOf (vmOut M ins (ref M t)) (ref M (t + 1)) := by
      simp [refFrame, hp]
    have hR : ref M (t + 1) = vmNext (vmOut M ins (ref M t)) (ref M t) := by
      simp [ref, hp]
    by_cases hh : hit M (t + 1) a
    · -- this step stores at a: it is the latest hit
      refine Or.inl ⟨t + 1, Nat.le_refl _, hh, ?_, ?_⟩
      · intro j h1 h2; omega
      · obtain ⟨hs, hm⟩ := hh
        rw [hF] at hs hm
        simp [frameOf] at hs hm
        rw [hR, hF]
        simp [vmNext, frameOf, hs, upd, hm]
    · -- this step does not store at a: memory at a is unchanged
      have hmem : (ref M (t + 1)).mem a = (ref M t).mem a := by
        rw [hR]
        by_cases hs : (vmOut M ins (ref M t)).store = true
        · have hne : ¬ a = (vmOut M ins (ref M t)).ma := by
            intro he
            apply hh
            refine ⟨?_, ?_⟩
            · rw [hF]; simp [frameOf, hs]
            · rw [hF]; simp [frameOf, he]
          simp [vmNext, hs, upd, hne]
        · simp [vmNext, hs]
      rcases ih (by omega) with ⟨i, hi, hhit, hlater, hval⟩ | ⟨hnone, hval⟩
      · refine Or.inl ⟨i, by omega, hhit, ?_, ?_⟩
        · intro j h1 h2
          by_cases hj : j = t + 1
          · subst hj; exact hh
          · exact hlater j h1 (by omega)
        · rw [hmem]; exact hval
      · refine Or.inr ⟨?_, ?_⟩
        · intro i hi
          by_cases hj : i = t + 1
          · subst hj; exact hh
          · exact hnone i (by omega)
        · rw [hmem]; exact hval

/-- the STK' rule: "own write wins, else mem[SP']" is mem'[SP'] -/
theorem stk_rule (o : CoreOut W) (m : W → W) :
    (if o.store = true ∧ o.ma = o.sp then o.mv else m o.sp) =
      (if o.store = true then upd m o.ma o.mv else m) o.sp := by
  by_cases hs : o.store = true
  · by_cases he : o.ma = o.sp
    · simp [hs, he, upd]
    · have he' : ¬ o.sp = o.ma := fun x => he x.symm
      simp [hs, he, he', upd]
  · simp [hs]

/-! ### The composition -/

variable (M : Machine W I) (N : Net W I)

/-- the context spells the reference frames 0..t -/
def Inv (S : Nat → Tok) (t : Nat) : Prop :=
  ∀ i, i ≤ t → spells M S (base M i) (refFrame M i) (lastOf i)

theorem wf_of_inv (S : Nat → Tok) (hP : ∀ r, r < M.L → S r = M.PT r) (t : Nat)
    (h : Inv M S t) : ∀ i, i ≤ t → WF M S i := by
  intro i hi
  refine ⟨hP, ?_⟩
  intro j hj
  exact ⟨refFrame M j, h j (by omega)⟩

/-- At the step row of frame t (context = reference frames 0..t) the network's next-frame lanes
    are the reference's frame t+1 and its HALT flag. -/
theorem out_eq (F : Facts M N) (n : Nat) (hok : RunOK M n)
    (hage : ∀ d, d ≤ 35 * n → M.ageOK d)
    (S : Nat → Tok) (hP : ∀ r, r < M.L → S r = M.PT r) (t : Nat) (ht : t < n)
    (h : Inv M S t) :
    ∃ ins, N.FI S t = some ins ∧ M.wired ins ∧
      N.OUT S t = (refFrame M (t + 1), refHalt M t) := by
  have hwf := wf_of_inv M S hP t h
  have hG : ∀ i, i ≤ t → N.G S i = refFrame M i := by
    intro i hi
    exact F.gather S i (refFrame M i) (hwf i hi) (h i hi)
  obtain ⟨ins, hp, hw, _⟩ := hok t ht
  obtain ⟨rpc, rax, rsp, rbp, rstk⟩ := regs_inv M n hok t (by omega)
  have hFI : N.FI S t = some ins := by
    rw [F.fetch S t (hwf t (Nat.le_refl _)), hG t (Nat.le_refl _), rpc, hp]
  -- every memory read equals the reference memory
  have hRD : N.RD S t = (ref M t).mem := by
    funext a
    rcases mem_log M n hok a t (by omega) with ⟨i, hi, hhit, hlater, hval⟩ | ⟨hnone, hval⟩
    · rw [hval, ← hG i hi]
      apply F.mem_hit S t i a (hwf t (Nat.le_refl _)) hi
      · rw [hG i hi]; exact hhit.1
      · rw [hG i hi]; exact hhit.2
      · intro j h1 h2
        rw [hG j h2]
        exact hlater j h1 h2
      · apply hage
        have : t - i ≤ n := by omega
        exact Nat.mul_le_mul_left 35 this
    · rw [hval]
      apply F.mem_miss S t a (hwf t (Nat.le_refl _))
      intro i hi
      rw [hG i hi]
      exact hnone i hi
  refine ⟨ins, hFI, hw, ?_⟩
  rw [F.core S t ins (hwf t (Nat.le_refl _)) hFI hw, hG t (Nat.le_refl _), hRD]
  have hF : refFrame M (t + 1) = frameOf (vmOut M ins (ref M t)) (ref M (t + 1)) := by
    simp [refFrame, hp]
  have hR : ref M (t + 1) = vmNext (vmOut M ins (ref M t)) (ref M t) := by
    simp [ref, hp]
  have hH : refHalt M t = (vmOut M ins (ref M t)).halt := by
    simp [refHalt, hp]
  rw [hF, hR, hH]
  simp only [stepFrame, rpc, rax, rsp, rbp, rstk, vmOut, frameOf, vmNext]
  -- the STK' rule: own write wins, else mem[SP'] == mem'[SP']
  rw [stk_rule]
  rfl

theorem ftok_zero (f : Frame W) (last : Tok) : ftok M f last 0 = Tok.mark 0 := by
  simp [ftok]

theorem ftok_last (f : Frame W) (last : Tok) : ftok M f last 34 = last := by
  simp [ftok]

/-- One step: if the context spells reference frames 0..t (t < n), the 35 tokens the network
    emits next spell reference frame t+1. -/
theorem step_frame (F : Facts M N) (n : Nat) (hok : RunOK M n)
    (hage : ∀ d, d ≤ 35 * n → M.ageOK d)
    (S : Nat → Tok) (hrun : IsRun M N S) (t : Nat) (ht : t < n) (h : Inv M S t) :
    spells M S (base M (t + 1)) (refFrame M (t + 1)) Tok.endT := by
  obtain ⟨hP, _, hAR⟩ := hrun
  have hwf := wf_of_inv M S hP t h
  obtain ⟨ins, hFI, hw, hOUT⟩ := out_eq M N F n hok hage S hP t ht h
  -- token 0 of frame t+1: emitted by the step row of frame t
  have h0 : S (base M (t + 1)) = Tok.mark 0 := by
    have e1 : base M (t + 1) = stepRow M t + 1 := by simp only [base, stepRow]; omega
    rw [e1, hAR (stepRow M t) (by simp only [stepRow]; omega)]
    cases t with
    | zero => exact F.emit0_seed S (hwf 0 (Nat.le_refl _))
    | succ u =>
      have hu : Inv M S u := fun i hi => h i (by omega)
      obtain ⟨ins', hFI', hw', hOUT'⟩ := out_eq M N F n hok hage S hP u (by omega) hu
      rw [F.emit0 S u ins' (hwf (u + 1) (Nat.le_refl _)) hFI' hw', hOUT']
      obtain ⟨_, _, _, hnh⟩ := hok u (by omega)
      simp [hnh (by omega)]
  -- tokens 1..34: induction over the offset; each emitted token extends the spelled prefix
  have hk : ∀ k, k ≤ 34 → ∀ j, j ≤ k →
      S (base M (t + 1) + j) = ftok M (refFrame M (t + 1)) Tok.endT j := by
    intro k
    induction k with
    | zero =>
      intro _ j hj
      have : j = 0 := by omega
      subst this
      rw [ftok_zero]; exact h0
    | succ k ih =>
      intro hk1 j hj
      by_cases hjk : j ≤ k
      · exact ih (by omega) j hjk
      · have hj' : j = k + 1 := by omega
        subst hj'
        have e1 : base M (t + 1) + (k + 1) = (base M (t + 1) + k) + 1 := by omega
        rw [e1, hAR (base M (t + 1) + k) (by simp only [base, stepRow]; omega)]
        have hpre : ∀ j, j ≤ k → S (base M (t + 1) + j) = ftok M (N.OUT S t).1 Tok.endT j := by
          intro j hj
          rw [hOUT]
          exact ih (by omega) j hj
        rw [F.emitk S t ins k (hwf t (Nat.le_refl _)) hFI hw (by omega) hpre, hOUT]
  intro e he
  exact hk 34 (Nat.le_refl _) e (by omega)

/-- WHOLE-RUN THEOREM.  For every run S of the network on the prompt, every n such that the
    reference run is in the domain for n steps and every memory-read distance up to 35 n rows is
    within the proven range: the token stream spells the reference frames 0..n (token for token,
    rows L .. L + 35 (n+1) - 1). -/
theorem whole_run (F : Facts M N) (n : Nat) (hok : RunOK M n)
    (hage : ∀ d, d ≤ 35 * n → M.ageOK d) (S : Nat → Tok) (hrun : IsRun M N S) :
    ∀ t, t ≤ n → Inv M S t := by
  intro t
  induction t with
  | zero =>
    intro _ i hi
    have : i = 0 := by omega
    subst this
    simpa [lastOf, refFrame] using hrun.2.1
  | succ t ih =>
    intro ht i hi
    by_cases hit' : i ≤ t
    · exact ih (by omega) i hit'
    · have : i = t + 1 := by omega
      subst this
      have := step_frame M N F n hok hage S hrun t (by omega) (ih (by omega))
      simpa [lastOf] using this

/-- HALTING.  If step n-1 of the reference is HALT, the token after frame n is HALT (the host
    loop stops there); by RunOK no earlier step is HALT, and `whole_run` shows every earlier
    frame is followed by a PC marker, so the run has exactly n frames. -/
theorem halts (F : Facts M N) (n : Nat) (hok : RunOK M (n + 1))
    (hage : ∀ d, d ≤ 35 * (n + 1) → M.ageOK d) (S : Nat → Tok) (hrun : IsRun M N S)
    (hh : refHalt M n = true) :
    S (base M (n + 2)) = Tok.halt := by
  have hinv := whole_run M N F (n + 1) hok hage S hrun (n + 1) (Nat.le_refl _)
  obtain ⟨hP, _, hAR⟩ := hrun
  have hwf := wf_of_inv M S hP (n + 1) hinv
  have hu : Inv M S n := fun i hi => hinv i (by omega)
  obtain ⟨ins, hFI, hw, hOUT⟩ := out_eq M N F (n + 1) hok hage S hP n (by omega) hu
  have e1 : base M (n + 2) = stepRow M (n + 1) + 1 := by simp only [base, stepRow]; omega
  rw [e1, hAR (stepRow M (n + 1)) (by simp only [stepRow]; omega),
    F.emit0 S n ins (hwf (n + 1) (Nat.le_refl _)) hFI hw, hOUT]
  simp [hh]

/-- Instance of the age bound for the bounded base build: every distance up to 35 n is within
    the memory heads' proven horizon H when 35 n <= H. -/
theorem age_bounded (H n : Nat) (h : 35 * n ≤ H) : ∀ d, d ≤ 35 * n → d ≤ H := by
  intro d hd; omega

/-- The base fp64 build's numbers: H = 2^34 - 24 rows (mpframes-fp64-heads), so
    n <= 490,853,404 steps; one more step is not covered by this argument. -/
theorem fp64_base_horizon : 35 * 490853404 ≤ 2 ^ 34 - 24 ∧ ¬ (35 * 490853405 ≤ 2 ^ 34 - 24) := by
  decide

/-- The unbounded build without eviction (literal full cache): the memory heads are proven while
    the newest same-address write is within cap - g = 2^33 - 24 rows of the read
    (fub-fp64-unbounded-check U4), so n <= 245,426,701 steps by this argument. -/
theorem fp64_unb_fullcache_horizon :
    35 * 245426701 ≤ 2 ^ 33 - 24 ∧ ¬ (35 * 245426702 ≤ 2 ^ 33 - 24) := by
  decide

/-- With bounded-KV eviction the memory facts hold at every distance (U5): no age condition. -/
theorem age_unbounded (n : Nat) : ∀ d, d ≤ 35 * n → (fun _ : Nat => True) d := by
  intro _ _; trivial

end

/-! ### The facts are jointly satisfiable (the theorem is not vacuous)

A network that decodes the token stream and replays `core` satisfies every field of `Facts`,
for every `core`, every `prog`, every `ageOK`, with W = Nat and the frame codec that puts a whole
word in byte 0.  (This is a consistency witness for the hypothesis set; it says nothing about the
real weights.) -/
namespace Model
variable {I : Type}

def bt0 (w : Nat) (j : Nat) : Nat := if j = 0 then w else 0

def tokVal : Tok → Nat
  | Tok.byte b => b
  | _ => 0

def dec (S : Nat → Tok) (b : Nat) : Frame Nat :=
  { pc := tokVal (S (b + 1)), ax := tokVal (S (b + 6)), sp := tokVal (S (b + 11)),
    bp := tokVal (S (b + 16)), stk := tokVal (S (b + 21)),
    store := decide (S (b + 25) = Tok.mst), ma := tokVal (S (b + 26)), mv := tokVal (S (b + 30)) }

def memAt (M : Machine Nat I) (S : Nat → Tok) : Nat → Nat → Nat
  | 0, a => if (dec S (base M 0)).store = true ∧ (dec S (base M 0)).ma = a
            then (dec S (base M 0)).mv else M.zero
  | t + 1, a => if (dec S (base M (t + 1))).store = true ∧ (dec S (base M (t + 1))).ma = a
            then (dec S (base M (t + 1))).mv else memAt M S t a

def outAt (M : Machine Nat I) (S : Nat → Tok) (t : Nat) : Frame Nat × Bool :=
  match M.prog (dec S (base M t)).pc with
  | some ins => stepFrame M ins (dec S (base M t)) (memAt M S t)
  | none => (seedFrame M, false)

def netAt (M : Machine Nat I) (S : Nat → Tok) (r : Nat) : Tok :=
  if (r - M.L) % 35 = 34 then
    (if (r - M.L) / 35 = 0 then Tok.mark 0
     else if (outAt M S ((r - M.L) / 35 - 1)).2 = true then Tok.halt else Tok.mark 0)
  else ftok M (outAt M S ((r - M.L) / 35 - 1)).1 Tok.endT ((r - M.L) % 35 + 1)

def model (M : Machine Nat I) : Net Nat I :=
  { net := netAt M, G := fun S t => dec S (base M t),
    FI := fun S t => M.prog (dec S (base M t)).pc, RD := memAt M, OUT := outAt M }

theorem dec_spells (M : Machine Nat I) (hbt : M.bt = bt0) (S : Nat → Tok) (b : Nat)
    (f : Frame Nat) (last : Tok) (h : spells M S b f last) : dec S b = f := by
  have h1 := h 1 (by omega)
  have h6 := h 6 (by omega)
  have h11 := h 11 (by omega)
  have h16 := h 16 (by omega)
  have h21 := h 21 (by omega)
  have h25 := h 25 (by omega)
  have h26 := h 26 (by omega)
  have h30 := h 30 (by omega)
  simp [ftok, regOf, hbt, bt0] at h1 h6 h11 h16 h21 h25 h26 h30
  cases f with
  | mk pc ax sp bp stk store ma mv =>
    simp only [dec, h1, h6, h11, h16, h21, h25, h26, h30, tokVal]
    cases store <;> simp

theorem model_facts (M : Machine Nat I) (hbt : M.bt = bt0) : Facts M (model M) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro S t f _ hs
    exact dec_spells M hbt S (base M t) f (lastOf t) hs
  · intro S t _
    rfl
  · -- mem_hit (the model ignores the age)
    intro S t i a _ hi hs hm hl _
    simp only [model] at hs hm hl ⊢
    have aux : ∀ t, i ≤ t →
        (∀ j, i < j → j ≤ t → ¬((dec S (base M j)).store = true ∧ (dec S (base M j)).ma = a)) →
        memAt M S t a = (dec S (base M i)).mv := by
      intro t
      induction t with
      | zero =>
        intro hi _
        have h0 : i = 0 := by omega
        subst h0
        simp [memAt, hs, hm]
      | succ t ih =>
        intro hi hl
        by_cases hit : i = t + 1
        · subst hit
          simp [memAt, hs, hm]
        · have hno := hl (t + 1) (by omega) (Nat.le_refl _)
          have := ih (by omega) (fun j h1 h2 => hl j h1 (by omega))
          simp only [memAt, hno, ite_false]
          exact this
    exact aux t hi hl
  · -- mem_miss
    intro S t
    induction t with
    | zero =>
      intro a _ hn
      have h0 := hn 0 (Nat.le_refl _)
      simp only [model] at h0 ⊢
      simp [memAt, h0]
    | succ t ih =>
      intro a hwf hn
      have h1 := hn (t + 1) (Nat.le_refl _)
      have hwf' : WF M S t := ⟨hwf.1, fun j hj => hwf.2 j (by omega)⟩
      have := ih a hwf' (fun i hi => hn i (by omega))
      simp only [model] at h1 this ⊢
      simp only [memAt, h1, ite_false]
      exact this
  · intro S t ins _ hf _
    simp only [model] at hf ⊢
    simp [outAt, hf]
  · intro S _
    have e : stepRow M 0 - M.L = 34 := by simp only [stepRow]; omega
    simp [model, netAt, e]
  · intro S t ins _ _ _
    have e1 : (stepRow M (t + 1) - M.L) % 35 = 34 := by simp only [stepRow]; omega
    have e2 : (stepRow M (t + 1) - M.L) / 35 = t + 1 := by simp only [stepRow]; omega
    simp [model, netAt, e1, e2] <;> rfl
  · intro S t ins k _ _ _ hk _
    have e1 : (base M (t + 1) + k - M.L) % 35 = k := by simp only [base]; omega
    have e2 : (base M (t + 1) + k - M.L) / 35 = t + 1 := by simp only [base]; omega
    have e3 : ¬ k = 34 := by omega
    simp [model, netAt, e1, e2, e3] <;> rfl

end Model

end FrameCompose

#print axioms FrameCompose.mem_log
#print axioms FrameCompose.out_eq
#print axioms FrameCompose.step_frame
#print axioms FrameCompose.whole_run
#print axioms FrameCompose.halts
#print axioms FrameCompose.fp64_base_horizon
#print axioms FrameCompose.fp64_unb_fullcache_horizon
#print axioms FrameCompose.Model.model_facts
