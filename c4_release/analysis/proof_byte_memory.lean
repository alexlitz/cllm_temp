/-
proof_byte_memory.lean — the refinement induction for byte-addressed memory
(docs/PROOF_BYTE_MEMORY.md), Lean 4 core only (no Mathlib, no lake).

Model.  Addresses are any type `α` with decidable equality; `off k a` is the
address `a + k` (for the machines: mod 2^32 — the theorems hold for ANY `off`,
because the cell and the flat memory use the same one).  Byte values are `Nat`.

  * the CELL keeps an append-only row log `List (α × Nat)`; its byte read is the
    value of the LAST row whose address equals the query, else 0 (`readLast`);
    a word store appends 4 rows, a byte store appends 1; a word read composes
    4 byte reads by place value;
  * the FLAT memory is a function `α → Nat`, zero-filled; a word store writes
    4 bytes in order, a byte store writes 1; a word read composes 4 bytes.

`cell_refines_flat` : for EVERY finite sequence of stores, every byte read and
every word read of the cell equals the flat memory's.  No bound on the length.

Check:  ~/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean analysis/proof_byte_memory.lean
-/

namespace ByteMem

variable {α : Type} [DecidableEq α]

/-- flat memory write -/
def write (m : α → Nat) (a : α) (b : Nat) : α → Nat :=
  fun x => if a = x then b else m x

/-- the cell's byte read over the row log (rows in append order): the value of
the LAST row whose address equals `q`, else 0. -/
def readLast (rows : List (α × Nat)) (q : α) : Nat :=
  rows.foldl (fun acc r => if r.1 = q then r.2 else acc) 0

/-- the flat memory produced by writing the rows in order. -/
def flatOf (rows : List (α × Nat)) : α → Nat :=
  rows.foldl (fun m r => write m r.1 r.2) (fun _ => 0)

theorem fold_agree (rows : List (α × Nat)) (q : α) :
    ∀ (acc : Nat) (m : α → Nat), acc = m q →
      rows.foldl (fun acc r => if r.1 = q then r.2 else acc) acc
        = (rows.foldl (fun m r => write m r.1 r.2) m) q := by
  induction rows with
  | nil => intro acc m h; simpa using h
  | cons r rs ih =>
    intro acc m h
    simp only [List.foldl_cons]
    apply ih
    simp only [write]
    by_cases hr : r.1 = q
    · simp [hr]
    · simp [hr, h]

/-- LATEST-WINS / ZFOD per byte: last-match over the row log IS the flat memory. -/
theorem readLast_eq_flat (rows : List (α × Nat)) (q : α) :
    readLast rows q = flatOf rows q :=
  fold_agree rows q 0 (fun _ => 0) rfl

/-! ### stores -/

inductive Op (α : Type) where
  | word (a : α) (v : Nat)     -- SI / PSH / JSR / ENT: 4 bytes
  | byte (a : α) (b : Nat)     -- SC: 1 byte
  deriving Repr

def byteOf (v k : Nat) : Nat := (v / 256 ^ k) % 256

/-- rows the cell appends for one store (rows 1..3 exist only for a word store). -/
def Op.rows (off : Nat → α → α) : Op α → List (α × Nat)
  | .word a v => [(off 0 a, byteOf v 0), (off 1 a, byteOf v 1),
                  (off 2 a, byteOf v 2), (off 3 a, byteOf v 3)]
  | .byte a b => [(off 0 a, byteOf b 0)]

/-- the flat memory's store. -/
def Op.apply (off : Nat → α → α) (m : α → Nat) : Op α → (α → Nat)
  | .word a v => write (write (write (write m (off 0 a) (byteOf v 0)) (off 1 a) (byteOf v 1))
                    (off 2 a) (byteOf v 2)) (off 3 a) (byteOf v 3)
  | .byte a b => write m (off 0 a) (byteOf b 0)

def cellRows (off : Nat → α → α) (ops : List (Op α)) : List (α × Nat) :=
  ops.flatMap (Op.rows off)

def flatMem (off : Nat → α → α) (ops : List (Op α)) : α → Nat :=
  ops.foldl (Op.apply off) (fun _ => 0)

theorem rows_fold (off : Nat → α → α) (ops : List (Op α)) :
    ∀ m : α → Nat,
      (cellRows off ops).foldl (fun m r => write m r.1 r.2) m = ops.foldl (Op.apply off) m := by
  induction ops with
  | nil => intro m; rfl
  | cons o os ih =>
    intro m
    simp only [cellRows, List.flatMap_cons, List.foldl_append, List.foldl_cons] at *
    rw [ih]
    cases o <;> rfl

/-- word read: 4 byte reads composed by place value (little-endian). -/
def compose (off : Nat → α → α) (r : α → Nat) (q : α) : Nat :=
  r (off 0 q) + 256 * r (off 1 q) + 65536 * r (off 2 q) + 16777216 * r (off 3 q)

/-- THE REFINEMENT THEOREM (byte level): after any sequence of stores, the cell's
byte read at any address equals the flat memory. -/
theorem cell_byte_refines_flat (off : Nat → α → α) (ops : List (Op α)) (q : α) :
    readLast (cellRows off ops) q = flatMem off ops q := by
  rw [readLast_eq_flat]
  exact congrFun (rows_fold off ops (fun _ => 0)) q

/-- THE REFINEMENT THEOREM (word level): the 4-head composed read equals the
flat memory's little-endian word, at any (aligned or unaligned) address. -/
theorem cell_refines_flat (off : Nat → α → α) (ops : List (Op α)) (q : α) :
    compose off (readLast (cellRows off ops)) q = compose off (flatMem off ops) q := by
  simp only [compose, cell_byte_refines_flat]

/-! ### the local arithmetic the composition uses (integer level; the float
realisation is exhausted / Z3-checked in the Python artifacts) -/

theorem byteOf_lt (v k : Nat) : byteOf v k < 256 := Nat.mod_lt _ (by decide)

/-- decompose then compose is the identity on 32-bit words. -/
theorem compose_decompose (v : Nat) (h : v < 4294967296) :
    byteOf v 0 + 256 * byteOf v 1 + 65536 * byteOf v 2 + 16777216 * byteOf v 3 = v := by
  show (v / 1) % 256 + 256 * ((v / 256) % 256) + 65536 * ((v / 65536) % 256)
      + 16777216 * ((v / 16777216) % 256) = v
  omega

/-- store a word, read it back (addresses a..a+3 pairwise distinct). -/
theorem word_store_read (off : Nat → α → α) (ops : List (Op α)) (a : α) (v : Nat)
    (hv : v < 4294967296)
    (h01 : off 0 a ≠ off 1 a) (h02 : off 0 a ≠ off 2 a) (h03 : off 0 a ≠ off 3 a)
    (h12 : off 1 a ≠ off 2 a) (h13 : off 1 a ≠ off 3 a) (h23 : off 2 a ≠ off 3 a) :
    compose off (readLast (cellRows off (ops ++ [Op.word a v]))) a = v := by
  rw [cell_refines_flat]
  have e : flatMem off (ops ++ [Op.word a v]) = Op.apply off (flatMem off ops) (Op.word a v) := by
    simp [flatMem, List.foldl_append]
  rw [e]
  simp only [compose, Op.apply, write]
  simp [Ne.symm h01, Ne.symm h02, Ne.symm h03, Ne.symm h12, Ne.symm h13, Ne.symm h23]
  exact compose_decompose v hv

/-- a byte store inside a stored word replaces exactly that byte (offset k of 4),
shown for k = 1; the other offsets are the same statement up to renaming. -/
theorem byte_patch_read (off : Nat → α → α) (ops : List (Op α)) (a : α) (b : Nat) (q : α)
    (h0 : off 0 a ≠ off 0 q) (h2 : off 0 a ≠ off 2 q) (h3 : off 0 a ≠ off 3 q)
    (h1 : off 0 a = off 1 q) :
    compose off (readLast (cellRows off (ops ++ [Op.byte a b]))) q
      = flatMem off ops (off 0 q) + 256 * byteOf b 0
        + 65536 * flatMem off ops (off 2 q) + 16777216 * flatMem off ops (off 3 q) := by
  rw [cell_refines_flat]
  have e : flatMem off (ops ++ [Op.byte a b]) = Op.apply off (flatMem off ops) (Op.byte a b) := by
    simp [flatMem, List.foldl_append]
  rw [e]
  rw [h1] at h0 h2 h3
  simp [compose, Op.apply, write, h0, h2, h3, h1]

end ByteMem

#print axioms ByteMem.cell_refines_flat
#print axioms ByteMem.cell_byte_refines_flat
#print axioms ByteMem.compose_decompose
#print axioms ByteMem.word_store_read
#print axioms ByteMem.byte_patch_read
