# complete-all / mpstep: min-param composed-step theorem (llmvm-fp64, llmvm-fp32)

*[draft — AI-written, pending review]*

Branch `proof/complete-all-mpstep` (from `proof/complete-all` e825890a). Code:
`c4_release/analysis/proof_minparam_step/`. Packages under proof: fp64
`hf_release/c4-vm-minflop` (last package commit 92360fc2), fp32
`.claude/worktrees/pkg-fp32/hf_release/c4-vm-minflop-fp32` (sibling worktree, read only).
Background and the per-step method: `docs/PROOF_MINPARAM_COMPOSED_STEP.md`.

## The theorem (as now stated and checked)

Let alpha map a machine state to the reference state (registers mod 2^32, halted
flag, memory as the latest-active-write-wins function Z_{2^32} -> [0, 2^32) with
zero fill; the CAM's internal dict/sorted-list state is mapped to that function by
the CAM invariant below). For every program (opcodes 0..39 except 34..37, branch
immediates >= 0, code length n >= 1, printf/open/read/close argc <= 7):

* **fp32** (`Fp32LimbFullISAVM`): from every state with register halves in
  [0, 2^16) and memory values in [0, 2^32), the machine trace equals the
  reference trace (`abi.ref_trace_compiler_abi` loop body, AST-extracted) under
  alpha **for every number of steps**.
* **fp64** (`Fp64WholeFullISAVM`): from every state with AX, PC in [0, 2^32),
  memory values in [0, 2^32) and max(|SP|, |BP|) <= STACK_TOP = 2^22 (boot), the
  traces agree for the **first 524,285 steps** = floor((2^53 - 2^35 - 2^22) /
  (2^34 + 8)). 524,286 is not covered by the argument (`fp64_horizon_tight`), and
  the limit is real for adversarial programs: see row X4.

The induction is Lean 4 core (`lean/MinParamCompose.lean`: `sim_all`,
`sim_bounded`, `fp64_trace`; no sorry, axioms propext/Quot.sound only). Its
hypothesis (the per-step lemma) is discharged by the Z3 queue verdicts below;
`compose_check.py` compiles the Lean file, checks the Lean constants equal the
shipped ones (STACK_TOP, growth, bound), and requires every cited verdict PROVEN.

Trusted base (unchanged from the Nov-23 proof): CPython int/dict/list semantics,
`sorted`, `bisect_left`, `torch.searchsorted` (left), elementwise IEEE torch ops
on CPU, the AST extraction of the reference loop body.

## Rows

| Item | Claim / domain | Status |
|---|---|---|
| Composition (item 1) | theorem above; Lean induction + all lemma verdicts | PROVEN `ca-mpstep-compose` (20.9 s) |
| Per-step lemma fp64 | 36 opcodes x {in range, out of range} x {halted, not} x argc 0..7; every fp64 op exact; growth of max(\|SP\|,\|BP\|) <= 2^34+8 | PROVEN `ca-mpstep-step-fp64` (172/172 cases, 83,218 exactness obligations, 216 s) |
| Per-step lemma fp32 | same, every fp32 op exact, halves invariant preserved | PROVEN `ca-mpstep-step-fp32` (172/172 cases, 189,734 obligations, 1,262 s) |
| fp32 PRTF (item 4) | argc 0..7, all 3^(argc-1) string/no-string classes of the format args | PROVEN in `ca-mpstep-step-fp32`: argc 5 (81 paths) 24 s, argc 6 (243) 163 s, argc 7 (729 paths, 40,095 obligations) 846 s |
| Step-method selftest | 5 seeded defects rejected by the modified method | PROVEN `ca-mpstep-step-selftest` |
| Unit lemmas incl. U-BIT32 (item 3) | U-POW2, U-GATE, U-ALG, U-BRIDGE, U-MASK, U-SHIFT64, U-MUL64, U-BIT64, U-MUL32, U-DIV32, U-SHR32, U-BIT32 on their full domains | PROVEN `ca-mpstep-units` (60.9 s) |
| U-FETCH unbounded (item 2) | `CodeCAM.fetch` (fp64) and `Fp32LimbFullISAVM._fetch`: for every n >= 1, all table contents, all integer PC (\|PC\| <= 2^53; fp32 halves): in_range == [0 <= PC < n], op/imm == table[PC]; table constructors exact | PROVEN `ca-mpstep-camfetch-r3` |
| U-CAM unbounded (items 2, 5) | `SortedWholeCAMMemory` / `HalfLimbCAMMemory`: inductive invariant holds at construction and after every write/read; every read == latest active write to the key (fp64: key mod 2^32), else 0 — for every finite op sequence | PROVEN `ca-mpstep-camfetch-r3` (C64 164 s, C32 ~480 s) |
| MemoryCAMCell, any log length (item 5) | the cell read over a log of symbolic length S >= 1 returns the value of the last row with address == q (mod 2^32), else 0 | PROVEN `ca-mpstep-camfetch-r3` |
| O1 N=5 runs | `opt-camread-fp64-N5`, `opt-camread-fp32-N5` | PROVEN (ran Nov-23; no resubmission needed) |
| DIV64 | 8 divisor shards, union = [1, 2^32) | PROVEN `minparam-div64-s0..7` (package unchanged since 92360fc2) |
| X4 fp64 horizon (item 6) | `ADJ -1; JMP 0` from boot | REFUTED as expected (`minparam-x4-long`): first divergent step 4,194,305; machine SP 36,028,814,194,638,848 vs reference SP mod 2^32 = 4,290,772,988. A real limit of the unwrapped fp64 SP; not to fix |
| `minparam-units-bounded` (item 6) | old bounded U-FETCH/U-CAM | INCONCLUSIVE by design (bounded + battery); superseded by `ca-mpstep-camfetch` |
| camfetch r1, r2 | same script before the CELL query was given explicit quantifier instances | FAILED on Z3 *unknown* in CELL-fp32pkg only (heuristic-sensitive quantifier instantiation after the long C32 run in the same process; the identical query was unsat in 0.1 s standalone). Harness, not a counterexample; r3 adds the instances (each a consequence of the assumptions) |
| Mutation controls | 8 seeded defects rejected | QUEUED `ca-mpstep-camfetch-mut` (fetch and cell mutants rejected locally) |
| Empty program | n = 0 | out of domain: `CodeCAM.fetch` raises IndexError (indexing an empty tensor), it does not silently misbehave |

## What changed and why

**U-BIT32 (item 3).** The Nov-23 `minparam-units` printed REFUTED, but Z3 had
returned *unknown* on the 16-bit identity through `floor(a / 2^k)`; there was no
counterexample. The lemma is now decomposed per bit-serial round:
(P) U-PEEL — the shipped `_peel_bit(x, k)` equals bit k of x for all 2^16 x 32
(x, k) on real fp32 tensors; (Z) the shipped `forward` runs on symbolic 16+16 free
bits, each round's `_bit_op` output is proven == op(a_k, b_k) in {0, 1} and passed
on as a fresh 0/1 variable, so the recombination is checked as the linear
identity out == sum r_k 2^k with every fp32 add/mul exactness-checked. 2.5 s. A
mutant (XOR coefficients of OR) is rejected.

**fp32 PRTF (item 4).** `minparam-step-fp32-r3` REFUTED 'fp32/PRTF' x3 was a
harness failure, not a defect: the log shows `RuntimeError: Z3 unknown on
16777216 <= (65536*mh + ml) % 2^32` inside `abi.dispatch`'s `0 < a < 2**24`
string test (argc 5, 6, 7); proof_step reports any exception as a failed case.
Cause: every explored path re-ran the step and added fresh copies of the memory
halves to the shared solver (729 paths at argc 7), and pairs were checked
9^(argc-1) times. Fixes in `proof_step.py` / `symtorch.py` (all sound):
memoised fresh symbols for values that are functions of their key (memory
halves, `_split`, floors); an undecided fork condition (solver unknown) forks
instead of aborting; machine and reference paths are paired by their decision
vector when the machine path condition implies the reference one (otherwise the
old all-satisfiable-pairs scan), and coverage is still checked; the printf
`strings` payload (per-arg string read or "") is now compared too (it was
treated as equal). argc 4: 80 s -> 4.4 s; argc 5: Z3 unknown -> 16.8 s.

**U-FETCH / U-CAM (items 2, 5)** — `proof_cam_fetch.py`. The shipped methods run
on symbolic state: `torch`, `int`, `float`, `len`, `sorted`, `bisect` are replaced
by stand-ins (the trusted semantics above); dict and lists have symbolic size and
contents (Z3 arrays). Invariants:

* fp64 I64: every key in [0, 2^32) with value in [0, 2^32); dict truthiness ghost;
  if the index is not dirty, `_key` is strictly increasing, contains only keys of
  the dict, and every dict key occurs in it (position witness P).
* fp32 I32: `_srt_key` strictly increasing with keys in [0, 2^32), value halves
  in [0, 2^16), ghost membership D and positions P; if not dirty and the tensor
  mirror exists, the mirror equals the list.

Proven: the real constructor's state satisfies the invariant; `write` preserves
it and updates the abstract memory R exactly as the reference (`R[a mod 2^32 :=
v mod 2^32]` if active > 0.5, else unchanged); `read` preserves it, leaves R
unchanged and returns R(q mod 2^32). By induction this holds for every finite
write/read sequence (no length bound, every address order). LANE (AST): each
method has one `for b in range(B)` loop and touches state only as `self.X[b]` or
a local alias of it, so lanes are independent and the B = 1 proof covers every B.
This replaces the O1 "order type of <= 5 keys" argument with a machine-checked
one. MUT: first-write-wins, missing key-equality check, never-dirty index,
never-refreshed tensor mirror, off-by-one fetch bound, fetch ignoring PChi, and
first-max (oldest-write) cell selection must all be rejected.

**MemoryCAMCell.** `read` runs with `_addr_key` + matmul replaced by the
nibble-score lemma of `cam_read_equiv.py` (Z3 BV64: score == 8 iff a == q mod
2^32, else <= 7, for all int64) and flip/argmax (first maximal index)/gather/where
symbolic over a log of symbolic length S.

## Open

* U-BIT64 is still "exhaustive per lane + lane-independence argument" (not in
  this brief; the per-bit cell is exhausted, the lane independence of the
  elementwise (B, 32) ops is a stated argument).
* fp64 programs whose SP/BP stay in a bounded band are not limited by 524,285
  steps, but that needs a program-class invariant (not attempted).
* Opcodes 34..37 and ids >= 40, negative branch immediates, n = 0: out of domain
  (witnesses X1, X2, X6 in the Nov-23 doc; IndexError for n = 0).

## Proposed FEATURE_MATRIX "Proofs" text (min-param columns)

"Composed trace theorem: Lean 4 induction over Z3 per-step lemmas (shipped step ==
shipped reference body, every fp op exact) + unit lemmas + unbounded FETCH/CAM
invariants; fp32 unbounded steps, fp64 first 524,285 steps from boot (real
divergence at 4,194,305 for an adversarial SP-growing program)."
