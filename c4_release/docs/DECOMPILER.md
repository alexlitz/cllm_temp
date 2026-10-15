# DECOMPILER — from the model back to C source (closing the loop)

Branch `task-decomp`.  Everything lives in `analysis/decompiler/`:

* `c4_decompiler.py` — the PROGRAM decompiler (c4 bytecode -> readable C)
* `roundtrip.py` — bytecode EXTRACTION from a live model + the round-trip gate
* `_trace_ref.py` — per-step reference tracer / divergence localizer
* `bisect_selfhost.py` — hybrid-source bisection (analysis tool used to debug
  the decompiler on selfhost; kept for future regressions)
* `weight_decompiler.py` — the WEIGHT decompiler (weights -> construction DSL)
* `checker.py` — `check(model, program) -> verdict + first divergent step`
* `SURVEY.md` — the compiler/decompiler/interpreter tool-class survey
* `fixtures/cat.c` — the stdin-path test program

## (1) Program decompiler + extraction

**Extraction (running model -> c4 program).**  For a live coreutil run on the
fp64 whole-value min-flop VM (`Fp64WholeFullISAVM`, the same driver path as
`examples/coreutils_on_minflop_cpu.py`):

* the **code-CAM** (`vm.code`) holds the program as DATA (the universal
  interpreter: the program IS the input stream) — the (op, imm) pairs are read
  back from the fetched tensors, the same place the VM's fetch-decode reads
  every step;
* the **fetch-decode stream** (a `vm.step` wrapper) records every (pc, op,
  imm) the model actually decodes — the honest "prompt" view + coverage
  (echo: 549 steps, 81.4% of blocks executed);
* the **data segment + argv** are read back byte-by-byte from the VM's CAM
  memory (`DATA_BASE..ARGV_BASE`, argv C-strings + pointer array).

**Decompiler design** (deterministic, linear in program size — no search):

1. **SIMULATE** — every basic block runs through an abstract STACK MACHINE that
   mirrors the c4 datapath exactly (PSH pushes a copy of AX; a binop pops its
   lhs; SI/SC pops the store address; JSR+ADJ pops argc args).  Stack slots
   hold C expression TEXTS, so the simulation is simultaneously the expression
   reconstruction.  Assignments flush as statements when the abstract stack is
   empty and a new statement starts (IMM/LEA/JSR/syscall).
2. **FOLD** — expression-level branches (`&&`, `||`, `?:`) are folded
   (innermost span first, iterative passes) into single expressions installed
   as the ENTRY AX of the join block; flat `a && b && c` chains share one
   convergence point (handled by the effective-join rule); statement-level
   folds that merely discard the value are UNDONE in favor of `if`.
3. **STRUCTURE** — back-edges are `while` loops (incl. loop heads whose exit
   test lives at a folded `&&`/`||` join); statement-level BZ are if/if-else
   (else detected by the forward JMP); LEV/EXIT is return.

**Types are erased to int/char with explicit casts on every deref**
(`*(int*)(e)` / `*(char*)(e)`), so the emitted C recompiles through
`compiler32.compile_c` with identical semantics WITHOUT type inference.  Lvalue
recovery uses the compiler's ASSIGN idiom (the lhs load LI/LC is replaced by
PSH): `&v`-kind -> var assign, global-address -> global assign, value ->
deref assign.  Globals are detected by SIMULATION (LI word-reads and SI store
addresses of data-range constants), never by a raw `IMM addr` pre-scan — that
pre-scan confuses constant VALUES with addresses (`DATA_BASE = 65536`).

## Round-trip results (behavioral gate = identical stdout + final AX/SP/BP on
the same argv/stdin, run on the pure-python reference VM; `--vm` re-runs on the
real fp64-whole VM)

```
PYTHONHASHSEED=0 python analysis/decompiler/roundtrip.py --all [--no-extract]
```

| program | behavioral | byte-identical | ops orig->recomp |
|---|---|---|---|
| echo | PASS | **YES (100%)** | 168->168 |
| cat (stdin path) | PASS | **YES (100%)** | 38->38 |
| seq (DIV/MOD-heavy) | PASS | **YES (100%)** | 351->351 |
| wc / rev / head / tail / tr / cut / tee / od / base64 / sort | PASS | no (22–87% positional match; a few extra ops from `&&`-at-statement-level cosmetics) | +3..+15 |
| **selfhost** (the self-hosting compiler, 6199 ops) | PASS — the DECOMPILED compiler compiles the self-input to the IDENTICAL 29,046-byte listing | no (90.1%; diffs are string/global ADDRESS immediates shifted by the recompiled data layout — behaviorally neutral) | 6199->6199 |

Live-extraction path (`--prog echo` without `--no-extract`): extract from the
running VM -> decompile -> recompile -> **byte-identical** bytecode, and the
recompiled bytecode run on the fp64-whole VM produces the same stdout.

## Known limitations (the honest gap list)

* Only the c4 subset exists on either side: no `for`/`do`/`switch`/
  `break`/`continue` (they lower to while/if before we ever see the bytecode).
* `&&`/`||` at statement level (value discarded) can come back as `if (a) { b; }`
  — behaviorally identical, different bytes.
* Names are synthesized (`v1..`, `p0..`, `fN` by entry pc, `gN` by address).
* Data-segment ABSOLUTE addresses change on recompile (string/global layout);
  programs doing pointer arithmetic ACROSS distinct globals would not
  round-trip behaviorally (none in the corpus does).
* Constant/string-address COLLISION: an integer constant equal to a string's
  address (selfhost: `malloc(65536)` vs the `"int"` literal at 0x10000) is
  ambiguous at a call-argument site.  The decompiler prefers the string
  literal at pointer-context sites and the number at arithmetic sites; a
  program using the SAME value both ways at call sites cannot be
  disambiguated statically (selfhost's malloc case happens to stay large
  enough that behavior is preserved).
* A global that is only ever WRITTEN (never LI-read) is invisible and its
  store is emitted as a raw deref of the original address — correct only while
  that address stays inside the recompiled data segment.

## (2) Weight decompiler

`PYTHONHASHSEED=0 python analysis/decompiler/weight_decompiler.py [--dsl]`

* **symbols-ON** (debugging symbols = the builders' own provenance): every
  nonzero of the fp64-whole ALU weight set (AddSubCell/MulCell/DivModCell/
  BitExplodeBitwiseCell/ShiftCell/CmpCell — 43 nonzero positions) is emitted
  as a DSL listing annotated with its construction (§591 direct-add up-weight,
  §593 product-gate node, §574 zero detector, ...).  **Ground-truth check:
  feeding the DSL through the ACTUAL builders regenerates the weights
  BYTE-IDENTICALLY.**
* **symbols-free**: exact-value clustering recovers the value families
  (D = 12 distinct values; the SiLU SCALE 1e6 with multiplicity 7, ±SCALE,
  1/SCALE, 256×2, 2^32, the §574 k-normalisation triple...) but 83.7% of
  positions carry a value shared across >1 construction — the ROLE (add vs
  mul vs zero-detect) is not recoverable without symbols; the shared SCALE is
  exactly why.

## (3) The checker

`PYTHONHASHSEED=0 python analysis/decompiler/checker.py`

`check(model, program)` runs the model VM and the semantic reference
step-by-step and reports byte-exactness + the FIRST divergent step (pc, op,
ref-AX vs model-AX).  Demo on `seq 1 5` (DIV/MOD-heavy):

* good model: byte-exact, 639/639 steps, no divergence;
* corrupted model (ONE weight perturbed: the §591 direct-add up-weight
  SCALE -> SCALE·1.01, wired into the VM's ADD candidate): diverges at
  **step 48** (pc=209, LI reading a pointer an earlier ADD had computed:
  ref AX=0x1800c vs model AX=0x183e3) — the checker localizes it.

## Commits

* `ad91a39a` — program decompiler + extraction + round-trip gate (14/14 PASS)
* (this commit) — weight decompiler, checker, survey, docs
