# The compiler/decompiler/interpreter tool class — survey

The c4-on-transformer toolchain now closes the loop.  Around the compiler
(`src/compiler32.py`, C -> weights-VM bytecode) and the VMs (fp64-whole
`Fp64WholeFullISAVM`, fp32-limb `Fp32LimbFullISAVM`, fits-0.5B
`c4_min/_token_pipeline_whole_isa.py`) sits a family of tools, of which the
program decompiler and the checker are built here:

| tool | what it does | status |
|---|---|---|
| **compiler** | C source -> c4 bytecode (the program-as-data input stream) | pre-existing, byte-exact vs gcc -m32 on 12 coreutils |
| **disassembler** | annotated unit listing of a program / weight census | mostly exists: `examples/c4_census.py` (D/R/U/N metrics), `--dump-fp64` realized-weight dump; per-instruction listing is trivial over `(op, imm)` pairs |
| **decompiler (program)** | bytecode -> readable C source | **BUILT** — `c4_decompiler.py`; round-trip gate `roundtrip.py` 14/14 PASS (echo/cat/seq byte-IDENTICAL; selfhost: decompiled compiler compiles itself, 29,046-byte identical listing) |
| **decompiler (weights)** | model weights -> construction source (DSL) | **BUILT** — `weight_decompiler.py`; symbols-ON: DSL fed through the real builders regenerates byte-identically; symbols-free variant quantifies role ambiguity (83.7%) |
| **checker** | does THIS model execute THIS program byte-exactly? first divergent step | **BUILT** — `checker.py` `check(model, program) -> verdict + divergence step`; demo: good model 639/639 steps exact, one-weight-corrupted model localized at step 48 |
| equivalence checker | program -> program: same behavior? | the round-trip gate IS one (original vs decompiled-recompiled: stdout + regs); generalizes to any bytecode pair via `_trace_ref.first_divergence` (step-level AX/SP/BP path comparison, robust to address-layout shifts) |
| linter (weight-level) | static analysis of weights without running | partially exists as the census + `verify_claims_static`-style attribution; the symbols-free clustering in `weight_decompiler.py` is the lean version |
| optimizer (weight-level) | rewrite the weight set preserving behavior | the lean-methods campaign (§591/§593/§653 rebuilds, bit-explosion vs LUT) is exactly this class; an automated pass over the DSL is future work |
| program -> program transforms | superinstructions, step-folding, render folds | deployed elsewhere in the repo (DRAWPATCH fold, render-superinstructions); a decompiler-side transform now round-trips through C |
| interpreter | the VMs themselves + `ref_trace_compiler_abi` (the semantic oracle every tool above checks against) | pre-existing |

## What the loop closing enables

1. **Model -> source**: a program recovered from a live execution (code-CAM +
   fetch-decode stream + data segment) can be READ, audited and modified as C —
   the inverse of "the prompt is the program".
2. **Regression safety for weight edits**: any weight-set change can now be
   gated by `check()` on a corpus of programs with step-level localization,
   and by the round-trip gate at the source level.
3. **Source-level differencing of models**: decompile the same program from two
   models; behavioral diffs become source diffs.
4. **The quine adjacency**: the decompiled self-hosting compiler still
   compiles — the toolchain can bootstrap: model -> C -> compiler -> bytecode
   -> model input.

## The one tool NOT built here (future)

A full equivalence checker at the SYMBOLIC level (prove two bytecode programs
equivalent on all inputs, not just test vectors) — would pair the decompiler's
expression DAG with an SMT bitvector encoding; the current gate is
input-batched behavioral identity.
