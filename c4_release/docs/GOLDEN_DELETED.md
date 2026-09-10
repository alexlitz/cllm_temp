# GOLDEN DELETED — surgical removal of the corrector-heavy production c4-VM

**Branch:** `golden-deleted` (off `hf-release-consolidated` @ `dc59f9d6`).
**Date:** 2026-09-10. **Authorized destructive deletion** — the
`174ece66` / `e50521f3` / `1c04c3fd` byte-identity gate is intentionally
**RETIRED**.

## Why this is safe

The min-flop byte-exact-**by-construction** VM (`c4_min/` + `examples/`)
was verified to reproduce the golden's own 1096-program corpus byte-exact
with **ZERO correctors**. The golden's ~625K hand-authored corrector rules
(the declarative `unified_compiler/` lowering + the `lN_ops.py` families)
are therefore unnecessary: the min-flop / fp32-limb runtime replaces it.
Correctness is now guaranteed by construction (fp32-limb / nibble
arithmetic with an `L-inf == 0` tripwire vs a reference oracle and the
fp64 whole-value runtime), not by a corrector-rule byte-identity gate.

## Fully recoverable

The golden is committed. It stays:
- in **git history** on this branch (parent commit `dc59f9d6`), and
- on the **`hf-release-consolidated`** branch (all **301** tracked
  `neural_vm/` files, the runners, and `tools/_isa_golden_hash.py` are
  present there — verified with `git cat-file -e`).

Recover any golden file with e.g.
`git checkout hf-release-consolidated -- c4_release/neural_vm/vm_step.py`.

No history was rewritten; **no `git gc` / prune** was run.

## What was DELETED (golden-specific) — 974 files, ~387K LOC

| Area | Files | ~LOC | What |
|------|------:|-----:|------|
| `neural_vm/` (all but 6 shared) | 295 | ~207,600 | The declarative compiler `unified_compiler/` (`compile_full_vm_dynamic`, `full_vm_compiler_dynamic.py`, `layer_compiler.py`, `ops/lN_ops.py` corrector rules), the golden runner (`run_vm.py` / `AutoregressiveVM` in `vm_step.py`), base layers, allocators, KV-cache/eviction, MoE, batch/ultra runners, weight loaders, `verification/*` (except `symbolic_program.py`), dead legacy `setup_helpers_l*.py` |
| `src/` (all but 5 shared) | 17 | ~7,300 | Golden runners: `transformer_vm.py`, `prompt_baking.py`, `speculator.py`, `io_support.py`, `huggingface.py`, `soft_vm.py`, `full_neural_vm.py`, `moe_vm.py`, `pruned_transformer_vm.py`, `attention_memory_vm.py`, `bytecode_prompt.py`, `kv_merge_memory.py`, `baked_c4.py`, `fast_vm.{c,so}`, `archive/*` |
| `tools/` | 363 | ~63,600 | Golden byte-identity gate `_isa_golden_hash.py` + all golden probe/sweep/audit/lint tools that import a deleted `neural_vm`/`src` golden module |
| `tests/` | 280 | ~105,000 | `test_1096_*`, the declarative-bake tests, golden smoke tests, pure-neural teacher-forced tests, and per-op golden fixtures (`conftest.py`, `vm_runners.py`, `_per_op_audit.py`) — everything that targets the golden model |
| `docs/` | 19 | ~3,800 | Golden design docs (declarative/corrector/DSL migration, phase plans, dim/band registries, golden probe/lint guides) |

Loose scratch/probe scripts (`_agent_*.py`, `archive/`, `debug_archive/`,
`poc/`, `test_archive/`) that reference the golden were **left in place** —
they are throwaway analysis, not part of "the golden," and are recoverable.

## What was PRESERVED (shared infra — the min-flop / compiler32 need these)

The transitive import closure of the min-flop / compiler work was traced;
the shared surface is small and self-contained.

**`neural_vm/` (6 files kept):**
- `constants.py` — `INSTR_WIDTH`, `PC_OFFSET`, `STACK_INIT`, `idx_to_pc`,
  `pc_to_idx`; imported by `src/compiler32.py` + `src/compiler.py` +
  `symbolic_program.py`. Self-contained.
- `embedding.py` — the `Opcode` / `E` enums (`c4_min/isa.py` mirrors the
  numeric values). Self-contained.
- `verification/symbolic_program.py` — `SymbolicDeclarativeProgramRunner`,
  the reference ISA oracle `c4_min` verifies against. Imports **only**
  `..constants`.
- `verification/__init__.py` — docstring only, no runtime imports.
- `nibble_bytecode_executor.py` — reference unsigned-32-bit div/mod
  semantics (mirrored by `c4_min/nibble_muldivmod.py`). Its golden imports
  (`vm_step`, `nibble_embedding`, `weight_loader`) are now **guarded** so
  the module still imports; instantiating `NibbleBytecodeExecutor` raises a
  clear error pointing at recovery.
- `__init__.py` — **rewritten** to export only `E` / `Opcode` (previously
  eagerly imported the now-deleted golden runner/layers).

**`src/` (5 kept):** `compiler.py`, `compiler32.py` (the C→c4 compilers),
`tokenizer.py`, `stdlib/memory.c4`, and `__init__.py` (its golden imports
were already `try/except ImportError: pass`-guarded, so `import src` still
works and correctly exposes only `compile_c` / `Compiler` / `C4Tokenizer`).

**Untouched, kept whole:** `c4_min/`, `examples/` (`clever_*`, the
min-flop / fp32-limb runtimes), the min-flop tests (`tests/test_32bit_exact.py`,
`tests/test_suite_edge_ops.py`, `tests/test_suite_1000.py`, the
`tests/test_pure_neural_*` battery), and the min-flop / clever / blog /
census docs in `docs/`.

## Verification after deletion (the new correctness standard)

With the `174ece66` gate retired, correctness is the min-flop
byte-exact-by-construction path. All three brief-mandated steps pass:

1. **Imports resolve** — `import c4_min.isa`, `c4_min.oracle`,
   `c4_min.nibble_muldivmod`, `c4_min.run_oracle`,
   `examples.clever_minflop_fp32_runtime`, `examples.clever_fp32_fullops`,
   `examples.clever_vm_runtime`, `src.compiler`, `src.compiler32`,
   `import src`, `import neural_vm` — all OK, no `ImportError`.
2. **compiler32 compiles C** — a recursive-fib C program compiles to c4
   bytecode via both `src.compiler32.compile_c` and `src.compiler.compile_c`
   (71 words each).
3. **Min-flop runs BYTE-EXACT** —
   `examples.clever_minflop_fp32_runtime.verify_fullisa_limb()` →
   `byte_exact=True`, `register_linf=0`, `memory_linf=0` over 21 opcodes
   (ADD/ADJ/AND/BZ/DIV/ENT/EQ/HALT/IMM/JSR/LEA/LEV/LI/MOD/MUL/OR/PSH/SHL/
   SHR/SI/XOR); the syscall/coreutil program is byte-exact vs BOTH the fp64
   whole-value runtime AND the reference oracle (`overall_ok=True`, no fp64
   tripwire hits); and the `c4_min` oracle self-test passes (harness detects
   both a correct and a deliberately buggy model).

`tests/test_32bit_exact.py` has one **pre-existing** failure
(`test_pc_wide_snap_lane_past_2_16`, a `c4_min/nibble_vm._snap_lane` clip
assertion) that is **independent of this deletion** — both that test and
`nibble_vm.py` are byte-for-byte unchanged from the base branch (151 passed,
1 pre-existing fail, 229 skipped).
