# C4 transpiler on the transformer — Milestone 2 (+ M3)

**Goal.** Advance the self-hosting C→c4 transpiler on the min-flop transformer.
**M1** proved a genuine C→c4 *expression bytecode emitter* (`exprlower.c`) runs
byte-exact on the fp64-whole min-flop cell. **M2** runs the *real* `transpile.c`
FRONT-END (the recursive-descent C90 tokenizer + parser + coverage report,
`--parse-check`) byte-exact on the same transformer. This doc also reports **M3**
(the transpiler's textual `--lower` pipeline) running byte-exact, and the honest
remaining gap to **M4/M5** (a complete C→c4 *bytecode* compile / self-compile).

---

## Result: M2 DONE, byte-exact. M3 DONE, byte-exact.

The committed `examples/transpiler_m2/transpile32.c` — the void→int variant of the
real `transpile.c` front-end (`c4_doom/id_port/transpile_c/transpile.c`, 4104
lines) — was compiled to **38,631 c4 ops** by `compiler32` (op64/op65 = 0;
syscalls OPEN/READ/CLOS/PRTF only) and run **byte-exact on the fp64-whole
GPU-fused min-flop cell** (`Fp64WholeFullISAVM` — the SAME cell the coreutils and
the M1 expr-lowerer run on), for BOTH `--parse-check` (M2) and `--lower` (M3),
over C modules staged in the nibble `StubFilesystem`.

### M2 gate — `--parse-check` on the transformer

| module | steps | verified / io | forwards (K=4096) | all_matched | reg_linf | write_linf | xf == native-c4-VM | genuine (fp64/dev) | op64/65 |
|---|---|---|---|---|---|---|---|---|---|
| `mod_add.c` (42 B) | **217,150** | 217,107 / 43 | 54 | **True** | **0** | **0** | **True** | **True** | 0/0 |
| `mod_ctrl.c` (373 B) | **1,136,617** | 1,136,574 / 43 | 278 | **True** | **0** | **0** | **True** | **True** | 0/0 |

Both are **PASS**. Perf (mod_add, cuda:0, CUDA-graph): ~1.46 µs/verified step GPU,
verify wall (incl. one-time graph capture) ~318 ms, WARM replay ~52 ms. The result
is robust across execution modes: re-run per-batch (non-graph) on `cuda:1` →
identical PASS, byte-exact.

The transformer's `--parse-check` coverage report for `mod_add.c`
(`int add(int a,int b){return a+b;}`) — byte-identical to the reference:

```
parse-check:
  tokens         16
  ast-nodes      10
  parse-errors   0
  typedef-names  146
  funcdefs       1
  ...
  binops         1
```

For `mod_ctrl.c` (a gcd/classify/sum_to module) the transformer reports
`tokens 121, ast-nodes 92, funcdefs 3, if-stmts 1, loops 2, calls 2, binops 8,
assigns 7, parse-errors 0` — byte-identical to the reference. This is genuine
tokenizer + recursive-descent-parser work across the whole grammar (expression
ladder, statements, function defs, calls), not a trivial fixture.

### M3 gate — `--lower` (textual lowering pipeline) on the transformer

`transpile.c`'s `--lower` mode runs the full **textual** lowering pipeline:
strip comments, drop preprocessor lines, and the M2 control-flow lowerings
(`for`→`while`, `do-while`, `switch`, `goto`, local-array), emitting in-subset C
text. On `mod_lower.c` (a `for`-loop + block-comment + `#define` module):

| module | steps | all_matched | reg_linf/write_linf | xf == native-c4-VM | genuine | op64/65 |
|---|---|---|---|---|---|---|
| `mod_lower.c` (287 B) | **1,407,285** | **True** | **0 / 0** | **True** | **True** | 0/0 |

**PASS.** The transformer emitted the correctly-lowered C text (the `for` became a
`while`, the `/* ... */` comment was stripped), byte-identical to the reference.
Note `--lower` is a **text→text** transform — it is NOT a c4-bytecode emitter
(that is the M4 gap, below).

### Byte-exact oracle — THREE-WAY agreement

For every gate the transformer's stdout is compared to the **native-c4-VM
reference** (the pure-python compiler-ABI executor `draft_program_files`, which
runs the SAME compiled bytecode on the c4 semantics — this is the fast,
~free correctness oracle). Independently, the SAME `transpile32.c` compiled with
`gcc -m32 -std=gnu89 -w` and run natively produces the **identical** parse-check
report. So: **transformer == native-c4-VM (pure-python) == gcc -m32 native
binary** — three-way byte-identical.

The transformer verify is a genuine `Fp64WholeFullISAVM` fp64-whole-value min-flop
cell (asserted `cell_all_fp64` + `cell_on_device`); the draft→verify split is the
standard soundness harness used across the coreutils suite (fp64-whole is
authoritative; any per-step reg/write L-inf > 0 aborts). This is the gather/nnz
path, never dense.

---

## The void→int variant (`transpile32.c`) + the 8-vs-4 word-size audit

**The variant.** `examples/transpiler_m2/transpile32.c` is a committed copy of
`c4_doom/id_port/transpile_c/transpile.c` (SHA-256
`d8c0ef7f…8b5c299`) with the ONLY change being the 12 `void`-returning PROCEDURE
definitions rewritten to `int` (c4/`compiler32` is int-only and rejects a `void`
return type). Those 12 functions never `return` a value and their callers ignore
the result, so the rewrite is semantics-preserving. Crucially, the rewrite targets
**only** the 12 line-start `^void <name>(` function definitions — the other 20
`void` tokens live inside STRING LITERALS (the `KW` keyword table, the parser's
`p_is_kw("void")` probes, the `( void )`→`()` param-list rule) and are left
UNTOUCHED; a blind `s/void/int/` would corrupt the transpiler's own keyword logic.
The upstream `c4_doom` `transpile.c` / `transpile.py` are **not modified** (Doom
title-frame SHA `2e883404` / regen SHA `4a9e837c` untouched — those are governed by
`transpile.py`, which this work never touches).

(M1 measured 38,379 ops on a ~4072-line transpile.c; the current upstream is 4104
lines / 38,631 ops after the intervening `transpile.py #958` varargs commit —
same front-end, slightly larger.)

**8-vs-4 word-size audit (the M1 caveat, resolved for `--parse-check`/`--lower`).**
The concern was that `transpile.c` was authored for native c4 where `int` is an
8-byte word. Audit result: **the parser + textual passes are word-size-agnostic.**
Every dynamic array is `malloc(n * sizeof(int))` — `compiler32` lowers
`sizeof(int)` to `WORD = 4`, and array access `arr[i]` is scaled by the compiler
by `WORD`, so allocation stride and indexing are self-consistent at 4-byte. There
is **no bare literal `8`** used as a word size, **no `>>3`/`<<3`**, and **no
pointer-difference / `sizeof`-address arithmetic** anywhere in the tokenizer,
parser, or emit passes (grep-verified). The compile and run happen under the SAME
32-bit model, so internal pointer arithmetic is coherent, and the coverage report
counts the same tokens/nodes a native 8-byte run would — confirmed by the gcc
`-m32` (4-byte) native binary producing the byte-identical report. **The 8-vs-4
issue does not affect `--parse-check` or `--lower`.** (It DOES bite the M4
bytecode emitter — see below — because that path emits `sizeof(int)` as literal
IMM operands and does pool pointer arithmetic that assumes the word size.)

---

## Pipeline + files

**New files (branch `c4-transpiler-m2`, off `c4-transpiler-on-transformer`):**
- `examples/transpiler_m2/transpile32.c` — the committed void→int transpile.c
  front-end variant (the ONLY diff vs upstream is the 12 procedure defs).
- `examples/transpiler_m2/run_transpile_parsecheck_on_transformer.py` — the M2/M3
  driver: `compile_transpiler` (compile → tag_syscalls → argv prologue) →
  `draft_program_files` (compiler-ABI executor with the input module staged in
  `StubFilesystem`; a thin fork of the shared `draft_program` whose ONLY change is
  `FileRunner(fs=StubFilesystem(files))`) → the fp64-whole GPU-fused spec-verify
  (`Fp64FusedVerifyCell` / `PrecomputedFp64VerifyGraph`, reused unchanged) →
  byte-exact gate. `--mode=--parse-check` (default) or `--mode=--lower`;
  `--ref-only` runs just the fast native-c4-VM oracle.
- `examples/transpiler_m2/mod_add.c`, `mod_ctrl.c`, `mod_lower.c` — the staged
  test C modules.
- `docs/C4_TRANSPILER_ON_TRANSFORMER_M2.md` — this doc.

**Invariants.** All new files are OFF every model build path and author NO weights
(no `compile_full_vm` / `FFNRule` / `set_vm_weights` / `W_q` / `W_o` /
`embed.weight` — grep-confirmed), reusing the shared compile + draft + fp64-whole
cell unchanged. Doom SHAs untouched (transpile32.c is a committed copy-with-rewrite;
upstream transpile.py/transpile.c not modified). No dense materialization. Not
pushed.

**Repro:**
```
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_transpiler_cache \
  python examples/transpiler_m2/run_transpile_parsecheck_on_transformer.py \
    --module examples/transpiler_m2/mod_add.c --device cuda:0 --K 4096 --graph
# M3 textual lowering:
  ... --module examples/transpiler_m2/mod_lower.c --mode=--lower --device cuda:0 --K 4096 --graph
# fast native-c4-VM reference only (no GPU):
  ... --module examples/transpiler_m2/mod_ctrl.c --ref-only
```

---

## Milestones reached + the honest remaining gap

- **M1 (done).** Expression → c4 *bytecode* emitter (`exprlower.c`, IMM/PSH/binops)
  byte-exact on the transformer. This is the `expr()` bytecode-emit core.
- **M2 (done, this work).** `transpile.c --parse-check` — the full C90
  tokenizer + recursive-descent parser + coverage report — byte-exact on the
  transformer, 217 K–1.14 M steps, three-way agreement (transformer == native-c4-VM
  == gcc -m32).
- **M3 (done, this work).** `transpile.c --lower` — the full **textual** lowering
  pipeline (comment/preproc strip + `for`/`do-while`/`switch`/`goto`/local-array
  control-flow lowering, emit in-subset C text) — byte-exact on the transformer,
  1.41 M steps. NOTE: `--lower` is text→text, NOT a bytecode emitter.

### The remaining gap to M4 (complete C→c4 *bytecode* compile) and M5 (self-host)

`transpile.c` is a **front-end + textual lowerer**: it tokenizes, parses, and
rewrites C *text* — it does **not** emit c4 bytecode. The C→c4 *bytecode* emitter
is `compiler32` (Python) and the classic native `./c4` — in the c4 subset, that
emitter is `c4_doom/id_port/transpile_c/c4_selfhost.c` (Robert Swierczek's c4.c
with a 512 KB pool: `next()`/`expr()`/`stmt()`/`main()` that emit opcodes into an
`e[]` array, then either disassemble with `-s` or run them). M1's `exprlower.c` is
a 200-line c4-subset slice of exactly this `expr()` emit core, already proven on
the transformer.

**Concrete M4 gap (measured here).** `c4_selfhost.c` does NOT compile under
`compiler32` as-is (`SyntaxError` at line 52) — it uses features outside the c4
subset: `#include`, `#define int long long`, enum lists, and varargs `printf` with
`%.*s` / `%8.4s` width/precision the c4 `printf` subset does not support. And it
carries **real 8-byte word-size assumptions** (unlike the size-agnostic parser):
it emits `sizeof(int)` (= 8) as literal `IMM` operands into the *generated* code
(`*++e = IMM; *++e = sizeof(int); *++e = MUL;` for pointer scaling) and does `int*`
pool pointer arithmetic that strides by the word size. So M4 requires a genuine
8→4 reconciliation of the bytecode emitter plus a `printf`-subset adaptation —
**not** the mechanical void→int rewrite that sufficed for the front-end. This is
the true remaining engineering, and it is the honest "not a mechanical adaptation"
boundary.

**M4 path (recommended).** Extend M1's `exprlower.c` emit core to `stmt()`+`decl()`
(ENT/LEV/LEA/BZ/BNZ/JSR frame code) — a c4-subset bytecode emitter authored fresh
at WORD=4 (no 8-byte legacy), byte-exact vs `compiler32`'s own bytecode for the
same tiny function. That is a bounded extension of already-proven code, avoiding
the `c4_selfhost.c` `long long`/printf-width baggage. Then M4-full = wire the
`transpile.c` parser's AST/token stream to that WORD=4 emitter.

**M5 (self-compile) sizing.** The whole 38.6 K-op transpiler over a real module is
217 K – 1.4 M+ steps for a *tiny* input; a self-compile (transpiler compiling
itself) is 38.6 K ops × hundreds-of-K-to-millions of steps. The correctness gate
stays cheap on the fast native-c4-VM (`--ref-only`, ~0.9–4.8 s here); the
*transformer* proof of a self-compile needs the megablock / step-fold levers (the
Doom render-fold analogue) to stay in reasonable wall time — the fused-verify is
already ~0.44 µs/step, so the wall is dominated by step COUNT, not per-step cost.
