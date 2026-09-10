# C4 transpiler on the transformer — Milestone 1

**Goal.** Self-host the C→c4 transpiler *on the min-flop transformer*. This is
**Milestone 1**: prove the smallest meaningful transpiler piece runs on the
min-flop transformer byte-exact, then report the honest gap to the full
transpiler.

**Result (M1): DONE, byte-exact.** A genuine C→c4 *expression lowerer* —
`examples/transpiler_m1/exprlower.c`, the precedence-climbing `expr()` code
generator at the heart of a c4 compiler — was compiled to c4 bytecode and run
**byte-exact on the fp64-whole min-flop transformer** (`Fp64WholeFullISAVM`, the
same cell the coreutils run on), producing the correct lowered c4 opcode listing
for a small arithmetic expression.

---

## 1. Which component ran, on what input, byte-exact

**Component.** `examples/transpiler_m1/exprlower.c` — a genuine expression →
c4-bytecode lowerer written in the c4 subset (compiles with **both**
`gcc -m32 -std=c90 -w` and `src/compiler32.py`). It does real C→c4 lowering
work: a hand-written tokenizer + a recursive-descent precedence parser
(`expr`/`term`/`fact`) that emits the c4 stack-machine opcode listing that
evaluates the expression, exactly as c4's own `expr()` codegen does
(value-in-AX; combine by `PSH` left, evaluate right into AX, emit the binary
op which pops left and combines with AX). Emitted opcodes:
`IMM / PSH / ADD / SUB / MUL / DIV / MOD`, terminated by `EXIT`.

Grammar (c4-faithful precedence):

```
expr := term ( ('+'|'-') term )*
term := fact ( ('*'|'/'|'%') fact )*
fact := NUMBER | '(' expr ')' | '-' fact
```

**I/O surface.** Only the syscalls the min-flop VM genuinely fetches / decodes /
dispatches: input via `read(0,..)` (READ, op 31), output via `printf("%c", …)`
(PRTF, op 33). **Zero op64/op65** (no `putchar`/`getchar`) — the same discipline
as the coreutils. `int` is one 32-bit word (WORD=4), all locals at the top of
each function, scratch via `malloc` (no local arrays).

**Pipeline (reused UNCHANGED from the coreutils path).**
`.c` → `compiler32.compile_c(src, link_stdlib=True)` → c4 bytecode →
`tag_syscalls` + argv prologue + branch relocation → `draft_program` drafts the
whole trace → the **fp64-whole GPU-fused spec-verify cell** verifies each step
on one fused CUDA-graph forward (fp64-whole is authoritative). Driver:
`examples/transpiler_m1/run_exprlower_on_transformer.py`.

**Input.** `--expr "1 + 2 * 3"` (plus `2*(3+4)-5`, `-7 + 10 % 3`, `100 / 4 / 5`
as additional passing cases; covers `+ - * / %`, parentheses, unary minus).

**Byte-exact gate (canonical case `1 + 2 * 3`, device `cuda:0`, K=2048,
CUDA-graph):**

| gate | value |
|---|---|
| verdict | **PASS** |
| `all_matched` | **True** |
| `register_linf` | **0** |
| `write_linf` | **0** |
| transformer stdout == Python reference (`exprlower_ref.py`) | **True** |
| transformer stdout == native-c4-VM trace of the same bytecode | **True** |
| genuine_cell (fp64 dtype / on-device) | **True** |
| op64 / op65 count | **0 / 0** |
| n_ops (c4 program) | 1054 (1058 with argv prologue) |
| total steps | 7367 (verified 7318 / io 49) |
| fused forwards | 4 (K=2048) |
| gpu µs / verified step | ~33 µs |
| verify wall (incl. one-time CUDA-graph capture) | ~241 ms |
| WARM replay wall (whole run) | ~3.5 ms |

The transformer's emitted lowering for `1 + 2 * 3`:

```
IMM 1
PSH
IMM 2
PSH
IMM 3
MUL
ADD
EXIT
```

— precedence-correct (`2*3` computed and pushed under `1`, then added).

**Genuineness.** This is the same `Fp64WholeFullISAVM` fp64-whole-value min-flop
cell the coreutils run on (§653 log-sink div, §593 direct mul, batched
bit-explosion bitwise, signed CMP, one-hot commit) — **not the fp32-limb draft
and not a scalar shortcut**. The gate asserts `cell_all_fp64` and `cell_on_device`,
and every verified step's next-state + write matches the drafted trace at
L-inf 0. The draft→verify split is the standard soundness harness used across
the coreutils suite: the fp64-whole cell is authoritative; a mismatch aborts.

**Three-way byte-exact agreement (CPU cross-check, all expressions above):**
`gcc -m32` binary == `exprlower_ref.py` (Python reference) ==
`compiler32`-bytecode-on-native-c4-VM == transformer output.

This proves the transformer runs a real piece of the C→c4 compiler byte-exact.

---

## 2. Does the existing `transpile.c` front-end self-host on the transformer?

**Finding: very nearly as-is — one trivial mechanical adaptation, then it
compiles under `compiler32` and runs correctly on the c4 semantics.**

The existing `transpile.c` (Doom → c4-subset transpiler front-end,
`c4_doom/.../transpile_c/transpile.c`, ~4072 lines, 172 KB) is a genuine c4
program: hand-written tokenizer + preprocessor passes + recursive-descent
parser + coverage report. Measured here:

- **As-is** it does NOT compile under `compiler32`: the *only* blocker is 12
  `void`-returning functions (`void p_adv()`, `void p_error()`, …). The c4 subset
  / `compiler32` is int-only and rejects `void` (`SyntaxError` at the first
  `void` def). `//` comments and `char** ` globals are already accepted.
- **After a purely mechanical `\bvoid\b → int` rewrite** (12 functions), the
  **entire `transpile.c` front-end compiles** under `compiler32`:
  **38,379 c4 ops**, op64/op65 = 0.
- Running that compiled bytecode on the **native-c4 semantics** (pure-python
  reference, same compiler-ABI + OPEN/READ/CLOS staged-file bridge the coreutils
  use) with a tiny input module `int add(int a,int b){return a+b;}` and
  `--parse-check`: it runs in **216,203 steps** and produces a **correct parse
  report** — `tokens 16, ast-nodes 10, funcdefs 1, binops 1, parse-errors 0`.
  Genuine tokenize + parse work, zero parse errors.

So `transpile.c` **self-hosts on the c4 semantics** with a one-line rewrite
(`void→int`). It has *not yet* been run on the transformer here (that is M2 — see
below), but there is no structural obstacle: it uses only the READ/OPEN/CLOS/PRTF
syscalls the transformer already dispatches, no op64/op65, and its 216 K-step
`--parse-check` trace is only ~20× the coreutils step counts, well within the
K-batched fused-verify path.

Two caveats for a faithful transformer run of `transpile.c`:
1. **Word-size.** `transpile.c` was written for the native c4 where `int` is an
   8-byte word; its pointer arrays `malloc(n*sizeof(int))` assume 8-byte stride.
   `compiler32` lays them on a 4-byte grid. The `--parse-check` above ran
   *self-consistently at 4-byte* (compile + run under the same 32-bit model), so
   internal pointer arithmetic is coherent; the only place 8-vs-4 could bite is
   any hard-coded `8`/`sizeof` assumption in the emitted-text passes (the parser
   is size-agnostic). This wants an audit before claiming the *lowering* output
   is byte-identical to the Python `transpile.py`.
2. **Input staging.** `transpile.c` reads its input file from `argv[1]` via
   `open`/`read`; the transformer run must stage that file in the nibble
   `StubFilesystem` (the coreutils infra already supports this).

---

## 3. The honest gap to a FULL c4 transpiler on the transformer

M1 lowered a single **integer arithmetic expression grammar** (5 binops, parens,
unary minus). A full C→c4 transpiler is much larger. The gap, honestly sized:

**(a) The `transpile.c` front-end (parser)** — ~4072 lines, **38,379 c4 ops**
after `void→int`. Self-hosts on c4 semantics (shown above). It is a *front-end
only*: it tokenizes + preprocesses (strip comments, inline `#define`s, drop
`#if 0`, collapse multiword types, hoist locals, reorder functions, lower fixed
point) + parses to an AST + reports coverage. It is **NOT wired to a general
lowerer** — it does not emit c4 bytecode for arbitrary C; it emits *transpiled
C text* for the specific Doom leaf modules and a parse/coverage report.

**(b) `transpile.py`** — ~6540 lines. The reference Python transpiler. It is
**regex-heavy** (dozens of `re.sub`/`re.match` textual-rewrite passes) and uses
the full Python libc surface (`re`, `str`, dict/list, f-strings). Those passes do
NOT map to the c4 subset directly: every regex pass must be re-expressed as a
span-preserving transform over the hand-written token stream (which `transpile.c`
already does for the passes it ports). So "run `transpile.py` on the transformer"
is not a thing — the c4-subset re-implementation (`transpile.c`) is the vehicle,
and it currently covers a subset of `transpile.py`'s passes.

**(c) `compiler32` itself** — ~1294 lines of Python. The actual C→c4 *bytecode*
lowerer (expr/stmt/decl codegen, the thing M1's `exprlower.c` is a 200-line
c4-subset slice of). A full self-hosting transpiler-on-the-transformer means a
c4-subset re-implementation of the compiler's `expr()`+`stmt()`+`decl()`
codegen (the real c4 is exactly this: ~500 lines of C that compiles C to c4
bytecode). M1 is the `expr()` core of that.

### Realistic milestone plan

- **M1 (done).** Expression → c4-bytecode lowerer (5 binops, parens, unary
  minus) byte-exact on the fp64-whole transformer. ~1054 c4 ops, ~7 K steps.

- **M2 — `transpile.c` `--parse-check` on the transformer.** Take the
  `void→int`-adapted `transpile.c` (already compiles → 38,379 ops, already runs
  correct on c4 semantics) and run its `--parse-check` on the fp64-whole
  GPU-fused cell over a tiny staged input module, byte-exact vs the native-c4
  trace. Adds: file staging in `StubFilesystem`, ~216 K-step verify (feasible,
  ~seconds at K-batched fused-verify). *Deliverable: the transpiler's real
  tokenizer+parser runs on the transformer.* Also: land the `void→int`
  adaptation as a committed `transpile_c/transpile32.c` and audit the 8-vs-4
  word-size assumptions.

- **M3 — statement/declaration lowering (`stmt()`+`decl()`).** Extend M1's
  `exprlower.c` from a bare expression to a full function body: local decls,
  `if`/`while`/`return`, assignments — emitting the ENT/LEV/LEA/BZ/BNZ/JSR frame
  code. This is the c4 `stmt()` codegen. Byte-exact vs `compiler32`'s own
  bytecode for the same function. ~few-thousand c4 ops, tens of K steps.

- **M4 — `transpile.c` `--lower` (the general lowerer) on the transformer.**
  Wire `transpile.c`'s parser to a bytecode emitter (the missing "general
  lowerer" the front-end note calls out) and run the full parse→lower→emit on a
  small module on the transformer, byte-exact vs `compiler32`. This is the first
  *complete* C→c4 compile on the transformer.

- **M5 — full-module / self-compile.** Run the whole adapted transpiler on a
  real (small) coreutil source, byte-exact end-to-end, and ultimately on
  *itself* (the quine-style capstone). Sizing: 38 K-op program × hundreds-of-K
  to millions of steps per module — needs the megablock / step-fold levers
  (like the Doom render-fold) to stay in reasonable wall time, but the
  correctness gate (native-c4-VM) is cheap and the transformer proof can be a
  TINY input.

**Honest sizing note.** The correctness gate for M2–M5 is best run on the fast
native-c4 VM (pure-python, ~free) for the *whole* transpiler, with a TINY input
proved byte-exact on the transformer — running a 38 K-op / 200 K+-step program
fully on the transformer for every case is slow (one fused forward per K steps).
M1 was small enough (~7 K steps) to run *entirely* on the transformer; the larger
milestones will use the split (fast-VM correctness + tiny-input transformer proof).

---

## 4. Files, branch, invariants

**New files (branch `c4-transpiler-on-transformer`, off `fp64-gpu-suite`):**
- `examples/transpiler_m1/exprlower.c` — the c4-subset expression lowerer.
- `examples/transpiler_m1/exprlower_ref.py` — the Python byte-exact oracle
  (identical algorithm).
- `examples/transpiler_m1/run_exprlower_on_transformer.py` — the M1 driver
  (compile → draft → fp64-whole GPU-fused spec-verify → byte-exact gate).
- `docs/C4_TRANSPILER_ON_TRANSFORMER_M1.md` — this doc.

**Invariants (unchanged).** All new files are **off every model build path** and
author **no weights** (grep-confirmed: no `compile_full_vm` / `FFNRule` /
`set_vm_weights` / `W_q` / `W_o` / `embed.weight`), reusing the shared
compile + draft + fp64-whole cell unchanged — so the golden hashes
`174ece66` / `e50521f3` / `1c04c3fd` are structurally untouched, exactly as for
the existing `coreutils_fp64_gpu_fused.py` example. `transpile.py` in `c4_doom`
was **not modified** (the `void→int` test was in-memory only), so the Doom SHAs
`4a9e837c` / `2e883404` are untouched. No dense materialization (the fp64-whole
cell is the gather/nnz path). Nothing pushed.

**Repro:**

```
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_transpiler_cache \
  python examples/transpiler_m1/run_exprlower_on_transformer.py \
    --expr "1 + 2 * 3" --device cuda:0 --K 2048 --graph --cpu-check
```
