# C4 transpiler on the transformer — Milestone 5 (the SELF-COMPILE)

**Goal (task #969).** Get the complete C→c4 compiler to compile ITS OWN SOURCE on
the min-flop transformer, byte-exact. M4 landed a complete C→c4 bytecode compiler
for the int-subset (`examples/transpiler_m4/stmtlower.c`), four-way byte-exact
(transformer == Python == compiler32 == gcc). M5 = the self-compile: the compiler
compiling its own source through the transformer VM.

---

## Result: M5 DONE — the full self-compile runs BYTE-EXACT on the transformer.

`examples/transpiler_m5/selfhost.c` is M4's emit core EXTENDED with exactly the C
features its own source uses, so it is now **self-hosting**. Its own source
(made self-contained) was fed back in as the program to compile and run
**byte-exact on the fp64-whole GPU-fused min-flop cell** (`Fp64WholeFullISAVM` —
the SAME cell the coreutils, the M1 expr-lowerer, and the M4 compiler run on),
with **all 20,932,265 verified steps matching the drafted trace exactly** and the
emitted listing byte-identical FOUR ways:

> **transformer == selfhost_ref.py == src/compiler32.py == gcc-built selfhost.**

### The self-compile GATE (all PASS, FULL run — not a slice)

| metric | value |
|---|---|
| compile source | selfhost.c's OWN source, self-contained (35,244 B) |
| emitter ops (compiler32-compiled selfhost.c) | 6,199 |
| total drafted steps | **20,961,313** (verified non-IO **20,932,265** + io 29,048) |
| transformer verify | `all_matched=True`, **`register_linf=0`, `write_linf=0`** over ALL 20,932,265 steps |
| emitted listing == python_ref | **True** |
| emitted bytecode == compiler32 (decoded stream, 6,049 instrs) | **True** |
| self-compiled compiler EXECUTES == gcc-built selfhost | **True** (177-byte gcd-probe listing, identical) |
| genuine cell (fp64 / on-device) | **True** |
| op64/op65 (libc-I/O bypass) | **0 / 0** |
| raw fp residual | 2.27e-13 (benign bit-explosion artifact; rounded integer diff EXACTLY 0) |

Perf (cuda:0, RTX A5000, CUDA-graph, K=8192): **0.140 µs/verified step warm =
7.16 M steps/s**, warm wall **2.92 s** for the whole 20.9 M-step self-compile
(2,556 forwards); CPU draft 51 s. The `raw_fp_residual` is the documented M4
tolerance class (the §593 bit-explosion place-value recombine on the OR/AND word
packing sums 32 fp64 terms up to 2^31, leaving ~2.27e-13; the c4 machine is
INTEGER and the rounded diff is EXACTLY 0 — a real divergence would be ≥ 1).

Repro:
```
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=/media/data/connectome/c4cache \
C4_FUSED_MEGABLOCK=1 \
  python examples/transpiler_m5/run_selfhost_on_transformer.py \
    --self --device cuda:0 --K 8192 --graph
# fast CPU byte-exact authoring gate (no GPU):
PYTHONHASHSEED=0 python examples/transpiler_m5/verify_self_bytexact.py
```

---

## (a) Emit-core extensions needed + landed (each byte-exact vs gcc/compiler32)

M4's compiler was complete for the **int-subset** (int-only types). Its own
source uses features outside that subset. Each was added to BOTH the C emit core
(`selfhost.c`) and the Python oracle (`selfhost_ref.py`), lowered EXACTLY like
`src/compiler32.py` (== c4.c at WORD=4), and gated byte-exact:

1. **`char` / `int` base type + pointer stars** (`char*`, `int*`, `int**`, …).
   A symbol (`SYMTYPE[]`) and every expression (`EXPR_TYPE`) now carry a c4 type
   code (CHAR=0, INT=1, +2 per `*`). `LI` for int/ptr rvalues, `LC` for a `char`
   rvalue.
2. **Global declarations** — `int X;` / `char *X;` / `int *X;` (+ comma
   declarators): each reserves a WORD-sized DATA slot (class Glo, typed); a
   global reference emits `IMM addr; LI/LC`.
3. **Function prototypes** — `int f();` / `char *malloc();`: an empty-param decl
   closed by `;` registers a Fun symbol with no body/code.
4. **Array indexing `p[k]`** — `PSH base; eval index; scale by sizeof(*p)` (1 for
   `char*`, WORD otherwise); `ADD`; `LI/LC`. Assignment to `p[k]` rewrites the
   trailing `LI/LC` to `PSH` and emits `SI/SC`.
5. **Pointer arithmetic `p + i` / `p - i`** — the int operand scaled by
   sizeof(*p); the compiler32 ptr-ptr / ptr-int / int-int SUB cases.
6. **Casts `(char*)e` / `(int)e`** — parse the parenthesised type, set
   `EXPR_TYPE` (no code — a c4 reinterpret).
7. **Type-aware assignment** — `=` picks `SC` (char lvalue) vs `SI` from the
   lvalue type.
8. **String pre-pass** (`prescan_strings`) — compiler32 lexes the WHOLE source
   first, so every string-literal byte is in `data` BEFORE any global reserves
   its slot; the string region occupies the low data offsets and globals come
   after. The emit core lexes on-demand, so a pre-pass collects all string bytes
   up front and records each string's start offset in source order; the on-demand
   lexer then replays those offsets (skipping the source, not re-appending). This
   reproduces compiler32's EXACT data layout (string region 96 B, then the global
   slots) — without it the global/string addresses diverge.
9. **Most-recent-wins symbol lookup** — `sym_find` scans from the newest entry
   backward so a local/param name re-declared in a later function shadows the
   earlier one, matching compiler32's dict-overwrite (selfhost reuses `i`, `c`,
   `n`, … across ~40 functions). The forward-ref / prototype placeholder Fun
   symbol is UPDATED in place at definition (not duplicated) so a captured
   call-patch reads the final address.

Every extension is byte-exact: `verify_self_bytexact.py` confirms
`selfhost_ref == compiler32 == gcc` on the self-input AND regression-clean on the
M4 int-subset suite (test_gcd/fact/multi/big — all still byte-identical, now
compiled by the larger 6,199-op emit core).

## (b) Does selfhost.c self-compile byte-exact on the transformer?

**Yes — the FULL self-compile, not a slice.** All 20,932,265 verified steps of
the self-compile were verified byte-exact on the transformer, and the emitted
listing (6,049 instructions, 456 data bytes) is byte-identical to
`selfhost_ref.py`, to `src/compiler32.py`, and (executed) to gcc-built selfhost.
A self-contained self-compile input is used (`make_self_input.py`: the
`char *malloc();` prototype is swapped for an in-subset inline bump-allocator
`int malloc(int size){…}`) so no stdlib append is needed and all four oracles
compile the IDENTICAL program.

The driver also supports `--max-verify-steps N` (verify the first N steps on the
transformer — the largest verifiable slice) with gates 3–5 still checked against
the full emitted listing; a 200 K-step slice PASSes byte-exact, and the full run
PASSes.

## (c) Step count + step-fold speedup — measured

- **Full self-compile step count: 20,961,313 total (20,932,265 verified non-IO
  + 29,048 IO)** at ~595 steps/input-byte — confirming the M4 doc's ~12–15 M+
  projection (larger here because the emit core grew from 4,649 → 6,199 ops).
- **Step-fold lever (the load-bearing one for this fused-verify pipeline) =
  the SPEC-VERIFY step-parallel batch fold** (draft once on CPU, verify all
  non-IO steps in parallel K-batches, CUDA-graphed). Measured on a common
  20,000-step slice, cuda:0:

  | verify mode | µs / step (warm) | steps / s | 20.9 M-step wall |
  |---|---|---|---|
  | K = 1 (naive per-step) | **526.2** | 1,900 | **~3.06 hours** |
  | K = 8192 (batch fold, CUDA-graph) | **0.192** | 5.2 M | **~4 s** |

  → a **~2,740× step-fold speedup**; the full run warms at **0.140 µs/step
  (7.16 M steps/s), 2.92 s** for all 20.9 M steps. **Honest note:** the
  `C4_FUSED_MEGABLOCK` transformer-model dead-FFN kernel flag is a **no-op for
  this pipeline** (measured 0.143 µs/step OFF vs 0.140 ON — within noise) because
  the `Fp64FusedVerifyCell` is already ONE fused whole-value fp64 spec-verify
  kernel, not the multi-block model forward that flag accelerates. The fold that
  actually makes 21 M steps practical is the step-parallel K-batch above.

## (d) Files + invariants

New files (all OFF every model build path, author NO weights — grep-confirmed:
no `compile_full_vm` / `FFNRule` / `set_vm_weights` / `W_q` / `W_o` /
`embed.weight` / `register_residual_band`), reusing the shared compile + draft +
fp64-whole cell UNCHANGED:

- `examples/transpiler_m5/selfhost.c` — the self-hosting c4-subset C→c4 bytecode
  compiler (M4 emit core + the 9 extensions above), authored at WORD=4,
  `read`/`printf` I/O only (op64/op65 = 0).
- `examples/transpiler_m5/selfhost_ref.py` — the byte-exact Python oracle (the
  IDENTICAL codegen, emitting a listing byte-identical to compiler32).
- `examples/transpiler_m5/make_self_input.py` — builds the self-contained
  self-compile input (inline malloc).
- `examples/transpiler_m5/verify_self_bytexact.py` — the cheap CPU authoring
  gate (four-way byte-exact on the self-input + the M4 regression suite).
- `examples/transpiler_m5/run_selfhost_on_transformer.py` — the M5 driver
  (compile the emitter with compiler32 → draft → fp64-whole GPU-fused spec-verify
  → the five-part byte-exact gate; `--self` compiles selfhost's own source,
  `--max-verify-steps N` runs the largest verifiable slice, `--testfile` runs an
  arbitrary program with M4 semantics).

The golden model, its build path, and the Doom SHAs are untouched (M5 is pure
example/tooling; no `neural_vm/` change).
