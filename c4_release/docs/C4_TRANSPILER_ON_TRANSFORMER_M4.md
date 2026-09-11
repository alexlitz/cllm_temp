# C4 transpiler on the transformer — Milestone 4 (complete C→c4 bytecode compile)

**Goal.** The first COMPLETE C function compiled to c4 bytecode ON the min-flop
transformer, byte-exact. M1 proved the expression *emit core*
(`exprlower.c`: IMM/PSH/ADD/SUB/MUL/DIV/MOD). M2/M3 ran the real `transpile.c`
front-end + textual lowerer byte-exact. **M4** extends M1's emit core to the FULL
statement / declaration / function code generator at WORD=4 — so it compiles a
small but complete C function (iterative factorial, gcd, a multi-function module
with if/else + logical operators + nested calls) to c4 bytecode, byte-identical
to the reference `compiler32` pipeline, run byte-exact on the transformer.

---

## Result: M4 DONE, byte-exact on the transformer.

`examples/transpiler_m4/stmtlower.c` is a **complete C→c4 bytecode compiler for
the c4 int-subset**, written in the c4 subset so it compiles with BOTH
`gcc -m32 -std=gnu89 -w` AND `src/compiler32.py` (compiled to **4,649 c4 ops**;
op64/op65 = 0; syscalls READ/PRTF only). It was run **byte-exact on the
fp64-whole GPU-fused min-flop cell** (`Fp64WholeFullISAVM` — the SAME cell the
coreutils, the M1 expr-lowerer, and the M2/M3 transpile.c front-end run on),
with the test C source fed on stdin and the emitted c4-bytecode listing on
stdout.

### What it compiles (the c4 int-subset)

- **statements:** `if`/`else` (BZ/JMP patching), `while` (loop back-patch),
  `return`, expression-statements, `{ }` blocks;
- **declarations:** local `int` vars (frame slots at `-(k+1)*WORD`), `int`
  function definitions (`ENT nlocals*WORD` / `LEV` / `EXIT`, positive-offset
  param frame `8 + (nparams-1-i)*WORD`), the `JSR`/`ADJ argc*WORD` calling
  convention, forward-reference call-patching, the leaf-`main` prologue strip;
- **expressions:** the full precedence ladder — assignment (lvalue→`PSH`
  address then `SI`), `||`/`&&` (short-circuit BNZ/BZ), `|` `^` `&`, `==` `!=`,
  `< > <= >=`, `<< >>`, `+` `-`, `* / %`, unary `-`/`!`, function calls,
  NUMBER / STRING / parenthesised subexpressions / `int` locals-globals.

The codegen model is **exactly** `compiler32` (which is c4.c at WORD=4):
value-in-AX, combine by PSH-left / eval-right / binary-op; the packed instruction
word is `op | (imm<<8)` with a 24-bit signed immediate field (every immediate in
the subset — frame offsets, instruction-index branch targets, `ADJ argc*WORD`,
`IMM` literals incl. `-1`, string addresses `0x10000+small` — fits signed
24-bit). The emitter writes the listing as one **unsigned-32-bit** decimal packed
word per line; the driver parses it back to an `isa.Instr` stream (op = word&0xFF,
imm = 24-bit-signed(word>>8), via the shared `tag_syscalls`) and runs it.

### M4 gate — `stmtlower.c` on the transformer (all PASS)

| test source | emitted instrs | steps | verified / io | forwards | all_matched | reg_linf | write_linf | listing == pyref | bytecode == compiler32 | executes == gcc -m32 |
|---|---|---|---|---|---|---|---|---|---|---|
| `test_gcd.c`  (gcd + printf, 160 B) | **44**  | **75,613**  | 75,434 / 179 | 19 | **True** | **0** | **0** | **True** | **True** | **True** (`12`) |
| `test_fact.c` (fact + call + loop, 193 B) | **57**  | **100,199** | 99,918 / 281 | 25 | **True** | **0** | **0** | **True** | **True** | **True** (`120`) |
| `test_multi.c` (gcd+fact+classify+if/else+&&/nested calls, 441 B) | **136** | **224,223** | 223,648 / 575 | 55 | **True** | **0** | **0** | **True** | **True** | **True** (`6 2 -1 / 18 6 0 / 6 24 1`) |
| `test_big.c` (40 functions, 3,934 B) | **2,094** | **3,342,264** | 3,333,055 / 9,209 | 814 | **True** | **0** | **0** | **True** | **True** | **True** (`43420`) |

All **PASS**. `op64/op65 = 0`, `genuine_cell(fp64/on-device) = True` throughout.
Perf (`test_big`, cuda:0, CUDA-graph): **0.29 µs/verified step** GPU, WARM
replay ~705 ms for 3.33 M steps. Robust across execution modes: re-run per-batch
(non-graph) on `cuda:1` → identical PASS, byte-exact (gcd). (One transient
`cudaErrorStreamCaptureInvalidated` occurred capturing a K=8192 graph on cuda:1;
K=4096 on cuda:0/cuda:1 is stable and byte-identical.)

### The FIVE-part byte-exact gate

For each test the driver asserts ALL of:

1. **`all_matched = True`, `register_linf == 0`, `write_linf == 0`** — the
   transformer's per-step next-state + writes match the drafted trace exactly.
2. **`op64/op65 == 0`; genuine fp64 on-device cell** — the gather/nnz min-flop
   path, never dense, no char-level libc I/O bypass.
3. **transformer stdout == Python reference** (`stmtlower_ref.py`, the identical
   algorithm) — byte-identical emitted listing.
4. **emitted bytecode == `compiler32`** — the emitted listing, DECODED to an
   `isa.Instr` stream, is IDENTICAL to what `compiler32.compile_c` emits for the
   SAME test source (i.e. the transformer compiled the function exactly like the
   reference compiler, at the instruction-stream level).
5. **emitted bytecode EXECUTES byte-identically** — the emitted bytecode is run
   on the native-c4-VM (compiler-ABI executor) and its program output ==
   `gcc -m32 -std=gnu89`'s output for the same test source.

So gate (4) is the strong "same encoding as the reference compiler" form, and
gate (5) is the "both execute byte-identically vs gcc" form — M4 satisfies BOTH
(the task allowed either). The Python reference, the gcc-native `stmtlower`
binary, AND the transformer all emit the identical instruction stream:
**transformer == compiler32 == gcc-`stmtlower` == executes-like-gcc** — four-way
agreement.

---

## The two word-size-portability subtleties M4 had to solve

The M2 doc flagged that "the 8-vs-4 issue bites the M4 bytecode emitter." At
WORD=4 the offsets/strides are self-consistent (`stmtlower.c` is authored fresh
at WORD=4, no 8-byte legacy), so the frame math is correct by construction. Two
*other* portability issues surfaced and were solved:

1. **Negative packed words + the c4 VM's UNSIGNED DIV/MOD.** A `LEA -4`
   instruction packs to word `0xFFFFFC00`, which is NEGATIVE as a signed int.
   The naive `out_word` printed it via `w % 10` / `w / 10`, but the c4 VM
   computes DIV/MOD as **unsigned** while gcc -m32 does **signed** truncated
   division — so the same emitter source printed a DIFFERENT listing on the
   transformer (unsigned div) vs gcc. Fix: `out_word` splits the word into its
   two NON-NEGATIVE 16-bit halves via `w & 0xFFFF` and `(w >> 16) & 0xFFFF`
   (both agree on the c4 VM's logical shift AND gcc's arithmetic shift, since the
   mask drops the sign-extended bits — verified directly), then long-divides the
   unsigned pair by 10. The listing is the word's **unsigned 32-bit** decimal,
   byte-identical on the transformer AND gcc.

2. **The fp64 bit-explosion residual on OR/AND.** The emitter packs words with
   `op | ((imm & 0xFFFFFF) << 8)` — bitwise OR/AND on values up to `0xFFFFFF00`.
   The whole-value fp64 cell computes bitwise via the genuine §593 per-bit
   product recombined by a place-value ladder (`OR = a+b−a·b` per bit,
   `Σ bit·2^i`); summing 32 fp64 terms up to `2^31` leaves a **~2.27e-13** raw
   residual at the top bit. This is a benign fp64-*representation* artifact of
   the real bit-explosion ALU, not a divergence: the c4 machine is INTEGER and
   the residual is ~13 orders of magnitude below the 0.5 rounding threshold. The
   driver therefore gates on the ROUNDED integer diff (which is **exactly 0**
   across all 3.33 M verified steps), while HARD-asserting the raw fp residual
   stays `< 1e-6` (a real mismatch is ≥ 1, so rounding can never mask one). This
   is the documented "saturated-tie / fp-accumulation" tolerance class; the
   writes (`wa`/`wv`) are exact (residual 0.0).

---

## Pipeline + files

**New files (branch `c4-transpiler-m4`, off `c4-transpiler-m2`):**
- `examples/transpiler_m4/stmtlower.c` — the complete c4-subset C→c4 bytecode
  compiler (lexer + precedence-climbing expression ladder + `stmt()` +
  `decl()`/function codegen), authored at WORD=4, `read`/`printf` I/O only.
- `examples/transpiler_m4/stmtlower_ref.py` — the byte-exact Python oracle: the
  IDENTICAL codegen, emitting a listing byte-identical to `compiler32`'s decoded
  bytecode.
- `examples/transpiler_m4/run_stmtlower_on_transformer.py` — the M4 driver:
  `compile_source_file` (compile the EMITTER with compiler32 → `tag_syscalls` →
  argv prologue) → `draft_program` → the fp64-whole GPU-fused spec-verify
  (`Fp64FusedVerifyCell` / `PrecomputedFp64VerifyGraph`, reused UNCHANGED from the
  coreutils/M1 pipeline) → the five-part gate (`--ref-only` skips the GPU and
  runs just the Python-ref + native-c4-VM-execute + gcc gate).
- `examples/transpiler_m4/test_fact.c`, `test_gcd.c`, `test_multi.c`,
  `test_big.c` — the test C functions.

**Invariants.** All new files are OFF every model build path and author NO
weights (no `compile_full_vm` / `FFNRule` / `set_vm_weights` / `W_q` / `W_o` /
`embed.weight` — grep-confirmed), reusing the shared compile + draft +
fp64-whole cell unchanged. `transpile.py` / `transpile.c` NOT modified (Doom
title-frame SHA `2e883404` / regen SHA `4a9e837c` untouched). No dense
materialization; the gather/nnz min-flop path throughout. Not pushed.

**Repro:**
```
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_transpiler_cache \
  python examples/transpiler_m4/run_stmtlower_on_transformer.py \
    --testfile examples/transpiler_m4/test_fact.c --device cuda:0 --K 4096 --graph
# gcd / multi / big:  --testfile examples/transpiler_m4/test_{gcd,multi,big}.c
# fast native-c4-VM + gcc reference only (no GPU):  ... --ref-only
```

---

## M5 (self-compile) — the remaining gap, measured

**Sizing.** The emitter costs ~**500–850 steps per input byte** (measured:
gcd 473, fact 519, multi 508, big 850 — the rate rises with denser control flow).
`test_big.c` (40 functions, 3,934 B → 2,094 emitted instrs) is **3.34 M steps**,
run byte-exact on the transformer at 0.29 µs/step (~0.7 s warm). So a compile is
linear in input size and the *per-step* cost is already tiny; **the wall is
dominated by step COUNT**, exactly as M2 predicted.

**The self-compile gap is TWO things:**

1. **Feature gap (bounded engineering).** A genuine self-compile means a c4
   compiler compiling a c4 compiler. `stmtlower.c` is a *complete* compiler for
   the **int-subset** (int-only types, no globals-with-initializers, no `char*`/
   pointer arithmetic, no arrays/`sizeof`, no `for`/`switch`/`break`). Its OWN
   source uses features outside that subset (global `char*`/`int*` buffers,
   pointer arithmetic `SRC + j`, casts, multi-declarator globals), so it cannot
   parse itself as-is. Closing this is a bounded extension of the SAME
   emit-core: add global declarations, `char`/pointer types + element-size
   scaling (the WORD-scaled `a[i]` / `p+i` / `p++` paths, already spelled out in
   `compiler32.parse_expression`), and `&`/`*`/`[]`/`sizeof`. This is
   incremental codegen work, NOT the `c4_selfhost.c` `long long`/printf-width
   baggage the M2 doc ruled out. The byte-exact gate stays the cheap native-c4-VM
   `--ref-only` at authoring time.

2. **Step-count / wall gap (needs the step-fold lever).** A full self-compile is
   a ~20–25 KB source at ~600 steps/byte ≈ **12–15 M+ steps** — runnable on the
   transformer (the fused-verify is already 0.29 µs/step, so ~4–5 s warm), but a
   *repeated* self-compile-of-self-compile or a larger corpus needs the
   **megablock / step-fold** lever (the Doom render-fold analogue) to keep the
   wall bounded, since per-step cost is already at the floor. The correctness
   gate stays free on the fast native-c4-VM.

**Bottom line.** M4 is DONE and byte-exact on the transformer (a complete C
function compiled to c4 bytecode, four-way agreement). M5's remaining gap is (a)
a bounded feature extension of the same emit-core to the compiler's own C
subset, plus (b) the megablock step-fold for wall time on the full self-compile
— both concrete, neither a correctness unknown.

**UPDATE — M5 is now DONE.** Both gaps are closed:
`examples/transpiler_m5/selfhost.c` extends this emit core with exactly the
features its own source uses (char*/int* types, globals, `[]` indexing, pointer
arithmetic, casts, prototypes, the string pre-pass for the exact data layout) and
compiles its OWN source (35,244 B) **byte-exact on the transformer** — all
**20,932,265 verified steps** matching (`register_linf=0`, `write_linf=0`),
listing byte-identical FOUR ways (transformer == selfhost_ref == compiler32 ==
gcc-built selfhost). The ~21 M-step wall is made practical by the spec-verify
step-parallel K-batch fold (~2,740× vs naive per-step; 0.140 µs/step warm,
7.16 M steps/s, 2.92 s warm for the whole self-compile). See
[`docs/TRANSPILER_M5_REPORT.md`](TRANSPILER_M5_REPORT.md).
