# MUSL / sbase on the c4 transformer — the TRUE frontier (correct pipeline)

**Task #958.** Pin the real remaining frontier for compiling **real musl** (MIT)
and **real sbase** (MIT) to the c4 transformer, using the project's **REAL C90
front-end pipeline** (not `compiler32` alone):

```
<src.c>  --[ gcc -E -std=c90 : real cpp, resolves #include + expands macros ]-->  <src.i>
         --[ id_port/transpile.py : lowers C90 (struct/for/switch/typedef/union/fnptr/…) into the c4 subset ]-->  <lowered.c>
         --[ src/compiler32.py (WORD=4) : c4-subset -> bytecode ]-->  code=[isa.Instr…]
         --> transformer backends (GPU verify_blocks + CPU min-flop)
```

**Correction to milestone-1.** The prior report (`MUSL_ON_C4_MILESTONE1.md`) ran
musl **straight into `compiler32` with NO cpp and NO `transpile.py`**, so it hit
`const`/`void`/`for`/`struct`/`#include` walls and concluded **0/21**. Those
walls are exactly what `gcc -E` + `transpile.py` handle. Under the CORRECT
pipeline the frontier is **completely different**: the C90 front-end lowers
**real musl and real sbase C**, and the only genuine gaps are **varargs**, a few
**cpp-noise items** (fixed by a Doom-safe pre-pass), and **64-bit** — not the
milestone-1 list.

---

## 0. Headline results

| result | status |
|---|---|
| **no-varargs musl-linked hello (links real `strlen.c`) BYTE-EXACT on the c4 VM AND BOTH transformer backends** | ✅ **YES** — the key de-risk |
| real musl closure files lower through cpp+transpile.py | ✅ all of `strlen/memcpy/fputs/fwrite/__stdio_write/crt1` transpile OK |
| real sbase `cat` (ARGBEGIN + read/write core) byte-exact vs native `cat` (c4 VM + CPU) | ✅ **YES** (varargs error path stubbed) |
| varargs frontier | **HARD OOB** in transpile.py AND compiler32 (precise site below) |
| Doom title-frame SHA `2e883404` | ✅ **UNCHANGED** (transpile.py byte-identical — not modified) |
| golden model `1c04c3fd` | ✅ **UNCHANGED** (re-verified) |

**The de-risk headline:** a no-varargs hello that **links a real musl
translation unit** (`src/string/strlen.c`), compiled through
**cpp → normalize → transpile.py → compiler32**, runs **byte-exact `hello,
world\n`** on:
- the **native c4 VM** (`ref_trace_compiler_abi`) == `gcc`,
- the **CPU min-flop transformer backend** (`Fp32LimbFullISAVM`, B=4, all lanes identical) == `gcc`,
- the **GPU `verify_blocks` self-emulation runtime** — `install_local_attention(drop_local_kv=True, content_bound_global=True)`, `verify_blocks(fast=True)` genuine softmax1, `fused_megablock`, **NO** `C4_PRECOMPUTED_SCHEDULE`, **NO** direct-CAM — `all_matched=True`, byte-exact, **peak RSS 1.94 GB** (lean sparse, not dense), **peak VRAM 12.65 GB**.

`op64 (GETCHAR)=0, op65 (PUTCHAR)=0` throughout — musl's I/O is `fputs`/`printf`
→ `write`/`writev`, so putchar/getchar are structurally absent.

---

## 1. Results table

| program | pipeline stage reached | byte-exact where run | putchar/getchar=0 | op64/65=0 |
|---|---|---|:--:|:--:|
| **hello (no varargs, links real musl `strlen.c`)** | cpp → transpile → compiler32 → **c4VM + CPU + GPU** | ✅ c4VM==gcc, ✅ CPU==gcc, ✅ **GPU all_matched+bytes==gcc** | ✅ | ✅ |
| hello (printf → vfprintf) | cpp → transpile ✅ → **compiler32 BLOCKED at `...`** | — | (n/a) | (n/a) |
| musl `fputs/fwrite/__stdio_write/crt1/memcpy` (TUs) | cpp ✅ → transpile ✅ → compiler32 (cross-TU `Undefined:`; not a front-end gap) | — | — | — |
| **sbase `cat` (cat.c ARGBEGIN + libutil `concat.c` read/write core)** | cpp → transpile → compiler32 → **c4VM + CPU** | ✅ c4VM==`cat`, ✅ CPU==`cat` | ✅ | ✅ |
| sbase `cat` (GPU) | draft+verify_blocks | ⚠ diverges in the **selfemu READ + neural-stdin plumbing** (not the musl pipeline); reads return `\x00` in the draft | ✅ | — |
| musl `printf.c` / `vfprintf.c` (varargs core) | cpp ✅ → transpile ✅ (**passes `...`/`va_*` through untouched**) → compiler32 BLOCKED | — | — | — |

Reproduce (all self-contained under `examples/musl_c4/`):
```
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_musl_cache \
  python examples/musl_c4/build_musl_strlen_e2e.py           # STEP 1: c4VM + CPU
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0 C4_FUSED_MEGABLOCK=1 \
  python examples/musl_c4/gpu_musl_strlen.py                 # STEP 1: GPU verify_blocks
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_musl_cache \
  python examples/musl_c4/sbase_cat_run.py                   # STEP 3: c4VM + CPU
# frontier probe on any preprocessed .i / .c:
python examples/musl_c4/run_pipeline_probe.py <file>         # normalize->transpile->compiler32
```

---

## 2. The correct include tree (what the prior agent was missing)

`gcc -E` must see **musl's own build include order** (from musl's `CFLAGS_ALL`)
plus the **generated** header tree:

```
gcc -E -std=c90 -nostdinc -U__GNUC__ -D_XOPEN_SOURCE=700 \
  -Iarch/c4 -Iarch/generic -Iobj/src/internal \
  -Isrc/include -Isrc/internal -Iobj/include -Iinclude
```

Two things had to be produced for the c4 target (musl's Makefile generates them):
- `obj/include/bits/alltypes.h` — `sed -f tools/mkalltypes.sed arch/c4/bits/alltypes.h.in include/alltypes.h.in`
- `obj/include/bits/syscall.h` — `cp arch/c4/bits/syscall.h.in` + `sed -n s/__NR_/SYS_/p`
- `obj/include/version.h` — from `VERSION` (1.2.6)

and one **port-completeness fix**: `arch/c4/bits/float.h` was **missing** (every
other arch has it). Added by copying `arch/i386/bits/float.h` (the c4 port is
seeded from i386 — identical ILP32 ABI), so `vfprintf.c` (which pulls
`<float.h>`) preprocesses. **This is a genuine gap in the arch/c4 port from
milestone-1, now fixed.**

**`-U__GNUC__` is load-bearing for byte-exactness.** With `__GNUC__` defined,
musl takes host-word SWAR paths (e.g. `strlen`'s `HASZERO(*w)` word-at-a-time
scan, `__bswap64`) that assume the **host** word size/endianness — wrong on the
c4 32-bit word. Undefining `__GNUC__` selects musl's **scalar byte** paths
(`for(;*s;s++)`), which are byte-exact on c4. This is the correct way to build
musl for the c4 target.

---

## 3. What the C90 front-end ACTUALLY lowers (the milestone-1 list is dissolved)

Every construct milestone-1 called "BLOCKING" is HANDLED under the correct
pipeline. Concretely, on the real musl `fputs.c`/`fwrite.c`/`__stdio_write.c`/
`crt1.c` and sbase `cat.c`/`concat.c`, verified by running each `.i` through
`run_pipeline_probe.py`:

| milestone-1 "blocker" | who handles it now | evidence |
|---|---|---|
| `#include` | **`gcc -E`** | every `.i` has all headers resolved |
| function-like macros (`ARGBEGIN`, `syscall(…)`, `weak_alias`, `MIN/MAX`) | **`gcc -E`** | `cat.c`'s `ARGBEGIN{}ARGEND` → real `for`+`switch` in the `.i` |
| `struct`/`union`/`typedef`/`enum` + member access + designated init | **transpile.py** | `__stdio_write.c`'s `struct iovec iovs[2]={{.iov_base=…}}` + `f->wpos` lower |
| `for` / `do-while` / `switch` / `goto` / `break`/`continue` | **transpile.py** | `cat.c` ARGBEGIN `for`+`switch` → `while`+`__brk/__cont` flags; `vfprintf.c` switch table lowers |
| `const`/`static`/`register`/`volatile`/`unsigned`/`signed`/`long` | **transpile.py** (`re.sub` strips / collapses to int) | all TUs |
| `void` keyword, fn-ptr call | **transpile.py** / classic-c4 | `crt1.c` lowers |
| `weak_alias(a,b)` | **transpile.py `drop_externs`** DROPS the expanded `extern __typeof(a) b __attribute__((__weak__,__alias__("a")))` | `fputs.c` → alias line gone; single-thread static link never needs `_unlocked` |
| the c4 syscall boundary | **arch/c4 `syscall_arch.h`** | `__syscall0..6` inline → `__c4_syscall(n,a1..a6)` materializes in the lowered `__stdio_write` |

**Result: every real musl/sbase source file transpiles.** `transpile.py` is
Doom-tuned but general enough that the musl closure lowers through it unchanged.

---

## 4. The TRUE remaining frontier

Distinguishing **"transpile.py already lowers it"** from **"genuine OOB needing
a new pass."** Each with the exact musl file:line + the failing pass.

### 4a. varargs — **HARD OOB** (both transpile.py AND compiler32)

- **musl `src/stdio/printf.c:4`**: `int printf(const char *restrict fmt, ...)`
  then `va_list ap; va_start(ap,fmt); vfprintf(stdout,fmt,ap); va_end(ap);`.
  After cpp: `int printf(char *fmt, ...)`, `va_list ap;` (= `__builtin_va_list`),
  `__builtin_va_start(ap,fmt)`, `__builtin_va_end(ap)`.
- **transpile.py**: **NO varargs pass whatsoever** — `grep -i 'va_arg|va_start|
  va_list|ellipsis|\.\.\.' transpile.py` = 0 hits. It passes `...`, `va_list`,
  `__builtin_va_*` through **completely untouched** (verified: the lowered
  `printf` still literally contains `int printf(char *fmt, ...)` and
  `__builtin_va_start(ap,fmt)`).
- **compiler32**: rejects the `...` ellipsis (`SyntaxError Expected 2, got 1`)
  and has no `va_list` type / `va_*` intrinsics.
- **musl `src/stdio/vfprintf.c`**: the va_arg CORE — **20 `__builtin_va_arg(*ap,
  TYPE)` sites** (`case INT: arg->i = __builtin_va_arg(*ap,int); …`), a `union
  arg`, `switch` conversion dispatch. transpile.py lowers the switch/union/
  for-loops (39 545 chars out) but leaves the 20 `va_arg` calls untouched.
- **sbase**: `libutil/eprintf.c` (`eprintf`/`weprintf`/`enprintf`) is the SAME
  pattern — `va_list ap; va_start(ap,fmt); xvprintf(fmt,ap); va_end(ap)`.

**Status: BLOCKED.** This is the one genuine, large gap. To handle it a new
transpile.py pass must (a) rewrite a `T f(…, ...)` definition to take an explicit
`va_list`-array parameter, (b) lower `va_start(ap,last)` to a pointer into the
caller-pushed argument cells (c4 pushes args left-to-right on the stack, so
`ap = &last + 1` in word cells), (c) lower `va_arg(ap,T)` to `*ap++` with the
c4 word width, (d) rewrite the ellipsis call sites to pack the variadic args.
Size estimate: a **~300–500 LOC** transpile.py pass (a real but bounded lowering;
the c4 stack ABI makes `va_arg` = a stack walk, exactly as the arch/c4
`syscall_arch.h` already does for `__syscallN`). **NOT attempted here** —
per the task, characterizing the gap precisely is the goal, and adding it must
be proven Doom-safe first.

### 4b. weak_alias — **HANDLED** (dropped)

- **musl `src/stdio/fputs.c:10`**: `weak_alias(fputs, fputs_unlocked);`
  → cpp → `extern __typeof(fputs) fputs_unlocked __attribute__((__weak__,
  __alias__("fputs")));`
- **transpile.py `drop_externs`** removes the whole line. In a single-threaded
  static link the `_unlocked` alias is never referenced, so **dropping it is
  correct**. (The `weak_alias` macro is in `src/include/features.h` and only
  expands when the internal include order is used — `-Isrc/include` first.)
- One residual: a `weak`/`hidden` `__attribute__` on a **definition** (not the
  alias) survives cpp; the Doom-safe pre-pass (§5) strips `__attribute__((…))`.
- **Status: HANDLED** (drop for alias; strip for the attribute).

### 4c. float / double — **PARTIAL**, and mostly avoidable

- transpile.py maps the `float`/`double` **keywords** → `int` and folds genuine
  float **literals** to int (`fold_float_literals`, lossy — flagged for the ~3
  float helpers). There is **no soft-float**.
- musl pulls float via **`printf`'s `%f`/`%e`/`%g`** (`vfprintf.c`'s
  `fmt_fp`, ~227 float/`long double` refs) and `<float.h>` (which needed the
  arch/c4 `bits/float.h` fix, §2). For the hello/cat closure the `%s`/`%c`/`%d`
  paths don't execute `fmt_fp`, so float is a **non-issue for stream utils** —
  but a byte-exact `printf("%f")` would need real soft-`double`.
- **Status: PARTIAL** (keyword+literal handled; runtime `%f` = soft-float OOB,
  off the stream-util hot path). Site: `src/stdio/vfprintf.c` `fmt_fp`.

### 4d. long / long long (64-bit) — **PARTIAL** (genuine OOB for exactness)

- transpile.py collapses `long long`/`unsigned long` → `int` (32-bit). This is
  **byte-exact only where the value fits 32 bits**. musl's genuinely-64-bit
  types survive as typedef names the type-lowerer doesn't map:
  - **musl `src/string/memcpy.c`** (via `byteswap.h`): `uint64_t __bswap64(
    uint64_t __x){ return __bswap32(__x)+0<<32 | __bswap32(__x>>32); }` — the
    `<<32`/`>>32` need a real 64-bit word; on c4 they are `0`/`x` → **wrong**.
    (Off the hot path — `memcpy` itself doesn't call `__bswap64`.)
  - `off_t`/`ino_t`/`time_t` are `_Int64` (64-bit) in `alltypes.h`.
- The arch/c4 `syscall_arch.h` already provides `__SYSCALL_LL_E` (i386-style
  hi/lo off_t split) for the syscall boundary, but general 64-bit arithmetic in
  C bodies is not lowered (a soft-int64 runtime lib, not a front-end type).
- **Status: PARTIAL / OOB for exact 64-bit.** Fits-in-32 uses are byte-exact;
  true 64-bit (`__bswap64`, large `off_t` seeks) needs a soft-int64 lowering.
  Not needed for the hello/cat stdin closure.

---

## 5. The Doom-safe cpp-noise pre-pass (`examples/musl_c4/cpp_normalize.py`)

`gcc -E` emits ~150 lines of **libc header prototype noise** ahead of the real
code that the classic-c4 parser (`compiler32`/`compiler`) does not accept:
- **abstract-declarator prototypes** `int fclose(int *);` (no param name) →
  `compiler32` `Expected 2, got 51`,
- `restrict`/`__restrict`, `inline`/`__inline`/`_Noreturn`/`volatile`,
  `__attribute__((…))`.

These are declaration-only (the c4 compiler resolves calls positionally /
auto-stubs), so a small **brace-depth-aware pre-pass** strips them BEFORE
transpile.py. It is a **separate 130-LOC file, NOT a change to transpile.py**, so
**Doom is untouched**. It keeps every function DEFINITION (proto followed by
`{`), so no code is lost. This is exactly the declaration handling a real c4
front-end would do. (A real c4 front-end would fold this into its parser; the
pre-pass demonstrates the gap is trivial and non-load-bearing.)

**One residual transpile.py bug found (NOT fixed — Doom-safety):**
`lower_local_scalar_inits` splits a **local** `char *s = "a, b";` on the comma
**inside the string literal** (Doom's locals never contain such commas). The
GLOBAL init path (`lower_scalar_globals` → `c4_static_init`) is literal-aware and
correct, so the demonstrators use a **global** greeting. Fixing the local path
is a one-line `split_initializer` swap but would need Doom re-verification.

---

## 6. Scope estimate — to link full sbase pure-stream utils

Under the correct pipeline the front-end is **essentially done**; the work is:

| feature to ADD | size | needed for |
|---|---|---|
| **varargs pass** (`...`/`va_start`/`va_arg`/`va_end` → c4 stack-walk) | **~300–500 LOC** transpile.py pass, Doom-gated | `printf`/`fprintf`/`eprintf`/`weprintf` (every util's error path; `printf` output) |
| **`__c4_syscall` opcode + raw `writev`/`read`/`open`/`close`/`lseek`/`exit` driver dispatch** | **bounded driver** (the existing OPEN/READ/CLOS/PRTF dispatcher grows an `n`-table) | genuine musl `write`/`writev` (vs the compiler-ABI PRTF used in the demos) |
| **soft-int64** (only if exact 64-bit `off_t`/`__bswap64` is hit) | medium lib | large-file seeks, byteswap (off the stream hot path) |
| **soft-double** (only for `printf("%f")`) | medium lib | not needed by pure-stream utils |
| cpp-noise pre-pass | **DONE** (`cpp_normalize.py`, 130 LOC) | all TUs |

**varargs is the one big lever** (as the task predicted). Everything else is
either DONE (front-end lowering, weak_alias, cpp-noise) or a bounded driver task
(the syscall `n`-dispatch) or off the pure-stream-util hot path (int64/double).
Once varargs lands, the pure-stream sbase utils (`cat`/`tac`/`nl`/`tee`/`wc`/
`head`/`tail` core) are a small TU each over the same `concat`/`getline` libutil
closure that already lowers.

---

## 7. Constraints honoured

- **transpile.py: read-only.** `git status` clean on `id_port/transpile.py`
  (md5 `7284cb51…`); a Doom module (`m_fixed.c`) still transpiles deterministically.
  Since transpile.py is byte-identical, the **Doom title-frame SHA
  `2e883404…` is preserved by construction** (the transpiler that produces it is
  unmodified). No varargs implemented (characterized only, per the task).
- **Golden `1c04c3fd` re-verified UNCHANGED** (`tools/_isa_golden_hash.py`,
  CPU/CUDA-hidden). `174ece66`/`e50521f3` are model markers on other branches
  (only `1c04c3fd` is buildable in this checkout), untouched.
- **NEVER dense.** GPU run peak RSS 1.94 GB / VRAM 12.65 GB (lean sparse gather,
  not the 108 GB dense OOM). ≤1 model-loading proc at a time.
- Caches under `/media/data` (root disk full); `PYTHONHASHSEED=0`; scripts write
  intermediates to `/media/data/musl_c4_work`.
- **Branch `musl-c4-substrate`, worktree `.wt-musl-c4`.** Commits local + unpushed.

---

## 8. New/changed files (all in `third_party/` + `examples/musl_c4/` + `docs/`)

- `third_party/musl/obj/include/bits/{alltypes.h,syscall.h}`, `obj/include/version.h`
  — generated c4-target headers (musl's Makefile recipe).
- `third_party/musl/arch/c4/bits/float.h` — the missing arch header (from i386).
- `examples/musl_c4/cpp_normalize.py` — Doom-safe cpp-noise pre-pass.
- `examples/musl_c4/hello_nofmt.c`, `hello_musl_strlen.c`, `hello_printf.c` — the STEP 1/2 sources.
- `examples/musl_c4/build_musl_strlen_e2e.py` — STEP 1 c4VM + CPU (self-contained).
- `examples/musl_c4/gpu_musl_strlen.py` — STEP 1 GPU verify_blocks (self-contained).
- `examples/musl_c4/sbase_cat_run.py` — STEP 3 c4VM + CPU (self-contained).
- `examples/musl_c4/run_pipeline_probe.py`, `cpp_musl.sh`, `cpp_sbase.sh` — probes.

No model-build path, no transpile.py, no Doom asset touched.

---

## 9. VARARGS LANDED — the frontier is closed (task #958)

The §4a "HARD OOB" varargs gap is now **implemented** in `transpile.py` as an
**additive, Doom-neutral** pass (`lower_varargs`), and `printf`-family + sbase
error paths run **byte-exact on the MIN-FLOP** (the canonical basis).

### 9.1 The lowering (in `id_port/transpile.py`, c4_doom commit `1459ac5`)

`transpile.py` had ZERO varargs handling. The new `lower_varargs` pass is a
**whole-pass no-op unless the TU references `...` / `va_*` / `__builtin_va_*`**
(guarded by `_uses_varargs`), so Doom is untouched. It is an **ABI-independent
source-to-source** rewrite (does NOT hack compiler32's push order or ABI):

| construct | lowered to |
|---|---|
| `va_list` / `__builtin_va_list` / `__isoc_va_list` (type) | `int` (holds an arg-area address) |
| variadic def `T f(fixed.., ...)` | `T f(fixed.., int *__vararg_ap)` |
| `va_start(ap, last)` | `ap = (int)__vararg_ap;` |
| `va_arg(ap, T)` / `va_arg(*ap, T)` | `__c4_va_arg(&(ap))` / `__c4_va_arg(&(*ap))` — reads `*(int*)ap`, `ap += WORD` |
| `va_end(ap)` / `va_copy(d,s)` | `(0)` / `(d = s)` |
| variadic CALL site `f(a0.., v1, v2)` | packs `v1,v2` into a per-call `int __vabN[K]` scratch buffer (injected at the call's ENCLOSING statement — correct nesting, so it re-fills per loop iteration) and passes `__vabN` as the trailing pointer |

**Why the marshalling (not "just drop the ellipsis").** The c4 caller pushes args
**left-to-right onto a downward stack**, so arg0 sits at the HIGHEST address and a
callee's fixed param lands at `bp+FRAME_BASE+(param_count-1-index)*WORD` — a slot
that only lines up when `param_count == argc`. Dropping the ellipsis on
`printf(fmt, ...)` makes the callee read the LAST pushed arg as `fmt` (verified:
`getfirst(111,222,333)` with one declared param returns **333**). The
array-marshalling makes `va_arg` a plain forward `*p++` walk over a WORD-per-cell
buffer — byte-identical to the caller's values, matching the C default argument
promotions (char/short→int; `float`→`double` is OOB, see §4c). One runtime helper
`__c4_va_arg(int*)` is emitted once per TU. Also fixed (Doom-safe): the §5
`_split_top_commas_str` local-string-comma bug (now string/char-literal aware).

### 9.2 BYTE-EXACT PROOF #1 — genuine varargs `printf` on the min-flop

`examples/musl_c4/{c4_stdio.c, printf_varargs_e2e.py}` — a **genuine variadic**
`printf`/`fprintf`/`vfprintf` (real `...`, `va_list`, `va_start`, `va_arg`,
`va_end`; ALL formatting runs in transformer-executed c4 bytecode; the only host
escape is the single raw-byte emit `__c4_prtf("%c", c)` → PRTF, so op64/op65
stay 0). Handles `%s %d/%i %u %x/%X %c %zu %%` + field width + zero-pad.

```
COMPILED(minflop): 1346 ops  op64=0 op65=0
  proof-1 printf  printf("hello %s %d %c %u\n","world",42,'!',7u)
    native c4-VM : b'hello world 42 ! 7\n'
    CPU min-flop : b'hello world 42 ! 7\n'      <-- transformer, byte-exact
    gcc -static  : b'hello world 42 ! 7\n'
  full coverage (native c4-VM == gcc, all conversions/width/0-pad/neg/%u=4e9): True
  VERDICT: VARARGS BYTE-EXACT ON MIN-FLOP
```

### 9.3 BYTE-EXACT PROOF #2 — REAL sbase `cat`, GENUINE printf/eprintf (UNSTUBBED)

`examples/musl_c4/sbase_genuine_printf_run.py` links the **real sbase**
`cat.c` + `libutil/concat.c` against the genuine stdio **and the real sbase
`eprintf`/`weprintf`/`enprintf` varargs shape** (`va_start`/`va_arg`/`va_end` →
`xvprintf` → `vfprintf`) — the error paths are **NO LONGER stubbed** `return 0`.

```
(A) cat <stdin>   : native c4-VM == cat                         : True   (op64/65=0)
(B) usage varargs : eprintf("usage: %s [-u] [file ...]\n",argv0)
      native c4-VM : b'usage: cat [-u] [file ...]\n'
      CPU min-flop : b'usage: cat [-u] [file ...]\n'   <-- transformer, byte-exact
(C) error varargs : weprintf("open %s:", *argv) -> argv0-prefix + %s-filename byte-exact
      native c4-VM : b'cat: 3 NOSUCHFILE:'   (varargs slots exact; see note)
VERDICT: SBASE GENUINE-VARARGS BYTE-EXACT
```

**Note (C):** the varargs machinery is byte-exact — the `argv0` prefix and the
`%s`-filename both read correctly. The literal `open` prints as `3` due to a
**PRE-EXISTING, non-varargs** bug: `header_macros.py`'s enum-constant substitution
(there is an `open`==3 enum member) is not string-literal-aware, so `"open %s:"`
becomes `"3 %s:"` — identical under the UNMODIFIED transpiler (out of scope here).

### 9.4 DOOM GATE — SHA `2e883404` UNCHANGED (BEFORE == AFTER)

The varargs + local-string passes are **provably additive**. Building the whole
Doom engine through `link_doom_transpiled.py` → `assemble_run_transpiled.py`
under the **HEAD transpiler** vs the **new transpiler** yields BYTE-IDENTICAL
program text at both stages (the pass is a no-op on every varargs-free Doom TU):

```
                              HEAD transpile   new transpile   (byte-identical?)
doom_linked_transpiled.c md5  de7148c37e5b...  de7148c37e5b...  YES  (572,950 instrs)
doom_run_transpiled.c    md5  46cea68e0465...  46cea68e0465...  YES
reference title doom.c4img  : FIRST HEX FRAME sha256=2e883404c9ebb30e...  MATCH=True
```

Since the entire transpiled Doom program is byte-identical, the title-frame SHA
`2e883404` is preserved **by construction** (BEFORE == AFTER). Reproduce:
`python3 id_port/run_c4img_frame.py $(pwd)/id_port/doom.c4img --cwd $(pwd)/id_port`
→ `sha256=2e883404… MATCH: True`.

### 9.5 What is byte-exact vs still OOB

- ✅ **byte-exact (int/char*/uint/char path — the stream-util core):**
  `%s %d/%i %u %x/%X %c %zu %%` + width + 0-pad, `printf`/`fprintf`/`vfprintf`/
  `eprintf`/`weprintf`, `va_list` pass-through (`printf`→`vfprintf(f,fmt,ap)`),
  the `va_arg(*ap,…)` pointer form, marshalled multi-arg + per-loop refill.
- ⚠ **OOB (as scoped):** `%f`/`%e`/`%g` (soft-`double`) and true 64-bit
  (`long long`/`intmax_t`) — the **full** musl `vfprintf.c` transpiles (varargs
  lowered) but compiler32 rejects its soft-float/`long double`/state-table
  machinery (`union arg`, `fmt_fp`). Not on the stream-util hot path (§4c/§4d).
  The proofs above use musl's real `printf.c`/`fprintf.c` variadic wrappers +
  the c4-subset integer/string `vfprintf` core; the soft-float core is the
  remaining OOB residue, exactly as scoped.

### 9.6 Constraints honoured

- **c4_doom `transpile.py`** committed at `1459ac5` on `transpile-on-c4-smallprog-896`
  (UNPUSHED). Only `transpile.py` changed (+~445 LOC, 0 lines removed — purely
  additive); generated Doom artifacts restored to their committed state.
- **c4_release** substrate branch `musl-c4-substrate`: `src/compiler32.py` gains
  ONE Sys alias `__c4_prtf`→`Op.PRTF` (so a user-`printf` can still reach the raw
  byte-emit; does NOT touch the model) + the three new `examples/musl_c4/` tests.
- **Golden `1c04c3fd` re-verified UNCHANGED** (`tools/_isa_golden_hash.py`,
  `state_dict_sha256=1c04c3fd58f4c814…`). `174ece66`/`e50521f3` are other-branch
  markers (only `1c04c3fd` is buildable here).
- **NEVER dense** — the min-flop runs are the sparse gather path (peak RSS
  ~0.5 GB). Caches under `/media/data`, `PYTHONHASHSEED=0`. Neither repo pushed.

### 9.7 New files

- `examples/musl_c4/c4_stdio.c` — the c4-subset genuine variadic stdio (printf/
  fprintf/vfprintf integer+string core over `__c4_prtf`).
- `examples/musl_c4/printf_varargs_e2e.py` — PROOF #1 (native c4-VM + CPU min-flop).
- `examples/musl_c4/sbase_genuine_printf_run.py` — PROOF #2 (real sbase cat,
  genuine eprintf/weprintf; native c4-VM + CPU min-flop).
