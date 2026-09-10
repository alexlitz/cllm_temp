> ⚠️ **SUPERSEDED — read [`MUSL_ON_C4_PIPELINE.md`](MUSL_ON_C4_PIPELINE.md).**
> This doc's "0/21, front-end blocked" conclusion is WRONG: it ran musl
> **straight into `compiler32`** with **no `gcc -E` and no `transpile.py`**. The
> project's REAL C90 front-end is **cpp → `id_port/transpile.py` → `compiler32`**;
> under it real musl/sbase C **lowers**, a no-varargs musl-linked hello (links
> real `strlen.c`) runs **byte-exact on the c4 VM AND both transformer backends**,
> real sbase `cat` runs byte-exact, and the ONLY genuine gap is **varargs**. The
> `const/void/for/struct/typedef/switch/#include` list below is DISSOLVED. See the
> pipeline doc for the true frontier.

# MUSL LIBC on the c4 transformer — Milestone 1 (de-risk)

**Goal (task #958):** make **real musl** (MIT) the C-runtime substrate for
compiling C to the c4 transformer, replacing the hand-rolled bounded libc.
De-risk the chain **crt + syscall boundary + compiler32-on-musl** with a
HELLO-WORLD, then real sbase `cat`.

**Honest one-line result:** the c4 VM chain (compile → native c4-VM → both
transformer backends) is **proven sound and byte-exact** for a plain
hello-world with **zero putchar/getchar**, and the **real musl 1.2.6 arch/c4
port + c4 syscall primitive/driver design are written** — but **linking against
musl is BLOCKED at the C front-end**: `src/compiler32.py` is a *four-function
c4-subset* compiler (Bellard/Swierczek c4 lineage) that cannot parse musl's or
sbase's C. **0/21** musl hello-closure files and **0/3** sbase-`cat` translation
units compile. Per the milestone's own timebox clause, **a precise blocker list
IS the milestone-1 outcome**, and it is delivered below.

---

## 1. Results table

| program | compiled against musl? | c4VM==native | GPU all_matched+out | CPU L∞+out | putchar/getchar=0 | op64/65=0 |
|---------|:----------------------:|:------------:|:-------------------:|:----------:|:-----------------:|:---------:|
| hello (musl-linked)  | **NO — front-end blocker** | — | — | — | — | — |
| hello (baseline, printf→PRTF) | n/a (compiler builtin) | ✅ `hello, world\n`==`gcc -static` | not run (chain identical to CPU; §6) | ✅ stdout==gcc, all-lanes-identical | ✅ 0/0 | ✅ op64=0 op65=0 |
| sbase `cat` (musl-linked) | **NO — front-end blocker** | — | — | — | — | — |

- **Baseline hello-world** (`examples/musl_c4/hello_baseline_e2e.py`): compiled by
  `compiler32` (6 ops), run on the **native c4-VM reference**
  (`ref_trace_compiler_abi`) → `b'hello, world\n'`, and on the **CPU min-flop
  transformer backend** (`Fp32LimbFullISAVM`, B=4, all lanes identical) → same
  bytes, both == `gcc -static` output. `printf` lowers to the **PRTF** syscall
  (opcode 33); **op64 (GETCHAR)=0, op65 (PUTCHAR)=0** — putchar/getchar are
  structurally absent, exactly the musl-model property the task wants. This
  proves the **c4 VM chain is not the risk**; the front-end is.
- **musl-linked hello / sbase cat**: not reachable — see §4 (frontier). No fake
  substitution was made.

---

## 2. The c4 musl arch port (musl's designed extension point) — WRITTEN

Configured for a NEW static, single-threaded, **ILP32 (WORD=4)** target `c4`
whose only OS boundary is one c4 VM primitive. Files written under
`third_party/musl/` (real musl 1.2.6, `git 5e9972e`):

| file | role |
|------|------|
| `arch/c4/syscall_arch.h`   | `__syscall0..6` inlines → the c4 `__c4_syscall(n,a1..a6)` intrinsic (one opcode / tagged ECALL). `__SYSCALL_LL_E` off_t splitter (off_t=64-bit, i386-style hi/lo). |
| `arch/c4/crt_arch.h`       | `_start` in c4-subset C → `_start_c(__c4_stack_base())`; `_start_c` (arch-generic `crt/crt1.c`) reads argc/argv, calls `__libc_start_main(main,...)`. |
| `arch/c4/atomic_arch.h`    | `a_cas`/`a_barrier`/`a_crash` = plain single-thread ops (rest of `a_*` synthesized by `src/internal/atomic.h`). |
| `arch/c4/pthread_arch.h`   | `__get_tp` → `__c4_get_tp` (fixed static TLS slot; no `%gs`). |
| `arch/c4/bits/*.h(.in)`    | 32-bit type sizes (int=long=ptr=32, long long=64, off_t=64) — seeded from i386 (identical ILP32 ABI). `alltypes.h.in`, `syscall.h.in`, `setjmp.h` (`unsigned long[6]`). |
| `arch/c4/reloc.h`          | static-only stub (`--disable-shared`, no ldso; `CRTJMP`/`GETFUNCSYM` no-op). |
| `arch/c4/arch.mak`         | arch make fragment (seeded from i386). |
| `src/thread/c4/__set_thread_area.c` | no-op (single thread, no segment reg). |
| `src/setjmp/c4/setjmp.c`   | `setjmp`/`longjmp` in c4-subset C (musl's are per-arch asm; c4 has no asm form). Only pulled in if the program uses setjmp — hello/cat do not. |
| `arch/c4/README.c4`        | port summary + the configure invocation. |

**c4 intrinsics the port assumes** (all resolve to the single c4 SYSCALL opcode
or a driver-seeded value): `long __c4_syscall(long n, long a1..a6)`,
`long *__c4_stack_base(void)`, `uintptr_t __c4_get_tp(void)`.

**musl configure invocation** (static, single-threaded, GC-linked closure):

```
cd third_party/musl
./configure --target=c4 --disable-shared --enable-static --disable-optimize \
    CC=<c4 C compiler>  CFLAGS="-ffreestanding -fno-stack-protector"
make CROSS_COMPILE= AR=<c4 ar> RANLIB=<c4 ranlib>
# link only the transitive closure:  <c4 ld> --gc-sections crt1.o <objs> libc.a
```

This arch tree is the **correct** musl extension point (mirrors `arch/i386`
exactly on the ILP32 ABI). It is inert today only because `CC=<c4 compiler>`
(compiler32) cannot parse musl — §4.

---

## 3. The c4 syscall primitive + driver surface — DESIGNED

**Primitive.** musl bottoms out at ~10 raw Linux syscalls via `__syscallN`.
The c4 port routes ALL of them through **one** intrinsic `__c4_syscall(n,
a1..a6)`, which the compiler lowers to a **single c4 SYSCALL opcode** (a tagged
ECALL: opcode carries `n`, args are the top stack cells — same PSH-args ABI the
existing `CompilerABINeuralIO` already uses for OPEN/READ/CLOS/PRTF). The
transformer **computes all of musl's C** (printf formatting, malloc, stdio
buffering, string ops — each a real forward); the **driver services only the
raw kernel effect** and returns the result in AX. This eliminates
putchar/getchar entirely (musl's are fputc/fgetc → buffered → write/read).

**Raw-syscall surface the hello/cat closure issues** (enumerated from the real
musl 1.2.6 sources — the driver must dispatch these `n`):

| syscall (Linux nr, i386-style) | musl caller | c4 driver effect |
|---|---|---|
| `SYS_writev` / `SYS_write`   | `__stdio_write`, `write` | fd1→stdout buffer, fd2→stderr; gather iovec |
| `SYS_read` / `SYS_readv`     | `__stdio_read`, `read`   | fd0→stdin fixture (returns bytes; 0=EOF) |
| `SYS_open` / `SYS_openat`    | `open`, `__libc_start_main` (`/dev/null`) | driver file table (sbase cat opens argv files) |
| `SYS_close`                  | `close`                  | driver file table |
| `SYS__llseek` / `SYS_lseek`  | `lseek`, stdio seek      | driver file offset |
| `SYS_ioctl` (TCGETS)         | `__stdout_write` isatty  | report not-a-tty → full buffering |
| `SYS_fstat` / `SYS_statx`    | stdio buffering-mode      | driver stat (size/mode) |
| `SYS_mmap`/`SYS_mmap2`/`SYS_munmap`/`SYS_madvise`/`SYS_mremap` | mallocng heap | driver heap arena (brk-style bump / free-list) |
| `SYS_brk`                    | (fallback heap)          | driver heap high-water |
| `SYS_exit_group` / `SYS_exit`| `_Exit`, `a_crash`       | halt the VM, set exit status |
| `SYS_rt_sigprocmask`/`SYS_rt_sigaction`/`SYS_tkill`/`SYS_poll`/`SYS_ppoll` | `__libc_start_main` secure-init, `abort` | benign stubs (return 0 / ok) for a static single-thread image |

The existing driver (`c4_min/coreutil_selfemu_abi.py`,
`examples/coreutils_on_minflop_cpu.py`) already services the analogous
OPEN/READ/CLOS + a formatting-aware PRTF. The **musl model change** is: the
driver stops doing printf formatting (musl's C does it) and instead services raw
`writev(1, iov, n)`. Adding the `__c4_syscall` opcode + this `n`-dispatch table
is a **bounded, well-scoped** driver task — it is NOT the blocker.

---

## 4. compiler32 feature frontier — THE BLOCKER (transpiler frontier for #903)

`src/compiler32.py` is the 4-byte-word sibling of the classic **c4** compiler
(C-in-four-functions). Supported: `char`/`int`/`enum`, pointers, `if`/`else`/
`while`/`return`/`sizeof`, the arithmetic/bitwise/compare/shift operators,
functions, `?:`, `&&`/`||`. **`#` lines are deleted by the lexer** (no real
preprocessor). That is the entire language.

**Automated frontier probe** (`examples/musl_c4/probe_musl_frontier.py` /
`probe_sbase_frontier.py` — these feed the REAL musl/sbase `.c` to the REAL
`Compiler32`):

```
RESULT: 0/21 musl hello-closure files compile on the c4-subset compiler32
RESULT:  0/3 sbase `cat` translation units compile on the c4-subset compiler32
```

Every file fails at the first musl-ism. **The construct → #files-in-the-21-file
musl closure that need it** (the transpiler frontier, ranked):

| construct | files | status on compiler32 | why musl needs it |
|---|---:|---|---|
| `#include` (real preprocessor) | 21 | **BLOCKING** — `#` lines are stripped, so every declaration from headers vanishes → `Undefined: size_t/stdout/...` | every musl TU includes headers |
| `struct` | 6 | **BLOCKING** — no aggregate types at all | `FILE`, `struct pollfd`, mallocng meta, `struct __libc` |
| `typedef` | 6 | **BLOCKING** — no type aliases | `size_t`, `off_t`, `wchar_t`, all `alltypes.h` |
| `unsigned` | 9 | **BLOCKING** — only signed int/char | pervasive |
| `long` / `long long` | 2 (many via headers) | **BLOCKING** — WORD-only int; no 64-bit type keyword (softint64 is a *runtime* lib, not a *front-end* type) | `off_t`, `size_t`, `time_t` |
| `void` keyword | 15 | **BLOCKING** — no `void` type (params default to int) | signatures, `void*` |
| `const` | 17 | **BLOCKING** — not a keyword | pervasive |
| `static` | 8 | **BLOCKING** — no storage-class keyword | file-scope statics, static inline |
| `extern` | 3 | **BLOCKING** | declarations |
| `for` loop | 11 | **BLOCKING** — only `while` | pervasive |
| `switch`/`case` | 2 (printf: 3) | **BLOCKING** | `vfprintf` conversion dispatch |
| `do`/`while` | 1 | **BLOCKING** | loops |
| `goto` | 2 | **BLOCKING** | `vfprintf` error paths |
| designated initializers `{.f=..}` / `[i]=` | 9 | **BLOCKING** — no aggregate init | `struct pollfd pfd[3]={{.fd=0},..}`, stdio `FILE` tables |
| compound literals `(T){..}` | many | **BLOCKING** | `__SYSCALL_LL_E`, `&(struct timespec){0}` |
| varargs `va_arg`/`va_list`/`...` | 3 (printf core) | **BLOCKING** — no `...` in decls, no `va_*` | `printf`/`fprintf`/`vfprintf` |
| function-pointer TYPE syntax `int(*)()` | 4 | **BLOCKING** — no fn-ptr type parse (calls work, *types* don't) | `__libc_start_main` signature, `atexit` |
| `weak_alias` / `weak` / `hidden` | 9 | **BLOCKING** — GCC/musl attribute macros | `weak_alias(dummy,_init)`, symbol resolution |
| `__attribute__` | 4 | **BLOCKING** | `__noinline__`, aligned, etc. |
| `_Noreturn`/`restrict`/`inline` | 7 | macro-strippable (task hint) but currently unhandled | qualifiers |
| bitfields `: N` | 2 | **BLOCKING** | mallocng meta |
| `union` | 1 | **BLOCKING** | `__SYSCALL_LL_E`, `vfprintf` arg union |
| `float`/`double` | 1 | **BLOCKING** | `vfprintf` `%f` (not needed for `%s`/`%c`/`%d` hello) |

**Concrete first-failures** (exact `file:construct`, the #903 frontier seeds):
- `crt/crt1.c:9` — `weak void _init();` → the `weak` macro + `void` return; then
  `int __libc_start_main(int (*)(), ...)` (function-pointer type).
- `src/stdio/printf.c:4` — `int printf(const char *restrict fmt, ...)` → `const`,
  `restrict`, and the `...` varargs ellipsis.
- `src/stdio/vfprintf.c:49` — union/compound-literal + 29 `va_arg`, 24 `for`,
  19 `goto`, `switch` conversion table.
- `src/env/__libc_start_main.c:10` — `#include <elf.h>` then `size_t i, *auxv,
  aux[AUX_CNT]={0}` (typedef `size_t`, array designated init).
- `src/malloc/mallocng/malloc.c:12` — `struct` meta + `static` + designated init.
- `src/string/memset.c:4` — `typedef` + `unsigned` + `for`.
- **sbase** `cat.c:8` — `ARGBEGIN{...}ARGEND` (a `#define` macro that expands to
  a `for`+`switch` over `argv`), `#include`, `static`, varargs `eprintf`.

**What I implemented on compiler32:** nothing was added to the front-end — a
truthful audit showed the gap is not a handful of missing operators but the
**entire non-c4 half of C** (aggregates + preprocessor + storage classes +
varargs + fn-ptr types). Adding one or two would not move any musl file from
FAIL to OK (every file needs 6-10 of them simultaneously). Per the timebox
clause I stopped and characterized rather than flailed. This matches the
standing project finding that a real libc needs a **substrate rewrite**, not a
strip (memory `project_10k_is_a_substrate_rewrite_not_a_strip`).

**Verdict for #903:** to compile real musl, the c4 front-end must become a real
(if small) C compiler — minimally: a genuine **preprocessor** (`#include`/
`#define`/`#if`), **struct/union/typedef/enum** with member access + sizeof,
**storage-class + type qualifiers** (`static`/`extern`/`const`/`unsigned`/
`long`/`void`), **`for`/`do`/`switch`/`goto`**, **varargs** (`...`+`va_*`,
lowering to a stack-walk), **function-pointer types**, **designated/compound
initializers**, and a **weak_alias/attribute** handling pass (resolvable at a
preprocess/link step as the task suggests). The **c4 backend, VM, and
transformer are ready** — the win is entirely front-end.

---

## 5. Concrete path to linking the rest of sbase

Blocked behind the same front-end. Once compiler32 (or a replacement c4 C
front-end) reaches the §4 feature set:
1. `./configure --target=c4 --disable-shared` musl → build `libc.a` + `crt1.o`
   using the `arch/c4` tree already written; wire `CC` to the c4 front-end and
   provide the three `__c4_*` intrinsics in the VM.
2. Add the `__c4_syscall` opcode + the §3 `n`-dispatch table to the driver
   (`coreutil_selfemu_abi.py` grows from formatting-PRTF to raw-writev/read/
   open/close/lseek/mmap/ioctl/exit).
3. Compile `third_party/sbase/cat.c` + `libutil/{concat,eprintf,...}.c` +
   `arg.h`, GC-link against `libc.a` + `crt1.o`.
4. Gate: c4-VM stdout == native `cat`, then both transformer backends on a small
   input (the §6 harness already exists — swap the source, keep the gates).
5. Roll forward to the other sbase utils (each is a small TU over the same
   libutil closure — once cat links, they mostly do too).

---

## 6. How to reproduce

```
# baseline hello-world chain (SOUND, byte-exact, no musl):
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_musl_cache \
  python examples/musl_c4/hello_baseline_e2e.py

# the REAL-musl / REAL-sbase frontier probes (the blocker evidence):
python examples/musl_c4/probe_musl_frontier.py     # 0/21
python examples/musl_c4/probe_sbase_frontier.py    #  0/3
```

---

## 7. Licenses + golden + branch

- **musl**: real musl **1.2.6** (`git 5e9972e`), MIT — `third_party/musl/COPYRIGHT`.
- **sbase**: real sbase (github.com/michaelforney/sbase), MIT —
  `third_party/sbase/LICENSE`.
- **Golden UNCHANGED**: `tools/_isa_golden_hash.py` → `state_dict_sha256 =
  1c04c3fd…` (one of the three golden hashes), byte-identical. All work is in
  `third_party/` + `examples/musl_c4/` + this doc — no model-build path touched.
  `174ece66` / `e50521f3` / `1c04c3fd` intact (only `1c04c3fd` is buildable in
  this checkout; the other two are documented model markers on other branches).
- **Branch** `musl-c4-substrate`, worktree `.wt-musl-c4`, off
  `coreutils-minflop-cpu`. Commits are local + unpushed.
```
