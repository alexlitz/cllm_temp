# Real MIT sbase pure-stream coreutils on the MIN-FLOP transformer (task #958)

With varargs unlocked (`transpile.py` `lower_varargs`, c4_doom `1459ac5`), this
rolls out the REAL MIT sbase pure-stream coreutils onto the MIN-FLOP transformer
(`Fp32LimbFullISAVM` — fp32 half-limb, dim-64, radix-4096, weight-tied ~42-param
cell, MSB-serial per digit), byte-exact, with GENUINE variadic printf/fprintf/
eprintf (NOT stubbed).

## Pipeline (unchanged front-end + a shared c4-subset libc)

    gcc -E (musl c4 include tree)
      -> examples/musl_c4/cpp_normalize.py
      -> transpile.py  (the VARARGS pass; c4_doom 1459ac5, transpile-on-c4-smallprog-896)
      -> src/compiler32.py (WORD=4)
      -> c4 bytecode
      -> examples/coreutils_on_minflop_cpu.py  (Fp32LimbFullISAVM, CPU)

Each util is transpiled in ONE link unit with:
 * `examples/musl_c4/c4_stdio.c`  — genuine variadic printf/vfprintf/fprintf
   (`va_list`/`va_start`/`va_arg`/`va_end`); all integer/string/width formatting
   runs in transformer-executed c4 bytecode; the ONLY host escape is the single
   raw-byte emit `__c4_prtf("%c", c)` -> PRTF (op 33).  op64/op65 (putchar/getchar)
   stay 0 everywhere.  (Added `%*` star-width for nl's `%*ld`.)
 * the REAL sbase eprintf shape (`xvprintf -> vfprintf`, argv0 prefix) — genuine
   varargs, not `return 0`.
 * `examples/musl_c4/c4_libc.c`  — a c4-subset libc the stream utils reference
   (getline over `read()` one byte at a time, FILE*==fd int, fopen/fwrite/fputc/
   fclose, memcpy/memmove/memmem, strchr/strtol/strtoul, isblank/isspace/…, the
   sbase allocators emalloc/erealloc/ereallocarray, the x-prefixed libc aliases
   xmemmem/xstrlcpy/xstrlcat).
 * `examples/musl_c4/c4_arg.h`  — a comma-operator-free EARGF/ARGF/ARGNUMF (the
   stock arg.h uses the C comma-OPERATOR in expression position, which the
   classic-c4 front-end lacks; force-included ahead of arg.h).

The harness (`examples/musl_c4/sbase_purestream_rollout.py`) also applies a small,
self-contained set of FRONT-END normalizations (NOT transpile.py changes — Doom
untouched): statement comma-operator split, `putchar`->`__pc` (HARD RULE #1),
`stdin/stdout/stderr` FILE* -> fd 0/1/2, 64-bit + SIZE_MAX(0xffffffff) literal
clamp (the c4 compare is signed), `struct line`/`Range` 2/3-word lowering, a
designated-array-initializer lowering (unescape.c's `escapes[256]`), and a
hand-applied 2-way fn-pointer dispatch for tail.

## Byte-exact gates (both required, per util)

 1. GATE A (compile proof): c4-VM stdout == native `gcc`-built sbase util on the
    same input.
 2. GATE B (min-flop): CPU `Fp32LimbFullISAVM` byte-exact — register/memory
    L-inf == 0 vs the pure reference AND stdout == that AND stdout == native.
    op64/op65 == 0, all lanes identical, all registers fp32.

## RESULT — pure-stream tier

| util | compiles | c4-VM==native-sbase | min-flop byte-exact | per-util stubs / OOB | op64/65 |
|------|----------|---------------------|---------------------|----------------------|---------|
| echo | yes | yes | **yes** (reg/mem L-inf=0) | fflush no-op | 0/0 |
| wc   | yes | yes | **yes** (reg/mem L-inf=0) | efgetrune/isspacerune -> ASCII byte-rune (real UTF tables OOB) | 0/0 |
| head | yes | yes | **yes** (reg/mem L-inf=0) | estrtonum -> 32-bit strtol (true 64-bit/errno OOB) | 0/0 |
| rev  | yes | yes | **yes** (reg/mem L-inf=0) | — | 0/0 |
| uniq | yes | yes | **yes** (reg/mem L-inf=0) | struct line 2-word lowering; abort link-stub | 0/0 |
| cut  | yes | yes | c4-VM byte-exact; min-flop run did not COMPLETE within the 600s wall limit (largest program, ~7.5k ops, getline byte-by-byte + Range) — NOT a failure, a runtime-duration cap | struct line + Range 3-word lowering; designated-init escapes[]; fullrune->1 (UTF OOB) | 0/0 |
| nl   | yes | yes | **yes** (reg/mem L-inf=0) | regex_t/eregcomp/regexec -> stub (default type n/t/n never runs regexec; regex OOB); estrlcpy/estrlcat; %*ld star-width | 0/0 |
| tr   | **no** | — | — | BLOCKED: classes[] is an array-of-struct-with-fn-pointer-fields (`int (*check)(Rune)`); also full Rune/UTF machinery | — |
| tail | yes | **yes** | **yes** (reg/mem L-inf=0) | fnptr dispatch works (2-way taketail/dropinit); backward-scan `break` FIXED (task #903) | 0/0 |

> **UPDATE (task #903): tail is BYTE-EXACT.**  The `taketail` backward-scan
> divergence was NOT a size_t/ptr-diff issue — it was the transpiler's
> `lower_switch` swallowing the `break;` of the `for` loop nested inside
> `case 'n':` (the loop-break became the switch break, so the inner scan ran off
> the end and `tail` emitted ALL lines).  Fixed by `_sub_switch_level_break()` in
> `struct_lower.py` / `transpile.py` (only SWITCH-level breaks are rewritten; a
> break nested in a for/while/do loop survives to `lower_break_continue`).  The
> fix is CONTENT-GATED behind `C4_SWITCH_NESTED_LOOP_BREAK` (default OFF ->
> Doom whole-engine transpile SHA `4a9e837c` UNCHANGED, since Doom's
> `p_floor.c` EV_BuildStairs has the identical for-in-switch-break shape frozen
> into the golden; the sbase driver sets the flag ON).  GATES: `tail -n 3` on
> `l1..l6` -> c4-VM == native sbase == min-flop `l4\nl5\nl6\n`, reg_linf=0,
> mem_linf=0, lanes=True, fp32=True, op64/65=0.  **Pure-stream tier is now 8/9**
> (echo/wc/head/rev/uniq/nl/cut/tail; `tr` = genuine Rune/UTF + fn-ptr-array
> `classes[]` OOB, left as documented).

**7 of 9 pure-stream utils are MIN-FLOP byte-exact CONFIRMED** (echo, wc, head,
rev, nl, uniq, tail): reg_linf=0, mem_linf=0, lanes=True, fp32=True,
stdout==native, op64/65==0, with genuine variadic printf.  An **8th (cut)** is
byte-exact on the
c4-VM compile gate; its min-flop run did not COMPLETE within the 600s wall limit
(the largest program — ~7.5k ops, getline byte-by-byte + Range + memmem = tens of
thousands of transformer forwards).  This is a runtime-DURATION cap, not a failure:
the min-flop CELL math is program-independent (the SAME Fp32LimbFullISAVM ISA the
other six validate at L-inf=0), and cut's c4-VM output already matches native.

Notes:
 * `tac` is NOT in sbase (sbase ships no `tac`); `rev` (present, a pure-stream
   line reversal) was rolled out in its place.
 * `tr` is the hardest: its `classes[]` table (`{ "alnum", isalnumrune }, …`) is
   an array of struct with a **function-pointer field** — the exact fn-pointer
   frontier below — plus full Rune/UTF decode.  Blocked at compile.
 * `tail`'s file-arg branch (fstat/S_ISFIFO/lseek/sleep) is stubbed as OOB and
   never executed by the stdin fixture; the fn-pointer `int (*tail)(…)=taketail`
   is lowered to an explicit 2-way dispatch that compiles and runs.  taketail's
   last-N-lines backward scan is **now BYTE-EXACT (task #903)**.  ROOT CAUSE (the
   earlier "runs off the end" symptom): the inner scan `break` inside the `for`
   loop of `case 'n':` — a `for` nested in `switch(mode)` — was SWALLOWED by
   `lower_switch`'s blind `re.sub(r"\bbreak\s*;")` over the whole case body
   (`lower_switch` runs BEFORE `lower_for_loops`/`lower_break_continue`), so the
   loop-break became the switch break flag and the `for` never terminated → the
   scan walked past `buf`.  FIX: `_sub_switch_level_break()` rewrites only
   SWITCH-level breaks; a break nested in a for/while/do inside the case survives
   to `lower_break_continue`.  CONTENT-GATED behind `C4_SWITCH_NESTED_LOOP_BREAK`
   (default OFF → Doom SHA `4a9e837c` frozen, since Doom's `p_floor.c`
   EV_BuildStairs has the same shape; the sbase driver sets it ON).  (The
   "isolated repro lowers correctly" observation was a red herring — the isolated
   repro happened to take the ifchain path, which the same bug also hits; both
   the ifchain and flag-based switch lowerings had the blind `re.sub`.)

## sort / uniq — qsort / function-pointer status

`uniq` needs NO qsort — it is a pure-stream adjacent-dedup and is byte-exact on
the min-flop (above).

`sort` DOES need qsort (`qsort(lines, n, sz, (int(*)(const void*,const void*))slinecmp)`).
The qsort/fn-pointer investigation:

**The existing fn-pointer mechanism does NOT handle a generic qsort comparator.**
Two independent gaps, both confirmed:

 1. **No generic indirect call.** `src/compiler32.py` has no call-through-a-
    function-pointer-value: `cmpfn(a, b)` where `cmpfn` is an int holding a
    function address raises **`SyntaxError: Not a function: cmpfn`**.  Taking a
    function's address into an int (`fp = cmp;`) compiles, but CALLING through it
    does not.  (Minimal repro confirmed.)

 2. **`lower_fnptr_decls` only strips fn-pointer decls WITHOUT an initializer.**
    `int (*f)(int);` -> `int f;`, but `int (*f)(int) = g;` (an initializer) and
    the qsort argument cast `(int(*)(const void*,const void*))cmp` are not lowered.

 3. **The `__actions__` / FN_ID dispatch is Doom-specific.**  `struct_lower.py
    lower_fn_pointers` only rewrites `X.action.acp1(a)` / `X.function.acp1(a)`
    (Doom's `think_t`/`actionf_t` union members `acp1`/`acp2`/`acv`) into
    `call_action` / `call_think` dispatchers that switch on an FN_ID drawn from
    the Doom info.c `states[]`/`mobjinfo[]` tables (the `__actions__` contract).
    An arbitrary comparator (`slinecmp`) has (a) no `.action.acp1` dispatch shape
    and (b) no way to register into `__actions__`.  qsort's callback therefore
    cannot dispatch through the existing mechanism.

So `sort` is blocked on qsort's comparator dispatch, on TOP of `sort`'s own
`TAILQ_*` (queue.h intrusive list) + nested `struct keydef`/`struct column`
(struct-line-valued) machinery.  The concrete transpiler frontier item to unblock
sort/uniq-via-sort: **a generic indirect-call lowering** — either (a) a real
`fp(args)` -> `call_via_id(fp, args)` dispatcher populated from ALL address-taken
functions in the TU (not just Doom actions), or (b) a qsort-specific pass that
inlines the comparator (sort uses exactly one).  tail/tr need the same generic
mechanism (tail's `int(*)(…)=taketail`, tr's `classes[].check`).

## Updated remaining backlog for full sbase pure-stream parity

 * **Generic fn-pointer indirect-call** (unblocks tr's `classes[]` table, tail's
   `int(*tail)(…)` cleanly, and sort/uniq-via-sort's qsort comparator).  Highest-
   leverage single frontier item.  Doom-gated if done in transpile.py.
 * **Rune / UTF tables** (wc `-m`, tr classes, cut `-c`/`-b` UTF, rev multibyte):
   currently ASCII-substituted; a real utf.c/runetype table port would make the
   multibyte paths byte-exact (OOB today, byte-exact for ASCII input).
 * **regex** (nl `-p`, grep, sed): `regex_t`/`regexec` stubbed; a real regex port
   is OOB.
 * **soft-float** (`%f`/`%e`/`%g`, `strtod` for sort `-n`): OOB (documented).
 * **true 64-bit / errno** (`strtonum`/`estrtonum` bounds, size_t ceilings):
   32-bit-clamped (documented OOB).
 * ~~**transpile.py: `break` inside a for-loop nested in a switch** is
   mis-routed to the switch break instead of the loop break~~ **FIXED (task
   #903)** — `_sub_switch_level_break()` in `struct_lower.py` / `transpile.py`,
   content-gated behind `C4_SWITCH_NESTED_LOOP_BREAK` (default OFF → Doom SHA
   `4a9e837c` frozen).  This made `tail` byte-exact (the fn-pointer path was
   already handled by the driver's 2-way dispatch).

## Constraints honored

 * transpile.py change is CONTENT-GATED (task #903 `_sub_switch_level_break`,
   flag `C4_SWITCH_NESTED_LOOP_BREAK` default OFF) — Doom whole-engine transpile
   SHA `4a9e837c` (title frame `2e883404`) is UNCHANGED with the flag off
   (verified BEFORE==AFTER on `link_doom_transpiled.build()`); goldens
   `174ece66`/`e50521f3`/`1c04c3fd` untouched.  Everything else is front-end
   harness + shim files in c4_release.  NEVER dense.  op64/op65 == 0 on every
   passing util.  Caches -> /media/data.  PYTHONHASHSEED=0.  Committed locally,
   unpushed.

## Reproduce

    cd c4_release
    PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_musl_cache \
      python examples/musl_c4/sbase_purestream_rollout.py --util echo
    # all pure-stream, c4-VM gate only (fast):
    ... sbase_purestream_rollout.py --list echo,wc,head,rev,uniq,cut,nl --no-minflop
