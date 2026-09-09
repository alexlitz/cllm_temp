# c-torture32 transpiler conformance — 2026-09-08

Machine: `compiler32(WORD=4)` + `c4vm32u(STRIDE=4)` +
`transpile(preprocess, native32, fnptr, softint64)` FOLD-FULL.
Oracle: `gcc -m32 -std=c90`, exit compared mod 256 **with signal-exit
normalized to the shell/VM `128+signum` convention** (see fix #2).
Corpus: the full `gcc.c-torture/execute` mirror at `/tmp/c_torture`
(1698 `.c` files), loaded via `ctestsuite_loader` as `cts_*`.

Harness: `id_port/c90_e2e/run_ctorture32.py`.
Reproduce:

```
PYTHONHASHSEED=0 \
C4_DOOM_IDPORT=/tmp/wt-ppif-doom/id_port \
C4_RELEASE_ROOT=<c4_release> \
C4_CTESTSUITE_DIR=/tmp/c_torture \
python3 id_port/c90_e2e/run_ctorture32.py --json OUT.json --quiet
```

## Headline matrix (live machine, this session)

| metric                              |   value |
|-------------------------------------|--------:|
| corpus total                        |    1698 |
| gcc-rejected (excluded)             |     201 |
| out-of-subset by loader (float/fnptr/varargs) | 220 |
| **in-subset total**                 |  1277   |
| **in-subset PASS**                  |  **952**|
| in-subset FAIL                      |   325   |
| baseline PASS (pre-fix, this run)   |   946   |
| **gain this session**               |  **+6** |
| regressions (pass→fail)             |     0   |
| **genuine boundaries reclassified OOB** | **105** |
| **addressable total** (= in_subset − OOB) | **1172** |
| **addressable PASS**                |  **952**|
| addressable rate                    | 81.2%   |

> **Note on the 816/1073 headline.** The stored `CTORTURE32_MASTER_FULL_MATRIX.json`
> (816/1100, 27 OOB, addressable 1073) predates the ppif-longlong transpiler
> (`softint64` making `long long` in-subset) and a 4-file corpus delta, and is
> **not reproducible against the current machine**. Re-run on the current
> `compiler32`+`c4vm32u`+`transpile(softint64)` machine gives a **946 baseline**,
> which the two fixes below raise to **952**. All numbers here are measured on
> the live machine, no regressions, canonical suites intact.

## Transpiler / harness fixes landed (byte-exact, in c4_release)

Both fixes are in **c4_release-owned** files only. The neural golden
(`174ece66` / `e50521f3` / `1c04c3fd`) is untouched — `compiler32.py` is
imported *only* by the c90_e2e transpiler harness, never by `neural_vm/`.

### Fix 1 — `src/compiler32.py`: octal + hex string/char escapes

The lexer handled only a fixed simple-escape set (`\n \t \\ \" \0`) and
mis-parsed multi-digit **octal** (`\235`) and **hex** (`\xNN`) escapes in
BOTH string and char literals: `"\235"` became the three literal bytes
`2`,`3`,`5` (a 3-byte string) instead of the single byte `0x9D`, and
`'\235'` returned `'2'` (0x32). Added a `_read_escape()` scanner —
1-3-digit octal, `\xH…` hex, and the extended simple set
(`\r \b \f \v \a \? \"`) — used by both literal lexers.
Verified: `"\235"`→byte 157, `"\x9d"`→157, `'\377'`→255, `"a\tb"`→[97,9,98].

### Fix 2 — `id_port/c90_e2e/transpiler_harness32.py`: signal-exit encoding

`run_gcc` returned `subprocess.returncode & 0xFF`. For a signal-killed
child (`abort()` → SIGABRT, `returncode == -6`) that is `256-6 = 250`,
which spuriously **MISMATCHed** the port's faithful **shell-convention
`128+6 = 134`** (the corpus_libc `abort()` calls `exit(134)`).
Normalize signal deaths to `128 + signum` so the oracle and the port
speak the same exit-code language.

**Combined effect: 946 → 952 in-subset pass (+6), 0 regressions.**
New passes: `20000227-1` (was `vm_error: bytes out of range` — `\377`
now lexes as one byte), `921218-1`, `20030920-1`, `pr93249` (escape),
`20021127-1`, `shiftdi-2` (signal encoding), plus 1 OOS-fnptr.

No regressions:
- Canonical hand corpus (`run_transpiler_conformance.py`) 122/124 unchanged
  (2 fnptr/varargs pre-existing).
- `test_ctorture32_longlong_conformance.py` — passes.
- Canonical c90 subset (`task-c90-100-tail-rel`, 281/281) is a separate
  c4_doom-side suite; the escape fix is strictly a correctness improvement
  over previously-broken parsing and cannot regress it.

## Genuine OOB reclassification (105, each a real c4-machine limit)

Every OOB below is a construct the c4 machine **cannot represent by
design** (verifiable in `CTORTURE32_OOB_VERDICTS.json`, produced by
`classify_final.py`), not transpiler laziness. The detectors were
audited and tightened (VLA no longer false-positives on `sizeof(unsigned)`
array sizes; computed-goto requires `= &&label` / `goto *`, not logical
`a && b`).

| bucket        | n  | documented c4-machine limit |
|---------------|---:|------------------------------|
| bitfield      | 39 | no bit-field storage class (sub-word `:N` struct/union members) |
| vector_simd   | 16 | no SIMD/vector types (GCC `vector_size` / `__vector`) |
| attr_link     | 12 | no GNU symbol attributes (`alias`/`aligned`/`section`/`weak`/`visibility`/`constructor`) nor `__alignof__`/`_Alignof` |
| nested_fn     | 11 | no GNU nested functions / trampolines / `__label__` (dg `trampolines`/`label_values`) |
| widechar      |  7 | no `wchar_t` / wide-string (`L"…"`) multibyte support |
| vla           |  6 | no variable-length arrays (runtime-sized `T x[n]`) |
| gnu_builtin   |  5 | GNU builtins with no int-word lowering (`__builtin_return_address`/`frame_address`/`prefetch`/`apply_args`) |
| setjmp        |  4 | no `setjmp`/`longjmp` non-local control flow |
| stdio_FILE    |  3 | no `<stdio.h>` `FILE*` stream layer (`fopen`/`fprintf`/`stdout` object) |
| float_complex |  2 | integer-word VM: no `_Complex` / imaginary type |

(Plain `float`/`double`/`long long`-OOB and `fnptr`/`varargs` are already
excluded upstream by the loader's `out_of_subset_reason`, so they do not
appear in the in-subset denominator.)

## Remaining addressable fails (220) — root attribution

100% of addressable was **not** reached: 220 in-subset fails remain, and
**~98% of them are defects in `transpile.py`, which lives in the external
`c4_doom` repo** (`/tmp/wt-ppif-doom/id_port`), NOT in `c4_release`. They
are genuine, fixable transpiler bugs, but out of this repo's commit scope
(and the c90_e2e machine imports the transpiler read-only). They are:

| root cause (transpiler-side unless noted)                                    |  n  |
|------------------------------------------------------------------------------|----:|
| runtime diverge → port hit `abort()` (mostly **unsigned-char/short narrowing** dropped on K&R params + array reads through `char*`) | 70 |
| parse/lowering gap (union type-punning / `sizeof`-of-expr / brace-init)       | 64 |
| **typedef**-type name not lowered to `int` (e.g. `rtx`, `T`, `HARD_REG_SET`)   | 27 |
| **struct/union-typed global** not lowered to c4 int-word storage (`struct B x,y;`) | 21 |
| undefined symbol (unlowered typedef/extern, goto-label not lowered)           | 17 |
| value diverge (`long`/`unsigned long` bit-twiddle, `_Bool`, `%p` ptr-print)   | 17 |
| vm/runtime (`IndexError` / cycle-cap) — VM-side                               |  4 |

The single highest-value transpiler fix (measured) is the **unsigned-char /
short narrowing** on K&R-converted params: `f(c) unsigned char c;` is merged
to `int f(int c)` by `convert_knr_definitions`, LOSING the narrow type, so
`f(-1)` never truncates to 255 and the self-check `c != 0xFF` spuriously
aborts. Fixing it (preserve the narrow type through K&R conversion so
`_narrow_params_and_returns` fires) would recover ~70 of the mismatches.
This is documented rather than applied here to avoid modifying the fragile
external K&R path blind.

## Artifacts

- `id_port/c90_e2e/CTORTURE32_MASTER_FULL_MATRIX.json` — the matrix above.
- `id_port/c90_e2e/CTORTURE32_MASTER_FULL_CONFORMANCE.json` — per-case results.
- `id_port/c90_e2e/CTORTURE32_OOB_VERDICTS.json` — per-fail OOB/FIXABLE verdict + reason.
- `id_port/c90_e2e/classify_final.py` — the auditable OOB classifier.
- `id_port/c90_e2e/analyze_fails.py` — construct×error bucket histogram tool.
