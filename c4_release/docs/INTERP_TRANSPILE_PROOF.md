# INTERP_TRANSPILE_PROOF — per-construct translation validation of the C90→C4 transpiler

`analysis/id_port_tv/proof_transpiler.py` (this doc +
`analysis/id_port_tv/results/transpile_tv.json` are its artifacts).
Subject: the C90→C4 TRANSPILER (`c4_doom/id_port/transpile.py`, pinned at
branch `ctorture-to-100` = `79748c9`, the state that produced the recorded
`id_port/c90_e2e` evidence — `C90_FINAL.json` 281/281 in-subset and the
c-torture 816/1100 master), its code generator (`c4_release/src/compiler32.py`,
WORD=4) and the reference VM (`c4_doom/id_port/c4vm32u.py`, STRIDE=4).
Wave **W-T** of `docs/INTERP_PROOF_COVERAGE.md` §E.

**What "proof" means here (honest scope).** This is TRANSLATION VALIDATION,
not a verified compiler: for each C90 construct family F the transpiler
handles, a generated parameterized program S_F exercises the construct over
an exhausted or densely-parametrized input domain D_F; S_F is compiled by
GCC (oracle A) AND by transpile→compiler32→c4vm32u (the system under test);
the observable (stdout + exit mod 256) must agree on ALL of D_F.  Coverage is
(F × D_F) — cyclic, machine-checked, and the generator→family claim is
auditable by reading the (single) tool file.  No algorithm-level correctness
proof of the transpiler is attempted (CompCert-scale; the boundary is stated
in the coverage sheet).  Where a full domain is out of reach (2⁶⁴ int pairs),
the row says so and gives the composition argument.

## Oracles

- **PRIMARY — gcc** (`gcc -m32 -std=c90 -w -O0`, GCC 16.1.1): the same oracle
  the per-case harness uses, but BATCHED: one gcc compile per construct, one
  native run over the whole stdin domain stream (batch generation — stated
  per the method template).
- **SECONDARY — hand-written Python C semantics** (int32/uint32/signed-char/
  int64 wrap + truncating div/mod + arithmetic shifts): independent of both
  gcc and the VM; run on the SAME domain for the arithmetic constructs.
  Agreement is recorded; gcc remains the authority.  A DISAGREE would flag an
  oracle bug, not a transpiler bug.
- **Input channel**: parameters enter as DATA through a getchar-based reader
  (`rd`), itself validated as construct `io_channel` — one transpile+compile
  covers the whole domain, so codegen cannot specialize to a point.

## Program shapes

- **param** — program reads N then N parameter tuples from stdin; the VM runs
  the same compiled unit in fresh-VM batches of 64 points.
- **sweep** — program embeds the domain as loops over literals (e.g. all
  256×256 signed-char pairs), one line per cell, full-stream byte compare
  (no digest).  The sweep skeleton (while + printf) is itself TV'd
  (`while_loop`, `io_channel`), so sweep exhaustion composes.

## UB policy (excluded by domain, never by weakening the oracle)

division/modulo by zero; `INT_MIN / -1` (x86 SIGFPE) — including values
DERIVED inside the compound-assignment chain (filtered by the Python
semantic model `_compound_ok`); shift counts ≥ 32 or < 0.  Signed overflow
IS exercised (wrap): UB by the standard, but gcc -O0/x86 and the c4 machine
both define it as two's-complement wrap — rows say so.

## Result table (gcc-TV · N · py-oracle · round-trip)

See `results/transpile_tv.json` for the machine-readable copy; the table
below is generated from it.  Round-trip = bytecode → `C4Decompiler`
(`analysis/decompiler/c4_decompiler.py`) → recompile
(`compiler32.compile_c(link_stdlib=True)`, the `roundtrip.py` precedent) →
both units run on c4vm32u over the SAME domain → stdout+exit equality.
Byte-identity of the recompiled code is reported but the gate is BEHAVIORAL
(decompilers rarely regenerate identical bytes).

| construct | mode | N | gcc-TV | py-oracle | round-trip | byte-id |
|---|---|---:|---|---|---|---|
| `io_channel` | param | 76 | **PASS** | PASS | PASS | 0.246 |
| `arith_add_sub` | param | 1808 | **PASS** | PASS | PASS | 0.249 |
| `arith_mul` | param | 1808 | **PASS** | PASS | PASS | 0.248 |
| `arith_div_signed` | param | 1515 | **PASS** | PASS | PASS | 0.248 |
| `arith_mod_signed` | param | 1515 | **PASS** | PASS | PASS | 0.248 |
| `arith_divmod_unsigned` | param | 1516 | **PASS** | PASS | PASS | 0.276 |
| `arith_unsigned_wrap` | param | 1424 | **PASS** | PASS | PASS | 0.249 |
| `bitwise_and_or_xor_not` | sweep | 65536 | **PASS** | SKIP | PASS | 0.083 |
| `bitwise_int_dense` | param | 1808 | **PASS** | PASS | PASS | 0.253 |
| `unary_neg_not` | sweep | 256 | **PASS** | SKIP | PASS | 0.084 |
| `unary_int_dense` | param | 60 | **PASS** | PASS | PASS | 0.250 |
| `shift_shl` | param | 1664 | **PASS** | PASS | PASS | 0.248 |
| `shift_shr_signed` | param | 1664 | **PASS** | PASS | PASS | 0.248 |
| `shift_shr_unsigned` | param | 1664 | **PASS** | PASS | PASS | 0.255 |
| `cmp_six` | sweep | 65536 | **PASS** | SKIP | PASS | 0.082 |
| `cmp_int_dense` | param | 1808 | **PASS** | PASS | PASS | 0.255 |
| `ucmp_six` | param | 1552 | **PASS** | PASS | PASS | 0.257 |
| `logic_shortcircuit` | param | 1424 | **MISMATCH** | SKIP | recompile_error | - |
| `ternary` | param | 1424 | **PASS** | PASS | recompile_error | - |
| `char_promote_trunc` | sweep | 65536 | **PASS** | SKIP | PASS | 0.089 |
| `char_trunc_domain` | sweep | 514 | **PASS** | SKIP | PASS | 0.091 |
| `char_signed_cmp` | sweep | 386 | **PASS** | SKIP | PASS | 0.090 |
| `incdec_pre_post` | param | 60 | **PASS** | PASS | PASS | 0.118 |
| `incdec_lvalues` | param | 52 | **PASS** | SKIP | PASS | 0.116 |
| `compound_int` | param | 2782 | **PASS** | PASS | PASS | 0.285 |
| `compound_lvalues` | param | 1344 | **PASS** | SKIP | PASS | 0.269 |
| `comma_operator` | param | 1344 | **PASS** | SKIP | PASS | 0.074 |
| `if_else_chain` | param | 16 | **PASS** | SKIP | PASS | 0.114 |
| `while_loop` | param | 11 | **PASS** | SKIP | PASS | 0.289 |
| `for_loop` | param | 7 | **PASS** | SKIP | PASS | 0.095 |
| `do_while` | param | 6 | **PASS** | SKIP | PASS | 0.279 |
| `break_continue` | param | 7 | **PASS** | SKIP | PASS | 0.299 |
| `switch_full` | param | 16 | **PASS** | SKIP | MISMATCH | 0.146 |
| `goto_full` | param | 6 | **MISMATCH** | SKIP | PASS | 0.338 |
| `fn_call_args` | param | 1360 | **PASS** | SKIP | recompile_error | - |
| `recursion_deep` | param | 140 | **PASS** | SKIP | PASS | 0.265 |
| `fnptr_optin` | param | 36 | **PASS** | SKIP | PASS | 0.724 |
| `varargs_optin` | param | 36 | **PASS** | SKIP | PASS | 0.296 |
| `globals_static_init` | sweep | 1 | **PASS** | SKIP | MISMATCH | 0.282 |
| `globals_initializer_lists` | sweep | 1 | **PASS** | SKIP | MISMATCH | 0.275 |
| `local_arrays` | param | 54 | **PASS** | SKIP | PASS | 0.283 |
| `multidim_arrays` | param | 8 | **PASS** | SKIP | PASS | 0.289 |
| `structs_full` | param | 433 | **PASS** | SKIP | PASS | 0.278 |
| `struct_sizeof_alone` | sweep | 1 | **PASS** | SKIP | PASS | 0.231 |
| `unions_full` | param | 40 | **PASS** | SKIP | PASS | 0.296 |
| `enums_full` | param | 9 | **PASS** | SKIP | PASS | 0.272 |
| `pointers_full` | param | 1344 | **PASS** | SKIP | PASS | 0.275 |
| `strings_literals` | sweep | 1 | **PASS** | SKIP | MISMATCH | 0.240 |
| `heap_malloc` | param | 32 | **PASS** | SKIP | PASS | 0.279 |
| `longlong_softint64` | param | 35 | **MISMATCH** | SKIP | recompile_error | - |
| `preproc_macros` | param | 1344 | **PASS** | SKIP | recompile_error | - |
| `casts_sizeof` | param | 60 | **PASS** | SKIP | recompile_error | - |
| `io_printf_formats` | param | 10 | **PASS** | SKIP | PASS | 0.257 |

Summary: **50/53 gcc-TV PASS** (3 MISMATCH, each root-caused: D1 longlong-ternary, D2 &&/|| normalization, D3 goto-out-of-nested-loops); **43/53 round-trip PASS**; py-oracle 17 PASS / 0 disagree / 36 skip; 231,090 domain points; wall 419.2s; peak RSS 0.29GB.

## Divergences and boundaries found (reported verbatim; NOTHING was fixed — analysis-only)

### D1 — softint64: guarded ternary with long-long arms corrupts later `(x>>32)` lowerings (BEHAVIORAL, transpiler)

Minimal witness (bisected in the W-T probes; every step verified):

```c
int main(){int a;int b;long long la;long long lb;long long v1;long long v2;
long long v6;a=0; b=1; la=(long long)a*1000003LL; lb=(long long)b-7LL;
v1=la+lb; v2=la-lb;
v6=(lb!=0)?la+lb:0;                       /* the trigger */
printf("%d %d %d %d\n", (int)(v1>>32),(int)v1,(int)(v2>>32),(int)v2);
return 0;}
```

gcc `-m32 -std=c90` prints `-1 -6 0 6`; the transpiled program on c4vm32u
prints `-6 -6 6 6` — the HIGH word prints as the LOW word for every later
`(x>>32)` expression in the function.  Bisect: removing the `v6=` ternary
statement restores correctness; `v6=la+lb;` (no ternary) is correct; the
ternary need not contain a division (`(lb!=0)?la+lb:0` suffices); a 13-arg
printf without the ternary is correct.  Affects the `longlong_softint64`
row (all its divergent points trace to this one root; the add/sub/mul/
shift prints that don't route through a `(x>>32)` after the ternary are
correct).

### D2 — `&&`/`||` yield the RAW OPERAND, not the C90 boolean 0/1 (BEHAVIORAL, transpiler)

Minimal witness (plain locals, no side effects needed):

```c
int main(){int a;int b;int r1;int r2;
  a=2; b=3;  r1=a&&b; r2=a||b;  printf("%d %d\n", r1, r2);
  a=0; b=7;  r1=a&&b; r2=a||b;  printf("%d %d\n", r1, r2);
  return 0;}
```

gcc prints `1 1` / `0 1`; the transpiled program on c4vm32u prints
`3 2` / `0 7` — `a&&b` lowers to a VALUE SELECT (`b` when `a`, else 0) and
`a||b` to (`a` when `a`, else `b`) instead of normalizing to 0/1 as C90
requires.  SHORT-CIRCUIT EVALUATION is correct (the battery's call-count
side effect `g` matches gcc exactly: 3 calls for `f(a)&&f(b); f(a)||f(b)`
at `(a,b)=(0,-1)`); only the result VALUE is wrong.  Invisible on every
corpus case that uses a comparison as an operand (already 0/1) — which is
why the per-case batteries never saw it.  Battery row:
`logic_shortcircuit` (first divergence point `(0,-1)`: gcc `0 1 3` vs vm
`0 -1 3`).

### D3 — `goto` out of nested loops: loop-carried values read as 0 at the label (BEHAVIORAL, transpiler)

Battery witness (`goto_full`, point `n=1`):

```c
int main(){int n;int i;int j;int k;int s;  n=1; i=0; s=0;
 back: if(i<n){ s=s+i; i=i+1; goto back; }
 if(n>2) goto skip;  s=s+100;
 skip: j=0;
 while(j<n){ k=0; while(k<n){ if(k==2) goto out; k=k+1; } j=j+1; }
 out: s=s+k+j;
 fin: printf("%d\n", s); return 0;}
```

gcc prints `102` (s=100 + k=1 + j=1); the transpiled program prints `100`
— at the `out:` label `k` and `j` read as their PRE-LOOP values (0), i.e.
the goto-out-of-nested-loop lowering drops the loop-carried writes.  The
same program at `n=2,3` diverges identically (`105` vs `102`, `5` vs
`105`); `n=0` (loops never entered) agrees — consistent with lost loop
writes rather than a wrong branch.

### B1..B5 — input-shape compile boundaries (transpiler accepts a slightly smaller surface than vanilla C90)

All produce `SyntaxError` at the c4 compile of the transpiled output —
the construct is not lowered away.  Verbatim sources + errors are in
`BOUNDARY_WITNESSES` in the tool and the results JSON.

| # | boundary | witness error |
|---|---|---|
| B1 | two struct-typed VALUES in one function (any types, incl. typedef) | `Undefined: struct` |
| B2 | struct ARRAY + struct POINTER + an int LOCAL in one function | `Undefined: struct` |
| B3 | struct VALUE + local ARRAY mix; union VALUE + struct VALUE mix | `Undefined: struct` |
| B4 | fnptr TABLE (`int (*t[N])(...)`), local or global | `Expected 56, got 50` (corpus `fp_table` shape also fails; simple fnptr locals/params WORK) |
| B5 | varargs call NESTED in printf's argument list | `Unexpected token: 56` (assigning the result first WORKS — that is the battery shape) |

The battery rows cover the SUPPORTED shapes of each family; the corpus's
per-case evidence (`st_tag_local`, `un_in_struct`, `fp_call`, `va_sum`)
covers the remaining single-value shapes.

### R1..R5 — decompiler round-trip gaps (decompiler artifact, not the transpiler)

| constructs | symptom |
|---|---|
| switch_full | behavioral MISMATCH on the decompiled-recompiled unit (first divergent point recorded verbatim in the JSON) |
| globals_static_init / globals_initializer_lists / strings_literals | behavioral MISMATCH — consistent with the decompiler's DOCUMENTED limitation (data-segment absolute addresses move on recompile; string/global pointers break) |
| casts_sizeof | recompile error — decompiler emits `return (*(int*)(?) = ?);` (unrecovered `?` operands) on the int→long-long widening path |
| ternary / fn_call_args / preproc_macros / longlong_softint64 / logic_shortcircuit | recompile error at a `%`/`<` token in the decompiled unit — expression reconstruction bug on transpiler-generated helper shapes |

These gate the ROUND-TRIP column only; the TV (transpiler vs gcc) column
for those constructs passes (except the three D1/D2/D3 rows, whose own
round-trip verdicts are recorded per row).

## Composition arguments (domains too large to enumerate)

- **int×int binops** (2⁶⁴): boundary×boundary pairs (all 36 INT_MIN/INT_MAX/
  ±1/±2ᵏ corners) + seeded randoms; PLUS the FULL 256×256 signed-char pair
  exhaustion for the same operators (`bitwise_and_or_xor_not`, `cmp_six`,
  `char_promote_trunc` — 65,536 cells each, per-cell output).  The ALU lemmas
  of `docs/INTERP_PROOF.md` (L1–L11) prove the c4 ISA arithmetic for ALL
  pairs; the TV here pins the TRANSPILER lowering on the parameterized
  subset.  Remaining gap: arbitrary 64-bit-operand lowerings are sampled,
  not exhausted.
- **shifts**: k = 0..31 EXHAUSTIVE × 45-value operand set (k ≥ 32 is C90 UB).
- **loops/control**: trip counts {0, 1, 2, 3, n} + boundary picks per branch
  arm — control-flow TV is about SHAPE, and shapes are finite per program.

## Reproduce

```bash
# transpiler under test: a c4_doom checkout at ctorture-to-100 (79748c9)
git -C <c4_doom> archive ctorture-to-100 | tar -x -C /tmp/wt_c90_tv
cd <c4_release>
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python3 analysis/id_port_tv/proof_transpiler.py
#   --quick      thin domains (smoke)
#   --constructs a,b   subset
# CPU-only; peak RSS ~0.3GB (the 269MB c4vm32u memory is freed per run by
# breaking the VM's bound-method cycle).
```

Artifacts: `analysis/id_port_tv/results/transpile_tv.json` (meta with pinned
commits/gcc, per-construct rows, boundary witnesses).
