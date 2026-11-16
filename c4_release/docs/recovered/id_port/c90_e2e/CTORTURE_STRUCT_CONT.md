# c-torture struct-cluster wave — checkpoint 4 (continuation) — MEASURED record

Pairs with the c4_doom `task-ct-100pct-w2b-cont` @ **8ce01eb** transpile.py fixes
(continues checkpoint 3 @ abe4e4c).  Pure ADDITION under `id_port/c90_e2e/`:
golden `174ece66` untouched, no `compiler*`/`c4vm*`/`isa`/`struct_*`/model files
changed on the release side.

Oracle: `gcc -m32 -std=c90`.  Machine: `compiler32(WORD=4)` + `c4vm32u(STRIDE=4)`
+ `transpile(preprocess,native32,fnptr)` with the wave-2 passes.  Corpus: the
1694 `gcc.c-torture/execute` programs (`/tmp/c_torture`), the same stress corpus
that surfaced the struct clusters.

## What checkpoint 4 fixed (transpile.py PRE-LOWERING — golden-safe)

All two fixes are transpile.py pre-lowering (they lower the construct BEFORE it
reaches `struct_lower.py`); `struct_lower.py` / `struct_engine.py` were NOT
touched.

1. **local struct-array aggregate init** — `lower_local_struct_values` gained an
   array-with-aggregate-init branch.  A LOCAL `struct A h[N] = {{..},{..}}` now
   lowers exactly like the GLOBAL struct-array table pass: `int *h;` +
   `malloc(SIZE*N)` + per-element `_struct_element_assigns` fills (nested /
   brace-elided / `[idx]=`-designated inits + multi-slot fields all handled).
   Fixes `pr82388`, `pr49419`, `pr70602`, `pr54985`.

2. **bare-alias pointer spacing** — new `normalize_bare_alias_ptr_spacing`:
   `ALIAS*var` / `ALIAS* var` -> `ALIAS *var` for a BARE (non-`_t`, non-tag)
   struct/union typedef alias, so `struct_lower.infer_var_types` (whose bare-alias
   branch needs a whitespace token before the star) binds the pointer and lowers
   `var->field`.  A param `int foo (S* ptr)` previously left `ptr->x` un-lowered.
   Fixes `920810-1`.

## Reclassified as a doom-byte-identity boundary (NOT transpile.py-addressable)

* **pure-pointer struct multi-declarator lists** (`struct S *p, *q;`, e.g.
  `20060412-1`).  Splitting the list to register the trailing declarator DOES fix
  the case, but it reformats Doom's `d_net.c` `ticcmd_t *src, *dest;` whitespace
  (tab collapse) -> the 62-module transpile-SHA moves.  REVERTED per the gate
  rule.  Left as an out-of-reach boundary.

## Remaining struct-cluster fails (genuine struct_engine / struct_lower boundaries)

The bulk of the remaining struct compile_errors trace to **struct_engine
contract-building gaps**, NOT transpile.py lowering — e.g. `typedef union {
char a2[8]; } aun;` and `typedef union { struct {char h,l;} b; } T;` produce an
EMPTY contract (`structs: []`), so `T u;` / `aun a;` / `u->field` never lower.
Teaching struct_engine these forms is LOAD-BEARING for both the 337-corpus
(281/281) and Doom byte-identity, so it is out of scope for a golden-safe
transpile.py wave.  A handful of remaining MISMATCHes are byte-level char/short
field-packing + unsigned-narrowing semantics (machine-model, not lowering).

## Gates (MEASURED)

| gate | result |
|------|--------|
| golden 174ece66 | untouched (c4_doom `id_port/transpile.py` only; no model-build path) |
| Doom byte-identity | 62/62 modules SHA-identical (PYTHONHASHSEED=0 transpile-SHA differential vs abe4e4c) |
| 337-corpus (`run_broad_conformance`) | 281/281 = 100.0%, 0 transpiler bugs |
| c-torture regressions | 0 (full 1694: 977 -> 982 PASS) |

Net: **+5 struct-cluster PASS, 0 regressions.**

## Re-run recipe

```
C4_DOOM_IDPORT=<c4_doom task-ct-100pct-w2b-cont wt>/id_port \
C4_RELEASE_ROOT=<c4_release task-ct-100pct-w2b-cont-rel wt>/c4_release \
PYTHONHASHSEED=0 python3 <runner over /tmp/c_torture/*.c using transpiler_harness32.run_case>
```

337-corpus gate: `cd id_port/c90_e2e; C4_DOOM_IDPORT=... C4_RELEASE_ROOT=... \
PYTHONHASHSEED=0 python3 run_broad_conformance.py --json OUT.json`.

Full measured sweep: `CTORTURE_STRUCT_CONT_CONFORMANCE.json` (per-case
stage+oob); headline matrix: `CTORTURE_STRUCT_CONT_MATRIX.json`.
