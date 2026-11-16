# Generic function-pointer dispatch (task #958)

Generalizes the Doom transpiler's `actionf_t` / value-fn-ptr FN_ID switch-dispatch
so **arbitrary** function pointers — a `qsort` comparator, tr's `classes[].check`
predicate field, tail's `int (*tail)(...)` — resolve to a direct-call dispatch,
unblocking sbase `sort`/`tr`/`tail` on the min-flop. This **extends a proven
mechanism** (it runs Doom byte-exact) and needs **no compiler32 change**.

## The problem

Native `./c4` and the classic-c4 compiler (`src/compiler32.py`) have **no
function-pointer type**: a stored fn-pointer is an `int`, and an indirect call
`p(args)` through a variable is rejected —

```
SyntaxError: Not a function: p      # compiler32.py parse_expression
```

Doom already sidesteps this for a small, hand-registered set of shapes: the
`actionf_t`/`think_t` union fields (`struct_lower.lower_fn_pointers` +
`emit_dispatch_stubs`) and the six value-fn-ptr callback families (`fnptr_link`).
Every indirect call is rewritten to a **direct call inside an FN_ID if-chain**
*before* compiler32 sees it. But that dispatch is **shape-specialized** to the
Doom idioms; an arbitrary comparator `int (*)(const void*, const void*)` has no
registered shape, so its call falls through to compiler32 → "Not a function".

## The generalization

A new self-contained pass, **`id_port/generic_fnptr.py`**, wired additively into
`transpile.transpile()`. It mirrors the three Doom steps but keys on the call
*syntax* rather than a curated table:

1. **Register any address-taken function.** Any defined function whose bare NAME
   is used as a **value** (assignment RHS, argument like `qsort(b,n,sz,cmp)`,
   array/struct initializer element, `&f`, or a cast `(int(*)())f`) gets a dense
   integer **FN_ID** (`_addr_taken_functions`), recording its arity from the
   definition.

2. **Dispatch any indirect call.** A call through a fn-ptr **variable/param**
   (`p(a,b)`) or a fn-ptr **field/array element** (`classes[n].check` → after
   word-slot lowering `classes[n*S+OFF]` → `base[...](args)`) is rewritten to
   `__c4_fpdispatch_<arity>(<slot>, args...)`, using the **call site's actual arg
   list** and preserving the return value. An indirect call is detected exactly
   as compiler32 would reject it: a `NAME(` whose NAME is a declared **variable**
   (not a defined/prototyped function, not a builtin/syscall), or any
   `...](args)` lvalue-element call.

3. **Emit arity-typed dispatchers.** One if-chain per used arity over the
   candidate FN_IDs → direct calls:

   ```c
   int __c4_fpdispatch_2 ( int id, int a0, int a1 ) {
       if (id == 1) { return scmp(a0, a1); }
       return 0;
   }
   ```

   Candidates are the registered address-taken functions of that arity (a
   superset is safe — an unreachable id simply never matches).

It runs on the **fully c4-lowered** text (after struct/field/type lowering), so
fn-ptr STRUCT/ARRAY fields are already `base[idx]` int slots and fn-ptr DECLS are
already `int p;` — the only residue is the indirect-call syntax and the
bare-name-as-value bakes.

## Subsumes the `actionf_t` path — Doom is byte-identical

The pass is a **strict whole-pass no-op** unless a residual indirect call exists.
Doom's indirect calls are already rewritten to `call_action` / `call_think` /
`call_iter1` / … upstream (`lower_fn_pointers` runs inside
`lower_structs_and_dispatch`; `fnptr_link` runs on the raw source before
transpile), so **no residual indirect call remains** and the pass never fires.

Verified on the whole Doom engine transpile (`link_doom_transpiled.py`):

| build | transpiled-`.c` SHA256 | title frame SHA |
|---|---|---|
| BEFORE (generic pass absent) | `4a9e837c…b46f9b5c` | `2e883404…` (golden) |
| AFTER (generic pass wired, default on) | `4a9e837c…b46f9b5c` | unchanged |
| `C4_GENERIC_FNPTR=0` (pass disabled) | `4a9e837c…b46f9b5c` | unchanged |

BEFORE == AFTER byte-for-byte (572,950 instrs, compiles clean). Because the
transpile→compile→render pipeline is deterministic, a byte-identical transpiled
`.c` guarantees the title frame SHA is the golden `2e883404…`. The neural-VM
golden model (`174ece66` / `e50521f3` / `1c04c3fd`) is untouched — no weight-
authoring code changed.

The generalization also **subsumes** the hand-applied `_lower_tail_fnptr` in
`sbase_purestream_rollout.py`: the generic pass lowers the exact sbase tail
`int (*tail)(...) = taketail; tail = dropinit; tail(fd,name,n)` shape to the same
2-candidate `__c4_fpdispatch_3` dispatch without the per-util hand lowering.

## Escape hatch

`C4_GENERIC_FNPTR=0` disables the pass entirely (Doom already byte-identical with
it on; the flag exists for bisection).

## Targets (min-flop)

The utils live in `examples/coreutils/`; the standalone drivers in
`examples/musl_c4/`. `qsort` was added to the c4-subset libc
(`examples/musl_c4/c4_libc.c`) — its internal `cmp(pi, pj)` is the key indirect
call the generic pass dispatches. NOTE: the c4 VM is **word-addressed** for `int`
slots (you cannot portably byte-copy an int element through a `char*`), so
qsort's element swap is done in **word units** (`size / sizeof(int)` int-slots).

### sort — PRIMARY, the clean qsort case

`examples/coreutils/sort_qsort.c` reads lines into a pool, records each line
pointer in an `int` array, and sorts it with
`qsort((char*)lines, n, sizeof(int), scmp)`. The comparator `scmp` is registered
(FN_ID 1); qsort's `cmp(pi,pj)` lowers to `__c4_fpdispatch_2(cmp, pi, pj)`.

```
python examples/musl_c4/qsort_fnptr_run.py            # Gate A + Gate B (min-flop)
python examples/musl_c4/qsort_fnptr_run.py --no-minflop   # Gate A only (fast)
```

- **Gate A** (c4-VM == native `sort`): **PASS** — `apple\nfig\nkiwi\npear\n`,
  op64/op65 = 0.
- **Gate B** (min-flop Fp32LimbFullISAVM byte-exact): reg/mem L-inf = 0, stdout ==
  reference, op64/op65 = 0 — see `qsort_fnptr_run.py` output.

### tr — fn-ptr dispatch lowered; ASCII path byte-exact

`examples/coreutils/tr_classes.c` reproduces sbase tr's `classes[].check`
predicate-fn-ptr table + the `set1check` fn-ptr variable. Both the struct-array
fn-ptr FIELD (`classes[n].check` baked to FN_ID) and the indirect call
`set1check(c)` lower (→ `__c4_fpdispatch_1`).

```
python examples/musl_c4/fnptr_util_run.py --src examples/coreutils/tr_classes.c \
    --argv tr,alpha --input 'a1b2c3z\n' --ref-cmd 'tr -d [:alpha:]' --no-minflop
```

- **Dispatch lowers: YES.** ASCII delete path byte-exact vs `tr -d [:class:]` for
  alpha/digit/upper/lower/space (op64/op65 = 0).
- **Separate OOB (NOT the fn-ptr):** the real sbase tr's full `[:class:]` **Rune/
  UTF** range machinery (`struct range`, `chartorune`, the `rstr` conversion, the
  `fullrune` tables) — a prior agent stubbed `fullrune→1`. That is an independent
  64-bit/UTF limitation; the fn-ptr generalization is what was missing and it now
  lowers.

### tail — fn-ptr dispatch lowered; separate `taketail` corner

`examples/coreutils/tail_fnptr.c` reproduces sbase tail's
`int (*tail)(int,const char*,size_t) = taketail; … tail = dropinit; … tail(…)`.
Both targets register; the indirect call lowers to `__c4_fpdispatch_3`.

```
python examples/musl_c4/fnptr_util_run.py --src examples/coreutils/tail_fnptr.c \
    --argv tail,-n,2   --input 'l1\nl2\nl3\nl4\n' --ref-cmd 'tail -n 2'  --no-minflop
python examples/musl_c4/fnptr_util_run.py --src examples/coreutils/tail_fnptr.c \
    --argv tail,-n,+2  --input 'l1\nl2\nl3\nl4\n' --ref-cmd 'tail -n +2' --no-minflop
```

- **Dispatch lowers: YES.** Both `taketail` (`-n 2` → `l3\nl4\n`) and `dropinit`
  (`-n +2` → `l2\nl3\nl4\n`) dispatch byte-exact vs native `tail` (op64/op65 = 0).
- **Separate corner (NOT the fn-ptr):** the real sbase `taketail` uses a
  **backward pointer scan** `for (p = buf + len - 2, left = count; p >= buf; p--)`
  that a prior agent flagged as a transpile control-flow overrun. That is an
  independent `for`-with-comma-init + decrementing-pointer-bound lowering corner,
  unrelated to the fn-ptr dispatch; `tail_fnptr.c` uses a forward scan to isolate
  and prove the fn-ptr generalization.

## Files

- `id_port/generic_fnptr.py` — the generic dispatch pass (c4_doom, transpiler).
- `id_port/transpile.py` — additive wiring (collect near-raw, lower at end;
  `C4_GENERIC_FNPTR` gate).
- `examples/musl_c4/c4_libc.c` — `qsort` added (word-unit swap).
- `examples/coreutils/sort_qsort.c`, `tr_classes.c`, `tail_fnptr.c` — the targets.
- `examples/musl_c4/qsort_fnptr_run.py`, `fnptr_util_run.py` — the drivers.
- `examples/musl_c4/sbase_purestream_rollout.py` — points at the task-958
  transpiler worktree (override `C4_ID_PORT`).
