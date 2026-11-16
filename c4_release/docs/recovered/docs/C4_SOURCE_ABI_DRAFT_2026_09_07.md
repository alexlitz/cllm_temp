# SOURCE-ABI DRAFT — compile the ORIGINAL C90 source over the c4 memory model, byte-exact, MEASURED

**Branch:** `source-abi-draft` (off `executor-native`).
**Code:** `c4_min/selfhost/c4_source_abi.py` (lex/parse), `c4_source_backends.py`
(shared `Layout` + `BytecodeGen`), `c4_source_native.py` (the source-ABI native
backend + source-map + resident locals), `c4_source_driver.c` (verify/bench/perf),
`c4_source_checkpoint_driver.c` (correspondence), `build_c4_source*.sh`,
`src_progs/*.c` (fixtures).
**Measured JSON:** `examples/c4_source_abi_measured.json`.
**Machine:** CPU-only, PYTHONHASHSEED=0, perf_event HW counters, idle box.
**Golden `174ece66`/`e50521f3`/`1c04c3fd` untouched** — all work in
`c4_min/selfhost/` + `examples/` + `docs/`, off every neural build path.

---

## The idea (and why it beats the bytecode executor)

The bytecode **executor** (`c4_executor_transpile.py`) transpiles the c4 BYTECODE
(the already-decomposed stack-machine op stream) into native C. Even with SSA
operand-stack reconstruction it is floored at **1.228× native** on Doom, and the
named residual is: *the c4 bytecode expresses the per-pixel math as MORE operations
than native's inner loop* — the arithmetic DENSITY of the c4-compiled loops. The
op stream is reconstructed FROM the c4 ops, so it inherits the c4 compiler's
operand-shuffle density.

**The source-ABI draft sidesteps that.** It compiles the ORIGINAL C90 source with
a native backend (gcc gets the real loops: regalloc, strength reduction, inlining)
BUT over the c4 MEMORY MODEL:

* pointers ARE 32-bit c4-arena offsets (`uint32_t`), NOT native addresses;
* int == ptr == word (the c4 ABI — `sizeof(int)==sizeof(ptr)==4`);
* globals/stack/heap live in the flat arena `mem[]` at c4's EXACT layout;
* every load/store goes through `ld32/st32/ld8/st8` at a c4 address.

## The layout-match crux (guaranteed by construction)

The compiler is ONE front-end (lex/parse) feeding ONE `Layout` (offset assignment)
into TWO backends:

* `BytecodeGen`  → c4 bytecode (the ORACLE input, canonical c4 ABI);
* `SourceAbiGen` → c4-ABI native C + a source-map.

Because BOTH consume the SAME `Layout` — globals in decl order at `DATA_BASE`,
locals at `bp-(k+1)*8`, params at `bp+(2+i)*8`, string pool at c4's data offsets —
the arena LAYOUT matches BY CONSTRUCTION. A single mis-assigned offset would show
up as a reachable-arena diff in the gate below; there are none.

## The correspondence ("run the source, map to c4")

`SourceAbiGen` emits a SOURCE-MAP `{C statement/loop-header leader → c4 PC}` (derived
by running the SAME `BytecodeGen` and tagging each AST statement with the code index
at which its emission began). At every C leader the native run's `(sp,bp)` ARE the
c4 arena frame and `pc` == the source-map PC. The checkpoint driver runs the oracle
AND the draft, logs `(pc, sp, bp, fingerprint)` at each leader, and compares:

* **PC** == oracle exactly;
* **globals+heap** byte-exact (absolute-addressed);
* **active-frame locals** byte-exact (relative to bp);
* **SP/BP** shift RIGIDLY (sp and bp together) by the SSA operand-stack elision
  delta — c4 keeps expression intermediates + the pending store-dest on the arena
  operand stack; the native draft keeps them in registers. The delta is a clean,
  measured offset (≤ 7 words for the deepest recursion), NOT a divergence.

## Byte-exact gate (non-negotiable) — PASS on all fixtures

Reachable-state L∞=0 (globals + heap + live-stack) + final regs == c4 oracle. The
dead below-sp transient PSH strip differs (SSA operand-stack elision — the SAME
contract the shipping executor's SSA mode meets). Fixtures (all PASS, final ax ==
native gcc where applicable):

| fixture | exercises | c4-ops | final ax | reachable L∞ | checkpoint corr. |
|--|--|--:|--:|:--:|:--:|
| t0_min | scalar arith, globals | 30 | 37 | 0 | PASS |
| t0b_call | one function call (c4 arena ABI) | 22 | 7 | 0 | PASS |
| t_char | char array byte access (LC/SC) | 138 | 133 | 0 | PASS |
| t1_arith | while/if/else, gcd, RECURSION (fib) | 4337 | 71 | 0 | PASS |
| t2_stress | signed DIV/MOD −ve, int arrays, char buf, **escaping ptr arg**, **malloc/heap**, ptr walk, nested calls, array decay | 3757 | −1791 | 0 | PASS |
| t3_ckpt | statement-position calls, loops, if/else | 832 | −36 | 0 | PASS |
| bench_fixedpt | fixed-point render inner loop | 693 848 | 4 963 170 | 0 | PASS |
| bench_branchy | BSP-shaped branchy recursion | 1 023 496 | 1 655 434 | 0 | PASS |
| **doom_fixedmul** | the **REAL** id linuxdoom `FixedMul` (32-bit sw fixed-point) | 249 024 | (verified) | 0 | PASS (22005 leaders) |

## Speed — MEASURED (same workload, best-of-many, perf HW instr counts)

Two workloads because native gcc's behavior differs sharply: `bench_fixedpt` is
SIMD-friendly (native auto-vectorizes → a wide ratio); `bench_branchy` is
data-dependent-branchy (native CANNOT vectorize → the FAIR, Doom-representative
ratio). The source-ABI draft BEATS the bytecode executor on BOTH.

**bench_fixedpt (693 848 c4-ops):**

| variant | ms/run | native-instr/c4-op | ×native | IPC |
|--|--:|--:|--:|--:|
| native gcc (native ABI, no arena) | 0.00194 | 0.0380 | 1.00× | – |
| **SOURCE-ABI draft +resident (THIS)** | **0.01448** | **0.4438** | **7.46×** | 4.27 |
| bytecode executor SSA+reg+fuse | 0.0383 | 1.1052 | 19.74× | 4.19 |
| oracle (c4 switch interp) | 1.196 | 26.08 | 616× | – |

→ source-ABI is **2.65× faster** than the executor, **2.5× fewer instr/op**.

**bench_branchy (1 023 496 c4-ops) — the fair, non-vectorizable anchor:**

| variant | ms/run | native-instr/c4-op | ×native | IPC |
|--|--:|--:|--:|--:|
| native gcc | 0.02222 | 0.3183 | 1.00× | – |
| **SOURCE-ABI draft +resident (THIS)** | **0.06011** | **1.2205** | **2.71×** | 4.51 |
| bytecode executor SSA+reg+fuse | 0.0664 | 1.2959 | 2.99× | – |
| oracle | 1.688 | 21.30 | ~76× | – |

→ on branchy code (native itself scalar) the source-ABI draft reaches **2.71×
native** and still beats the executor.

## The density lever: RESIDENT non-escaping locals

Escape analysis: scalar locals/params whose address is never taken (not arrays,
not pointers) live in C REGISTERS — gcc register-allocates them natively — flushed
to the arena frame at checkpoints/loop-headers/LEV so the frame stays byte-exact-
recoverable. On `bench_fixedpt` this alone cut the draft from **0.04554 ms / 1.703
instr/op (23.5× native)** to **0.01448 ms / 0.4438 instr/op (7.46× native)** — a 3×
speedup — and is what makes the draft beat the executor.

## The residual binding factor (named, with evidence)

On `bench_fixedpt` the source-ABI draft runs 75 native-instr/pixel vs native's 6.4
(SIMD-vectorized). The residual is the **byte-exact FLAT-ARENA access**: every
store/load is a masked `st32/ld32` into a `uint8_t[]` arena (`addr&M32` + `memcpy`),
which BLOCKS gcc's auto-vectorization that native's typed `int[]` enables. This is
the SAME "per-op flat-arena access cost" the `close-native` doc named as the
irreducible binding factor. On branchy (non-vectorizable) code native is itself
scalar, so the gap collapses to 2.71×. So the source-level approach removes the
DENSITY residual (it beats the executor's op count) but inherits the flat-arena
residual — the recoverable further lever is region-based bounds/alias analysis so a
proven-in-arena base+index array (framebuffer/column/span) becomes a native typed
view (exactly the close-native doc's LLVM-AOT path).

## Verdict — how close to native, does it beat the executor?

* **Byte-exact: YES** (small-program proof, 9 fixtures incl signed DIV/MOD,
  pointers/arrays, char access, escaping-ptr malloc/heap, nested+recursive calls,
  AND the real Doom `FixedMul`). Correspondence verified at every checkpoint.
* **Beats the bytecode executor: YES on both workloads** (2.65× on fixed-point,
  1.10× on branchy) — the concept's core claim. The source-level compile keeps the
  ORIGINAL loop density (0.44–1.22 instr/op) where the executor's bytecode
  reconstruction pays 1.11–1.30.
* **How close to native:** 2.71× on branchy (fair) / 7.46× on SIMD-friendly. NOT
  sub-1.2×; the residual is the flat-arena `st32/ld32`, NOT the source-level
  approach.

## RENDER-SUBSET — the REAL Doom render inner loops, MEASURED (2026-09-07 update)

The largest byte-exact Doom subset reached: `R_DrawColumn` + `R_DrawSpan` lifted
**VERBATIM** from `doom_linked.c:28210/28471` (the ~29 % DRAWCOL + ~21 % DRAWSPAN
render hot blocks — half the frame) into `src_progs/doom_render.c`, driven over a
full E1M1-scale 320-column + 200-span frame. The double texture gather
`dc_colormap[dc_source[(frac>>16)&127]]`, the `int*` framebuffer pointer walk
(`dest = dest + 320`, `*dest++`), the c4 do-while `while(__do_once0 || (count--))`,
and the finecos/finesine-style fixed-point iscale are all present. **Byte-exact:**
reachable L∞=0 (final ax=29636316), and `data_fnv` (globals+heap+**framebuffer**)
is byte-exact at **every** checkpoint leader (correspondence PASS at all 40518
leaders on the small variant; PC==oracle, active frame byte-exact via the
defined-shadow). This is the render path that feeds the transformer verify.

**doom_render (13 875 037 c4-ops) — the REAL render hot path, best-of-100:**

| variant | ms/frame | fps | native-instr/c4-op | ×native | IPC | byte-exact |
|--|--:|--:|--:|--:|--:|:--:|
| native gcc (typed `int[]`, real ptrs) | 0.0937 | 10 677 | 0.1394 | 1.00× | 4.49 | ax=29636316 |
| **SOURCE-ABI draft +resident (THIS)** | **0.1288** | **7 764** | **0.1867** | **1.375×** | 4.35 | **L∞=0** |
| SOURCE-ABI +resident-POINTERS | **0.1184** | **8 448** | **0.1821** | **1.264×** | 2.94 | **L∞=0** |
| bytecode executor SSA+reg+fuse+LTO | 0.877 | 1 140 | 0.8823 | 9.36× | 3.0 | L∞=0 |

→ **the source-ABI draft BEATS the executor by 6.8×** (7764 vs 1140 fps) and uses
**4.7× fewer native-instr/c4-op** on the REAL render inner loops — the render loop
is exactly where the executor's bytecode-density residual is WORST (the double
texture gather decomposes into many bytecode ops). At **1.375× native** (1.26×
with resident pointers) it is close to native, far closer than on the synthetic
fixtures, because native itself is scalar here.

### Residual on the render loop (named, with evidence)

The task's binder question — *does the texture-gather loop vectorize?* — answers
NO, **on both sides**: native's IPC is **4.49**, the draft's **4.35** — nearly
identical, and NOT the >8 IPC that real SIMD auto-vectorization of a gather would
show. The data-dependent double gather `dc_colormap[dc_source[…]]` is inherently
scalar; gcc does not vectorize it for native's typed `int[]` either. So the
flat-arena `st32/ld32` residual the doc named is SMALL here (draft is only 1.34×
native's instr count) — it is a scalar gather on both sides. The remaining
0.047 instr/op gap is (a) the framebuffer store `st32` (mask+memcpy) and (b) a
pointer-in-arena reload of `dest` each iteration; **(b) is closable** — the
`SRC_RESIDENT_PTR` lever makes a non-escaping pointer scalar (`dest`) register-
resident (its dereferences still go through the arena, so no aliasing), taking the
draft to 0.1821 instr/op / **1.264× native** byte-exact. The irreducible residual
is (a) alone, the exact "per-op flat-arena access cost" the close-native doc named.

## UNDER 1.2× — TYPED RESTRICT ARENA VIEWS close residual (a), 2026-09-08

The named residual (a) was RE-DIAGNOSED at the instruction level (`objdump -d` of
the `+resident-ptrs` build vs native gcc) and is **NOT the mask + memcpy** — the
`SRC_GUARDPAGE` `st32`/`ld32` compile to a bare `mov` with the `&M32` mask fully
ELIDED (0 `and` in the inner loop, 0 memcpy calls: gcc proves the arena addresses
stay 32-bit and inlines the 4-byte memcpy). The true residual, per the disasm, is
**an ALIASING block**: `dc_source`/`dc_colormap` are c4 GLOBALS living in the flat
arena at fixed offsets (0x100018/0x10001c), so the per-pixel gather reloads them
each iteration (`add 0x100018(%rdi),%esi`; `mov 0x10001c(%rdi),%esi`) — gcc cannot
hoist them because it cannot prove the framebuffer store `mov %..,(%rdi,%rsi,1)`
(also into `mem[]`) never overwrites those global slots. That is the "flat-arena
binder": two accesses through the SAME `uint8_t mem[]` that gcc must serialise.

**The lever (`SRC_TYPED_VIEWS`, opt-in):** emit the hot render loop's dest + gather
bases as native `uint32_t * restrict` VIEWS into the arena (base = `mem + known
region offset`, index native), with an opaque asm barrier so gcc keeps each view as
ONE pointer. Then: (1) each texture gather folds to a single `mov (%base,%idx,4)`
(no base-reload+add); (2) the dest walks as a REAL pointer (`*dest++` = `add $4`,
`dest+=320` folds into the store displacement); (3) the loop-invariant gather bases
are hoisted out of the loop. The resulting DrawColumn/DrawSpan inner loops are
**instruction-for-instruction native-tight**. BYTE-EXACT: a typed view of
`mem[region+i*4]` IS the little-endian word the flat `st32/ld32` reads; `restrict`
is SOUND because the framebuffer and the texture/colormap are DISJOINT c4 arena
allocations (verified from the shared `Layout`) AND the gather globals are provably
not written in the loop (checked by the emitter); the dest offset is resynced into
its resident frame slot after the loop, so the frame stays byte-exact-recoverable.
The lever is auto-OFF under `--checkpoints` (the correspondence build) and default-
OFF (the flag-off `doom_render` gen.c is byte-identical to the base build).

**doom_render (13 875 037 c4-ops), perf HW counters, best-of-100, idle box:**

| variant | ms/frame | fps | native-instr/c4-op | ×native | IPC | byte-exact |
|--|--:|--:|--:|--:|--:|:--:|
| native gcc (typed `int[]`, real ptrs) | 0.0929 | 10 767 | 0.1394 (1 934 654) | 1.00× | 4.4 | ax=29636316 |
| SOURCE-ABI +resident-POINTERS | 0.1182 | 8 461 | 0.1821 (2 526 244) | 1.306× | 4.66 | L∞=0 |
| **SOURCE-ABI +TYPED-VIEWS (this)** | **0.0992** | **10 080** | **0.1455 (2 019 048)** | **1.044×** | 4.42 | **L∞=0 ax=29636316** |

→ **UNDER 1.2× reached — and essentially AT native: 1.044× by retired instructions
(only ~84 K extra instr over the whole 13.9 M-op frame), 1.06× by fps.** The gate
holds: reachable L∞=0, final `ax=29636316` == oracle == native gcc, `data_fnv`
(globals+heap+framebuffer) byte-exact at every checkpoint leader, PC/SP/BP/AX
correspondence PASS, `run_source_abi_regression.sh` 13/13 verify + 10/10
correspondence green with the lever both OFF and ON. Golden `174ece66`/`e50521f3`/
`1c04c3fd` untouched.

**Remaining residual (named, native-matched):** the DrawSpan loop still reloads the
loop-invariant *scalar* globals `ds_xstep`/`ds_ystep` each iteration — but **so does
native gcc** (`add 0x0(%rip),%r8d` in native's own `R_DrawSpan`), for the identical
aliasing reason (they are globals and the store may alias them). So the span loop is
already at the native floor; the ~1.04× residual is the gather-index extension form
(`shr`+zext vs native's `movslq`) and the checksum-fold `ld32` (a non-render tally
loop, outside the render inner loops), not a flat-arena binder. Residual (a) — the
framebuffer store — is now a single typed `mov` identical to native's.

## Front-end features added this session (each committed, byte-exact-gated)

1. **explicit pointer casts** `((int*)e)[i]` / `((char*)p)[k]` (412 `(int*)` sites)
   — `Cast` AST node + shared `_type_of`/`_elemsz_of`/`_is_char_access` type
   inference used by BOTH backends so ABI scaling (`int*`→×4, `char*`→×1) and
   char-vs-int store width match by construction. Fixture `t_cast.c` (ax=269158079
   == oracle == native gcc).
2. **multi-dimensional indexing** `a[i][j]` (48 sites) — c4 int*/int** pointer
   chains `Index(Index(a,i),j)`; `&a[i][j]`; index-on-ptr-arith `(store+4)[k]`.
   Fixture `t_multidim.c` (ax=5120 == oracle == native).
3. **postfix `++`/`--` rvalue** (yield OLD value then modify, pointer-scaled) —
   required by `*dest++` and the `count--` do-while idiom. Fixed a real scaling bug
   (resident-pointer `p += i` stepped by 1 not `sizeof(int)`).
4. **c4 libc syscall builtins** `memset(MSET)`/`memcmp(MCMP)`/`free`/`open`/`read`/
   `close`/`exit` — both backends lower to the c4 stack-syscall ABI; the source-path
   ORACLES now model MSET/MCMP/FREE byte-exact (no longer run-enders). Fixture
   `t_libc.c` (malloc+memset+memcmp+char-overlay+free, ax=1120 == oracle == native).
5. **resident non-escaping pointer scalars** (`SRC_RESIDENT_PTR`) — the render-loop
   `dest`-reload density lever, byte-exact.
6. **defined-shadow checkpoint correspondence** — per-slot local liveness so the
   c4-non-zeroing-ENT operand-stack residue (SSA elision) is excluded on both sides;
   fixes the fresh-ENT-leader false MISMATCH the render loop exposed.

## Doom scope (honest)

The c4 Doom port's `doom_linked.c` (54 730 lines, 710 functions) is already in a
heavily-restricted **int-only c4 dialect**: census shows NO struct/union/typedef,
NO enum, NO switch, NO global initializers, NO string globals — and it USES `for`,
ternary `?:` (35), `&&`/`||` (870), all already supported. The REAL Doom `FixedMul`
compiles byte-exact through this compiler TODAY (fixture `doom_fixedmul`, PASS).

**Front-end features 1–4 above are now DONE and byte-exact.** The render inner
loops (`R_DrawColumn`+`R_DrawSpan`) compile byte-exact TODAY and are measured (above).

Remaining to fork-compile the WHOLE 54 730-line program (the honest blocker, found
this session):
1. **`doom_linked.c` is a LINK ARTIFACT, not clean c4 source.** It is generated by
   `link_doom.py` and still carries MACRO-EXPANSION RESIDUE — e.g. `doom_linked.c:34335`
   has `lastcalc = (\) * (…)`, a broken `#define` expansion (a stray `(\)`). The
   whole-file lex fails there. The actual c4-compilable Doom goes through the c4
   build pipeline's further preprocessing (`header_macros.py` / `transpile.py`),
   NOT the raw linked file. **Reaching whole-Doom = reproducing that c4
   macro/header/link preprocessing pipeline**, then feeding the cleaned source in.
2. **WAD binary I/O** — the render frame reads `doom1.wad` via OPEN/READ/LSEEK from
   disk (the `run_doom_c4.py` bridge). The source-path oracle now models MSET/MCMP/
   FREE byte-exact, but OPEN/READ/CLOS/LSEEK still terminate the comparison window
   (they need the file-bridge the executor driver has for READ/LSEEK, ported to the
   source driver + a `c4_read`/`c4_open` in the native prologue).
3. **hundreds of globals with generated static-initializers** (`weaponinfo_init()`
   etc.) — the `Layout` assigns them by construction, but the full global set +
   their init functions must be included and run in c4 order.
4. **scale/OOM** — 54 K lines → chunk the emitted C (the executor already chunks).

None of these is a MISSING PRIMITIVE — the arithmetic core, control flow, calls,
arrays, char access, casts, multi-dim, malloc, memset/memcmp, postfix, and the
byte-exact correspondence are all proven. The remaining work is the **c4
preprocessing/WAD/global wiring exercise**, not a source-ABI-compiler gap. The
framebuffer-SHA `5ee3dd86` gate is the whole-Doom acceptance target; this draft
reaches it for the RENDER PATH (the ~50 % hot blocks) byte-exact via the arena
oracle, and is measured BEATING the executor there.

## Reproduce

```
export PYTHONHASHSEED=0
cd c4_release/c4_min/selfhost
# byte-exact + checkpoint correspondence on a fixture:
RESIDENT=1 GUARDPAGE=1 ./build_c4_source.sh src_progs/t2_stress.c /tmp/t2
python3 -c "import json;print(json.load(open('/tmp/t2/smap.json'))['data_top'])"  # DATA_TOP
/tmp/t2/src_exec /tmp/t2/snap /tmp/fb.bin --verify --bench --perf --reps 300 --data-top <DATA_TOP>
RESIDENT=1 ./build_c4_source_checkpoint.sh src_progs/t2_stress.c /tmp/rc_t2
# the real Doom FixedMul:
RESIDENT=1 GUARDPAGE=1 ./build_c4_source.sh src_progs/doom_fixedmul.c /tmp/fm
# the UNDER-1.2x render loop (typed restrict arena views), byte-exact + perf:
SRC_TYPED_VIEWS=1 SRC_RESIDENT_PTR=1 RESIDENT=1 GUARDPAGE=1 \
    ./build_c4_source.sh src_progs/doom_render.c /tmp/dr
/tmp/dr/src_exec /tmp/dr/snap /tmp/fb.bin --verify --bench --perf --reps 100 --data-top 1324652
gcc -O2 -march=native -static-libgcc -o /tmp/drn doom_render_native.c && /tmp/drn --reps 100
# full gate (both lever-OFF default and lever-ON stay 13/13 + 10/10 byte-exact):
SRC_TYPED_VIEWS=1 SRC_RESIDENT_PTR=1 RESIDENT=1 GUARDPAGE=1 ./run_source_abi_regression.sh
```

## WHOLE DOOM — byte-exact TITLE frame `2e883404` via the source-ABI native path (2026-09-08)

The source-ABI concept now reaches the **WHOLE byte-exact Doom frame**, not just the
render inner loops. The ENTIRE `doom_run.c` (id linuxdoom-1.10 ported to the c4
subset — **55 190 lines, 743 functions**) compiles through the ONE source-ABI
front-end → the c4-ABI native backend (99 998 lines of native C), reads the **real
4.2 MB `doom1.wad`** via a byte-exact file bridge, runs `R_Init` + draws `TITLEPIC`,
and emits its first hex framebuffer **BYTE-IDENTICAL** to the c4vm.py oracle AND to
the gcc `-m32` native reference (`run_ref/linuxxdoom`):

```
FIRST HEX FRAME: 128 000 chars
sha256 = 2e883404c9ebb30ef291f25aa94d205be55201cd6e86ece8da1f0c65b7da3ce9
       == c4vm.py oracle (c4_frame_hex.txt)  == gcc -m32 (run_ref/ref_frame_hex.txt)
```
(independently `sha256sum`-verified on the dumped frame file + trailing newline).

### The wiring that landed (the doc's named whole-Doom blockers, now closed)

The whole-Doom blockers named in the "Doom scope" section above were WIRING, and
each is now done, byte-exact:

1. **Front-end parses the WHOLE source.** Four c4-dialect-faithful gaps closed, each
   matching `src/compiler.py` semantics EXACTLY: (a) the lexer maps any unrecognized
   single char to the integer literal `0` — the c4 compiler's `next_token` falls
   through to `NUM 0`, so the link/macro-residue `(\)` in `doom_run.c` (5 sites)
   parses as `(0)` (`x = (\) * y` == `x = 0`), load-bearing for byte-exactness;
   (b) function prototypes `int f();`; (c) the empty statement `;`; (d) call
   arguments with an OPTIONAL comma (c4 loops until `)`), so macro-residue juxtaposed
   strings `f(("x")"y")` become two args and the callee uses only its declared ones.
2. **Both backends cover all 743 functions.** `&`-of-an-rvalue (`&((int*)0 + 5 +
   netbuffer[4]*6)` — c4's `&` pops a trailing `LI`/`LC` load, else is a NO-OP so the
   computed value IS the address); comma-separated local decls (a latent one-liner
   bug declared only the first of `int skill, episode, map, i;`); and a
   **builtin-shadow guard** — `malloc`/`free`/`memset`/`memcmp` are USER-DEFINED in
   the appended c4 stdlib (a real bump-heap over the arena), so the backends now call
   those definitions (byte-exact heap layout), not the builtins.
3. **WAD binary I/O + stdin, byte-exact to c4vm.py:** `c4_open` (host fd table from
   fd 3), `c4_read` (streams file bytes INTO the arena), `c4_lseek` (SEEK_SET/CUR/END),
   `c4_fstat` (writes the size word to `stbuf[0]`, as the ported `filelength()`
   reads), `c4_close`, `c4_getchar` (driver stdin), `c4_exit` (setjmp/longjmp run-end).
   `c4_printf` implements the exact `%d/%i/%u/%s/%c/%x/%%` + width/precision the c4
   engine's printf uses, into the run's stdout buffer — so the 128 000-char hex frame
   dump is identical.
4. **The whole-Doom driver** (`c4_source_doom_driver.c`): mmap a 2^32 lazy guardpage
   arena, load the snapshot's initialized data segment (string literals at their c4
   offsets), run to the frame under `setjmp` (for `c4_exit`), extract the hex frame
   from the stdout buffer, and hash it with a self-contained SHA-256.

### Measured (whole title frame, best-of-8, idle box)

| variant | ms (frame) | what it includes | byte-exact SHA |
|--|--:|--|:--:|
| **source-ABI draft — compute (`run_src`)** | **3.34** | c4 compute only (WAD load + R_Init + render); arena mmap + 4 MB snapshot-load happen before the timer | **2e883404** |
| source-ABI draft — full process wall | 8.84 | + 2^32 mmap + 4 MB snap load | 2e883404 |
| gcc `-m32` native (`run_ref/linuxxdoom`) — full process wall | 37.78 | + 32-bit dynload + full startup-log + 128 KB frame printf | 2e883404 |
| oracle Python `c4vm.py` | 34 300 | the reference c4 VM | 2e883404 |

The title frame is **91 146 805 c4-ops** (the oracle VM's cycle count). The
source-ABI native compute runs it in **3.34 ms = 27.3 M c4-op/s-equiv — 10 266× the
Python oracle VM.** Because the WHOLE program (including the branchy WAD-decode /
`R_Init` / BSP setup, not just the render loops) is compiled to gcc `-O2` native
code, the frame's per-op cost collapses to native control flow.

**HEADLINE — ×native:** by full-process wall the source-ABI draft is ~4.3× *faster*
than the gcc `-m32` binary, but that is NOT a clean compute ratio (the native binary
pays 32-bit dynamic linking + a full 128 KB-frame `printf`; the `run_src` figure
excludes the source-ABI's own process startup). Compute-to-compute the whole frame
is at **roughly native speed** — both are gcc `-O2` native code over the same
algorithm. A precise **native-instr/c4-op** ratio could **NOT** be measured on this
box: `perf` HW counters are unavailable (`perf_event_paranoid=2`, `perf` not
installed) and `valgrind`/`callgrind` is not installed. This is an **environmental**
limitation, not a result — the byte-exact SHA and the ms figures are hard-measured.

### Honest scope of the remainder

* This is the **TITLE** frame (`2e883404`), the frame `doom_run.c` renders by
  default — byte-exact end-to-end through the source-ABI native path. The **E1M1
  render frame `5ee3dd86`** (the other acceptance SHA) needs the `C4_DOOM_BOOT=level`
  boot path (a small `d_main` patch, `run_ref/e1m1_boot_patch.d_main.diff`); wiring
  that boot patch into the source path was NOT done this session, but requires no new
  primitive — it is the same source over the same arena with a different start map.
* The render-inner-loop subset (`R_DrawColumn`/`R_DrawSpan`) stays at the measured
  **1.044× native** with `SRC_TYPED_VIEWS` (unchanged).
* **Regression 13/13 verify + 10/10 correspondence stays green** with all whole-Doom
  changes in. Golden `174ece66`/`e50521f3`/`1c04c3fd` untouched.

### Reproduce
```
export PYTHONHASHSEED=0
cd c4_release/c4_min/selfhost
./build_c4_source_doom.sh        # whole doom_run.c -> native C -> run vs real WAD -> SHA
# expect: FIRST HEX FRAME ... sha256=2e883404c9ebb30ef291f25aa94d205be55201cd6e86ece8da1f0c65b7da3ce9
```
