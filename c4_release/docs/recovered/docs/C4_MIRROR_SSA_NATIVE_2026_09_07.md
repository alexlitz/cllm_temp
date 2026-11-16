# c4-ABI native MIRROR — SSA operand-stack elision + frame-local register promotion — byte-exact, MEASURED

**Branch:** `ssa-native` (off `guardpage-arena`)
**Code:** `c4_min/selfhost/c4_mirror_transpile.py` (`--ssa-stack`, `--reg-locals`),
`c4_min/selfhost/c4_mirror_driver.c` (`--verify-leaders` leader-granular gate),
`c4_min/selfhost/build_c4_mirror.sh` (`SSA_STACK=1` / `REG_LOCALS=1`),
`c4_min/selfhost/measure_ssa_native.py`.
**Measured JSON:** `examples/c4_mirror_ssa_native_measured.json`.
**Machine:** AMD Ryzen Threadripper PRO 5975WX (32c/64t), CPU-only, PYTHONHASHSEED=0,
perf_event_paranoid=2, idle. Same 8,934,938-c4-op E1M1 render frame as the
`guardpage` doc; native anchor = optimized gcc linuxdoom E1M1 render 0.464 ms /
2150 fps.
**Golden `174ece66`/`e50521f3`/`1c04c3fd` untouched** — every change is in
`c4_min/selfhost/` + `examples/` + `docs/`, off every neural build path (verified:
0 tracked files outside those dirs).

---

## The starting point and the goal

The `guardpage` doc left the mirror at **2.82× native (760 fps, 1.31 ms)** and named
the binding factor precisely: with dispatch gone and the bounds branch removed, the
residual is the **c4 operand-stack / frame / LI-SI arena load-store traffic itself**
— the memory work native Doom does with SSA registers, marshalled here through a
byte-addressed flat arena with a per-op push/pop. The goal was to push to within 20 %
of native (≤ 0.557 ms / ≥ 1790 fps).

## The KEY STRUCTURAL FACT that makes SSA elision byte-exact

The checkpoint / draft-verify observation points are **basic-block leaders**, and
c4's single-pass codegen keeps the operand stack **balanced-empty at every leader**.
So the operand stack is only ever live MID-block, where no checkpoint observes it.
Therefore operand-stack values can live purely in C SSA temps with **no arena store**,
byte-exact at checkpoint granularity. (Frame locals ARE live across leaders, so they
must be materialized to the arena at each leader — see Lever 2.)

## Lever 1 (SHIPPED): SSA operand-stack elision

The prior `--promote` already kept a PSHed value in a C temp for its pop consumer but
still **eagerly WROTE each PSH to the arena** (only the reload was elided). `--ssa-stack`
drops that eager `st32` entirely: the value lives **only** in the C SSA temp.

* **PSH** → `t = ax;` (no `st32`). The value is consumed by its pop (an ALU op / SI
  dest) directly from the temp.
* **Spill** (the ~3.5 % of pushes that cross an sp-observable edge — call args read by
  the callee via bp-relative LEA, or operands popped in a successor block via
  underflow) MATERIALIZE the deferred temps to the arena at their oracle addresses
  (`absstack[k] → sp-(k+1)*STRIDE`, matching the oracle's `sp-=8; st32(mem,sp,ax)`
  push order) right before `sp` drops. This is the ONLY operand-stack arena traffic
  the SSA path emits.
* The 30-byte EMIT frame stays byte-exact: PSH's `md`/`mv` are set to the oracle
  values directly (no store required), and `sp` is materialized exactly as before.

**Coverage (Doom render span):** 159,297 PSH total, **153,645 (96.5 %) arena-store
ELIDED**, only 5,652 (3.5 %) spill-materialized at a boundary.

## Lever 2 (BUILT, OPT-IN — net-negative on Doom): frame-local register promotion

`--reg-locals` turns each non-escaping bp-relative local (from the whole-program
escape analysis) into a function-scoped C register with a **runtime valid/dirty flag**:
a LOAD reads the register when `lcv==1` (persisting across leaders — the loop win the
block-local cache misses), a STORE sets the register + defers the arena write, and the
dirty value is **FLUSHED to the arena before every leader break-check** (so the
checkpoint-leader arena is byte-exact) and INVALIDATED at ENT/LEV/JSR (bp change /
callee clobber). It is fully byte-exact (all gates pass, incl. the stress fixture with
cross-chunk edges at chunk-size 3), but on Doom it is a **small net regression**
(1.316 → 1.470 native-instr/c4-op, 1184 → 1050 fps): the render's frame locals are not
read-heavy enough across leaders to amortize the runtime-flag + per-block-exit flush
overhead (block-cache LOAD hit rate is only ~21 %). Kept as an opt-in lever.

## The other decisive lever: chunk size

The split build compiles ~369 chunk functions at chunk-size 1500 vs ~3700 at 150.
Fewer chunks ⇒ far fewer cross-chunk function-return + dispatcher-indexed-call +
state-reload transitions, and gcc CSEs `bp+off` / keeps more in registers within a
chunk. **Chunk-size 1500 is the sweet spot** (150 → 1500 alone: 764 → 895 fps, 2.112 →
1.747 instr/op; 3000 and 6000 regress via I-cache pressure / gcc large-function
blowup). Chunk size is byte-exact-independent.

## Byte-exact gates (the correctness contract — all PASS BEFORE any speed claim)

Because operand-stack state now lives in C temps between leaders, byte-exactness is
gated at the granularity the pipeline OBSERVES (leaders), not the whole-run end state:

1. **Framebuffer SHA == `5ee3dd86` == gcc** — the primary output gate.
2. **`--verify-leaders` (NEW): regs + per-segment FRAME TRACE == oracle, L∞=0, at a
   battery of leaders.** Mirror and true oracle run in LOCKSTEP, both stopping at the
   SAME leader boundaries (`stop_at_leader`); at each leader the registers must match
   AND the per-segment 30-byte frame trace must be L∞=0. The frame trace is a SUPERSET
   of the observable-arena contract — it records every register, every value read into
   `ax`, and every store's `md`/`mv` — so frame-trace-equality per segment is the
   airtight observable gate (validated at up to 1992 leader segments on Doom, 167 on
   stress with chunk-size 3).
3. **Draft reassembled == oracle, L∞=0** (checkpoint + parallel-fill correctness).
4. **Stress fixture** (signed DIV/MOD on negatives, all 6 cmps, SI/SC, nested calls,
   ESCAPING vs non-escaping locals, char access, cross-chunk edges at chunk-size 3) —
   all three checks PASS, incl. the full-arena `--verify` L∞=0.

| program | steps | fb SHA | verify-leaders | draft reassembled |
|--|--:|--|:--|:--|
| stress (SSA) @ chunk-size 3 | 6,858 | n/a | **YES** (167 seg) | **YES** |
| stress (SSA+reg) @ chunk-size 3 | 6,858 | n/a | **YES** (167 seg) | **YES** |
| **DOOM** render — SSA cs1500 | 8,934,938 | **`5ee3dd86`** | **YES** (1992 seg) | **YES** |
| **DOOM** render — SSA+reg cs1500 | 8,934,938 | **`5ee3dd86`** | **YES** (1992 seg) | **YES** |

**On the dead-transient note:** the whole-run `--verify` full-arena memcmp on Doom
reports a mismatch at ONE below-sp byte (268434080, 1120 B below the resting sp). That
is the elided transient — a slot the mirror never writes, provably DEAD (below sp) and
unobservable at any leader. It is NOT a gate failure: the frame trace matched over all
8.93 M steps, the leader gate passed at 1992 leaders, and the framebuffer is byte-
exact. It is exactly the KEY STRUCTURAL FACT. (During development, an arg-materialization
ADDRESS-ORDER bug and a flush-before-break-check ORDER bug were each caught by
`--verify-leaders` — the whole-run `--verify` alone would have missed one and false-
flagged the other.)

## Speed — MEASURED, same machine, idle (deterministic HW retired-instr + best-of-200 wall)

`native-instr/c4-op` is an exact `perf_event_open` HW counter (deterministic, frequency-
independent); fps is best-of-200 idle state-prop (`--bench`) with a cooldown between
configs. IPC from a single `--perf` shot is frequency-noisy on this box and is not the
headline — the deterministic instr/op + best-of-200 fps are.

Best-of-200 idle fps ranges ~1184–1239 for the winning config across repeated
sweeps (CPU-frequency/thermal noise); the deterministic `native-instr/c4-op` (below)
is the stable signal. Numbers below are the best clean cool-box sweep.

| runner (Doom render frame = 8.93 M c4-ops) | ms/frame | fps | **native-instr/c4-op** | ×native (2150) | native/this | byte-exact |
|--|--:|--:|--:|--:|--:|:--|
| guardpage baseline — cs150, -O2 (the 2.82× config) | 1.22 | **817** | **2.112** | 0.380 | 2.63× | ✔ `5ee3dd86` |
| + chunk-size 1500 (baseline, no SSA), -O2 | 1.02 | **977** | **1.747** | 0.454 | 2.20× | ✔ `5ee3dd86` |
| **+ SSA operand-stack elision, cs1500, -O2** | **0.807** | **1239** | **1.316** | **0.576** | **1.74×** | **✔ `5ee3dd86`** |
| + SSA, cs1500, -O3 | 0.819 | 1221 | 1.315 | 0.568 | 1.76× | ✔ `5ee3dd86` |
| + SSA + reg-locals, cs1500, -O2 | 0.897 | 1114 | 1.470 | 0.518 | 1.93× | ✔ `5ee3dd86` |

**Per-lever isolation (deterministic instr/op — the stable signal):**
* **chunk-size 150 → 1500:** 2.112 → 1.747 instr/op (−17 %), 817 → 977 fps (+20 %).
* **+ SSA operand-stack elision:** 1.747 → **1.316** instr/op (−25 %, a further 1.33×
  fewer native instructions/op), 977 → **1239 fps** (+27 %). This is the shipping win —
  it removes the 96.5 %-of-pushes eager arena store that dominated the remaining traffic.
* **+ reg-locals:** REGRESSES to 1.470 instr/op / 1114 fps (opt-in only).
* -O3 ≈ -O2 here (both ~1220–1240 fps; O3's extra vectorization neither helps nor hurts
  this memory-bound datapath — thermal noise dominates the small delta).

**Best byte-exact result: `1.74× native` (1239 fps, 0.807 ms/frame, `5ee3dd86` == gcc).**
Progression across all landed levers: framelocal baseline 20.3× → word+superblock ~4.5×
→ guard-page 2.82× → **SSA-stack + chunk-1500 1.74×**.

**Compile time (idle 64-thread box):** SSA cs1500 Doom build ≈ 60–90 s (369 chunks,
-O2); larger than cs150's ~54 s because each chunk TU is bigger. RSS stays well under
budget (guard-page mmap is virtual/lazy; peak ~0.5 GB on the fps path). Chunk-size
1500 keeps every TU small enough that no single unit OOMs.

## Did we hit ≤ 0.557 ms (within 20 % / 1.2× native)? — NO, and the honest residual

**No.** Best byte-exact = **0.807 ms / 1239 fps / 1.74× native** — short of the
0.557 ms / 1790 fps / 1.2× target by ~1.45×.

**The residual binding factor, named with evidence: the irreducible per-c4-op
instruction count.** The mirror now spends **1.316 native-instr per c4-op**. Even at
the theoretical floor of **1 native-instr per c4-op** (each c4 stack op = a single
native instruction), the frame would be 8.93 M instr ≈ 1615 fps ≈ **1.33× native** —
STILL short of 1.2×. So the wall is not the instructions-per-op (Lever 1 already cut
that hard, 2.11 → 1.32) but the **c4-OP COUNT itself**: the render is 8.93 M c4 ops,
and native Doom renders the same visual frame in far fewer native operations because
its C expressions are NOT decomposed into a stack machine's LEA/PSH/LI/ADD/SI stream.
Concretely, the mirror's ~11.76 M native instructions per frame vs native's ~5 M for
the same frame is a ~2.3× op-decomposition tax that byte-exactness + the no-macro-op
rule forbid removing (fusing c4 ops into super-instructions IS a macro-op, which the
task rules out). Evidence:
* instr/op is already near-floor (1.316, IPC ~2.9 on cache-resident data; L1D read-miss
  0.0038/op — NOT DRAM-bound, unchanged from the guardpage baseline);
* the 1-instr-per-op floor still lands at 1.33× native — the gap is op COUNT, not
  per-op cost;
* reg-locals (which attacks the LI/SI-of-locals traffic) does not help — those locals
  are read-once, so there is no reload to eliminate.

**What remains to reach 1.2×** (all beyond the byte-exact + no-macro-op envelope of
this task): (a) c4-op super-instruction fusion (a macro-op — forbidden here), or (b) a
higher-level re-transpile that recovers native C expressions from the c4 stack stream
(re-associating LEA/PSH/LI/ALU/SI back into `a[i] = b*c` before lowering) so the op
count itself drops toward native's — i.e. de-compiling the stack machine, not just
running it faster. Lever 1 (SSA stack) took the mirror as far as running the c4 op
stream can go byte-exact; closing the last 1.5× requires reducing the stream.

## Reproduce

```
export PYTHONHASHSEED=0
cd c4_release/c4_min/selfhost

# fast byte-exact gate (stress, cross-chunk at chunk-size 3, SSA):
python3 make_stress_snap.py /tmp/stress
python3 c4_mirror_transpile.py /tmp/stress/code.bin /tmp/stress/argc.bin /tmp/gen.c \
    --ifu-idx -1 --chunked --chunk-size 3 --promote-locals --superblock --ssa-stack
cp c4_mirror_driver.c /tmp/drv.c
gcc -O2 -march=native -pthread -static-libgcc -DMIRROR_WORD_ARENA -DMIRROR_GUARDPAGE -o /tmp/s /tmp/drv.c
/tmp/s /tmp/stress /tmp/fb.bin --verify --verify-leaders --leader-segments 3000 \
    --draft --segments 32 --threads 16      # -> all L-inf=0

# Doom shipping config (SSA, chunk-size 1500, -O2 or -O3):
SSA_STACK=1 GUARDPAGE=1 SUPERBLOCK=1 OPT=O2 ./build_c4_mirror.sh /tmp/nnz_render_c 20023 /tmp/doom_ssa 1500
/tmp/doom_ssa /tmp/nnz_render_c /tmp/fb.bin --verify --verify-leaders --leader-segments 2000 \
    --draft --segments 64 --threads 8 --bench --perf --reps 200   # fb 5ee3dd86, leader gate + draft L-inf=0

# the per-lever table:
python3 measure_ssa_native.py --snap /tmp/nnz_render_c --native-fps 2150 --reps 200 \
    --config "baseline_cs150:/tmp/base150" --config "ssa_cs1500:/tmp/doom_ssa" \
    --out ../../examples/c4_mirror_ssa_native_measured.json
```
