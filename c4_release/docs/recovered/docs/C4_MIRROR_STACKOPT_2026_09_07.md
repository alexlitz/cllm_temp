# c4-ABI native MIRROR — abstract operand-stack promotion — byte-exact, MEASURED

**Branch:** `mirror-stackopt` (off `c4-mirror-c-runtime`)
**Code:** `c4_min/selfhost/c4_mirror_transpile.py` (`--promote`),
`c4_min/selfhost/c4_mirror_driver.c` (`--perf` HW instr counter),
`c4_min/selfhost/make_stress_snap.py` (all-op correctness fixture),
`c4_min/selfhost/measure_stackopt.py` (a/b/c/d orchestrator).
**Measured JSON:** `examples/c4_mirror_stackopt_measured.json`.
**Machine:** 64-core workstation, CPU-only, PYTHONHASHSEED=0.
**Golden `1c04c3fd`/`e50521f3`/`174ece66` byte-identical** — all work is confined to
`c4_min/selfhost/` + `examples/` + `docs/`, off every neural build path.

---

## The optimization

The c4 operand stack (the transient PSH/pop used to evaluate expressions) **never
has its address taken** — `LEA` is only bp-relative (frame locals) or IMM/global —
so a PSHed value is pure SSA and can live in a C **temporary** instead of the
`mem[]` arena. The baseline mirror emits, per push/pop pair, a store + a *reload
through `mem[]`*; that load-after-store through an aliasable array is exactly what
defeats gcc's CSE / value-tracking. Promoting the operand stack to C locals removes
the reload and the `sp` bookkeeping.

**Transpile-time abstract stack.** The transpiler simulates the operand stack at
compile time (a Python list of C-temp names):

* `PSH` keeps `ax` in a C temp AND writes it eagerly to the arena at the oracle's
  post-push `sp` position (`sp - depth*STRIDE`); only the `sp` *decrement* is
  deferred. (The eager store keeps the arena — including the dead transient stack
  slots below the final `sp` — byte-exact; the win is the eliminated *reload*, not
  the store.)
* a binary ALU op / `SI` / `SC` **pops the temp** (`ax = t3 + ax;`) instead of
  `ld32(mem,sp)` + `sp += STRIDE` — no arena load, `ax` stays in a register, and
  gcc folds/CSEs the whole promoted run.
* the FRAME (ENT/ADJ/LEV/LEA-bp/LI/LC/SI/SC-to-real-addr) is **unchanged** — it
  stays in the arena for byte-exactness.

**Correctness invariant (the whole proof):**

```
real_sp  ==  oracle_sp  +  STRIDE * abstract_depth
```

`abstract_depth` is a **compile-time constant** at every op, so (1) the per-step
30-byte register FRAME uses `sp - depth*STRIDE` (a folded constant) and is
byte-exact even in `EMIT=1` mode, and (2) whenever `sp` becomes **observable** —
`JSR/ENT/ADJ/LEV/READ/LSEEK` or a control edge `JMP/BZ/BNZ` — or a block ends, we
**spill**: `sp -= depth*STRIDE` (a single folded subtract; the values were already
written eagerly), resetting depth to 0 so the successor block reads its operands
from the arena. Every basic-block **leader is a control target**, so abstract depth
is 0 at block entry; spilling at every block exit makes the promotion
**correct-by-construction across all control flow** — no whole-block fallback is
needed. A pop with an empty abstract stack (**underflow** — the operand was pushed
in a predecessor block and left in the arena) reads `ld32(mem,sp)` exactly like the
un-promoted path (and depth==0 there ⇒ `real_sp==oracle_sp`).

This handles the hard c4 patterns where the operand stack is NOT empty at a block
boundary — function-call **arguments** that live on the stack across a `JSR` (read
by the callee via bp-relative LEA), and the **ternary / `&&`/`||`** branch-across-a-
live-push — by spilling before the edge (verified below).

## Promotion coverage (Doom render span)

```
blocks 10,975  |  PSH total 159,207  |  promoted-to-C-temp 153,645 (96.5%)
             spilled-at-boundary 5,562  |  underflow-pops 1,133
```

**96.5 % of all operand-stack pushes are promoted to C temporaries**; only 3.5 %
cross an sp-observable boundary and pay a folded `sp` subtract. No block falls back
to the arena path — the spill-at-boundary design makes every block promotable.

## Byte-exact gates (verified BEFORE any speed claim)

| program | steps | arena L∞=0 | frame trace == | fb SHA |
|--|--:|:--|:--|--|
| simple (2+3·4 + sum loop) | 25,045 | **YES** | **YES** | n/a |
| stress (all binary ALU incl signed DIV/MOD on negatives, all 6 comparisons, SHL/SHR, bitwise, SI/SC, ternary branch-across-live-push, nested calls, loops) | 6,782 | **YES** | **YES** | n/a |
| stress @ chunk-size=3 (forces cross-chunk edges mid-expression) | 6,782 | **YES** | **YES** | n/a |
| **DOOM** (render span, every c4 instr, NO macro-ops/fold) | **8,934,938** | **YES** | **YES** | **`5ee3dd86` == gcc** |

Draft (checkpoint + parallel-fill with mid-stream resume at leaders): **reassembled
== oracle L∞=0** for all four. The stress fixture (`make_stress_snap.py`) exists
specifically to hammer the promotion's hard cases; it caught two real bugs during
development (a dead-stack-garbage arena mismatch → fixed by eager-store; a
branch-across-live-push desync → fixed by spill-before-every-edge).

## Speed — MEASURED, same machine, idle (exact HW retired-instruction counts)

The driver's `--perf` mode wraps the state-prop with a `perf_event_open`
`PERF_COUNT_HW_INSTRUCTIONS` counter — **exact retired instructions**, deterministic
and contention-independent (far better than an assumed IPC).

| runner (Doom render span, one frame = 8.93 M c4-ops) | c4-ops/s | fps | **native-instr / c4-op** |
|--|--:|--:|--:|
| oracle (c4-bytecode `switch` dispatch) | 481 M | 53.8 | 35.50 |
| **(a) baseline mirror** (native cflow, arena round-trip) | **705 M** | **78.9** | **19.02** |
| **(b) stack-promoted mirror** | **915 M** | **102.4** | **14.82** |
| (c) JIT reference — *cited* (see note) | 1367 M | 153.0 | — |
| (d) native-C `switch` interpreter — *reference, NOT a ceiling* | 450 M | 50.4 | — |

* **Stack promotion: 1.30× faster** (705 → 915 M c4-ops/s; 78.9 → 102.4 fps), and
  **exactly 4.20 fewer native instructions per c4-op** (19.02 → 14.82, a **22 %**
  cut / 1.28× fewer). The instr/op number is the honest, deterministic measure; the
  ips speedup tracks it (the residual is memory-latency, not instruction count).
* Over the un-optimised `switch` dispatch the promoted mirror is **1.90×**.
* Draft aggregate (byte-exact, reassembled==oracle): sequential **checkpoint 76 →
  103 fps** (+35 %, this is the exact bottleneck the mirror targets); **aggregate
  42 → 46 fps**. The parallel fill (~84–95 fps) is DRAM-bandwidth-bound on the
  268 MB frame emit and is unchanged by the compute-side stack-opt.

**Compile time (parallel `-O2`, 180 chunks):** baseline ≈ 9m49s, promoted ≈ 11m49s
(the promoted chunks emit more C per op, so gcc spends ~20 % longer). Kept chunked
(180 chunks) so no single TU OOMs — a single 166 MB TU still OOM-kills.

### (c) JIT reference — honest scope
1367 M ips is **cited** from `jit-c4-smc` (`docs/JIT_C4_SMC_2026_09_07.md`), measured
on a **552,345-instruction title run** (the doc states the state-prop ips is
workload-independent). It is the same c4 datapath but a different snapshot, so it is
a reference point, not a same-run number. **The promoted mirror (915 M) does NOT
beat the JIT (1367 M)** — it reaches ≈ 67 %. That is expected: the JIT additionally
eliminates the per-instruction *code fetch* (the block body IS the code) and the
PC/cycle bookkeeping between blocks, which the transpiled mirror still pays at
chunk-function-return boundaries. The mirror's advantage is that it is a portable C
source (compiles anywhere, no runtime codegen) and integrates directly into the
checkpoint/parallel-fill draft.

## How close to native source did we get — and the next lever (honest)

**The true native-source ceiling is not 1:1 wall-time-comparable to this span.** A
native gcc build of linuxdoom renders the *same visual frame* but does NOT decompose
each C expression into c4 stack ops — so "8.93 M c4-ops" has no native counterpart,
and a native frame wall-time compared against it would be apples-to-oranges. (The
native-C `switch` interpreter measured here, 450 M ips / 50 fps, is *slower* than
the mirror — it is a per-instruction interpreter, oracle-class, NOT a native-source
ceiling.) Native gcc doom is well past realtime; the meaningful question is how much
of the *mirror's* remaining per-c4-op overhead the stack-opt removed and what's
left.

* **What the stack-opt closed:** the operand-stack arena round-trip. Baseline spent
  19.02 native-instr/c4-op; the promoted mirror spends 14.82 — a **22 % cut**,
  removing the store+reload+sp-bookkeeping of 96.5 % of pushes. gcc can now keep
  `ax` and the operand temps in registers and CSE/fold across the promoted run.
* **What remains (the next lever):** the **frame-local reload redundancy** that
  `mem[]` aliasing still blocks. Every `LI`/`LC` of a bp-relative local, and every
  `SI`/`SC` to one, still goes through `ld32/st32(mem, bp+off)` — a byte-assembled
  load/store into an aliasable array, so gcc cannot register-promote a frame local
  across statements (it must assume any `st32` may alias any `ld32`). **The next
  lever is escape-analysis promotion of frame locals**: a bp-relative slot whose
  address is never taken (never PSHed as an operand, never passed to a callee that
  keeps a pointer) is also pure-SSA-per-frame and could live in a C local across the
  function body, collapsing the LI/SI-of-locals traffic the same way this work
  collapsed the operand stack. That is a larger analysis (it must track per-frame
  liveness across the ENT/LEV boundary and the LEA-of-local cases), but it targets
  the dominant remaining arena traffic and would push the mirror substantially
  further toward native — likely into JIT-competitive territory since it also cuts
  the data-touch count the JIT still pays.

## Verdict

Abstract operand-stack promotion is **byte-exact on Doom** (arena L∞=0, frame trace
==, fb SHA `5ee3dd86` == gcc) and on a hard all-op stress fixture, promotes **96.5 %**
of operand-stack pushes with **zero block fallback**, and delivers a **measured
1.30× state-prop speedup** (705 → 915 M c4-ops/s, 78.9 → 102.4 fps) with an **exact
22 % cut in native instructions per c4-op** (19.02 → 14.82). It does **not** yet beat
the JIT's cited 1367 M ips (reaches ≈ 67 %); the next lever — escape-analysis
promotion of frame locals to collapse the `mem[]`-aliased LI/SI-of-locals traffic —
is the identified path to close the rest.

## Reproduce

```
export PYTHONHASHSEED=0
cd c4_release/c4_min/selfhost

# correctness on a hard all-op fixture (fast):
python3 make_stress_snap.py /tmp/stress_snap
python3 c4_mirror_transpile.py /tmp/stress_snap/code.bin /tmp/stress_snap/argc.bin \
    /tmp/gen.c --ifu-idx -1 --chunked --chunk-size 1500 --promote
# (build with the driver #include'ing /tmp/gen.c; run --verify --draft) -> L∞=0

# Doom: baseline vs promoted (each ~10 min parallel -O2 build):
./build_c4_mirror.sh /tmp/nnz_render_c 20023 /tmp/mirror_doom_base  1500
./build_c4_mirror.sh /tmp/nnz_render_c 20023 /tmp/mirror_doom_promo 1500 --promote
python3 measure_stackopt.py --snap /tmp/nnz_render_c \
    --base /tmp/mirror_doom_base --promo /tmp/mirror_doom_promo \
    --reps 8 --native-ips 450277617 --promoted-pct 96.5 \
    --out ../../examples/c4_mirror_stackopt_measured.json
```
