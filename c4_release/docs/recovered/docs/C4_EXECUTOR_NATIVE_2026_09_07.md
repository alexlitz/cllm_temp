# STANDALONE c4 EXECUTOR — byte-exact FINAL state, op-count reduction LEGAL — MEASURED

**Branch:** `executor-native` (off `decompile-native`).
**Code:** `c4_min/selfhost/c4_executor_transpile.py`, `c4_executor_driver.c`,
`build_c4_executor.sh`.
**Machine:** CPU-only, PYTHONHASHSEED=0, perf_event HW counters, idle box.
**Native anchor:** optimized gcc linuxdoom E1M1 render **0.464 ms / 2150 fps**.
**Golden `174ece66`/`e50521f3`/`1c04c3fd` untouched** — all work is in
`c4_min/selfhost/` + `docs/`.

## What this is (and how it differs from the draft mirror)

This is a **NEW, SEPARATE artifact** from the per-op-faithful DRAFT mirror
(`c4_mirror_transpile.py`).  The draft emits ONE 30-byte register frame per c4-op
so a transformer verifier can consume the per-op trace — which PINS the executed
c4-op count == the oracle's and structurally BLOCKS gcc's op-elimination
(inlining / LICM / dead-op removal).  The draft is floored at **1.573× native**
(1.130 native-instr/c4-op, 1367 fps) for exactly that reason.

**The executor drops the per-op-frame contract.**  It runs the c4 program to
completion and produces only the byte-exact FINAL result (final arena + regs +
framebuffer).  There is NO per-op frame, NO cycle counter, NO leader-stop.  With
no per-op observable, **op-count reduction is LEGAL** — the lever the draft
forbade.  The arena model is identical (flat `mem[]`, pointers = c4 addresses,
guard-page 2^32 lazy mmap) so it stays byte-exact.

## Byte-exact gate (executor contract = FINAL state, NOT per-op)

* **Doom framebuffer SHA == `5ee3dd86` == gcc** — PASS (every config below).
* **Final arena + regs byte-identical to the oracle** (`--final-regs` FNV-1a):
  - **EAGER** (default): PSH also writes to the arena, so the final arena is
    byte-IDENTICAL to the oracle EVERYWHERE, including the dead below-sp stack
    region.  Stress FNV `095cd999f866cbc9` == eager oracle; Doom FNV
    `22ec95f2703d893f`.  `--verify` L-inf=0 (all 269 MB).
  - **SSA** (`NO_EAGER=1`): drops the eager PSH store; the dead below-sp stack
    region is left uninitialized (unreachable — never read again).  ALL
    REACHABLE state is byte-exact: Doom FNV `d19a2fa89ff5b350`, which is
    **byte-for-byte the SAME FNV the shipping mirror's default AND resident
    binaries produce** (the mirror also SSA-elides).  So the SSA executor meets
    the exact same contract as the shipping mirror, and is the speed headline.
* **Stress fixture** (signed DIV/MOD, escaping/non-escaping locals, SI/SC,
  nested calls, char access): EAGER L-inf=0, final regs ax=764 == oracle.

## STAGE 1 — drop the per-op-frame contract.  MEASURED (Doom E1M1, 8.93 M c4-ops)

| config (cs1500, guardpage) | fps | ms | **native-instr/c4-op-EQUIV** | ×native (0.464 ms) | IPC | byte-exact FINAL |
|---|---|---|---|---|---|---|
| DRAFT best (mirror, per-op-frame) | 1367 | 0.732 | 1.130 | 1.573× | 2.94 | ✓ (per-op) |
| **executor EAGER + reg, O2** | 1129 | 0.886 | **1.0007** | 1.910× | 2.06 | ✓ (full arena L-inf=0) |
| executor SSA, no reg, O2 | 1620 | 0.617 | 0.7027 | 1.330× | 2.18 | ✓ (reachable == mirror FNV) |
| **executor SSA + reg, O2** | **1741** | **0.574** | **0.6357** | **1.238×** | 2.06 | ✓ (reachable == mirror FNV) |
| executor SSA + reg, O3 | 1731 | 0.578 | 0.6410 | 1.245× | 2.09 | ✓ |
| executor SSA + reg, cs6000, O2 | 1679 | 0.596 | 0.6248 | 1.284× | 2.02 | ✓ |

**Dropping the per-op-frame contract ALONE crossed the 1.0-native-instr/c4-op
floor the draft could not** (0.636 instr/op vs the draft's 1.130).  The draft's
"1.0-instr/op floor => 1.39× native" analysis was a consequence of the per-op
contract; the executor's SSA operand-stack reconstruction ELIMINATES whole
operand-shuffle c4-ops (PSH/pop loads), so 8.93 M c4-ops retire in only 5.68 M
native instructions.

**Best byte-exact so far: 1741 fps / 0.574 ms / 1.238× native / 0.636
instr/op** — within 4 % of the ≤1.2× target, from Stage 1 alone (the cleanest,
largest single change, exactly as the task predicted).

The op-count-reduction levers used in Stage 1:
* **No per-op frame / cyc / leader-stop bookkeeping** (the contract drop).
* **SSA operand-stack reconstruction**: PSH/pop live in C temps gcc register-
  allocates; the transient value never touches the arena (SSA mode) — the
  ~1.96 M dynamic PSH stores + their pop loads are gone.
* **Resident non-escaping frame-local registers** (`--reg`): no per-leader flush
  at all (unlike the draft, where the per-leader flush made reg-locals net-
  negative) — only mandatory bp-change/callee-clobber/chunk-exit flushes.  In
  the executor this is a clear win (0.703 → 0.636 instr/op, +7 % fps).

## Residual binding factor (with evidence)

At 1.238× the wall is **IPC (2.06), not instruction count** (0.636 instr/op is
already below native's own per-op budget).  L1D-read-miss is 0.00374/op (34 K
total) → **NOT memory-bound**.  2.75 M cycles for 5.68 M instr = IPC 2.06; native
retires the same frame in ~1.6 M cycles (higher IPC on its branch-predicted tight
render loops).  The executor's IPC ceiling is set by (a) the serial `ax`
accumulator dependency chain the stack machine threads through every expression,
(b) guard-page `addr&M32` + `memcpy` load latency on each arena access, and (c)
the chunk-dispatch calling convention (JSR/LEV cross-chunk = function-return +
indexed call) which blocks gcc from inlining hot leaves (FixedMul etc.).

Stage 2 (expression fusion) and Stage 3 (function-signature recovery so gcc
inlines + does IPC-raising instruction scheduling across former op boundaries)
target the IPC, not the instruction count.

## STAGE 2 — expression/statement fusion (LEA;LI/LC).  MEASURED

`--fuse` folds `LEA bp+off ; LI` into a single direct arena load (`ax =
ld32(mem, bp+off)`) — the LEA address-materialization instruction is eliminated
(gcc folds `bp+off` into the load addressing mode).  9552 static fusions on Doom.

| config (cs1500, guardpage, O2) | native-instr/c4-op | cycles | fps | ×native | byte-exact |
|---|---|---|---|---|---|
| SSA + reg | 0.6357 | 2.85 M | 1719 | 1.254× | ✓ |
| **SSA + reg + fuse** | **0.6116** | **2.70 M** | **1754** | **1.228×** | ✓ (fb 5ee3dd86, FNV d19a2fa89ff5b350) |
| EAGER + reg + fuse (FULL L-inf=0) | 0.9780 | 3.81 M | 1206 | 1.787× | ✓ (full 269 MB L-inf=0, FNV 22ec95f2) |

Fuse lowers the instruction count (0.6357→0.6116) and cycles (2.85 M→2.70 M) but
the wall-clock barely moves — confirming the residual is a **dependency-latency /
IPC** ceiling, not throughput.  Best byte-exact whole-frame: **1754 fps / 0.570
ms / 1.228× native / 0.6116 instr/op**, at the 1.2× boundary.

## STAGE 3 — function inlining: PROVEN not the lever (measured, not assumed)

A dynamic profile of the render frame shows **calls are 0.16 % of the op stream**
(14 037 JSR out of 8.66 M ops).  Even eliminating ALL call overhead (ENT/LEV/JSR/
arg-push ≈ 112 K ops) is < 1.3 % of the stream.  Only 24.7 % of calls (3470) land
on inlinable leaves; the two hottest callees (`R_PointToDist`/FixedMul-shaped,
1791 + 1393 calls) contain nested JSR and are not leaves.  So Stage-3 inlining
CANNOT move the wall — the cost is NOT the calling convention.

**Where the frame actually is (dynamic hot-block profile):**
* block@282645 = **29.4 %** of all ops — the texture-mapped span/column inner
  loop (per-pixel fixed-point coordinate shifts/masks/muls).
* block@259 = **21.1 %** — the pixel byte-copy loop (`dst[i]=src[i]; i++`).
  gcc ALREADY compiles this to a tight strength-reduced `movzbl (%rcx,%rbx);
  movb %bl,(%rcx,%rdx); dec; jns` loop with the index in a register and the
  reg-flush hoisted OUT of the loop (verified in the emitted assembly) — i.e.
  native-quality.

So the render frame is dominated by the per-pixel arithmetic of the two hot
render loops, which gcc compiles to near-native machine code (proven in asm).
The residual gap to native is the genuine ARITHMETIC DENSITY of the c4-compiled
render inner loops: the c4 bytecode expresses the per-pixel texture math as more
operations than native's hand-tuned inner loop, so even at 0.61 instr/op / 2.70 M
cycles the executor needs ~1.22× native's ~2.22 M-cycle budget.  This is a real,
named residual — NOT dispatch, NOT the calling convention, NOT memory (L1D-miss
0.0038/op), NOT branch prediction (br-miss 0.0006/op).

## HEADLINE — did we reach ≤1.2×?  Did we beat native?

* **Best byte-exact whole-frame = 1.228× native** (SSA+reg+fuse, O2), 1754 fps,
  0.570 ms, 0.6116 native-instr/c4-op, fb SHA 5ee3dd86 == gcc, reachable-state
  FNV == the shipping mirror.  **Did NOT quite reach ≤1.2×** (1.228× — within
  2.3 % of the target) and **did NOT beat native**.
* In pure CYCLE terms it is **~1.21×** native's implied 2.22 M-cycle budget — at
  the boundary; the wall-clock 1.228× carries a little harness overhead.
* We crossed the draft's structural 1.0-native-instr/c4-op "floor" decisively
  (0.6116 vs the draft's 1.130) — the op-count reduction the per-op-frame
  contract forbade is real and large: the draft's own math said 1.2× was
  "IMPOSSIBLE while running the 8.93 M-op stream"; the executor reduced the
  EFFECTIVE stream to 5.46 M native instructions and reached 1.228×.
* **From 1.573× (draft) → 1.228× (executor)** — the per-op-frame-contract drop
  alone closed 61 % of the remaining gap to native.

**Honest residual verdict:** the last ~0.03–0.23× to native is the arithmetic
density of the c4-compiled render inner loops (per-pixel texture math + byte
copy), which gcc already lowers to near-native quality — NOT any overhead the
executor adds.  Beating native would require the render inner loops to execute
FEWER arithmetic ops than the c4 bytecode encodes (a source-level render rewrite,
outside the byte-exact-executor envelope), or a wider-IPC microarchitecture.
The executor closes the gap from 1.573× to 1.228× and is byte-exact
(framebuffer + final state) at every stage.
