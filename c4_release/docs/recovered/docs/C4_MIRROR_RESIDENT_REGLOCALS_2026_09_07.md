# c4-ABI native MIRROR — RESIDENT register-locals + the decompiler question — byte-exact, MEASURED

**Branch:** `decompile-native` (off `ssa-native`)
**Code:** `c4_min/selfhost/c4_mirror_transpile.py` (`--reg-resident`),
`c4_min/selfhost/build_c4_mirror.sh` (`REG_RESIDENT=1`).
**Measured JSON:** `examples/c4_mirror_resident_reglocals_measured.json`.
**Machine:** AMD Ryzen Threadripper PRO 5975WX (32c/64t), CPU-only, PYTHONHASHSEED=0,
perf_event_paranoid=2, idle. Same 8,934,938-c4-op E1M1 render frame; native anchor =
optimized gcc linuxdoom E1M1 render **0.464 ms / 2150 fps**.
**Golden `174ece66`/`e50521f3`/`1c04c3fd` untouched** — every change is in
`c4_min/selfhost/` + `examples/` + `docs/`.

---

## STEP 0 — the RESIDENT reg-locals commit (`d4ce6c45`): VERIFIED byte-exact + MEASURED

The prior `--reg-locals` flushed every non-escaping local's deferred `st32` at EVERY
basic-block leader, so gcc re-spilled/reloaded the local around every loop back-edge —
a net-negative on Doom (the `ssa-native` doc reported "reg-locals does not help").

`--reg-resident` classifies each flush **MANDATORY vs DEFERRABLE**. A flush is
DEFERRABLE iff its only purpose is a mid-chunk checkpoint-STOP arena (an in-chunk leader
edge); it is MANDATORY iff correctness needs it regardless of stopping (ENT/LEV bp
change, JSR callee-clobber, or control LEAVING the chunk — CHUNK_EXIT/DONE). Deferrable
flushes are wrapped `#ifndef MIRROR_REG_RESIDENT`; the `-DMIRROR_REG_RESIDENT` state-prop
TU build folds them out, keeping the local resident in a register across the whole chunk
(native reg-alloc). Mandatory flushes always emit. Both binaries come from ONE transpile.

### Byte-exact gates — ALL PASS

| gate | stress (cs3 + cs1500) | Doom E1M1 (8.93M ops) |
|---|---|---|
| framebuffer SHA == gcc (`5ee3dd86`) | n/a (no screens) | **YES** (default AND resident) |
| final arena == oracle (`--final-regs` FNV) | `4ae84010aa5cb157` == default == oracle | `d19a2fa89ff5b350` == default == oracle |
| `--verify-leaders` L∞=0 (default binary) | YES | YES (1992 leader segments) |
| draft reassembled == oracle L∞=0 (default) | YES | YES |

The default binary flushes at every leader (drives `--verify`/`--draft`, byte-exact at
every leader). The resident binary is the fps/instr-per-op HEADLINE (observed at
final-state + chunk boundaries — the sparse checkpoints). The escape analysis is sound
on the stress fixture (signed DIV/MOD, escaping vs non-escaping locals, read-after-
nested-call, computed-address arrays, SI/SC, nested calls, char access) and on Doom.

### Measured (EMIT-folded state-prop; same frame; perf HW counter)

| runner (Doom render frame = 8.93 M c4-ops) | fps | ms | **native-instr/c4-op** | ×native (native/this) | IPC | byte-exact |
|---|---|---|---|---|---|---|
| **WORD_ARENA substrate** | | | | | | |
| SSA-baseline (no reg-locals) | 1076 | 0.929 | 1.919 | 2.00× | 3.96 | ✓ |
| reg-locals, per-leader flush | 1107 | 0.903 | 1.721 | 1.94× | 3.66 | ✓ |
| **RESIDENT** | **1206** | **0.829** | **1.378** | **1.78×** | 3.18 | ✓ |
| **GUARDPAGE substrate (shipping)** | | | | | | |
| SSA-baseline (no reg-locals) | 1354 | 0.738 | 1.195 | 1.59× | 3.06 | ✓ |
| **RESIDENT (BEST byte-exact)** | **1367** | **0.732** | **1.130** | **1.573×** | 2.94 | ✓ |

RESIDENT is a byte-exact WIN over the SSA baseline on both substrates (word-arena
1.919→1.378 instr/op, +12 % fps; guardpage 1.195→1.130, +1 % fps — the guardpage gain is
smaller because branch-free loads already removed part of what reg-residency helps). The
guardpage SSA-baseline (1.195 instr/op / 1354 fps / 1.59×) reproduces the prior
pre-decompiler frontier; RESIDENT is the new best byte-exact result at **1.130 instr/op,
1367 fps, 1.573× native**.

---

## The decompiler question — did Stage 1b (expression/statement reconstruction) help? **NO — proven.**

Stage 1b would abstract-interpret each block over a stack of expression TREES so
`LEA;LI;PSH;LEA;LI;ADD;…;SI` collapses to one C statement `store(addr)=a+b;`. The point
was to let gcc register-allocate the intermediate operands across the whole expression.

**But the current transpiler already emits the operand stream as per-op C statements
(`t=ax; ax=ld32(); ax=t+ax; st32(dst,ax)`), and gcc -O2 already fuses them.** Proven by
compiling the two forms side by side (`/tmp/_stage1b_probe.c`):

* `LEA;LI;PSH;LEA;LI;ADD;LEA;LI;SI` as **9 separate per-op C statements** and the
  hand-**fused** `st32(*(bp+24), *(bp+8) + *(bp+16))` compile to **byte-identical**
  machine code (9 instrs: 3 lea, 3 load, 1 `add (mem),reg`, 1 store, 1 ret). gcc's copy
  propagation deletes the PSH `t=ax` copies; load fusion merges `ld32`+`add`.
* A FixedMul-shaped chain (`2×PSH; MUL; SHR`) vs the fused `((int64_t)a*b)>>16` are also
  byte-identical (5 instrs: 2 movslq, imul, mov, sar).

So **Stage 1b adds ZERO** on top of per-op codegen + resident-reg-locals — it changes the
number of C *statements*, which gcc already merges; it does NOT change the number of *c4
ops* executed. It was correctly NOT shipped (complexity for no gain).

---

## Did we reach ≤1.2×? Did instr/op cross below 1? **No, and no — with the math to prove why.**

* Best byte-exact = **1.130 native-instr/c4-op, 1367 fps, 0.732 ms, 1.573× native** —
  short of the 0.557 ms / 1790 fps / 1.2× target by 1.31×.
* instr/op did **not** cross below 1 (it is 1.130 — within 13 % of the 1.0 floor).
* **1.0-instr/op floor (same IPC) = ~1545 fps = 1.39× native** — so even at the
  theoretical floor of exactly one native instruction per c4 op, executing 8.93 M c4-ops
  is still 1.39× native. **To hit 1.2× (1790 fps) at this IPC the frame would have to be
  ≤ 0.86 native-instr/c4-op — below the 1.0 floor — i.e. IMPOSSIBLE while running the
  8.93 M-op stream.**

**The residual binding factor, with evidence: the c4-OP COUNT itself (8.93 M ops), not
per-op cost.** Per-op cost is now floored: 1.130 instr/op, and Stage 1b is proven not to
lower it. The mirror's ~10.1 M native instructions/frame is actually FEWER than native's
own render instruction budget; the mirror is slower only because native's branchy
renderer retires at higher throughput and the mirror still pays a per-c4-op tax. The only
way below 1.2× is to REDUCE the 8.93 M c4-op count, which requires either (a) c4-op
super-instruction fusion (a macro-op — forbidden), or (b) Stage 2: structured-control-flow
+ function-signature recovery so gcc's LICM / inliner (FixedMul etc.) fire and eliminate
whole ops — a much larger change whose byte-exact leader/frame contract (defined over the
c4-op stream) is at risk, and which the op-count math says must ~halve the stream to reach
1.2×. Lever 1 (SSA stack) + resident reg-locals took running the c4 op stream to its
byte-exact floor; closing the last 1.57× requires reducing the stream, not the per-op cost.

## Why Stage 2 (op-count reduction) is BLOCKED by the byte-exact contract itself

The observable contract of this mirror is a **30-byte EMIT frame per c4-op** (one
`emit_frame` per `cyc++`). The gates enforce it step-for-step against the oracle:

* `--verify` compares `N × FRAME_BYTES` byte-for-byte, `N` = oracle c4-op count;
* `--verify-leaders` breaks on `dm != doo` (mirror-vs-oracle **step-count desync**);
* `--draft` reassembly compares each segment's `nsteps × FRAME_BYTES` against the
  oracle's one-pass per-op frames — the whole parallel-fill draft is per-op-frame-aligned.

So the mirror's *executed-c4-op count is pinned equal to the oracle's*. Stage 2's premise
— recover loops/functions so gcc's LICM / inliner ELIMINATE whole c4-ops (e.g. inline
FixedMul, hoist a loop-invariant op) — would make the mirror emit FEWER frames than the
oracle and **fail the byte-exact gate immediately**. You cannot both emit a per-step frame
for op K (which reads its live registers) and have gcc delete op K. Stage 2's op-count
reduction and the per-op-frame contract are therefore **mutually exclusive** under this
pipeline. Reaching ≤1.2× would require a DIFFERENT observation contract (coarser than
per-op frames) — outside the byte-exact-at-this-contract envelope of this task. Not
attempted: it would either violate the gate or redefine the contract.

## Reproduce

```
export PYTHONHASHSEED=0
cd c4_release/c4_min/selfhost
# best byte-exact Doom config (guardpage + resident, cs1500, O2):
GUARDPAGE=1 REG_RESIDENT=1 SSA_STACK=1 SUPERBLOCK=1 EMIT_SPECIALIZE=1 OPT=O2 \
    ./build_c4_mirror.sh /tmp/nnz_render_c 20023 /tmp/doom_res 1500 --promote-locals
# byte-exact gates (default binary drives verify/draft; resident is the fps headline):
/tmp/doom_res          /tmp/nnz_render_c /tmp/fb.bin --verify --verify-leaders \
    --leader-segments 2000 --draft --segments 64 --threads 8   # fb 5ee3dd86, leader+draft L-inf=0
/tmp/doom_res.resident /tmp/nnz_render_c /tmp/fb.bin --verify --final-regs \
    --bench --perf --reps 150   # fb 5ee3dd86, FNV d19a2fa89ff5b350, 1.130 instr/op, ~1367 fps
```
