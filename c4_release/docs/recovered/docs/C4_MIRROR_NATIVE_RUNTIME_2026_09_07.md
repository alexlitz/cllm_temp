# c4-ABI native MIRROR runtime — byte-exact, dispatch-floor collapsed — MEASURED

**Branch:** `c4-mirror-c-runtime`
**Code:** `c4_min/selfhost/c4_mirror_transpile.py` (the transpiler),
`c4_min/selfhost/c4_mirror_driver.c` (verify/bench/draft harness + oracle),
`c4_min/selfhost/make_simple_snap.py` (simple-program snapshot generator),
`c4_min/selfhost/build_c4_mirror.sh` (general build driver).
**Measured JSON:** `examples/c4_mirror_doom_measured.json`.
**Machine:** Threadripper (64 cores, 125 GB). CPU-only. PYTHONHASHSEED=0.
**Golden `1c04c3fd`/`e50521f3`/`174ece66` byte-identical** (work is confined to
`c4_min/selfhost/` + `examples/` + `docs/`, off every neural build path).

---

## The task, in one line

Build a **C runtime that MIRRORS the c4 VM's memory model** — a c4-ABI native
compile — so the fast sequential state-propagation runs the program's C
**natively** (native control flow, gcc `-O2`, **NO** c4-instruction dispatch)
yet produces the **BYTE-EXACT c4 memory arena**, seed-able for the
checkpoint/parallel-fill draft. This dissolves BOTH walls the prior session
found: the native-pointer mismatch **and** the dispatch-bound floor.

## Verdict up front

**Both walls dissolved, byte-exact throughout, proven GENERAL (simple program)
and on DOOM.**

| | prior (this session's measurements) | c4-ABI mirror (this work) |
|--|--|--|
| pointers | native ptr ≠ c4 addr → seed byte-exact-INFEASIBLE (37 % pointer-valued seed needs a whole-heap relocation map) | **pointers ARE c4 addresses** (arena offsets); arena == c4 arena bit-for-bit — no relocation, byte-exact by construction |
| control flow | per-c4-instruction `switch` dispatch over 8.93 M steps (the binding floor) | **native C control flow** (fall-through + goto per basic block); ~all steps native, one indirect branch per function return only |
| Doom state-prop | 53–62 fps (dispatch-bound) | **76.5 fps** (native) — **1.44× on IDENTICAL work** |
| Doom sequential checkpoint | 56 fps | **77 fps** |
| Doom aggregate draft | 32.8 fps (switch baseline, same recon path) | **41 fps** |
| byte-exact | fb SHA `5ee3dd86` == gcc | **same SHA `5ee3dd86` == gcc**, mirror arena == c4 arena L∞=0, fill == oracle trace L∞=0 |

---

## The mechanism — the c4-ABI mirror in native C

The prior session's own `run_slice()` IS the byte-exact c4-bytecode interpreter,
and its measured floor is **instruction-dispatch over 8.93 M steps** (a
mispredicted indirect branch per op; the 2.4 MB working set is cache-resident,
so it is NOT arena-latency-bound). Two facts follow:

1. **The pointer wall is a red herring if you keep the c4 memory model.** The
   reason native-gcc-Doom can't seed byte-exact is that gcc stores *native*
   pointers where the c4 arena holds *c4 addresses*. So don't compile to native
   pointers — compile to the **c4 memory model**: one flat `uint8_t mem[N]`
   arena, and **every pointer is a c4 address = an arena offset**, every load /
   store goes through `ld32/st32/ld8/st8(mem, addr)`, and `int == pointer == c4
   word` (32-bit). Then the native program's memory **is** the c4 VM's arena,
   bit-for-bit — no relocation map, byte-exact by construction.

2. **The dispatch wall falls if control flow is native.** The c4 bytecode's
   control flow is compile-time-known: JMP/BZ/BNZ/JSR immediates are target
   instruction indices. So **transpile the c4 bytecode into native C** where:
   * each c4 op's semantics are emitted inline (over the arena, at c4 addresses);
   * sequential ops **fall through**; JMP/BZ/BNZ/JSR become **`goto L<target>`**;
   * JSR/ENT/LEV keep the c4 calling convention EXACTLY (push the return
     PC-word / old-bp onto the arena stack; LEV pops them) so saved return
     addresses and frame links in the arena are byte-exact;
   * **LEV** (return to a runtime pc on the stack) is the **only** indirect
     branch — one computed-goto over a label table per function return, ~1 % of
     ops, NOT a per-instruction dispatch.

This is the **transpiler-backend** path (option 1 in the task, the general one):
it consumes the c4 bytecode (`code.bin`) that the c4 transpiler already emits for
**every** c4 program, so it is general for any C-transpiled c4 program by
construction.

### Making it compile: basic-block merge + chunked split

* **Basic-block merge.** Only branch/call/return **targets** are leaders; straight-
  line runs are merged into one native block (no label). Collapses Doom's 554,730
  labels → **10,883 leaders (2 %)**. Non-leaders in the label table point at a
  BADPC trap (never dereferenced).
* **Chunked split (for big programs).** A single 554K-op function is
  superlinearly pathological for gcc (a 166 MB translation unit: 13–20 min then
  OOM-killed at `-O0/-O1/-O2`, cc1 2–4 GB). So split the program into **per-chunk
  functions** — each `chunk_K` runs native control flow internally and RETURNS pc
  when control leaves the chunk; a tiny dispatcher maps pc→chunk. Emitted as
  **separate `.c` files** (`mirror.h` + `mirror_tables.c` + `mirror_chunk_NNNN.c`
  + `mirror_run.c`) that compile in **parallel** and link. Doom: 180 chunks
  (~1,500 instrs each), parallel gcc `-O2` ≈ 8 min. A hard-cap splitter promotes
  a leader inside a giant fall-through region (Doom had a 125K-instruction linear
  stretch with 2 leaders) so no single chunk defeats the split.
* **Resume-safety for the draft.** Checkpoints must resume at a leader (a
  merged-away non-leader has no label for the computed-goto). The checkpoint pass
  runs `stop_at_leader=1`: after `want` steps it keeps going until pc is a leader
  — a handful of extra steps folded into the segment, byte-exact.

---

## Byte-exact proof (this is THE claim — verified BEFORE any timing)

The driver runs BOTH the **oracle** (a `switch`-dispatch c4 interpreter, semantics
identical to `run_slice` = the c4 VM) and the **mirror**, from the identical
snapshot, and asserts:

* **arena L∞=0** — `memcmp(oracle_arena, mirror_arena, 269 MB) == 0`;
* **frame trace ==** — the full 30-byte/step register-frame stream is identical;
* **final registers ==** (ax/sp/bp/pc);
* **framebuffer SHA == gcc**.

| program | instrs | steps | mirror arena == c4 arena | frame trace == | fb SHA |
|--|--:|--:|:--|:--|--|
| simple (2+3·4 then a sum loop; LEA/IMM/PSH/SI/LI/ADD/MUL/LT/BZ/JMP/ENT/LEV/JSR + the c4-address pointer path) | 64 | 25,045 | **YES L∞=0** | **YES** | n/a |
| **DOOM** (render span) | 554,730 | 8,934,938 | **YES L∞=0** | **YES** | **`5ee3dd86` == gcc** |

The draft's parallel fill, seeded from mirror checkpoints, **reassembles ==
oracle one-pass trace, L∞=0** (both programs). So the whole claim holds: the
mirror's arena IS the c4 arena, and a fill seeded from a mirror checkpoint
reproduces the identical c4 token trace / framebuffer.

---

## Speed — the dispatch floor collapses

**Doom render span, pure state-prop (identical instruction stream + memory):**

| runner | fps | ips |
|--|--:|--:|
| oracle (c4-bytecode `switch` dispatch) | **53.1** | 475 M |
| **c4-ABI mirror (native control flow)** | **76.5** | **684 M** |
| speedup | **1.44×** | |

The mirror runs the SAME 8.93 M c4 semantics with native branches instead of a
per-instruction indirect dispatch — **+44 %**, confirming the prior session's
diagnosis that the floor was dispatch/branch-prediction-bound (not arena
latency). (This is honest: it is the *portable* transpile, not hand-tuned; a
threaded-code JIT of the hot loop could push further.)

Simple program: mirror **2.25×** the switch oracle (44,859 vs 19,978 fps) — the
collapse is even larger where the working set is trivially cache-resident.

## Aggregate draft (mirror checkpoint + parallel fill), Doom render span

| pass | prior switch baseline | c4-ABI mirror |
|--|--:|--:|
| sequential checkpoint (state-prop + delta) | 56.0 fps | **77.5 fps** |
| parallel fill (64 threads, emit) | 78.9 fps | 87.2 fps |
| **AGGREGATE draft** | **32.8 fps** | **41.0 fps** |

The mirror lifts the **sequential checkpoint** — the exact bottleneck the prior
work identified — from 56 → 77 fps, and the aggregate from 33 → 41 fps
(byte-exact, SHA==gcc, reassembled==oracle L∞=0). The remaining aggregate cap is
now the **parallel fill** (~87 fps, DRAM-bandwidth-bound per the prior finding —
the 268 MB frame emit dominates), not the sequential checkpoint.

---

## Generality verdict

**General for ANY c4 program, by construction** — the transpiler consumes the c4
bytecode every program compiles to, and the c4-ABI memory model (flat arena +
c4-address pointers + int==ptr==word) is exactly the c4 VM's model. Proven on a
hand-built simple program (all core opcodes + the pointer path) AND on Doom (the
full render program, every c4 instruction fully computed — NO macro-ops, NO
fold). The one construct that does not map to a *native pointer* — the c4 idiom
`sizeof(int)==sizeof(ptr)` — is exactly what the c4 memory model preserves here
(everything is a 32-bit arena offset), which is *why* the mirror is byte-exact
where a native-gcc build is not.

Practical caveat (honest): a 554K-op program is a heavy gcc compile even split
(≈8 min parallel `-O2`). This is a build-time cost of the fully-inlined
transpile, not a correctness or run-time limit; smaller chunks / `-O1` trade some
run speed for faster builds.

## Honest scope

* NO macro-ops, NO fold — every c4 instruction is fully computed in native C.
* NOT dense — the mirror is the sparse per-instruction c4 datapath in native
  control flow; the arena is the flat c4 word array.
* The mirror replaces the *state-propagation / checkpoint* dispatch. The parallel
  c4 fill (the transformer-input token frames) is unchanged and stays the
  aggregate cap (DRAM-bandwidth-bound frame emit). Crossing realtime whole-frame
  still needs the per-step op-fold / render super-instruction levers this
  deliberately does not use — but the *dispatch* floor, which those prior docs
  called the real remaining wall for a faster draft, is now collapsed and the
  seed is byte-exact-general.

## Reproduce

```
export PYTHONHASHSEED=0
cd c4_release/c4_min/selfhost

# simple program (proves the mechanism byte-exact, general):
python3 make_simple_snap.py /tmp/simple_snap 1000
./build_c4_mirror.sh /tmp/simple_snap -1 /tmp/mirror_simple
/tmp/mirror_simple /tmp/simple_snap /tmp/fb.bin --verify --bench --draft

# Doom render span (byte-exact + dispatch-floor collapse):
#   /tmp/nnz_render_c holds code.bin/argc.bin/snap_mem.bin/snap_meta.json
#   (ifu_idx = ifu_pc>>3 = 20023 for this snapshot)
./build_c4_mirror.sh /tmp/nnz_render_c 20023 /tmp/mirror_doom 1500
/tmp/mirror_doom /tmp/nnz_render_c /tmp/doom_fb.bin \
    --verify --bench --draft --segments 64 --threads 64 --json out.json
sha256sum /tmp/doom_fb.bin    # 5ee3dd86… == gcc
```
