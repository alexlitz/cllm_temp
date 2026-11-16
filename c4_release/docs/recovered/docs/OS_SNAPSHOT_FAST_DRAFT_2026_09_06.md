# OS-primitive snapshot + faster-native state-prop Doom draft — MEASURED

**Branch:** `os-snapshot-fast-draft`
**Prototypes:**
* `examples/clever_gameplay_os_snapshot_draft.c` — fork()/COW per-checkpoint + parallel fill
* `examples/clever_gameplay_checkpoint_parallel_draft.c` — prior interpreter-delta draft (baseline, reproduced)
**Measured JSON:** `examples/os_snapshot_fork_measured.json`
**Machine:** Threadripper (64 cores, 125 GB RAM). CPU-only. PYTHONHASHSEED=0.
**Golden `1c04c3fd`/`e50521f3`/`174ece66` byte-identical** (standalone `examples/`
+ `docs/`, off every neural build path). NO macro-ops, full no-fold — every c4
instruction fully computed. Byte-exact: fb SHA `5ee3dd86` == gcc, reassembled
token trace == naive one-pass, L∞=0, verified BEFORE every timing.

## The task, in one line

Prototype + measure the refined draft — **OS-primitive memory snapshots
(fork/COW) + a FASTER-native state-propagation pass + parallel fill** — to see
whether it crushes the sequential checkpoint floor the prior prototype hit
(prior: ~57 fps state-prop / 30 fps aggregate / 23 fps naive, render span).

## Verdict up front

**The sequential floor did NOT collapse, and the two headline levers are
REFUTED by measurement:**

1. **fork()/COW per-checkpoint is the WRONG primitive** — it is **2,600× more
   expensive** to create a snapshot than the prior `mmap(MAP_PRIVATE)` COW, and
   sinks the aggregate to **0.50 fps (0.02× naive — 45× WORSE)**. Byte-exact
   still holds (the mechanism is correct; the cost is fatal).
2. **native-gcc-Doom seeding is byte-exact-INFEASIBLE in one run** — the render
   read-set is small (12,264 words) but **37 % of it is c4-pointer-valued**, and
   a native gcc build stores *native* addresses there. Seeding byte-exact needs
   a full native→c4 pointer-relocation map over Doom's entire live heap graph.
   The layout-preserving native seeder that IS byte-exact is just the
   compiled-c4 interpreter — i.e. lever 2a, already at ~62 fps.
3. **A corrected binding factor** (this doc's real contribution): the sequential
   state-prop floor is **DISPATCH / branch-prediction-bound over the 8.93 M
   instructions**, NOT "memory-latency-bound over the 269 MB arena" as the prior
   doc concluded. The render touches only **2.4 MB (0.9 %) of the arena** — the
   hot working set is cache-resident. Proof: three interpreter dispatch styles
   give 46.8 / 55.1 / 61.8 fps on the *identical* instruction stream and memory.

The best byte-exact aggregate on the render span remains the prior
interpreter-delta scheme: **~30–31 fps (1.32× naive)**, capped by the
sequential checkpoint pass (~57–62 fps).

---

## LEVER 1 — OS-primitive memory snapshots (fork / COW)

### fork() per checkpoint — MEASURED, REFUTED

`clever_gameplay_os_snapshot_draft.c`: the checkpoint pass runs the c4
state-propagation on an anonymous `MAP_PRIVATE` arena; at each of S segment
boundaries it `fork()`s a child that inherits the COW arena and fills the
segment into a shared `mmap` frame buffer, while the parent continues the
sequential state-prop. Children run concurrently.

| S | fork cost / checkpoint | checkpoint (seq) | AGGREGATE | vs naive | byte-exact |
|--:|--:|--:|--:|--:|:--|
| 8   | 14.5 ms | 39.9 fps | **5.94 fps** | 0.26× | YES L∞=0 |
| 16  | 14.0 ms | 37.2 fps | **3.84 fps** | 0.18× | YES L∞=0 |
| 32  | 15.5 ms | 38.5 fps | **1.89 fps** | 0.08× | YES L∞=0 |
| 128 | 15.3 ms | 35.3 fps | **0.50 fps** | 0.02× | YES L∞=0 |

**Why fork is fatal here — isolated microbench (pure fork of a resident
anonymous arena, child `_exit(0)`):**

| arena size | fork cost |
|--:|--:|
| 269 MB | **5,281 µs/fork** |
| 4 MB | 155 µs/fork |
| 1 MB | 97 µs/fork |

fork() cost scales with the **mapped size**, not the dirty-page count — it is
the **page-table duplication** (269 MB / 4 KB ≈ 66 K PTEs the kernel must copy
and COW-mark on every fork). The task's premise ("the kernel copies only dirty
pages, so the snapshot is free") is false for a 269 MB VMA: the *page table
itself* is copied per fork. 128 forks = **0.68 s of pure fork overhead alone**
— 15× the entire naive draft. In-draft it is worse (~15 ms/fork) because the
parent's subsequent state-prop writes then take COW page faults, and the
children contend for memory bandwidth (parent state-prop drops 62 → 41 fps).

### The OS primitive that actually works — `mmap(MAP_PRIVATE, file)` COW

Isolated microbench (create N COW views of the 269 MB base snapshot file):

| primitive | create cost | ratio |
|--|--:|--:|
| `fork()` | 5,281 µs | 1× |
| `mmap(MAP_PRIVATE, snap_mem.bin)` | **2.0 µs** | **2,600× cheaper** |

`mmap` makes a fresh empty VMA (no PTEs until faulted; reads share the page
cache). This is what the PRIOR draft already used (recon-mode 1/2). Comparing
the two OS-COW reconstruction strategies in the prior harness (both byte-exact,
SHA `5ee3dd86` == gcc):

| recon mode | checkpoint | parallel fill | AGGREGATE | note |
|--|--:|--:|--:|--|
| **1 = pure OS-COW** (mmap COW + replay raw write-log prefix) | 56.8 fps | 45.3 fps | **25.2 fps** | 1.06× naive |
| **2 = OS-COW + interpreter compacted-delta** (prior production) | 58.3 fps | 57.4 fps | **28.9 fps** | 1.26× naive |

**Pure OS-COW is SLOWER than OS-COW + the interpreter diff** (25.2 vs 28.9 fps):
replaying the raw write-log onto a COW view faults many pages (max recon 8.4 ms
vs 1.6 ms). The interpreter's 0.4 MB compacted delta is the load-bearing
optimization; the OS COW is a supporting mechanism, not a cheaper/cleaner
replacement for the interpreter diff. **Lever 1 refuted: OS-primitive snapshots
are not cheaper or cleaner than the interpreter diff here.**

---

## LEVER 2 — faster-native state propagation

### 2a — compile c4-Doom bytecode → native C (`-O3 -march=native`)

This is exactly what `run_slice()` is: the c4 bytecode driven by a native-C
`switch` interpreter, `gcc -O3 -march=native`. Measured on the whole render span
(8,934,938 instructions), pure state-prop:

| dispatch style | fps | ips |
|--|--:|--:|
| tuned native (`c4_render_native`) | **61.8** | 553 M |
| computed-goto (`c4_render_cgoto`) | 55.1 | 492 M |
| plain switch (`c4_render_switch`) | 46.8 | 418 M |

Matches the prior doc's ~57–62 fps. **Honest prior prediction confirmed with a
correction to the mechanism:** it is NOT memory-latency-bound on the 269 MB
arena.

### The corrected binding factor — DISPATCH-bound, not arena-latency-bound

The render span touches **584 pages = 2.4 MB = 0.9 % of the 269 MB arena** (page
footprint measured by instrumenting every load/store). The hot working set is
L2/L3-cache-resident, so the 269 MB figure is a red herring for the state-prop
instruction stream. The 32 % fps spread between the `switch` (46.8) and tuned
(61.8) interpreters on the **identical** instruction stream and memory proves
the state-prop is **instruction-dispatch / branch-prediction-bound** over the
8.93 M steps (≈6.5 cycles/step at 3.6 GHz — a mispredicted indirect branch per
op). The 269 MB cost only appears in the arena `memcpy` reset between passes and
in COW/delta reconstruction, not in propagation.

*(This corrects the prior doc's "memory-latency-bound over Doom's 269 MB arena"
verdict. The floor is a per-instruction dispatch cost — which is precisely what
lever 2b would eliminate, if it were byte-exact-feasible.)*

### 2b — native-gcc-Doom SEEDING — the high-value lever, byte-exact-INFEASIBLE

The idea: run the ACTUAL Doom source (`doom_run.c`, the same deterministic
source that transpiles to the c4 bytecode) compiled with gcc `-O2` — fast, uses
Doom's compact cache-friendly structures — to propagate the game state, then map
that native state onto the c4 arena layout to seed the checkpoints byte-exact.
There is a real native gcc Doom in the tree (`linuxdoom-1.10` → `doom` ELF).

**CONCEPT-PROOF + BLOCKER (measured, load-bearing):** I instrumented the render
span to extract the exact **seed set** — the game-state words the render READS
before it writes them (the words a fill segment must have correct to reproduce
the trace):

```
render span steps: 8,934,938
distinct game-state words read-before-written (the SEED SET): 12,264 (0.05 MB)
  of which VALUE is a c4-pointer (needs native→c4 RELOCATION): 4,575 (37.3 %)
  of which VALUE is plain int/fixed-point (directly seedable):  7,689 (62.7 %)
```

The seed set is tiny (0.05 MB) — but **37 % of it is c4-pointer-valued**. In the
c4 arena those words hold **c4 arena addresses** (globals at `0x10000`, heap at
`__heap_ptr`, stack down from `0x10000000`). A native gcc build stores **native
addresses** there (`.bss`/`.data` ~`0x400000`+ or PIE-randomized, glibc-malloc
heap, native stack ~`0x7fff…`). To seed byte-exact you must translate every
pointer-valued word native→c4, which requires the **transitive closure of full
type information over the entire live heap graph** (Doom's `sectors` → `lines` →
`sides` → `vertexes`, `mobj` thinker linked-lists, `vissprites`, the texture /
flat / patch / colormap lump caches, …). That is a whole-program type-aware
relocation map, not a one-run mapping.

A **second, deeper blocker**: `doom_run.c` uses the c4 idiom `sizeof(int) ==
sizeof(int*)` (pointers stored in `int`/`int*` fields). A native gcc `-m64`
compile truncates pointers → semantically broken; even `-m32` gives different
addresses. So the source *itself* only has the same layout under the c4 word
model — i.e. under the c4 VM.

**The only native seeder that IS byte-exact into the c4 layout is the one that
preserves the c4 layout — the compiled-c4 interpreter (lever 2a).** And that is
exactly what the checkpoint pass does: every one of the S=128 mid-render
checkpoints, produced by the native-C c4 state-prop and used to seed a fresh
parallel fill, reproduces the identical token trace **L∞=0** (verified). So the
byte-exact native-seed→fill concept is PROVEN — but the "native" that works is
the c4-bytecode-native (~62 fps, dispatch-bound), not a distinct fast gcc Doom.
The fast-gcc-Doom seed is byte-exact-infeasible without the relocation map.

---

## LEVER 3 — parallel fill from the snapshots

Both the fork children and the mmap-COW threads fill in parallel and reassemble
byte-exact (L∞=0). The fill is **DRAM-bandwidth-bound** (frame output alone is
268 MB) and plateaus at ~4–4.5× (recon-mode 2) — the frame emit is the majority
of the fill work. This matches the prior result; lever 3 is unchanged.

---

## The measured answers

| question | answer |
|--|--|
| fork()/COW snapshot cost per checkpoint | **5.3 ms pure (269 MB PTE copy) / ~15 ms in-draft** — vs prior 0.4 MB delta @ 0.8 ms recon. NOT cheaper/cleaner: 2,600× worse than mmap-COW |
| state-prop fps (2a, compiled-c4) | **61.8 fps** (switch 46.8 / cgoto 55.1 / tuned 61.8) — dispatch-bound |
| state-prop fps (2b, native-gcc-Doom seed) | byte-exact **INFEASIBLE** in one run (37 % pointer-valued seed set needs a whole-heap relocation map + `sizeof(int)==sizeof(ptr)`) |
| AGGREGATE draft fps | fork/COW **0.50 fps (0.02×)**; best byte-exact **30–31 fps (1.32×)** = prior interpreter-delta path |
| did the sequential floor collapse? | **NO** — it holds at ~57–62 fps; corrected to DISPATCH-bound (2.4 MB working set, not 269 MB latency) |
| byte-exact | **YES everywhere** — fb SHA `5ee3dd86` == gcc, reassembled == naive, L∞=0. The native-seed→fill check (mid-render checkpoint → identical trace) PASSES for the layout-preserving c4-native seeder |
| binding factor after | sequential state-prop, now correctly = **instruction-dispatch over 8.93 M steps** (fork/COW is fork-cost-bound; mmap-COW fill is DRAM-BW-bound) |

## Whole-gameplay-frame projection (25,289,638 instructions ≈ 2.83× render span)

Linear projection (both passes scale ~linearly in steps; render is the only
byte-exact runnable chain snapshotted here):

| scheme | whole-frame fps |
|--|--:|
| naive full draft | ~8 |
| fork/COW draft | ~0.2 (refuted) |
| best byte-exact (interpreter-delta) | ~10.6 (1.32× naive) |
| checkpoint-only ceiling (dispatch floor) | ~20–22 |

Sub-realtime whole-frame, as before.

## Bottom line

* **Both headline levers are refuted by measurement, byte-exact throughout.**
  fork()/COW is 2,600× too expensive to create (page-table copy of a 269 MB
  VMA); native-gcc-Doom seeding is byte-exact-infeasible in one run (pointer
  relocation over the whole heap graph + the c4 word-model dependency).
* **The real contribution is a corrected binding factor:** the sequential
  state-prop floor is **instruction-dispatch-bound over 8.93 M steps** (2.4 MB
  cache-resident working set), NOT 269 MB-arena-memory-latency-bound. The prior
  doc's arena-latency verdict is wrong; the dispatch-style spread (46.8 → 61.8
  fps on identical work) proves it.
* **The floor does not collapse.** The best byte-exact no-fold aggregate stays
  ~30–31 fps (1.32× naive) on the render span, capped by the ~57–62 fps
  sequential checkpoint pass. Crossing realtime still needs the per-step
  op-fold / render super-instruction levers this deliberately does NOT use — and
  now, honestly, a faster *dispatch* (a JIT / threaded-code trace of the hot c4
  bytecode) rather than a faster memory primitive.

## Reproduce

```
export PYTHONHASHSEED=0
# fork/COW prototype (refuted):
gcc -O3 -march=native -pthread -static-libgcc \
    -o /tmp/os_snapshot_draft examples/clever_gameplay_os_snapshot_draft.c
/tmp/os_snapshot_draft /tmp/nnz_render_c /tmp/os_fb.bin --segments 128 --reps 4 \
    --fill-mode fork --json examples/os_snapshot_fork_measured.json
sha256sum /tmp/os_fb.bin   # 5ee3dd86… == gcc

# prior interpreter-delta path (winning byte-exact aggregate):
gcc -O3 -march=native -pthread -fopenmp -static-libgcc \
    -o /tmp/ckpt_parallel_draft examples/clever_gameplay_checkpoint_parallel_draft.c
/tmp/ckpt_parallel_draft /tmp/nnz_render_c /tmp/m.bin --segments 64 --threads 64 \
    --reps 4 --recon-mode 2      # ~30 fps aggregate, recon-mode 1 = pure OS-COW
```

`/tmp/nnz_render_c/` holds the byte-exact render-start snapshot (code.bin,
argc.bin, snap_mem.bin, snap_meta.json) + the gcc reference framebuffer SHA.
