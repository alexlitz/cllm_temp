# c4-ABI native MIRROR — LEVER 3: guard-page virtual arena (drop the per-op bounds branch) — byte-exact, MEASURED

**Branch:** `guardpage-arena` (off `close-to-native`)
**Code:** `c4_min/selfhost/c4_mirror_transpile.py` (`MIRROR_GUARDPAGE` /
`MIRROR_GUARDPAGE_LOADS` accessors), `c4_min/selfhost/c4_mirror_driver.c`
(`arena_alloc`/`arena_free` 4 GB lazy mmap + CPU-cycles/L1D-miss perf counters),
`c4_min/selfhost/build_c4_mirror.sh` (`GUARDPAGE=1` / `GUARDPAGE_LOADS=1`),
`c4_min/selfhost/measure_guardpage.py`.
**Measured JSON:** `examples/c4_mirror_guardpage_measured.json`.
**Machine:** AMD Ryzen Threadripper PRO 5975WX (32c/64t), CPU-only, PYTHONHASHSEED=0,
perf_event_paranoid=2, idle. Same machine + same 8,934,938-c4-op E1M1 render frame
as the `close-to-native` doc.
**Golden `174ece66`/`e50521f3`/`1c04c3fd` untouched** — all work in
`c4_min/selfhost/` + `examples/` + `docs/`, off every neural build path.

---

## The lever — guard-page virtual arena (the standard WASM/QEMU MMU-bounds trick)

The `close-to-native` doc named the binding factor precisely: with dispatch gone
(native control flow) and op-count already below gcc's, the residual ~4× was
**per-c4-op flat-arena access cost** — every `LI`/`SI`/`LC`/`SC` does
`addr &= M32` + a load of `g_memlen` + an `addr+4 > g_memlen` compare-and-branch +
the load/store. The guard is SEMANTIC (c4: OOB read → 0, OOB write → dropped) and
load-bearing (the `MIRROR_NOBOUNDS` "just delete the check" build SEGFAULTS — Doom
issues masked/near-edge addresses whose byte-exact result is the guard's return-0).

LEVER 3 removes the compare-and-branch **without** breaking byte-exactness by
backing the arena with a single mmap of the FULL 2^32 c4 address space:

```c
mem = mmap(NULL, (size_t)1u<<32, PROT_READ|PROT_WRITE,
           MAP_ANONYMOUS|MAP_PRIVATE|MAP_NORESERVE, -1, 0);   /* 4 GB virtual, lazy */
memcpy(mem, snapshot, g_memlen);                              /* real bytes in [0,g_memlen) */
```

`MAP_NORESERVE` means the 4 GB is **virtual/lazy** — only the pages actually touched
are committed (real RSS ≈ arena size + a handful of OOB scratch pages; measured
~526 MB on the fps path, well under the 20 GB budget). Every unwritten page reads as
zero. The `addr &= M32` mask alone then always lands on a mapped page, so the per-op
bounds branch is **dropped entirely** — the MMU + zero-pages handle every OOB access:

```c
static inline uint32_t ld32(const uint8_t *mem, uint64_t addr){
    addr &= M32; uint32_t v; memcpy(&v, mem+addr, 4); return v;   /* no g_memlen, no compare, no branch */
}
```

**Why byte-exact (loads):** a valid read (`addr < g_memlen`) returns the real data;
an OOB read (`addr ≥ g_memlen`) touches a zero page and returns 0 == the guard's
`return 0`. `LI`/`SI` are 4-byte **word-aligned** and `g_memlen` is 4-aligned, so a
4-byte access is fully in-arena or fully out — it never straddles the boundary, so
there is no partial-zero hazard. `LC`/`SC` byte accesses are trivially in-or-out.

**Two variants (both built, both gated, keep the fastest byte-exact one):**
1. **`MIRROR_GUARDPAGE` (full)** — loads AND stores branch-free. An OOB **store**
   lands in a scratch zero-page instead of being dropped; this is byte-exact IFF
   the program never reads back an OOB write. **Fastest.**
2. **`MIRROR_GUARDPAGE_LOADS` (loads-only)** — branch-free loads, the store keeps
   its `addr+4 > g_memlen` guard (a dropped OOB store). **Always byte-exact**
   regardless of OOB-write behavior. Loads dominate the render so most of the win
   remains.

Both stack ON TOP of `MIRROR_WORD_ARENA` (they imply it) + `--superblock` — the
511 fps `close-to-native` config — and don't replace it.

## Byte-exact gates (verified BEFORE any speed claim — all PASS, non-negotiable)

| program | steps | arena L∞=0 | frame trace == | reassembled==oracle | fb SHA |
|--|--:|:--|:--|:--|--|
| stress (signed DIV/MOD, all 6 cmps, SI/SC, nested calls, escaping/non-escaping locals, char access) — v1, chunk-size 3 | 6,858 | **YES** | **YES** | **YES** | n/a |
| stress — v2 (loads-only), chunk-size 3 | 6,858 | **YES** | **YES** | **YES** | n/a |
| **DOOM** render span — baseline (word+SB) | 8,934,938 | **YES** | **YES** | **YES** | **`5ee3dd86` == gcc** |
| **DOOM** render span — **+guardpage v1 (full)** | 8,934,938 | **YES** | **YES** | **YES** | **`5ee3dd86` == gcc** |
| **DOOM** render span — **+guardpage v2 (loads)** | 8,934,938 | **YES** | **YES** | **YES** | **`5ee3dd86` == gcc** |

**Variant 1 (full branch-free loads AND stores) is BYTE-EXACT on Doom** — arena
L∞=0, frame trace ==, fb SHA `5ee3dd863333110a…` == gcc reference. This proves Doom
never reads back an OOB write in the render span, so the **fastest** variant passes
the gate and is the shippable result. Variant 2 also passes (as it must by
construction).

## Speed — MEASURED, same machine, idle (exact HW retired-instr + cycles + best-of-30 wall)

All render the SAME 8,934,938-c4-op E1M1 render frame. `--perf` is an exact
`perf_event_open` HW counter (instructions + CPU cycles → IPC; L1D read-miss for the
memory-bound question); fps is best-of-30 idle state-prop wall.

| runner (Doom render frame = 8.93 M c4-ops) | ms/frame | fps | **native-instr/c4-op** | IPC | L1D-miss/op | ×native (2150) | native/this | byte-exact |
|--|--:|--:|--:|--:|--:|--:|--:|:--|
| **(a) baseline** — word arena + superblock, -O3 (the 511 config) | 2.13 | **~475** | **3.994** | 3.69 | 0.0039 | 0.221 | 4.53× | ✔ `5ee3dd86` |
| **(b) + guardpage v1 (full, branch-free loads+stores), -O3** | 1.31 | **~760** | **2.084** | ~3.0 | 0.0038 | 0.354 | **2.82×** | **✔ `5ee3dd86`** |
| **(c) + guardpage v2 (loads-only), -O3** | 1.75 | **~572** | **3.213** | 3.59 | — | 0.266 | 3.76× | ✔ `5ee3dd86` |

(fps is the stable best-of-30 idle range across repeated runs: baseline 468–486,
v1 750–764, v2 ~572. The single-shot `--perf` IPC dips when it runs right after the
`--draft` pass — the fps best-of-30 is the robust number.)

* **Guard-page v1 (full): 3.994 → 2.084 native-instr/c4-op — a 1.92× per-op
  instruction cut, ~475 → ~760 fps (1.62× wall).** The `mask + g_memlen-load +
  compare + branch` per memory op collapses to just the masked `memcpy`.
* **Guard-page v2 (loads-only): 3.994 → 3.213 instr/op (1.24×), ~475 → ~572 fps
  (1.20× wall).** Loads-only is the guaranteed-safe fallback; here it is NOT
  needed (v1 is byte-exact), so we ship v1.
* Per-lever isolation: this delta is purely LEVER 3 — every variant is
  word-arena + superblock -O3, differing only in the guard-page flag.

**Compile time:** a fresh guard-page Doom build (`GUARDPAGE=1 SUPERBLOCK=1 OPT=O3`,
chunk-size 150, 941 chunks) is **~54 s wall on this idle 64-thread box** (the doc's
20–30 min figure was a loaded-box estimate; -O3 on 941 chunks parallelizes across
all cores when idle). Chunk-size stays byte-exact-independent; a single 166 MB TU
still OOM-risks so the build stays chunked.

## The gap to native — how close we reached

On the prompt's intended anchor (optimized gcc linuxdoom E1M1 render at 0.464 ms /
2150 fps):

* baseline word+SB was **4.5× native** (0.221× native's fps).
* **guard-page v1 (byte-exact) is `2.82× native`** — ms/frame 2.13 → 1.31.
* The gap-to-native progression across the three landed levers is now:
  framelocal baseline **20.3×** → word+superblock **~4.3–4.6×** → **guard-page 2.82×**.

**Honest verdict on closeness: the byte-exact, no-macro-op c4 mirror is now
`2.82× native` (best byte-exact result, variant 1).** It is NOT at native; ~2.8×
remains.

## The new binding factor (named, with evidence)

With the bounds branch gone, what stops v1 reaching native is **the arena
load/store operations themselves** — the genuine memory traffic the c4 operand-stack
+ frame + `LI`/`SI` perform — NOT dispatch, NOT the op-count, and NOT cache misses.
Evidence:

* **Instruction count is nearly halved** (3.994 → 2.084 instr/op): the guard is
  fully removed. At 2.084 native-instr per c4-op the mirror is doing very little
  beyond the addressing + the load/store itself.
* **IPC DROPPED** (3.69 → ~3.0) while fps rose. The wall win (1.62×) is *smaller*
  than the instruction cut (1.92×) precisely because the residual instructions are
  now dominated by dependent memory accesses (the operand-stack `sp` push/pop, the
  frame `bp` reads, the `LI`/`SI` load-use chains) whose latency can no longer be
  hidden behind the (removed) compare/branch work → each remaining instruction
  retires with more load-use latency exposed.
* **It is NOT cache-miss / DRAM-bandwidth bound:** L1D read-misses are tiny AND
  essentially equal between baseline and v1 (**0.0039 vs 0.0038 per c4-op**) — the
  269 MB arena's hot working set (framebuffer/column/span sweeps) is cache-resident.
  (LL-cache and stalled-backend perf events are unavailable on this host; L1D is the
  portable memory-pressure signal and it shows no wall.) So the lower IPC is
  load-use *latency* on cache-resident data + the operand-stack/frame bookkeeping,
  not misses.

**The named new binding factor: the c4 operand-stack / frame / LI-SI arena
load-store traffic itself** — the same memory work native Doom does, but marshalled
through a byte-addressed flat arena with an extra `sp`/`bp`/`pc` push-pop per op
where native Doom uses SSA registers + typed-array indexed accesses. The guard is
gone; what remains is real data movement.

**How to go further (unchanged from the close-to-native analysis, and now the ONLY
remaining lever):** LLVM-backed AOT with full SSA + region alias analysis to
(a) promote the operand-stack / `sp`-`bp` traffic into SSA registers (kill the
per-op push-pop memory ops), and (b) give the hottest arrays (framebuffer / column /
span) native-pointer **typed views** so the access is a plain indexed load into a
register-promoted base rather than a masked flat-arena `memcpy`. That is the credible
path to ~1.5–2× native. Neither is forbidden by byte-exactness or the no-macro-op
rule. The guard-page trick is the last flag-only win; the rest requires real
compiler analysis.

## Reproduce

```
export PYTHONHASHSEED=0
cd c4_release/c4_min/selfhost

# fast byte-exact gate (stress + hard cross-chunk, variant 1 full guardpage):
python3 make_stress_snap.py /tmp/gp_stress_snap
python3 c4_mirror_transpile.py /tmp/gp_stress_snap/code.bin /tmp/gp_stress_snap/argc.bin \
    /tmp/c4_mirror_gen.c --ifu-idx -1 --chunked --chunk-size 3 --promote-locals --superblock
cp c4_mirror_driver.c /tmp/c4_mirror_driver.c
gcc -O2 -march=native -pthread -static-libgcc -DMIRROR_WORD_ARENA -DMIRROR_GUARDPAGE -o /tmp/s /tmp/c4_mirror_driver.c
/tmp/s /tmp/gp_stress_snap /tmp/fb.bin --verify --draft --segments 16 --threads 16   # -> L∞=0

# Doom (3 builds, chunk-size 150; ~1 min each on an idle 64-thread box):
WORD_ARENA=1     SUPERBLOCK=1 OPT=O3 ./build_c4_mirror.sh /tmp/nnz_render_c 20023 /tmp/gp_doom_base 150 --promote-locals
GUARDPAGE=1      SUPERBLOCK=1 OPT=O3 ./build_c4_mirror.sh /tmp/nnz_render_c 20023 /tmp/gp_doom_v1   150 --promote-locals
GUARDPAGE_LOADS=1 SUPERBLOCK=1 OPT=O3 ./build_c4_mirror.sh /tmp/nnz_render_c 20023 /tmp/gp_doom_v2  150 --promote-locals
python3 measure_guardpage.py --snap /tmp/nnz_render_c \
    --baseline /tmp/gp_doom_base --gp1 /tmp/gp_doom_v1 --gp2 /tmp/gp_doom_v2 \
    --native-fps 2150 --reps 30 --draft-threads 8 \
    --out ../../examples/c4_mirror_guardpage_measured.json
```

**Note on `--draft`:** the guard-page arena makes each parallel-fill worker mmap a
fresh 4 GB arena + seed 269 MB, so 64 concurrent workers spike RSS ~15 GB and the
draft aggregate fps collapses (setup dominates the small per-segment work). The draft
stays byte-exact (reassembled==oracle L∞=0); cap `--draft-threads` (default 8) to keep
RSS ~2.8 GB. **The fps headline is the state-prop `--bench` number, not the draft.**
