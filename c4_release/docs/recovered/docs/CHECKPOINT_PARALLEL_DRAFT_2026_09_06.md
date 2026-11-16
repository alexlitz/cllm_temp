# Checkpoint-and-parallel-replay Doom draft — measured (NO macro-ops, full no-fold)

**Branch:** `checkpoint-parallel-draft`
**Prototype:** `examples/clever_gameplay_checkpoint_parallel_draft.c`
**Measured JSON:** `examples/ckpt_parallel_render_measured.json`
**Machine:** Threadripper (64 cores, 125 GB RAM), 2× RTX A5000 (CPU-only prototype)
**Golden `1c04c3fd`/`e50521f3`/`174ece66` byte-identical** (standalone `examples/`
+ `docs/`, off every neural build path). PYTHONHASHSEED=0.

## What this is (honest, literal)

The naive byte-exact Doom draft is a **sequential dependency chain**: per c4 step it
(a) propagates VM state (fetch/decode/execute → new PC/SP/BP/AX + memory writes) AND
(b) formats the transformer-input register frame (the BLOG_SPEC §Registers 30-token
frame: REG_PC/AX/SP/BP markers + 4 LE bytes each, a MEM marker + 8 addr/value bytes,
STEP_END). It is **DRAFT-BOUND** at ~19–24 fps whole-gameplay because a single frame
cannot be sped up by CPU threads — it is one chain.

This prototype **parallelizes the draft WITHIN one frame** (not frame-parallel across
independent games), **with NO native macro-ops and NO fold — every c4 instruction is
fully computed** (the render is the byte-exact 8.93 M-instruction span, SHA `5ee3dd86`
== gcc). It splits the naive draft into two passes:

* **PASS 1 — CHECKPOINT (sequential, LIGHT).** Run the c4 program computing ONLY the
  cross-segment dependency — the VM state (regs + memory). Snapshot the full state
  (registers + WAD file positions + a memory **write-log diff**) at `S` segment
  boundaries (every `N/S` steps). **NO register-frame formatting, NO token emit.** The
  memory diff is a COW / write-log, NOT a 269 MB arena copy.
* **PASS 2 — PARALLEL FILL (per segment).** Each of the `S` segments starts from its
  checkpoint (regs + memory reconstructed from base + diffs), re-runs its `N/S`-step
  slice, and produces (a) per-step register values and (b) the transformer-input token
  frames. The `S` segments run **in parallel**, one pthread per core.

**Byte-exact:** each segment, from its exact checkpoint, reproduces the identical trace
as the naive one-pass draft. Verified BEFORE timing: framebuffer SHA `5ee3dd86` == gcc,
AND the reassembled per-segment token stream == the naive one-pass token stream, **L∞=0**
(at S = 64 / 128 / 256 / 512 / 1024).

### Small checkpoints (COW / compacted-delta diff, not full-arena copies)

Three reconstruction modes (`--recon-mode`):
* `0` — full 269 MB arena `memcpy` per segment + replay full write-log prefix. **This is
  the trap**: 64 threads × 269 MB = memory-bandwidth-saturated, max-recon **0.617 s**,
  parallel fill collapses to **1.6 fps**.
* `1` — `mmap(MAP_PRIVATE)` COW view of the base memory file: reads share the base pages
  (zero copy), a store copies only its 4 KB page; then replay the write-log prefix.
* `2` — COW + **compacted per-segment deltas**: dedup each segment's writes to
  (addr → latest value), so cumulative reconstruction is **working-set-sized**, not
  step-count-sized. The whole-render diff compacts **20.1 MB raw write-log → 0.4 MB**
  (52,980 unique 32-bit words). max-recon **0.0008 s**. This is the production mode.

Peak RSS **1.08 GB** (COW → no per-thread 269 MB arenas).

## Measured results — render span (8,934,938 instructions, S=128, T=64, recon-mode 2)

| stage | time | fps | note |
|-------|-----:|----:|------|
| **naive draft** (state-prop + token-emit, one thread) | 43.4 ms | **23.05** | the chain we beat |
| &nbsp;&nbsp;split: state-propagation (sequential) | 17.7 ms | 56.5 | **40.8 %** of naive |
| &nbsp;&nbsp;split: token-emit / register-frame format (parallelizable) | 25.7 ms | — | **59.2 %** of naive |
| **PASS 1 checkpoint** (sequential state-prop + write-log) | 17.5 ms | **57.13** | the floor |
| &nbsp;&nbsp;PASS 1b compacted-delta build | 8.3 ms | — | 0.4 MB total diff |
| **PASS 2 parallel fill** (64 threads / 128 segs) | 15.8 ms | **63.35** | 4.49× over sequential fill |
| &nbsp;&nbsp;max per-segment recon | 0.8 ms | — | COW + delta |
| **AGGREGATE draft** (ckpt + fill) | 33.3 ms | **30.04** | **1.30× vs naive** |

**Byte-exact: YES (L∞=0, fb SHA `5ee3dd86` == gcc).**

## The four measured answers

**1. Checkpoint-pass speed + snapshot overhead.** The sequential checkpoint pass runs
at **57.1 fps** (505 M ips) on the render span — faster than the naive full draft
(23 fps) because it skips all token formatting, and essentially equal to a pure
state-propagation-only pass (56.5 fps): the write-logging overhead is negligible. It is
**≥ the ~19–24 fps native-C draft** the task asked about. Snapshot overhead is small:
the compacted diff is **0.4 MB** (52,980 unique words) for the whole render, vs a naive
269 MB × S = 32.9 GB of full-arena copies. Delta build is a one-time 8.3 ms.

**2. Parallel-fill speedup + scaling.** The fill scales from 1 thread (11.6 fps) to ~4.5×
and then **plateaus at T ≈ 12–16 threads (~40–63 fps), NOT 64×**. It is
**DRAM-bandwidth-bound**, not core-count-bound: the frame output alone is 268 MB
(17 GB/s just writing frames), plus the interpreter re-reads memory operands and
COW-copies dirty pages. Max realized fill speedup ≈ **4–4.5×**.

**3. Aggregate draft fps vs naive.** `agg = 1/(ckpt + fill) = 1/(17.5 + 15.8 ms) =`
**30.04 fps = 1.30× vs the naive full draft (23.05 fps)**, byte-exact.

**4. The sequential-vs-parallelizable split.** The naive draft is **40.8 %
state-propagation (unavoidably sequential)** + **59.2 % register/token formatting
(parallelizable)**. Because the formatting is the majority, the scheme wins — but only
modestly (1.30×), because…

## The binding factor (the honest verdict)

**The scheme is now bound by the SEQUENTIAL CHECKPOINT PASS (state-propagation, the
memory-latency chain).** The aggregate wall is 53 % checkpoint + 47 % fill; with a
*free* fill the ceiling is exactly the checkpoint fps = **57 fps (2.48× naive)**, and
that is the hard cap for this scheme no matter how many cores the fill gets.

There is a deeper, honest cost: the fill **re-executes every instruction** to produce
the token frames, so the scheme pays the state-propagation work **twice** (once in the
checkpoint pass, once inside every fill segment). That is why the aggregate (30 fps) is
**slower than the one-shot state-propagation-only pass (57 fps)** even though it is
faster than the naive *full* draft. The parallelism buys back the 59 % formatting cost
across cores, but cannot cross the sequential state-propagation floor — and the fill's
own re-run is itself DRAM-BW-limited.

**Does it beat ~19–24 fps no-fold? On the render span: YES, 30 fps = 1.30× the naive
full draft (which itself is 23 fps here / ~19 fps in the FINDINGS `draft_emit`).** But it
does **not** reach 35 fps on the render span, and the whole-gameplay-frame projection is
sub-realtime (below).

## Whole-gameplay-frame (25,289,638 instructions) — proportional projection

The available byte-exact runnable chain is the render span (8.93 M, `/tmp/nnz_render_c/`);
the whole gameplay frame (25.29 M = render 8.93 M + game-sim ~16.35 M) is not snapshotted
as a single runnable chain here, so this is a linear projection (2.83× the render span;
both passes scale ~linearly in steps):

| | naive full draft | checkpoint | parallel fill | **aggregate** |
|--|--:|--:|--:|--:|
| whole-frame fps | ~8.1 | ~20.2 | ~22.4 | **~10.6 (1.30× naive)** |

(The ~19–24 fps figure the task quotes is the *state-propagation-only* native-C draft
— which matches our checkpoint-pass projection of ~20 fps — NOT the full draft that
must also emit the transformer token frames.)

## Bottom line

* Checkpoint-and-parallel-replay is **byte-exact** (fb `5ee3dd86` == gcc, reassembled
  frames == naive, L∞=0) and gives a **real 1.30× speedup** over the naive full draft on
  the render span, using **small (0.4 MB) COW/compacted-delta checkpoints**, NO
  macro-ops, full no-fold.
* The **binding factor is the sequential checkpoint pass (state-propagation /
  memory-latency)** — it caps the scheme at its own ~57 fps (render) / ~20 fps
  (whole-frame) ceiling. The parallel fill is DRAM-bandwidth-bound (~4–4.5× only), and
  the scheme pays state-propagation twice.
* This is a **valid partial win, not a realtime unlock**: it recovers the parallelizable
  59 % formatting fraction but cannot beat the sequential state-propagation floor. To
  cross realtime you still need the levers the memory notes already identify
  (per-step op fold / FixedMul-DIV + BSP/wall/plane render super-instructions) — which
  this deliberately does NOT use.

## Reproduce

```
gcc -O3 -march=native -pthread -fopenmp -static-libgcc \
    -o /tmp/ckpt_parallel_draft examples/clever_gameplay_checkpoint_parallel_draft.c
/tmp/ckpt_parallel_draft /tmp/nnz_render_c /tmp/ckpt_fb.bin \
    --segments 128 --threads 64 --reps 6 --recon-mode 2 --json /tmp/out.json
sha256sum /tmp/ckpt_fb.bin   # 5ee3dd863333110a... == gcc
```

`/tmp/nnz_render_c/` holds the byte-exact render-start snapshot (code.bin, argc.bin,
snap_mem.bin, snap_meta.json) and the gcc reference framebuffer (`ref_fb_sha.txt`).
