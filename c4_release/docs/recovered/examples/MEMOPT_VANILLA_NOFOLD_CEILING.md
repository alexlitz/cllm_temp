# Memory-side software optimizations vs the vanilla no-fold Doom-draft ceiling

Follow-up to `VANILLA_NOFOLD_DRAFT_CEILING.md` (a0c74bba, computed-goto 622M ips /
24.6 fps). That draft concluded the whole-gameplay draft is **memory-latency bound**
(49.6% mem ops, scattered LI/SI over a 269 MB arena). This work attacks that with
**software / interpreter-level memory optimizations only** — NO folding, NO register-ISA,
byte-exact — and **re-diagnoses the actual bottleneck with hardware counters.**

Constraint recap: VANILLA (39 ops), NO folding (every instr runs), NO ISA extension,
CPU native-C, framebuffer must == gcc (SHA `5ee3dd86`, nz 61272).

Box: AMD Ryzen Threadripper PRO 5975WX (Zen3): 32 KiB L1d + 512 KiB L2 per core,
32 MiB L3 per 8-core CCX. Workload: the render-span snapshot `/tmp/nnz_render_c`
(8,934,938 steady instrs — the whole-gameplay 25.29M frame is the same op-mix, so ips
is measured on the render span and projected, exactly as the baseline doc does).

Build note: this sandbox is missing the `libgcc_s.so` linker symlink; add
`-static-libgcc` (behaviorally identical for this pure-integer interpreter). `perf`
is not installed; HW counters are read directly via `perf_event_open` (cross-checked:
the HW cycle counter implies 4.28 GHz, inside the 5975WX's 4.56 GHz boost, so the
counters are real, not virtualized garbage).

## THE RE-DIAGNOSIS (the load-bearing result): it is NOT memory-latency bound

Hardware counters on the real byte-exact render run (best of 8 reps, core-pinned):

| metric | value | reading |
|---|---:|---|
| **IPC** | **3.73** | near the ~4-wide Zen3 issue peak — a mem-latency-bound loop is IPC 0.3–1.0 |
| CPU cycles per VM instr | **6.96** | at 4.28 GHz; a scattered-DRAM-bound VM would be dozens-to-hundreds |
| host x86 instrs per VM instr | **25.97** | the interpreter overhead is ~26 host insns/op |
| L1d miss rate | ~4.4% (44 / 1000 VM instr) | modest |
| dTLB miss rate | **0.012%** | essentially zero — TLB is a non-problem |

**Working-set footprint** (measured with `clever_render_footprint_profiler.c`, exact
8,934,938-instr trace incl. WAD READs):

* **data touched: 6,555 cache lines = 0.42 MB** (scattered across a 268 MB *span*, but
  only 0.42 MB of distinct lines)
* code+htab touched: 3,819 lines = 0.24 MB
* **total hot working set: 0.66 MB** — L2-resident after warmup

So the arena is 269 MB but the *steady-state* working set is 0.66 MB. It fits in L2,
the dTLB is already covered (Transparent Huge Pages is `[always]` on this box, and
`/proc/meminfo` shows 1.3 GB AnonHugePages live — the plain-malloc arena is already
2 MB-page-backed), and the CPU runs the dispatch loop at IPC 3.73. **The bottleneck is
the ~26 host instructions of interpreter overhead per VM instruction, not load latency.**
The a0c74bba "load-latency floor binds" conclusion is refuted for the steady state — the
scattered *addresses* are real, but the *distinct lines* are few and stay resident.

## Per-optimization result (all byte-exact, best-of-12, core-pinned; SHA `5ee3dd86` after each)

| optimization | ips (best) | vs baseline | fb == gcc | why |
|---|---:|---:|:---:|---|
| **baseline (cgoto)** | **638 M** | — | yes | the a0c74bba draft |
| Huge pages (`madvise MADV_HUGEPAGE` + 2 MB align) | 621 M | **−2.7% (noise)** | yes | THP already default-on; dTLB miss already 0.012% → nothing to gain |
| PGO (`-fprofile-generate/use`) | 625 M | **±0 (noise)** | yes | cgoto is already a tight jump table; dispatch is data-dependent indirect, no branch structure to profile |
| **Software prefetch (two-pass, PERFECT future addr from a dry-run trace, PFDIST swept 8/16/24/32/64)** | 516 M | **−19% (REGRESSES)** | yes | almost no misses to hide; the `__builtin_prefetch` + the per-instr future-addr array read are pure added uops competing for the saturated execution ports |
| `__builtin_expect` on BZ/BNZ | −9% | REGRESSES | yes | the branch predictor already handles these; the hint only constrains codegen |
| 64 B alignment of code[]/htab | −5% | REGRESSES | yes | padding disrupts the tight layout |
| MLP / batched independent loads | N/A | not applicable | — | the VM is a strict sequential dep chain (each op reads ax/sp from the previous); IPC 3.73 shows the OoO core already extracts all available ILP |

**Every memory-side lever is neutral-or-negative.** Prefetch — the task's "strongest
lever" — is the biggest *regression*, which is the signature of a cache-resident,
compute-bound workload: you cannot hide a latency that isn't there, and the prefetch
machinery itself steals issue bandwidth from an already-4-wide-saturated loop.

Cold-vs-warm: the first (cache-cold) rep is 336–538 M ips vs 620 M warm; that ~15–45%
cold gap is a one-time first-frame warmup (dominated by the 269 MB arena `memcpy`), not
the steady-state ceiling, and prefetch made even the warm case slower.

## Whole-gameplay-frame projection (25,289,638 instrs; 35 fps = 885 M ips = 28.6 ms)

| drafter | ips | whole-frame ms | fps | ≥35? |
|---|---:|---:|---:|:---:|
| **baseline cgoto (fastest)** | **638 M** | **39.6** | **25.2** | **no** |
| + huge pages | 621 M | 40.7 | 24.6 | no |
| + PGO | 625 M | 40.5 | 24.7 | no |
| + prefetch (PFDIST=24) | 516 M | 49.0 | 20.4 | no |

Peak RSS 528 MB (562 MB for the prefetch variant, +34 MB for the 48 MB trace array).
Short of realtime by **1.39×** (matches a0c74bba's 1.42×). Render-span alone is 71 fps;
the frame is sub-35 only because it's 25.29 M instrs, not because of memory latency.

## VERDICT — HONEST

**NO. Memory-side software optimizations (prefetch, huge pages, working-set locality,
MLP, PGO, alignment, branch hints) do NOT beat the 622–638 M ips floor and do NOT put
vanilla no-fold no-ISA Doom gameplay realtime.** They are all neutral-or-negative,
because the counter evidence shows the workload is **not memory-latency bound** — it is
**compute/dispatch bound** at IPC 3.73, ~7 cycles / ~26 host-instructions per VM op, with
a 0.66 MB L2-resident working set and a 0.012% dTLB miss rate. There is no miss latency
for prefetch/hugepages to hide.

To reach 885 M ips you must cut **host instructions per VM op** from ~26 to ~18 (a 1.44×
compute reduction), and the only levers that do that are exactly the two the task
excludes: **folding** (fewer VM ops per frame → the DRAWPATCH macro step-fold, the
established 60–77 fps result) and **register-ISA** (fewer host instructions per op). A
vanilla, no-fold, sequential native draft of a 25.29 M-instr gameplay frame is
fundamentally ~1.39× sub-35 fps on one core — but the reason is **interpreter dispatch
overhead**, not the scattered-access load-latency floor the earlier draft blamed.

## Reproduce

```
# byte-exact baseline + HW counters (IPC, L1d/dTLB miss)
gcc -O3 -march=native -funroll-loops -static-libgcc -DPERF \
    -o c4opt_perf clever_render_native_c4_memopt.c
taskset -c 2 ./c4opt_perf /tmp/nnz_render_c out.bin --reps 8 --quiet   # IPC 3.73

# huge pages (byte-exact, ~0 gain — THP already on)
gcc -O3 -march=native -funroll-loops -static-libgcc -DHUGEPAGE \
    -o c4opt_hp clever_render_native_c4_memopt.c

# two-pass known-trace prefetch (byte-exact, REGRESSES; sweep PFDIST)
gcc -O3 -march=native -funroll-loops -static-libgcc -DPFDIST=24 \
    -o c4pf clever_render_native_c4_prefetch.c
taskset -c 2 ./c4pf /tmp/nnz_render_c out_pf.bin --reps 5           # ~516M ips

# footprint (0.66 MB hot working set of the 269 MB arena)
gcc -O2 -static-libgcc -o fp clever_render_footprint_profiler.c
./fp /tmp/nnz_render_c
```

All outputs: framebuffer SHA `5ee3dd863333110a...`, nz 61272 == c4vm32 == gcc.
Golden untouched (all files under `examples/`, off the neural build path). Branch/SHA
recorded in the commit. Do-not-push local record.
