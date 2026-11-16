# Vanilla + no-fold Doom gameplay DRAFT ceiling — can a maximally-optimized interpreter hit 35 fps?

Question: with NO register-ISA (vanilla 39-op c4 only) and NO folding (every instruction
runs, no loopfuse / macro-ops), can a maximally-optimized sequential native draft of the
whole 25.29M-instruction Doom gameplay frame reach realtime (>=35 fps)? The 2-GPU
thread-per-step VERIFY is already realtime (a2919aed: 1802 fps, L-inf=0, 51x headroom),
so the pipeline is DRAFT-bound. The only lever left is raw interpreter dispatch speed.

## Measured single-core interpreter ceilings (best-of-many, this box: Threadripper PRO 5975WX)

All three run the IDENTICAL vanilla 39-op c4 semantics, no folding. C interps run the
byte-exact render-span snapshot (8,934,938 steady steps, no startup); the Rust drafter's
steady-state was isolated via the delta method (full-image time minus first-40M time).

| drafter                                   | ips (best) | note |
|-------------------------------------------|-----------:|------|
| C switch baseline (a7450f4c, `-O3 -march=native`) | **568 M** | already near mem-bound |
| **C computed-goto (this file, `-O3 -march=native -fno-stack-protector -fno-plt -funroll-loops`)** | **622 M** | fastest; `&&label` direct-thread, register-cached ax/sp/bp/pc |
| Rust interp `--no-fuse` (loopfuse OFF)    | **496 M** | `run_nofuse`, LTO-fat release, `match` jump-table |

Notes:
* The `-fno-stack-protector` flag REGRESSED the *switch* build under GCC 16 (568M -> 435M)
  — a codegen quirk, not a real effect; the honest switch ceiling is the `-O3` 568M.
* Computed-goto's real win came from `-funroll-loops -fno-plt` (568->622M, +9.5%). Plain
  `&&label` threading alone tied the well-compiled switch (~570M): the switch is already a
  tight jump table and the loop is data-dependency / memory-latency bound, not dispatch-bound.
* LTO did NOT help the cgoto build.
* High run-to-run variance (load avg ~11-17, competing agents) — BEST = least-contended =
  truest single-core ceiling.

## Byte-exact gate — PASS (all three)

Framebuffer (screens[0], 320x200) SHA `5ee3dd86...`, nz `61272` == c4vm32 == gcc, on all
outputs (switch, plain cgoto, cgoto-unroll). Computed-goto is byte-IDENTICAL to the switch
interp (`cmp` clean). Peak RSS 528 MB (< gate).

## Whole-gameplay-frame projection (25,289,638 instrs = render 8.93M + game-sim 16.35M)

35 fps needs 25.29M / 28.6ms = **885 M ips**. VERIFY = 1802 fps (2-GPU, not the wall).

| drafter                     | ips  | draft ms | draft fps | pipelined 2-GPU fps | >=35? |
|-----------------------------|-----:|---------:|----------:|--------------------:|:-----:|
| Rust interp --no-fuse       | 496M |   51.0   |   19.6    |        19.6         |  no   |
| C switch baseline           | 568M |   44.5   |   22.5    |        22.5         |  no   |
| **C computed-goto (fastest)** | **622M** | **40.7** | **24.6** | **24.6** | **no** |

Pipelined 2-GPU fps = 1/max(draft, verify); verify (0.55ms) is negligible => bound by draft.

## Verdict — HONEST

**NO. A maximally-optimized vanilla, no-fold interpreter draft does NOT reach 35 fps.**

* The fastest vanilla no-fold draft is the **computed-goto C interpreter at 622 M ips ->
  24.6 fps** on the whole gameplay frame. It BEATS the 568M switch baseline (+9.5%) and the
  496M Rust no-fuse, but falls **short of the 885 M ips / 35 fps target by 1.42x** (need
  +263 M ips; frame costs 40.7 ms vs the 28.6 ms budget).
* This is a **fundamental single-core wall for vanilla + no-fold**. The interpreter is
  already memory-latency / data-dependency bound at ~0.6 GHz-effective steps (the doom
  op-mix is 49.6% memory ops with scattered LI/SI over a 269 MB arena — pointer-chasing
  loads that no dispatch trick removes). Computed-goto, register caching, and aggressive
  `-march=native -funroll-loops` extract the last ~9%, then the load-latency floor binds.
* The established 60-77 fps Doom-realtime result used FOLDING (the DRAWPATCH render-macro
  step-fold, ~1381x fewer verifier steps) and/or register-ISA. Both are excluded here by
  construction, so every one of the 25.29M instructions must be drafted sequentially and the
  raw ips is the ceiling. A gameplay frame is a sequential dependency chain -> single-thread
  -> multicore does not help one frame.

**Bottom line:** the 2-GPU thread-per-step VERIFY is realtime with 51x headroom, but the
vanilla no-fold sequential native DRAFT of a 25.29M-instruction gameplay frame caps at
~24.6 fps on one core (622 M ips). It is fundamentally ~1.42x sub-35fps. To close the gap
without register-ISA and without folding is not possible on a single core with this op-mix;
the goal is DRAFT-bound sub-35 under the vanilla + no-fold constraint.
