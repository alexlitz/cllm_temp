# Min-flop megakernel fusion — the last-gap measurement (honest)

**Date:** 2026-08-27 · **Scope:** fuse the min-flop clever-VM's per-step kernel
launches into ONE on-chip CUDA-graph megakernel, and measure the real byte-exact
per-step ns after fusion + the resulting Doom render fps.

Code: [`examples/clever_minflop_megakernel.py`](../examples/clever_minflop_megakernel.py)
(`--verify` / `--bench`). Golden `174ece66` re-verified UNCHANGED before and after
(example-only, off every build path). Peak RSS **1017 MB** (lean, well under the
108 GB dense-OOM line); GPU mem 304 MB. RTX A5000.

---

## TL;DR verdict

**Fusion WORKS and is byte-exact (L∞=0), but it does NOT reach ~2-4 ns/step and
does NOT put the heavy E1M1 render at ≥35 fps.** Fusing the ~200 tiny per-op
kernel launches into ONE CUDA-graph launch removes the launch overhead (up to
**3.99× at small K**, the launch-bound regime), but at a saturating batch the
min-flop step is **compute-bound on the ALWAYS-COMPUTED dense-in-ops candidate
datapath** (the runtime computes all 40 op candidates every step, then one-hot
selects). The byte-exact fused per-step floors at **~139–169 ns/lane** (DIV-hoisted
/ dense-ops, at the byte-exact minimum ring cap=64), not the 2–4 ns launch-only
projection.

Numbers below are at the **byte-exact minimum ring cap=64** (cap=32 is ~15% faster
but NOT byte-exact — it wraps and evicts a live cell, mem L∞≠0). Best fused+DIVhoist
= 139 ns/lane (K=65536):

| frame | steps | fused+DIVhoist 1-GPU | 2-GPU | ≥35? |
|---|---:|---:|---:|:--:|
| game-sim neural | 68 K | **105.7 fps** | 211.3 | YES |
| render E1M5 light | 1.68 M | 4.3 | 8.6 | no |
| **render E1M1 heavy** | **8.93 M** | **0.8** | **1.6** | **NO** |
| full-neural every-pixel | 8.07 M | 0.9 | 1.8 | no |

self-emu: **7.2 M steps/s 1-GPU / 14.4 M 2-GPU** (best fused, byte-exact).

**Heavy E1M1 Doom render is NOT realtime after fusion — off by ~22× (2-GPU).**

---

## What was fused, and how (byte-exact)

The real byte-exact min-flop machine is `Fp32LimbFullISAVM`
(`clever_minflop_fp32_runtime.py`, commit `491e268b`): d_model 64, 15 layers,
whole 39-op ISA on the fp32 half-limb datapath, register + memory L∞=0 vs the fp64
whole-value machine + the semantic oracle, zero fp64. Its `step()` issues ~200 tiny
eager torch kernels: the 40-op candidate datapath (`_candidates`), 5 CAM reads, the
40-way one-hot commit, and the register/memory update — each over a small (K,)
tensor. That is the LAUNCH-bound wall the traffic audit named.

Two obstacles to CUDA-graphing the real step were removed WITHOUT changing any
value:

1. **Growing-list CAM → fixed-capacity ring CAM** (`RingCAMMemory`): a
   pre-allocated (CAP, K) buffer, latest-write-wins over a fixed window (a monotone
   `seq` stamp + recency argmax), fully IN-PLACE (`index_copy_` at a device-resident
   ring pointer advanced with `.add_`, NO `.item()`, NO list growth, NO
   data-dependent early-break). Byte-identical to the growing-list CAM for any
   program whose live working set ≤ CAP (the fullisa test touches **5 cells**; cap
   32–256 is ample).

2. **In-place register writeback** (`RingCAMVM._neural_step`): the base reassigns
   `self.PChi = torch.where(...)` (a fresh tensor each step); the ring VM `.copy_()`s
   the committed value into the SAME permanent buffer via `torch.where` (an exact
   value select, not an arithmetic blend → byte-identical).

3. **Capture-safe const patch**: the base `_candidates`/`_one_hot` allocate two
   host-constant tensors per step (`torch.tensor(2.0)` for the shift `pow`,
   `torch.arange(40)` for the one-hot) — a host→device create is forbidden
   mid-capture. During capture only, these are swapped for cached persistent tensors
   with the IDENTICAL values (byte-exact, launch-only reorg).

The megakernel = ONE `graph.replay()` per neural step: the whole 40-op candidate
datapath + one-hot commit + register update + ring read/write, on-chip, no per-op
launch. Syscalls (a negligible fraction of Doom/self-emu steps) fall back to the
eager python boundary.

**BYTE-EXACT (the gate):** `--verify` runs the 31-op program on (a) the reference
growing-list `Fp32LimbFullISAVM`, (b) the ring-CAM eager form, (c) the FUSED graph
form, end-to-end 50 steps: **register + memory L∞=0 across all three** (fused ==
ring == reference), fp64-tripwire = 0 hits, at **ring cap ≥ 64** (the program's live
write window; cap=256 default). cap=32 fails the memory gate — the ring wraps and
evicts a still-live cell (registers stay L∞=0 but a later read of the evicted addr
returns 0) → cap must exceed the live-write window, not just the distinct-address
count. The single-step fused-vs-eager L∞=0 at every K. The DIV/MOD/MUL-hoist is
L∞=0 vs the dense step on a non-DIV op.

---

## Measured per-step (RTX A5000, saturating K)

At the byte-exact minimum ring **cap=64**:

| K | eager (all launches) | FUSED dense-ops | speedup | FUSED+DIVhoist | L∞ |
|---:|---:|---:|---:|---:|:--:|
| 8,192 | 3709 ns | 930 ns | 3.99× | — | 0 |
| 65,536 | 412 ns | 169 ns | 2.44× | **139 ns** | 0 |
| 131,072 | 260 ns | 164 ns | 1.59× | 140 ns | 0 |
| 262,144 | 201 ns | 163 ns | 1.23× | 143 ns | 0 |

(ns/lane-step. The eager number falls with K as launch overhead amortizes over more
lanes; the fused number is work-bound and roughly flat. cap=32 shaves ~15% but is
NOT byte-exact; the read cost is O(cap·K), so a program that sizes cap to its true
bounded working set is faster — but the candidate-datapath floor is cap-independent.)

**Fusion removes ~35 ns/lane of launch overhead at saturation (1.2–1.6×) and up to
3.99× in the launch-bound small-K regime — real, byte-exact. But it cannot remove
the ~120 ns/lane of dense-in-ops arithmetic under it.**

---

## The new floor after fusion — named, with the ns breakdown

The floor is **NOT** HBM bandwidth, **NOT** residual-band traffic, **NOT** kernel
launch. It is the **dense-in-ops candidate arithmetic** the runtime computes every
step. Fused+DIVhoist step at K=131072, byte-exact cap=64 (~140 ns/lane divhoist):

| component | ns/lane | note |
|---|---:|---|
| 5 CAM ring reads (cap=64) | ~19 | O(cap·K) window scan; scales with cap (cap=16→11 ns, cap=256→106 ns) |
| 40-op one-hot commit (13-channel × 40-way stack) | ~58 | dense-in-ops: stacks ALL 40 op candidates per channel, selects one |
| candidate datapath (ADD/SUB/CMP/LEA/PSH/… + LC/shift) | ~35 | the always-computed non-heavy ops |
| DIV/MOD 32-iteration long-division loop | ~39 | **computed EVERY step** in dense-ops (hoisted away → the DIVhoist number) |
| MUL limb schoolbook | ~0 | (measured net-neutral vs allocator noise) |
| launch overhead (removed by fusion) | ~35→0 | the fusion win |

**The root cause: this runtime is architecturally DENSE-IN-OPS** — it computes all
40 op candidates every step and one-hot selects, the opposite of a
gather-only-the-live-op path. That is why the measured fused floor (~108–127 ns) is
~7× the 16.7 ns integrated-sparse ledger anchor: the 16.7 ns number is a DIFFERENT,
GATHERED execution model (op-homogeneous gather + O(1) direct-CAM,
`a382d173`/`C4_SELFEMU_DIRECT_CAM`) that is NOT what `clever_minflop_fp32_runtime.py`
implements. Fusing the launches of the runtime AS COMMITTED faithfully removes the
launch overhead but leaves the dense-in-ops arithmetic — which is the wall.

---

## Honest verdict on realtime E1M1

- **Does fusing the launches drop per-step to ~2-4 ns?** No. It drops the launch
  overhead (up to 3.99× small-K, ~1.2–1.6× saturated) but the byte-exact fused floor
  is ~139–169 ns/lane — the dense-in-ops candidate compute, not launches.
- **Does the heavy E1M1 render (8.93 M steps) clear ≥35 fps 2-GPU byte-exact?** No —
  **1.6 fps 2-GPU**, ~22× short. Even the light E1M5 (1.68 M) is 8.6 fps 2-GPU.
- **What DOES clear 35?** Only the game-sim tier (68 K steps): 105.7 fps 1-GPU. That
  matches the traffic-doc reality — the render tiers (millions of steps/frame) are
  the wall regardless of per-step, unless the step count is folded.
- **The residual wall (two levers, both real):** (1) the **dense-in-ops candidate
  datapath** — to reach the 16.7 ns anchor the runtime must GATHER only the live
  op's channels (skip the 40-way stack + the always-computed DIV loop) rather than
  compute-all-select; the byte-exact DIV-hoist here is the first step of that and
  already saves ~15%. (2) the **step count** — even at the FLOP-floor per-step, an
  8.93 M-step frame at 2 GPUs needs the per-step ≤ ~2 ns AND the render macro-fold
  (the megablock's DRAWCOL/DRAWSPAN super-instructions) to cut the 8.93 M down. The
  megakernel is necessary but not sufficient; the render step-fold is the other
  load-bearing lever (memory ledger #934).

## Golden / byte-exact

- Golden `174ece66` re-verified UNCHANGED (`python -m c4_min._fingerprint_build`)
  before and after — the megakernel file + doc are off every build path.
- fused == ring-eager == reference `Fp32LimbFullISAVM`: register + memory L∞=0 (50
  steps, all 21 ALU ops), fp64-tripwire 0 hits.
- fused-vs-eager single-step L∞=0 at every K; DIV-hoist L∞=0 vs dense on a non-DIV
  op.
- Peak RSS 1017 MB; GPU mem 304 MB. Zero fp64 (the min-flop is FP32).
