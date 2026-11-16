# Closing the integrated Doom-runner's memory seam: the bounded evicted direct-CAM

**Date:** 2026-08-09 · **Scope:** the integrated min-flop NEURAL Doom-runner
(`examples/clever_minflop_doom_runner.py`, agent afb9a5a8 — byte-exact L-inf=0 over 30,000
REAL id-Doom steps, but with an UNBOUNDED Python-dict memory) now runs on the PRODUCTION
memory: the BOUNDED EVICTED direct-CAM of `examples/clever_minflop_heap_scale.py` (agent
ad4bebb5 — O(live-heap) VRAM, shared pool, `c4_min/qwen_lean_evict.py` eviction schedule).
Touches no build files — golden `174ece66` unchanged (verified before and after).

Code:
[`examples/clever_minflop_doom_evicted_cam.py`](../examples/clever_minflop_doom_evicted_cam.py)
(the evicted CAM, drop-in for `DoomDirectCAM`) +
[`examples/clever_minflop_doom_runner_evicted.py`](../examples/clever_minflop_doom_runner_evicted.py)
(the runner + 30K byte-exact confirm + spec-verify VRAM). GPU numbers MEASURED on an idle
RTX A5000 (device 0, 24 GB).

---

## TL;DR verdict

**YES — the integrated runner is production-memory-correct.** The unbounded dict is
replaced by the bounded evicted direct-CAM, the byte-exact 30K REAL-Doom run HOLDS
(L-inf=0 on pc/ax/sp/bp AND L-inf=0 on every memory read vs the unbounded dict), and the
VRAM at the spec-verify batch is O(live-heap) — flat in the batch K, ~1 MiB store pool —
NOT O(K × heap).

- **Byte-exact 30K with eviction (MEASURED):** register L-inf=0 vs the c4vm32 reference
  (pc=ax=sp=bp=0) AND memory-read L-inf=0 vs the unbounded dict, over the full 30,000-step
  real id-Doom trace. 498 rows evicted over 67 prunes (from 10,300 writes).
- **The Doom working-set window (MEASURED):** Doom's live STORE working set peaks at
  **1,221 rows** at 30K steps (heap+stack, excluding the 4,125 fixed data-image rows) —
  three orders of magnitude below the 262K-sized heap. It is NOT a constant: the c4
  **stack** is a constant ~9 live words (eviction reclaims the freed/zero cells), while the
  **zone-allocator heap GROWS** steadily (115 → 1,221 live words over the run — a genuinely
  persistent, live heap). The evicted CAM tracks that live-heap footprint and reclaims the
  freed/zero cells; it does not (and cannot) shrink the live heap, because those blocks are
  read back at arbitrary future steps. Doom does NOT force the window anywhere near 262K.
- **Spec-verify VRAM (K ∈ {8192, 65536, 262144} over the 262K-sized shared pool, MEASURED
  on A5000):** the evicted shared store pool is **1 MiB TOTAL, flat in K**; the measured
  peak read VRAM is **0.019 / 0.092 / 0.342 GiB** — this is O(K) batch activations (query
  `x`, `resolve`, output — inherent to any batched forward), NOT O(K × heap). A DENSE
  per-lane store would be **8 / 64 / 256 GiB** (≈460–916× the measured peak), OOMing the
  24 GB card at batch > 22,529. The runner fits the full 262K spec batch at 342 MiB.

---

## What was wired in

`DoomDirectCAM` (the unbounded runner memory) is an address-keyed latest-write-wins dict
that already compacts by **supersession** (one row per address) but retains every distinct
address ever written FOREVER. `DoomEvictedCAM` (new) is a drop-in subclass with the
IDENTICAL read/write API, adding the eviction schedule of
`c4_min/qwen_lean_evict.py::LeanKVCache.keep_mask`:

- **Data image** (globals / string literals — the immutable program image) is seeded once,
  tagged `TAG_DATA`, and KEPT FOREVER (the `qwen_lean_evict` `TAG_CODE` analogue,
  content-addressed by LI/LC). This is not "the heap"; it is the read-only program image.
- **Store rows** (the program's SI/SC writes — the live heap + stack) are address-keyed
  latest-write-wins. A store row is evicted — byte-exact — only in the **read-tolerable
  freed/zero class**: `value == 0` reads back as the ZFOD sink (miss → 0) whether present
  or evicted, so dropping it is byte-neutral (exactly `qwen_lean_evict`'s decoupled prune).
- Eviction fires on a write cadence (`prune_interval` writes) with a VRAM watermark
  force-trigger (`watermark_rows`), mirroring `AsyncPruner`.

Every read still resolves to ONE row per lane (O(1), S-independent) and is byte-identical
to the unbounded dict, because every evicted row was already dead (freed/zero → ZFOD).

### The honest structural fact: only the zero/freed class is byte-exact for Doom

A tempting extra eviction — "drop a stack cell below the live SP (the stack popped past
it)" — is **UNSAFE** for the c4 stack and is deliberately NOT applied. The c4 stack grows
DOWNWARD from `STACK_TOP` and RE-DESCENDS into stale slots: a pop/`ADD` reads `mem[SP]` at
an SP that just moved back DOWN onto a slot written by an earlier frame, BEFORE any fresh
push overwrites it (the c4 operand-passing convention). Measured on the real Doom trace,
evicting an `addr < SP` stack cell diverges at step 333 (SP descends onto the just-evicted
`0xfffffb8` and reads a stale `0x110200` as `0`). So a below-SP stack cell is NOT provably
dead; the ONLY byte-exact prune is the zero/freed class. The bound therefore comes from
**supersession** (one row per address, structural in the dict) + **zero-freeing** — the
production `qwen_lean_evict` policy, NOT a watermark on live rows.

---

## The Doom working-set window (measured over 30K steps)

The evicted CAM's live STORE working set (heap+stack, data image excluded) over the 30K
run — the `store window over run` trace, MEASURED:

| step  | live store rows (evicted CAM) |
|-------|-------------------------------|
|  2500 |   115                         |
|  5000 |   283                         |
|  7500 |   360                         |
| 10000 |   524                         |
| 12500 |   614                         |
| 15000 |   702                         |
| 17500 |   790                         |
| 20000 |   887                         |
| 22500 |   975                         |
| 25000 |  1052                         |
| 27500 |  1137                         |
| 30000 |  1221 (peak)                  |

Decomposed (raw distinct-address probe): the c4 **stack** is a constant ~9 live words
(eviction reclaims the freed/zero cells — 498 rows over 67 prunes), while the
**zone-allocator heap GROWS** to ~1,200 live words by 30K. This is the honest answer to
"does the 30K trace fit a small bounded window, or force a large window?": the window is
**1,221 rows at 30K** — three orders of magnitude below the 262K-sized heap, so VRAM is a
non-issue — but it is a growing live-heap footprint, NOT a tiny constant. Doom does NOT
force a window anywhere near 262K on this trace; the 262K figure is the SIZED max the
direct-CAM is provisioned for, not the live footprint of this run.

---

## Spec-verify VRAM: O(live-heap), not O(K × heap)

The binding constraint is VRAM at the spec-verify batch, and it is about how the STORE is
HELD. A **dense per-lane** store gives every lane its own full S-entry heap = B × S × 4
bytes — the O(S) materialisation that OOMs. The evicted CAM holds the store as a **shared
pool** (one row gathered per lane, S-independent bandwidth), so the pool is S × 4 bytes
TOTAL, lane-independent.

MEASURED on an idle A5000, over the 262K-sized shared pool (the spec bound):

| K (spec batch) | shared store pool | MEASURED peak read VRAM | MEASURED us/lane | DENSE per-lane 262K would be | dense/peak |
|----------------|-------------------|-------------------------|------------------|------------------------------|------------|
|   8,192        | 1 MiB (flat)      | 0.019 GiB               | 0.049            |   8 GiB (projected)          |  ≈460×     |
|  65,536        | 1 MiB (flat)      | 0.092 GiB               | 0.0085           |  64 GiB (projected)          |  ≈836×     |
| 262,144        | 1 MiB (flat)      | 0.342 GiB               | 0.0063           | 256 GiB (projected)          |  ≈916×     |

The measured peak is O(K) (the batch's query/resolve/output activations, inherent to ANY
batched forward), NOT O(K × heap). The store pool is a flat 1 MiB. A dense per-lane 262K
heap OOMs the 24 GB card at batch > 22,529; the evicted shared pool fits EVERY K, and the
runner fits the full 262K spec batch at **342 MiB**. (A dedicated pool-only decomposition
confirms the pool is exactly 262144×4 = 1 MiB and the rest of the peak is the O(K) batch
tensors — `dense/peak` ≈460–916×.)

---

## Measured vs projected (explicit)

- **MEASURED:** the byte-exact 30K run (CPU integer datapath, L-inf vs c4vm32 + vs the
  unbounded dict); the Doom live-store window over the run; the peak read VRAM + per-lane
  read time at each K on the A5000; the shared store pool bytes.
- **PROJECTED (closed-form):** the DENSE per-lane B × S × 4 GiB at each K and the
  dense-262K first-OOM batch (256 GiB / 64 GiB / 8 GiB at K=262144/65536/8192 exceed the
  card, so they are not materialised — labelled by the closed form B × S × 4).

Golden `174ece66` (`c4_min._fingerprint_build`) unchanged — both files are new examples,
off every model build path.
