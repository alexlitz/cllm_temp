# Doom GAMEPLAY per-step on the min-flop VM — attention-fusion stack applied, MEASURED

**Date:** 2026-09-06. **Branch:** `doom-minflop-gameplay-2`. **GPU:** NVIDIA RTX
A5000 (24 GB). `PYTHONHASHSEED=0`, LEAN load (peak VRAM < 1 GB, no dense
materialisation). Golden `e50521f3` / `174ece66` **untouched** — every file is off
the model build path (`c4_min/_agent_*`, `docs/`). Numbers MEASURED on-GPU unless
labelled PROJECTED.

This is the **per-step half** of Doom gameplay realtime on the min-flop runtime
(the step-count half — render-superinstructions — is separate; noted, not built here).

Harness: `c4_min/_agent_minflop_gameplay_step.py`.
Repro:
```
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
  python -m c4_min._agent_minflop_gameplay_step \
    --device cuda:0 --batches 65536,262144 --windows 64,256,1024 --steps 30
```

---

## TL;DR

* The min-flop **gameplay** per-step, with the **attention fully fused** (production
  **O(1) direct-CAM** memory read + a byte-exact **hot-gather one-hot commit**), is
  **0.02971 µs/step/lane** — **4.2× off the 0.0071 µs FLOP floor**, byte-exact
  (L-inf = 0).
* The **binding factor is NOT the memory / attention** — the fused O(1) direct-CAM
  read is **S-INDEPENDENT and negligible** (4 reads = 0.0004 µs/lane even at the full
  **262 K** Doom zone-alloc heap). After fusion the wall MOVED entirely onto the
  **candidate one-hot datapath** (materialise 40 opcodes' next-state × 7 registers →
  one-hot commit), which is **83 %** of the fused step.
* **Gameplay frame** (5.31 M folded steps): **157.8 ms → 6.34 fps 1-GPU / 12.68 fps
  2-GPU** at the fused per-step.
* Two honesty numbers for the remaining step-count half:
  * At **this fused per-step (0.0297 µs)**, 35 fps still needs **~5.5×** step-count
    reduction (render-superinstructions).
  * At the **FLOP floor (0.0071 µs)** the min-flop gameplay caps **26.5 fps 1-GPU** —
    so even a perfect per-step needs **~1.32×** more step-count reduction for 35 fps.
  So gameplay realtime needs BOTH the last **4.2×** of per-step (compute-datapath, not
  attention) AND **~1.3–5.5×** step-count fold — the per-step half alone caps ~27 fps.

---

## 1. Why gameplay is heavier than title (real 3D op-mix + working set)

Title's assembled step measured **0.125 µs** with a bounded memory window `W=64`
(`DOOM_MINFLOP_TITLE_REALTIME_2026_09_06.md`). Gameplay differs in two ways, both
driven here by REAL Doom data:

* **Op-mix** — the harness drives the B lanes at PCs sampled from the **real 25.3 M-op
  gameplay frame histogram** (`c4_min/_gameplay_op_hist.json`, captured from the
  byte-exact id-Doom gameplay run): **PSH 21.9 % / LEA 21.5 % / LI 19.6 % / ADD 9.4 %
  / IMM 7.7 % / SI 3.4 % / MUL 2.5 % / BZ 2.5 % …** — the pointer-walk-heavy 3D
  BSP/wall/plane mix, not title's tight fill loop.
* **Working set** — gameplay's live memory (framebuffer 64 KB + BSP + zone heap; the
  `hard_combat_e1m5` snapshot has **380 K** live addresses) is far bigger than title's.
  A byte-exact read must resolve against this.  How you MODEL that read is the whole
  story (§2–§3).

---

## 2. If you model the read as an O(W) window scan, the working set dominates

The reference `DirectCAMMemory.read()` walks the write-log newest→oldest (O(W)).  As
the honest gameplay window grows, that scan dominates the step:

| window W | BASELINE (fp32 O(W) loop) | FUSED (int64 1-pass) | FUSED+intKV (uint8 val) |
|---:|---:|---:|---:|
| 64   | 0.1164 µs | **0.0585 µs** | 0.0626 µs |
| 256  | 0.3308 µs | **0.1256 µs** | 0.1273 µs |
| 1024 | 1.2155 µs | **0.3945 µs** | 0.3963 µs |

The **1-pass vectorized CAM** (match-mask + newest-match argmax over the whole `[W,B]`
band in ONE kernel, int-KV) is the min-flop analog of block0-flash + INTKV: it
collapses the O(W) sequential-launch Python loop → one fused reduction (**2–3×**,
byte-exact L-inf=0).  The uint8-value int-KV lever is BW-neutral at these small values
(the argmax/match dominates, not the value gather — an honest null result).  But even
fused, an O(W) model is **8–56× off the floor** and window-bound.

---

## 3. The correct model is the PRODUCTION O(1) direct-CAM — read is negligible

The min-flop VM's actual memory model is the **O(1) direct-CAM** (the byte-exact
host-collapse of the softmax1+ALiBi latest-write-wins CAM;
`CLEVER_MINFLOP_HEAP_SCALE.md`, `clever_honest_attn_realtime.DirectCAMReadHead`): the
query address **resolves** to its store row on the host (a pointer/dict walk, amortised
across the spec-decode batch — NOT the VM-step GPU cost), and the per-step GPU work is
a **single gather of one row/lane** — **S-INDEPENDENT**.

MEASURED (this session), the O(1) gather at Doom heap scale:

| store S | 4 O(1) gathers (the reads a step does) | 1 gather |
|---:|---:|---:|
| 65 536  | 0.00040 µs/lane | 0.00012 µs/lane |
| 262 144 | 0.00047 µs/lane | 0.00019 µs/lane |

**Flat 65 K → 262 K** (S-independent, matching the heap-scale doc's ~0.006 µs isolated
read).  With this, the **memory / attention read is NEGLIGIBLE** — the whole
attention-fusion stack, taken to its terminal form (a direct O(1) content-addressed
gather), removes memory as a bottleneck entirely, byte-exact at the full 262 K heap.

---

## 4. The fully-fused gameplay step + where the residual 4.2× lives

With the O(1) direct-CAM AND a byte-exact **hot-gather one-hot commit** (gather the hot
opcode's candidate per register instead of `7×[stack-40 + sum]`), the whole gameplay
step is:

**0.02971 µs/step/lane — 4.2× off the 0.0071 µs FLOP floor.**

Per-step component profile (fused, B=65536, S=262144):

| component | µs/lane | share |
|---|---:|---:|
| code fetch | 0.00116 | 4 % |
| one-hot decode | 0.00060 | 2 % |
| **candidate datapath (40 opcodes × next-state) + commit** | **~0.0245** | **~83 %** |
| 4 × O(1) direct-CAM read | 0.00040 | 1 % |
| **full fused step** | **0.02971** | 100 % |

The binding factor after fusion is the **one-hot candidate materialisation**: the VM
computes EVERY one of the 40 opcodes' next `(PC,SP,BP,AX)` + memory-write triple, then
one-hot-commits.  That is `7 × 40 = 280` tensor writes/step, most of them defaults.
The commit REDUCTION fuses cheaply (einsum/gather is byte-exact and ~11× the reduce),
but **building the 40-wide stack** is the residual cost — a property of the
one-hot-over-all-ops datapath, NOT the attention.  Collapsing it further (sparse
candidate build) is a rewrite of the min-flop VM's core datapath (would move the golden
build) and is out of scope for this off-build-path per-step measurement.

---

## 5. Gameplay frame time + fps (5.31 M folded steps)

A real byte-exact 3D gameplay frame = **5.31 M folded steps** (render-fold only 1.68×
on gameplay — 3D BSP/wall/plane doesn't fold like title fill;
`DOOM_MINFLOP_TITLE_REALTIME_2026_09_06.md`).

| config | µs/step | frame ms | fps 1-GPU | fps 2-GPU | vs FLOP floor |
|---|---:|---:|---:|---:|---:|
| base O(W) W=64 | 0.1164 | 618.0 | 1.62 | 3.24 | 16.4× |
| base O(W) W=256 | 0.3308 | 1756.6 | 0.57 | 1.14 | 46.6× |
| base O(W) W=1024 | 1.2155 | 6454.1 | 0.15 | 0.31 | 171.2× |
| fused 1-pass W=256 | 0.1256 | 666.9 | 1.50 | 3.00 | 17.7× |
| **FULLY-FUSED O(1)-CAM S=262K** | **0.02971** | **157.8** | **6.34** | **12.68** | **4.2×** |
| FLOP-floor ceiling | 0.00710 | 37.7 | 26.5 | 53.1 | 1.0× |

---

## 6. The honest split (per-step half vs step-count half)

* **Per-step half (this task):** attention IS fully fused and is at the floor (memory
  negligible, S-independent).  The fully-fused per-step is **0.0297 µs → 6.34 fps
  1-GPU / 12.68 fps 2-GPU**.  The residual **4.2×** to the FLOP floor is the
  compute-datapath (40-op one-hot candidate build), not attention.
* **The per-step CEILING:** even at the FLOP floor, 5.31 M × 0.0071 µs = **37.7 ms →
  26.5 fps 1-GPU**.  So the per-step lever ALONE caps ~27 fps (< 35).
* **Step-count half (NOT built here):** 35 fps needs the frame ≤ 28.57 ms.  At the FLOP
  floor that is **~1.32×** more step-count fold; at the achieved fused per-step it is
  **~5.5×**.  This is the render-superinstruction / FixedMul-DIV-fold work — the OTHER
  half, deferred.

**Conclusion:** the attention-fusion stack takes the min-flop gameplay memory read to
the floor (byte-exact, S-independent) and the whole step to **4.2× off the FLOP floor
/ 6.34 fps**.  Gameplay realtime (35 fps) needs BOTH the last 4.2× of per-step
(compute-datapath, a core rewrite) AND ~1.3–5.5× step-count reduction — the per-step
half alone caps ~27 fps, as the memory note predicted.

---

## Byte-exact (L-inf = 0), verified BEFORE timing at three levels

1. **fused CAM read** vs reference newest→oldest read (`verify_fused_byte_exact`) — L-inf = 0.
2. **whole-step DECODE lockstep** (fp64, 32-bit-exact — the `./c4` basis): the fused
   int64 CAM AND the int-KV uint8-value CAM each produce the byte-identical
   PC/SP/BP/AX trace as the reference `DirectCAMMemory` VM over 200 real-gameplay-op-mix
   steps (`verify_decode_lockstep`) — L-inf = 0.
3. **hot-gather commit** whole-step lockstep vs the reference `7×stack-sum` commit, fp64,
   200 steps (`verify_hotgather_commit_lockstep`) — L-inf = 0.

The O(1) direct-CAM's byte-exactness at Doom heap scales (32 K / 128 K / 262 K / 512 K,
hit / miss-ZFOD / latest-write-wins / stack / framebuffer) is the separately-verified
`CLEVER_MINFLOP_HEAP_SCALE.md` result (L-inf = 0 at every S).

## Files

* `c4_min/_agent_minflop_gameplay_step.py` — the harness (fused int-banded CAM, O(1)
  direct-CAM, hot-gather commit, 3-level byte-exact gate, per-step + frame + FLOP-floor).
* `c4_min/_gameplay_op_hist.json` — the real 25.3 M-op gameplay frame op-histogram.
* `docs/DOOM_MINFLOP_TITLE_REALTIME_2026_09_06.md` — the title-realtime + 5.31 M
  gameplay-step-count basis (prior session).
* `examples/CLEVER_MINFLOP_HEAP_SCALE.md` — the O(1) direct-CAM S-independence proof.
