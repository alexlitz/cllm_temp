# Self-emulation on Doom's sparse runtime — two emulated models (MEASURED)

**Date:** 2026-09-05. **Branch:** `selfemu-minflop-doomrt-op48`.
**Golden `e50521f3` / `174ece66` untouched** (all files off the build path:
`c4_min/_agent_*`, `examples/`, `docs/`). Byte-exact, `PYTHONHASHSEED=0`,
measured on `cuda:0` (RTX A5000, 24 GB), peak VRAM 18.24 GB.

## What was measured

The HOST is **Doom's sparse runtime**: the compact-sparse VM
(`build_compact_sparse_streaming`) driven by the composed session stack —
**bounded-KV (window=64) + block-skip + pos-sparse (query-row-only) +
direct-CAM + fused-FFN megakernel (`C4_FUSED_FFN_MEGAKERNEL=1`) + CUDA
graph**. This is the runtime that runs Doom at ~0.43–1 µs/step (with the
render-macro step-fold, see the binding-factor note).

The two **emulated models** whose forward we self-emulate:
- **(a) `build_compact_sparse_streaming`** — 168,835 nnz (BASELINE)
- **(b) the min-flop clever VM** (`examples/clever_vm_fullisa.py`,
  `--census`) — **2,559 nnz** unrolled (473 looped) (IMPROVED)

A transformer forward is a stack of MACs; the self-emulated forward runs one
small VM program (a scalar MAC / dot term) per model MAC. So the self-forward
**VM-STEP COUNT ∝ the emulated model's nnz** (its MAC count). The per-VM-step
is the HOST's cost — the **same for both** emulated models. The model swap
buys STEP COUNT, not per-step.

## Byte-exactness (verified BEFORE timing)

`verify_kbatch` at K=1/32/128: the K-batch bounded == sequential bounded ==
free-draft, per-step decoded AX **L-inf=0** on the full battery
(IMM/ADD/SUB/MUL/DIV/MOD/AND/SHL/EQ/LT/LI/LEA/BZ/BNZ/JMP/JSR-LEV/SI-LI) + a
deep nested loop. **ALL BYTE-EXACT.**

The composed pos-sparse+direct-CAM path was also byte-exact vs the full-238
dense-over-positions reference (`verify_composition`, L-inf=0).

The min-flop VM itself is byte-exact (L-inf=0 on PC/SP/BP/AX + stack +
memory) across all 31 dispatch opcodes; its whole-value **32-bit MUL is
byte-exact via the fp32 8-bit-limb radix-256 datapath**
(`verify_limb_mul_full64`: exact over 20,000 random full-64-bit products,
`col_peak_acc=260864 < fp32_ceiling=16,777,216`, **no fp64**). So the
"32-bit MUL >2²⁴ needs the limb datapath" caveat is HANDLED — the min-flop
runs it byte-exact.

## steps/MAC (measured on the c4 ISA via `isa.interpret`)

| basis | steps/MAC |
|---|--:|
| scalar MAC (IMM,PSH,IMM,MUL,HALT) | 5 |
| dot amortized/term (matmul inner unit, width 2→32) | 5.00 → 5.94 |

We report at **5.0 steps/MAC** (scalar; the leanest honest byte-exact form).
A memory-streamed accumulate could push toward ~2.4 (the older ~23 s
baseline target assumed this); the natural byte-exact `dot_prog` measures
5–6, so the honest baseline wall is ~47–57 s, not 23 s.

## MEASURED per-VM-step (bounded-KV composed Doom runtime)

| K | kv_rows | ms/forward | **ms/step (eff)** | us/step |
|--:|--:|--:|--:|--:|
| 1   | 64  | 2.617 | 2.6172 | 2617 |
| 32  | 64  | 3.687 | 0.1152 | 115.2 |
| **128** | 133 | 7.106 | **0.0555** | **55.5** |

Best composed effective per-VM-step = **55.5 µs/step (K=128)**.

(The S=900 un-bounded pos-sparse path is DIV-dominated: DIV alone = 241 ms/step,
weighted-mix ~seconds — that is the "K/V-over-all-S attention floor" and is
why the bounded-KV window=64 path is the honest Doom substrate.)

## Self-forward step-count + emulated-forward WALL (per-step × steps)

At the best composed per-step (K=128, 55.5 µs), 5.0 steps/MAC:

| emulated model | nnz (MACs) | self-forward VM steps | **forward WALL** | sub-second? |
|---|--:|--:|--:|:--:|
| **build_compact BASELINE** | 168,835 | 844,175 | **46.86 s** | no |
| **min-flop IMPROVED** | 2,559 | 12,795 | **0.710 s** | **YES** |

Model-swap multiplier: **66.0× fewer VM steps** (168,835 → 2,559 nnz) →
**66× faster forward wall** (46.86 s → 0.710 s).

At K=1 (single-stream): baseline 2209 s, min-flop 33.5 s.
At K=32: baseline 97.3 s, min-flop 1.47 s.

## Binding factor (honest)

- **The per-step is bound by the HOST transformer's own attention+FFN over
  the bounded window.** It is the SAME 55.5 µs for both emulated models — the
  emulated model's nnz (168,835 vs 2,559) changes the STEP COUNT, not the
  per-step. min-flop's tiny nnz does NOT floor the per-step higher (it is
  not the host); the host per-step floor is the compact-sparse VM's bounded
  attention + the ~264-block FFN chain (fused-megakernel + graphed).
- **55.5 µs ≈ the dense-55µs figure, and is 129× the 0.43 µs Doom base-step.**
  The 0.43 µs Doom step is a SEPARATE lever — the DRAWPATCH/megablock render-
  macro **step-FOLD** that collapses many VM steps into one macro-op — NOT
  measured here. This measurement is the honest per-*VM*-step of the full
  transformer host on the bounded-KV path; it does not include the step-fold.
- **K-batching is the per-step lever that IS applied** (2.62 ms K=1 →
  0.0555 ms K=128, 47× amortization). The FFN passthrough-chain
  fused-megakernel + CUDA graph is composed in and byte-exact.

## Does min-flop + Doom-runtime + opts reach sub-second / Doom base-step?

- **Sub-second forward: YES** for the min-flop emulated model (0.710 s at
  K=128), a 66× win over the build_compact baseline (46.86 s). This is the
  model-swap (step-count) lever delivering exactly the projected 66×.
- **Doom base-step (0.43 µs) per-VM-step: NO** — the composed bounded-KV
  per-step floors at 55.5 µs (129× off 0.43 µs). Reaching 0.43 µs needs the
  render-macro **step-fold** (a different, render-specific lever), not the
  per-VM-step arithmetic path measured here.

## Repro

```
C4_FUSED_FFN_MEGAKERNEL=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
  python -m c4_min._agent_selfemu_minflop_doomrt \
    --Ks 1,32,128 --window 64 --code-size 64 --device cuda:0 --n 30
```

Also: `python examples/clever_vm_fullisa.py --census` (2,559 nnz),
`--fullisa` (byte-exact 31/31 opcodes),
`python -m c4_min.bench_pf_kbatch --K 1,32,128 --window 64 --code-size 64
--graph` (the bounded-KV Doom-runtime per-step).
