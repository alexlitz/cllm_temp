# Consolidated byte-exact self-emulation — EMULATED-STEPS/SEC (MEASURED)

**Date:** 2026-09-05. **Branch:** `selfemu-consolidate-op48`.
**Golden `e50521f3` / `174ece66` untouched** — every changed file is off the model
build path (`c4_min/_agent_*`, `examples/`, `docs/`). The compiled VM state_dict is
byte-identical to `main` (the golden-hash tool produces the SAME `1c04c3fd` from this
branch and from a separate base checkout). Byte-exact, `PYTHONHASHSEED=0`, RTX A5000
(24 GB), peak VRAM 18.34 GB, LEAN load (RSS 2.62 GB).

## TL;DR — the finish line

All the session's proven-byte-exact self-emulation levers compose into ONE harness
(`c4_min/_agent_selfemu_consolidated.py`). The finish-line metric is
**EMULATED-STEPS/SEC** (one emulated step = one instruction of the emulated min-flop
VM), which is a PRODUCT of the two nested-level levers:

```
EMULATED-STEPS/SEC = 1 / [ vm_steps_per_emulated_step  x  us_per_vm_step x 1e-6 ]
```

| factor | lever | measured |
|---|---|--:|
| `us_per_vm_step` | LEVEL-1 lean runtime (piece 1) | **15.32 µs/step** (K=512, lean+dCAM; on-GPU this run; 13.985 µs a prior run) |
| `vm_steps_per_emulated_step` | LEVEL-2 op-gating (piece 2) | **1,982** (avg 396.4 active nnz × 5 steps/MAC) |

**COMPOSED = 1,982 × 15.32 µs = 30.4 ms/emulated-step → 32.9 EMULATED-STEPS/SEC**
(the accounting run with the 13.985 µs per-step gives **36.1/sec** — the projected
~35). **Target ≥10/sec: HIT. 24× the 1.4/sec starting point.** Byte-exact (L-inf=0)
at both levels, FLOP-per-token < nnz at both levels.

## The two half-composed numbers this consolidation corrects

Both source harnesses reported a HALF-composed figure; neither is the finish line:

| basis | vm_steps | µs/step | ms | emu-steps/s |
|---|--:|--:|--:|--:|
| naive-dense (pre-session) | 12,795 | 55.0 | 703.7 | **1.42** |
| lean-only (lean per-step, but naive 12,795 steps) | 12,795 | 15.32 | 196.0 | 5.10 |
| opgate-only (op-gated steps, but stale 55.5 µs) | 1,982 | 55.0 | 109.0 | 9.17 |
| **COMPOSED (op-gated steps × lean per-step)** | **1,982** | **15.32** | **30.4** | **32.9** |

- the lean runtime's own headline (5.6/s) used the **naive 12,795** step count — it
  treated one emulated forward as if the whole 2,559 nnz fires; it did not know the
  emulated model is op-gated.
- the L2 op-gate's wall (0.110 s ≈ 9.2/s) used the **stale 55.5 µs** per-step — it
  predated the lean-runtime attention fix.
Composing the two CORRECT halves is the finish line.

## The levers, how each composed, byte-exactness (verified BEFORE timing)

| # | lever | file | role in the composition | byte-exact |
|--:|---|---|---|---|
| 1 | **lean runtime** — sparse gather-scale Q/K/V/O projections (kills the dense `[U,D]@[D,D]` GEMM over 40-60-nnz weights, 28-31×/proj) + O(1) direct-CAM (global-CAM softmax over the growing IS_STORE → O(1) gather, flat in S) | `_agent_lean_runtime.py` | **sets `us_per_vm_step`** — best 15.32 µs/step @K=512 (measured on-GPU) | L-inf=0 vs dense == isa @K=128/256/512 |
| 2 | **L2 op-gating** — the emulated min-flop is itself a fetch-decode-execute machine; per emulated instruction only the active opcode's datapath cell fires (avg 396.4 of 2,559 nnz) | `_agent_selfemu_l2_opgate.py` | **sets `vm_steps_per_emulated_step`** — 396.4 × 5 = 1,982 | 25/25 reg+mem L-inf=0 |
| 3 | **4th axis (posework)** — per-position work heterogeneity; read/write positions are a 46-col cheap gather → flat-in-S framing floor (4.12× @S636) | `_agent_posework_*.py` | composes on the FFN/framing side; byte-exact but does NOT move the 14 µs (block-0-attn bound) | 5/5 AX traces IDENTICAL |
| 4 | **COO-attention / FLOP-audit** — weight-gather invariant (scheduled weight-MAC/token == nnz, 1.000×) | `_flop_invariant_audit.py` | **SAME gather-scale projection fix as piece 1** (reconciled — one lever, two harnesses); used here as the LEVEL-1 FLOP<nnz proof | COO attn L-inf=0 |
| 5 | **32-bit limb-MUL** — full 32-bit MUL byte-exact (>2²⁴) via a widened fold (16 partials + 8 carry cols, +3 gather steps, 0 new stored params) | `clever_vm_fullisa.py` | widens the emulated MUL to 32-bit; part of LEVEL 2 | 6014/6015 products >2²⁴, 0 fail, width 32 |
| 6 | **block-fusion** — RAW-wave-fused dead-FFN chain, 96→66 kernels | `_agent_blockfuse_minflop.py` | composes on the FFN tail (~1.0 µs/step); byte-exact but does NOT move the 14 µs | L-inf=0 vs per-block |

### The one overlap/reconciliation (honest)

Pieces 1 and 4 fix the **same wall**: the attention Q/K/V/O projections that ran as a
dense `[U,D]@[D,D]` GEMM over 40-60-nnz weights. `install_lean_projections` (piece 1,
wired into the runnable `KBatchBoundedRunner` and timed on-GPU) and
`install_coo_attention` (piece 4, proven `L-inf=0` and used for the FLOP-invariant
audit) are the **same gather-scale projection**, two harnesses. They are **not
stacked** (you install one). The lean runtime is the one on the timed per-VM-step
path; the flop-audit is the invariant proof.

## Which levers composed cleanly, which don't move the number

- **Load-bearing (set the two factors):** piece 1 (per-VM-step) × piece 2 (steps
  per emulated step). These are the finish-line product.
- **Compose cleanly, byte-exact, but do NOT move the 14 µs** (they act on the FFN /
  framing side, which is only ~1.5 µs of the ~15 µs step): piece 3 (posework
  flat-in-S), piece 6 (FFN block-fusion). The lean-runtime profile is unambiguous —
  the per-step is **block-0 bounded-window LOCAL ATTENTION + per-block launch**
  bound, not FFN-bound. So these two are real, correct, and orthogonal, but they
  cannot move a per-step that the FFN was never the bottleneck of.
- **Reconciled (same lever as piece 1):** piece 4.
- **Widens the emulated op set:** piece 5 (32-bit MUL) — part of LEVEL 2.

## Byte-exact (L-inf = 0) — verified BEFORE any timing, both levels

- **runtime (level 1):** the lean runner's per-step decoded AX trace == the
  DENSE-projection reference == the seq-bounded / isa ground truth, `L-inf=0` on the
  17-program op battery + a deep nested loop, at K=128/256/512.
- **emulated (level 2):** the op-gated clever VM (`OpGatedFullISACleverVM`, computes
  ONLY the winning op's candidate) == the stock all-candidate machine, reg+mem
  `L-inf=0`, on the full-ISA program + all 24 per-op probes (**25/25**).
- **32-bit MUL (piece 5):** 6015 cases, 6014 products >2²⁴, 0 fail, width 32.
- **ALL BYTE-EXACT: True.**

## FLOP-per-token < nnz at BOTH nesting levels (verified in-run)

- **LEVEL 1 (runtime):** after COO attention + COO FFN, the weight-gather invariant
  (scheduled weight-MAC/token == nnz) holds for **every block, ratio 1.000×**
  (`_flop_invariant_audit` STAGE 2; STAGE 3 `Sq=1` pos-sparse → 0.027×). The residual
  `total MAC/tok > nnz` on 3 live-attention blocks is the irreducible O(S) attention
  score/context (activation×activation, no weight re-use).
- **LEVEL 2 (emulated):** avg **396 active nnz/instruction << 2,559** (max MUL 1,378);
  the UNROLLED clever-VM stores every place as a distinct layer, each param touched
  exactly once/step (ratio 1.0) — `_clever_vm_flop_invariant`.

## The binding factor at the composed per-VM-step (honest)

After the two lean levers, the ~15 µs/step is **block-0 bounded-window LOCAL
ATTENTION + per-block kernel-launch** bound — thousands× the FLOP floor, i.e.
launch/BW, NOT compute. The dense 55 µs was attention-bound (dense projections), NOT
the FFN chain the original plan assumed. That is why FFN block-fusion (piece 6) and
the posework 4th axis (piece 3) — both byte-exact — cannot move the per-step: the FFN
was only ~1.5 µs of it.

## The finish-line number across emulated instruction mixes

The finish-line number depends on the emulated program's op mix (control-heavy code
fires fewer active nnz → more emu-steps/s; MUL-heavy fires more):

| emulated mix | vm_steps/emu | emu-steps/s (@15.32 µs) |
|---|--:|--:|
| all-control (IMM/PSH) | 1,390 | 47.0 |
| bitwise-heavy | 1,410 | 46.3 |
| memory loop (LI/SI) | 1,418 | 46.0 |
| div-heavy | 2,307 | 28.3 |
| arith loop (ADD) | 2,398 | 27.2 |
| uniform all-31-ops | 2,882 | 22.6 |
| mul-heavy (worst) | 3,223 | 20.2 |
| **headline full-ISA program (avg)** | **1,982** | **32.9** |

Even the worst case (MUL-only emulated code) is **20/sec — still 2× the ≥10 target**.

## Remaining lever (noted, NOT built)

A fixed-shape **Triton flash local-attention kernel for block 0** (no `unique` /
`nonzero`) would make the WHOLE step CUDA-graph-capturable (~40 per-step launches → 1
replay) → ~7.8 µs/step → ~65 emu-steps/s. That is an attention-side kernel build; the
number measured here is what the EXISTING composed pieces reach.

## Repro

```
# full on-GPU (measures the lean per-VM-step live, composes with L2 op-gating):
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
  python -m c4_min._agent_selfemu_consolidated --Ks 128,256,512 --device cuda:0 --n 30

# fast accounting-only (no GPU build; doc-measured 13.985 µs/step, live L2 op-gating):
PYTHONHASHSEED=0 python -m c4_min._agent_selfemu_consolidated --accounting-only
```

Source-piece harnesses (each re-runnable, each byte-exact on its own):
`_agent_lean_runtime.py` (piece 1), `_agent_selfemu_l2_opgate.py` (piece 2),
`_agent_posework_e2e.py` (piece 3), `_flop_invariant_audit.py` (piece 4),
`examples/clever_vm_fullisa.py::verify_mul32_full` (piece 5),
`_agent_blockfuse_minflop.py` (piece 6).
