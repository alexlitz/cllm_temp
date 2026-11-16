# Lean runtime for the self-emulated transformer forward — MEASURED

**Date:** 2026-09-05. **Branch:** `selfemu-lean-runtime-a1`.
**Golden `e50521f3` / `174ece66` untouched** (all files off the build path:
`c4_min/_agent_*`, `examples/`, `docs/`). Byte-exact, `PYTHONHASHSEED=0`,
measured on an RTX A5000 (24 GB), peak VRAM 18.35 GB, LEAN load (RSS 2.7 GB).

## TL;DR

The 55 µs/VM-step of the composed Doom runtime is **ATTENTION-bound, not
FFN-bound** — the prior FFN-block-fusion plan could not move it because the FFN
tail is only ~1.5 µs of the 55 µs. Two composable, byte-exact attention-side
levers cut the per-step **3.8×**:

1. **sparse gather-scale attention projections** (the "never dense" fix): the
   Q/K/V/O projections ran **DENSE** (a `[U_keys, D] @ [D, D]` cuBLAS GEMM) over
   **40-60-nnz** weights (99.998 % zero); running them as a gather-scale is
   28-31×/proj → the per-step drops 55 → **20 µs/step @ K=512**.
2. **O(1) direct-CAM** for block 11's global CAM (production `C4_SELFEMU_DIRECT_CAM`):
   the softmax over the growing IS_STORE set (O(S)) becomes an O(1) gather, flat in
   S → 20 → **14.6 µs/step @ K=512**.

**BEST composed per-VM-step = 14.6 µs (K=512), 3.8× faster than the 55 µs dense.**
The min-flop self-forward wall drops **0.71 s → 0.186 s = 5.4 forwards/sec** (up
from 1.4/sec). We do **not** reach 10/sec: the new binding factor is block 0's
bounded-window local attention (a `unique`+gather+einsum+softmax1 chain, ~10 µs)
and the per-block launch overhead.

## The diagnosis (measured, corrects the task premise)

A per-block profile of the ACTUAL per-VM-step (`_agent_lean_runtime --profile`)
at K=128 (the composed bounded-KV runtime, an ADD/arith step, 14 live blocks):

| block | name | attn | dense-proj us/step | lean-proj us/step |
|--:|---|:--:|--:|--:|
| 0 | ingest+recompose | local (20 heads) | **41.6** | **13.2** |
| 11 | stack-pop-cam | global CAM (O(S)) | **10.1** | **9.7** |
| 1,2,3,8,9,27-31,227,248 | passthrough FFN | none | ~1.2 each | ~1.2 each |

The FFN tail (12 passthrough blocks) is ~1.5 µs of the step. **Block 0's local
attention alone was ~40 µs** — and it was 40 µs because
`W_k.linear` / `W_v.linear` project K/V over the ~3874 unique local-window key
rows through a **dense `[3874,1909] @ [1909,1909]` GEMM** even though `W_k` has
**60 nonzeros** and `W_v` **40**. That is a 14-GFLOP dense GEMM over 99.998 %
zeros — the "never dense" violation.

Per-projection A/B (K=128, U=3874 key rows):

| proj | shape | nnz | DENSE `linear` | SPARSE gather-scale | speedup | L-inf |
|---|---|--:|--:|--:|--:|--:|
| W_k | 1909×1909 | 60 | 2.10 ms | 0.073 ms | 28.7× | 9.8e-4 |
| W_v | 1909×1909 | 40 | 2.09 ms | 0.074 ms | 28.2× | 0 |
| W_q | 1909×1909 | 40 | 2.07 ms | 0.074 ms | 27.9× | 0 |
| W_o | 1909×1909 | 40 | 2.05 ms | 0.067 ms | 30.6× | 0 |

(The W_k 9.8e-4 residue is gather-vs-cuBLAS accumulation order — FAR below the
integer nibble-decode margin; W_v/W_q/W_o are exactly 0.)

## The lever — sparse gather-scale attention projections

`out[..., r] += val · x[..., c]` over the projection's COO nonzeros (each output
dim reads its ~1 nonzero input dim) instead of a dense `[N,D]@[D,D]` GEMM — the
SAME gather the FFN megakernel uses. Composed with the RAW-wave-fused FFN tail
(`fused_megablock.MegaBlockChain`, the ~0.36 µs dead-FFN block-fusion), bounded-KV
(window 64), pos-sparse, and CUDA-graph.

## Byte-exactness (verified BEFORE timing)

The lean runtime's per-step decoded AX trace == the DENSE-projection K-batch trace
(captured before the swap) == the sequential-bounded / free-draft reference,
**L-inf = 0** on the full 17-program op battery
(IMM/ADD/SUB/MUL/DIV/MOD/AND/SHL/EQ/LT/LI/LEA/BZ/BNZ/JMP/JSR-LEV/SI-LI) + a deep
nested loop, at **K = 1 / 128 / 256 / 512**. **ALL BYTE-EXACT.**

## MEASURED per-VM-step (real GPU, bounded-KV + fused FFN + graph)

| K | kv_rows | DENSE us/step | LEAN us/step | **LEAN+dCAM us/step** | speedup (dCAM) |
|--:|--:|--:|--:|--:|--:|
| 1   | 64  | 2581.7 | 2827.1 | 2311.8 | 1.1× |
| 128 | 133 | 56.9   | 26.8   | 21.0   | 2.7× |
| 256 | 261 | 51.1   | 19.5   | 16.4   | 3.1× |
| **512** | 517 | 52.6 | 19.6 | **14.6** | **3.6×** |

**Best composed per-VM-step = 14.6 µs/step (K=512, lean + direct-CAM)** vs the dense
55 µs → **3.8× faster** than the 55 µs headline. (FLOP-per-token < nnz held: every
projection and FFN weight is gathered once, no dense block reintroduced.)

The direct-CAM O(1) win on block 11 alone, isolated: 7.19 µs (O(S) softmax over 516
store rows) → **1.92 µs (O(1) gather, flat in S) at K=512, 3.75×**.

## Emulated-forward WALL + forwards/sec (per-step × step-count, 5 steps/MAC)

| emulated model | nnz | steps | best WALL (K=512) | forwards/s |
|---|--:|--:|--:|--:|
| build_compact BASELINE | 168,835 | 844,175 | 12.29 s | 0.08 |
| **min-flop IMPROVED** | 2,559 | 12,795 | **0.186 s** | **5.4** |

**HEADLINE: the min-flop self-forward runs in 0.186 s = 5.4 forwards/sec** (K=512,
lean + direct-CAM), up from 0.71 s / 1.4 forwards/sec.

## Do we hit 10s of forwards/sec?

**NO — we reach 5.4 forwards/sec** (3.8× the 1.4/sec starting point). The two lean
attention levers (sparse gather-scale projections + O(1) direct-CAM) removed the
dense-GEMM and O(S)-softmax attention walls, but the remaining floor is:

1. **Block 0's bounded-window local attention** (~10 µs/step): after the projection
   fix it is the `torch.unique` (0.18 ms) + the `full_inv` gather + the two
   `[B,Q,W,nh,HD]` einsums + softmax1 — a chain of ~10 tiny kernels, launch/BW-bound
   (the FLOP floor is ~10,000× below the realized time). A flash-SDPA reformulation
   is byte-exact but NOT faster here (the gather + `[N,1,HD]` tiny-seq SDPA dominate).
2. **Per-block launch overhead**: ~1.0-1.2 µs × 12 passthrough blocks = ~14 µs is
   pure kernel-launch, flat until it amortizes at K≥256.

To reach 10/sec (≤7.8 µs/step) needs ~1.9× more, which requires a **whole-step CUDA
graph** collapsing the ~40 per-step launches into one replay. That is blocked today
by the data-dependent ops in block 0's attention (`torch.unique` / `torch.nonzero` /
`.item()` syncs — `cudaErrorStreamCaptureInvalidated` on capture); a **fixed-shape
Triton flash local-attention kernel** (no `unique`/`nonzero`) for block 0 would make
the whole step graph-capturable. That is an attention-side kernel build; the FFN is
already lean, and the O(S) global CAM is already O(1) via direct-CAM.

## Binding factor (honest)

- The dense 55 µs was **attention-bound** (dense projections), NOT the FFN chain
  the task premise assumed. FFN block-fusion (the ~0.36 µs dead-FFN lever) is real
  but the FFN was already only ~1.5 µs of the step, so it could never move the 55 µs.
- After the two lean levers the per-step is **block-0-local-attention +
  launch-overhead bound** at ~14.6 µs/step (thousands× the FLOP floor — launch/BW,
  not compute). The model-swap (66× fewer VM steps) still delivers the 66×
  step-count win on top of the 3.8× per-step win.

## Repro

```
CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
  python -m c4_min._agent_lean_runtime --verify --bench --dense-baseline \
    --direct-cam --profile --code-size 64 --Ks 1,128,256,512 --device cuda:0 --n 30
```

Companion: `python -m c4_min._agent_blockfuse_minflop --Ks 128,512,2048` (the
RAW-wave FFN block-fusion, ~0.36 µs dead-FFN chain, byte-exact) and
`python -m c4_min._agent_selfemu_minflop_doomrt --Ks 1,32,128` (the 55 µs dense
baseline this corrects).
