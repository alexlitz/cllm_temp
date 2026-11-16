# The genuine sparse min-flop tensor forward on CPU — how well does it work?

**Question.** The min-flop clever-VM runtime tensor forward
(`examples/clever_minflop_fp32_runtime.py`, `Fp32LimbFullISAVM`) is
**dense-in-ops**: its `_candidates()` computes ALL 40 op-candidates' next-state
halves every step — including the 32-iteration DIV/MOD long-division loop and the
MUL limb schoolbook — then one-hot-selects the single live op. 39 of 40 branches +
the DIV loop + the MUL cell are computed and thrown away every step. This measures
the **genuine SPARSE** tensor forward: the same half-limb tensor math, but
op-gathered (run only the live opcode's candidate), sparse-gathered (only the CAM
reads that op consumes; the DIV loop skipped off-div), activation-sparse (the
one-hot commit replaced by a direct gather of the single live candidate). Still
genuine tensor / array ops on the half tensors — **NOT** the scalar `a+b` Python-int
shortcut, and **NOT** dense.

Files:
- `examples/clever_minflop_sparse_cpu.py` — `Fp32LimbSparseVM` (op-gathered
  single-sim) + `Fp32LimbBatchedSparseVM` (heterogeneous-batch, stable-group by
  opcode, run each present op's candidate on its row-subset only).
- `examples/clever_minflop_sparse_fused.py` — `Fp32LimbFusedNumpyVM` (the fused
  form: op-gathered candidate math + a **fused** CAM read = one vectorized numpy
  gather over the stacked write-log, replacing the per-log-entry `torch.where`/`.all()`
  loop; vectorized limb-MUL + 32-iter long-division). Genuine array math, single
  dispatch per op.
- `examples/clever_minflop_sparse_cpu_bench.py` — the measurement harness (active-nnz
  probe, byte-exact gate for all four forms, single-sim + batched sweeps, cProfile
  binder, CLI-tool projection, contrast table).

Golden `174ece66` untouched (all new files, off every model build path). CPU only.

## Byte-exact gate (non-negotiable) — PASS

All four forms are **byte-exact L∞=0** vs the fp64 whole-value machine AND the
semantic reference oracle, on BOTH the 31-op fullisa program (50 steps, 8-bit) and
the 506-step 39-op syscall program (32-bit: `MALC→MSET→MCMP→PRTF→OPEN/READ/CLOS→
neural-READ→FREE`, stdout `sum=42 ok=yes`), register + memory + stdout + tool-calls:

| form | syscall reg/mem L∞ | stdout | 31-op reg L∞ |
|---|---|---|---|
| DENSE (baseline) | 0 / 0 | exact | 0 |
| SPARSE op-gathered | 0 / 0 | exact | 0 |
| SPARSE fused (numpy) | 0 / 0 | exact | 0 |
| SPARSE batched | 0 / 0 | exact | 0 |

The batched grouped/scatter path is additionally gated per-lane on a
30-distinct-op heterogeneous one-step batch (register + memory writes) — L∞=0.

## Active-nnz — it is genuinely sparse, not secretly dense

Over the 501 neural steps of the 506-step syscall program (op-gathered VM counters):

| work item | sparse | dense (all-40 path) | sparse fraction |
|---|---|---|---|
| candidate branches | 501 | 20,040 | **2.50%** (40× fewer) |
| CAM reads | 178 | 2,004 | 8.88% |
| 32-iter DIV loops | **0** | 501 | — (the dominant dead cost) |
| MUL schoolbooks | **0** | 501 | — |

The dense path pays a 32-iteration long division AND a limb-MUL schoolbook every
single step even though this program contains no DIV/MOD/MUL; the sparse path fires
neither. Candidate-branch nnz = 2.50% (one live op of 40) — the ~2.63%-nnz gather.

## Measured table (CPU, single-thread, fresh VM per iter, best-of)

| form | per-op | vs dense | note |
|---|---|---|---|
| DENSE eager (all 40 cands + DIV loop) | **25,025 µs/op** | 1× | CPU B=1 (the ~25 ms/op baseline) |
| SPARSE op-gathered eager | **971 µs/op** | **25.8×** | CPU B=1 |
| SPARSE fused (numpy CAM+cands, 1 dispatch) | **326 µs/op** | **76.7×** | CPU B=1 |
| SPARSE batched B=64 | 16.74 µs/op | 1,495× | CPU |
| SPARSE batched B=256 | 4.43 µs/op | 5,646× | CPU |
| SPARSE batched B=1024 | 1.39 µs/op | 17,962× | CPU |
| SPARSE batched B=4096 | **0.526 µs/op** | **47,600×** | CPU |
| — scalar shortcut (NON-neural, ref) | 0.68 µs/op | — | CPU, bypasses the tensor forward |
| — WebGPU op-gathered GENUINE forward | 0.00029 µs/op (0.29 ns/step) | — | GPU |

Dense batched for contrast: B=64 → 403 µs/op, B=256 → 111 µs/op (sparse-batched is
~24× faster than dense-batched at the same B — the dead-op skip survives batching).

## The binder (cProfile evidence): single-sim CPU is DISPATCH-bound, not FLOP-bound

cProfile of the op-gathered single-sim step (B=1) over the 506-step program:

```
   ncalls  tottime  cumtime  function
     4300    6.041    8.176   HalfLimbCAMMemory.read           <-- 72% of time
   859320    1.566    1.566   torch.where                      (inside the CAM read loop)
   388720    0.704    0.704   Tensor.all                       (inside the CAM read loop)
    10020    0.055    2.712   _op_candidate (the live op arithmetic)   <-- only ~24%
```

The dominant cost is `HalfLimbCAMMemory.read`: a **Python loop over the growing
write-log** that issues a `torch.where` + `.all()` per logged entry — pure per-op
torch **dispatch over tiny (B,)-shaped tensors**, not FLOPs. Sparsity removed the
dead 39 candidates + the DIV loop (the 25.8× op-gather win), but the remaining floor
at B=1 is torch's per-elementwise-op host dispatch, dominated by the CAM read's
data-dependent Python loop. Confirmed by a micro-test: the ADD candidate arithmetic
chain is 38 µs/call at B=1 (all dispatch) but 0.145 µs/lane at B=256 and 0.0027
µs/lane at B=65536 — the fixed ~38 µs dispatch amortizes over the batch.

Two levers attack the binder:
1. **Fuse the CAM read** (the numpy fused form): one vectorized numpy gather over
   the stacked log removes the per-entry torch dispatch loop → 971 → 326 µs/op
   (3.0×) at B=1. (`torch.compile`'s C++/inductor backend does not build in this
   sandbox — `CppCompileError` — and the non-fusing backends only add trace
   overhead, so the numpy-fused route is the real fused kernel here. In a working
   inductor environment `torch.compile` would fuse the same candidate chain.)
2. **Batch** (the answer to "does CPU batching amortize dispatch like GPU?"): YES —
   the per-op dispatch amortizes across the batch exactly like GPU. B=1 → 1,043,
   B=64 → 16.7, B=256 → 4.43, B=1024 → 1.39, B=4096 → **0.526 µs/op**, a clean
   ~linear amortization curve.

## Where CPU-sparse lands

- **Single-sim CPU is dispatch-bound**: the sparse tensor forward is 326 µs/op fused
  / 971 µs/op op-gathered at B=1 — ~480–1,400× the 0.68 µs scalar shortcut and
  ~1.1M–3.3M× the 0.29 ns WebGPU genuine forward. Sparsity cuts FLOPs (and the
  op-gather gives a real 25.8× over dense), but at B=1 the per-op torch/host dispatch
  is the wall, not arithmetic.
- **Batched CPU crosses the scalar shortcut**: at B=4096 the genuine sparse tensor
  forward hits **0.526 µs/op**, which is *below* the 0.68 µs/op scalar (non-neural)
  shortcut — while doing the real tensor forward. So the honest answer is: CPU-sparse
  is a batched substrate. Batching, not single-sim, is where it works well.

## Implications for the CLI tools + Doom

CLI tools on the genuine sparse forward (per-byte = a small fixed op burst):

| tool | single-sim (fused, B=1) | batched (B=4096) |
|---|---|---|
| `yes` (~6 ops/byte) | 165 B/s (5.8 ms/byte) | ~317,000 B/s (3.2 µs/byte) |
| `echo` (~8 ops/byte) | 124 B/s (7.8 ms/byte) | ~238,000 B/s (4.2 µs/byte) |
| `printf` (~30 ops/byte) | 34 B/s (29 ms/byte) | ~63,000 B/s (16 µs/byte) |

Single-sim: an interactive `echo`/`yes` on the genuine sparse tensor forward is
usable-but-slow (~100–170 B/s — seconds for a screenful), because it is one lane
paying full per-op dispatch. Batched (many independent invocations / a wide fanout),
it clears hundreds of thousands of bytes/s. **Single-sim Doom stays seconds/frame**
on CPU: a real byte-exact folded 3D frame is ~5.31M steps (per the gameplay-realtime
measurement), so at 326 µs/op single-sim that is ~1,700 s/frame; even at B=4096 /
0.526 µs it is ~2.8 s/frame — CPU-sparse is a throughput (batch/offline) substrate,
NOT single-sim realtime. Realtime needs the batch/GPU path (the 0.29 ns/step WebGPU
genuine forward), consistent with the standing gameplay-realtime finding.

## Verdict

The genuine sparse (op-gather + sparse-CAM-gather + activation-sparse) min-flop
tensor forward is **byte-exact** and **genuinely sparse** (2.50% candidate nnz, DIV
loop fired 0× off-div). On CPU it gives a real **25.8× op-gather** win over the
25 ms/op dense forward and a **76.7× fused** win at B=1, but single-sim is
**dispatch-bound** (the CAM read's per-entry torch loop, cProfile-confirmed), so it
lands at ~326 µs/op — far from the scalar shortcut and the WebGPU forward. **Batching
amortizes the CPU dispatch exactly like GPU** (0.526 µs/op at B=4096, below the
0.68 µs scalar shortcut). CPU-sparse is a batched/offline substrate; single-sim Doom
remains seconds/frame → batch or GPU for realtime.
