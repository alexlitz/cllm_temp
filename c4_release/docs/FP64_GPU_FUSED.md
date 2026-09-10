# fp64 WHOLE-VALUE on the GPU-fused coreutils — the sub-10ms interactive datapath (task #965)

**Verdict: YES.** The fp64 WHOLE-VALUE datapath is the better GPU datapath for the
coreutils, and it breaks sub-10ms interactive by an **order of magnitude** — the win
the fp32-limb datapath could not reach. Measured on an RTX A5000 (GPU 0), warm
CUDA-graph replay, byte-exact (GPU-fused == CPU fp64-whole == gcc).

| util | steps (verified) | fp32-limb warm wall | **fp64-whole warm wall** | speedup | sub-10ms |
|------|------------------|---------------------|--------------------------|---------|----------|
| echo | 549 (537)        | 13.56 ms (25.3 µs/step) | **0.79–0.88 ms (1.6 µs/step)** | **17.2×** | **YES** |
| wc   | 3311 (3268)      | 12.86 ms (3.93 µs/step) | **0.91–1.02 ms (0.31 µs/step)** | **14.1×** | **YES** |
| echo-n | 212 (210)      | —                   | **0.80 ms (3.8 µs/step)** | —       | **YES** |

(fp32-limb numbers re-measured on the SAME GPU, same warm-graph-replay method, and
reproduce #964's reported 17.3 ms / 24.1 ms single-run and 3.9 µs/step wc.)

---

## 1. Kernels/step — the root cause (MEASURED, torch profiler, same method as #964)

The GPU-fused wall is LAUNCH-bound, not FLOP-bound. One fused `verify_batch` forward,
matched batch K=256, CUDA + CPU dispatch profiler:

| datapath | CUDA kernel launches / forward | CPU aten dispatches / forward |
|----------|-------------------------------|-------------------------------|
| fp32-limb (`Fp32LimbFullISAVM`) | **10,469** (≈ the #964 "~12,000") | 23,585 |
| **fp64-whole (`Fp64WholeFullISAVM`)** | **420** | 1,767 |
| **ratio** | **≈ 25× fewer** | ≈ 13× fewer |

Why fp64-whole has ~25× fewer kernels:
- **DIV/MOD**: §653 LOG-SINK reciprocal (ONE batched softmax1 sink + §555 MAGIC floor
  + 2-round ±1 correction) instead of the fp32-limb's **32-round half-limb long
  division** (32 iterations × several kernels each).
- **MUL**: §593 direct product on 16-bit HALVES (4 half-products, fp64-exact < 2^53)
  instead of the **8-limb radix-256 schoolbook**.
- **BITWISE**: ONE batched `(K,32)` bit-explosion (OR/AND/XOR recombined by 2^i)
  instead of the **bit-serial 32×3 loop**.
- **Values**: ONE fp64 scalar per register/field (~13 whole-value fields committed)
  instead of TWO fp32 half-limbs per field (hi/lo), halving the commit-side kernel
  count on top of the ALU savings.

The A5000's ~11× fp64-FLOP penalty barely bites because the wall is launch latency,
not arithmetic throughput — exactly the #964 hypothesis, confirmed.

## 2. Warm wall vs the fp32-limb #964 numbers — sub-10ms reached

- `verify_wall` as printed by the tool (~200 ms) INCLUDES the one-time CUDA-graph
  CAPTURE (eager warmup + `cudaGraphInstantiate`). The interactive-relevant number is
  the WARM graph replay over the resident schedule, reported as `WARM_wall`.
- **echo: 0.79–0.88 ms, wc: 0.91–1.02 ms, echo-n: 0.80 ms.** All an order of magnitude
  under 10 ms. fp32-limb's warm wall was 12.9–13.6 ms (stuck above 10 ms even fully
  CUDA-graphed — the #964 wall).
- Per-op big-K throughput: wc **0.31 µs/step** (vs fp32-limb 3.9 µs/step, **12.6×**),
  echo **1.6 µs/step** (vs 25.3 µs/step, **15.6×**).

## 3. Byte-exact gate — PASS on every case

For echo / echo-n / wc on `--graph --cross-check` (CPU cross-check on):
- `all_matched=True`, register L-inf = 0, write L-inf = 0.
- GPU-fused stdout == CPU fp64-whole stdout == `gcc -m32 -std=c90`.
- genuine cell: fp64 / on-device / no-fp32-tripwire-hits = True.
- `op64_getchar == 0`, `op65_putchar == 0` (HARD RULE #1).
- **graph == per-batch = True** (the CUDA-graph dispatch is byte-identical to the eager
  per-batch fused forward — a dispatch optimization, not a semantics change).

Soundness is identical to `verify_blocks` / the fp32-limb path: the DRAFT (shared
pure-python `draft_program`, datapath-independent, proven L-inf==0 vs the real CAM by
the CPU driver) only SEEDS the parallel batch; the fp64-whole CELL is AUTHORITATIVE and
every next-state/write is checked against the draft. A mismatch aborts — never ships a
wrong answer. The I/O syscall steps (op 30–33) are accept-points (identical OS effect).

## 4. O(U²) → O(U log U) CAM-insert fix — DONE, byte-exact

`SortedWholeCAMMemory` previously did a `bisect` + `list.insert(pos, …)` per write; the
list-insert shift is O(U), so a U-write run was **O(U²)** (the #963 full-run artifact).

Fix: the authoritative per-lane store is now a **`dict` addr→value** (O(1)
latest-write-wins write, no list shift); the #961 address-SORTED O(log U) `searchsorted`
read is preserved on a **lazily-rebuilt** sorted key index (rebuilt from the dict only
on a read that follows new writes — a dirty flag). A burst of U writes is O(1) each plus
ONE O(U log U) sort at the next read.

- **Byte-identical reads**: 5,000-op random fuzz (writes + reads), old-vs-new CAM = **0
  mismatches**. The fp64-whole 39-op syscall program stays byte-exact (register/memory
  L-inf = 0, stdout exact).
- **Scaling (isolated data-structure cost)**: OLD list-insert is quadratic
  (20k→80k: 73 ms → 1,184 ms, ~4× per doubling); NEW dict+lazy-sort is linear
  (1.2 ms → 5.3 ms, ~2× per doubling). At U=160k the fix is **~480×** faster and the
  gap grows with U — the full-run wall now scales linearly.
- NOTE: the GPU-fused path does NOT use this CAM at all (reads are injected from the
  draft), so the fix is orthogonal to the sub-10ms GPU result; it only affects the CPU
  full-run wall. For the small coreutils (U ~ hundreds) the CPU wall is dominated by the
  per-step torch datapath, not the insert — but the asymptotic artifact is now removed.

## 5. How it is wired

`examples/coreutils_fp64_gpu_fused.py`:
- reuses the SHARED `draft_program` / `compile_util` / gcc oracle (datapath-independent)
  from `coreutils_minflop_gpu_fused.py` + `coreutils_on_minflop_cpu.py` — UNCHANGED.
- `Fp64FusedVerifyCell(Fp64WholeFullISAVM)`: whole-value register tensors (batch==K),
  an `_Fp64InjectedCAM` serving the **7 positional reads/step** in the probed order
  `[SP, AX, BP, BP+4, SP, AX, SP]` → draft-slot map `[0,1,2,3,0,1,0]`, and ONE fused
  `verify_batch` (`_fetch → _step_candidates → one-hot commit`).
- `PrecomputedFp64VerifyGraph`: bulk-packs the whole trace ONCE into resident fp64
  device tensors, captures `verify_batch` into ONE CUDA graph per chunk, replays over
  the schedule, compares ONCE on-device (one host sync for `all_matched`).

### CUDA-graph capture fix (the "finicky" capture the task warned about)
Three eager allocations / H2D copies in the shared datapath broke capture with
`cudaErrorStreamCaptureUnsupported`. Fixed by device-resident PRECOMPUTED constants
(allocated at cell init, OUTSIDE capture), replicated byte-identically in the cell:
1. `torch.tensor(2.0, device=…)` in `_shift_candidates` → `self._two`.
2. `_POW16.to(b.device)` (H2D) in the log-sink reciprocal → `self._pow16`.
3. `torch.arange(device=…)` in the bit-explosion bitwise → `self._shifts`.
Capture now succeeds; `graph == per-batch` byte-identically.

## 6. Constraints honored

- Golden `174ece66` / `e50521f3` / `1c04c3fd` untouched — only `examples/` changed
  (+ this doc). `tools/_isa_golden_hash.py` reports `1c04c3fd…`, build path unchanged
  (examples are off every model build path).
- NEVER dense — the fp64-whole datapath is the genuine gather/whole-value cell; the
  fp64 genuine-cell probe (fp64 / on-device) passes, no-fp32 tripwire = 0.
- ≤ 2 model-loading procs; the min-flop cell is tiny (~1 GB). Caches → /media/data.
  `PYTHONHASHSEED=0`.

## Run

```
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_fp64gpu_cache CUDA_VISIBLE_DEVICES=0 \
  python examples/coreutils_fp64_gpu_fused.py --device cuda:0 --K 4096 --graph --cross-check
```
