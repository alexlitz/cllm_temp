# CUDA-graph / precomputed-schedule verify for the GPU-fused min-flop — task #964

Collapsing the Python host wall of the #962 GPU-fused min-flop spec-verify with the
**precomputed-schedule / CUDA-graph** pattern (the `C4_PRECOMPUTED_SCHEDULE` lever
`c4_min/pf_speculative` + `c4_min/precomputed_schedule` already use for the
generic-runtime-v2, applied here to the clever min-flop's own fused `_neural_step`).

- Driver: `examples/coreutils_minflop_gpu_fused.py` — new `--graph` / `--cross-check`
  flags; new `gpu_fused_verify_graphed`, `PrecomputedVerifyGraph`, `_bulk_pack_schedule`.
- Cell: `examples/clever_minflop_fp32_runtime.py` (`Fp32LimbFullISAVM`) — **UNCHANGED**.
- Branch `minflop-gpu-fused-cudagraph`, worktree `.wt-minflop-cudagraph`, off
  `minflop-gpu-fused-coreutils`.

## The real #962 residual — MEASURED, and it is NOT the H2D pack

The #962 doc hypothesised the warm single-run wall was the Python-side host→device
tensor *packing* of the draft states. **Direct measurement refutes that.** Breaking the
#962 warm single-run (whole-program K, 1 fused forward) into its pieces:

| util | pack_reads | build_cell | pack_pre | **verify_batch fwd** | expect+compare | total |
|------|-----------:|-----------:|---------:|---------------------:|---------------:|------:|
| echo | 0.71 ms    | 0.28 ms    | 0.77 ms  | **65.17 ms**         | 1.17 ms        | 68.1 ms |
| wc   | 3.58 ms    | 0.46 ms    | 4.29 ms  | **63.56 ms**         | 4.56 ms        | 76.5 ms |

The host pack is ~1.8 ms (echo) / ~8.3 ms (wc). The wall is the ONE `verify_batch()`
fused forward at **~65 ms**, and a profiler shows why: `_candidates` builds the 40-op
datapath as a **serial chain of ~12,000 tiny elementwise kernels** per forward (the
DIV/MOD 32-iteration long-division loop, the SHR double-divmod, the radix-256 MUL limb
schoolbook, the 32-bit×3 bit-serial bitwise, the 40 candidate dicts × ~13 half-fields).
The wall is the **per-op CPython + driver launch dispatch** of those thousands of
kernels — it is ~flat in batch size (echo N=549 and wc N=3311 both ~65 ms), the signature
of launch-bound, not compute-bound. This is EXACTLY the per-op-dispatch wall
`C4_PRECOMPUTED_SCHEDULE` collapses for the transformer.

## The collapse — bulk-pack once + one captured CUDA graph

The op SEQUENCE and SHAPES of `_fetch → _candidates → commit` are FIXED for a given
chunk size, so the whole per-step map captures into ONE CUDA graph:

1. **`_bulk_pack_schedule`** — pack ALL verified steps' pre-states + the 4 read-values
   + the expected post-states/writes ONCE into resident device tensors via a numpy
   vectorized hi/lo split + ONE host→device copy per field (not the per-batch
   `torch.tensor(python-list)` marshalling). Byte-identical values to `_pack_pre` /
   `_pack_reads` / `_expect_tensor`.
2. **`PrecomputedVerifyGraph`** — capture `verify_batch` (fetch → candidates → commit)
   into ONE `torch.cuda.CUDAGraph` for a fixed chunk size; bind static input buffers
   (the 4 register pre-state halves + the 4 injected read halves). Replay per chunk =
   ONE slice-copy in + ONE graph launch. O(K/chunk) host ops for the WHOLE batch — not
   ~12,000 per forward.
3. **ONE on-device compare** of all decoded next-states/writes vs the packed expected →
   ONE host sync for `all_matched` (same soundness + byte-exact contract as the
   per-batch path).

The graph capture is stable (the datapath has no data-dependent Python control flow —
the only Python branches are on the fixed mask / op indices), so the full CUDA-graph
path works, not just the partial pinned-staging win.

## Results — warm single-run WALL (the deliverable)

Warm methodology mirrors #962: CUDA pre-warmed; the one-time graph **capture** (~335 ms,
measured once per chunk-size) is a one-time PROCESS cost like CUDA-context init, excluded
from the per-run wall. "single run" = full argv→stdout (draft + bulk-pack + graph
replay(s) + compare), best-of-7, A5000.

| util    | #962 per-batch (warm) | **graphed (warm)** | run-wall speedup | sub-10 ms? |
|---------|----------------------:|-------------------:|-----------------:|:----------:|
| echo    | 76.5 ms               | **17.3 ms**        | 4.4×             | no |
| echo -n | 75.2 ms               | **13.4 ms**        | 5.6×             | no |
| wc      | 104.3 ms              | **24.1 ms**        | 4.3×             | no |

Breakdown of the graphed warm single-run (whole-program K, best-of-7):

| util | draft (py) | bulk-pack (numpy+H2D) | **graph replay** | compare+sync | total |
|------|-----------:|----------------------:|-----------------:|-------------:|------:|
| echo | 1.14 ms    | 1.01 ms               | **15.2 ms**      | 0.12 ms      | 17.5 ms |
| wc   | 6.68 ms    | 5.22 ms               | **13.1 ms**      | 0.18 ms      | 25.1 ms |

### Graphed per-op at big-K (wc, replay-only, warm, best-of-15)

The graph removes the per-launch CPython overhead from the fused kernel, so the
whole-program fused per-op drops from the #962 doc's **21.4 µs/step → 3.9 µs/step**:

| K (steps/forward) | forwards | graphed µs/step | (#962 un-graphed µs/step) |
|------------------:|---------:|----------------:|--------------------------:|
| 128   | 26 | 89.1 | 584.6 |
| 256   | 13 | 47.2 | 371.8 |
| 512   |  7 | 27.1 | 178.8 |
| 1024  |  4 | 14.5 |  85.7 |
| 2048  |  2 |  7.4 |  43.5 |
| 3268 (whole program, 1 forward) | 1 | **3.9** | 21.4 |

## Sub-10 ms not reached — the honest new residual (NOT the host path)

The CUDA graph **completely eliminates the #962 host-dispatch wall** (the ~65 ms of
CPython per-op launches): the whole verify is now ONE bulk H2D + ONE graph replay + ONE
compare. What remains is the min-flop cell's **intrinsic device cost**: the ~12,000 tiny
elementwise kernels the half-limb `_candidates` issues still **execute** on the GPU, and
inside a CUDA graph each still carries ~1.3 µs of GPU-side per-kernel scheduling latency
(A5000), so the single whole-program replay is ~13–15 ms of pure device time (profiler:
Self CUDA ~15 ms/replay, dominated by thousands of 1.3-µs `vectorized_elementwise_kernel`
launches, batch-size-insensitive → launch-latency-bound even as a graph).

**The residual is device kernel-COUNT, not the host path.** Pushing below 10 ms needs
FEWER kernels in the datapath — i.e. fusing the cell's elementwise half-limb ops
(DIV/MOD/MUL/SHR/bitwise) into a handful of custom kernels. That is a rewrite of the
byte-exact cell (out of scope for #962/#964, which keep `Fp32LimbFullISAVM` unchanged and
the golden intact). `torch.compile(mode="reduce-overhead")` on `verify_batch` was tried:
it IS byte-exact (L-inf = 0) but **recompiles on every call** (~29 s/call — the dynamic
dict-building datapath defeats its cache), so it is not a usable lever without the cell
rewrite. The draft (~1–7 ms pure Python) and bulk-pack (~1–5 ms) are the only remaining
host costs and are already small; even zeroing both leaves the ~13 ms device replay.

## Byte-exact gate — the graphed path == the #962 per-batch path == CPU min-flop == gcc

`python examples/coreutils_minflop_gpu_fused.py --device cuda:0 --K 100000 --graph --cross-check`:

- **3/3 PASS.** For echo / echo-n / wc: `all_matched=True`, `register_linf==0`,
  `write_linf==0`, `no_fp64_tripwire_hits==0`, genuine cell (fp32 / on-device), zero
  opcode 64/65.
- **`graph==per-batch=True`** for all three — the CUDA-graph output (stdout, all_matched,
  reg_linf, write_linf) is byte-identical to the #962 per-batch path (the explicit
  cross-check the task asked for: it is a dispatch optimization, not a semantics change).
- **gpu_stdout == gcc** (`hello world\n` / `hi` / `      3      4     20\n`) and
  **gpu == cpu** min-flop stdout, all three.

### Soundness — the min-flop stays authoritative, the draft only seeds

Corrupting a drafted post-state AX by 0x1234 at a mid step makes the cell-vs-draft AX
L-inf = 4660 ≠ 0 → `all_matched=False`, so that output is NEVER shipped. Same contract as
`verify_blocks` / the #962 per-batch path: a bad draft is caught at the verify and causes
an abort/re-run, never a wrong answer. The graph is purely a dispatch collapse.

## Golden / honesty

- **Golden UNCHANGED.** `tools/_isa_golden_hash.py` → `state_dict_sha256 = 1c04c3fd…`,
  one of the three named golden hashes, byte-identical. All changes are in `examples/` +
  this `docs/` file — none touch `neural_vm/` / `unified_compiler/` (the build path the
  golden reads). `174ece66` / `e50521f3` / `1c04c3fd` intact.
- **NEVER dense.** The graph captures the SAME half-limb fp32 gather/CAM datapath the
  #962 cell runs; the spec-verify batches STEPS (not a dense GEMM). RSS bounded (~1 GB
  min-flop cell). The `_Fp64Tripwire` reports 0 hits under the captured body.
- Every µs/step, wall, and speedup measured on the A5000 GPU clock (`time.perf_counter` +
  `torch.cuda.synchronize`); the ~65 ms `verify_batch` residual and the ~12,000-kernel
  profile were measured directly, not assumed.

## Reproduce

```
# the CUDA-graph verify, all three utils, with the byte-identity cross-check vs #962:
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_minflop_gpu_cache \
  python examples/coreutils_minflop_gpu_fused.py --device cuda:0 --K 100000 \
    --graph --cross-check --json out.json
# single util:
python examples/coreutils_minflop_gpu_fused.py --util wc --device cuda:0 --K 100000 --graph
# the #962 per-batch path (default, for the A/B baseline):
python examples/coreutils_minflop_gpu_fused.py --util wc --device cuda:0 --K 100000
```
