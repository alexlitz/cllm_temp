# FFN like-op batching + SIMD bench

Tests whether LIKE-OP BATCHING + SIMD flips the all-C CPU neural-VM FFN from
memory-bandwidth-bound (single-step indirect COO scatter, ~9 cyc/nnz) to
compute-bound, giving GPU-style amortization on CPU.

- `rt_ffn_batch_bench.c` — the all-C VM runtime (onnx_runtime_nibble_allc.c) with
  an added `ffn_bench()` (run via `--ffn-bench`). Reuses the `/tmp/allc_work/`
  nibble blob (D=1794, 264 blocks); does NOT rebuild the 45 GB model.
- `prior_run_output.txt` — first (rate-limited) run's numbers.

Build:
    gcc -O3 -march=native -mavx2 -fopenmp -DUSE_PTHREADS -pthread -static -I<allc_gen.h dir> \
        -DMODEL_BLOB_PATH=/tmp/allc_work/blockstack.nblbin \
        -o rt_bench rt_ffn_batch_bench.c -lm
    ./rt_bench --ffn-bench
