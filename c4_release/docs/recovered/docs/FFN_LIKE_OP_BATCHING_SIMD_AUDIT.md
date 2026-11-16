# FFN like-op batching + SIMD audit — does it flip the CPU neural-VM to compute-bound?

**Bottom line: NO.** Like-op batching + AVX2 SIMD does **not** flip the all-C CPU
neural-VM FFN from memory-bandwidth-bound to compute-bound. Batching the same-op
weight tile amortizes the *weight* traffic, but the FFN's cost floor is the
**indirect activation scatter** (`out[N,B]` gather/RMW over the COO nnz), which
does **not** amortize with B and stays bandwidth-bound. The strongest fair form
(whole-FFN-block batched, transpose amortized over up+gate+silu+down) peaks at a
**~1.7× full speedup at B=16-64** and then *degrades below 1×* for large B as the
`[D,B]`/`[hid,B]` scratch thrashes out of L2/L3. Arithmetic intensity rises only
0.083 → 0.167 FLOP/byte (compute-bound needs > ~1.8). Multicore barely scales
(1.44× at 4 threads, then degrades). **Byte-exact throughout (L∞ = 0).**

Machine: AMD Ryzen Threadripper PRO 5975WX (32c/64t, AVX2 / **no** AVX-512,
16 MB L2, 128 MB L3). Blob reused from `/tmp/allc_work/` (D=1794, 264 blocks,
FFN hid ≤ 4320); **no 45 GB rebuild**. Peak RSS = **374 MB**. `PYTHONHASHSEED=0`.

Bench source + raw runs: `c4_min/selfhost/ffn_batch_bench/`
(`rt_ffn_batch_bench.c`, `run_wholeblock.txt`, `ffn_bench_run2.txt`,
`prior_run_output.txt`). Run with `./rt_bench --ffn-bench`.

---

## THE decisive curve — ns/nnz vs B (hot block b=45, D=1794, hid=4320)

### Per-matmul (up-proj only, nnz=4320)

| B | serial ns/nnz | batched-KERNEL ns/nnz | batched+transpose (full) ns/nnz | SIMD-x | full speedup |
|---|---|---|---|---|---|
| 1 | 0.69 | 2.00 | 2.91 | 0.63× | 0.24× |
| 8 | 0.64 | 0.31 | 0.73 | 2.35× | 0.88× |
| 16 | 0.72 | 0.19 | 0.70 | 3.29× | 1.02× |
| 32 | 0.66 | 0.17 | 0.77 | 3.71× | 0.86× |
| 64 | 0.80 | 0.16 | 0.70 | 4.07× | 1.14× |
| 128 | 0.68 | 0.15 | 1.56 | 4.20× | 0.44× |
| 256 | 0.66 | 0.14 | 2.43 | 4.47× | 0.27× |
| 1024 | 0.79 | **0.16 (floor)** | 3.35 | 3.94× | 0.24× |

The **batched-KERNEL** column (transpose excluded) amortizes weight traffic and
hits a **floor at ~0.15 ns/nnz** by B≈16 — it stops dropping. That floor is the
`out[N,B]` scatter/RMW traffic, which is *per-row* and does **not** amortize with
B. The **full** column (the honest cost, including the transpose in/out the real
pipeline must pay) is **worse than serial** at every B — the per-matmul transpose
(paid 3× per block: up, gate, down) dominates.

### Whole-FFN-block batched (the FAIR test — transpose amortized over up+gate+silu+down, nnz=16560)

Transpose ONCE at block entry (`[B,D]→[D,B]`), run up + gate + silu·gate + down
all in column-major `[.,B]`, transpose ONCE at exit. This is the strongest form
of like-op batching (an entire same-op block as one `[B,…]` kernel — the GPU
whole-frame approach on CPU):

| B | serial ns/nnz | wholeblk-batched ns/nnz | **full speedup** | L∞ |
|---|---|---|---|---|
| 1 | 2.10 | 2.83 | 0.74× | 0 |
| 8 | 1.97 | 1.42 | 1.38× | 0 |
| 16 | 2.09 | 1.24 | **1.68×** | 0 |
| 32 | 2.04 | 1.20 | **1.70×** | 0 |
| 64 | 2.29 | 1.36 | 1.68× | 0 |
| 128 | 2.25 | 1.53 | 1.47× | 0 |
| 256 | 2.23 | 1.78 | 1.25× | 0 |
| 1024 | 2.25 | 2.47 | 0.91× | 0 |

**Peak ~1.7× at B=16-64, then degrades below 1× at B=1024.** The turnover is a
cache-footprint wall: at B=1024 the `[D,B]` (7.4 MB) + `[hid,B]` (17.7 MB) scratch
blows out of the 16 MB L2, so the transposed activation is re-streamed from L3/DRAM.
Batching does not make it compute-bound; it just shifts *where* the bandwidth is spent.

## Arithmetic intensity — does it cross into compute-bound? NO

- serial (B=1, weight re-streamed per row): AI ≈ **0.083** FLOP/byte
- batched (B=1024, weight amortized /1024): AI ≈ **0.167** FLOP/byte

Compute-bound on this core needs AI > **~1.8** (≈72 GFLOP/s peak / ~40 GB/s STREAM).
Batching doubles AI at best (weight → 0, but the 12 B/nnz activation gather+RMW
floor remains) — an order of magnitude short of the crossover. **Still bandwidth-bound.**

## Real SIMD speedup ON the batched form

AVX2 is genuine (assembly: 1037 `ymm` refs, 1298 vector FMA/mul/add in the batched
kernels). The batched `[N,B]`-contiguous scatter vectorizes at **4-5×** over the
volatile-barred scalar (vs ~1.1× for serial per-row scatter, which can't vectorize —
the per-row inner loop is an indirect `orow[col[j]]` scatter). So SIMD **does** apply
to the batched form — but on a floor that's already bandwidth-limited, so the 4-5×
kernel win does not survive the transpose tax (full speedup ≤ 1.7×).

## Multicore scaling on the batched form (B=1024, output-cols partitioned)

| threads | ns/row | vs 1-thread |
|---|---|---|
| 1 | 924 | 1.00× |
| 2 | 962 | 0.96× |
| 4 | 640 | 1.44× |
| 8 | 652 | 1.42× |
| 16 | 712 | 1.30× |
| 32 | 1272 | 0.73× |

Scaling **saturates at ~1.4× by 4 threads and then degrades** — the signature of a
shared-memory-bandwidth wall, not a compute-bound kernel (a compute-bound kernel
would scale ~linearly to the core count). Confirms bandwidth-bound.

## Effective steps/s (best vs serial)

Per-step FFN (all 264 blocks, T=31 tail rows/step = 5,196,003 nnz/step):

- serial: 0.96 ns/nnz → FFN **5.0 ms/step**
- batched: 0.51 ns/nnz → FFN **2.6 ms/step** (~**1.9×** on the isolated up-proj proxy)

At the realistic whole-block rate the win is **~1.7×** in the B=16-64 sweet spot.
The per-step FFN is a minority of wall time anyway — the all-C runner is
**attention-dominated** (attn ≈ 9 ms/step vs FFN ≈ 5 ms/step at steady state;
attention grows O(tail·S)), so a 1.7× FFN win moves the step ~1.15-1.25× overall.
Effective serial baseline is ~15-20 steps/s; the FFN lever alone lifts it to
**~18-24 steps/s**, not the multi-× the hypothesis targeted.

## Batch-availability per program class — WHERE does the batch dim even come from?

The VM is **autoregressive**: step N+1's residual depends on step N's output, so you
**cannot batch consecutive steps of one program** (they're sequentially dependent).
The batch dimension `B` must come from *independent* same-op rows:

- **Within one step: B ≈ 31 already.** The production FFN already processes the
  frame's T ≈ 31 tail rows per step in one call (`ffn_rows(b, xout, 0, T, …)`) — they
  ARE independent same-op rows. So the interesting batch is *already present at B≈31*,
  exactly the sweet spot where whole-block batching gives ~1.7× — but the production
  path runs them as the serial per-row COO scatter, leaving that ~1.7× on the table.
  **This is the one actionable win: run the existing T≈31 per-step FFN in the
  transposed `[K,B]` block form.** It is byte-exact (L∞=0, verified end-to-end on
  echo/cat below) and worth ~1.7× on the FFN slice.
- **echo / yes / cat: essentially no *cross-step* batch.** 13 / 5 / 19 VM steps total,
  autoregressive → the only batch is the in-frame B≈31. No monolithic same-op window.
- **render / self-emulation: large in-STEP batch.** A 3D frame's fill/BSP/wall/plane
  work and self-emu's ~262k persistent-heap KV rows are millions of *independent*
  same-op rows within one step — there B can be large. But large B is exactly where
  the whole-block curve turns *over* (>128 blows L2), so the practical batch is
  **tiled to B≈16-64** for the ~1.7× peak, not run at B=millions.

## Byte-exactness

L∞ = **0** at every B in both the per-matmul and whole-block kernels (batching is a
pure permutation across independent rows; the `[N,B]`-contiguous scatter accumulates
each output cell in the same ascending-j order as the serial per-row loop). End-to-end
on the real VM (`ALLC_FFN_BATCHED=1` vs default): `[hi]`, `[hello there world]`,
`[0123456789abcdef]` all **serial == batched BYTE-IDENTICAL**. Multicore (output-col
partition) also L∞ = 0.

## Safety / provenance

- CPU-only. Reused the `/tmp/allc_work/` blob (3.5 MB, model ~370 MB resident). **No
  45 GB rebuild.** Peak RSS **374 MB**.
- **Golden untouched**: only a `ffn_bench()` section + result files were added; no
  weight-authoring code, no `_agent_allc_gen.py`, no compiler files, no blob edit
  (blob mtime unchanged). Self-emu fingerprint unaffected.
- Committed incrementally (local; not pushed) to survive rate limits.

## Verdict

Like-op batching + SIMD gives a **real but modest ~1.7× peak** on the FFN slice in
the B=16-64 sweet spot, and **byte-exactly** — it does **not** flip the CPU FFN to
compute-bound. AI stays ~0.17 FLOP/byte (need ~1.8), multicore saturates at ~1.4×,
and large B *loses* the win to L2/L3 thrash. **CPU memory bandwidth still binds**,
even batched. The batch dim that matters (B≈31, the per-step frame tail) is *already
present*; converting the existing per-step FFN to the transposed `[K,B]` block form is
the one worth-taking ~1.7× — but it does not, on its own, deliver a GPU-style multi-×.
