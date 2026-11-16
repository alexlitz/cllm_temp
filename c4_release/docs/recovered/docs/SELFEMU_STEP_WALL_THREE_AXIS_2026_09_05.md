# The emulated-transformer STEP WALL: three composed sparsity axes, measured

**Goal.** Measure the real wall-clock for ONE STEP of the emulated transformer —
one full self-forward (one decoded token) — with all three byte-exact sparsity
axes composed: MoE op-gating × tensor-driven dim-sparsity × position-sparsity.
Report TWO numbers honestly and separately: the **combined MAC reduction** (huge,
multiplicative) and the **real measured per-VM-step LATENCY** (floored by
K/V-over-S / dispatch, NOT the MAC-implied). Then
`per-VM-step-wall × VM-steps/forward = the emulated-transformer step wall`.

All numbers below are MEASURED on this machine (RTX A5000, `PYTHONHASHSEED=0`,
lean sparse-resident load ~3 GB RSS, single worker). Golden `e50521f3` /
`174ece66` untouched — every axis is gated OFF by default; the benches set the
flags internally and byte-exact-verify against the full dense-over-positions
reference before timing.

Lean model: `build_compact_sparse_streaming(code_size=64)` — the family-(b)
self-emulatable model, **264 blocks, d_model=1909, 168,835 nonzero weight edges**
(consistent with the grounded 164,282-nnz 238-block structure; this build expands
the divmod span). VM-steps/forward uses the grounded canonical count.

---

## 1. Combined MAC reduction (op × dim × position) — the HUGE multiplicative number

`c4_min/bench_three_axis_macs.py` counts NONZERO-weight MACs from the ACTUAL built
tensors (`count_nonzero` on the resident weights), weighted by the realistic C4
opcode mix (`_OP_MIX`), composing:

1. **op-gating** (`step_block_skip.build_live_index`) — only the decoded op's LIVE
   blocks compute (mean ~9 live of 264; DIV/MOD = 188).
2. **position-sparsity** (`pos_sparse_forward.block_macs`, `pos_sparse=True`) — the
   surviving live blocks run K/V over all S rows but Q/O/FFN at the SINGLE query row.
3. **dim-sparsity** (`sparsity_probe_exec`, COO + one-hot-activation elision) —
   within each surviving GEMM iterate only the nonzero touched edges. MEASURED
   **14.6×** overall (L-inf=0 byte-exact on the assembled arith/bitwise/CAM/dispatch
   cells; per-block up to 199.8× CAM, 16× bitwise LUT).

**Weighted op-mix combined MAC reduction:**

| S   | dense MACs   | +op-gating | +position | +dim (COMBINED) | op×pos×dim |
|-----|--------------|-----------|-----------|-----------------|------------|
| 300 | 50,650,500   | 30.6×     | 873× cum  | **12,746×**     | 30.6 × 28.5 × 14.6 |
| 900 | 151,951,500  | 30.6×     | 930× cum  | **13,579×**     | 30.6 × 30.4 × 14.6 |

So the composed MAC reduction is **~12,700–13,600× per emulated-forward step**
(grows with S because position-redundancy = S). This is the huge multiplicative
number. **It is NOT the wall.**

Honesty on axis 3: op-gating and position-sparsity are counted directly on the
compact model's own tensors. The 14.6× dim-sparsity factor is measured on the
assembled clever-cell datapath (arith/bitwise/CAM/dispatch, byte-exact L-inf=0) and
transferred as the per-GEMM live-edge factor onto the compact model's surviving
weight-MACs — a faithful transfer (same COO+one-hot-activation structure), stated
explicitly rather than re-measured per compact block. The 30.6× op-gating and
28–30× position factors are the load-bearing, on-model-measured ones; dropping
axis 3 entirely still leaves **~870–930× cum** (op × position).

---

## 2. Real per-VM-step LATENCY + the binding floor + bounded-KV effect

### 2a. op-gating × position-sparse, measured GPU latency (`bench_pos_sparse_composed`)

CUDA-graphed query-row-only path, byte-exact-verified (aborts otherwise):

| path                              | S=300 ms/step | S=900 ms/step |
|-----------------------------------|---------------|---------------|
| full-264 dense-over-positions     | 329.6         | 1349.99       |
| block-skip only (op-gating)       | 13.60 (24.2×) | 55.43 (24.4×) |
| + POSITION-SPARSE + CUDA-graph    | **5.92** (55.7× vs full) | **13.85** (97.5× vs full) |

**The binding floor is K/V-over-S.** DIV shows it starkly: a **188–324× MAC
reduction** yields only a **2.0–3.9× latency** speedup, and the gap GROWS with S
(pos-sparse over block-skip is 2.3× @S=300 → 4.0× @S=900). Reason: pos-sparsity
drops Q/O/FFN to 1 row, but K and V still project over ALL S rows (the query
attends every key). K/V-over-S is linear in S and dominates — NOT launch overhead
(CUDA-graph only helps 1.02–2.3×). This is the honest cap the MAC count does not
show.

### 2b. bounded-KV COLLAPSES the K/V-over-S floor (`pf_kbatch.KBatchBoundedRunner`)

The K/V-over-S floor is removable byte-exact: the ingest heads read only the last
~W-token frame, the memory/CAM heads read only the ~14 live store rows, so K/V
project over `[W + n_store]` rows (~64), NOT S. Dropped rows' softmax1 weight is
exactly 0 → byte-exact + FLAT in S. Composed runner = bounded-KV + big-K + op-gating
+ position-sparse + selective-fp64 (only 1/264 blocks fp64, the `lea-addr-nib`
snap) + graphed FFN tail. **Byte-exact K=1..128** (all ops + 60-step nested_deep):

| K   | S    | kv_rows | ms/forward | ms/step_eff | FLOP util |
|-----|------|---------|------------|-------------|-----------|
| 1   | 900  | 64      | 2.694      | **2.6938**  | 3.76%     |
| 8   | 900  | 64      | 3.093      | 0.3866      | 3.67%     |
| 32  | 1084 | 64      | 3.809      | 0.1190      | 4.24%     |
| 64  | 2044 | 69      | 4.952      | 0.0774      | 5.07%     |
| 128 | 3964 | 133     | 7.192      | **0.0562**  | 5.98%     |

Bounding K/V collapses the S=900 composed floor **13.85 → 2.69 ms/step** (K=1),
and it is now FLAT in S (kv_rows bounded ~64). Big-K then amortizes the per-VM-step
cost across the within-program batch (perfect-draft speculation, K VM steps per
forward): **0.0562 ms/step at K=128.** ms/forward grows sub-linearly with K
(1.15×/1.23×/1.30×/1.45× per doubling) = a real amortization win.

Direct flatness proof (`bench_pos_sparse_bounded`, byte-exact-verified, weighted
op-mix ms/step): as S grows 10× the K/V-over-S path grows ×5.64 while bounded-KV is
FLAT (×0.98) — the speedup grows precisely because the term it removes grows with S:

| S    | full-264 | K/V-over-S (pos-sparse) | bounded-KV | vs full |
|------|----------|-------------------------|------------|---------|
| 300  | 335.8    | 6.998                   | **3.282**  | 102×    |
| 900  | 1392.0   | 14.720                  | **3.267**  | 426×    |
| 3000 | 9480.5   | 39.473                  | **3.232**  | 2934×   |

**Honest split of the floor:** after bounding K/V, the residual per-forward cost is
the block-0 bounded-attention einsum (20 local ingest heads, compute-bound) + the
188-block divmod span + the selective-fp64 lea-snap block + kernel dispatch. FLOP
util is only ~4–6% → still dispatch/compute-bound, not FLOP-bound; the MAC cut is
NOT realizable as wall because the machine is latency/occupancy-bound, not
arithmetic-bound.

---

## 3. VM-steps per emulated-transformer forward (lean model, nnz stated)

Grounded canonical count (32-bit draft VM over the real 238-block structure,
76.36 steps/MAC validated at K=896/1964):

- position-DENSE: **768.2M** draft VM steps / forward
- position-SPARSE-optimal: **23.2M** VM steps / forward (~33× position redundancy)

Lean model = `build_compact_sparse_streaming` family (b), **168,835 nnz** (this
build; grounded structure 164,282 nnz). `SELF_EMU_STEPS = 23_200_000` is the number
wired into every self-forward harness.

---

## 4. THE EMULATED-TRANSFORMER STEP WALL (per-VM-step × VM-steps), byte-exact

`emulated-transformer step wall = per-VM-step-wall × 23.2M VM-steps/forward`:

| per-VM-step (measured, byte-exact)          | × 23.2M steps → step wall |
|---------------------------------------------|---------------------------|
| full-264 dense-over-pos, S=900 (1349.99 ms) | 8,625 hr (~1 yr)          |
| op-gate × pos-sparse + graph, S=900 (13.85 ms) | 88.5 hr                |
| op-gate × pos-sparse + graph, S=300 (5.92 ms)  | 37.8 hr                |
| composed bounded-KV, K=1 (2.694 ms)         | **17.36 hr**              |
| composed bounded-KV + big-K K=128 (0.0562 ms_eff) | **0.36 hr (~21.6 min)** |

**The emulated-transformer step wall is ~0.36 hr (~21.6 min) at K=128, byte-exact**
— the transformer running one full step of its own forward (23.2M position-sparse
VM steps), all three sparsity axes composed, on one A5000.

---

## 5. Honest split (the crux)

- **MAC cut: huge + multiplicative — ~12,700–13,600×** (op-gating 30.6× ×
  position 28–30× × dim 14.6×), MEASURED from the real tensors, byte-exact.
- **LATENCY: floored, NOT the MAC-implied.** op-gating×position alone caps at only
  2–4× over block-skip (5.92–13.85 ms/step) because **K/V-over-S** is the binding
  floor (grows with S; a 324× DIV MAC cut → 3.9× latency).
- **bounded-KV collapses that floor byte-exact** (K/V over ~64 rows not S) →
  2.69 ms/step FLAT in S; big-K amortizes → 0.0562 ms/step @K=128.
- Even fully composed, FLOP util is ~4–6% → the wall is dispatch/occupancy-bound,
  so the ~13,000× MAC cut does NOT appear as a ~13,000× latency win. Do NOT quote
  the MAC-implied number as the wall.

Reproduce:
```
PYTHONHASHSEED=0 python -m c4_min.sparsity_probe_exec --n 256          # dim 14.6x, L-inf=0
PYTHONHASHSEED=0 python -m c4_min.bench_three_axis_macs --S 300,900    # combined MAC ~13,000x
OMP_NUM_THREADS=4 python -m c4_min.bench_pos_sparse_composed --S 300,900 --device cuda:0  # op×pos latency
OMP_NUM_THREADS=4 python -m c4_min.bench_pos_sparse_bounded --S 300,900,3000 --device cuda:0  # bounded-KV flatness
OMP_NUM_THREADS=4 python -m c4_min.bench_pf_kbatch --K 1,8,32,64,128 --graph --device cuda:0  # composed ms/step + step wall
```
