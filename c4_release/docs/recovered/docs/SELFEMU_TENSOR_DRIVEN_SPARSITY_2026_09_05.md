# Tensor-driven sparsity probe of the self-emulation forward (2026-09-05)

The prior self-emu measurement (`_agent_selfemu_unrolled_moe.py`,
`selfemu-unrolled-moe-opus48`) reported the per-VM-step wall by **assuming**
per-op nnz — a HARDCODED table `_ARITH_PLACES = {ADD:3, MUL:6, DIV:3, ...}`
times fixed cell footprints (arith 51, bitwise 8, cam 10) plus a fixed 38 floor,
times a fixed ns/lane. That is an extrapolation: it never inspected a single
weight or activation tensor.

`c4_min/sparsity_probe_exec.py` **corrects** this. It DRIVES the byte-exact clever
self-emulation forward (`examples/clever_vm_fullisa.py`,
`examples/clever_realtime_cells.py`) and, PER BLOCK / PER MATMUL at runtime,
inspects the **actual assembled tensors + activations** and applies byte-exact
compute-avoidance only where the real structure permits.

## What it does (per block)

1. **Inspects the actual weight tensor** — nnz, density, which output rows are live
   (any nonzero), which input cols are ever read.
2. **Inspects the actual activation** — which input dims are nonzero (touched)
   entering the block.
3. **Determines the valid byte-exact optimization**:
   - COO-gather (iterate only nonzero weight edges) — valid on sparse W;
   - dead-dim elision (skip output rows all-zero / input cols never read or never
     touched) — an untouched input col contributes exactly 0 to every output;
   - one-hot-activation elision (the dispatch/decode one-hots touch 1 of N dims).
4. **Applies it, computes the block output, and verifies L-inf=0 vs the dense output.**

## Measured results (n=256 activation rows, CPU, ~0.5 GB RSS)

Byte-exact machine re-confirmed: full-ISA program 50 steps, reg L-inf=0, 31/31
opcodes proven byte-exact — the numbers hang off an L-inf=0 forward.

### Per-block measured sparsity + touched-dims (from the actual tensors)

| block                    | shape   | w_nnz | w_dens% | liveOut | readIn | touchIn |
|--------------------------|---------|-------|---------|---------|--------|---------|
| arith.ingest.W_v/o/q/k   | 4x4     | 4     | 25.0%   | 4       | 4      | 1       |
| arith.decode.cand_center | 10x1    | 10    | 100.0%  | 10      | 1      | 1       |
| bitwise.*.W_up           | 256x32  | 512   | 6.25%   | 256     | 32     | 32      |
| bitwise.OR.W_down        | 1x256   | 255   | 99.6%   | 1       | 255    | 154     |
| bitwise.AND.W_down       | 1x256   | 175   | 68.4%   | 1       | 175    | 159     |
| bitwise.XOR.W_down       | 1x256   | 240   | 93.8%   | 1       | 240    | 154     |
| cam.addr_key_match       | 128x128 | 128   | 0.78%   | 128     | 128    | 82      |
| dispatch.commit_mux      | 7x31    | ~207  | ~95%    | 7       | 31     | 27      |

The load-bearing structure is in the **activation**: the bitwise LUT input is a
2-of-32 one-hot (`touchIn` would be 2 per row; the batch union is 32), the arith
ingest routes a 1-touched value axis through an identity, the CAM query is an
8-nibble one-hot, and the commit mux reads a 1-of-31 opcode one-hot.

### Real executed-MAC reduction (dense vs tensor-driven), byte-exact (L-inf=0)

| lever                          | executed MACs | reduction vs dense |
|--------------------------------|---------------|--------------------|
| dense                          | 7,602,240     | 1.0x               |
| COO (nonzero weight edges)     | 601,088       | **12.6x**          |
| COO + activation-touched       | 520,640       | **14.6x**          |

All 13 profiled blocks verify **L-inf = 0** vs their dense output. Best per-block:
`cam.addr_key_match` 128x (COO) / 200x (COO+act); `bitwise.*.W_up` 16x (2-hot
activation touches 2/32 in-dims).

### Delta vs the prior HARDCODED per-op nnz

The prior `op_executed_nnz` = `places * assumed_cell + 38 floor`. Decomposed:

| op  | measured cell nnz | prior depth | prior total | delta (cell − prior total) |
|-----|-------------------|-------------|-------------|----------------------------|
| ADD | 51 (arith)        | x3          | 203         | −152                       |
| MUL | 51 (arith)        | x6          | 368         | −317                       |
| DIV | 51 (arith)        | x3          | 203         | −152                       |
| EQ  | 51 (arith)        | x1          | 93          | −42                        |
| OR/AND/XOR | 8 (bit-serial) | x1     | 46          | −38 (the assumed floor)    |
| LI/SI | 10 (cam)        | x1          | 48          | −38                        |

The prior's arith totals were **inflated**: it multiplied the whole 51-edge decode
cell by an assumed 3/6-place depth AND added a 38 floor. The real REUSED cell is 51
edges applied per place, and — the point of this probe — under COO + one-hot
activation elision the **executed** edges per apply are far fewer than even the
single-cell census (12.6x/14.6x fewer overall MACs than dense, measured). For the
bit-serial bitwise cell the prior's assumed footprint (8) MATCHES our measured
census (delta is only the 38 floor); the 16x16-LUT alternative is where the 16x
COO_ACT activation win lives.

### Per-step wall (from the MEASURED executed edges, not an assumed nnz)

Applying the GIVEN A5000 per-edge wall (0.275 ns fp64 / 0.642 ns fp32) to the
**measured** COO+activation executed edges/step (2,033; dense would be 29,696):
- fp64: ~559 ns/step
- fp32: ~1,305 ns/step

This is the same order as the prior harness' sub-µs number, but derived from a
MEASURED edge count with byte-exact verification, not an assumed 203/368 nnz.

## Generalization to doom-on-0.5B

Same lever: the stock 0.5B forward's FFN weight tensors are the ~2.63%-nnz gather
(never dense). Measure each stock block's real nnz + touched residual dims and
gather only the live edges. The doom path already uses block-MoE / block-skip for
the divmod megablocks; this adds the **measured activation-touched-dim elision** on
top. The deliverable here is the self-emu measurement; the 0.5B wiring is the same
inspect-then-gather applied to the stock-forward tensors.

## Run

    PYTHONHASHSEED=0 python -m c4_min.sparsity_probe_exec --json out.json --n 256

Additive `c4_min/` file, off every build path. Golden 174ece66 / e50521f3 untouched.
