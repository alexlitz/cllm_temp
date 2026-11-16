# Gate/Activation-level sparsity — the 5th axis (gate-first up-skip SwiGLU)

**Module:** [`c4_min/gate_upskip_ffn.py`](../c4_min/gate_upskip_ffn.py) ·
**Tests:** [`c4_min/test_gate_upskip_ffn.py`](../c4_min/test_gate_upskip_ffn.py) ·
**Measure:** `c4_min/_agent_gate_upskip_measure.py`,
`c4_min/_agent_gate_deadness_probe.py` · **Flag:** `C4_GATE_UPSKIP_FFN`
(install-time opt-in, default OFF → golden byte-identical). Runtime compute path;
changes **no stored weight** (both goldens `e50521f3` / `174ece66` untouched).

## The idea

The c4_min SwiGLU is `hidden[j] = silu(up[j]) * gate[j]`;
`y = x + W_down @ hidden + b_down`. `up[j]` is a **1-nnz-per-row gather** (each
hidden unit reads a MEDIAN of 1 residual dim: an `OP_IS[op]` / guard one-hot ×
`S`). When a unit's guard is not satisfied, `up[j]` is a large negative number and
`silu(up[j])` **underflows to bit-exact `0.0`** in fp32 (measured: `up ≤ ~-88`).
For such a **dead** unit:

```
hidden[j] = silu(up[j]) * gate[j] = 0.0 * gate[j] = 0.0     (exact, any finite gate)
y contribution = W_down[:, j] * hidden[j] = 0              (exact)
```

so computing the up-projection `gate[j] = W_gate @ x` **and** the down column
`W_down[:, j]` for that unit is wasted. The restructure: compute `up` (cheap gate)
**first**, find the live set `silu(up) != 0.0`, compute `gate` + `down` **only over
the live units**.

## Byte-exact (verified, L-inf = 0)

Four tests, all pass (`pytest c4_min/test_gate_upskip_ffn.py`):

- `dense_order` up-skip is **L-inf = 0 vs the dense SwiGLU** — a dead unit already
  has `hidden = 0.0*gate = 0.0` in the dense path, so masking/skipping it changes
  nothing and the `F.linear` reduction order is preserved.
- COO up-skip (mask form) is **L-inf = 0 vs the COO no-skip** baseline — the SKIP
  ITSELF adds no error.
- TRUE-COMPACT single-row up-skip (actually removes dead nnz from the index
  program) is **L-inf = 0 vs the COO no-skip** single row.
- Conservative: a residual pushing guards into the tiny-but-nonzero `silu(up)`
  regime (e.g. the dispatch guard `silu(-30) ≈ -2.8e-12`) is **never skipped** — the
  criterion is `silu(up) == 0.0` bit-exact, not a threshold.

(The COO-vs-dense residue on multi-nnz down rows, ~2e-4, is the pre-existing
gather-vs-GEMM reduction ORDER, decode-margin — the same one `block_sparse_ffn` and
the megakernel document — **NOT from the skip**.)

## Measured — up-muls avoided (real running program, per block)

| Quantity | Value |
|---|---|
| hidden units live per step | **34.5 %** (DYNAMIC dead **65.5 %**) |
| static-dead (never live this program → MoE-inactive) | **51.8 %** |
| **gate up-muls AVOIDED** | **64.97 %** (176 M of 271 M) |
| **down muls AVOIDED** | **75.39 %** (292 M of 387 M) |

FLOP-per-token stays **< nnz**: the up-skip only ever REMOVES muls (the mask is a
comparison / boolean-select, not an added arithmetic mul).

## Measured — latency (the honest part)

| Path (per VM-step FFN, cuda) | µs | vs COO no-skip |
|---|---|---|
| dense GEMM SwiGLU | ~33 700 | — |
| COO no-skip (weight-nnz gather) | ~51 600 | 1.00× |
| gate-upskip COO (MASK) | ~78 000 | **0.66× (−51 %)** |
| gate-upskip COMPACT (1-row, removes dead nnz) | ~150 000 | **0.31× (−218 %)** |
| STATIC prune (drop MoE-inactive nnz from BAKED index, no runtime mask) | ~48 200 | **0.98× (−1.5 %)** |

**Verdict — the gate→up serialization is NOT net-positive on wall time at this
substrate.** The c4_min FFN is **launch/index-bound**, not FLOP-bound: each block's
weight is ~1 nnz/row, so a step is ~264 tiny `index_add` kernels. The mask form
still *walks* every nnz (only zeroing dead ones → pure overhead); the compact form
ADDS `nonzero`/boolean-select launches per block. Even the STATIC prune — which
removes **58.3 % of the gate+down nnz from the baked index program with ZERO runtime
overhead** — moves the wall only −1.5 %, because cutting nnz *within* a kernel does
not reduce the kernel *count*.

## Delta vs the existing weight-nnz gather

This axis is genuinely **finer** than the weight-nnz gather: on the same real
program it cuts an **additional 58–75 % of the surviving gate/down nnz** (activation
level, on top of the ~99.9 % weight sparsity already gathered). But that FLOP delta
does not translate to a latency delta here, because the weight-nnz gather already
put the FFN on the launch-bound side of the roofline. To cash the FLOP savings the
skip must be fused into a **single persistent megakernel** that walks only the live
nnz (fewer kernels), which is orthogonal to this activation-sparsity axis and is the
same "fewer kernels" lever the megakernel note already flags.

## Composition with routing (STATIC flavor 1)

The `Top1RoutedFFN` dispatch block already realizes STATIC expert sparsity
correctly: it argmaxes `OP_IS`, gathers ONLY the active opcode's ≤K unit rows once,
and runs the SwiGLU on just those — the "skip inactive experts' up statically"
flavor, done as a Gather (no per-nnz mask). That is the RIGHT shape (it shrinks the
row set before any launch), and it is why routing wins where the generic per-block
activation mask does not. The generic gate-upskip here proves the same deadness
holds in EVERY block (65 % dynamic / 52 % static dead), and that skipping it is
byte-exact — but the launch-bound substrate means the win must be structural
(routing / megakernel), not a runtime per-block mask.
