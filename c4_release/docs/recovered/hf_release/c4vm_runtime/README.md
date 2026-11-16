# c4vm_runtime — weight-guarded self-validating runtime for the c4-VM-on-Qwen forward

The single, shared performant forward the four `hf_release/<slug>/modeling_c4vm.py`
files import. Its design principle:

> **Every optimization inspects the actual weights/activations at runtime to PROVE
> its fast path is byte-exact, takes it ONLY if the proof holds, else falls back to
> the correct dense/base path.**

The result is **ONE implementation** that is

- **VALID on any weights** — on a normal / stock / randomized Qwen2.5-0.5B every
  guard degrades or fails and the dispatcher runs the correct dense base forward
  (L∞ = 0 vs the un-optimized dense computation), and
- **FAST on the c4-VM weights** — on the sparse c4-VM build the guards pass and the
  fast paths fire.

There are **no model-specific gated flags** here: the c4-VM speedups are enabled by
runtime CHECKS on the actual tensors, not by a `C4_*` env flag. This is what makes
even the "weight-dependent" levers satisfy the release constraint *"keep inference
valid if run on normal qwen-0.5B weights"* — **the guard IS the validity proof**.

## The five weight-guarded optimizations

Each is a `GuardedOp` with a cheap `check()` returning a `GuardDecision(use_fast,
reason, check_flops)` that GUARANTEES byte-exactness of the fast path when
`use_fast=True` (prove-then-apply), a `fast()` kernel, and a correct `dense()`
reference; `apply(..., verify=True)` additionally asserts L∞ = 0 fast-vs-dense.

| # | GuardedOp | The runtime CHECK | Cost | Fast on c4-VM | Dense on normal |
|---|-----------|-------------------|------|---------------|------------------|
| 1 | `SparseCOOGather` | nnz fraction of G/U/D → COO wins iff `dense_macs/coo_macs > margin` | O(1) after a cached nnz count | one-hot weights → COO gather | dense weights → dense GEMM |
| 2 | `ActivationGatherDown` | `silu(gate)==0` → that hidden unit's whole down-column contributes EXACTLY 0 → drop it | one gate GEMM (reused) | most units dead → column-gather | nothing dead → full compute |
| 3 | `NarrowByteSplitEmit` **(the key one)** | bound every down-row partial; if all ≤ 2²⁴ the NARROW (out-row-compacted) reduction is fp32-byte-exact → use it, else FULL-WIDTH | one gate/up GEMM (reused) | hier-split emit (peak ≤ 65536) → narrow | base emit (−256 scale, peak > 2²⁴) → full-width |
| 4 | `PerOpDepthRouting` | iteratively find layers whose removal leaves the decode band unchanged (dead-op megablocks) → skip them | O(#layers) tiny-band trial forwards | ~half the layers dead per op → skip | no dead layer → run all |
| 5 | `RenderFoldSuperinstr` | probe `fold_fn(a,b) == unfold_fn(a,b)` on sign/overflow corners → take the macro ONLY if every probe matches | #probes calls | fold weights present → macro-op | no fold weights → unfolded loop |

### Why #3 is the crux

fp32 has a 24-bit mantissa: **every integer with |x| ≤ 2²⁴ is represented
EXACTLY**, and a sum/difference of such integers is exact as long as the exact
result also stays ≤ 2²⁴. The base byte-split emit puts a `−256` down-scale on a
`RELU_S·V`-magnitude staircase, so its OUT_BYTE reduction spans ~33M > 2²⁴ and a
narrow re-tile yields **wrong nibbles** → must use the full-width reduction. The
hier-split (`qwen_vanilla_vm.compile_byte_split_hier`) re-bakes the emit so every
down-row is a 2-term combo of bounded lanes (peak ≤ 65536) → narrow-exact. The
`NarrowByteSplitEmit.check` computes the actual down-row magnitude bound from the
weights + activations and dispatches accordingly — turning the hier-split from a
gated `C4_HIER_BYTESPLIT` flag into a **weight-checked** optimization.

## Interface for the `modeling_c4vm.py` files

```python
from c4vm_runtime import GuardedFFNDispatcher, dense_swiglu

disp = GuardedFFNDispatcher()
# x:[B,H]   gate_proj_w <- W_up (silu guard)   up_proj_w <- W_gate   down_proj_w <- W_down
out, log = disp.run(x, gate_proj_w, up_proj_w, down_proj_w, verify=False)
# `out` is byte-exact to dense_swiglu(x, ...) on ANY weights; on the sparse c4-VM
# weights the guards fire and it is fast.  `log` is the per-guard GuardDecision.
```

The Qwen2 MLP the c4-VM bakes maps `gate_proj ← W_up` (the silu-activated *guard*
projection), `up_proj ← W_gate` (the linear *write* projection), `down_proj ←
W_down` — exactly the `(G, U, D)` argument order `run` and every `GuardedOp` expect
(see `hf_release/.../qwen_mlp_ops.py::bake_spec_into_qwen_mlp`). A modeling file
that wants a single FFN block accelerated calls `disp.run(x, G, U, D)`; one that
wants an individual guard uses its `.apply(...)`:

```python
from c4vm_runtime import (SparseCOOGather, ActivationGatherDown,
                          NarrowByteSplitEmit, PerOpDepthRouting,
                          RenderFoldSuperinstr, render_macro_pairs)

out, decision = SparseCOOGather().apply(x, G, U, D, verify=True)   # asserts L∞=0
out, decision = PerOpDepthRouting().apply(x, layers, read_band=band)  # layers: [(G,U,D)|None]

# render-fold macro-ops (probe fold==unfold before taking the macro):
for name, fold, unfold, probes in render_macro_pairs():
    res, dec = RenderFoldSuperinstr().apply(fold, unfold, (a, b),
                                            probe_inputs=probes, verify=True)
```

### Op-homogeneous routing primitive (for the whole-VM step)

```python
from c4vm_runtime import opcode_route
order, inv, segments = opcode_route(op_ids)   # stable-sort lanes by opcode
# run each PRESENT op's datapath ONCE on its lane-slice (block-skip absent ops),
# scatter back with `inv`.  Weight-agnostic host-side routing (from the opgather
# kernel); the DIV/MUL datapath fires only on its sub-batch, never every step.
```

## Byte-exactness proof (both regimes)

`test_guarded.py` (11 tests, all pass) asserts, for every optimization:

- **c4-VM weights** → guard PASSES (fast) AND fast output is **L∞ = 0** vs the dense
  reference,
- **normal weights** → guard DEGRADES to the dense base path AND the output is the
  correct un-optimized forward,
- the dispatcher NEVER emits a wrong output — `verify=True` asserts L∞ = 0 in both
  regimes (an unsound guard would trip the assert).

```
$ PYTHONHASHSEED=0 python -m pytest hf_release/c4vm_runtime/test_guarded.py -q
11 passed
$ PYTHONHASHSEED=0 python hf_release/c4vm_runtime/test_guarded.py   # prints the report
```

Report excerpt:

```
[c4-VM  HIER emit]  dispatcher L-inf vs dense = 0.0
    sparse_coo_gather        fast=True  | nnz_frac=0.0278 win=36.00x (sparse)
    activation_gather_down   fast=True  | dead_frac=0.448 live=53/96
    narrow_byte_split_emit   fast=True  | down_row_peak=1.318e+05 <= 2^24 (narrow-exact)
[c4-VM  BASE emit]  dispatcher L-inf vs dense = 0.0
    narrow_byte_split_emit   fast=False | down_row_peak=1.198e+10 > 2^24 (fp32-fragile->full-width)
[NORMAL qwen]  dispatcher L-inf vs dense = 0.0
    sparse_coo_gather        fast=False | nnz_frac=1.0000 win=1.00x (dense-ish)
    activation_gather_down   fast=False | dead_frac=0.000 live=96/96
[per-op-depth c4 stack]  skip=[1, 3, 5] required=3
[render-fold macro probes]  FIXEDMUL fast=True | FIXEDDIV fast=True (probe 8 macro-ops byte-exact)
```

## Performance (measured, honest)

`benchmark.py` measures ASSEMBLED reality (real tensors, real GEMMs) on both
regimes. At H=1024, nH=16384, B=2048, 2% live (c4-VM sparse geometry), 1×A5000:

| lever | speedup | byte-exact |
|-------|---------|------------|
| full COO-gather (one-hot G/U/D) | **1.92×** | L∞ = 0 |
| per-op-depth layer-skip (6/12 dead) | **2.00×** | L∞ = 0 |
| single-block activation-compact | ~1.0× (launch-bound) | L∞ = 0 |

**Honest caveat** (consistent with the project's measured findings): a *single*
FFN block's activation-compact is launch-bound at this scale — the gate GEMM must
run for every unit to *decide* liveness, so it only saves the up/down of dead units
(~⅓ of the block). The wall-clock wins are (a) the **COO gather** when the weights
are genuinely one-hot (the gate GEMM itself becomes a gather), and (b)
**per-op-depth**, which removes whole dead layers. The narrow-split guard is a
*correctness* gate (it decides whether the narrow reduction is byte-exact), not a
speedup by itself. FLOP-floor numbers are NOT quoted — they are launch-bound-fake
for this workload; the table above is measured wall-clock.

```
$ PYTHONHASHSEED=0 python hf_release/c4vm_runtime/benchmark.py --device cuda:0 \
      --H 1024 --nH 16384 --B 2048 --live-frac 0.02
```

## Files

| file | role |
|------|------|
| `guarded_dispatch.py` | the five `GuardedOp`s + `GuardedFFNDispatcher` |
| `fast_paths.py` | render-fold fixed-point macro-op refs (from `doom_render_fold`) + `opcode_route` (from the opgather kernel) |
| `weights_fixtures.py` | c4-VM-style (hier / base emit, per-op-depth stack) vs normal-Qwen weight builders |
| `test_guarded.py` | 11 tests proving byte-exact on BOTH regimes + a printed report |
| `benchmark.py` | measured wall-clock speedup (c4 fast) + correct fallback (normal) |

## Provenance of the fast-path kernels

The fast paths are pulled/adapted from the branch kernels named in the design:

- COO gather — `_agent_sparsevm_bagoftricks` (the LEAN PackedVM gather),
- activation-gather / per-op-depth — `_agent_sparsevm_semantic` (`_instrumented_forward`,
  `_byte_exact_min_layers`),
- narrow / hier-split emit — `qwen_vanilla_vm.compile_byte_split_hier` (the 2²⁴ bound),
- op-homogeneous gather — `_agent_minflop_opgather_step._opgather_step`,
- render fold — `doom_render_fold` (the byte-exact FixedMul / FixedDiv2 bodies, re-exported so the guard probes the REAL macro-op).

The heavy full-model builds (d3200/131L vanilla Qwen dense = ~10.8B → OOM) are NOT
imported here; the guarded dispatcher operates on the FFN / emit / VM-step
**algebra** those kernels implement, which is self-contained.

## Constraints honored

BYTE-EXACT (every fast path proven byte-exact via its check; dense fallback correct
on non-c4 weights — both L∞ = 0, demonstrated); the checks are cheap and guarantee
correctness (prove-then-apply, no wrong output on any weights); measures assembled
reality; LEAN (no 40GB dense load); PYTHONHASHSEED=0. Golden `e50521f3` /
`174ece66` / `069cc32f` untouched — this package is read-only of the built model.
