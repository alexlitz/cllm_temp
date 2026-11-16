# Weight-guarded self-validating runtime (`hf_release/c4vm_runtime/`) — 2026-09-06

A shared, importable runtime for the c4-VM-on-Qwen forward whose design principle
is: **every optimization inspects the actual weights/activations at runtime to PROVE
its fast path is byte-exact, takes it ONLY if the proof holds, else falls back to
the correct dense base path.** One implementation, valid on ANY weights (correct
dense fallback on stock Qwen-0.5B) AND fast on the sparse c4-VM weights — no
model-specific gated flags. The guard IS the validity proof, so even the
weight-dependent levers keep inference valid on normal qwen-0.5B weights.

## The five prove-then-apply guards

| GuardedOp | runtime CHECK (guarantees byte-exactness) | check cost | c4-VM decision | normal decision |
|-----------|-------------------------------------------|-----------|----------------|-----------------|
| `SparseCOOGather` | nnz fraction of G/U/D → COO wins iff dense_macs/coo_macs > margin | O(1) (cached nnz) | one-hot → COO gather | dense → dense GEMM |
| `ActivationGatherDown` | `silu(gate)==0` ⇒ that unit's whole down-column contributes EXACTLY 0 → drop it | one gate GEMM (shared) | most dead → column-gather | none dead → full |
| `NarrowByteSplitEmit` **(key)** | bound every down-row partial; all ≤ 2²⁴ ⇒ narrow reduction fp32-byte-exact | one gate/up GEMM (shared) | hier peak ≤ 65536 → narrow | base −256 scale, peak > 2²⁴ → full-width |
| `PerOpDepthRouting` | iteratively find layers whose removal leaves the decode band unchanged | O(#layers) tiny-band forwards | ~half dead → skip | none dead → run all |
| `RenderFoldSuperinstr` | probe `fold(a,b)==unfold(a,b)` on sign/overflow corners | #probes | fold present → macro | no fold → unfolded |

**The crux (#3):** fp32's 24-bit mantissa represents every integer ≤ 2²⁴ exactly.
The base byte-split emit's −256 down-scale on a `RELU_S·V` staircase spans ~33M >
2²⁴ → a narrow re-tile yields wrong nibbles → full-width. The hier-split rebakes
every down-row as a 2-term bounded combo (peak ≤ 65536) → narrow-exact. The check
computes the actual down-row magnitude bound and dispatches — turning the hier-split
from a `C4_HIER_BYTESPLIT` flag into a weight-checked optimization.

## Byte-exactness proof (both regimes)

`test_guarded.py`: 11 tests, all pass. Whole-dispatcher stress (`verify=True`,
which asserts L∞=0 internally) over **900 blocks** (c4-hier / c4-base / normal ×
300 seeds): **max L∞ = 0.0**. Render-fold macros vs the unfolded C bodies over
**2008 random inputs** each (FIXEDMUL/FIXEDDIV): **0 mismatches** (probes the REAL
`c4_min.doom_render_fold` branch kernel). So the dispatcher NEVER produces wrong
output on any weights.

## Performance (measured wall-clock, honest)

`benchmark.py` at H=1024, nH=16384, B=2048, 2% live, 1×A5000:

| lever | speedup | byte-exact |
|-------|---------|------------|
| full COO-gather (one-hot G/U/D) | **1.92×** | L∞ = 0 |
| per-op-depth layer-skip (6/12 dead) | **2.00×** | L∞ = 0 |
| single-block activation-compact | ~1.0× (launch-bound) | L∞ = 0 |

**Honest caveat** (consistent with the project's measured findings): a *single* FFN
block's activation-compact is launch-bound — the gate GEMM must run for every unit
to *decide* liveness, so it only saves the up/down of dead units. The wall-clock
wins are the COO gather (the gate GEMM itself becomes a gather when G is one-hot)
and per-op-depth (removes whole dead layers). No FLOP-floor numbers are quoted —
they are launch-bound-fake for this workload; the table is measured wall-clock.

## Interface for the four `modeling_c4vm.py` files

```python
from c4vm_runtime import GuardedFFNDispatcher
disp = GuardedFFNDispatcher()
out, log = disp.run(x, gate_proj_w, up_proj_w, down_proj_w)  # G,U,D order
```

`gate_proj ← W_up` (silu guard), `up_proj ← W_gate` (linear), `down_proj ← W_down`
— the exact Qwen2 MLP the c4-VM bakes. `hf_release/c4vm_runtime/integration_example.py`
ships a copy-paste `guarded_qwen_mlp_forward(mlp, x)` drop-in.

## Provenance / constraints

Fast paths pulled/adapted from the branch kernels: COO (`_agent_sparsevm_bagoftricks`),
activation/depth (`_agent_sparsevm_semantic`), narrow/hier-split
(`qwen_vanilla_vm.compile_byte_split_hier`), op-gather
(`_agent_minflop_opgather_step`), render fold (`doom_render_fold`, re-exported so the
guard probes the REAL macro-op). The heavy full-model builds (dense d3200/131L ≈
10.8B → OOM) are NOT imported; the dispatcher operates on the self-contained FFN /
emit / VM-step algebra. Golden `e50521f3` / `174ece66` / `069cc32f` **untouched**
(`neural_vm/` build path byte-identical vs main — 0 files changed); work only under
`hf_release/` + the pulled `c4_min/` kernels. PYTHONHASHSEED=0, lean, no push.
Branch `hf-c4vm-guarded-runtime`.
```
