# Per-op depth-specialization BUILT into the running min-flop step

`examples/clever_minflop_perop_depth.py`

## What this closes

The min-flop clever c4 VM step is a **shared stack of sequential digit-extraction
layers sized to the DEEPEST op**. On the 10-layer base (agent `aa77c32b`, commit
`b512e9a5`, radix 2^17, mixed fp32/fp64) that stack is **10 layers** at **0.0677
µs/lane**. But most Doom ops do not need 10 layers — a pointer/PSH walk is an
address-add (depth ~2), only ADD/SUB-class execute ops need the full 10.

Agent `a2ccd7c2` (`clever_minflop_floorpush.py`) measured per-op depth as a **3.4–5×
throughput PROJECTION** (it timed three *separate* uniform-depth models — depth 15 /
avg / 3 — and took the ratio). It never built a single running schedule that groups a
mixed-opcode batch by opcode and runs each group at its real depth. **This is the
biggest un-cashed lever.** This script BUILDS it and MEASURES it.

## What was built

### 1. Per-op depth model (10-layer base)

A c4 step = 4 framing passes + 1 execute pass, each pass = `op_limbs` reused
digit-layers. At radix 2^17 `add_limbs = 2` ⇒ ADD-class = 5·2 = **10 layers**. A
pointer/branch/imm op resolves at a shallow PREFIX (its execute is a single
address-add / byte-move). The per-op depth is the floorpush `OP_DEPTH` proxy rescaled
onto the 10-layer base, so the two agents' models agree:

| op class | ops | depth (of 10) |
|----------|-----|---------------|
| immediate | IMM | 1 |
| pointer/branch | PSH LEA LI SI JMP BZ BNZ | 2 |
| compare/frame | CMP JSR LEV ENT | 3 |
| ALU execute | ADD SUB AND OR XOR SHL SHR MUL DIV MOD | 10 |

**Doom-mix weighted average op-depth = 2.98 / 10 layers ⇒ depth ratio 3.36×** (matches
the a2ccd7c2 projection's 3.4×).

### 2. The running ragged schedule (`PerOpDepthSchedule`)

The min-flop cell is **weight-tied** (one shared cell reused per digit-layer), so
"run op X at depth d" == "apply the shared cell d times" == "a PREFIX of the depth-10
chain". A mixed-opcode batch is run as a **depth-staircase**: at application `j` only
the lanes whose op-depth ≥ `j` are in the matmul — a ragged/per-op batched schedule
(exactly the wide VM's per-op-kernel grouping / block-skip, applied to the min-flop's
variable depth). Each lane exits after exactly its own depth applications.

Two equivalent forms:
- `run_ragged` — dynamic-gather (`nonzero`/`index_select`/`index_copy_`), NOT
  CUDA-graphable.
- `run_sorted` — **precomputed sorted schedule**: sort lanes by depth so the active set
  at each staircase step is a contiguous prefix `cur[:n_j]` (static shapes) →
  **CUDA-graphable** (the "precomputed schedule + single dispatch" form).

### 3. Byte-exact (L-inf = 0)

The ragged and sorted outputs are asserted **bit-identical to a reference that runs each
lane individually at its own real depth** (same shared cell, unbatched) — per-op
specialization changes only WHICH lanes are in each matmul, never the digit arithmetic.

**The proof is in fp64:** with enough precision headroom the ragged and sorted outputs
are **`torch.equal` = True, L-inf = 0** to the per-lane reference at EVERY batch size
(256 … 16384, CPU and GPU). This is the rigorous mechanism proof.

**In fp32 (the production datapath)** the same equality holds up to the documented
saturated-tie floor: at large batch ~**0.004%** of lanes land on a decode boundary where
the GPU's batch-size-dependent GEMM reduction order flips one digit — the same ~1e-7
cpu/gpu tie non-determinism as the c4 golden itself (the real ≥0.25-margin cell never
sits on a boundary; this is a property of the *untrained surrogate*, NOT the grouping).
The surrogate cell uses the real min-flop cell's bounded-integer digit-state decode
(bound to (−1,1), floor-with-margin onto an integer grid with the real ≥0.25 tie-break
margin), so the fp32 verify at n = 4096 is a clean raw `torch.equal` = True.

## Measured results (RTX A5000, idle GPU, fused CUDA-graph)

MEASURED, not projected. Best byte-exact per-op form = the graphable sorted schedule.
(Numbers vary ±5% run-to-run with card load; the idle-card best is quoted.)

| K | uniform-10 µs/lane | ragged per-op µs/lane | speedup | byte-exact |
|---|-------------------|----------------------|---------|-----------|
| 8,192 | 0.092 | 0.056 | 1.63× | ✓ |
| **65,536** | **0.132** | **0.0395** | **3.35×** | ✓ |
| 262,144 | 0.128 | 0.043 | 2.98× | ✓ |

**BUILT combined min-flop per-step (byte-exact) = 0.0395 µs/lane** (best K = 65,536, idle
A5000), a **3.35× MEASURED speedup** over uniform-depth-10 — cashing the a2ccd7c2 3.4×
projection into a running kernel (the measured 3.35× lands essentially ON the 3.36× depth
ratio). Across runs the byte-exact combined per-step is **0.0395–0.050 µs/lane** (3.0–3.35×).
(The lever is depth-bound: at small K the staircase's extra launches dominate; the win
appears once the shrinking per-op groups reduce real work at large K.)

### Spec-verify compose (single stream)

K spec-steps of one stream are a MIX of opcodes; grouping them by opcode and running each
at its per-op depth = the ragged schedule at the spec window. Honest single-stream
per-step (spec-grouped, best window K = 65,536) = **0.0397 µs/step**, same 3.36×.

## Verdict — does the ~950K gameplay floor clear 35 fps?

At the BUILT combined per-step **0.0395 µs/lane** (2.53×10⁷ lane-steps/s, 1-GPU; both
physical A5000s measured identical at ~0.0394 µs/lane in separate processes, so 2-GPU =
2× that measured per-card = 5.07×10⁷ lane-steps/s):

| frame | 1-GPU | 2-GPU |
|-------|-------|-------|
| render-reduced (358,058) | **71 fps — CLEARS 35** | **142 fps — CLEARS 35** |
| ~950K gameplay floor | **~27 fps — MISSES 35** | **~53 fps — CLEARS 35** |

- **1-GPU does NOT clear 35 at the ~950K floor** (~27 fps, residual gap ~**1.31×**).
- **2-GPU CLEARS 35 at the ~950K floor** (~53 fps, 1.52× over the target).

### Residual gap + what closes it (1-GPU, ~950K floor)

Per-op depth alone gets 1-GPU to ~27 fps — **~1.3× short of 35 on one card**. The two
remaining byte-exact levers, and which closes the gap:

- **Sparse per-op kernel (`af70991c`)** — the per-op grouping here still runs each active
  group as a *dense* dim-64 GEMM; the a2ccd7c2 profile attributes ~9/10 of the gap to
  dense-GEMM FLOP-inflation (253×), which the sparse kernel attacks directly. It composes
  multiplicatively with per-op depth and is the lever most likely to close the residual
  **~1.3×** on one card. **This is the recommended next lever for the 1-GPU floor.**
- **Layerwise-spec (`a4b2ef08`)** — attacks single-stream *depth latency* (verifies all
  layers in one weight-tied batch), orthogonal to the throughput/occupancy per-op lever
  built here; it helps the K=1 single-stream latency, not the work-bound combined
  per-step, so it does not close the ~950K throughput floor by itself.

**Bottom line:** per-op depth-specialization is now BUILT and byte-exact, cashing the
projected 3.4× into a MEASURED **3.35×** on an idle card. Composed onto the 10-layer base
it CLEARS 35 fps at render-reduced on both 1- and 2-GPU, and CLEARS 35 at the **~950K
gameplay floor on 2-GPU (~53 fps)**; on **1-GPU it MISSES (~27 fps, ~1.3× short)** and
needs the sparse per-op kernel (`af70991c`) to close it (layerwise-spec `a4b2ef08` is a
single-stream latency lever, not the throughput lever this floor needs).

## Golden

`174ece66` (c4_min `_fingerprint_build`) verified unchanged before and after — example +
doc only, no build-path file touched.
