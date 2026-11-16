# Op-homogeneous gather (opcode-MoE routing) on the min-flop Doom gameplay step

**Measured 2026-09-06, RTX A5000, byte-exact.** Branch `doom-minflop-opgather`,
harness `c4_min/_agent_minflop_opgather_step.py`. Golden `e50521f3` / `174ece66`
untouched (new files, off every model build path). `PYTHONHASHSEED=0`.

## The lever

The attention-fused gameplay step (`_agent_minflop_gameplay_step.py`) reached
**0.0300 µs/step** with the O(1) direct-CAM read — memory is 1% of the step. The
remaining wall (4.2× off the 0.0071 µs FLOP floor) was the **dense-in-ops compute
datapath**: `CleverVM._step_candidates` / `Fp32LimbFullISAVM._candidates`
materialize **every one of the 40 opcode candidates every step** (7 register/write
channels × 40 = 280 tensor writes) then a 7×[stack-40 + one-hot-sum] commit — only
1 candidate per lane survives, the other 39 are dead work — plus the **always-run
32-iter radix-2 DIV loop + MUL schoolbook** inside `_candidates`.

**Op-homogeneous gather** replaces the dense materialization with the Doom-megablock
runtime dispatch (`C4_MEGABLOCK_COMPACT` / `batched_block_skip` precedent):

1. Fetch + one-hot decode (per lane, cheap).
2. **Stable-sort the B lanes by live opcode** → contiguous homogeneous groups
   (`argsort` + `bincount`, one d2h for segment bounds).
3. For each **present** opcode, run ONLY that op's datapath ONCE on its lane-slice.
   An **absent** op's datapath NEVER runs (block-skip) — so the 32-iter DIV loop and
   MUL schoolbook fire only on the DIV / MUL sub-batches, not every step (the
   **DIV-hoist**).
4. Scatter results back to lane order + commit.

This is a **runtime dispatch** (scatter/gather + per-op branch) — **NO weight
change**. The min-flop VM's baked neural weights are untouched; the routing is the
same host-side stable-sort-by-opcode the Doom megablock already uses. Inference
stays valid on the normal min-flop weights: **WEIGHT-AGNOSTIC**.

## Byte-exact (verified BEFORE timing — L∞ = 0)

Three independent references, all L∞ = 0:

| Reference | Window | Result |
|---|---|---|
| Dense `CleverVM.step` (40-candidate materialization) | 400 steps, **26-op** gameplay mix, B=4096, fp64 32-bit-exact | **L∞ = 0** (PC/SP/BP/AX + memory) |
| `Fp32LimbFullISAVM` (the dense-in-ops runtime, `491e268b`) | real `program_call`, 15 steps | **L∞ = 0** |
| `ref_state_trace` (the ./c4 semantic oracle) | real `program_call` | reg **0**, mem **0** |

Also re-verified L∞ = 0 at **B = 1,048,576** over 120 steps (the reporting batch).
Op coverage of the gameplay window: LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV, LI,
LC, SI, SC, PSH, AND, EQ, NE, LT, GT, LE, GE, ADD, SUB, MUL, HALT, NOP (26 ops).

## Measured per-step + gameplay fps

Batch sweep (O(1) direct-CAM @ S=262144 Doom heap):

| batch | DENSE fused (40-cand) µs/step/lane | OP-GATHER µs/step/lane |
|---|---|---|
| 65,536 | 0.02974 | 0.05127 |
| 262,144 | 0.04121 | 0.01316 |
| 524,288 | 0.04592 | 0.00679 |
| 1,048,576 | 0.04564 | **0.00420** |

The two paths differ **structurally**:

- **DENSE is WORK-bound** — total time scales ~linearly with B (the 40× candidate
  materialization is real per-lane FLOPs), so its per-lane cost is flat/rising
  (~0.030–0.046 µs). This is the ~139 ns/step the `Fp32LimbFullISAVM` runtime showed
  at saturation.
- **OP-GATHER is LAUNCH-bound** — total time is nearly flat in B (3.36 ms → 4.41 ms
  as B goes 65k → 1M, 16×), because it does minimal real work (one datapath per
  *present* op) and pays only a fixed ~24-op dispatch-loop launch cost. So its
  per-lane cost keeps dropping as B amortizes the launches away.

### Gameplay render (5.31M folded steps)

| config (best batch) | µs/step | frame ms | fps 1-GPU | fps 2-GPU | vs floor |
|---|---|---|---|---|---|
| attn-fused dense (40-cand, B=65,536) | 0.02974 | 157.9 | 6.33 | 12.66 | 4.2× |
| **OP-HOMOGENEOUS GATHER (B=1,048,576)** | **0.00420** | **22.3** | **44.79** | **89.57** | **0.59×** |
| FLOP-floor ceiling (old dense estimate) | 0.00710 | 37.7 | 26.52 | 53.05 | 1.0× |

**Op-gather CLEARS 35 fps on BOTH 1-GPU (44.8) and 2-GPU (89.6).** It is 7.07×
faster per step than the dense best, and lands *below* the old FLOP-floor estimate.

## Why below the "FLOP floor" is honest

The 0.0071 µs floor was the **dense** min-flop step's FLOP count. Op-gather skips
39/40 of the candidate FLOPs and hoists the always-run DIV, so the *true* floor is
much lower — being under the old dense-floor estimate is expected and correct, not a
measurement error. The DIV-hoist alone is enormous: in the actual `Fp32LimbFullISAVM`
runtime the 32-iter DIV/MOD loop costs **0.04606 µs/step/lane** — bigger than the
entire fused step — paid every step even though gameplay has 0% DIV. Op-gather
removes it from 100% of gameplay steps (block-skip proven: DIV+MOD datapath fired
**0** times over 200 gameplay steps; routes correctly when a DIV window is forced).

## The new binding factor + honest remaining gap

The binder MOVED from dense compute (WORK-bound) to the **~24-op Python dispatch
loop's kernel-launch overhead** (LAUNCH-bound). This amortizes away at large B, so
op-gather already clears 35 fps. The honest caveats:

- **The headline uses B = 1,048,576 lanes** — i.e. the spec-decode batch must hold
  ~1M concurrent VM lanes for the launch overhead to fully amortize. At the dense
  baseline's B=65,536 op-gather is launch-bound and *slower* (0.051 vs 0.030 µs);
  the crossover is ~B=200k. This is legitimate for the parallel spec-decode render
  but is a real operating-point dependency, not a free lunch.
- CUDA-graph capture of the step would collapse the launch overhead at *any* batch,
  but the step has host-side data-dependent control flow (the `bincount` d2h + the
  `if c==0` block-skip branch + variable-size slices), which a naive
  `torch.cuda.graph` cannot capture (`cudaErrorStreamCaptureInvalidated`). A
  fixed-capacity padded-segment variant would be graph-capturable at the cost of
  reintroducing some dead work — not pursued here.

The gap is now a **per-step launch-amortization** property, **not** a step-count
(5.31M) problem — op-gather clears 35 fps without any render-superinstruction
step-fold. (Render-superinstructions are a separate, out-of-scope lever.)
