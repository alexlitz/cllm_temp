# Fused megakernel for the min-param op-gather VM step

**Measured 2026-09-06, RTX A5000, byte-exact.** Branch `doom-minflop-megakernel`,
harness `c4_min/_agent_minflop_megakernel_step.py`. Golden `e50521f3` / `174ece66`
untouched (new files under `c4_min/`, off every model build path). `PYTHONHASHSEED=0`.

## The caveat this task removes

The eager op-homogeneous gather (`doom-minflop-opgather`,
`_agent_minflop_opgather_step.py`) reached **0.0042 µs/lane at B=1M byte-exact → 45.3
fps 1-GPU / 90.5 2-GPU** on the 5.31M gameplay render. But that is a **launch-amortized
batch-throughput** rate: it needs ~1M concurrent VM lanes to amortize its ~24-kernel
Python dispatch loop + argsort/scatter. At **B=1 (single sequential frame)** the eager
step is **~750–790 µs**, dominated by the per-op tiny-kernel device-scheduling floor
(the graph agent profiled 232 kernels/step). The padded-segment CUDA-graph
(`doom-minflop-opgather-graph`) came back **WORK-bound** (74× worse per-lane at B=1M;
still 255 µs at B=1) — graphing the *padded* reformulation is not the fix. The graph
agent's named orthogonal fix, executed here: **fuse the 232 per-op kernels into ONE
megakernel** (register/shared-memory passing, no per-op launch).

## What was built

A single fused **Triton** megakernel (`_fused_vm_step_kernel`, device body `_vm_body`)
that computes the **whole** fetch → decode → dispatch → execute → commit VM step per
lane in **ONE kernel launch**:

1. **Fetch**: gather `op`/`imm` at PC from the code tables (in-kernel `tl.load` at the
   PC index — the unique-key O(1) direct-CAM on the code store).
2. **Read**: the 4 op-agnostic CAM reads (`mem[SP]`, `mem[AX]`, `mem[BP]`, `mem[BP+4]`)
   as an in-kernel store-pool modulo gather (`store[(round(q)) mod S]` — the production
   O(1) direct-CAM, one gather/lane, S-independent).
3. **Decode + dispatch + execute**: the ONE live op's next-state computed **branchlessly**
   via `tl.where` masking on the per-lane opcode id. IMM only masks, ADD only adds, LI
   only reads — but there is no per-op kernel: it is one straight-line body, the register
   band held **on-chip in registers** across the whole datapath (never round-tripped to
   HBM "between ops" — there is no between-ops).
4. **Commit**: PC/SP/BP/AX + the memory write band (addr/val/active).

Three delivery forms, each byte-exact:

- **1-launch** (`_MegaVM.step(wrap=True)`): one kernel; the synthetic loop's post-step
  `PC %= code_n; halted=0` folded into the kernel (a `WRAP_RESET` constexpr) so the whole
  step is a single launch — no extra pointwise kernels.
- **graphed** (`_GraphedMegaVM`): the single-launch step captured in a `torch.cuda.CUDAGraph`
  (in-place commit, `OUT` aliases `IN`; per-lane read-then-write ⇒ no hazard, stable buffer
  addresses across replay). Collapses the host launch to one graph replay.
- **multistep** (`_MegaVM.step_k(K)`): **K whole VM steps in ONE launch**, register band
  held on-chip across all K in-kernel iterations. Amortizes the launch/graph floor over
  K. Uses `tl.range` (a `tl.static_range` unroll of the ~65-wide-gather body hung the
  Triton pass manager — the `persistent-mk` lesson). Valid on the O(1) `_TimedO1CAM`
  substrate (the write is an amortized-append no-op on the per-step GPU cost); a write-log
  CAM would need per-step HBM commit + re-read.

## Byte-exact (verified BEFORE timing — L∞ = 0)

| # | Reference | Window | Result |
|---|---|---|---|
| 1 | Megakernel datapath **algebra** (torch-equiv) vs **dense** `CleverVM.step` (40-cand) | 400 steps, 26-op gameplay mix, B=4096, **fp64 32-bit-exact** | **L∞ = 0** |
| 2 | **Triton** megakernel vs its torch-equiv datapath, same O(1) store-pool CAM | 200 steps, B=4096, fp32 | **L∞ = 0** |
| 3 | **Triton** megakernel vs the **eager op-gather** step | 200 steps, B=4096, fp32 | **L∞ = 0** |
| 4 | **CUDA-graphed** in-place megakernel (wrap folded) vs eager op-gather | 128 steps, B=65536, fp32 | **L∞ = 0** (graph captured cleanly) |
| 5 | **Multistep** `step_k(K=64)` vs 64 single fused steps | B=4096, fp32 | **L∞ = 0** |
| 6 | Megakernel datapath vs `Fp32LimbFullISAVM` (dense-in-ops runtime, `491e268b`) **AND** `ref_state_trace` (the ./c4 semantic oracle) | real `program_call` | reg **0**, mem **0**, limb **0** |

**WEIGHT-AGNOSTIC**: fused compute + opcode masking only. No weight change — the
min-flop VM's baked neural weights are untouched; the fusion is a runtime datapath
reorganization (the same "fuse the launches" lever that paid off on the Doom render
side: per-layer round-trip 4.4×, `tl.dot` zero-pad 3.0×, rows-per-warp compact).

Note: the reference `CleverVM` (this Phase-1 substrate) implements the datapath for
IMM/LEA/PSH/LI/LC/SI/SC/ADD/SUB/CMP/JMP/BZ/BNZ/JSR/ENT/ADJ/LEV; MUL/DIV/MOD/bitwise/shift
fall through to the default (pc+1, unchanged) in BOTH the reference and the fused
kernel, so byte-exactness holds trivially for those ops. The gameplay op-mix window
exercises 26 ops. The megakernel mirrors `_op_datapath` exactly — including the DIV-hoist
(no DIV loop fires; it is a masked no-op like every absent op, so there is no
always-run 32-iter DIV in the fused body).

## Measured per-step (O(1) direct-CAM @ S=262144 Doom heap)

| batch | FUSED 1-launch | FUSED graphed | **FUSED multistep** (K=256) | multistep µs/lane | EAGER op-gather |
|---|---|---|---|---|---|
| **1** | 21.81 | 3.713 | **1.457** | 1.457 | 769.70 |
| 1,024 | 21.26 | 3.873 | 1.802 | 0.00176 | 2637.73 |
| 65,536 | 20.37 | 6.155 | 2.715 | 0.000041 | 3023.97 |
| 1,048,576 | 85.05 | 88.67 | 38.83 | 0.000037 | 4108.69 |

(all µs/step_total unless labelled µs/lane. Reference: eager op-gather **0.0042 µs/lane
@ B=1M**; padded-graph **255.62 µs @ B=1** from `MINFLOP_OPGATHER_GRAPH_2026_09_06.md`.)

### B=1 single-frame progression (the caveat)

| variant | B=1 µs/step | vs eager (769.7) | vs padded-graph (255.6) |
|---|---|---|---|
| eager op-gather | 769.70 | 1× | 0.33× |
| padded-graph [doc] | 255.62 | 3.01× | 1× |
| **FUSED 1-launch** | 21.81 | **35×** | 11.7× |
| **FUSED graphed** | 3.713 | **207×** | 68.8× |
| **FUSED multistep** | **1.457** | **528×** | **175×** |

The fused megakernel **kills the 255 µs → 1.46 µs** at B=1. The step is now essentially
**batch-INDEPENDENT** from B=1 to B=65k (multistep ~1.5–2.7 µs/step_total across that
range; the launch floor is amortized, not paid per lane). It only becomes work-bound at
B=1M (39 µs, memory-BW dominated across 1M lanes) — the opposite regime from the eager
op-gather (which is launch-bound at small B, throughput-optimal at large B).

## Single-frame (B=1) gameplay fps — does it clear 35 without the whole-frame batch?

| operating point | µs/step | 5.31M-fold frame | fps 1-GPU | fps 2-GPU | clears 35? |
|---|---|---|---|---|---|
| **B=1 fused multistep** | 1.457 | 7.74 s | 0.129 | 0.258 | **NO** |
| B=1 fused multistep (8.93M no-fold) | 1.457 | 13.01 s | 0.077 | 0.154 | **NO** |
| B=1M batch-throughput (per-lane) | 0.000037 | 0.20 ms | 5085 (per-lane) | 10170 (per-lane) | (throughput) |

Single-frame sequential is **0.13 fps 1-GPU / 0.26 fps 2-GPU** — ~135× short of 35. The
megakernel bought a **528× / 175×** per-step collapse over eager / padded-graph, but
5.31M sequential steps × 1.46 µs = 7.74 s/frame.

## The new binder — an intrinsic sequential per-step floor (~1.4 µs), NOT launch

The B=1 residual was decomposed by measurement:

- **1-launch → graphed (21.8 → 3.71 µs):** the ~18 µs removed is **host launch +
  PyTorch/Triton dispatch overhead** for one kernel + the wrap ops (a bare 1-op CUDA
  graph replays in 3.335 µs on this A5000 — the graphed step at 3.71 µs is ≈ that floor
  + ~0.4 µs device work). So graphing eliminates the per-launch host cost.
- **graphed → multistep (3.71 → 1.46 µs):** the multistep kernel amortizes even the
  ~3.3 µs graph-replay dispatch floor over K in-kernel steps. The per-step **saturates
  at ~1.41 µs and is completely K-independent beyond K ≥ 256** (measured K=256/512/1024/2048
  → 1.416/1.410/1.429/1.403 µs).

That ~1.41 µs is the **intrinsic steady-state per-iteration cost** of one lane's datapath:
the VM step's next PC is **data-dependent** on the current step's result (branch/jump/call),
so the K in-kernel iterations **cannot overlap** — each iteration serially waits on its 4
CAM-gather memory reads + the branchless datapath before the next can fetch. The floor is
`K × (single-lane memory-read latency + datapath arithmetic)`. This is a genuine
sequential-dependency + memory-latency wall, **not** kernel-launch overhead and **not** the
232-kernel device-scheduling floor (both of which the megakernel eliminated).

## Honest verdict

**Is the min-param verify now batch-INDEPENDENT (fast at B=1)?** For the *per-step wall*:
**YES** — the fused megakernel makes the per-step ~batch-independent (1.46 µs at B=1 ≈ the
same 1.5–2.7 µs regime up to B=65k), removing the "needs B≈1M to amortize the launches"
caveat entirely. The eager op-gather's 45/90 fps was contingent on B≈1M; the fused
megakernel is fast at B=1.

**Does single-frame gameplay clear 35 fps sequentially?** **NO.** A **residual intrinsic
floor remains**: ~1.41 µs/step of serial, data-dependent, memory-latency-bound single-lane
work. 5.31M sequential steps → 7.74 s/frame → 0.13 fps 1-GPU / 0.26 fps 2-GPU. To clear 35
fps sequentially you would need ~50 ns/step, ~28× below this intrinsic floor — which serial
single-lane execution cannot reach (it is dominated by memory-read latency that cannot be
hidden without concurrent lanes). Single-frame realtime therefore still requires either
(a) the batch-throughput regime (many concurrent frames/lanes, where the fused kernel gives
5085/10170 fps per-lane at B=1M), or (b) far more per-step step-reduction (render/FixedMul/BSP
superinstructions per the gameplay-realtime memory note), which is orthogonal to launch fusion.

**Summary of what fusion achieved:** the 232-per-op-kernel + argsort/scatter device floor
is GONE (528× per-step at B=1); the launch-amortization caveat is GONE (batch-independent
per-step); byte-exact L∞=0 across 6 references; weight-agnostic. What remains is an honest
intrinsic sequential-per-step floor, correctly attributed to data-dependent control flow +
CAM-read memory latency, not to launch overhead.

## Reproduce

```
cd .wt-minflop-megakernel/c4_release
export PYTHONHASHSEED=0
python3 c4_min/_agent_minflop_megakernel_step.py --device cuda:0 \
    --batches 1,1024,65536,1048576 --steps 200 --warmup 30 --kstep 256
```
The 6 byte-exact gates run BEFORE timing and abort on any L∞≠0.
