# CUDA-graphable fixed-capacity padded-segment op-gather (min-flop VM step)

**Measured 2026-09-06, RTX A5000, byte-exact.** Branch `doom-minflop-opgather-graph`,
harness `c4_min/_agent_minflop_opgather_graph_step.py`. Golden `e50521f3` / `174ece66`
untouched (new files, off every model build path). `PYTHONHASHSEED=0`.

## The goal

The eager op-homogeneous gather (`doom-minflop-opgather`,
`_agent_minflop_opgather_step.py`) reached **0.00420 µs/step at B=1M byte-exact →
45.3 fps 1-GPU / 90.5 fps 2-GPU** on the 5.31M gameplay render. But the binder had
**moved from dense compute (WORK-bound) to the ~24-op Python dispatch-loop
kernel-LAUNCH overhead (LAUNCH-bound)** — the 45/90 fps *requires* B≈1M concurrent
lanes to amortize the launches; at B=65k op-gather is *slower* than dense (0.051 vs
0.030 µs), at B=1 far worse. So 45/90 fps was a **batch-throughput** number, not a
robust **single-frame-latency** number.

The named fix: CUDA-graph capture kills the launch cost at any batch — but the eager
step's host-side **data-dependent control flow** (`bincount().to("cpu")` d2h + `if
c==0` block-skip + variable-size `PCs[s:e]` slices) makes a naive `torch.cuda.graph`
fail with `cudaErrorStreamCaptureInvalidated`. **This task built + measured the
fixed-capacity padded-segment variant that is graph-capturable.**

## What was built

`_padded_step` — a **fixed-capacity padded-segment** whole-step, all shapes
compile-time constant → graph-safe:

1. Fetch + one-hot **decode** (per lane, fixed shape).
2. Each opcode gets a **fixed per-op capacity** `op_cap[k]` (profiled max lanes/op ×
   slack) at a **fixed offset** `op_off[k]` into a single `TOTAL`-length padded
   buffer. Lane rank via a masked cumsum `((onehot.cumsum(0)-1)*onehot).sum(-1)`.
3. **Scatter** lane state into the fixed buffers by `op_off[op]+rank`. Overflow lanes
   (should be none with correct caps) route to a **unique trash slot** `TOTAL+lane_ix`
   so `scatter_` never collides → deterministic under graph replay.
4. Run **every** op's datapath on its fixed segment `[off:off+cap]` (NO `if c==0`
   skip, NO `bincount` d2h, NO variable slices). Dead padding rows are computed then
   discarded — the honest cost of graph-ability.
5. **Gather** each lane's result back + commit registers + one memory write.

The **whole step** (incl the code-window PC-wrap) is captured in a `torch.cuda.CUDAGraph`
and replayed with one graph launch. `repair_cuda_device_count()` guards the
`CUDA_VISIBLE_DEVICES=''` device-count poison (Fix A, `dd4f265a`) that silently
disables capture.

**Per-op caps vs uniform:** a uniform `CAP = max_frac × B` for all 40 slots = `NOPS ×
max_cap ≈ 11.5× B` padded rows. Sizing each op's cap to its own profiled max
(PSH 28.7% / LEA 24.1% / LI 23.0% / IMM 19.3% / ADD 11.7% …) cuts it to
`sum(per-op-cap) ≈ 1.93–2.5× B` (slack 1.0–1.3). This is the honest padding
dead-work multiplier.

## Byte-exact (verified BEFORE timing — L∞ = 0)

| Reference | Window | Result |
|---|---|---|
| **Eager op-gather** `_opgather_step` | 400 steps, 26-op gameplay mix, B=4096, fp64 | **L∞ = 0** |
| **Dense** `CleverVM.step` (40-cand materialization) | same | **L∞ = 0** |
| `Fp32LimbFullISAVM` (dense-in-ops runtime, `491e268b`) | real `program_call`, 15 steps | **L∞ = 0** |
| `ref_state_trace` (the ./c4 semantic oracle) | real `program_call` | reg **0**, mem **0** |
| **CUDA-graph replay vs eager padded** | 64 & 128 steps, B=65536 | **L∞ = 0** |

Graph **CAPTURED cleanly** (no `cudaErrorStreamCaptureInvalidated`). **WEIGHT-AGNOSTIC**:
routing + graph only, no weight change (the min-flop VM's baked neural weights are
untouched).

A collision-non-determinism bug (graph replay diverged at step 19 with L∞=2³²) was
root-caused to `scatter_` picking arbitrarily on an overflow-lane index collision;
fixed by the unique-trash-slot routing above.

## Measured per-step (per-op CAP, slack=1.3, O(1) direct-CAM @ S=262144)

| batch | totCAP (×B) | EAGER-padded µs/step | EAGER-padded µs/lane | **GRAPHED µs/step** | **GRAPHED µs/lane** | graph speedup |
|---|---|---|---|---|---|---|
| **1** | 26.0 | 2102.95 | 2102.95 | **255.62** | **255.62** | **8.23×** |
| 1,024 | 2.52 | 2175.97 | 2.125 | 466.37 | 0.4554 | 4.67× |
| 65,536 | 2.51 | 20615.72 | 0.3146 | 20441.77 | 0.3119 | 1.01× |
| 1,048,576 | 2.51 | 323756.5 | 0.3088 | 323593.4 | 0.3086 | 1.00× |

Reference: **eager op-gather 0.05067 µs/step@65k / 0.00420 µs/lane@1M**; dense 0.02990@65k.

## Honest verdict — the padding dead-work eats the win

**The graph does exactly what it should on the host side** — it kills the dispatch
launch overhead: **8.23× at B=1**, 4.67× at B=1024 (over the eager-padded step). And
capture is clean + byte-exact. **But the reformulation loses the very thing that made
the eager op-gather fast, and the graph cannot buy it back:**

1. **NOT B-independent — the graphed per-step wall GROWS with B** (255 µs → 20,442 µs
   as B goes 1 → 65k). The step is **WORK-bound**: it runs the datapath over
   ~2.5× B padded rows every step (the fixed-capacity dead work), so total time scales
   with B. Only the *per-lane* cost saturates (~0.31 µs at large B).

2. **At B=1M the graphed per-lane is 0.309 µs — 74× WORSE than the eager op-gather's
   0.00420 µs.** The eager op-gather runs one datapath per *present* op on *exact-size*
   slices (≈ B total useful work) and amortizes its ~24 host launches over 1M lanes.
   The padded variant runs ~2.5× B rows *and* keeps the DIV/MUL-hoist benefit only in
   the sense that absent ops get a 0-size (or 1-row) segment — but the always-present
   busy ops (PSH/LEA/LI/IMM/ADD) each pay their full padded segment. Net: the padded
   graph is strictly more device work than the eager variable-slice op-gather.

3. **The single-frame (B=1) per-step is 255 µs — dominated by 232-tiny-kernel
   device-scheduling costs, not the (trivial, 27-element) data.** A CUDA graph
   collapses the *host* launch cost but the 232 captured kernels (measured: 26 present ops ×
   several datapath kernels + scatter/gather + memsets) still pay a per-kernel
   *device* dispatch cost that does **not** amortize at B=1 (device time 285 µs at
   NBUF=27). So even the graphed step is ~255 µs/step at single-lane.

### Gameplay fps — the 45/90 does NOT become a robust single-frame number

A single-frame verify runs the render **sequentially** (B=1, one VM lane): frame =
per-step wall × step-count.

| operating point | graphed µs/step | 5.31M-fold frame | fps 1-GPU |
|---|---|---|---|
| **B=1 (single frame)** | 255.6 | **1,357 s** (22.6 min) | **0.00073** |
| B=1M batch-throughput (per-lane) | 0.309 (per lane) | 1.64 s (per lane) | 0.61 (per lane) |

The graphed padded step at B=1 gives **0.00073 fps** on the 5.31M render — ~62,000× short
of realtime. **The 45/90 fps remains a B≈1M batch-throughput number; it is NOT converted
into a robust single-frame-latency number.** For contrast, the *eager* op-gather
un-graphed at B=1 is 746 µs/step (worse still) — so the graph helps (2.9× over eager
op-gather at B=1), but 255 µs/step is nowhere near single-frame realtime.

## Why the graph can't win here (the structural reason)

The eager op-gather's 45/90 fps is a **parallel batch-throughput** property: it needs
~1M concurrent VM lanes to amortize its host launches, and its per-lane work is
minimal (one datapath per present op). A CUDA graph removes **host launch** overhead,
which is *not* the binder at B=1M (already amortized) and *is* the binder at B=1 — but
at B=1 the remaining cost is **per-kernel device scheduling** over 232 kernels, which
the graph does not remove, plus the fixed-capacity **padding dead-work** which is
strictly *more* device work than the eager variable-slice path. So:

- **At large B:** graph ≈ eager-padded (1.00–1.01×, launch already amortized), and both
  are ~74× slower per-lane than the *variable-slice* eager op-gather (the padding dead
  work + not-block-skipping present ops is pure loss). → back to WORK-bound, worse.
- **At small B:** graph gives 4.7–8.2× over eager-padded, but the 232-kernel device
  floor (~255 µs) dominates → still ~0.0007 fps single-frame.

**Verdict: the min-flop verify is NOT made fast at any operating point by the
fixed-capacity padded-segment graph.** The graph-ability is real and byte-exact, and
the launch-kill at small B is real (8×), but the padding dead-work + the tiny-kernel
device floor mean the padded graph is (a) strictly slower per-lane than the eager
op-gather at B=1M, and (b) ~255 µs/step at single-frame B=1 → 0.0007 fps. The eager
op-gather's 45/90 fps stays a batch-throughput result contingent on B≈1M.

The path that *would* make single-frame fast is orthogonal to graph-ability: **fuse the
232 per-op kernels into one megakernel** (a single Triton/CUDA kernel that does the
whole fetch-decode-dispatch-commit per lane, so B=1 is one kernel launch, not 232).
That is the min-flop-megakernel lever, not the padded-segment graph — noted for
follow-up, out of scope here.

## Reproduce

```
cd .wt-opgather-graph/c4_release
export PYTHONHASHSEED=0
python3 c4_min/_agent_minflop_opgather_graph_step.py --device cuda:0 \
    --batches 1,1024,65536,1048576 --steps 200 --warmup 30 --slack 1.3
```
Byte-exact gates run BEFORE timing and abort on any L∞≠0.
