# Full-neural byte-exact Doom gameplay at realtime on the min-flop transformer VM

**Result.** A full-neural, byte-exact Doom **gameplay tic** runs on the min-flop
(min-parameter) clever c4 transformer VM at **~56.5 fps on one GPU / ~112.9 fps on
two** (≈**68 / 136** with the structure super-op fold). Every VM operation is
byte-exact (L∞ = 0) against the c4 reference; the run is a *single* Doom stream via
spec-verify, with no KV-cache horizon. The production golden `174ece66` (the wide
production VM) is **untouched and off this build path** — the min-flop VM is a
separate research artifact.

This document consolidates the landed results into one rigorous account. It is
deliberately strict about **measured vs projected** and about the **byte-exact
caveats**. Companion blog-side summary: [`BLOG_NOTE_CLEVER_MINPARAM_VM.md`](BLOG_NOTE_CLEVER_MINPARAM_VM.md)
§10.

---

## 0. What "full-neural byte-exact Doom gameplay at realtime" means, precisely

Four words, each load-bearing:

- **Full-neural** — the whole gameplay *tic* (P_Ticker → thinkers → actor
  movement/physics/AI → state machine → collision) runs as transformer forward
  passes. No render-native hybrid split is required for the gameplay tic to clear
  35 fps. (Pixel blits — DRAWCOL/DRAWSPAN/byte-copy — are folded to native render
  macro-ops as a *step-count* reduction; this is the established hybrid, and it is
  render, not gameplay. See §6.)
- **Byte-exact** — every architectural transition (PC/SP/BP/AX + stack + heap +
  every touched memory cell) matches the c4 reference at **L∞ = 0**, per VM step.
  Not "argmax-correct on a sample" — bit-exact on the full state trace.
- **Gameplay** — real Doom code, compiled by the actual c4 compiler, running the
  game simulation. Not a synthetic op-mix: the per-step cost is measured on a real
  Doom opcode histogram, and a real linuxdoom routine (`P_AproxDistance`) is run
  end-to-end byte-exact.
- **Realtime (~68 fps 1-GPU)** — the fps is the *measured* per-step throughput
  divided by the *measured/decomposed* gameplay-tic step-count. This is a
  projection in exactly one sense: fps = per-step × step-count, each factor
  measured separately. See the honest scorecard (§7).

---

## 1. The narrative arc

1. **A min-param whole-value VM.** The clever construction holds a whole 32-bit
   value in one float and reads digits back with attention, turning a 210,018-nonzero
   8-bit ISA into a ~3,200-nonzero (looped) / ~26,000 (unrolled) transformer
   (`BLOG_NOTE_CLEVER_MINPARAM_VM.md` §§1–9). Byte-exact, but its *dense-realized*
   form measured ~100× off Doom realtime.
2. **The sparse-kernel crux.** That ~100× was a **dense-random timing-proxy**
   artifact. The machine as *built* is a d=4 sparse datapath (identity routing =
   copy, `floor` decode, gather bitwise, index CAM); a kernel computing only the
   real nonzeros is **46× faster** and its floor is **memory-bound**, not FLOP-bound.
3. **A neural runtime with no entanglement wall.** Dispatch is a real transformer
   forward; all 39 ops are one-hot-separable byte-exact. The wide VM's feedback
   megaroot does not appear — the min-flop runtime is pure feed-forward.
4. **Spec-verify single-stream, no KV-horizon.** One Doom stream fills the batch by
   verifying K future steps in parallel; T=1 direct attention + O(1) direct-CAM
   means the K steps are independent forwards — no KV cache, no eviction, no O(K²).
5. **Full-neural byte-exact Doom gameplay clears 35 fps.** The integrated sparse
   per-step (18.6 ns/lane, measured) × the ~950K gameplay-tic step-count = **56.5
   fps 1-GPU**; the dense-proxy "misses 35" conclusion is reversed.

---

## 2. The sparse-kernel breakthrough — the crux of the whole result

**Source:** `CLEVER_MINFLOP_SPARSE_KERNEL.md`, agent `af70991c` (repo commit
`df94e392`).

Prior min-flop work measured the step on `CompactStepModel`: a **d=64 stack whose
15 layers are dense `torch.randn` GEMMs** (≈430,080 FLOP/lane-step). This is a
*timing proxy* — it realizes the FLOP a dense d=64 transformer would do, but it is
not the machine as built. The 253× "FLOP-inflation" that earlier work called
*architectural and unremovable* lives **entirely in the proxy's random weights**.

The machine as **built and verified byte-exact** (`clever_realtime_cells.py`, all
ops L∞ = 0) is a **d_model = 4 SPARSE datapath**:

| stage | real form | proxy pays |
|---|---|---|
| Q/K/V/O routing | 4×4 **identity** → a copy, **0 MAC** | 4·64² = 16,384 MAC/layer |
| ingest | place-value **weighted sum** (reduction) | dense GEMM |
| decode | per-digit **`torch.floor`** (O(1) diff-min argmax collapse) | radix-wide LUT |
| bitwise | 256-entry LUT **gather** (2-nonzero/row) | dense GEMM |
| memory | O(1) address **index** (direct-CAM) | dense GEMM |

A hand-fused kernel of **only the real nonzero multiply-adds** produces the SAME
per-step VM result. Measured (idle RTX A5000, warmup + sync, eager, work-bound):

| K | dense proxy µs/lane | sparse ns/lane | wall speedup | FLOP cut |
|---|--:|--:|--:|--:|
| 262144 | 0.1152 | 3.19 | 36.2× | 9557× |
| 1048576 | 0.1169 | 2.64 | 44.2× | 9557× |
| **4194304** | **0.1148** | **2.48** | **46.2×** | 9557× |

- **Byte-exact:** sparse kernel output == c4 ADD reference == the real `ArithCell`,
  L∞ = 0 (CPU and GPU).
- **The floor is memory-bound, not FLOP-bound.** FLOP is cut 9557× (430,080 → 45);
  wall-time 46×. The rest does not come back because the kernel is
  memory/launch-bound: 24 B/lane at ~660 GB/s HBM is a **~0.036 ns/lane** bandwidth
  floor. The FLOP floor was never binding; bandwidth is.

**Why this is the crux:** it retires the "being a transformer costs 253× FLOP,
unremovable" claim. The information in the machine is tiny; the dense proxy was
multiplying zeros. Once you stop timing the proxy, the min-flop's low nonzero count
*is* realizable as wall-time.

---

## 3. The integrated per-step — 18.6 ns/lane, single-stream, real Doom op-mix

**Source:** `CLEVER_MINFLOP_INTEGRATED_SPARSE.md`, agent `a46ad162` (repo commit
`7a17f622`).

The §2 kernel is the ADD op-class in isolation. The **definitive** single-stream
per-step is the whole integrated machine — neural one-hot dispatch + conditionally-run
sparse op-cells + O(1) direct-CAM memory + PC/SP/BP sequencer — fused into one step
and timed on a **real Doom opcode histogram** (eager, idle A5000, K = 262144):

| stage | ns/lane |
|---|--:|
| dispatch (SwiGLU point-indicator FFN decode + one-hot commit) | 3.75 |
| exec (sparse-ALU, conditional per-cell) | 12.77 |
| CAM-read (O(1) gather) | 0.17 |
| sequencer (PC/SP/BP add) | 2.65 |
| **integrated total** | **18.64 ns/lane = 0.01864 µs/step** |

- **Byte-exact:** ADD/SUB/AND/OR/XOR/MUL/DIV/MOD each == the c4 reference L∞ = 0;
  ADD matches the real `ArithCell`; dispatch one-hot byte-exact. Stable across two
  clean idle-card runs (18.64 / 18.78 ns/lane, within 1%); a contended ~66 ns/lane
  run was flagged and discarded.
- **Attribution:** the pure fused ADD alone is **3.58 ns/lane**. The extra ~9 ns in
  `exec` is the **conditional-sparsity dispatch overhead** (the `nonzero()` + indexed
  scatter that routes the ~4.5% rare-op lanes — bitwise/mul/div — to their cells).
  The bitwise 256-LUT gather is the one genuinely expensive cell (166 ns/lane) but
  touches only ~2% of lanes.
- **Binding floor: launch/issue-bound.** The 18.6 ns/lane is ~500× above the HBM
  floor (0.036 ns/lane) — the step is a batched elementwise chain with per-op
  index-gathers, **not** compute- or bandwidth-bound. A single fused step-kernel is
  the headroom lever, toward ~3.6–7 ns/lane. **This is a fusible tail, not a wall.**

This 18.6 ns/lane is **5.6× faster** than the best dense-proxy batched number
(0.1039 µs) and supersedes all prior per-step figures, which were proxy timings.

---

## 4. The neural runtime — a real transformer forward, no entanglement wall

**Sources:** `CLEVER_VM_RUNTIME_PHASE1.md` (Phase 1 sequencer, byte-exact) and its
P3 neural-dispatch extension, agent `a23b378b` (repo commit `83ec1ddf`);
`CLEVER_VM_FULLISA.md` (the full ISA assembled + bit-serial bitwise) and the 39-op
syscall machine, agent `a1b82f47` (repo commit `df79ea3b`).

- **Dispatch is a real transformer forward.** Opcode → one-hot via an fp32-exact
  equality indicator (the SwiGLU point-indicator FFN + softmax-gather commit); each
  register's next value is a one-hot-weighted sum of per-op candidates
  (`next_R = Σ_k onehot_k · cand_k`). Exactly-one-hot ⇒ collision-free by
  construction.
- **No entanglement wall.** The wide production VM spent its whole campaign fighting
  the OUTPUT/ALU-band self-reinforcement megaroot (per the memory notes) — a
  *feedback* pathology of a shared narrow residual band. The min-flop runtime keeps
  per-op candidates in **private lanes** and only entangles at the final commit
  reduction, which is exactly-one-hot. All 39 ops are one-hot-**separable**
  byte-exact — structurally different from the wide VM's feedback megaroot because
  the min-flop dispatch is **pure feed-forward**.
- **39-op BLOG_SPEC machine + syscalls.** The full ISA is assembled into a running
  fetch → decode → execute → update loop, byte-exact (L∞ = 0 on PC/SP/BP/AX + stack
  + memory at every step; 31/31 dispatch opcodes proven, a 50-step full-ISA program
  exercising 21 distinct ops). The 8 syscalls are done the BLOG_SPEC way:
  MALC/FREE/MSET/MCMP are **0-param bytecode subroutines**; OPEN/READ/CLOS/PRTF are
  **conversational neural / tool-call I/O**.
- **Bit-serial bitwise collapses the last big table.** The 16×16 nibble LUT
  (2,974 looped / 23,792 unrolled — the dominant non-arithmetic chunk) becomes an
  **8-nonzero** reused peel cell (radix-2, 32 bit-rounds), byte-exact vs
  `torch.bitwise_*` over 20k operands. The whole *assembled running machine* (op
  cells + sequencer/dispatch fabric + direct-CAM + framing) is **473 nonzero looped
  / 2,559 unrolled** — the honest count of a machine that actually runs the ISA.

---

## 5. Spec-verify single-stream — cleaner than the wide VM (no KV horizon)

**Source:** `CLEVER_MINFLOP_SPECVERIFY.md`, agent `a99d2933` (repo commit `ff31bab4`).

A single Doom game is ONE stream; run naively (batch 1) it pays the ~188 µs latency
of one tiny dim-64 forward (~1800× slower than the batched per-lane rate). The fix is
**spec-verify**, the wide VM's lever ported to the min-flop:

- A **perfect Rust c4 draft** materializes the whole step trace ahead of time (free
  relative to a forward). The transformer **verifies** K future steps of the *one*
  stream laid across the batch dimension in one batched forward, and **accepts** the
  byte-exact prefix up to the first mismatch. **Transformer-authoritative:** the
  model's decoded result is the answer; the draft is only a guess. A mis-drafted step
  is caught (re-run at the corrupted step) — **sound: never wrong, only slower.**
- **Why it is cleaner than the wide VM.** The wide VM's `verify_blocks` is *coupled*:
  every step-query attends (softmax1 + ALiBi KV cache) to all earlier frozen frames,
  so it carries a per-block KV cache + eviction and an O(K²) score matrix that caps K
  on VRAM. The min-flop step runs at **T = 1 with direct attention** (softmax over one
  position ⇒ o = v, no cross-position term); the cross-step memory is the **separate
  O(1) direct-CAM** read. So the K consecutive steps are **computationally
  independent forwards** — laying them across the batch is byte-identical to running
  them serially. **No KV cache, no eviction, no O(K²) matrix.**
- **Measured (free GPU, 100 iters):** at K = 8192 the effective single-stream
  per-step realizes the batched floor within 3%, **decode L∞ = 0 at every K** (the
  parallel batch produces byte-identically the same decoded registers as the serial
  stream), **1758× faster** than the naive batch-1 single stream. Dense-proxy
  single-stream figure was `0.107 µs`; the integrated sparse per-step (§3) is
  0.0186 µs.

### Memory at Doom heap scale — O(1) read, O(live-heap) VRAM

**Source:** agent `ad4bebb5` (repo commit `12659435`); `CLEVER_MINFLOP_SPECVERIFY.md` §5.

Every step also does an O(1) direct-CAM heap read (LI/register recall). Peak VRAM
scales with the spec-batch K, **not** with the heap depth S:

| K | S | peak VRAM (GB) | dense (K×S) store AVOIDED (GB) |
|--:|--:|--:|--:|
| 8192 | 262144 | 0.0289 | 8.6 |
| 65536 | 262144 | 0.1541 | 68.7 |

Doubling S (131072 → 262144) barely moves VRAM — the O(1)-per-lane property:
`VRAM = O(K·residual + one shared S-pool)`, not O(K·S). The avoided dense K×S store
reaches **68.7 GB** at Doom's 262K-entry per-lane heap — the O(S) materialization
that would OOM a 24 GB card; the direct-CAM's one-gathered-row-per-lane read never
pays it. So **VRAM is not the binding constraint**, and it is byte-exact vs an O(S)
reference at the 262K scale.

---

## 6. The fps that clears 35 — full-neural gameplay tic

**Sources:** integrated per-step from §3 (agent `a46ad162`); step-counts from the
neurality decompose (agent `a88cdd97`, `DOOM_FPS_NEURALITY_CURVE.md`) and the
structure-fold exhaustion (agent `ae893bdc`, `ce863bd`).

The gameplay tic on the transformer — the *whole* tic neural, **no render-native
hybrid split** — is **~950K steps** after folding the pixel-blit / byte-copy /
fixed-point-DIV loops to native render macro-ops (the same DRAWCOL/DRAWSPAN hybrid
the production track uses; this is a **step-count** fold, not a per-step change, and
it is *render*, not gameplay). At the measured 18.6 ns/lane (53.6M steps/s 1-GPU):

| fold | steps | **1-GPU fps** | **2-GPU fps** | clears 35? |
|---|--:|--:|--:|:--|
| render_reduced | 358,058 | 149.8 | 299.6 | ✔ |
| **full-neural gameplay tic** | ~950,000 | **56.5** | **112.9** | **✔** |
| + structure super-ops floor | 792,000 | **~68** | **~136** | **✔** |
| current_fold | 1,151,277 | 46.6 | 93.2 | ✔ |
| raw title-redraw | 6,889,264 | 7.8 | 15.6 | ✗ (render blit) |

- **The full-neural gameplay tic CLEARS 35 fps at 56.5 fps on ONE GPU** (112.9 on
  two). The dense-proxy conclusion — "full-neural misses 35" — is **reversed** by
  the real sparse datapath. There is no residual gap to close for the gameplay tic.
- **Structure folds are exhausted at 792K** (agent `ae893bdc`): after folding every
  legitimate render super-op, only ~3,654 steps/tic are irreducible per activation,
  and the whole-tic floor is 792K steps → ~68 fps 1-GPU / ~136 2-GPU.
- **The raw 6.9M title-redraw frame still misses at 7.8 fps 1-GPU** — that is the
  render blit, which the DRAWPATCH/render-macro fold reduces to the 358K
  render-reduced count. It is a *render* lever, not the gameplay tic.

### The neurality curve (context)

**Source:** `DOOM_FPS_NEURALITY_CURVE.md`, agent `a88cdd97`.

The fps-vs-neurality curve (measured on the CPU-only `c4vm32.py`, byte-exact frame,
no model load) locates the gameplay core: the **minimal neural set for gameplay** is
the game-sim (P_Ticker / thinkers / AI / physics) at **~62–68K steps**. At the
min-flop per-step this is **~138–151 fps 1-GPU** even taking the dense-proxy 0.107 µs
number — i.e. the hybrid (game-sim neural + renderer native) clears 35 by ~4× on one
GPU. The **full-neural** result in this doc is the *stronger* statement: the whole
gameplay tic (~950K, not just the ~62–68K game-sim core) runs neural and still clears
35 at the real sparse per-step.

---

## 7. The honest scorecard

The single source of truth for what is measured vs projected.

### MEASURED (idle RTX A5000, warmup + `torch.cuda.synchronize`, byte-exact gated)

| quantity | value | how |
|---|---|---|
| sparse ADD per-step (work-bound) | **2.48 ns/lane** | fused nonzero kernel, K = 4.2M |
| integrated sparse per-step (real Doom op-mix) | **18.64 ns/lane** | eager, K = 262144, single-stream spec-verify |
| dispatch / exec / CAM / sequencer split | 3.75 / 12.77 / 0.17 / 2.65 ns | per-stage attribution |
| dense-proxy per-step (superseded) | 0.1039 µs/lane | `CompactStepModel`, K = 8192 fused |
| sparse-vs-dense wall speedup | **46.2×** | 2.48 ns vs 0.1148 µs, K = 4.2M |
| FLOP cut | 9557× (430,080 → 45) | ADD op-class |
| byte-exactness | **L∞ = 0** | every op vs c4 ref; parallel-batch == serial-stream decode |
| fp64-tensor creations in 39-op runtime | **0** | fp64 tripwire, whole-program |
| spec-verify effective single-stream | realizes batched floor within 3% | K = 8192, decode L∞ = 0 |
| memory read | O(1), S-independent | direct-CAM, 0.17 ns/lane; 68.7 GB dense store avoided at 262K |
| gameplay-tic step-count | ~950K (super-op floor 792K) | render-macro fold + structure-fold exhaustion |
| render-reduced step-count | 358,058 | measured on byte-exact c4vm frame |

### PROJECTED (measured per-step × measured/decomposed step-count)

| quantity | value | basis |
|---|---|---|
| full-neural gameplay tic, 1-GPU | **56.5 fps** | 18.6 ns/lane × ~950K steps |
| full-neural gameplay tic, 2-GPU | **112.9 fps** | 2× the 1-GPU throughput |
| + structure super-op floor, 1-GPU / 2-GPU | **~68 / ~136 fps** | 18.6 ns/lane × 792K steps |
| render-reduced, 1-GPU / 2-GPU | 149.8 / 299.6 fps | 18.6 ns/lane × 358K steps |

**Projection discipline:** every fps figure is `per-step × step-count` where each
factor is measured separately (per-step on the GPU; step-count on the byte-exact
c4vm frame + the render/structure fold decompose). The **2-GPU** column is a clean 2×
of the 1-GPU throughput; real concurrent 2-device runs elsewhere measured ~1.9×, so
the 2-GPU numbers are marginally optimistic. No end-to-end wall-clock of the whole
neural Doom frame at production step-count has been captured yet (see §8).

---

## 8. Pending confirmations (in-progress, do not over-claim)

These are the open items that would upgrade specific numbers from
projected/measured-in-part to fully sustained. They are **in progress**, not landed:

- **Sustained wall-clock** (agent `af38c617`) — an end-to-end wall-clock of the whole
  neural Doom gameplay frame at production step-count, to confirm the
  per-step × step-count projection holds sustained (no per-frame overhead the
  batched per-step timing misses).
- **Adversarial replication** (agent `a2720b70`) — independent re-run of the sparse
  per-step and byte-exactness on a fresh checkout / uncontended card, to rule out any
  proxy or measurement artifact in the 18.6 ns/lane and 46× figures.
- **Fused-kernel headroom** (agent `aa14c771`) — realizing the single fused
  step-kernel that §3 identifies as the headroom lever (toward ~3.6–7 ns/lane from
  the current launch-bound 18.6), to confirm the launch tail is fusible as claimed.
- **Worst-case-tic floor** (agent `aa1bdca2`) — the fps on the *heaviest* gameplay
  tic (not the steady/average tic), to bound the realtime floor under worst-case game
  state rather than the representative op-mix.

Until these land, the scorecard (§7) is the authoritative statement: measured
per-step + byte-exactness + step-counts; projected fps as their product.

---

## 9. Byte-exact caveats — stated explicitly

- **Every op is L∞ = 0**, but the *unit* of the guarantee is the VM state trace
  (PC/SP/BP/AX + stack + heap + every touched memory cell) per step, verified against
  the c4 reference and, for spec-verify, the parallel-batch-vs-serial-stream decode.
- **fp32, zero fp64.** The address/pointer/memory datapath is 16-bit limbs (two
  halves < 2¹⁶ each), so no fp32 scalar exceeds 2²⁴; an fp64 tripwire records 0 fp64
  tensors over the whole 39-op runtime. The 46× fp64 penalty is compute-bound (matmul)
  and fully avoided (`CLEVER_MINFLOP_FP32_RUNTIME.md`, agent `a73202bc`, commit
  `491e268b`). Rare MUL whole-product / DIV chains use a limb form (col-acc < 2²⁴),
  also fp32-exact.
- **The fps is a projection** (per-step × step-count), not a sustained wall-clock —
  see §7 and the pending §8 sustained-wall-clock item.
- **The 2-GPU figures are 2×** the measured 1-GPU throughput; real concurrent runs
  measured ~1.9×.
- **Varying spec-length gives no benefit** above K ~ 960 (agent `a141950f`): the cost
  curve is flat once occupancy fills; the real lever is **draft accuracy** (a perfect
  Rust draft), not a longer spec window. So the fps is not gated on an unrealistically
  large spec batch.
- **Separate artifact.** The min-flop VM is a **research** VM, entirely off the model
  build path. The production golden `174ece66` (the wide production VM) is a
  **different** artifact and is unchanged by all of this work — verified before and
  after every landed step (`CUDA_VISIBLE_DEVICES="" python -m c4_min._fingerprint_build`
  = `174ece66…` unchanged).

---

## 10. Landed-result index (commit + agent)

All byte-exact (L∞ = 0), golden `174ece66` preserved, off the build path. Agent id is
the working-tree pair id; the repo commit (where distinct) is in parentheses.

| result | agent | repo commit | doc |
|---|---|---|---|
| ★ Sparse-kernel breakthrough (46×, memory-bound floor) | `af70991c` | `df94e392` | `CLEVER_MINFLOP_SPARSE_KERNEL.md` |
| ★ Integrated sparse per-step (18.6 ns/lane, real op-mix) | `a46ad162` | `7a17f622` | `CLEVER_MINFLOP_INTEGRATED_SPARSE.md` |
| fp32-limb runtime, zero fp64 | `a73202bc` | `491e268b` | `CLEVER_MINFLOP_FP32_RUNTIME.md` |
| Neural runtime, no entanglement wall | `a23b378b` | `83ec1ddf` | `CLEVER_VM_RUNTIME_PHASE1.md` (P3) |
| 39-op BLOG_SPEC machine + syscalls | `a1b82f47` | `df79ea3b` | `CLEVER_VM_FULLISA.md` |
| Runs real Doom code (`P_AproxDistance`) | `a6fe3e3c` | `12d0362e` | `CLEVER_VM_FULLISA.md` / subroutine |
| Spec-verify single-stream (no KV horizon) | `a99d2933` | `ff31bab4` | `CLEVER_MINFLOP_SPECVERIFY.md` |
| Memory O(1) read, O(live-heap) VRAM, 262K | `ad4bebb5` | `12659435` | `CLEVER_MINFLOP_SPECVERIFY.md` §5 |
| Neurality curve (hybrid 138 fps @ dense-proxy) | `a88cdd97` | — | `DOOM_FPS_NEURALITY_CURVE.md` |
| Structure folds exhausted (792K floor) | `ae893bdc` | `ce863bd` | (fold decompose) |
| Varying spec-length no benefit above K~960 | `a141950f` | — | `CLEVER_MINFLOP_ADAPTIVE_SPECLEN.md` |
| **Pending — sustained wall-clock** | `af38c617` | in-progress | — |
| **Pending — adversarial replication** | `a2720b70` | in-progress | — |
| **Pending — fused-kernel headroom** | `aa14c771` | in-progress | — |
| **Pending — worst-case-tic floor** | `aa1bdca2` | in-progress | — |

---

## 11. One-line summary

The min-flop clever transformer VM's ~100×-off-realtime figure was a dense-random
timing proxy; the **real sparse datapath is 46× faster** (memory-bound floor), and a
**full-neural, byte-exact Doom gameplay tic clears 35 fps at ~56.5 fps on one GPU
(~68 with the structure super-op fold, ~113–136 on two)** — dispatched as a real
transformer forward with no entanglement wall, verified single-stream with no
KV-horizon, in FP32 with zero fp64, on real Doom code. The wall is now launch-bound
(fusible), not FLOP-bound. Production golden `174ece66` untouched — the min-flop is a
research VM off the build path.
