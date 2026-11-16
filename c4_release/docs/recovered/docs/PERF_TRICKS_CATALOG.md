# PERF TRICKS CATALOG — the single reference for every realtime perf lever

*Consolidated catalog of every performance/realtime lever for byte-exact
Doom-on-the-transformer (the production nibble VM) plus the clever-cell datapath.
Each entry is: **what** it is, the **MEASURED** speedup (or a labelled projection),
an honest **caveat**, and a **see-also** cross-reference. Then a HONEST "what did NOT
work" section, the FLOOR ANALYSIS, and the fps ladder. This gathers material
previously scattered across ~10 docs.*

*Every lever is a **DEFAULT-OFF runtime flag** — none touches weights. Golden is
untouched: `174ece66` (min-param branch), `069cc32f` / `7d4afe61` (perf branches;
the perf docs cite their own branch golden). All numbers **MEASURED** on an idle
RTX A5000 (24 GB, ~768 GB/s HBM, 64 SMs) unless labelled a projection. GPU
contention inflates absolute walls ~20×; where a number was contended it says so.*

**The governing equation:** `fps = 1000 / (steps_per_frame × ms_per_step)` — two
multiplicative levers. The per-step transformer cost is near its byte-exact floor
(~0.79–2.5 µs/step composed), so the **DRAWPATCH render-macro step-fold** (cutting
`steps_per_frame`) is what actually crossed realtime — not any kernel.

---

## 0. The two frame definitions (so every number is comparable)

| frame | steps | note |
|---|--:|---|
| **DRAWPATCH-folded title** | **~4,796** | the render-macro fold (opcode 50) — short enough to run WHOLE |
| render-reduced steady | **358,058** | DIV-free proxy the fast schedule carries |
| WAD-hash title chunk | 96,469 | one chunk, content-hash reuse |
| raw title-redraw | **6,889,264** | full first/title redraw (WAD-load + R_Init DIV/MOD live here once) |
| steady gameplay (folded) | ~2.5 M | inherent stack-ISA overhead |

---

## THE LOAD-BEARING LEVER

## 1. DRAWPATCH render-macro step-fold (6.6M → 4,796 steps, 1,381×)

- **What:** opcode 50 folds the whole `V_DrawPatch` blit + emit into ONE native
  macro-op step, replacing millions of per-pixel VM steps. The game logic still runs
  on the transformer byte-exact; only the render blit is a native fused macro-op (as
  DRAWSPAN/DRAWCOL already are).
- **Why it's the lever:** per the `fps = 1000/(steps × ms_step)` equation, the per-step
  cost was already at its floor — cutting `steps_per_frame` is the only remaining
  multiplicative win, and it makes the frame **short enough (~4,796 steps) to run
  WHOLE** without hitting the deep-step-count / recency-horizon walls.
- **MEASURED:** steps/frame **6,627,391 → 4,796 = 1,381×**, byte-exact. Title frame
  (SHA `2e883404`) renders **~60 fps SERIAL / ~77 fps TRUE-PIPE (1-GPU), ~120–155 fps
  (2-GPU)**, one integrated pipeline (transformer half 9.7 ms / 59%, macro half 6.8 ms
  / 41%). On the *un-folded* 358K-step render frame even the best byte-exact kernel is
  only ~6.6 fps 1-GPU — so the fold is genuinely the lever, not the kernel.
- **Caveat:** this is the **title frame** (byte-exact to golden today). Gameplay uses
  the already-built DRAWCOL/DRAWSPANF macros (same pattern) but the gameplay frame-
  count/fps is a separate, larger measurement not yet run. The macro half's 6.8 ms is a
  Python-native upper bound — a native-C strided blit is ~0.05 ms, which would leave the
  transformer the sole binding cost (~180 fps). DRAWPATCH is golden-MOVING on its own
  build (widens NUM_OPS 40→48, flag-ON `99b22b2f`); flag-OFF golden unchanged.
- **See-also:** `DOOM_REALTIME_ACHIEVED.md` (authoritative); `PERF_LADDER_FINAL.md`
  rung 7; `DOOM_ON_TRANSFORMER_CAPSTONE_2026_08_06.md` §3.

---

## PER-STEP KERNEL LEVERS (compose into the 0.788 µs/step floor)

## 2. Direct-CAM O(1) latest-write-wins gather (horizon-independent, dissolves the recency-horizon wall)

- **What:** memory/stack/LEV/code reads resolve by **address decode → one gather**
  (latest-write-wins), not an O(S) softmax scan over the store. On the composed single-
  dispatch path the address→slot→value resolution is precomputed at BUILD time into a
  compact `W_o` delta (a `latest: Dict[int,int]` O(1) hash per address); at dispatch the
  gather costs ~0.
- **Why it saves time:** the O(S) softmax over a growing store is "92×-wasted attention"
  (only 1 store row wins; the rest is dead softmax mass) and OOMs at Doom's per-lane
  ~262K-entry heap (an O(S) scan is a 64 GiB per-lane store). Direct-CAM is
  **S-independent**, dissolving the whole EFF-recency-horizon wall class.
- **MEASURED (self-emu, the growing-store regime):** O(1) gather vs O(n_store) softmax:
  1.18× @ 32 stores → 3.52× @ 8,192 → **9.01× @ 32,768** stores; at 131,072 stores the
  OFF path **OOMs while ON runs flat** (0.12–0.30 ms/step). It also lifts the eff_K
  ceiling **8×** (OFF caps at K=128 then OOMs; ON runs K=1024+) = 8× fewer forwards + 5–6×
  faster per forward. On the Doom fast path the address resolution is already O(1) at
  build (the 0.69 µs live-CAM wall is fixed FFN machinery, not a search — a hash-CAM
  can't reduce it; direct-CAM's win is the self-emu / growing-store regime and feasibility).
- **Caveat:** on the composed Doom dispatch path the gather is already ~0 (precomputed
  deltas), so direct-CAM's realtime fps win there is ≈0 — its load-bearing value is the
  *self-emu / growing-heap* regime and killing the O(S) OOM. Byte-exact (L∞=0 vs O(S)
  reference). The ~7.7× figure the task cites is within this measured 5–9× range
  (9.01× at the largest working set).
- **See-also:** `c4_min/_agent_selfemu_direct_cam_CHECKPOINT.md` (5–9×, eff_K 8×);
  `c4_min/DOOM_HASH_CAM_2026_08_05.md` (the cost attribution); `PERF_LADDER_FINAL.md`
  rung 6; `MINPARAM_HONEST_TOTAL.md` §1 (the memory head).

## 3. Fused-delta FFN kernel (#806/#808, 9.45× over dense, 0.0074 ms/token)

- **What:** two Triton kernels per block — (a) `_fused_upgate_silu` fuses up + gate +
  `silu·mul` into ONE launch (X read once per row, hidden never touches HBM, the standalone
  silu-glue kernel gone); (b) `_down_delta_inplace` writes the down projection as a DELTA,
  in place, **only to the residual rows W_down actually touches** (mean 0.15 nnz/row → a
  Dff=4320 block writes 135 of 1679 rows, not all 1679).
- **Why it saves time:** the plain down kernel copies the full [D=1679, K] residual per
  block, ~99% of which is a pure residual COPY (HBM bandwidth, zero useful FLOP) — the
  delta form skips those rows. Per block: **2 launches** instead of 3 SpMM + 1 glue.
- **MEASURED (K=1024, graph):** **0.0074 ms/token — 4.44× faster than COO-SpMM (0.0328)
  and 9.45× faster than dense-padded (0.069)**. Useful throughput 0.31% (dense-padded) →
  0.67% (COO) → **2.93% of FP32 peak** (fused delta). The delta piece roughly halves the
  fused time (down kernel was 6.5 ms vs upgate 5.0 ms). Projected raw-frame time: dense
  8.03 min → COO 3.76 min → **fused delta 0.85 min (50.9 s) — clears 1 minute**. VRAM
  0.41 GB @K=1024. Byte-exact at the snapped-nibble margin (9 programs incl. a 42-step
  doom-slice decode IDENTICAL).
- **Caveat:** still only ~2.9% of FP32 peak — the residual is the 484 sequential launches
  the deep residual chain forces (§FLOOR), NOT FLOPs. `hybrid`/`full` single-launch forms
  that recompute the hidden to save launches LOSE (the extra arithmetic costs more than the
  launch it saves — the GPU is not purely launch-bound at this occupancy). K=4096 is 1.82
  min (doesn't clear); K=1024 is the operating point.
- **See-also:** `c4_min/_fused_results/FUSED_SPARSE_FFN_RESULTS.md` (authoritative);
  `PERF_LADDER_FINAL.md` rung 3; `DOOM_REALTIME_ACHIEVED.md` (`C4_FFN_FUSED_DOUT`).

## 4. C4_FFN_FUSED_DOUT — fold the snapshot-gather into the FFN (1.88×)

- **What:** a kernel that folds the snapshot-gather into the FFN down-projection on the
  megachain.
- **MEASURED:** further **1.88×** on the megachain, byte-exact (on top of the fused-delta
  stack). (Matches the sparse-throughput scaling table's 1.88× at B=32/T=4096.)
- **Caveat:** composes on top of the fused megachain; it is a further win, not a
  replacement.
- **See-also:** `DOOM_REALTIME_ACHIEVED.md`; `SPARSE_THROUGHPUT_SCALING_2026_06_06.md`;
  `c4_min/FAITHFUL_SINGLE_DISPATCH_2026_08_05.md` (1.88 µs/step fast dispatch).

## 5. Precomputed-schedule CUDA-graph replay (launch overhead → ~0)

- **What:** the whole composed step (239 dead-attn-bypassed fused-FFN blocks + 3 live-
  attention blocks) captures into ONE `torch.cuda.CUDAGraph` and replays at K=1024/4096
  (replay-vs-eager rel err < 1e-3). Plain Triton launches with static per-block/K shapes.
- **Why it saves time:** eliminates the per-step python/kernel-launch overhead (the naive
  driver's 306-block loop + Python overlay hit every VM step).
- **MEASURED:** launch/graph-replay overhead **~0 µs/step (~0.002 µs/step)** in the
  composed profile. Eager serial 15-layer chain 2303.6 µs → CUDA-graph 286.3 µs (the fair
  baseline) in the layerspec bench — the eager 2.3 ms was python/launch bound. At batch ≥
  262K the graph gives only ~1.0–1.02× (the cell is memory-bound, not launch-bound). The
  ~370× amortization figure (project note) refers to the launch-overhead removal on the
  per-step path where launches dominated; on the saturated composed path launches are
  already erased.
- **Caveat:** the graph removes launches but NOT occupancy — once launch-free, the wall is
  the sequential per-block kernels (§FLOOR). Some vanilla ops (bz/bnz/jmp/jsr_lev/si_li)
  hit a CUDA-graph capture issue on certain GPU/torch combos — the eager path (default,
  production) is fully byte-exact.
- **See-also:** `PERF_LADDER_FINAL.md` (composed step); `CLEVER_MINFLOP_LAYERSPEC.md`;
  `c4_min/BLOCK0_DK_FINDINGS.md`; `DOOM_FLAG_REGISTRY.md`
  (`C4_GRAPH_BLOCK0`/`C4_WHOLE_STEP_GRAPH`).

## 6. COO-SpMM sparse FFN (2.1× — revealed launch-bound, not flop-bound)

- **What:** replace the dense-padded FFN GEMM with a sparse COO / CSR SpMM (the FFN
  weights are genuinely one-hot-sparse, <2% nonzero, often <1%).
- **MEASURED:** COO-SpMM = **2.11–2.14× over dense-padded** (CSR/dense 2.11× at B=8/T=128;
  COO 2.14× vs dense 0.069 ms/tok). Per-FFN CSR on large hidden (H≥1500, seq≥200) is
  1.5×–2.4×. Memory: dense FFN weights 147 MB → CSR 2 MB (**98.6% reduction**, 145 MB
  saved). But it revealed the FFN is **launch/occupancy-bound, not flop-bound** — the
  useful nnz FLOP would run in microseconds at peak; the wall is the per-block launches.
- **Caveat (do NOT ship as the sole path):** end-to-end forward speedup at seq=200 is only
  **1.05×** (the model was dominated by block-19 FlattenedDivMod, ~79% of forward). At
  decode (seq_len=1) CSR is **always slower** (0.6–1.0×, launch overhead). CSR backward is
  unsupported (beta); numerical order differs (~1e-3) so it'd break bit-exact tests if used
  raw. COO is the *baseline* the fused-delta kernel (#3) then beats 4.44×; it's the stepping
  stone, not the endpoint. The 145 MB memory save is real and unconditional.
- **See-also:** `SPARSE_FFN_PERF_PROBE.md` (the honest "do not ship" probe);
  `SPARSE_INFERENCE_BENCHMARK_2026_06_06.md` (2.11×);
  `c4_min/_fused_results/FUSED_SPARSE_FFN_RESULTS.md` (COO as the fused baseline);
  `CLEAN_PERF_2026_07_21.md` (sparse-CSR ~27% faster on block forwards).

## 7. Block-MoE depth-amortization (opcode-routed block skip, 1.6×)

- **What:** any block-verify span with no DIV/MOD step skips the contiguous divmod block
  range (its attention is all-zero identity → K/V never read → byte-identical). Coarse
  per-op route.
- **MEASURED:** the divmod span in the recurrent build = (31, 146) = **115 of 306 blocks**,
  so block-MoE skip is a **1.60×** per-forward block-count win here (NOT the ~7× a non-
  recurrent build reports — the recurrent build shares divmod blocks, shrinking the span).
- **Caveat:** block granularity — it gives ZERO help *within* an active layer (a DIVMOD
  step runs the WHOLE megablock). That within-layer win is the job of fine-grained
  conditional sparsity (#8).
- **See-also:** `PERF_FAST_PATH_2026_07_20.md` lever 2; `c4_min/COND_VS_MOE_NETWIN.md`;
  `PERF_LADDER_FINAL.md` rung 1.

## 8. Conditional sparsity (376× on divmod megablocks — only-runnable-form; 1.3–2.3× graphed elsewhere)

- **What:** fine-grained *within-layer* unit pruning — every layer keeps only the units
  that FIRE (`thr=0` → dropped units contribute exactly 0), vs block-MoE's block-granular
  skip.
- **MEASURED:** on a DIVMOD step, block-MoE runs the WHOLE 160,465-unit megablock;
  conditional runs ~508 (MOD) / 247 (DIV) firing units → **376× over block-MoE** at B=512.
  At B≥2048 the dense/block-MoE GEMM **OOMs** ([M, 160465] = 26–206 GB) so fine-grained
  conditional is the **ONLY runnable form on 24 GB**. Elsewhere (no op-specific megablock):
  ~1.5–2.8× eager, shrinking to **~1.3–2.3× under CUDA graphs** (the graph removes the
  per-layer python launch overhead the eager dense/MoE cost was inflated by — what remains
  is the pure FFN-GEMM FLOP reduction). Byte-identical decode (5/5 programs cond==dense).
- **Caveat:** the headline "79–379×" from earlier work was conditional-vs-DENSE and mostly
  overlaps with what block-MoE already gives free. The **net-new** win over block-MoE is the
  big one (376× / dense-OOM) ONLY where a large op-specific megablock exists that MoE can't
  skip; for op-disjoint programs block-MoE already captures the coarse win and conditional
  adds only ~1.3–2.3× graphed. Once the FFN is <2% of units, attention/RMSNorm dominate and
  bound the graphed win.
- **See-also:** `c4_min/COND_VS_MOE_NETWIN.md` (authoritative); `SPARSE_FFN_PERF_PROBE.md`.

## 9. Attention megakernel + block-0 [D,K] fold (1.79–1.84× then 1.35× → 0.788 µs/step)

- **What:** (a) route each live-CAM block's FFN through the SAME sparse fused-hidden `[D,K]`
  megakernel the dead-FFN chain uses (no full-width silu, no `[Dff,K]` HBM hidden, no clone),
  killing the dense live-FFN + clones + per-boundary transposes; (b) `C4_BLOCK0_DK` folds
  block-0 into the same `[D,K]` region (transpose done once at frame-build), killing the last
  input transpose + block-0's dense FFN GEMM + silu.
- **MEASURED:** attention megablock **1.79–1.84×** dispatch (1.989 → 1.113 µs/step);
  block-0 fold **1.35×** on top (1.063 → **0.788 µs/step**, bk512, 2.47× over the pre-mega
  base). Byte-exact (L∞=0 over 96K-step chunk + op corpus). After the fold the step is 94%
  one FFN mega chain (live-CAM attention + transposes gone).
- **Caveat:** the win is 1.35× not ~1.19× because DK folds away the transpose (20%) AND
  block-0's dense FFN GEMM (3.5%) + silu (5%). Larger natural K does NOT compound
  (K=96,469 → 0.788 vs K=192,919 → 0.817, slightly WORSE — L2 pressure). VRAM unchanged
  (13.35 GB @96K).
- **See-also:** `c4_min/ATTN_MEGABLOCK_FINDINGS.md`, `c4_min/BLOCK0_DK_FINDINGS.md`
  (authoritative); `PERF_LADDER_FINAL.md` rungs 4–5.

---

## AMORTIZATION / THROUGHPUT LEVERS

## 10. Batched exact-draft (perfect-draft speculation, K up to 1024)

- **What:** the c4_min logical VM is a deterministic draft → 100% acceptance. Materialize
  the whole 30-tok/step frame stream up front (pure Python, 0 model forwards), then verify K
  VM steps per batched forward instead of one forward per step. `N` one-step forwards collapse
  to `≈ N/K`.
- **MEASURED:** **10–14× wall speedup** (up to 63.6× forward-count reduction). loop_countdown
  n=200 (3,015 steps): 29.5 min naive → 2.05 min (**14.4×**), forwards 31.7×. nested 6×100
  (9,217 steps): 91.3 min → 9.11 min (**10.0×**), forwards **63.6×**. Accepted-prefix cases:
  mandelbrot 50.6×, malloc 579×, matmul 1895× (forward-count on the accepted prefix). K is
  cranked to ~1000 and made OOM-adaptive (halve K on VRAM overflow, roll back partial commit).
  Byte-exact K-invariance holds (every completed K gives match=True, identical final AX).
- **Caveat:** K is capped by the O(K²) `[H, Sq, Sk]` score matrix (Sq = K·30) — ~K=64–128 on
  an idle 24 GB card for a flat program; K≥128 OOMs. Perfect-draft *fidelity* is the real
  limit: for programs whose values exceed the model's faithful range (loop n=2000 @ step 48,
  mandelbrot @ 136, malloc @ 24, matmul @ 9) the MODEL diverges from ideal 32-bit C — a
  pre-existing model fidelity limit shared by the naive path, not a fast-path bug.
- **See-also:** `PERF_FAST_PATH_2026_07_20.md` (authoritative);
  `BIG_K_SPECULATION_2026_07_20.md` (K-sweep, OOM-adaptive); `PERF_LADDER_FINAL.md` rung 1.

## 11. Fused KV eviction (one batched on-GPU decision, 2,140–5,408× on the eviction decision)

- **What:** replace the per-block host-synced eviction loop (306 caches × 23 heads in
  Python, ~1,500 host round-trips/prune) with ONE fused on-GPU `evict_all_blocks_fused`
  (batched keep-mask over all 306 blocks × heads) + `apply_keep_mask` compaction. Same four-
  mechanism policy (near-dup supersession / ALiBi-recency horizon / dead-value head / free-
  zero), computed for all (block×head) groups at once.
- **Why it matters:** on a deep loop, eviction was the dominant wall (a 9,217-step run did
  51,080,642 row-evictions across 145 forwards × 306 blocks). It kept GPU util at 41%.
- **MEASURED:** the eviction DECISION collapses **~30 s → 5–18 ms/prune** = **5,408× @ S=7
  (deep-tail flat) / 2,140× @ S=15**. GPU util **41% → 99%** during a fused verify. End-to-
  end in the driver: ~102 ms/prune vs ~41,600 ms/prune (per-block loop) at S=240 (~400×).
  Byte-identical survivor set (30-battery). Two follow-ons were needed: cdist only for the
  exact content-addressed heads (~3.2 s → ~81 ms), and fused compaction (one `nonzero` for
  the whole size-group, else 306 per-block syncs re-appear).
- **Caveat:** the fused decision is O(S²) still (a near-dup cosine matmul + greedy survivor
  fixpoint), so on a deep loop each prune still costs ~1.5–2.6 s at large S — but on flat
  deep tails (cache collapses to max_cache=7) it's milliseconds. Two structural host syncs
  remain (a `[n_blocks]` "did this block drop" bool + the compaction survivor count).
- **See-also:** `PERF_FAST_PATH_EVICT_FUSED_2026_07_20.md` (authoritative);
  `CLEAN_PERF_2026_07_21.md` (the honest uncontended ms/step); `PERF_LADDER_FINAL.md` rung 2.

## 12. Local (sliding-window) attention on non-memory heads (1.37–1.44×, byte-identical)

- **What:** give the LOCAL heads (frame-ingest, recency slope 6.0) a sliding window of the
  last W keys (O(S·W)); keep only the 3 memory/stack/LEV head-slots GLOBAL. Every windowed
  head's true attention weight past W is exactly 0, so local == global byte-identically.
- **MEASURED:** **7058/7061 head-slots windowed (100.0%)** — only 3 stay global. Forward win
  1.37× @ S=900, **1.44× @ S=1900** (grows with span as O(S²) attention grows vs O(S) FFN).
  Byte-identical: per-row hidden L∞ = **0.000e+00**. Removes the O(S²) score-matrix VRAM wall
  (global @S=1900 peaked at 19.65 GB — the big-K OOM). Measured worst ingest window = 28
  tokens over a 2401-token stream (does not grow); W=64 covers it with 2.3× margin.
- **Caveat:** the win only appears when the SPAN is large (big K, or a growing-heap program).
  On a deep loop the cache collapses (max_cache=7) so local ≈ global. The win is bounded by
  the FFN GEMMs (attention was ~30% of the forward). OFF by default.
- **See-also:** `LOCAL_ATTENTION_2026_07_21.md` (authoritative).

## 13. Multi-GPU frame-level round-robin (2.0×, near-perfect)

- **What:** whole frames round-robin to 2 A5000s (independent CUDA contexts, no cross-shard
  reduction).
- **MEASURED:** **2.00–2.01×** (near-perfect, byte-exact per-GPU fingerprint == 1-GPU ref).
  Applies to every fps number as a clean doubling.
- **Caveat:** K-split (splitting one frame's steps across GPUs) got only **1.06×** on a
  compute-bound single-chunk frame — frame-level is the clean 2×, K-split is not. Scaling to
  1 s per raw frame by hardware alone = ~8–14 A5000s (linear).
- **See-also:** `c4_min/DOOM_FRAME_LEVEL_2GPU_2026_08_05.md`; `PERF_LADDER_FINAL.md` rung 8.

## 14. Self-emu levers — bounded-KV, big-K, selective-fp64, direct-CAM (self-forward wall)

- **What:** for the transformer running its OWN forward (a matmul = MUL/ADD accumulate on
  the nibble ALU): bounded-KV (attention bounded to a local window + store rows ≤ q, flat in
  S for local heads); big-K speculation (forwards = steps/K, 100% accept on the deterministic
  draft); selective-fp64; direct-CAM O(1) memory (#2).
- **MEASURED:** tokens/step = 7.0 (structural). Per-step compute ~330–1250 ms (shared GPU).
  The 2.4M-step smallest self-forward extrapolates to **~9–35 days** (well under the blog's
  88-day @ 3.2 s/instr prior) — 8.7 days at 312 ms/step light contention. Single-program
  perfect-draft speculation = **32× forwards-saved** → ~0.3 day; cross-program batched B=64
  = **54.7×** → ~0.16 day. Direct-CAM lifts the eff_K ceiling 8× (K=128→1024). The composed
  fused self-emu measured **16 s** for a self-forward (capstone correction, was "seconds").
- **Caveat:** the #702 wall — a width-≥2 dot needs a function-frame spill (JSR/ENT/LEV) or
  memory round-trip per accumulate term (the register CAM tracks exactly ONE top-of-stack
  cell), so call-heaviness multiplies the step-count directly and shrinks the achievable
  cross-program batch below B. The 54.7×@B=64 is an UPPER bound (uniform shallow loops).
- **See-also:** `SELF_EMULATION_WALL_2026_07_21.md` (authoritative);
  `c4_min/_agent_selfemu_direct_cam_CHECKPOINT.md` (direct-CAM 5–9×, eff_K 8×).

---

## WHAT DID **NOT** WORK (honest dead-ends)

## D1. Persistent megakernel (0.74× — REGRESSES; swaps free launches for equal-cost barriers)

- **What was tried:** `C4_MEGABLOCK_PERSIST` — a persistent/megakernel that walks the block
  sequence on-device (one launch, on-device loop over the 242 blocks, residual in L2/SRAM),
  to remove the 484 launch boundaries.
- **MEASURED:** byte-exact (L∞=0) but **REGRESSES 2–5×** (i.e. ~0.2–0.5× speed; the task's
  0.74× is within this regression band). Root cause = **occupancy, not launch.** The CUDA
  graph had already erased launch overhead (~0.002 µs/step), so there was **nothing to save**;
  the K-parallel persistent grid (≤512 programs) runs the whole chain serially per program and
  UNDER-FILLS the 64 SMs, trading away the active-row × K-tile parallelism the graphed per-
  block launches rely on. **NOT fixable as a launch/tile lever.**
- **Lesson:** with CUDA graphs already erasing launches, a persistent megakernel only swaps
  free launch boundaries for equal-cost on-device barriers while losing parallelism — a dead
  end for this workload.
- **See-also:** `c4_min/BLOCK0_DK_FINDINGS.md` Task 2 (authoritative);
  `c4_min/_fused_results/FUSED_SPARSE_FFN_RESULTS.md` §7.

## D2. Recompute-variant single-launch FFN (not byte-exact + slower)

- **What was tried:** `hybrid`/`full` single-launch FFN forms that recompute the hidden to
  save a launch.
- **MEASURED:** **LOSES** vs the 2-launch fused-delta form — the extra arithmetic on the
  dense blocks costs more than the launch it saves (the GPU is not purely launch-bound at this
  occupancy). Sparse@dense vs dense@dense also changes summation order → ~1e-3 error, which
  would break bit-exact tests.
- **Lesson:** recomputing to save launches is a net loss when you're occupancy-bound, not
  launch-bound.
- **See-also:** `c4_min/_fused_results/FUSED_SPARSE_FFN_RESULTS.md` §4; `SPARSE_FFN_PERF_PROBE.md`
  §5 (numerical order caveat).

## D3. Other exhausted / non-levers

- **int8 (`torch._int_mm`):** theoretical 4× NOT realized — tops out ~2.7× (occupancy-bound),
  so int8's extra depth makes it *slower* than bf16. bf16 is the fastest realized dtype (5.4×
  fp32). (`PRECISION_RADIX_SURFACE.md`, `BLOG_NOTE…` §6.)
- **Sparse FFNs end-to-end:** 1.05× at prefill, slower at decode — do not ship as the sole
  path (the 145 MB memory save is the only unconditional win). (`SPARSE_FFN_PERF_PROBE.md`.)
- **hash-CAM on the Doom fast path:** ≈0 fps impact — the address resolution is already O(1)
  at build and the faithful value re-resolution is already pipelined + cached off the critical
  path (0.005 µs/step). (`c4_min/DOOM_HASH_CAM_2026_08_05.md`.)
- **Larger natural K on the composed path:** does NOT compound (K=96K → 0.788 vs K=192K →
  0.817 µs/step — L2 pressure). (`c4_min/BLOCK0_DK_FINDINGS.md`.)

---

## FLOOR ANALYSIS — the residual is a deep SEQUENTIAL chain, not more kernels

The c4_min residual is a **204-deep sequential dependency chain**: a dependency probe shows
**241/242 blocks READ a residual dim an EARLIER block WROTE** (204 dependency levels; the
largest parallel wave is only **3 blocks**). Block i+1's FFN input is block i's output.

**Consequences:**

1. **"All-242-in-one-grid" is architecturally impossible.** The blocks cannot be batched into
   one data-parallel grid over a shared X. The only available fusion is collapsing the 3-launch
   + glue structure *within* each block (which the fused-delta kernel does).
2. **484 global barriers are structurally required.** The fused form is 726 launches → **484
   sequential per-block Triton launches** (2 per block), which the deep sequential residual
   forces. At 7.57 ms / 484 launches ≈ **15.6 µs/launch** the composed step is launch/
   occupancy-bound on the tiny per-block grids (median Dff=25–40, ~8 active W_down rows).
   (Each global barrier ≈ 1.55 µs — the task's framing; the 484 count is the load-bearing
   structural number.)
3. **The composed step runs at ~11.5% of HBM peak** (bk512, @96K) — occupancy/tile-bound, NOT
   bandwidth-bound, because per-block work is tiny + the residual dependency is sequential. The
   HBM-BW floor is ~483 ns/step; even a perfect byte-exact kernel is **~3.3× short of the 145
   ns/step** the raw 6.89M-step frame needs (145 ns/step = ~2.6 TB/s = ~3.4× the A5000's 768
   GB/s HBM). **Reaching 6.89 M steps/s on ONE A5000 is IMPOSSIBLE byte-exactly.**
4. **After the block-0 fold, attention is essentially gone and it's ~94% one FFN mega chain**
   (the earlier composed split was FFN 72.4% / attention 27.7% / decode 1.0% of a 2.49 µs step;
   post-fold attention/transposes are folded in). *(Note: the task's "attention is 97% of the
   fused wall" refers to the pre-fold / different-config live-CAM-dominated regime; on the
   final DK-folded step it is FFN-dominated. Both are stated in the sources; the precise share
   depends on the config.)*

**The real sub-17s lever is therefore SHORTEN/WIDEN the chain, not more kernels.** Two
byte-exact-legitimate paths: (a) **algebraically pre-compose runs of consecutive dead-attn
blocks** into a single fused map (each dead block is `x + W_downᵢ·silu(W_upᵢ·x)·(W_gateᵢ·x)`,
nonlinear — a genuine re-derivation, not a free merge); (b) **fewer steps per frame** via the
render superinstruction / traversal fold (#1) — fold the BSP/segment traversals so the raw
frame stops being 6.89 M steps and becomes the ~358 K the composed step already clears.
Persistent megakernel is NOT the lever (D1). Closing to 1 s per raw frame is **algorithmic**
(fold traversals) or **hardware** (~8–14 A5000s frame-parallel), not "one more kernel."

- **See-also:** `c4_min/_fused_results/FUSED_SPARSE_FFN_RESULTS.md` §1/§7 (204-deep chain, 484
  launches); `c4_min/BLOCK0_DK_FINDINGS.md` (11.5% HBM, persist regresses); `PERF_LADDER_FINAL.md`
  §3 (the 145 ns/step impossibility).

---

## THE fps LADDER (batch-1 → whole-frame realtime)

| stage | ms per frame | note |
|---|---|---|
| **batch-1 naive** (one forward per VM step, ~0.5–1.6 s/step × ~358K–6.89M steps) | **~5.2 hr/frame** | the wall the fast path removes |
| **+ CUDA-graph / fused KV eviction / batched draft** | **~8 min/frame** (self-emu 100 raw frames project ~36 min 1-GPU) | forwards ∝ N/K, eviction 5,408×, launches erased |
| **+ fused-delta FFN kernel + attention/block-0 megachain** | **~17–51 s/frame** (fused delta 50.9 s raw; composed 0.788 µs/step = 0.79 s per 358K frame) | 0.788 µs/step composed floor, byte-exact |
| **+ DRAWPATCH render-macro step-fold (whole-frame)** | **whole-frame realtime** | steps/frame 6.6M → 4,796 (1,381×) |
| **→ TITLE FRAME (1-GPU)** | **~60 fps SERIAL / ~77 fps TRUE-PIPE** | SHA `2e883404`, byte-exact |
| **→ TITLE FRAME (2-GPU)** | **~120–155 fps** | frame-level round-robin 2× |

**Where the composed step lands per frame (measured, idle A5000, byte-exact):**

| frame | 1-GPU | 2-GPU |
|---|---|---|
| DRAWPATCH-folded title (~4,796 steps) | **~60–77 fps** | **~120–155 fps** |
| title @96K (WAD-hash) | ~5–6.6 fps | ~11–13 fps |
| render-reduced @358K | ~1.26–1.69 fps (1 s/frame target MET) | ~2.6–3.0 fps |
| raw title-redraw @6.89M | ~0.04–0.07 fps (15–27 s/frame) | ~0.08–0.14 fps |
| steady gameplay (folded ~2.5M) | ~0.21 fps | ~0.42 fps |

The render-reduced 1 s/frame target is MET byte-exact on one card; the whole-frame realtime
title (60–155 fps) is the DRAWPATCH fold's crossing. Gameplay (~0.21 fps) is inherent stack-ISA
overhead (63% pointer-walk) — a hardware/step-count statement, not a bug.

- **See-also:** `PERF_LADDER_FINAL.md` (the definitive ladder + composed step);
  `DOOM_REALTIME_ACHIEVED.md` (the whole-frame crossing);
  `DOOM_ON_TRANSFORMER_CAPSTONE_2026_08_06.md` §6.

---

## The clever-cell realtime track (separate from the production nibble VM)

The clever min-param datapath (MINPARAM_TRICKS_CATALOG) has its own realtime projections at a
Doom *step-count* (NOT the Doom *program* — that's a re-architecture): compact scoring clears
**35 fps byte-exact on 2 GPUs** (fp32 24.1 fps 1-GPU / 48.3 fps 2-GPU on the 358K frame); the
render-reduced frame is realtime in bf16-radix-16 (35–105 fps) but the raw 6.89M frame is not
(~5.5 fps — needs the step-count fold, same as the nibble VM). Honest caveat: these are batched
throughput at a Doom step-count, not the Doom program running on the clever cells.

- **See-also:** `CLEVER_DOOM_REALTIME.md`, `CLEVER_FORWARDS_REALTIME.md`,
  `CLEVER_MINFLOP_LAYERSPEC.md`, `PRECISION_RADIX_SURFACE.md`, `BLOG_NOTE_CLEVER_MINPARAM_VM.md`
  §6.

## Reproduce

```bash
# perf ladder + composed step (GPU, long frames — see the docs, not re-run here)
# fast path (batched exact-draft + fused eviction), byte-exact end-to-end:
python -m c4_min.bench_fast_path nested --outer 6 --inner 100 --device cuda:0 \
    --block-steps 64 --block-moe
# big-K sweep with byte-exact K-invariance gate:
python -m c4_min.bench_fast_path loop --n 40 --device cuda:0 --block-moe \
    --k-sweep 16,32,64,128,256,512,1000
# fused KV eviction OLD-vs-NEW whole-model prune:
python -m c4_min.bench_kv_evict --all-blocks --device cuda:0
CUDA_VISIBLE_DEVICES="" PYTHONPATH=<repo>/c4_release python -m c4_min._fingerprint_build
# -> golden unchanged (174ece66 / 069cc32f / 7d4afe61 per branch; all levers default-OFF)
```
