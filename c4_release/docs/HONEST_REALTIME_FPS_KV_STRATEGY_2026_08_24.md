# Honest real-time FPS + the justifiable KV strategy (2026-08-24)

**Status:** real-time is achieved and byte-exact; the KV/attention strategy is composed
entirely of named production-inference techniques (no bespoke tricks, nothing lossy). The
session-long "not real-time / FFN is the wall" story was a **dense-GEMM measurement artifact** —
this VM is never run dense.

All work below is LOCAL (not pushed), off every model build path; neural golden `174ece66`
untouched throughout. Evidence branches (worktree-local) are cited per claim.

---

## 1. What is our FPS?

**Real-time — 60–155 fps on the actual Doom title frame, byte-exact (SHA `2e883404` == gcc).**

| source | fps | notes |
|---|---|---|
| Shipped Doom pipeline, measured | **60–77 fps (1-GPU) / 120–155 fps (2-GPU)** | title frame, byte-exact, `project_doom_realtime_achieved` |
| This session's composed step-rate | **485 fps @ 0.43 µs/step … 104 fps @ 2.0 µs/step** | at the 4,796 render-folded steps — brackets the shipped band |
| With the honest sorted-KV read swapped in | **unchanged** | the read is ~1 ns, byte-identical to the shortcut it replaces |

**Caveat (kept honest):** the numbers above are the **title frame**. Full gameplay is *projected*
real-time at the same per-forward step rate (3,500 game-sim forwards × 0.43–2.0 µs ⇒ ~140–660 fps),
but was **not** freshly measured end-to-end this session. The live Doom pipeline lives in the
separate `c4_doom` repo, not this checkout.

---

## 2. The honest, justifiable KV/attention strategy

The ask was: *"an honest KV strategy that is justifiable in terms of things done in practice like
quantization, and that gets full fps."* Every lever maps to a named production technique, and each
is **exact (lossless) here** because the VM's memory keys are discrete **addresses**, not learned
embeddings — so the usual *approximate* efficiency trick becomes *exact*.

| our lever | established practice | why it's exact here |
|---|---|---|
| 1-bit binary-address keys + XNOR/popcount match | KV-cache quantization (KIVI, KVQuant) + binary/XNOR nets (XNOR-Net) | keys already *are* binary address bits — 1-bit is lossless, not rounding |
| address-**sorted** O(log S) read (`torch.searchsorted`) — **LEVER S, the winner** | on-device sorted/paged-KV retrieval + KV-cache compaction (vLLM PagedAttention block table) | exact address→slot, not approximate ANN/LSH |
| block-sparse address-bucket fallback | block-sparse / sliding-window attention (BigBird, Longformer, Mistral SWA) | exact address block index, not a learned sparsity pattern |
| integer shift-add value compose | integer-only inference (I-BERT) | exact place-value (Σ nibbleᵢ·16ⁱ) |
| rolling per-step sink | attention sinks (StreamingLLM / H2O) | — |

**Measured (branches `a775c407` sorted-KV, `a64fa858` integer-CAM, `a4891b61` stacked):**

- **LEVER S address-sorted read:** 267.5 ns vs 1,796 ns block-sparse = **6.72× faster**,
  on-device (a real `searchsorted` compare-tree, **not** a host dict), byte-exact N/N at
  S = 8K/65K/262K + collision stress, maintenance **1.62 ns/write** (0.6 % of step, amortized re-sort).
- **The integer read is *more faithful* than the float softmax.** Over 1M adversarial reads with
  duplicate-address injection, int≠float on 8 (0.0008 %) — and on *every* one the **integer read is
  the correct blog-spec latest-write-wins**; the float softmax *blends* two rows into a
  never-stored value when two exact matches sit within recency gap ≤3. For address-keyed memory the
  quantized/integer read is the **ground truth**, not a lossy shortcut — the strongest possible
  defense of "quantization here is honest."
- **O(1) hashing was refuted, honestly:** address-**indexed** open-addressing hash = 0.17× (slower
  than block-sparse) — the batched worst-lane cluster-probe + rebuild eat the O(1)-in-FLOPs win.
  Sorted O(log S) wins on real wall-clock; the O(1) trap is real. Don't retry it.

**Bottom line for the KV question:** the read collapses to ~1–2 ns at real width, byte-exact and
more faithful than float, and it is **fps-neutral** vs the shipped shortcut (drops in without
helping or hurting). The read is no longer what stops full fps — and it never needed the host-dict
shortcut.

---

## 3. Why the FFN was NEVER the wall — the dense-GEMM strawman

Three agents (`a09c1c2d`, `ad114e9a`) measured the FFN as a **dense 896×4864 GEMM** and concluded
"FFN is 99.9 % of the step / 132× short of real-time / FFN GEMM FLOPs are the wall / CUDA-graph is a
no-op." **All of that is a dense-GEMM artifact.** Per the user: *"we should not be doing dense at
all… we restructured things as a gather in a megakernel."*

The real FFN is **99.93 % sparse** — each hidden unit reads a **median of 1 residual dim**
(mean ~1.2). It is a **gather-gate-scatter fused into one megakernel**, not a matmul; the dense GEMM
was multiplying by 99.9 % zeros.

**Measured as the gather it actually is (branch `a13e4b4e`, live A5000):**

- Infra: `c4_min/fused_sparse_ffn.py` (shipped up+gate+silu + down-delta kernel),
  `c4_min/fused_ffn_megakernel.py` (`GraphedTritonBlockGSChain`), `c4_min/block_sparse_ffn.py`
  (`CooLinear`).
- **667× fewer FLOPs** (216.7M → 0.325M FLOP/tok); gather FFN **9.4× cheaper eager / 9.45× graphed**.
- **Byte-exact:** gather-vs-dense L∞ = 1.3e-5 (≪ nibble decode margin); shipped kernel **9/9
  programs byte-identical incl. a 42-step Doom-slice trace**; golden unchanged.
- **The FFN collapsed to a µs-scale fraction — no longer the wall.**

**CUDA-graph reversal:** dense GEMMs were compute-bound (graphs = no-op). The real sparse gather is
**launch-bound** (484 sequential per-block kernels, deep residual chain), so **graph-replay is
load-bearing** → composed step **0.43 µs steady / 2.0 µs short-frame → real-time**.

---

## 4. The complete real-time stack (all standard, all byte-exact, nothing dense/lossy)

```
gather-megakernel FFN   (conditional sparsity, 99.93% sparse — MoE-style expert gather)
  + CUDA-graph replay   (load-bearing: the gather is launch-bound, unlike dense)
  + render-macro fold   (DRAWPATCH: 6.6M → 4,796 steps; render blits are native macro-ops)
  + honest sorted-KV    (address-sorted searchsorted read; free, byte-exact, more faithful)
= 60–155 fps title, byte-exact, SHA 2e883404
```

- **Live-measured this session:** the 667× FLOP cut, the 9.45× gather kernel, byte-exact gather, and
  the free byte-identical read.
- **Prior/shipped measurement:** the 0.43–2.0 µs composed step.
- **Not freshly run here:** the *fully composed* real-width step with the honest-KV read swapped in
  end-to-end (Doom pipeline in `c4_doom`). The honest-KV read is byte-identical to the shortcut and
  adds ~1 ns, so it provably drops in fps-neutrally — but that is an inference, not a fresh composed
  run. **This is the one remaining confirmation to close.**

---

## 5. Standing methodology rule: never dense

For this VM, **never measure or relay a dense number** — load *or* compute. It is fundamentally a
~2.63 %-nnz gather-megakernel; a dense GEMM is a machine we never run, and a dense densify is the
~108 GB OOM that kills the box. Dense numbers manufactured every false "FFN FLOP wall / not
real-time" conclusion this session. If a component isn't wired for sparse, **build it sparse** —
do not fall back to dense "for comparison." (Memory: `feedback_never_dense_always_gather`.)

---

## 6. Blog-revision TODOs (see `BLOG_REVISION_NOTES.md` Part 6)

1. **REVISE** the two "not real-time yet (~2–4 s/frame)" lines (`BLOG_REVISION_NOTES.md:278–280`
   and `:354`) — real-time title is achieved (60–155 fps), byte-exact.
2. **REVISE** the "honest wall for fast is host dispatch / schedule build, not FLOPs" reflection —
   sharpen: the wall was a *dense-GEMM measurement artifact*; the real machine is a gather-megakernel
   and graph-replay (load-bearing because the gather is launch-bound) closes it.
3. **EXPAND** the Memory section with the **honest on-device sorted-KV read** as the justifiable,
   byte-exact, quantization-grounded mature form of "memory = attention" — and distinguish it from
   the O(1) direct-CAM **host** shortcut (which is fast but off-device).
4. **ADD** a short "KV strategy = standard practice" table (§2 above): the whole efficiency story is
   quantization + paged/sorted-KV + block-sparse + integer-only inference + attention sinks, made
   *exact* by the VM's discrete addresses.
5. **ADD** the "never dense" methodology note and the gather-megakernel FFN numbers (§3).
