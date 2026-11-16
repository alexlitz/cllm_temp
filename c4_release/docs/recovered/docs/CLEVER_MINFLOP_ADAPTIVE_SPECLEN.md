# CLEVER MIN-FLOP ADAPTIVE SPECULATION-LENGTH — does varying K beat a fixed K?

**Question.** The min-flop spec-verify Doom-runner drafts a block of steps with a
cheap replica, then VERIFIES the block in ONE saturated dim-64 tensor-core batch of
the weight-tied min-flop cell. Today the batch size K is a **fixed per-run constant**
(`examples/clever_minflop_optimized.py` sweeps K to find the occupancy-saturating
optimum; `clever_minflop_layerspec.py` adds the layer-depth spec). Nothing
ADAPTIVELY varies K, and the 2D (step-K × layer-depth) joint is unmeasured. This doc
builds a full **adaptive speculation-length policy** and measures it head-to-head vs
the best fixed K, on the **real Doom opcode trace**, in **both draft regimes**
(perfect and deliberately-imperfect), plus the **2D joint**.

- **Build script:** [`examples/clever_minflop_adaptive_speclen.py`](../examples/clever_minflop_adaptive_speclen.py)
- **Model:** the min-param clever VM weight-tied cell (`CompactStepLayer`,
  `direct_attn=True`) — `d_model=64`, 15 weight-tied applications/step, radix 4096,
  compact direct-floor scoring, fp32. Byte-exact op-cells (L-inf=0).
- **Trace:** the REAL Doom opcode trace — `_doom_bytecode_snapshot.npz`, **552,351
  instrs**, per-window branch-density phase structure (**77% render-loop windows**
  <0.02, **13% branchy** game-logic >0.10 — bimodal).
- **Measured on:** idle NVIDIA RTX A5000, fp32, warmup + `torch.cuda.synchronize`.
  Per-K cost curve + 2D grid are MEASURED; the trace-walk under each policy is a
  simulation ON TOP of the measured cost (labelled explicitly).
- **Golden `174ece66` untouched** — example + doc only, no build-path file.

---

## 0. TL;DR verdict (blunt)

**Varying the speculation length does NOT beat a well-chosen FIXED K for the min-flop,
in EITHER regime.** The MEASURED cost curve is the reason: the dim-64 tied verify-batch
cost is **near-affine with only ~0.7% fixed overhead at K=8192**, so the **per-step
cost is FLAT for every K above ~960** (the cores saturate by K≈960, well below the
assumed 8192 occupancy floor). On a flat cost curve there is nothing to adapt into.

| draft regime | best FIXED-K | adaptive (best variant) | adaptive speedup | verdict |
|---|---|---|---|---|
| **PERFECT** (accept 100%) | K=131072, **0.1506 µs/step** | 0.1528 µs/step | **0.98×** | adaptive is a NO-OP; recommend **max-K-to-VRAM-ceiling** |
| **IMPERFECT ~1%** (game-logic reject) | K=960, **1.244 µs/step** | 2.23 µs/step | **0.56×** | adaptive LOSES; recommend **single fixed K≈960** |
| **IMPERFECT ~3%** | K=240, **3.76 µs/step** | 5.42 µs/step | **0.69×** | adaptive LOSES; recommend **single fixed K≈240** |
| **IMPERFECT ~10%** | K=240, **12.27 µs/step** | 15.0 µs/step | **0.83×** | adaptive LOSES; recommend **single fixed K≈240** |

The prior "perfect draft → max-K-to-ceiling; adaptive-accept earns its keep with an
imperfect draft" is **half right**: max-K-to-ceiling IS optimal for the perfect draft,
but adaptive-accept does **not** earn its keep for the imperfect draft here — a single
SMALL fixed K (BELOW the assumed occupancy floor) captures the imperfect-draft optimum,
because the cost curve is flat above ~960 so there is no occupancy penalty for the
small K, and a fixed K matched to the workload's dominant accept-run beats adaptive
variation (which only adds control overhead + EWMA lag to lose).

---

## 1. The adaptive policy (built + byte-exact)

The controller varies K within `[occupancy-floor, VRAM-ceiling]` by three signals:

- **(a) acceptance rate** — a per-phase EWMA of the observed accept-run-length; the
  block drafts ~1.5× that estimate (draft a little past where you expect to miss).
- **(b) frame phase** — the branch density of the window about to be drafted is known,
  so K is capped low in branchy game-logic (a misprediction wastes little) and pushed
  to the ceiling in the deterministic render loop.
- **(c) VRAM headroom** — hard clamp K × per-lane heap ≤ ceiling.

Two variants: **hard-floor** (K ≥ occupancy floor always — the prior) and
**soft-floor** (K may dip below the floor in low-accept phases, trading occupancy for
less rejection waste — the genuinely-adaptive lever).

**Byte-exact** (asserted in `--verify`, L-inf=0): the accepted stream is byte-identical
to the serial min-flop chain, exactly as `pf_speculative.verify_blocks` — a mismatch
triggers a real serial recompute of the rejected suffix; the draft is never
rubber-stamped. K changes only HOW MUCH is verified per batch, never the arithmetic.

```
perfect draft K=6 block : accepted 6/6 steps, stream L-inf vs serial 0  BYTE-EXACT
broken@step3 K=6 block  : accepted 3/6 steps, first-bad re-run serially, L-inf 0  BYTE-EXACT
op-cell (radix 4096 fp32): ADD=True DIV=True
```

---

## 2. The MEASURED cost curve (the occupancy curve) — why it settles the question

| K | rows (K×15) | µs/verify-batch | **µs/step** | ns/lane | VRAM MB | note |
|---|---|---|---|---|---|---|
| 15 | 225 | 150.2 | 10.015 | 10014 | 9 | SUB-FLOOR (occupancy-starved) |
| 60 | 900 | 150.2 | 2.503 | 2503 | 10 | SUB-FLOOR |
| 240 | 3,600 | 153.6 | 0.640 | 640 | 15 | SUB-FLOOR |
| **960** | 14,400 | 153.4 | **0.15978** | 160 | 33 | SUB-FLOOR — **but already saturated** |
| 3,840 | 57,600 | 631.0 | 0.16433 | 164 | 105 | |
| 8,192 | 122,880 | 1,287.3 | 0.15714 | 157 | 214 | "occupancy floor" |
| 16,384 | 245,760 | 2,527.5 | 0.15427 | 154 | 418 | |
| 32,768 | 491,520 | 4,998.2 | 0.15253 | 153 | 827 | |
| 65,536 | 983,040 | 9,938.5 | 0.15165 | 152 | 1,644 | |
| **131,072** | 1,966,080 | 19,748.1 | **0.15067** | 151 | 3,280 | throughput optimum |
| 262,144 | 3,932,160 | 39,928.7 | 0.15232 | 152 | 6,552 | VRAM ceiling |

Affine fit above the floor: `µs_batch ≈ 9.13 + 0.1531·K` — a **~9 µs fixed overhead,
0.72% of the K=8192 batch**. The per-step cost is **FLAT (0.150–0.160 µs) from K=960 up
to the VRAM ceiling.** The genuine occupancy floor is **~960**, not 8192; K=15/60/240
are the only truly occupancy-starved rows (10.0 / 2.5 / 0.64 µs/step).

**Consequence.** A flat cost curve above K≈960 means: pick any single K in
[960, ceiling] and you are at the throughput optimum (perfect draft), or pick a single
small K to bound rejection waste (imperfect draft). Adaptively varying K within a flat
region cannot help — there is no cost gradient to exploit.

---

## 3. Adaptive vs fixed on the real Doom trace (MEASURED cost, simulated walk)

**PERFECT draft** (accept 100% everywhere): the best fixed K is the throughput
optimum K=131072 (0.15067 µs/step); adaptive ties/loses at 0.98× (its per-phase
variation and EWMA warm-up cost a hair vs just committing to max-K). **Adaptive is a
no-op.**

**IMPERFECT draft** (a cheaper approximate draft that mispredicts a fraction of steps;
reject rises with local branch density — render loop ~br/4, game-logic ~br): the best
fixed K drops BELOW the assumed occupancy floor (K=960 at ~1% reject, K=240 at ~3–10%),
because the cost curve is flat there so a small K amortizes occupancy AND bounds the
verify wasted past a mismatch. The adaptive controller — even the soft-floor variant
tuned to size K to the per-phase accept-run — **LOSES** (0.56–0.83×): it drafts a MIX
of sizes, some mis-sized by phase-boundary lag, whereas a single small fixed K matched
to the dominant (render) phase already captures the win.

*(A controlled synthetic curve with a LARGER fixed overhead does let adaptive edge out
a single fixed K by ~1.03–1.12× at moderate reject rates — confirming the negative
result is a property of the min-flop's near-zero fixed overhead, not a controller bug.)*

---

## 4. The 2D joint (step-K × layer-spec-depth) — MEASURED grid

`µs/step` for a (K, d') cell = `ceil(15/d')` sequential K-wide tied-verify passes,
amortized over K.

| step-K \ depth d' | 1 | 2 | 4 | 8 | 15 |
|---|---|---|---|---|---|
| **1** (single stream) | 2173 | 4508 | 661 | 307 | **153.6** |
| 8192 | 0.323 | 0.163 | 0.197 | 0.187 | 0.158 |
| 32768 | 0.187 | 0.176 | 0.173 | 0.165 | 0.153 |
| 131072 | 0.159 | 0.164 | 0.164 | 0.162 | **0.15107** |
| 262144 | 0.157 | 0.164 | 0.162 | 0.162 | 0.153 |

- **1D optimum (i)** best step-K @ full depth d'=15: **K=131072 → 0.15107 µs/step**
- **1D optimum (ii)** best layer-depth @ throughput-optimal step-K: **d'=15**
- **2D JOINT optimum: (K=131072, d'=15) → 0.15107 µs/step = a CORNER** (1.000× the
  better 1D optimum). The joint optimum is NOT an interior point — it is exactly
  `(max-K, full-depth)`.

**Why:** at a saturating step-K the K-wide batch already fills the dim-64 cores, so
splitting a step into `ceil(15/d')` sequential shallow passes only adds launches.
Layer-depth speculation pays off ONLY at **K=1 (single stream)**, where a wider layer
batch fills otherwise-idle cores — but that regime (153 µs/step) is 10⁶× slower than
the throughput path, irrelevant to a batched Doom-runner. The joint optimum is the
product-of-corners, so the 2D lever adds nothing over the 1D step-K sweep here.

---

## 5. The ~950K-floor fps under the best policy (PROJECTED from measured per-step)

Best policy per regime (single fixed K), 1-GPU + 2-GPU (2× projection; the per-device
cost curve is reproducible, independent streams):

| regime | best µs/step | 1-GPU steps/s | render-reduced (358K) | **~950K floor** | 2-GPU ~950K |
|---|---|---|---|---|---|
| PERFECT | 0.1506 | 6.64M | **18.5 fps** | **7.0 fps** | 14.0 fps |
| IMPERFECT ~1% | 1.244 | 0.80M | 2.2 fps | 0.85 fps | 1.7 fps |
| IMPERFECT ~3% | 3.76 | 0.27M | 0.7 fps | 0.28 fps | 0.56 fps |
| IMPERFECT ~10% | 12.27 | 0.082M | 0.22 fps | 0.09 fps | 0.17 fps |

The ~950K-floor gameplay frame under the BEST policy (perfect draft, max-K-to-ceiling):
**~7 fps 1-GPU / ~14 fps 2-GPU** — this is the min-flop's honest single-stream budget
without the render structural folds; it clears 35 fps only on the folded frames the
wide-VM realtime path already relies on. An imperfect draft craters it by 5–80×, which
is why **a byte-exact (perfect) Rust replica draft is load-bearing** — far more than
any K policy.

---

## 6. Recommended policy

- **Perfect draft (byte-exact Rust replica):** commit to a **single fixed
  K = VRAM-ceiling** with the occupancy floor (~960, measured) as a hard min. Adaptive
  shrink-on-reject never fires (acceptance is 100%), so it is dead weight — do not ship
  the controller. This matches the prior.
- **Imperfect / approximate draft:** commit to a **single small fixed K** matched to
  the dominant-phase accept-run (K≈960 at ~99% accept, K≈240 at ~90–97%), which sits
  BELOW the classic occupancy floor and is fine because the cost curve is flat there.
  Do NOT run an adaptive controller — it loses to the well-chosen fixed K.
- **The real lever is draft accuracy, not K policy.** Getting the draft to byte-exact
  (perfect) is a 5–80× win; any K policy is a <2× effect swamped by it.

**Golden `174ece66` unchanged** (example + doc only; verified — the only working-tree
change is the new example file, nothing on any build path).
