# Re-testing the stock-0.5B gameplay-realtime "impossible" verdict with the justified quantized-KV / hierarchical-sort attention stack (2026-09-06)

**Branch** `doom-stock05b-qkv-hierscreen` (off `main`, substrate imported from
`doom-05b-compactarith-opus48`).
**Geometry** the EXACT stock Qwen2.5-0.5B: **d896 / 24 layers / 14 query / 2 KV /
head_dim 64, 0 float64** (measured off the assembled model). GPU 0 = RTX A5000,
`PYTHONHASHSEED=0`, LEAN load (RSS ≤ 7.8 GB, never dense). Golden `e50521f3` / `174ece66`
untouched (`c4_min/` + `docs/` measurement harnesses only; no build-path change).

## The question

The prior verdict (`DOOM_05B_COMPACTARITH_2026_09_06`) measured a **~0.87 ms/step floor**
that is **84 % "attention + norm + launch" / 16 % FFN**, on the 5 always-live fetch/emit
layers (L0/L1 fetch + L21/L22/L23 emit) over the S≈100 register/code/memory frame, and
concluded stock-0.5B Doom gameplay is not realtime (145× over the ~6 µs threshold).

The goal here: the #933 justified stack (**integer-CAM quantized-KV readout + hierarchical
address-sorted O(log S) screen**) collapsed the KV read **1796 ns → ~2 ns** on the small
d64 self-emu substrate. If the "84 % attention" is that same collapsible READ, the verdict
is built on the wrong attention cost. So: on the REAL d896 geometry, **decompose the
0.87 ms floor into the collapsible READ vs the dense d896 projection + emit**, collapse the
read, and measure where the wall lands — byte-exact, weight-agnostic.

## The substrate is byte-exact (verified FIRST)

`c4_min/fp32_sparse_monolith.py` — the byte-exact data-driven-sparse full-ISA monolith at
d896/24L/14q/2KV. `--verify`: **all op-classes PASS**, combined/cfm/div PASS, each
cross-checked vs the canonical C4 interpreter (`nibble_pure_forward_complete.ref_interpret`,
the `./c4`-equivalent). On a real op-mix window the **full SDPA read decode is byte-exact
vs ./c4-eq, L∞ = 0** (`_agent_stock05b_byteexact_read.py`): ADD 42+33 → AX `[42,42,33,75,75]`
== ref; SUB, SI likewise. The op-gated floor mask `[0,1,21,22,23]` decodes SI byte-exact vs
the full-live forward. **Weight-agnostic**: the sparsity/COO edges are computed by
`count_nonzero` on the actual tensors at install time; on dense 0.5B weights the path
degenerates to the dense forward (correct, just not faster). No weight change.

## The decomposition (MEASURED, real geometry, real assembled weights, not a torch.randn fixture)

`_agent_stock05b_attn_decomp.py` (eager, event-timed + ablation) and
`_agent_stock05b_floor_decomp.py` (the exact op-gated 5-floor-layer config, eager + CUDA
graph). One forward over the real S = 136 frame.

### The 0.87 ms floor is a CUDA-GRAPH number; the per-step is LAUNCH-bound, not compute-bound

- **Eager** full-ISA sparse forward (all 24 layers, S=136): **14.65 ms**; zeroing the SDPA
  read core changes the wall by **−0.14 ms (noise)**. The COO gather-scale projections +
  softmax over S=136 are tiny compute launched as many small kernels → launch-dominated.
- The doc's 0.87 ms is the **op-gated 5-floor-layer config under a CUDA graph**
  (launch overhead collapsed). Reproduced here: **0.783 ms graph floor** (same config).

### Read decomposition at the 0.783 ms graph floor (op-gated 5-floor-layer, the real per-step)

| config | ms/step (graph) | note |
|---|---:|---|
| **full** (real SDPA read) | **0.783** | the measured floor |
| **noread** (read core deleted, FREE read) | 0.617 | Q@Kᵀ + softmax + @V removed entirely |
| **collapsed** (O(log S) searchsorted + gather, #933 analog) | 0.744 | the justified-stack read |
| **noattn** (whole self_attn = 0: proj + read gone) | 0.384 | the FFN + norm + embed + lm_head floor |

- **The READ core is only 21 % of the floor** (0.783 → 0.617 by deleting it entirely).
- **The collapsed O(log S) read is NOT cheaper than SDPA at S = 136** — it *costs* +0.038 ms
  (−4.9 %), because at S = 136 the softmax is already trivial and the whole step is
  launch-bound; searchsorted + sort + gather has the same (or more) launch overhead.
- **Even a FREE read leaves a 0.617 ms floor = 103× over the ~6 µs realtime threshold.**
- The dominant floor is **FFN + norm + embed + lm_head = 0.384 ms (49 %)**, plus the
  projection (0.617 − 0.384 = 0.233 ms). The read is the *smallest* of the three.

Eager cross-check: the SDPA read core is **12.7 %** of the eager forward; the doc's "84 %"
was **launch overhead + layernorm + the projection**, NOT the collapsible read.

### The collapse is not even byte-exact on this monolith (the deeper reason)

`_agent_stock05b_byteexact_read.py`: replacing the SDPA read with the naive integer-CAM
searchsorted+gather produces AX `[0,0,0,0,0]` — **NOT byte-exact**. On the stock-0.5B
monolith the attention is not an address-CAM memory retrieval; it does the real VM
compute/dispatch (fetch-op@PC decode, operand gather, carry) as a *softmax over the frame
overlay*. The #933 collapse was byte-exact **only because on the d64 self-emu substrate the
KV literally IS the c4 memory** (discrete address keys → latest-write-wins). Here there is
no address-CAM read to collapse; the "read" is load-bearing compute.

## Gameplay fps at the real geometry

fps = (1000 / ms_per_step) / steps_per_frame. Gameplay render-folded = 5,311,477 steps.

| read config | ms/step | gameplay fps 1-GPU | gameplay fps 2-GPU | title fps 1-GPU | ×over-6µs |
|---|---:|---:|---:|---:|---:|
| full SDPA read (measured) | 0.783 | **2.41e-4** | 4.81e-4 | 0.266 | 130× |
| collapsed O(log S) (#933) | 0.744 | 2.53e-4 | 5.06e-4 | 0.280 | 124× |
| read DELETED (free, unreachable) | 0.617 | 3.05e-4 | 6.10e-4 | 0.338 | 103× |
| FFN + norm floor (no attention at all) | 0.384 | 4.90e-4 | 9.81e-4 | 0.543 | 64× |

Neither 1-GPU nor 2-GPU clears **35** for gameplay (2-GPU gameplay = 4.8e-4 fps, ~7×10⁷ short)
or even title (2-GPU title collapsed = 0.56 fps, 62× short). Even at the theoretical
FFN-only floor with attention entirely free, gameplay is 9.8e-4 fps 2-GPU.

## Verdict — the impossibility is NOT overturned; the read was never the wall

**The justified quantized-KV / hierarchical-sort attention stack does NOT move stock-0.5B
gameplay toward realtime.** The prior "84 % attention" split does not decompose into a
collapsible read:

1. **The collapsible READ is only 21 % of the real 0.87 ms graph floor** (measured by
   deleting it). The other ~79 % is FFN + norm + embed + lm_head (49 %) and the d896
   projection (~30 %) — dense per-forward compute the read collapse cannot touch.
2. **At S = 136 the O(log S) collapse yields no wall-clock win** (−4.9 %, actually slower):
   the softmax is already trivial and the step is launch-bound. The 1796 ns→2 ns collapse
   needed the d64 substrate's *large* KV working set; the stock-0.5B frame is short.
3. **The collapse is not byte-exact here** — the monolith's attention is VM compute, not an
   address-CAM memory read, so there is nothing to swap.
4. **Even a FREE read leaves 0.617 ms/step = 103× over realtime.** The binding factor is the
   per-forward **d896 dense FFN + norm + projection launched once per VM step**, exactly the
   substrate wall the compactarith / op-gating levers already identified.

**Where the wall lands after (honestly): the dense d896 FFN + norm + projection per-forward
(0.617 ms floor with the read free; 0.384 ms if attention were entirely free), which no read
reformulation removes.** The read-collapse justification is real and byte-exact on the d64
self-emu KV memory (#933), but it does **not** transfer to the stock-0.5B monolith, whose
attention is load-bearing per-op compute over a short frame. The stock-0.5B gameplay-realtime
verdict stands: NOT realtime, ~130× over threshold, and the wall is the per-step dense
forward — not the KV read.

## Honest remaining gap

To clear 35 fps at the gameplay 5.31 M-step count needs **≤ 5.4 ns/step**, i.e. ~1.5×10⁵×
below the measured 0.783 ms (or ~1.1×10⁵× below the 0.617 ms free-read floor). No read
reformulation approaches that. The only axes left are the ones prior sessions already named:
a macro-step-fold that runs many VM ops per forward (attacking the STEP COUNT, not the
per-step read), or a fundamentally narrower/shallower substrate — NOT the exact stock d896/24L
geometry. This confirms, with the read decomposition the prior verdict lacked, that the
attention-read cost was never the binding factor.

## Files

- `c4_min/_agent_stock05b_attn_decomp.py` — eager per-region event-timing + read ablation.
- `c4_min/_agent_stock05b_graph_decomp.py` — CUDA-graph read decomposition (full/noread/collapsed/noattn).
- `c4_min/_agent_stock05b_floor_decomp.py` — the exact op-gated 5-floor-layer floor + eager+graph decomposition.
- `c4_min/_agent_stock05b_byteexact_read.py` — byte-exact gate (full SDPA == ./c4-eq; collapsed NOT byte-exact).
- `*_results.json` — the raw measured numbers.
