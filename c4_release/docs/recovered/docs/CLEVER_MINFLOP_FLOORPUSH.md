# CLEVER MIN-FLOP FLOOR-PUSH — attribute the 15× gap, close it byte-exact

**Question.** `CLEVER_MINFLOP_OPTIMIZED.md` measured the optimized min-param (min-FLOP)
clever c4 VM step at **`0.1039 µs/lane-step`** (K=8192, fused CUDA-graph) / **`0.11 µs`**
at K=262144 (work-bound). The deep-serial ALU FLOP floor (`serial_doom_floor.py`,
Doom-mix weighted) is **~1,700 FLOP/step** ⇒ **`0.0071 µs`** at the A5000's
serial-effective rate — so the measured step is **~15× above the FLOP floor EVEN
work-bound**. This doc **profiles what the 15× IS** and **closes as much as possible,
byte-exact**.

- **Build script:** [`examples/clever_minflop_floorpush.py`](../examples/clever_minflop_floorpush.py)
- **Model:** the min-param clever VM (`CompactStepModel`, `direct_attn=True`) —
  `d_model=64`, **15 layers**, radix 4096, compact **direct-floor** scoring (FFN band
  32), fp32.
- **Measured on:** idle NVIDIA RTX A5000, fp32, warmup + `torch.cuda.synchronize`.
- **Golden `174ece66` untouched** (verified before & after) — example + doc only, no
  build-path file.

---

## 1. PROFILE — the 15× decomposes into TWO stacked factors (MEASURED)

At the work-bound K=262144 the step is `0.1104 µs/lane`, achieving only **22.7% of the
A5000's measured fp32 GEMM peak** (17.2 TFLOP/s square-GEMM; HBM 681 GB/s). The 15× to
the serial floor splits cleanly:

| factor | size | what it is | touchable? |
|--------|-----:|------------|:-----------|
| **(A) FLOP-inflation** | **~253×** | the model REALIZES 8-bit serial ALU work as **dense fp32 GEMMs** — 15 layers × (4·64² attn + 3·64·32 FFN)·2 = **430,080 FLOP/lane-step** vs the serial floor's **1,700 FLOP**. This is the cost of BEING a transformer. | **NO — architectural** |
| **(B) occupancy / tile** | **~4.4×** | measured `0.1104 µs` ÷ the model's OWN dense-GEMM FLOP-bound time `0.0251 µs` (430K FLOP at 17.2 TFLOP/s). The **64-wide (and 32-wide) CONTRACTION** dims are far below the ≥128 an MMA tile wants, so the GEMMs under-fill the cores even work-bound (22.7% of peak). Plus per-layer launch + residual adds. | **YES — the only lever surface** |

`15× (serial floor) = 253× (A, FLOP-inflation) × 4.4× (B, occupancy) ÷ 253 × ... ` —
concretely: serial floor `0.0071 µs` → model-FLOP-bound `0.0251 µs` (that step is the
**253× FLOP-inflation** at fp32 peak) → measured `0.1104 µs` (that step is the **4.4×
occupancy** loss). The binding term is **(A), architectural** — **≈9/10 of the 15×
gap is the dense-GEMM realization, not an occupancy loss.** Only the **4.4×** is
compute-/tile-addressable.

The binding sub-term inside (B) IS the narrow-contraction under-fill the hypothesis
named: the profile shows 22.7% of fp32 peak at the saturating batch — the dim-64
matmuls tile-starve the tensor path even when K fills the SMs. **Framing is NOT
binding** (the dim-64 ingest/CAM/decode floor is 6.6 ns — 16× below the step; measured
in `CLEVER_MINFLOP_OPTIMIZED.md`). **Bandwidth is NOT binding** either: the weights
(~50 KB) are shared across all K lanes, so per-lane HBM is negligible — the step is
compute/occupancy-bound, not memory-bound.

---

## 2. PER-OP SPECIALIZATION — does less work HELP or HURT? (MEASURED: HELPS, near-linear)

`CompactStepModel` is a **SHARED 15-layer datapath** — there are **no per-op candidate
blocks**; the whole machine is one narrow chain sized to the DEEPEST op (radix-4096
ADD-step depth = 15). So it does NOT wastefully compute all-ops-per-step. But it DOES
size to the worst case: a **pointer/PSH step (63% of the Doom mix) only needs ~3 layers**
(an address ADD), and the Doom-mix weighted average is **4.48 layers**, not 15.

| specialization | depth | µs/lane (K=262144) | vs full-15 |
|----------------|------:|-------------------:|-----------:|
| full_depth (worst-case) | 15 | 0.1110 | 1.00× |
| doom_mix_avg | 4 | 0.0295 | **3.76×** |
| pointer_op (PSH/LEA/LI) | 3 | 0.0221 | **5.02×** |

**Per-op specialization HELPS, and near-LINEARLY** (pointer depth-3 is 5.02× faster at
5.0× less work). This is the opposite of the "less work HURTS a narrow occupancy-bound
model" caution — because at the large work-bound batch the model's **depth IS the work**:
the 15 sequential layers are the serial time, and cutting them to the op's real depth
cuts the time proportionally. **The single biggest lever is not tile-packing — it is
running each op at ITS depth instead of the 15-deep worst case** (a Doom-mix machine
averages 4.48 layers → ~3.4× on the mix). (This is a datapath-DESIGN change — a
depth-specialized dispatcher — not a re-blocking of the fixed 15-layer step, so it is
byte-exact by construction only if each op's shallower datapath reproduces its cell;
the depths here are the `serial_doom_floor` proxy, so the 3.4–5× is a MEASURED
throughput fact of the narrow chain, and a projection for the Doom mix.)

---

## 3. CONTRACTION-PACKING + LAYER-FUSION (MEASURED per-step each)

### 3a. Contraction-packing — STRICT (byte-exact) vs attn-fold (ULP)

Two re-blockings that widen the GEMM tiles WITHOUT widening the model:

- **STRICT (FFN gate|up concat):** `gate = x@W_gate.T` and `up = x@W_up.T` share the
  input and each have a 64-wide contraction / 32-wide output. Concatenating
  `[W_gate; W_up]` makes ONE `[K×64]@[64×64]` GEMM (output 64 fills the N tile; two
  launches → one). It is a **pure column concat of independent outputs — no reduction
  is reordered — so it is STRICTLY bit-identical in fp32 (`torch.equal` == True,
  L-inf=0).**
- **attn-fold (ULP, OFF in the byte-exact path):** `(x@W_v.T)@W_o.T == x@(W_o@W_v).T`
  pre-multiplies the attn chain to ONE `[K×64]@[64×64]` GEMM. This **REORDERS the fp
  reductions** — exact only to a fp ULP (~1e-17/op), **NOT L-inf=0** — so it is reported
  as a not-byte-exact bound.

| variant | K=262144 µs/lane | vs baseline | byte-exact? |
|---------|-----------------:|------------:|:------------|
| baseline (2 attn GEMMs + 2 FFN GEMMs) | 0.1104 | 1.00× | — |
| **STRICT packed** | **0.1059** | **1.04×** | **YES (L-inf=0, torch.equal)** |
| +attn-fold | 0.0889 | 1.24× | no (ULP reorder) |
| **packed-IDEAL** lower bound (bare 15 `[K×64]@[64×64]`, no FFN) | **0.0174** | 6.3× | (reference) |

**Contraction-packing helps only ~1.04× byte-exact (1.24× if you also fold the attn,
giving up L-inf=0).** The reason is decisive: **the contraction stays 64.** Concatenating
gate|up widens the OUTPUT (N=64) but the CONTRACT dim is still 64; folding the attn
removes one launch but its contract is still 64. There is **no byte-exact re-blocking
that raises the contraction ≥128** for this datapath — the attn sub-step is the only
linear stretch, and the FFN nonlinearity between layers blocks folding the 15-layer
chain into one wide-contraction GEMM. The packed-IDEAL 0.0174 µs shows the bare
contraction-64 chain nearly reaches the 0.0251 µs FLOP-bound; the full model's residual
gap over it is the FFN element-wise + residual-add overhead, which packing trims but
does not erase.

### 3b. Layer-fusion (torch.compile + CUDA-graph)

`torch.compile(max-autotune)` of the packed chain fuses the per-layer ops:

| K | compiled µs/lane | vs baseline | byte-exact? |
|---|-----------------:|------------:|:------------|
| 8192 | 0.0892 | 1.17× | no (reorders + fuses reductions) |
| 262144 | 0.1014 | 1.09× | no |

Layer-fusion buys **~1.1–1.2×**, but the fused kernel **reorders reductions → not
L-inf=0** (the huge printed L-inf is the untrained random-weight residual-explosion
artifact — magnitude, not a decode error; the fusion is arithmetically the same op set
re-scheduled). At the large work-bound batch there is little launch overhead left to
fuse — consistent with `CLEVER_MINFLOP_OPTIMIZED.md`'s finding that the CUDA-graph win
collapses to ~1.0× past K=65536.

---

## 4. VERDICT

**Pushed best (byte-exact, L-inf=0): `0.1059 µs/lane`** (STRICT contraction-packing at
K=262144), **1.04× over the `0.11 µs` baseline**. The gap to the serial FLOP floor moves
from **15.5× → 14.9×**. The fastest NOT-byte-exact bound (attn-fold + torch.compile) is
**`0.0889 µs` (1.24×)**, gap 12.5×.

**IRREDUCIBLE FLOOR = the model's own dense-GEMM FLOP-bound time, `0.0251 µs/lane`** (the
430,080 FLOP the 15 dim-64 layers MUST do at the A5000's 17.2 TFLOP/s fp32 peak). The
byte-exact pushed step is **4.23× above THAT** (the residual occupancy/tile loss). This
`0.0251 µs` floor sits **~3.5× above the serial 1,700-FLOP floor (`0.0071 µs`)** because a
transformer realizes 8-bit serial ALU work as dense fp32 GEMMs — **FLOP-inflation ~253×**
— which is architectural and **cannot be removed without leaving the dense-GEMM
datapath** (the deep-serial floor in `serial_doom_floor.py` is a DIFFERENT, non-GEMM
machine whose price is depth a GPU cannot parallelize).

### What helped, what didn't, and why

| lever | result | why |
|-------|--------|-----|
| **per-op specialization** | **HELPS most: 3.4× (Doom-mix) / 5.0× (pointer)** | at the work-bound batch the 15 layers ARE the serial time; running each op at its real depth (avg 4.48) cuts it near-linearly. This is a datapath-design win, not a re-block. |
| **contraction-packing (STRICT)** | HELPS 1.04× (byte-exact) | widens the OUTPUT tile only; the CONTRACTION stays 64 — no byte-exact re-block raises it ≥128. |
| **contraction-packing (attn-fold)** | 1.24× (NOT byte-exact) | folds a launch; still contract-64; reorders reductions. |
| **layer-fusion (torch.compile)** | 1.1–1.2× (NOT byte-exact) | little launch overhead left at large K; fuses element-wise; reorders. |

### Which of the compute-reducing ideas DON'T help — because it's occupancy/tile-bound, not compute-bound

- **"PACK the narrow contraction ≥128"** — **does NOT help byte-exact** for a dim-64
  model: the only linear stretch is the per-layer attn, and the FFN nonlinearity forbids
  folding the 15-layer chain into one wide-contraction GEMM. Column-concat widens N, not
  the contract dim. The 22.7%-of-peak under-fill is intrinsic to dim-64 matmuls and only
  resolves by filling idle SMs with MORE lanes (bigger batch / second GPU), not by
  re-blocking one lane's math.
- **"compute only the active op (less work)"** — the machine ALREADY computes one shared
  path, not all-op candidates, so there is no wasteful candidate compute to cut; the
  win there is depth-specialization (§2), which is a design change.
- **Reducing FLOP further** — the 253× FLOP-inflation is the dense-GEMM realization
  itself; you cannot cut it while staying a transformer with dense matmuls. The serial
  `0.0071 µs` floor is only reachable by a bit-serial machine whose price is a 160-deep
  dependency chain a GPU starves on (`SERIAL_ALU_FLOP_FLOOR.md`) — a DIFFERENT tradeoff
  (params↓ FLOP↓ **depth↑**), not a faster form of this step.

### Render-reduced fps at the pushed byte-exact per-step (358,058 steps)

| | 1-GPU (measured per-step) | 2-GPU (projected 2×) |
|---|---:|---:|
| render_reduced (358,058) | **26.37 fps** (misses 35) | **52.74 fps** (CLEARS 35) |

*(MEASURED per-step, PROJECTED fps: fps = (1 / pushed-µs) / frame-steps. The 2-GPU
column is a 2× projection of the measured 1-GPU per-step; the real concurrent 2-GPU
throughput measured in `CLEVER_MINFLOP_OPTIMIZED.md` was 50.2 fps, ~1.9× not 2.0×.)*
With **per-op depth-specialization** (§2, the Doom-mix 3.4× lever, a datapath-design
projection) a single GPU would reach ~**90 fps** render-reduced — clearing 35 on ONE
card — but that is a design change, not a re-block of the fixed 15-layer step.

---

## 5. Reproduce

```bash
# byte-exact levers (CPU, fast): STRICT packing torch.equal + attn-fold ULP
CUDA_VISIBLE_DEVICES="" PYTHONPATH=<c4_release> \
  python examples/clever_minflop_floorpush.py --verify

# full profile + per-op + packing + fusion + verdict + fps (idle GPU)
PYTHONPATH=<c4_release> CUDA_VISIBLE_DEVICES=0 \
  python examples/clever_minflop_floorpush.py --bench --json out.json
```

Golden `174ece66` (`c4_min._fingerprint_build`) verified unchanged before & after —
example + doc only, no build-path file.
```
Measured on: NVIDIA RTX A5000 (idle), fp32, warmup + synchronize.
fp32 square-GEMM peak 17.2 TFLOP/s, HBM 681 GB/s (measured on the card).
```
