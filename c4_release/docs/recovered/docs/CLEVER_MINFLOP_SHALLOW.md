# CLEVER MIN-FLOP SHALLOW — REDUCING the 15 sequential digit-extraction LAYERS

**Question.** The min-flop clever c4 VM step (`CompactStepModel`, dim 64, **15
sequential layers**, radix 4096, fp32) is measured at **`0.1039 µs/lane-step`**
(K=8192, fused CUDA-graph — see [`CLEVER_MINFLOP_OPTIMIZED.md`](CLEVER_MINFLOP_OPTIMIZED.md)).
Its binding term is the chain of **15 dependent layers**, each extracting one
digit/limb MSB-serial (the dim-64 framing floor is only 6.6 ns, ~16× below the step).

This doc attacks that chain **directly** — make it SHORTER (fewer sequential dependent
layers for the same 32-bit value width), lowering the per-step toward the pure-FLOP
floor (`0.0071 µs`). This is ORTHOGONAL to the packing/fusing lane (which keeps the 15
layers and only fuses their launch). Byte-exact throughout.

- **Build script:** [`examples/clever_minflop_shallow.py`](../examples/clever_minflop_shallow.py)
- **Measured on:** idle NVIDIA RTX A5000 (both cards free), warmup +
  `torch.cuda.synchronize`. 2-GPU is a REAL two-device concurrent run (a later re-run
  was GPU-contended by other agents and discarded; these are the clean-card numbers).
- **Golden `174ece66` untouched** — example + doc only, no build-path file.
- **Raw measured JSON:** [`clever_minflop_shallow_measured.json`](clever_minflop_shallow_measured.json)

---

## 1. Where the 15 layers come from

The layer count is `summed_isa_depth(radix)`:

```
add_step_layers = FRAMING_PASSES(4) * add_limbs + add_limbs = 5 * add_limbs
add_limbs       = ceil(ADD_RESULT_BITS(33) / log2(radix))     # limbs per value
```

The step is **5 ADD-class passes** (4 framing + 1 execute), each `add_limbs`
sequential digit-layers. At radix 4096, `add_limbs = ceil(33/12) = 3` → **15 layers**.
So the only way to shorten the serial chain is **fewer limbs per value**, which needs a
**larger radix** (more bits packed per digit). The framing-pass *count* (5) is structural.

| radix | `add_limbs` | **layers** | vs 15 | ADD prec | DIV prec | byte-exact? |
|------:|:-----------:|:----------:|:-----:|:--------:|:--------:|:------------|
| **4096** (2¹²) | 3 | **15** | 1.0× | fp32 | fp32 | **all-fp32** (DIV r²=16.7M == fp32 ceiling) |
| **131072** (2¹⁷) | 2 | **10** | **1.5×** | fp32 | **fp64** | **MIXED fp32/fp64** ✓ |
| **1048576** (2²⁰) | 2 | **10** | 1.5× | fp32 | fp64 | MIXED fp32/fp64 ✓ |
| 4294967296 (2³²) | 2 | 10 | 1.5× | **fp64** | **fp128** | NO (needs fp128) |

`add_limbs` drops to 2 at radix ≥ 2¹⁷ (10 layers) and to 1 only at radix ≥ 2³³
(5 layers) — but 2³³ overflows even fp64 on ADD, so it is not byte-exact.

---

## 2. The three levers the task named — verdict on each

**(a) TWO-LEVEL coarse+fine extraction.** Splitting a base-r digit into a coarse
sub-digit (rc cands) + fine sub-digit (rf cands) makes the candidate BAND ~2√r instead
of r. But it does **NOT** reduce the sequential LIMB count — you still need the same
#limbs to cover 33 bits. Two-level is a per-layer **WIDTH** lever (which the packing
lane already exploits via the compact FFN band), **NOT a depth lever.** Byte-exact,
but not counted as a layer reduction.

**(b) EXTRACT-MULTIPLE-DIGITS-PER-LAYER (parallel).** Where digits are INDEPENDENT
(no cross-limb remainder chain), all limbs extract in ONE parallel op (a single
`floor(v/rʲ) mod r` over all j) — verified byte-exact where the top place `r^(L-1)`
fits the dtype (fp64 at radix ≤ 2²⁰). For ADD the ripple carry IS a serial dependency,
but a **carry-select / parallel-prefix** carry collapses it to log-depth; the
`carry_select_add_limbs` cell is verified **byte-identical to the serial ripple at
every radix**. However, for the small limb counts here (`add_limbs` ≤ 3), the prefix
depth `1 + ceil(log2(add_limbs))` is 3 (radix 4096) or 2 (radix 2¹⁷) — i.e. it does
**not beat the larger-radix serial count.** Parallel-prefix is the right lever, but the
limb counts are already too small for it to help beyond what a larger radix gives.

**(c) LARGER RADIX (fewer limbs) + MIXED precision.** This is the real, byte-exact
depth lever. The DIV r² precision ceiling is handled by **mixed precision**: the
depth-dominant ADD/framing passes stay fp32 (their 2r accumulator fits fp32 to radix
2²³), and only DIV/MOD limbs run fp64 (r² fits fp64 to radix 2²⁶). Doom's stream is 63%
ADD-class pointer walk, so the **fp32 ADD-step depth is the binding per-step depth.**
Radix **2¹⁷ → 10 layers, MIXED fp32/fp64 byte-exact.**

---

## 3. Byte-exact spot-check (CPU, 3000 random 32-bit operands/cell)

Every reduced config's ADD ripple + DIV long-division + parallel all-limbs extraction +
carry-select add verified byte-exact in its datapath precision:

| radix | parallel-extract | carry-select == ripple | ADD | DIV | **MIXED (ADD fp32 / DIV fp64)** |
|------:|:----------------:|:----------------------:|:---:|:---:|:-------------------------------:|
| 4096 (2¹²) | fp64 ✓ | ✓ | fp32 ✓ | fp32 ✓ | **byte-exact** (DIV fits fp32) |
| 131072 (2¹⁷) | fp64 ✓ | ✓ | fp32 ✓ | fp64 ✓ | **byte-exact** (DIV needs fp64) |
| 1048576 (2²⁰) | fp64 ✓ | ✓ | fp32 ✓ | fp64 ✓ | **byte-exact** (DIV needs fp64) |
| 2³² | — | ✓ | fp64 only | fp128 only | **NO** (ADD needs fp64, DIV fp128) |

The carry-select add is byte-identical to the serial ripple at every radix — the
parallel-prefix carry is exact. The r² DIV ceiling is the binding precision, exactly as
the shallow-radix and compact-scoring docs predicted.

---

## 4. Measured per-step at each reduced-layer config (fp32, fused CUDA-graph)

1-GPU fused, byte-identical to eager (L-inf = 0 at every K). Best (lowest per-lane) row:

| layers | config | 1-GPU µs/lane (best) | vs baseline | 2-GPU µs/lane (clean measured) |
|:------:|:-------|---------------------:|:-----------:|-------------------------------:|
| **15** | baseline radix 4096 (all-fp32) | **0.1043** | 1.00× | 0.0558 |
| **10** | **radix 2¹⁷ (MIXED fp32/fp64)** | **0.0677** | **1.54×** | **0.0368** |
| 5 | *theoretical floor (carry-off-crit-path)* | *0.0359* | *2.89×* | *0.0183* |

The 15-layer measured `0.1043 µs/lane` reproduces the documented baseline `0.1039 µs`
(sanity check). Reducing 15 → 10 layers (radix 2¹⁷, mixed precision) is a measured
**1.54× per-step speedup, byte-exact** — the depth reduction converts ~1:1 into wall-clock
in the fused-graph regime.

The **5-layer** row is the theoretical floor: its arithmetic is byte-exact, but the
5-layer depth assumes the carry is off the critical path (`add_limbs` = 1 needs radix
2³³, which is not fp64-exact), so it is NOT a byte-exact-achievable ADD-step — reported
as a labeled reference only.

---

## 5. fps at the reduced per-step (render 358K + floor 950K frames)

Best **byte-exact-achievable** = **10 layers (radix 2¹⁷, mixed fp32/fp64), `0.0677
µs/lane`, `14.78M lane-steps/s`** (1-GPU); 2-GPU is the clean measured concurrent
`27.14M lane-steps/s` (~1.84×).

| frame | steps | **1-GPU fps** | **2-GPU fps (measured)** | clears 35? |
|-------|------:|--------------:|-------------------------:|:-----------|
| **render_reduced** | 358 058 | **41.27** | **75.80** | **YES / YES** |
| floor_950k | 950 000 | 15.56 | 28.57 | NO / NO |

Baseline (15 layers) was **26.9 fps 1-GPU** (MISSED 35) / 50.2 fps 2-GPU on
render-reduced. **The 10-layer reduction lifts 1-GPU render-reduced from 26.9 → 41.3 fps
— clearing 35 on a SINGLE GPU, byte-exact, which the 15-layer step could not do.**

For reference, the theoretical 5-layer floor would give **77.7 fps 1-GPU / 152.5 fps
2-GPU** on render-reduced (clears both frames' 35 on 2-GPU).

---

## 6. Verdict (blunt)

- **Fewest byte-exact layers: 10** (radix 2¹⁷, MIXED fp32/fp64), **1.5× fewer than the
  15-layer baseline.** The larger radix packs 33 bits into 2 limbs instead of 3; DIV's r²
  accumulator needs fp64 but the depth-dominant ADD/framing stay fp32 (Doom is 63% ADD).
- **Best byte-exact per-step: `0.0677 µs/lane-step`** (1-GPU, fused CUDA-graph) —
  **1.54× faster than the 0.1039 µs baseline**, and now **9.5× above the `0.0071 µs`
  FLOP floor** (was ~14.6× at 15 layers). The depth reduction converts ~1:1 to walltime.
- **fps:** render-reduced (358,058) = **41.3 fps 1-GPU (CLEARS 35, byte-exact, on ONE
  GPU — the 15-layer step needed 2 GPUs)** / 75.8 fps 2-GPU. The ~950k floor frame =
  15.6 fps 1-GPU / 28.6 fps 2-GPU (misses 35 on both — the floor frame is ~2.65× the
  render frame).
- **Lever ranking:** larger-radix + mixed-precision (c) is the ONLY byte-exact depth
  lever that fires here (15→10). Two-level (a) is a width lever, not depth.
  Parallel-prefix carry (b) is byte-exact and correct, but the limb counts (≤3) are
  already too small for it to beat the larger-radix serial count. To go below 10 layers
  byte-exact you would need `add_limbs = 1` (radix ≥ 2³³), which overflows fp64 — that is
  the fp-precision wall, not a construction gap.

**MEASURED vs PROJECTED explicit:** per-step + fps are MEASURED (fused CUDA-graph,
byte-identity-checked, on a free A5000). The 2-GPU numbers are the clean concurrent
measurement (both cards 0-1% util); a later contended re-run was discarded. The 5-layer
row is a labeled THEORETICAL floor (arithmetic byte-exact, depth not carry-select-realizable).

---

## Reproduce

```bash
# byte-exact + depth table (CPU, fast)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=<c4_release> \
  python examples/clever_minflop_shallow.py --verify

# reduced-layer per-step sweep + 2-GPU + fps (idle GPU)
PYTHONPATH=<c4_release> \
  python examples/clever_minflop_shallow.py --bench --two-gpu --json out.json
```

Golden `174ece66` (c4_min `_fingerprint_build`) is unchanged — example + doc only, no
build-path file.
