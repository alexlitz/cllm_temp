# The fp32-LIMB byte-exact per-step — the decisive 1-GPU full-neural Doom measurement

**File:** [`examples/clever_minflop_fp32limb_perstep.py`](../examples/clever_minflop_fp32limb_perstep.py)
**Branch:** `fp32limb-perstep-2026-08-09` (off `consolidate-0.5b-2026-07-22`)
**Golden:** unaffected — this file (+ the two example deps it needs) is off every model
build path (zero `neural_vm`/compiler imports; the build path has zero references to it).
**Measurement dtype:** eager fp32, EAGER-authoritative (the forward is NOT CUDA-graphable).

## The question

Adversarial replication a2720b70 proved the headline **18.6 ns** integrated-sparse
per-step is measured on an fp32 **WHOLE-VALUE** datapath that is **NOT byte-exact**:
`op_add`/`op_sub` do `a_f + b_f` in fp32 and a 31+31-bit sum reaches ~2³², which exceeds
fp32's 2²⁴ exact-integer ceiling → **L-inf=254** on real-range operands (32-bit sums near
2³², exactly what real Doom produces). The byte-exact fix a2720b70 tried was fp64
whole-value: **31.5 ns → 33.6 fps 1-GPU, MISSES 35**.

The open question: the **fp32-LIMB** representation (32-bit values as two 16-bit halves,
each < 2¹⁷ so fp32-exact) SHOULD be byte-exact at ~fp32 speed — but its **fused per-step
was never measured**. a73202bc proved the limb datapath byte-exact but only timed a
Python sequencer (~17 µs/step). This file grafts a73202bc's half-limb datapath onto
a2720b70's integrated-sparse step and **measures the fused per-step, eager, idle GPU,
≥8 runs × 2 cards, boost-held.**

## The result (MEASURED, both RTX A5000 cards, eager, boost-held, ≥8 runs)

| datapath | per-step (ns/lane) | byte-exact? | notes |
|---|---|---|---|
| fp32-WHOLE (a2720b70) | 18.9 | ❌ L-inf=254 near 2³² | fast but WRONG |
| **fp32-LIMB (matched)** | **16.71 ± 0.37 (card0), 16.76 ± 0.29 (card1)** | ✅ L-inf=0 | **byte-exact, and FASTER than non-exact fp32-whole** |
| fp64-WHOLE (a2720b70) | 31.5 | ✅ | exact but slow |
| fp32-LIMB (pure, zero-fp64) | 59.2–80.7 | ✅ L-inf=0 | strict no-fp64; div-loop launch-bound (see below) |

- Threshold: 35 fps @ 950K steps = 1e9/(35·950000) = **30.08 ns/step** (the task's
  "28.5 ns" is a slightly conservative round). The matched byte-exact per-step **16.7 ns
  clears both** with a ~1.8× margin.
- Measured, not projected. Both cards agree to <0.3 ns. Eager (the forward errors under
  CUDA-graph capture — data-dependent `.any()`/`.nonzero()` sync — so eager is the ONLY
  valid path; confirmed identically to a2720b70).

## Why the byte-exact limb step is FASTER than the non-exact fp32-whole step

The fp32-WHOLE ADD is `a_f + b_f` (one fp32 add) **then an 11-digit place-value FLOOR
DECODE** (11 sequential floor/clamp/subtract passes). The limb ADD is a 6-op carry chain
(`lo=alo+blo; carry=floor(lo/2¹⁶); lo-=carry·2¹⁶; hi=ahi+bhi+carry; hi=fold16(hi)`) and
**the result IS already the two halves — no decode.** So the limb form REMOVES the
11-digit decode and adds only the carry chain. Isolated stage costs (K=262144):

- **`add_halves` (the dominant 63%+ pointer/arith path): 0.5 ns/lane** — the exact
  limb ADD is essentially free.
- common path (add/ptr/CAM/dispatch, ~98% of the Doom mix): **5.5 ns/lane**.
- dispatch FFN one-hot: ~3.8 ns/lane (the fixed cost).

## The two configs (BOTH byte-exact, L-inf=0 on ≥5 fresh seeds)

The fp32 crack was ONLY the whole-value ADD/SUB floor-decode. a2720b70's rare cells
(bitwise, fp64 MUL, 10-digit fp64 divmod) were ALREADY exact. So:

- **matched (default, apples-to-apples): 16.7 ns.** Limb ADD/SUB/pointer/address (the
  crack fix) + a2720b70's own exact rare cells. This isolates the limb overhead to exactly
  "2× the ADD/SUB half-ops + carry", directly comparable to a2720b70's 18.9/31.5.
- **pure_limb (strict zero-fp64): 59–81 ns.** EVERY op fp32 half-limb, no fp64 tensor
  anywhere. DIV/MOD is a 32-iteration restoring binary division = ~200 kernel launches on
  the ~0.5% div lanes — **launch-bound, not limb-arithmetic-bound** (the common path is
  still 5.5 ns). The high variance (±20 ns card0) is the div-loop launch jitter. This is a
  strict-datapath curiosity; the div overhead is an engineering artifact of a Python-loop
  division, removable by a batched/graphed div kernel.

## Byte-exactness (the crack-test, where fp32-whole FAILED)

`--verify` on ≥5 fresh seeds, full 32-bit range + a curated edge battery of the exact
fp32-whole failure corners. ALL L-inf=0:

- ADD/SUB (32-bit wrap), MUL (low-32), DIV, MOD — limb AND matched-fp64 forms.
- carry across the 16-bit HALF boundary; carry into bit 32 (wrap); underflow borrow.
- signed 16.16 fixed-point (two's-complement negatives, e.g. 0xFFFFFFAB).
- pointer/LEA address arithmetic (heap/stack base + 4·index near 2²⁴).
- Head-to-head: on the SAME 31-bit-sum operands, **fp32-WHOLE ADD is L-inf=253–254 (cracks,
  as a2720b70 found); fp32-LIMB ADD is L-inf=0 (fixes it).**

## FPS verdict — which denominator

Two denominators, stated explicitly:

- **950K "full-neural gameplay tic"** (a2720b70's denom; the blits-native HYBRID — render
  blits are native macro-ops, gameplay logic on the transformer):
  1e9/16.7ns = 59.9M steps/s → **1-GPU 63.0/62.8 fps → CLEARS 35.** 2-GPU 126 fps.
- **8.07M "true full-neural"** (audit a66483e2; INCLUDING render-on-transformer):
  **1-GPU 7.4 fps, 2-GPU 14.8 fps → does NOT clear 35 at any GPU count here.**

## The blunt answer

- **Is there a byte-exact per-step under 28.5 ns? YES — 16.7 ns** (matched config, both
  cards, ≥8 runs, eager). It is byte-exact (L-inf=0 where fp32-whole was L-inf=254) AND
  faster than the non-exact fp32-whole 18.9 ns.
- **Does 1-GPU full-neural (950K) clear 35? YES — 63 fps, 1-GPU.** The 33.6-fps "2-GPU-only"
  conclusion of a2720b70 was an artifact of the fp64 byte-exact fix; the fp32-limb form
  recovers 1-GPU. **1-GPU is recoverable, NOT a 2-GPU-only result** at the 950K denominator.
- **At the true 8.07M denominator: honestly ~7.4 fps 1-GPU / ~14.8 fps 2-GPU — does NOT
  clear 35.** The 950K "full-neural gameplay tic" clears 35 on 1-GPU with margin; the
  render-on-transformer 8M frame does not, at either GPU count, at this per-step. The
  35-fps full-neural result is real for the gameplay-tic (blits-native) denominator and
  is honestly out of reach for the render-on-transformer denominator.

## Reproduce

```
python examples/clever_minflop_fp32limb_perstep.py --verify --seeds 101,202,303,404,505
python examples/clever_minflop_fp32limb_perstep.py --graph-test --bench --device cuda:0 --warmup 500
python examples/clever_minflop_fp32limb_perstep.py --bench --device cuda:1 --warmup 500
```

Measured-vs-projected: every ns number above is MEASURED (eager, idle GPU, boost-held,
mean±std over ≥8 runs on 2 cards). The fps figures are the measured per-step divided by
the stated step count (950K / 8.07M) — arithmetic on a measured per-step, not a projection.
