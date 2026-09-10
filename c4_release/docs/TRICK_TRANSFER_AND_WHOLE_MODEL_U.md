# TRICK_TRANSFER_AND_WHOLE_MODEL_U.md — whole-model U for the 3 machines + can the fp64/min-flop tricks make fp32-limb and the golden leaner?

**MEASURE-ONLY / assess.** No weight, model, or build path was changed. Golden
`174ece66 / e50521f3 / 1c04c3fd` byte-identical — re-verified this session:
`tools/_isa_golden_hash.py` on the default build reports
`state_dict_sha256=1c04c3fd58f4c814ecf20811298d6b5f682dfcd7b3ca971a3da400fd18339d01`
(golden `1c04c3fd`, unchanged). The golden was read via the **lean sparse-safe**
census (`examples/golden_0p5b_census.py`, `~2.7 GB` peak RSS) — never
dense-materialized (no `to_dense()`; the ~108 GB OOM is the dense-forward path,
never touched here). Every number below is COMPUTED (census scripts +
independent precision probes), none hand-typed.

Convention: this doc reports **U (unrolled / per-application / distinct-layer-
transformer equivalent) ALWAYS**, never distinct or looped, and **WHOLE-MODEL
scope** — the ALU datapath + memory-CAM + dispatch/sequencer + embed/unembed,
PLUS the neural stdin `READ(0)` head (per
[`WHOLE_MODEL_INFRA_ACCOUNTING.md`](WHOLE_MODEL_INFRA_ACCOUNTING.md)).

Standard: [`CENSUS_STANDARD.md`](CENSUS_STANDARD.md) / `examples/c4_census.py`.
Golden: [`GOLDEN_0P5B_CENSUS.md`](GOLDEN_0P5B_CENSUS.md) /
`examples/golden_0p5b_census.py`. Trick-transfer companion:
[`FP64_VS_FP32_AND_PYTHIA_FIT.md`](FP64_VS_FP32_AND_PYTHIA_FIT.md) §3.

---

## 1. WHOLE-MODEL U FOR ALL THREE MACHINES

All three ALU-datapath figures reproduced this session with
`PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" python examples/c4_census.py` (fp64/fp32)
and `examples/golden_0p5b_census.py` (golden). The stdin READ head is the SAME
`NeuralIO` boundary in BOTH clever machines — `Fp32LimbFullISAVM` imports the
identical `NeuralIO` class from `clever_vm_fullisa` (verified
`fp32mod.NeuralIO is base.NeuralIO == True`), so it builds the identical
`IOPositionBuffer.read_run_neural` head. Measured head nnz (n_heads=8):
`W_q 8 + W_k 8 + W_v 2048 + W_o 256 + alibi 8 = 2,328` for both.

| machine | ALU-datapath U | I/O-head U (stdin READ) | whole-model U |
|---|---:|---:|---:|
| **fp64-whole** (`Fp64WholeFullISAVM`) | **663** | **2,328** | **2,991** |
| **fp32-limb** (`Fp32LimbFullISAVM`)   | **2,391** | **2,328** | **4,719** |
| **golden 0.5B c4-VM** (`compile_full_vm_dynamic`, `1c04c3fd`) | **625,129** | (included, see note) | **625,129** |

> **All numbers under U (unrolled / per-application).**

Notes on each row:

- **fp64-whole = 2,991 U.** ALU-datapath U=663 (measured in-model depths:
  add2/mul4/div7/bitwise3/cmp2/shift2; CAM/sequencer/embed at depth 1) + stdin
  READ head 2,328. **This corrects the task brief's "~3,048".** The brief added
  the *no-frame* datapath U=663 to the head 2,328 → 2,991; adding 2,328 to the
  **+frame** datapath U=720 gives **3,048**. So 3,048 is the WHOLE-MODEL U *with
  the 30-token register frame*; **2,991 is the whole-model U without the frame**
  (frame is the optional BLOG_SPEC discrete-nibble register I/O, `--frame`).
  Both are correct depending on whether the frame is counted; the frame-free
  2,991 is the honest default (matches the census's default-off frame).
- **fp32-limb = 4,719 U.** ALU-datapath U=2,391 (measured
  `c4_census.py`; add/sub decode ×11 + div ×10 + mul ×20 replications of the
  shared 51-nz fp64 decode cell + bit-serial bitwise 12 + CAM + sequencer 256 +
  embed) + the SAME stdin READ head 2,328 = **4,719**. It has the identical
  ~2,328-nnz identity head (measured, shared class). +frame → 4,776.
- **golden = 625,129 U.** The golden is a **distinct-LAYER** transformer (NOT
  weight-tied), so its realized positions R ARE the unrolled U — every op's cell
  is already replicated per layer / per digit-place / with its byte-exact
  correctors; there is no further un-tying to do. Measured whole-model
  R=U=625,129 at d_model=1221, 60 physical blocks (geometry read from the built
  model). This figure is the WHOLE model incl. its neural I/O: the golden's
  stdin/PRTF/tool-call I/O heads are baked into the same state_dict the census
  reads (embed 1,589 + attn 14,621 + ffn 604,808 + lm-head 4,111), so the I/O is
  already inside the 625,129 — it is not a separate addend as it is for the
  clever machines (whose I/O head is a separately-instantiated module).

**The task's "~164K" golden premise is REFUTED by measurement** (as
`GOLDEN_0P5B_CENSUS.md` already found): ~164K/242-blocks is a stale memory-ledger
figure for a much older architecture. The current golden `1c04c3fd` is
**625,129 U, 60 blocks, d_model=1221** (≈3.8× the stale 164K).

---

## 2. fp32-limb TRICK-TRANSFER — can it get leaner? (VERDICT: already at floor)

Per-trick transferability, given fp32's **2^24 = 16,777,216** exact-integer
ceiling (`opconfig.PRECISION_CEILING["fp32"]`). Code cites are live in this
worktree; the two load-bearing precision claims were re-measured independently
this session (not just cited).

| fp64 trick | transfers to fp32-limb? | evidence (code + independent precision probe) |
|---|---|---|
| **16-bit-half direct §593 MUL** | **NO — stuck at radix-256 8-bit schoolbook** | A single 16×16→32 partial product peaks at `(2^16-1)^2 = 4,294,836,225` — **INDEPENDENTLY MEASURED > 2^24** (256× over). So fp32 CANNOT hold a half-product exactly; it must drop to 8-bit limbs. `limb_mul_from_limbs` (`examples/clever_fp32_fullops.py:115`) is the 4-limb radix-256 schoolbook: 16 partial products (each ≤65,025) + 8 carry-resolve columns (worst column 260,864 ≤ 2^24, **measured fits**). The #960 §593 SwiGLU fold is applied INSIDE each partial (`USE_SWIGLU_MUL_593=True`), but the STRUCTURE stays the 8-column schoolbook — mul U ≈ 20 replications, not the fp64 direct-4. |
| **§653 log-sink DIV/MOD** | **NO — keeps 32-round long division** | The fp32 reciprocal `1/b` is too coarse: **INDEPENDENTLY MEASURED worst quotient error = 43** over 200k adversarial 32-bit operands (2 cases exceed the ±1.5 the W=2 correction can repair), vs **fp64 worst error = 0**. Byte-boundary divisors (`0x01FFFFFF` etc.) make a leading reciprocal ~2× wrong. `_divmod_halves` (`examples/clever_minflop_fp32_runtime.py:708`) is confirmed a 32-round MSB-first half-limb long division (`for i in range(31,-1,-1)`), no reciprocal ever formed. The 32-bit reciprocal precision needs fp64's 2^53 mantissa. |
| **bit-explosion §593-per-partial BITWISE** | **ALREADY FOLDED (#960)** | `BitSerialBitwise(use_swiglu_product=True)` is the DEPLOYED DEFAULT (`clever_vm_fullisa.py:187`). Measured nnz: **12 with the §593 fold ON** (7 op-coeffs + 1 radix-2 base + 4 §593 product-gate scalars) vs 8 bare. Bits are {0,1}, so the §593 product `(SiLU(S·a)+SiLU(−S·a))·b/S` (S=4096, power of two) is trivially fp32-exact. Already lean (a bit-serial peel, NOT a 16×16 LUT); nothing more to fold. |
| **whole-value ADD** | **NO — limbs stay** | A 32-bit sum reaches ~2^32 > 2^24; the whole-value fp32 add is wrong near 2^32 (documented L∞=254). `_add32_halves` keeps 2× 16-bit halves (lo+carry, hi+fold). U ≈ 2 half-rounds; cannot collapse to a whole-value scalar in fp32. |

### fp32-limb ACHIEVABLE MINIMUM whole-model U

**The fp32-limb is already at its floor.** #960 already landed every transferable
trick (the §593 bitwise fold, the §593-per-partial mul fold, the #961 O(log U)
sorted-KV read). The two remaining fp64 datapath tricks — the direct-4-half-product
MUL and the §653 log-sink DIV — are **precision-blocked in fp32** (both measured
above), not un-wired. So:

- **fp32-limb achievable-minimum whole-model U ≈ current = 4,719** (no frame).
  There is no fp32-safe transform that removes the radix-256 mul depth (20) or the
  32-round long-division depth (10) — those depths are the irreducible cost of
  staying under 2^24 without fp64.
- **Irreducible fp32-limb U vs fp64-whole U:** the entire ALU-datapath gap
  (2,391 vs 663, ~3.6×) is the DATAPATH DEPTH the fp32 precision ceiling forces:
  radix-256 schoolbook mul (20 vs 4) + long-division div (10 vs 7) + the shared
  decode cell replicated per place. The stdin head (2,328) is identical, so the
  whole-model gap is 4,719 vs 2,991 (~1.58×) — the head dilutes the datapath
  ratio. **The only way to reach the fp64-whole U is to use fp64** (a 2^53
  mantissa for the reciprocal + a direct 16-bit-half product); that is precisely
  what distinguishes the two machines, and it is a REPRESENTATION choice, not a
  missing fold.

---

## 3. GOLDEN OPTIMIZATION ASSESSMENT — can the tricks shrink the 625K? (assess-only)

### Correctors vs core arithmetic (quantified)

Golden whole-model U=625,129. Op-family R (== U for the distinct-layer golden),
measured by `golden_0p5b_census.py`:

| op-family | U (nnz) | share |
|---|---:|---:|
| FFN main (per-layer) | 569,144 | 91.0% |
| FFN add/sub pipeline | 23,004 | 3.7% |
| attention (Q/K/V/O) | 14,621 | 2.3% |
| FFN shift pipeline | 10,808 | 1.7% |
| lm-head | 4,111 | 0.7% |
| embedding | 1,589 | 0.3% |
| FFN ALU stage (getobd/flat) | 768 | 0.1% |
| FFN post-op/pipeline (other) | 700 | 0.1% |
| FFN div/mod pipeline | 384 | 0.1% |

**The genuine ALU op pipelines (add/sub + shift + div/mod + ALU-stage) total only
~34,964 U (5.6%). The FFN-main 569,144 U (91%) is the corrective-rule mass** — the
per-layer byte-exact framing/OUTPUT-band/desync correctors that the memory ledger
calls "load-bearing corrective rules." Cross-checks that this is correctors, not
core arithmetic:

- **Scale of the blow-up.** The BLOG_SPEC "naive, all-ops-separate" core is
  **5,487** non-zero (`BLOG_SPEC.md:196`, one full realization of each op, NO
  sharing, NO correctors). Golden U=625,129 is **~114× that** — the extra ~620K
  is the corrector overhead (multiplied across 60 physical blocks) that makes the
  autoregressive run byte-exact.
- **The distinct-value fingerprint.** D=579 distinct values span framing/one-hot/
  nibble anchors (116 with |v|≤20) up to **±~1e21 / ~1e11 OUTPUT-band amplification
  magnitudes** — those large constants exist ONLY to out-vote residual leaks (the
  self-reinforcement mega-root correctors). Pure arithmetic needs no ±1e21 weight.

### Is the leaner-0.5B-model the min-flop construction, or an in-place-optimized golden?

**The lean answer is the min-flop CONSTRUCTION (whole-model U ≈ 2,991 fp64 /
4,719 fp32), NOT an in-place-optimized golden.** Reasoning:

- The min-flop machines are **byte-exact BY CONSTRUCTION with ZERO correctors** —
  each op is a direct SwiGLU/log-sink/bit-explosion expression that is exact by
  algebra, so there is no framing-drift/OUTPUT-band leak to correct. That is why
  their whole-model U is ~3K–5K, not ~625K: they carry the 5.6% core and NONE of
  the 91% corrector mass.
- Applying the tricks **IN-PLACE to the golden (byte-exact, hash-preserving) is
  NOT feasible as a shrink.** The golden's correctors are entangled per-layer
  (documented: FFN OUTPUT-band self-reinforcement across rule families, shared
  L14 ALU band, cross-step framing desync). Swapping an op's arithmetic core for
  a min-flop cell changes the residual stream that downstream correctors read →
  it breaks byte-identity (changes `1c04c3fd`). You cannot delete the 91%
  corrector mass while keeping the golden's exact autoregressive decode, because
  the correctors ARE what make that decode byte-exact on the Qwen2-0.5B dense
  host. Removing them **is** rebuilding the machine on the correct-by-construction
  substrate — i.e. the min-flop construction.
- So the two are different artifacts, not two settings of one:
  the golden is a **distinct-layer, corrector-heavy, dense-host** transformer
  (625K U, fits the 518M-param Qwen2-0.5B); the min-flop VM is a **weight-tied,
  corrector-free, procedural-scalar** machine (≈3K–5K U). The lean model = the
  min-flop rebuild, not an in-place golden optimization.

**Golden is NOT modified.** This section is assessment only; hash `1c04c3fd`
re-verified unchanged.

---

## DELIVERABLE SUMMARY

1. **3-machine whole-model U** (all under U):
   fp64-whole **2,991** (663 ALU + 2,328 I/O) · fp32-limb **4,719** (2,391 ALU +
   2,328 I/O) · golden **625,129** (I/O baked in). (The brief's fp64 "~3,048" is
   the +frame variant; frame-free is 2,991.)
2. **fp32-limb trick-transfer:** at its FLOOR. §593 bitwise + §593-per-partial
   mul are already folded (#960); log-sink DIV and direct-half MUL are
   precision-blocked in fp32 (measured: 16×16 product 4.29e9 > 2^24; fp32
   reciprocal error 43 > ±1.5 repair vs fp64 error 0). Irreducible fp32-limb U ≈
   current 4,719; the ~3.6× ALU-datapath gap to fp64 (2,391 vs 663) is the
   precision-forced datapath depth, closable only by moving to fp64.
3. **Golden assessment:** ALU op-cores = 5.6% (~34,964 U); FFN-main correctors =
   91% (569,144 U); ~114× over the 5,487 naive-core baseline; ±1e21 corrector
   magnitudes in D. The min-flop construction (~3K–5K U, corrector-free
   byte-exact) IS the lean answer — applying the tricks in-place would break
   golden byte-identity (correctors are load-bearing for the exact decode), so it
   is effectively a min-flop rebuild, not an in-place optimization.

### Reproduce
```
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" python examples/c4_census.py            # fp64/fp32 ALU-datapath U
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" python examples/golden_0p5b_census.py   # golden whole-model U (lean sparse)
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" python tools/_isa_golden_hash.py        # golden 1c04c3fd unchanged
```
