# Self-Emulation FULL GENERATE STEP — nnz + step-count + wall (2026-09-05)

**Branch:** `selfemu-fullstep-op48`  **Tool:** `c4_min/_agent_fullstep_nnz.py`
(`C4_PF_CFM=1 PYTHONHASHSEED=0 python -m c4_min._agent_fullstep_nnz [--recurrent]`)
+ `c4_min/_run_complete_self_forward_kbatch.py` for the MEASURED ms/step.
**Golden untouched:** additive files only (one new `_agent_*` + this doc); no core/weight edit.

## The question

Measure the time for a FULL generate step of the leanest self-emulatable model —
NOT just the transformer-body forward. A "full step" = embed lookup + all layers
(attn + FFN) + the lm_head output projection + the requant/argmax that produces ONE
output token.

## (1) Leanest self-emulatable model's nnz — MEASURED (not cited)

The leanest self-emulatable model is the c4_min pure-forward full-op interpreter
(family (b), `compact_alloc.build_compact_sparse_streaming`, code-from-memory so
dim is FIXED ~1440 and code_size-independent). Whole-model `stats().total_nnz`,
sparse-resident build (`sparse_mm`, never dense), RSS ~1.8-2.4 GB:

| build | stored blocks | applied | dim | **TOTAL nnz** |
|---|---|---|---|---|
| **recurrent** (divmod 8-iter folded — LEANEST STORED) | 117 | 264 | 1440 | **82,249** |
| unrolled | 264 | 264 | 1440 | **168,068** |

nnz is code_size-INDEPENDENT under CFM (code lives in KV): code_size 44 and 64 give
byte-identical nnz. The unrolled **168,068** reconciles the memo's cited **"164,282
nnz"** family-(b) 238-block figure (same structure; minor dim/head build delta).
The task's prior-run **"~205,113 at code_size=64"** is a *different accounting*
(family (a) FullISA `qwen_full_vm`/`full_native_fast`, or an active-union/padded
count) — NOT the whole-model `stats().total_nnz` of this streaming build.

### nnz breakdown (unrolled 168,068 / recurrent 82,249)

| part | unrolled nnz | recurrent nnz | share |
|---|---|---|---|
| FFN (W_up/W_gate/W_down) | 166,567 | 80,748 | ~99% |
| attention (W_q/W_k/W_v/W_o) | 754 | 754 | ~0.4% |
| embed [267×1440] | 747 | 747 | ~0.4% |
| **lm_head [267×1440] + lm_bias** | **0** | **0** | **0%** |

## (2) Is a ≤10k-nnz self-emulatable model real? — NO

The leanest FULL self-emulatable model is **82,249 nnz** (recurrent). There is **no
≤10k-nnz self-emulatable model**: the FFN dispatch/ALU alone is ~81k nnz. (The
≤5k "min-param" figures in `docs/MINPARAM_*` are the LOOPED/recurrent *distinct-cell*
count of a narrower clever-fp32 machine, which UNROLLS far larger and is a different,
narrower substrate; it is not this whole-model assembled nnz.)

## (2b) weight-MACs (total + lm_head) — is the emulated forward ≤10k MACs? NO

Emulated-forward weight-MACs ≈ model nnz (~1 MAC/nonzero):
**82,249 (recurrent) / 168,068 (unrolled)** — NOT ≤10k.

**lm_head MAC/nnz contribution = 0.** This architecture has NO trained vocab×d output
projection: `Transformer.lm_head` is initialized to zeros and never baked. The VM
driver produces the output token by reading the register value **NIBBLES directly
from the residual bands** (`_snap_lane` / `_decode_reg_from_nibbles`) — a per-nibble
16-way one-hot decode, not a `vocab×d` matmul. So the "lm_head output projection"
of the self-emulatable model contributes **0 weight-MACs**. (This corrects the task's
premise that "for a 0.5B-class head it can rival several layers" — true for a stock
0.5B `Qwen2ForCausalLM`, but this self-emulatable VM has no such head.)

## (3) FULL-STEP c4 VM step count (body / lm_head / embed / requant)

Grounded on the memo's self-forward anchor (23.2M c4 steps over the 164,282-nnz
unrolled body; 76.36 steps/MAC × ~S window ÷ ~33× position-sparsity ⇒ **~141 c4
steps per emulated body-MAC**). Applied to THIS build's measured nnz:

| component | unrolled steps | recurrent steps |
|---|---|---|
| **body-forward** (attn+FFN) | **23,629,169** | **11,509,760** |
| lm_head projection | **0** (no trained head) | 0 |
| embed lookup (gather, 747 nnz) | 105,492 | 105,492 |
| requant (8 nib × 16-way select, single query row) | 9,774 | 9,774 |
| **FULL-STEP TOTAL** | **23,744,435** | **11,624,996** |

**Full-step vs body-only delta: embed + requant add only ~+0.49% (unrolled) /
~+1.0% (recurrent); lm_head adds 0.** Because there is no vocab×d head and the output
is a residual-band nibble decode, the full generate step is essentially the
body-forward — the lm_head/embed/requant tail is negligible, the OPPOSITE of a stock
0.5B where the head rivals several layers.

Aside (honesty): the OUTER Python driver's flat `_snap` argmax over VALVOCAB
(~0x10100) = 526,336 MACs — but that is a runtime *decode helper* on the host, NOT
emulated model work, so it is excluded from the emulated step total.

## (4) per-step wall + total full-step wall (all opts on) — MEASURED + EXTRAPOLATED

**MEASURED this session** (cuda:0, A5000-class, composed `KBatchBoundedRunner`,
K=128, all opts on: bounded-KV, K-batch, selective-fp64, direct-CAM, graphed-FFN,
block-0 gather, sorted-KV), **byte-exact** (102 programs / 582 VM steps, 0 mismatch,
matvec every step + dot/matmul all intermediates via the KV-backed stack):

> **0.0930 ms/step** eager composed (S=3964, kv_rows bounded 133), peak VRAM 17.3 GB.
> memo prior (af7fb15c, leaner substrate) = **0.044 ms/step**.

Total full-step wall = full-step VM steps × measured ms/step (EXTRAPOLATED):

| ms/step | body-only (unrolled) | **FULL-STEP (unrolled)** |
|---|---|---|
| 0.044 (memo) | 17.33 min | **17.41 min** |
| **0.093 (this session, MEASURED)** | 36.63 min | **36.80 min** |

Recurrent body is ~half the steps → ~half the wall (~8.4 min @0.044 / ~18 min @0.093).

## (5) full-step vs forward-only; lean-model vs the 164k-nnz numbers

- **Full-step vs forward-only:** +0.49% (unrolled) — the lm_head+embed+requant tail
  is negligible because the head is untrained (0 nnz) and output is a nibble decode.
  This is the headline: for THIS self-emulatable machine, "full generate step" ≈
  "body forward". A stock-0.5B-style head would add ~vocab×d = 267×1440 ≈ 384k MACs
  (here ZEROED), which if trained would be ~2.3× the recurrent body's FFN — but it is
  not present.
- **lean model vs the 164k-nnz numbers:** the recurrent (leanest) build = 82,249 nnz
  ⇒ body 11.5M steps (~half of 23.2M); full-step 11.6M steps ⇒ ~8.4 min @0.044 /
  ~18 min @0.093. The unrolled build reproduces the 164k/23.2M/~18min anchor.

## Honest MEASURED vs EXTRAPOLATED

- **MEASURED:** whole-model nnz + breakdown (exact tensor counts); lm_head = 0 nnz
  (source-verified: `Transformer.lm_head` never baked); composed-runner ms/step 0.093
  byte-exact on cuda:0.
- **EXTRAPOLATED:** the step counts (nnz × grounded 141 steps/emulated-MAC, anchored
  to the memo 23.2M) and the total walls (steps × measured ms/step). The full 0.5B
  self-forward stream was NOT assembled monolithically — the ms/step is measured on
  the composed path and the total is projected from it (standard self-emu accounting).
- **Which opts composed:** bounded-KV (flat in S), K-batch=128 (forwards=steps/128),
  selective-fp64 (1 fragile block), direct-CAM (O(1) store gather), graphed-FFN — all
  byte-exact together. **The non-shrinking tail = the attention/framing:** kv_rows
  stays ~133 (window + stores) and the ~S-window per forward is structural; that is
  the position-sparse residual (K/V still projected over the window), which caps the
  per-step wall regardless of the FFN sparsity.

## RSS discipline

Streaming sparse build (`sparse_mm`, never `materialize_dense` for the nnz probe):
peak **~1.8-2.4 GB RSS**, well under the 15 GB hard ceiling (harness aborts above it).
The one composed-runner MEASURED run used the non-CFM `dense_kernel` build and hit
**17.3 GB VRAM** (GPU, not RSS) — bounded 582-step run, not the full multi-M-step
run, on the free 24 GB cuda:0. Nothing shrunk for correctness; the recurrent build is
the genuine leanest-stored form, not a cap workaround.
