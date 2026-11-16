# bf16 KV-SCORING on the GENUINE (faithful-attn-evict) path

`C4_FAITHFUL_BF16_SCORE` (DEFAULT OFF) — 2026-08-06

Eke out precision on the FAITHFUL / genuine "actual attention" path (unlike the
efficiency-bound fast path, whose precision lever is ~0 — agents `c88d31ee`,
`a5509a09`).  The faithful path (`C4_FAITHFUL_ATTN_EVICT`) runs a REAL O(S) softmax
over the evicted KV; the GLOBAL memory/stack/LEV CAM heads (block 2 head 23 slope 0,
block 7 head 20, block 11 heads 21/22) score `Q@Kᵀ` over the whole ~113K-row evicted
cache each forward.  This lever half-precisions ONLY that score's K read (V read stays
exact fp32), to halve the BW-critical traffic.

## HEADLINE (honest): byte-exact + genuine, but ~0 end-to-end speedup

The faithful global KV read IS bandwidth-bound as an ISOLATED kernel, but in the REAL
faithful step it is only ~7–8% of the time (block-batching amortizes the O(S) score
across the K steps in a span), so halving it buys nothing end-to-end.  bf16-scoring is
byte-exact-by-absorption (not by winner-preservation) and preserves genuineness, but
the measured faithful speedup is **1.001×**.

## TASK 1 — BW-bound or efficiency-bound?

TWO answers at two granularities (RTX A5000, ~768 GB/s theoretical HBM):

* **Isolated global-head kernel @ doom KV scale (S=113,542 rows, 4 global heads,
  HD=59, fp32):** the `Q@Kᵀ` + softmax1 + `attn@V` read achieves **412 GB/s = 53.7% of
  HBM peak**, and µs/step scales linearly with S.  → **BW-BOUND as a kernel.**  bf16-K
  (V exact fp32) halves the K read; measured isolated speedup **1.29×** at 113K rows,
  1.34× at 200K (the ceiling is 1.33× because with V kept fp32 the KV read shrinks
  0.75× — K/2 + V — not 0.5×).

* **The REAL faithful `verify_blocks` step:** the global KV read is only **6–10% of the
  step wall** across K∈{128,512,2048,8192} (F.linear FFN/proj ~15–24%, attention
  score/ctx matmul ~7%, host-side eviction/decode/scheduling ~70–78%).  The O(S) global
  score fires ONCE per K-step span (114 forwards over 3,949 steps at K=8192), not per
  step — block-batching already amortized the read away.  → **the faithful STEP is NOT
  KV-read-bound; it is host/eviction-bound.**

Bytes/step (amortized): ~1.5 MB/step of global KV read at doom scale.

## TASK 2 — CAM-scoring margin: bf16-safe or aliasing?

The global CAM winner-gap (raw score top1−top2) is bimodal: an exact-address-match row
scores ~9.49M (median gap 9,486,828 over dominant rows) — astronomically above bf16's
8-bit-mantissa quantum — but there is a low tail (min dominant gap 4.0).

* A naive raw-argmax comparison shows the bf16 winner "flips" on ~6.4% of dominant
  rows.  **This is a MISLEADING proxy:** the flips are at rows whose softmax1 weight is
  ~0 (the ZFOD sink owns the row) or on heads with W_v=0 — they do not affect the value
  read.  Of the flips, 115,231/126,640 are between rows carrying DIFFERENT V (|ΔV| up
  to 38), yet the decoded output is byte-exact — proving those flips are
  softmax-irrelevant.

* The load-bearing metric is the POST-softmax CONTEXT (the actual value read).
  L-inf(ctx_bf16 − ctx_fp32) on the global CAM head = **5.40** (over the naive 0.5
  nibble margin), yet the DECODED register AX is byte-exact — the register decode
  (`argmax_v(2·v·nib − v²)`) + 8-bit re-quantizer ABSORBS it (same mechanism the #751
  TF32/bf16 FFN-GEMM probe found).  So bf16-scoring is byte-exact **by absorption, not
  by winner-preservation** — a weaker guarantee: the ctx delta is real (~5.4), it just
  lands inside the decode margin on every program tested.

## TASK 3 — prototype: bf16 KV-SCORING with EXACT value read

`local_attention.py` `_attend_group` global branch (window is None): the `Q@Kᵀ`
contraction runs in bf16 (`Qg.bf16 @ Ksel.bf16`), upcast to fp32 for the ALiBi bias /
mask / softmax1 / the EXACT fp32 `attn@V` value read.  Local heads keep fp32 (small
window, not BW-bound).  Runtime-only, no weight authoring.

* **BYTE-EXACT (L-inf=0 on decoded AX):** the whole DIV-free battery
  (imm/add/sub/mul/div/mod/and/shl/eq/lt/lea/bz/bnz/jmp/jsr_lev/si_li) +
  loop_countdown60 (915 st) + nested_14x40 (8,881 st) — `bf16 == fp32 == draft`,
  `accepted_steps == step_count` on every case.  Reproduced on nested_12x33 (6,355),
  nested_9x50 (7,066), loop_cd120 (1,815), nested_20x20 (6,679) — all byte-exact.
* **GENUINENESS (scenario E):** planted wrong read (true mem[200]=66, draft's LI
  resolves to a wrong @201=777).  bf16-score faithful CATCHES it at step 5
  (`got_ax=66 ≠ want_ax=777`), identical to fp32 faithful — genuine computation
  preserved (direct-CAM rubber-stamps this; both faithful paths reject it).
* **SPEED (nested_10x24, ~113K live cache = doom analog):**

  | K | fp32 µs/step | bf16 µs/step | speedup | vram | match |
  |---|---|---|---|---|---|
  | 2048 | 7,133 | 7,128 | **1.001×** | 23.45 GB | YES |
  | 8192 | 7,953 | 7,941 | **1.001×** | 21.78 GB | YES |

  No fps improvement: the KV read the bf16 halves is only ~7–8% of the faithful step.

## TASK 4 — verdict

Selective/mixed variants (fp32 keys + bf16 only the score accumulation, etc.) cannot
change the conclusion: even a perfect 2× on the KV read yields ≤ ~1.05× end-to-end
because the read is ≤ 10% of the step.  The honest conclusion is that the faithful
STEP is not KV-read-bound (block-batching amortized the read), so lower KV-scoring
precision does not speed the GENUINE path — and it is byte-exact only by
nibble-absorption (ctx delta ~5.4), so it trades a real (if program-tested-absorbed)
byte-exact risk for ~0 speed.  **Left DEFAULT OFF.**

## HONEST ONE-LINE

Lower precision does NOT speed the genuine faithful path (1.001×) — the KV read it
would halve is only ~7–8% of the faithful step (block-batching already amortized it),
and while bf16-scoring is empirically byte-exact (L-inf=0 on decoded AX across the
battery + 8,881-step loop) and genuineness-preserving (scenario E caught), it is
byte-exact only by nibble-absorption (context delta ~5.4 > naive margin), so it is not
worth flipping on.

## GOLDEN — unchanged

`069cc32f…` flag-OFF, `069cc32f…` with `C4_FAITHFUL_BF16_SCORE=1`, and with
`C4_FAITHFUL_BF16_SCORE=1 C4_FAITHFUL_BF16_CTX_DIAG=1` — all `069cc32fa7cecfbceae448…`
(runtime-only flags, no weight authoring).

Files: `local_attention.py` (`faithful_bf16_score_enabled()` gate + bf16 global-head
score + inert `C4_FAITHFUL_BF16_CTX_DIAG` byte-safety accumulator);
`_agent_faithful_bf16_score_verify.py` (byte-exact battery + CAM margin + scenario E +
speed).
