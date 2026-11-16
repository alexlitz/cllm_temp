# SHALLOW-WIDE DIVMOD MENU — ranked candidates for the "width via earlier-FFN" strategy

Characterization only. Off-build-path (docs + numeric reference); golden `174ece66`
untouched; peak RSS 2.18 GB (< 4 GB). All byte-exact envelopes MEASURED on the
numeric datapath (existing measure harnesses + reference), NOT projected — except
the whole-ISA depth column, which is a PROJECTION conditioned on the width-absorption
strategy working (that feasibility is the other agent's job).

## What "physical depth" means here (the honesty rule)

"Physical depth" = the true constructed-block **critical path with width set free** —
collapse any set of blocks that write INDEPENDENT residual places (no data dependency
between them) into ONE block; keep only the true sequential data-dependency chains.
This is NOT the stored/applied block count (which counts width and per-place fan-out).

The load-bearing distinction the task demanded: a candidate's stored block count is
mostly **per-digit GLUE** (subtract-back / normalize / borrow / lane-form) that is a
SEQUENTIAL running-remainder recurrence — that glue does NOT collapse when width is
free. Only the parallel-place parts collapse. Measured glue-vs-width splits below.

## Measured stored-block ledgers (the raw material)

| impl (measured) | stored blocks | per-digit structure | byte-exact |
|---|---|---|---|
| radix-16 long division (`nibble_alu32.compile_divmod_blocks`) | ~262 | 21/iter × 8 (shift,gteq,qd,qcopy,qb,6×qbc,9×sub,r2r) | ref 23242/23242 |
| radix-16 **lean** (`div_radix16_lean`) | 80 (17 stored, 80 applied) | 9/iter × 8 + 8 KB/init/final | 875/875 fp64 **and** fp32 |
| radix-256 SRT (`div_radix256_est_measure`) | 90 | 18/iter × 4 + 9 norm + 9 epi | 4084/4084 fp64; **fp32 1188/1200** near-floor |
| const-divmod digit-rec (`const_divmod_digitrec`, b const) | 74–122 | 9–15/nibble × 8 | 2006/2006 (b=1000) |
| **log-sink block-baked** (`nibble_logsink_blocks`) | **127** | 8 recip-core + 100 decompose-glue + 16 schoolbook + 2 refine + 1 final | ref 30312/30312 |

Key honesty finding on the log-sink: the "~11–14 block" figure in the docstrings is the
NUMERIC-DATAPATH op count, not the neural physical depth. The actual `compile_logsink_blocks`
is **127 blocks** — only **8** are the shallow reciprocal core; the other **119** are
per-nibble decompose peel (100) + schoolbook `q·b` verify (16) + a refine loop (2) + finalize (1),
because the current build re-decomposes to nibbles and re-verifies via schoolbook TWICE.
This is symmetric to the radix-256 "52-block" story: the depth is glue, not threshold width.

## Width-free CRITICAL-PATH ledgers (the shallow-when-width-is-free numbers)

The reformulations below keep the SAME numeric algorithm (verified byte-exact) but
collapse the parallel-place blocks (all 8 nibble extracts in one block, one wide
partial-product bank instead of a per-place carry ripple, a log-depth carry-tree
instead of a serial ripple). What survives is the true data-dependency chain.

**#1 Reciprocal × dividend (log-sink core), width-free — 11 blocks**
```
s1 1/b via softmax1 sink        (attn; b-dependent, precomputable)   1
s2 Newton lift r·(2−b·r)        (mul then madd, chained)             2
s3 qf = a·r  single wide PP bank + carry-tree(log)                   2
s4 magic floor (qf−0.5)                                              1
s5 q·b verify  wide PP bank + carry-tree(log)                        2
s6 rem = a−q·b ; flags [rem<0][rem≥b]                                1
s7 ±1 correct (q±1, rem±b)                                           1
s8 decompose q,rem → result nibbles (parallel peel, independent)     1
```
Numeric datapath verified byte-exact **45180/45180** (full-32-bit random + boundaries
b∈{1,2^k,≈256,large-q} + small-b large-quotient regime).

**#2 Case-split small-b table (b≤256) + big-b reciprocal — 12 blocks**
Small-b path is a ~2-block `(place,b)→(q,r)` CAM; big-b path IS candidate #1; +1 mux.
Critical path is bounded by the big-b path (11) + mux = 12. Byte-exact = union of the
two paths' envelopes (both exact; see #1 and the small-b table is trivially exact ≤256).

**#3 Radix-2¹⁶ CAM, 2 digits — 9 blocks (SHALLOWEST, widest)**
2 byte-pair digits, each a chained estimate→q·d→correct (~3) + normalize(1) + epilogue(2).
The running-remainder recurrence is only 2 iterations, so the chain is short. Byte-exact
envelope: **needs fp64** (div accMax = radix² = 4.29e9 > fp32 2²⁴). Bank width = 65536.

**#4 Radix-256 CAM, 4 digits (SRT) — 26 blocks**
MEASURED 18/iter is mostly per-digit glue; the parallel parts (lane-form/split/select)
collapse but the running-rem recurrence (shift→estimate→q·d→borrow ≈ 5/iter) is a hard
chain: norm(3) + 4×5 + epi(3) = 26. Byte-exact fp64 4084/4084; **fp32 only near-floor
(1188/1200 single-row)** — fp32 is NOT byte-exact at radix 256 through the neural forward.

**#5 Log-add-exp multiply feeding #1 — 13 blocks**
Replaces #1's s3/s5 wide PP banks with log-tbl→add→exp-tbl (3 chained each). Width =
chunked log/exp tables (transient FFN-intermediate), byte-exact per 11–13-bit chunk.
Net = #1 with s3:3, s5:3 = 13.

## Width / precision / transience envelope (from `opconfig` accMax = r² for DIV/MOD)

| radix | 32-bit digits | CAM bank width | div accMax (r²) | min precision | fp32 exact? |
|---|---|---|---|---|---|
| 16 | 8 | 16 | 256 | bf16 | yes |
| 256 | 4 | 256 | 65 536 | fp32 | yes (numeric); near-floor through neural fwd |
| 4096 | 3 | 4 096 | 16 777 216 | fp32 (2²⁴ boundary) | boundary |
| 65536 | 2 | 65 536 | 4 294 967 296 | fp64 | no |

The candidate-band width in ALL radix approaches lives in the **FFN INTERMEDIATE**
(the difference-min / SRT candidate LUT), NOT the residual — the residual only carries
the SELECTED limb + running remainder. So the wide bank is **transient** (FFN-intermediate/KV),
which is exactly the earlier-FFN accumulation target and avoids the persistent-residual OOM trap.

## THE RANKED MENU

base ≈ 10 (fetch/decode/framing/reciprocal-setup layers that already exist in the step);
whole-ISA single-pass depth = base + divmod width-free critical path (PROJECTION,
conditioned on the accumulation absorbing the width).

| rank | candidate | phys depth (width-free) | bank width | chunkable? | b-precomputable? | transient/persistent | byte-exact envelope | whole-ISA (base 10) | ≤24 (0.5B)? | ≤28 (1.5B)? |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **#3 radix-2¹⁶ CAM, 2-digit** | **9** | 65 536 (widest) | yes (per byte-pair) | partial (recip-scale, b-dep) | transient (FFN-int) | fp64 only; radix² = 4.3e9 > 2²⁴ | **19** | yes | yes |
| 2 | **#1 reciprocal × dividend (log-sink)** | **11** | 1×wide PP bank (~2×8 nibble cols) | yes | **yes** (1/b is pure b) | **transient** | **fp64, 30312/30312 + 45180/45180 width-free** | **21** | yes | yes |
| 3 | #2 case-split table + big-b recip | 12 | 256-CAM ∥ #1 bank | yes | yes (both b-keyed) | transient | exact (both paths) | 22 | yes | yes |
| 4 | #5 log-add-exp mul feeding #1 | 13 | chunked log/exp tbls | yes (11–13-bit chunks) | yes | transient | exact per chunk | 23 | yes | yes |
| 5 | #4 radix-256 CAM, 4-digit SRT | 26 | 256 | yes | partial | transient | fp64 4084/4084; **fp32 near-floor** | 36 | no | no |
| — | radix-16 lean (robust baseline) | 40 | 16 | yes | no (per-digit compare) | transient | fp32 **875/875** exact | 50 | no | no |
| — | const-divmod digit-rec (b const) | 74 | 16 | no (running-rem chain) | n/a (b baked) | transient | 2006/2006, fp32 ceiling b≲12k | 84 | no | no |

## Best candidate to hand to the width-accumulation strategy: **#1 reciprocal × dividend (log-sink core)**

Not #3, despite #3 being 2 blocks shallower. Rationale (the accumulation-fit criteria:
shallow + chunkable + **b-precomputable** + **transient**):

- **b-precomputable is the decisive axis.** #1's entire wide part is `1/b` and the
  `a·(1/b)` / `q·b` partial-product banks — all keyed on `b`, which is read at decode.
  The reciprocal and its Newton lift can be computed in the earlier fetch/decode layers
  the moment the divisor is known, so the wide bank is fully precomputable and can be
  accumulated across the base layers exactly as the strategy wants. #3's radix-2¹⁶ SRT
  candidate band is only PARTIALLY b-precomputable (the estimate depends on the running
  remainder = a-dependent), so more of its width must wait.
- **Transient, not persistent.** #1's wide banks are single partial-product LUTs that
  live in the FFN intermediate and are consumed the same step — never parked in the
  residual. This is the anti-OOM property (persistent residual is the 108 GB trap).
- **Byte-exact envelope is the strongest.** #1 is byte-exact fp64 across 30312/30312
  (block reference) and 45180/45180 (width-free reformulation) over the full 32-bit
  range including large-quotient small-b — the regime SRT/radix approaches struggle with.
  #3 and #4 need fp64 anyway (radix² overflows fp32) and #4 is only near-floor in fp32,
  so #1 gives up nothing on precision while being far more accumulation-friendly.
- **11 blocks + base 10 = 21 → fits ≤24 (0.5B) and ≤28 (1.5B)** IF the wide banks are
  absorbed. This is a projection, not a fit.

Candidates that PROJECT ≤24 once width is absorbed: **#3 (19), #1 (21), #2 (22), #5 (23)**.
All four also clear ≤28. #4 (36), radix-16 lean (50) and const-divmod (84) do NOT —
their depth is a genuine running-remainder recurrence, not absorbable width.

## Caveats (do not read as a fit)

- The whole-ISA column assumes the accumulation actually absorbs the wide bank into the
  ~10 earlier layers' spare intermediate capacity. That feasibility is unproven here.
- base ≈ 10 is the fetch/decode/framing floor asserted by the strategy brief, not
  re-measured in this pass.
- The width-free critical-path numbers are reformulations of the MEASURED algorithms
  (each verified byte-exact numerically); they are NOT the current stored block counts
  (127 for log-sink, 90 for radix-256) — those are the width-carrying builds.
