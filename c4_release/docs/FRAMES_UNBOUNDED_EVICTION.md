# Frame networks: arbitrary positions + bounded KV cache

*[draft — AI-written, pending review]*

Branch `feat/frames-unbounded-eviction` (off `minflop-canonical` 903de11e), 2026-11-25.
Code: `c4_min/minparam_frames/` — `core.py` (Runner), `frame.py`, `evict.py`, `long_run.py`,
`spec_evict_check.py`, `mutant_check.py`, `proofs/check_unbounded.py`. Gates ran from the frozen
worktree at commit `fd1d7046` (weights identical to the branch tip; the later commit `059167ee`
fixes only the speculation-rollback path, see §5).

**No existing build changed.** The bounded builds still produce their fingerprints (`67c15c67`,
`6844352e`, I/O `74cb0371` / `bd21c0c4` / `fe150408` / `ffb07cc1`). The new versions are
`build(unbounded=True)` (+ `io=`):

| unbounded build | fingerprint | stored / unrolled non-zero weights |
|---|---|---|
| fp64 | `a0edd29c` | 2,107 / 3,629 (+108 over the bounded build) |
| fp32 | `514959f5` | 2,006 / 7,639 |
| fp64 I/O neural / tool | `958136bd` / `a4c0c7f0` | 3,128 / 6,195 · 3,132 / 6,194 |
| fp32 I/O neural / tool | `b0b4387d` / `ba3d8acd` | 2,939 / 10,430 · 2,943 / 10,429 |

## Short answer

* **Positions.** In the unbounded builds a position reaches the network in only two ways:
  * the positional lane `P = row mod 2^22`, which replaces the absolute row index;
  * each head's ALiBi distance, computed as an exact integer. The memory heads clip it to a cap
    (2^33 in fp64, 2^24 in fp32), the way T5 caps its relative-position buckets.

  The 2^24 fp32 position ceiling is gone. fp32 was token-exact on 88 programs with rows starting
  at 2^24−3,000, 2^31+5 and 2^40+7, and on a 10.7M-token run from row 12.78M to 23.5M.
  The bounded fp32 build fails at row 16,777,219, three rows past 2^24 (negative control).
* **Eviction.** Proven exact, and the cache is bounded by
  live words × memory heads + program length + 40:
  * (D) dominance: drop an entry when a later entry with a bit-identical key is at least `g` rows
    newer. Its weight is then exactly 0 for every later query.
  * (Z) zero words: a memory entry whose value is exactly 0 and is the only entry with its key is
    not kept.
  * Non-support rows are never cached.
* **Gates (every token vs the reference):**
  * 1,096 corpus with eviction on: **1096/1096** on fp64 and on fp32, 2,819,436 tokens each.
  * 88 corpus, full cache vs eviction: residuals bit-identical, 88/88 on each build.
  * I/O sets with eviction: 24/24 programs on each build.
  * Speculation with eviction: 16/16 runs equal to plain decoding.
  * Mis-evicting mutants: all caught.
  * 10.7M-token runs on both builds: fp64 from row 0, fp32 from row 0 and fp32 from row 12,777,216 to 23,528,457: **3/3 exact** (10,749,621 tokens each, exit 23)
* **Doom title boot→HALT on the frame networks: not done, and not feasible.** The block is the
  frame codec (16-bit instruction index, opcodes outside the frame vocabulary), not the cache or
  the position limits (§7).

## 1. Audit: position dependence and need for past entries (bounded builds)

The bounded builds take positions two ways: lane `P = row` (absolute) and the evaluator's ALiBi term
`rho·(dt(r) − dt(r_i))`. The table lists every head (45 in the base builds, 55 in the I/O builds):

| head family (count base / I/O) | T, rho fp64 · fp32 | where position enters | rows it needs | ceiling in the bounded build |
|---|---|---|---|---|
| marker (1/1) | 2^15, 1024 · 2^12, 128 | value = `P` → `PM`; `dist = P − PM` feeds 9 detectors | latest marker only | fp32 `P` is exact only below 2^24 → **role decode breaks at 2^24** (measured: first bad token at row 16,777,219) |
| gather_byte / gather_flag (31/27) | 2^13, 32 · 2^10, 8 | ALiBi only | previous frame's role row | dt(r) − dt(r_i) is inexact past 2^24 in fp32 |
| emit (1/2), HALT gather | 2^13, 32 · 2^10, 8 | ALiBi only | latest step row | same |
| prog_byte / prog_op (7/7) | 2^12, 128 · 2^10, 32 | ALiBi only | latest instruction-entry row; keys are used only at (MIN,7) rows | — |
| fetch (1/1) | 2^12, rho 0 · 2^10, rho 0 | none (content only) | **every program entry** (unique keys) | program ≤ 65,536 instructions (16-bit index) |
| memory (4/16) | 2^40, 32 · 2^30, 16 | ALiBi only (latest-wins) | **the latest write of every live address** | hit logit T/2 − rho·age reaches the sink at age **1.7·10^10 rows (fp64) / 3.4·10^7 rows (fp32)**: an older word then reads as 0 |
| instart (–/1, I/O) | 2^32, 128 · 2^28, 32 | value = `P` → `PIN`; `INIDX = P − PIN − 1` | last program row (prompt) | used only on input rows, which sit in the prompt |

Every head except fetch and memory needs only the newest flagged row, plus rows newer than it by
less than `g`. Fetch needs the program. Memory needs one entry per live address. None of them needs
the token history.

## 2. What the unbounded builds change (U2: proven cell for cell)

`proofs/check_unbounded.py` U2 compares each unbounded build with its bounded build. Lanes are
compared by creation order, because auto-numbered names shift. The builds are identical (embedding,
unembedding, every unit and head, every constant, every sublayer) except for:

1. **Periodic positional lane:** `x[P] = row mod 2^22`. Each of the 9 dist detectors `D_d` gets a
   second exact tent at `d − 2^22`, so `D_d = [(P − PM) mod 2^22 == d]` (27 relu units, +108
   weights).
2. **Capped memory distance:** memory heads use `min(age, dcap)`, with dcap = 2^33 (fp64) and
   2^24 (fp32). Below the cap the logits are bit-identical to the bounded build's.

The evaluator change is shared by both kinds of build. The distance `r − r_i` is computed as a
Python integer, clipped, then converted (`d.astype(dt)`). For the bounded builds this is
bit-identical to the old `dt(r) − dt(r_i)` wherever the old value was exact (always in fp64, and
below 2^24 in fp32). Their gates therefore stand, and their fingerprints reproduce.

The I/O input index `INIDX = P − PIN − 1` is unchanged. Input rows sit in the prompt, in rows
0 .. < 2^19 + 2^21 + 2 < 2^22, where `P = row`. Limit: an I/O run must start at a row that is a
multiple of 2^22. Runs start at 0, so this holds.

## 3. Eviction and its proof

Three criteria. The host decides with only the cached key bytes, the cached value bytes (Z only),
row indices and a per-head constant `g` (`evict.dominance_gap`). It computes no value that enters
the model.

* **(S) static.** Rows whose support flag is 0 are never cached. Their logit is ≤ −T/2 with
  m ≥ 0, so their weight is exactly 0 (`check_heads` "nonmatch"). This is the existing fast
  evaluator.
* **(D) dominance.** When support row j joins a head with rho > 0, the runner drops every cached i
  with a bit-identical key vector and j − r_i ≥ g.
  * Identical keys give an identical content score s (exact in any summation order, check_heads).
  * So l_i − l_j = −rho·(r_j − r_i) up to rounding.
  * U4 shows exp(fl(l_i − max(0, l_j))) == 0 in the evaluator's own float operations. Since
    m ≥ max(0, l_j), den ≥ 1 and fl/exp are monotone, row i's weight is exactly 0.
  * This holds for every query distance, and for capped heads while the newer row is within
    cap − g of the query.
  * How U4 checks it:
    * Where every logit is exactly representable (all fp64 heads, all fp32 recency heads), by an
      exact-arithmetic argument.
    * fp32 memory heads: exhaustively, over all 16,777,202 query distances.
  * Gaps g:

    | build | marker | gather / emit | prog / instart | memory |
    |---|---|---|---|---|
    | fp64 | 1 | 24 | 6 | 24 |
    | fp32 | 1 | 14 | 4 / 5 | 15 |

* **(Z) zero words.** A memory-head entry whose value vector is exactly 0 and is the sole entry
  with its key is not kept. Read, it returns 1.0·0 = 0. As a miss it returns sink-only = 0.
  These agree up to the sign of zero, which no cell can observe (no lane is a divisor and none is
  copysign'd). The 88-program full-cache vs eviction gate is bitwise anyway.

**Theorem (bounded runner, any run length).**
* U5 shows g ≤ 32 for every memory head. Two writes to one byte address are ≥ 32 rows apart in the
  frame stream (≥ 35 in the base builds). So (D) always removes the older entry at insertion, and
  each address keeps at most one entry.
* A single matching entry at ANY age d gets logit ≥ fl(T/2 − rho·dcap): 2^38 (fp64), 2^28 (fp32).
  That beats the sink, so its weight is exactly 1. Non-matching entries weigh 0.
* Recency heads equal the full-cache network by (D) at every distance (no cap).
* So every read of the bounded runner equals the latest write, or 0, at any age and any position.

**Full-cache network (no eviction) with caps:** exact whenever the newest same-address write is
within cap − g rows of the read. Beyond the cap, duplicate writes tie. This is a measured negative
control:
* With a test cap of 2,048, no eviction diverges at token 232,546 on both builds.
* With eviction on, the same build is exact on all 391,861 tokens (`ctrl_*_dcap2048_*.json`).

At the real caps the full-cache horizon is 8.6·10^9 rows (fp64) / 1.68·10^7 rows (fp32). The
bounded runner has no horizon.

**Cache bound** (measured, fast evaluator; the exact per-role counts):
* marker 1 + gather_byte 28 + gather_flag 3 + prog_byte 6 + prog_op 1 + emit 1 = **40 constant**;
* plus fetch = **number of instructions**;
* plus memory = **(4 base / 16 I/O) × live non-zero words (bytes for I/O)**.

On the long run the memory entries were exactly 4 × the reference machine's live non-zero words at
every sample (host analysis of the reference stream, never fed to the model).

## 4. Proofs (queue `~/c4_runs/proof_queue/done/`)

| queue id | verdict |
|---|---|
| `fub-{fp64,fp32}{,-neural,-tool}-unbounded-check` (U1–U5) | **PROVEN 6/6** (~10 s each) |
| `fub-*-heads` (check_heads on the unbounded builds) | **PROVEN 6/6** |
| `fub-fp64{,-neural,-tool}-embed-unembed-exh` | **PROVEN 3/3** |
| `fub-fp32{,-neural,-tool}-embed-unembed-exh` | r1 **REFUTED** (domain error in the check, not the weights): E2 places P − PM up to 2^24, but in this build P, PM < 2^22; past ~2^23 the wrap tent's pre-activation exceeds 2^24 and rounds in fp32. r2 restricted to [0, 2^22) (negative side = U3): **PROVEN 3/3** (`-r2`) |
| `fub-fp64-stepcore-z3` | **PROVEN** (869 s): all 30 opcodes, float exact, negative controls refuted |
| `fub-fp32-stepcore-z3-divmod` | **PROVEN** (1,092 s) |
| `fub-fp32-stepcore-z3-nodiv` (28 opcodes) | **PROVEN** (4,195 s) |
| `fub-fp64-recip-bound` | **PROVEN** |

The step core is cell-for-cell the bounded build's (U2), so the bounded build's proofs
(`mpframes-*-stepcore-*`, `mpfio-*`) already cover it. The step-core jobs above re-prove it on the
new weights.

## 5. Gates (every emitted token vs the 0.5B reference stream)

Local, nice 10, frozen worktree `fd1d7046`. Per-program JSONs in
`analysis/minparam_frames/unbounded/`. The driver's `results.json` has the `PROOF_RESULT` line of
every job.

| gate | fp64 unbounded | fp32 unbounded |
|---|---|---|
| **1,096 corpus, eviction on** | **1096/1096**, 2,819,436 tokens | **1096/1096**, 2,819,436 tokens |
| 88 corpus: dense full-cache vs fast + eviction, bit-identical residuals | **88/88** | **88/88** |
| 88 corpus, eviction, rows start at 2^24−3,000 / 2^31+5 / 2^40+7 | **88/88 ×3** | **88/88 ×3** |
| I/O neural asm + argv / print / stdin, eviction | **6/6, 6/6, 6/6** | **6/6, 6/6, 6/6** |
| I/O tool small / tool_cat_file (22 re-prefills), eviction | **5/5, 1/1** | **5/5, 1/1** |
| speculation + eviction (honest, empty, every 97th byte flipped, shifted drafts; programs 575, 900) | **8/8** == plain | **8/8** == plain |
| mutants: keep-old-row / age-evict memory > 4,096 rows | caught (token 0 / 5,503) | caught (token 0 / 5,503) |
| negative control: bounded build, rows from 2^24 − 3,000 | (fp64 has no 2^24 limit) | **fails** at row 16,777,219 |
| **10.7M-token run** (see below) | **exact**, 10,749,621 tokens, rows 0 → 10,751,241 | **exact ×2**: rows 0 → 10,751,241 and 12,777,216 → 23,528,457 (10,749,621 tokens each) |

**How the gates caught a bug.** `spec_evict_check` found one: the rollback restored an evicted row
that was itself being rolled back. It is fixed in `059167ee`. Plain decoding (every other gate) never
truncates, so no other gate is affected.

**Long run** (`long_run.py`). The program does memory churn on 192 words at 0x20000, writes a zero
word every 5th iteration, makes function calls with MUL/DIV/MOD in each iteration, and keeps one
word written at the start that is read at the end. Size: 2,600 iterations = 307,132 steps =
10,749,621 tokens, exit 23. Every token is compared as it is produced. The cache curve is sampled
every 100k tokens.

*[filled at integration 2026-12-05 from the committed result JSONs `analysis/minparam_frames/unbounded/long_*.json`]*

| run | start row → final row | tokens checked | exact | max cache rows | max live words | cache at end (memory entries) |
|---|---|---|---|---|---|---|
| fp64 `long_fp64_r0` | 0 → 10,751,241 | 10,749,621 | yes (first_bad none) | 1,050 | 203 | 1,022 (784) |
| fp32 `long_fp32_r0` | 0 → 10,751,241 | 10,749,621 | yes | 1,050 | 203 | 1,022 (784) |
| fp32 `long_fp32_r12777216` | 12,777,216 → 23,528,457 | 10,749,621 | yes | 1,050 | 203 | 1,022 (784) |

The cache stays between 598 rows (first sample, 100k tokens) and 1,050 rows over the whole run; at
the end 12,358,702 entries had been dropped by dominance and 4,472 by the zero-word rule.

**Speed** (one thread, fast evaluator, eviction on, load average ~90–120): fp64 1.53 ms/token (16,405 s for 10.75M tokens); fp32 2.10 ms/token from row 0 (22,544 s) and 2.02 ms/token from row 12.78M (21,669 s).
Eviction keeps the per-token cost flat: the recency heads hold 1 entry instead of growing.

## 6. What remains

* **Live words still cost cache.** The memory-head cache grows with the program's live memory. That
  is the stated bound, not a leak.
* **Rows within g of each other.** Same-key rows closer than g stay cached until a later row
  dominates them. In valid streams this happens only to the marker head (g = 1) and is bounded.
* **I/O runs** must start at a row that is a multiple of 2^22 (input-index rows live in the
  prompt).
* **Program size.** The program is ≤ 65,536 instructions (fetch index): a codec limit, unchanged.
* **perf/spec-frames.** That branch's batched chunked-verify `BatchRunner` does not yet have the
  eviction log. To compose the two, it would need the `Runner.truncate`/`commit` semantics used here.

## 7. Doom title boot→HALT on the frame networks

Not run. These are measured facts about the program and the codec, not projections:
* The translated Doom title run is **97,552,051 steps** (`DOOM_ON_MINPARAM_SHIPPED.md`), which is
  3.41·10^9 frame tokens (derived: × 35).
* perf/spec-frames' `doom_probe.json` reports 863,695 translated instructions, while the frame
  prompt encodes 16 index bits (max 65,536). It also reports opcodes 40, 41, 64 and 65 outside the
  frame vocabulary.
* Doom needs LSEEK and PUTCHAR, which the frame I/O protocol lacks.

So Doom is blocked by the codec, independent of this branch. At the measured 1.4–1.9 ms/token, the
token count alone is ~60 CPU-days per run (derived).

## 8. Proposed FEATURE_MATRIX / STATUS_MAP text (the owner decides)

* **Context / run length** (fp64, fp32 frame builds):
  "Unbounded-position frame builds (`build(unbounded=True)`): positions enter only as row mod 2^22
  and integer ALiBi distances; memory heads cap the distance. Token-exact on 10.7M-token runs on
  both builds (fp32 from row 12.78M to 23.5M, past the old 2^24 ceiling) and at start rows
  2^31, 2^40. Bounded builds: fp32 exact below 2^24 positions; memory age horizon 3.4·10^7 rows
  (fp32) / 1.7·10^10 rows (fp64)."
* **KV cache** (fp64, fp32 frame builds): "Proven-exact eviction (dominance + zero words;
  `check_unbounded` U4/U5, PROVEN). The cache is bounded by 40 + program length + memory heads ×
  live words, independent of run length; 1096/1096 with eviction on (2,819,436 tokens per build);
  full cache vs eviction residuals bit-identical on 88/88."
* **STATUS_MAP:** "frame networks: arbitrary run length with bounded KV — done (branch
  feat/frames-unbounded-eviction); Doom on frames — blocked by the frame codec (16-bit
  instruction index, missing opcodes), not by the cache."
* **Package proposal:** ship the unbounded builds as new frame versions next to the bounded ones.
  Use the evicting fast runner as the default decode path. Keep the dense full-cache evaluator as
  the literal reference. No package files were changed here.
