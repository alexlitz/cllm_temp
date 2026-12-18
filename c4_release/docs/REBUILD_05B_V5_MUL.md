# REBUILD_05B_V5_MUL — v5 + exact MUL: the combined 0.5B candidate, gates, proofs, order gaps

*[draft — AI-written, pending review]*

Branch `rebuild/05b-v5-mul` (worktree `~/c4_wt/v5-mul`), off `minflop-canonical` 1f330a48. Outputs are in
`~/c4_runs/v5_mul/`; scripts in `analysis/rebuild_05b_v5_mul/`. Both candidates
are existing opt-ins (`fixes=('mul',)` composed with `version=5`); the only builder addition is the
research opt-in fix `cmp` (§4.5). The certifier gained two sound, opt-in extensions (bounded-KV
visibility, lemma RDO) and two looseness fixes (§4).

## Short answer

* **Hashes.** v5c+mul `78075c1e…` (plain v5c layout); v5i+mul `380633b4…` (v5i = I/O + signed DIV/MOD +
  selector weights 2,½,1,2 + L0 g0 veto, plus `mul`). Both differ from their bases only in the MUL units.
* **Gates: all requested gates pass on both** (every emitted token vs the reference; eviction +
  speculation; no compaction): corpus 1,096/1,096 each (2,819,436 tokens); DIV/MOD 464/464,
  5,200/5,200, edge 20,402/20,402 each; teacher-forced MUL 482 programs / 85,147 positions each;
  long jumps: v5i+mul at 16.7M 182/184 (the two misses are the 111,476-token program, wrong first at
  absolute position 16,777,218 = 2^24 + 2, the fp32 RoPE limit), v5c+mul at 14M 184/184; I/O on v5i+mul:
  asm 5/5, argv 1/1, print 6/6, stdin 6/6 (incl. interactive), stdout == reference == gcc.
* **Proofs re-run on the combined weights: all PROVEN** (queue): MUL order-free and npz provenance on
  both; readouts 8/8, memcam and selector bank on both (v5c+mul bank 12/12 shards for N < 12,582,912,
  the v5c range; v5i+mul 16/16, N < 2^24); L0 g0 veto on v5i+mul.
* **Order gap `chained` 196–199: closed by v5's design** — certified by the CIF with bounded-KV
  visibility and lemma RDO (`v5mul-cif-divgate-1of4` PROVEN; the whole 34-program divide gate 4/4 and the
  11-program memory set PROVEN). The no-eviction control fails at exactly 196–199. The certificate holds
  for F′ = F with exact-max softmax on the two readout heads (up to 8 online rescales also certify; 16 do
  not), §4.2.
* **The 16 `ogmul-cif-c88-short-*` INCONCLUSIVEs were not sizing.** Every job finished in time and
  memory; 36/79 programs failed: memory reads, plus a "cascade from position 41" that was a certifier
  bug (a tight bound skipped for streams > ~790 tokens), now fixed. Jobs are now per program. On
  v5c+mul: 67/79 PROVEN, 7 not (all the comparison-flag class), 5 long programs still queued.
* **What remains on v5+mul:** a comparison-flag soft unit (NFLG at L8, ON at silu(20), read with gain
  20,480): 7 corpus88 programs fail at one or two positions each. The research fix `cmp` (6 units,
  proven exact) certifies all 7 and passes every gate run on it so far (§4.5).
* **Recommendation (§5):** yes, a v5-family build with `mul` should become the next default, in the v5i
  line (selector weights 2,½,1,2: proven to 2^24) rather than the plain v5c layout, ideally with `cmp`
  once its gates finish — subject to the owner accepting v5's two protocol changes.


## 1. Builds

| build | how | state-dict sha256 | non-zeros |
|---|---|---|---|
| v5c (reference) | `build(version=5)` | `b64acf40…` | 863,971 |
| **v5c+mul** | `build(version=5, fixes=('mul',))` (plain v5c layout, unsigned, bank weights 1,1,1,1) | **`78075c1eb939a27af5b8b5abad7306f741bf1fe9a10b4a8c6cfc2cf6bd7212eb`** | 864,499 |
| v5i (reference) | `build_io('neural', version=5)` + signed + SELW 2,½,1,2 | `b5c793ba…` | 891,634 |
| **v5i+mul** | the same with `LLMVM_05B_FIXES=mul` | **`380633b4ddbdf1b8f4768a9d3c187f44c785a9d6827d8c121d31fb3215d8c87e`** | 892,162 |
| v5c+mul+cmp (research, §4.5) | `build(version=5, fixes=('mul', 'cmp'))` | `33e904b6a8b342632a25162512badefddd376c2db2f67ab6f47c0904bb5ced38` | 864,499 |
| v5i+mul+cmp (research) | v5i+mul with `LLMVM_05B_FIXES=mul,cmp` | `7621d7b1787d249b6ea6f3a0825904b1ee24eaf54f8f4693740279bca865e2c7` | 892,162 |
| v5h+mul | v5i+mul without the L0 g0 veto (`IO._NO_L0G0_VETO`; base of the veto proof only) | `45e9377d49910b98b59f8667bc7ce653494b9fc6b580d1abcc76d1224387e4de` | 892,146 |

* The integration run's `e3f2017c` was `build(version=5, fixes=('mul',))` on the then-broken v5 default
  (v5f layout). With `build(version=5)` = b64acf40 again, the plain-layout candidate is `78075c1e`.
* `npz_diff.py` against the reference exports: both candidates differ from their bases **only** in the
  MUL units (L8 unit 2082; L10 products 5..532; L11..L18 column banks: 98, 224, …, 992 units), the
  same supports and the same +528 non-zeros as v4 → v4+mul. No attention tensor and no v5 / I/O /
  signed tensor changes.
* Build: `PYTHONPATH=. python analysis/rebuild_05b_v5_mul/build_v5mul.py v5c_mul|v5i_mul|v5h_mul OUT.sparse.npz`.

## 2. Gates (every emitted token vs the reference VM; eviction + speculation; no compaction)

Runner `c4_min/run_v5_gate.py` (lean bounded-KV), `--spec`, `--max-steps 100000`. GPU runs: one
process on cuda:1 (`gpu_gates.sh`, waits for free memory, resumes). CPU shards: queue TEST jobs
(`gate_job.py`, `tf_v5.py`, `io_job.py`). v5i+mul runs use the signed reference (`LLMVM_SIGNED_DIVMOD=1`).

| gate | v5c+mul 78075c1e | v5i+mul 380633b4 (signed reference) |
|---|---|---|
| corpus 1,096, every program to HALT | **1,096/1,096** (2,819,436 tokens; max 1,510 cached rows) GPU | **1,096/1,096** (2,819,436 tokens; max 1,581 rows) GPU |
| DIV/MOD 464 former step-2 failures | **464/464** GPU | **464/464** GPU |
| DIV/MOD fresh, seed 20261125 (2,000 + 600 pairs × 2) | **5,200/5,200** GPU | **5,200/5,200** (4 CPU queue shards) |
| DIV/MOD edge (10,201 pairs × 2) | **20,402/20,402** GPU | **20,402/20,402** (8 CPU queue shards) |
| teacher-forced MUL (225 edge pairs, 256 random, MUL/SHL/SHR chain; bounded KV; `tf_v5.py`) | **482/482, 85,147 positions** | **482/482, 85,147 positions** |
| teacher-forced memory set (11 dup-gap programs + `chained`) | **11/11, 4,981 positions** | **11/11, 4,981 positions** |
| long jump, corpus shards 0–1 of 12 | jump 14,000,000: **184/184** | jump 16,700,000: **182/184**; both misses = `corpus1096:732`/`745` (111,476 tokens), first wrong token 76,845 at absolute position 16,777,218 > 2^24 (fp32 RoPE collision, REBUILD_05B_V5_UNBOUNDED §7); the 182 runs that stay below 2^24 are exact |
| I/O asm (incl. the READ request), argv | — | **5/5, 1/1** |
| I/O print (hello, print_ints, print_chars, print_loop_sum, print_strings, print_widths) | — | **6/6**, stdout == reference == gcc (one queue job per program) |
| I/O stdin (echo, upper, read_buffer, sum_numbers, count_lines, interactive with 2 mid-run requests) | — | **6/6**, stdout == reference == gcc |

Notes.
* The 464 / fresh / edge / corpus results are the same counts as v5c and v5h (REBUILD_05B_V5_UNBOUNDED §5, §10.6).
* The earlier jump gates used programs ≤ 40k tokens; this run includes the 111k-token programs, which is
  why two of them cross 2^24 at 16.7M. Not a regression.
* Runner speed: `fastrows.py` replaces BoundedVM's `row_pos` list by an int64 buffer with an O(1)
  `np.asarray` view (the runner converted the whole list on every speculative forward of every group,
  O(tokens) per frame: the 293k-token program took > 75 min with the GPU 2% busy; after the patch 213 s).
  No semantic change (same exact results). The print/stdin I/O jobs were KILLED_MEMORY at the whole-set
  level (one-shot prefill of the libc prompt: an m × P × P score matrix); they ran one program per job
  with the prompt prefilled in 2,048-row chunks **without** eviction (`fastrows.patch_prefill`), so every
  prompt row sees exactly the rows it sees in a one-shot prefill.

## 3. Proofs on the combined weights (queue)

| job(s) | weights | verdict |
|---|---|---|
| `v5mul-v5c-npz-provenance`, `v5mul-v5i-npz-provenance` | 78075c1e, 380633b4 | **PROVEN** (581 arrays identical to a fresh build from this tree, each) |
| `v5mul-v5c-mul-order-free`, `v5mul-v5i-mul-order-free` (`mul_order_free.py`) | both | **PROVEN**: every MUL accumulator exact in every fp32 order incl. FMA, a·b mod 2^32 for all 32-bit a, b |
| `v5mul-v5c-readout-{fetch,memory}-{0..3}of4`, `v5mul-v5i-readout-…` | both | **PROVEN 8/8 each**: E_real 4.53e-5, E_robust 2.74e-4 ≤ 1e-3 for every N in [33, 2^24); non-anchor rows ≤ −188.2 nats |
| `v5mul-v5c-memcam`, `v5mul-v5i-memcam` | both | **PROVEN**: hit ≥ 13,230 nats, zero sink ≥ 13,168 nats |
| `v5mul-v5c-selbank-00..11of16` | 78075c1e | **PROVEN 12/12** (N < 12,582,912; min 0.2796 G²). Shards 12–15 not run: v5c's bank weights are known REFUTED there (v5c `05b-v5-selbank-12..15`), unchanged by `mul` |
| `v5mul-v5i-selbank-00..15of16` | 380633b4 | **PROVEN 16/16** (every N < 2^24; min 0.1802 G²) |
| `v5mul-v5i-l0g0-veto` (`prove_l0g0_veto.py` from `rebuild/05b-v5c-input` cf5742cf, base v5h+mul 45e9377d) | 380633b4 | **PROVEN** (veto changes only L0 g0 selector keys; target ≥ 40,926 nats above far rows) |
| `v5mul-cif-divgate-{0..3}of4` (CIF, bounded KV, RDO from the PROVEN readout jobs) | 78075c1e | **PROVEN 4/4** (34 programs, incl. `chained` and `mul_wrap`) |
| `v5mul-cif-mem` | 78075c1e | **PROVEN** (11 programs, 4,981 positions: every short dup-gap store/load program and `chained`) |
| `v5mul-cif-c88-<id>` (79 jobs) | 78075c1e | §4.3 |
| research build v5c+mul+cmp: `v5mul-v5cc-{npz-provenance, mul-order-free, readout ×8, memcam, selbank ×12, cmp-enable}` | 33e904b6 | **PROVEN** (all 24) |

## 4. Order gaps on v5 (CIF)

### 4.1 What the certifier needed for v5

The CIF (`analysis/proof_complete_all/cif05b.py`) certifies one token stream for every execution in F
(A1–A8). Two extensions were needed; both are opt-in and change nothing for v2–v4 runs.

1. **Bounded-KV visibility (`cif05b.VIS`).** v5 is only exact with eviction (two equal keys of an
   overwritten byte average otherwise). `cif_v5_run.py` replays `BoundedVM`'s eviction policy on the
   reference stream with a value-free stub forward (the policy reads only the emitted tokens and the
   program), and records for every (layer, kv group, row) the last row computed while the row was
   cached. Evicted rows are then masked keys for all later queries (A8). In the induction of the CIF
   theorem the emitted prefix equals the reference, so the host's eviction decisions are these in every
   execution. Lemma HULL stays sound (its prefix hull contains the visible set).
   The reduced vocabulary is widened to every non-generic embedding row (v5 anchors at VBASE+308…);
   every row outside it is checked equal to row 0.
2. **Lemma RDO (anchor readouts).** Without it, the CIF's generic soft-attention rule bounds the readout
   output (32 near-equal anchor weights, o_proj gain 1,024, a difference of near-equal weights) by
   0.026 (L9) and 0.087 after the L1 rotation (PCB), and every memory read fails (LMV radius 1.5 at L23).
   The readout is not that sensitive: the EXH queue proof (`prove_readout.py`, robust tier) bounds it
   by E_robust ≤ 2.75e-4 for every N in [33, 2^24) on the real weights. RDO imports that bound
   per row, after checking on the CIF boxes that the proof's preconditions hold (anchor K/V exact and
   equal to the proof's extraction, every other visible row a non-anchor row with value exactly 0 on the
   head's value dims and key within 1 nat of Kna, out lanes written by this head only), and widens it by
   a Lipschitz bound (Lip ≤ 132 per lane, read from the weights) for what the proof does not model: the
   query box (norm radius), A6 RoPE trig error, subnormal slack, and optionally `k` online-softmax
   rescales per readout term (A4).
   * The proof's robust tier has the softmax subtract the exact max (no online rescale) and takes
     torch's fp32 RoPE values. RDO with k = 0 therefore certifies F′ = F with A4 narrowed to exact-max
     softmax **on the two readout heads only**; k > 0 widens towards the full A4.

### 4.2 `chained` (positions 196–199, the latest-wins read at gap 105)

| v5c+mul, CIF | eviction | RDO | positions failing (of 281) | min margin |
|---|---|---|---|---|
| generic rules only | on | off | 91–94, 196–199 | −4.6e8 |
| **RDO, k = 0 (proof tier)** | on | E = 2.75e-4 | **none: certified** | 7.36e6 |
| RDO, k = 4 | on | E + 4 rescales | **none: certified** | 7.33e6 |
| RDO, k = 8 | on | E + 8 rescales | **none: certified** | 7.33e6 |
| RDO, k = 16 / 66 | on | | 91–94, 196–199 | −4.5e8 |
| control: no eviction | **off** | k = 0 | **196–199** (91–94 certify) | −1.3e8 |

* **The `chained` 196–199 gap is closed by v5's design**, in the CIF, for every execution in F′:
  * eviction removes the superseded key (row 166) before the read, so there is no latest-wins decision
    left to certify. The no-eviction control fails at exactly 196–199 and nowhere else;
  * the key/query address phases now come from exact anchor codes through the readout, whose bound
    (2.75e-4) is far inside the memory CAM's tolerance; v4's 1,305-term spline (±250 nats per score,
    REBUILD_05B_ORDER_GAPS §3.3) is gone.
* **What remains** is the readout heads' A4 freedom. Under arbitrary online-softmax rescaling (a term
  can see up to 2·32 + 2 rescale factors when keys are processed in an adversarial order and split-K is
  allowed) the RDO widening is 66·2^-22·132 ≈ 2.1e-3 per lane, and the memory reads (91–94, 196–199)
  no longer certify. The certified envelope is k ≤ 8 rescales (k = 16 fails) per anchor term. Torch CPU softmax
  (the lean runner) subtracts the exact max (k = 0). A flash-style CUDA kernel processing the cache in
  order sees the 32 anchors (rows 1..32, contiguous) in at most 2–3 key blocks, i.e. k ≤ 3 per term
  plus split-K levels; that is an argument about kernels, not a proof. Closing the full-A4 case needs a
  readout proof whose robust tier includes online rescaling with a tighter rescale model (e.g.
  rescale factors shared by the two anchors of a phase pair), not a weight change.

### 4.3 corpus88 short set

One queue job per program (`v5mul-cif-c88-<id>`), bounded KV, lemma RDO with E_robust from the PROVEN
`v5mul-v5c-readout-*` jobs (exact-max tier), the certifier at d37c598a/cdb56a51 (row-local counts, the
einsum fix). Weights 78075c1e. The set is the same 79 programs as the v4 jobs (≤ 5,000 v4 tokens =
≤ 5,033 v5 tokens).

| | v4+mul a7339143, 16 shards (old certifier) | **v5c+mul 78075c1e, per program** |
|---|---|---|
| programs certified | 43/79 | **67/79 PROVEN**; 7 not; 5 still queued (476, 726, 751, 775, 901: the longest) |
| memory-read failures (expr_paren/expr_mul_div/expr_mod 196, if_var/edge_loop 336–337, func_min/max 257, var_mul/var_update, func_identity's 44 STK reads, …) | 20+ programs | **none** |
| "cascade from position 41" (≥ 1,129 tokens) | 15 programs | none (certifier fix, §4.4) |
| comparison-flag class (one or two positions, margin ≈ −2.8e7) | (counted above) | **7**: 376 (111), 700/701 (356), 675/676 (461), 725 (846, 1511), 525 (496, 1301) |

Every v4 memory-read failure that has finished on v5c+mul certifies: of the 36 programs v4+mul did not
certify, 24 certify on v5c+mul (7 are the comparison class, 5 are queued). The failures left are all the comparison-flag class of §4.5
(trace of if_lt_1 and rec_factorial_0; the others have the same −2.8e7 margin signature).

### 4.4 Why the 16 `ogmul-cif-c88-short-*` jobs (v4 + mul) all ended INCONCLUSIVE

Not timeouts, not memory. Every job ran to completion (wall 2,713–9,643 s against a 14,400 s limit,
`exit 2` = the "certification fails" branch, mem cap 6 GB never hit). Each shard was 4–5 programs
interleaved from the length-sorted list (`progs[i::16]`), and a shard is INCONCLUSIVE as soon as one
program has one failing position. Over the 16 shards: **43/79 programs certified**, 36 failed, in two
classes:

* **memory reads** (one to five positions): 196 in expr_paren / expr_mul_div / expr_mod, 336–337 in
  if_var / edge_loop_*, 257/461 in func_min/func_max, 356 in rec_factorial, 111 in if_lt_1, 301/476/511/…
  in var_mul / var_update — the v4 latest-wins / phase-spline class of §4.2;
* **a cascade from position 41** (margins −1e158; every later position fails) in the longer programs
  (var_three, absdiff, nested_quad, nested_sumsq, rec_fib, loop_pow2, gcd, loop_countdown, rec_power,
  rec_sum). This class is **certifier looseness, not the weights**: the soft-attention rule's
  correlated value-deviation bound (`einsum` of p_j·|v_j − a|) was only applied when
  rows × T × 64 < 4e7, i.e. it silently fell back to a much looser bound for streams longer than
  ~790 tokens. Every cascading program is ≥ 1,129 tokens, every non-cascading one ≤ 938; and
  truncating `var_three_0` to 420 tokens certifies the same rows that fail in the full stream (a
  causality violation of the bound, not of the model). Fixed (row blocks, `CIF_EINSUM_CAP=1` restores
  the old rule): `var_three_0` on v4+mul goes from 654/876 failing positions (from 41) to 12 (301, 441,
  616, 617, 651, …: memory reads). A second stream-length dependence (the online-rescale count and sum
  lengths used T instead of the row's own key count) was also made row-local; alone it did not remove
  the cascade.

**Sizing fix.** One queue job per program (`submit_jobs.py cif_c88`), timeout max(1800, 8·tokens) s,
mem 6 GB, so certified programs get their own PROVEN verdict and a failing program cannot hide the
others.


### 4.5 The comparison-flag class and the research fix `cmp`

On v5c+mul the corpus88 programs that still fail do so at one position each, all with the same
signature (`cif_v5_trace.py`, `ffn_v5_decomp.py`): if_lt_1 (position 111), rec_factorial_0/1 (356),
func_min_0/1 (461). The same positions failed on v4+mul, where they had been counted with the memory
reads.

* **Localisation (if_lt_1, row 251).** The residual is exact up to L8 except the readout-fed phase lanes.
  L8 writes NFLG (the comparison enable) with a soft AND, gate 40·(MSEL[5] + OPB[op] − 1.5), ON at
  silu(20): SiLU's transition region, where A5 allows 2^-20 relative error; its inputs also carry
  radius ~1.5e-6. NFLG gets radius 7.3e-6. The L9 byte detectors read NFLG with gain 40·512 = 20,480,
  so their gates get radius 0.21; when the two operands differ by one LSB (86 vs 87) a detector sits at
  its silu(20) point and passes it on linearly (CMP_LT radius 0.021); the L10 FLr unit (gain 40, ON at
  20) turns it into FLr radius 0.11 and the head logits overlap. This is the v4 MUL_EN pattern
  (REBUILD_05B_ORDER_GAPS §1.1) in the comparison path.
* **Fix `cmp`** (`autonomous_qwen05b_order_fixes.apply_exact_cmp_enable`, opt-in
  `build(..., fixes=('mul', 'cmp'))`): the six L8 NFLG units are rewritten in their slots as the MUL_EN
  predicate, P·(OPB[op] + MID[AX] − 1.5) at P = 512, down 1/256: NFLG ∈ {0, 1} exactly. 6 units, 30
  entries; nothing else changes.
* **Results on the research builds** (every token vs the reference; eviction + speculation):

| | v5c+mul+cmp `33e904b6…` | v5i+mul+cmp `7621d7b1…` (signed) |
|---|---|---|
| proofs (queue) | **24/24 PROVEN**: provenance, MUL order-free, readouts 8/8, memcam, selector bank 12/12 (N < 12,582,912), `v5mul-v5cc-cmp-enable` (NFLG exact, all 6 units × {0,1}², every fp32 order) | **29/29 PROVEN**: provenance, MUL order-free, readouts 8/8, memcam, selector bank 16/16 (N < 2^24), cmp-enable, L0 g0 veto (base v5h+mul+cmp `66117340…`) |
| CIF, the 7 programs that fail on v5c+mul | **7/7 PROVEN**: `v5mul-v5cc-cif-c88fail` (376, 700, 701, 675, 676: 2,770 positions) and 725 and 525 (local runs, `PROOF_RESULT: PROVEN` with RDO from the PROVEN v5cc readout jobs; 1,856 and 2,276 positions) | — |
| CIF divide gate (34 programs) | **PROVEN** `v5mul-v5cc-cif-divgate` (6,089 positions) | — |
| corpus 1,096 | **1,096/1,096** (2,819,436 tokens) GPU | **1,096/1,096** GPU |
| DIV/MOD 464 / fresh 5,200 / edge 20,402 | **464/464, 5,200/5,200**, edge not run | **464/464, 5,200/5,200**; edge 20,402 running on cuda:1 at hand-off (`n_edge_a/b`) |
| jump | 12M shard 0: **92/92** | 16.7M shard 0: **91/92** (the miss is `corpus1096:732` crossing 2^24, as on v5i+mul) |
| teacher-forced MUL | **482/482** (85,147 positions) | — |
| corpus88 (CPU) / I/O | 88/88 | 88/88; I/O asm + argv 6/6 |

## 5. Should v5+mul become the next default version?

*[draft — AI-written, pending review]*

**Yes for a v5-family build with `mul`; the line and the extras matter.**

* **What argues for it.** Every requested gate passes on both candidates with the same counts as their
  bases; `mul` is proven order-free on the combined weights; every v5 proof re-proves on them; and the
  combined build is the first 0.5B build on which the memory-read order gaps certify (the `chained`
  read, the 11-program memory set, the function / if_var / expr STK reads of corpus88). On v4+mul those
  were OPEN with no certifier path (REBUILD_05B_ORDER_GAPS §3.3).
* **Which line.** Prefer the v5i line (selector weights 2,½,1,2) over the plain v5c layout: v5c+mul's
  FIXED selector bank is proven only for N < 12,582,912 (12/12 shards; 16M jump runs fail on v5c),
  while v5i+mul's is proven for every N < 2^24 and runs exact to 2^24. v5i is a superset (I/O, signed
  DIV/MOD, mid-run input); plain programs run unchanged on it (corpus 1,096/1,096).
* **Add `cmp`.** It is 6 units, closes the only remaining certification class seen on corpus88 (all 7
  programs certify on v5c+mul+cmp, §4.5), and changes no gate result so far (v5c+mul+cmp: corpus 1,096/1,096, 464/464,
  corpus88 88/88, TF MUL 482/482; v5i+mul+cmp: corpus88 88/88, I/O asm+argv 6/6). v5i+mul+cmp (7621d7b1)
  has its 29 proofs PROVEN and corpus 1,096/1,096, 464/464, fresh 5,200/5,200, jump 16.7M as v5i+mul;
  its edge-20,402 run (running at hand-off) and a c88 CIF on the v5i line are the runs left before it
  can be the default.
* **What the owner has to accept** (unchanged from v5): the 33-token prompt header; eviction is part of
  the protocol (without it latest-wins is wrong, `--no-evict` control); signed DIV/MOD (c4.c semantics)
  in the v5i line; and the certificate's F′ (exact-max softmax on the two readout heads, or ≤ 8 online
  rescales per anchor term), which is narrower than the CIF's general A4.
* **Not recommended as the default:** plain v5c+mul (position range), v4+mul (no bounded KV, memory
  reads uncertifiable).

## 6. Files and rerun

* `analysis/rebuild_05b_v5_mul/`: `build_v5mul.py`, `npz_diff.py`, `npz_provenance_v5.py`,
  `gpu_gates.sh`, `gate_job.py`, `io_job.py`, `tf_v5.py` (teacher-forced, bounded KV), `cif_v5_run.py`
  (bounded-KV CIF + RDO), `cif_v5_trace.py`, `list_programs.py`, `submit_jobs.py`, `cif_experiments.sh`,
  `prove_l0g0_veto.py` (copied unchanged from `rebuild/05b-v5c-input` cf5742cf).
* `analysis/proof_complete_all/cif05b.py`: `VIS` (bounded-KV masks), `RDO` + `rdo_override`.

```
cd c4_release
PYTHONPATH=. python analysis/rebuild_05b_v5_mul/build_v5mul.py v5c_mul OUT.sparse.npz
cd analysis/rebuild_05b_v5_mul
python cif_v5_run.py OUT.sparse.npz --set divgate --ids chained --rdo queue:v5c          # needs the PROVEN readout jobs
python cif_v5_run.py OUT.sparse.npz --set divgate --ids chained --rdo eps:2.75e-4 --no-evict   # control
python tf_v5.py OUT.sparse.npz --set mul --n 256
```

## 7. Still running at hand-off

* GPU (cuda:1, `gpu_gates_icmp.sh`): v5i+mul+cmp edge 20,402 (`~/c4_runs/v5_mul/gates/n_edge_{a,b}.json`).
* Queue: `v5mul-cif-c88-{476,726,751,775,901}` (v5c+mul) and `v5mul-v5cc-cif-c88-{476,726,751,775}` (cmp
  build): the five longest corpus88 programs (2,871–4,346 tokens, 2–4 h each). Local: cmp build 901
  (`~/c4_runs/v5_mul/cif/v5cc_c88_901.json`). `python analysis/rebuild_05b_v5_mul/summarize.py` collects
  everything.
