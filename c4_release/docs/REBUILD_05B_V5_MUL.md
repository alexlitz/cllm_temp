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
  v5c+mul (all 79 landed by 12-18): **71/79 PROVEN**, 8 not, all the comparison-flag class (§4.3).
* **Wave 14 (§8): the certifier on the recommended build v5i+mul+cmp `7621d7b1`, streamed.** The
  streamed certified interval forward (`cif_stream.py`: segments of 256 rows, only the rows a later row
  can still see held per (layer, kv group), checkpoint/resume) certifies the same statement as the
  whole-stream one (TEST: same uncertified sets, margins equal to 7e-15 relative) and gets through the
  longest programs (15,786 emitted tokens in 3,986 s under the 4 GB queue cap; the whole-stream
  certifier was KILLED_MEMORY at 8 GB from about 5,000 tokens). Coverage on `7621d7b1`: corpus88
  **84/88**, divide gate **9/34**, memory set **10/11**. The `cmp` fix closes the comparison-flag class:
  all 13 programs that fail on v5c+mul certify. Two classes are open and are properties of the v5i
  line (both certify on v5c+mul / v5c+mul+cmp): (a) the four 2-instruction programs 1012, 1013, 1031,
  1032 (interval infinite from the L2 fetch heads on the seed-frame rows); (b) 25 divide-gate programs
  and `chained`: the four result-byte tokens of a DIV/MOD with a negative dividend and a non-negative
  divisor (§8.3).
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
| `v5mul-cif-c88-<id>` (79 jobs, all landed) | 78075c1e | **71 PROVEN**, 8 INCONCLUSIVE (comparison-flag class, §4.3) |
| `v5mul-v5cc-cif-c88-{476,726,751,775}`, `v5mul-v5cc-cif-c88fail` (376, 700, 701, 675, 676), `v5mul-v5cc-cif-divgate` | 33e904b6 | **PROVEN** (§4.5) |
| wave 14, streamed (§8): `w14-cifs-c88-<id>` (88 jobs) | 7621d7b1 | **84 PROVEN**, 4 INCONCLUSIVE (1012, 1013, 1031, 1032: −inf) |
| `w14-cifs-divgate`, `w14-cifs-mem` | 7621d7b1 | INCONCLUSIVE: 9/34 and 10/11 programs certify (positions 111–114 of the signed DIV/MOD step) |
| `w14-cifs-compare-{ic-divgate-s64,ic-mem-s64,ic-c88a-s64,ic-c88b-s256,c-c88fail-s64}` (TEST) | 7621d7b1, 78075c1e | **PROVEN 5/5**: streamed == whole-stream |
| `w14-cifs-c88-<id>-v5c` (9 long programs) | 78075c1e | 4 PROVEN (475, 750, 776, 900), 5 INCONCLUSIVE (comparison-flag class) |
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
| programs certified | 43/79 | **71/79 PROVEN** (final: the last five, 476, 726, 751, 775, 901, landed 12-18; 476, 751, 775, 901 certify) |
| memory-read failures (expr_paren/expr_mul_div/expr_mod 196, if_var/edge_loop 336–337, func_min/max 257, var_mul/var_update, func_identity's 44 STK reads, …) | 20+ programs | **none** |
| "cascade from position 41" (≥ 1,129 tokens) | 15 programs | none (certifier fix, §4.4) |
| comparison-flag class (one to three positions, margin ≈ −2.8e7) | (counted above) | **8**: 376 (111), 700/701 (356), 675/676 (461), 725 (846, 1511), 726 (1336, 2001, 2771), 525 (496, 1301) |

Every v4 memory-read failure that finished on v5c+mul certifies: of the 36 programs v4+mul did not
certify, 28 certify on v5c+mul and 8 are the comparison class of §4.5
(trace of if_lt_1 and rec_factorial_0; the others have the same −2.8e7 margin signature).

*The nine corpus88 programs over 5,033 tokens (450, 451, 475, 500, 501, 526, 750, 776, 900) were not in
this set: the whole-stream certifier holds every row's boxes, and they exceeded memory. Wave 14 ran them
streamed (§8): 475, 750, 776, 900 certify on v5c+mul; 450, 451, 500, 501, 526 fail at 8–17 positions each
(one per loop iteration, margin ≈ −2.8e7), the comparison-flag class again. So on v5c+mul 75 of the 88
certify and all 13 failures are the comparison-flag class.*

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
  its edge-20,402 run finished 20,402/20,402 (`~/c4_runs/v5_mul/gates/n_edge_{a,b}.json`), and the c88
  CIF on the v5i line was run in wave 14 (§8): 84/88, the 13 comparison-flag programs included. What
  the v5i line does not certify (wave 14, §8.3): the four 2-instruction programs and the result bytes of
  a signed DIV/MOD with a negative dividend, which both certify on the v5c line.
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

*(All of these landed by 2026-12-18; kept for the record. The edge run finished 20,402/20,402; the
`v5mul-cif-c88-{476,726,751,775,901}` and `v5mul-v5cc-cif-c88-{476,726,751,775}` records are PROVEN
except `v5mul-cif-c88-726`, INCONCLUSIVE at 1336, 2001, 2771, the comparison-flag class.)*

* GPU (cuda:1, `gpu_gates_icmp.sh`): v5i+mul+cmp edge 20,402 (`~/c4_runs/v5_mul/gates/n_edge_{a,b}.json`).
* Queue: `v5mul-cif-c88-{476,726,751,775,901}` (v5c+mul) and `v5mul-v5cc-cif-c88-{476,726,751,775}` (cmp
  build): the five longest corpus88 programs (2,871–4,346 tokens, 2–4 h each). Local: cmp build 901
  (`~/c4_runs/v5_mul/cif/v5cc_c88_901.json`). `python analysis/rebuild_05b_v5_mul/summarize.py` collects
  everything.

## 8. Wave 14 (2026-12-23): the certifier on v5i+mul+cmp `7621d7b1`, streamed

*[draft — AI-written, pending review]*

Branch `wave14-05b-certifier`. Queue records `w14-cifs-*`; result files under `~/c4_runs/w14_cert/`
(`c88/<id>.json`, `c88-v5c/<id>.json`, `divgate.json`, `mem.json`, `compare/*.json`). Weights unchanged
(`~/c4_runs/v5_mul/v5i_mulcmp.sparse.npz`, `LLMVM_SIGNED_DIVMOD=1`). Every run below: bounded KV (the v5
eviction policy replayed on the reference stream), lemma RDO with E_robust from the PROVEN
`v5mul-v5ic-readout-*` jobs (exact-max tier, k = 0), streamed in segments of 256 rows, lemma RDO range
[33, 2^24). "Certified" means the record's claim: every emitted token of that program is the reference
token in every execution in F′ (F with A1–A8, A4 narrowed to exact-max softmax on the two readout heads),
for every legal float32 summation order. An INCONCLUSIVE record means the interval bound was too weak at
the listed positions; it is not a wrong token, and none was found by any gate.

### 8.1 The streamed certified interval forward (`analysis/proof_complete_all/cif_stream.py`)

* **Why.** `cif05b.certify` holds every [T, 896] box of the stream and evaluates T × T scores per head:
  memory grows with T (programs over about 5,000 tokens were `KILLED_MEMORY` at 8 GB on 2026-11-25:
  `ca-cif-c88-long-{475,776,900}-r3`) and time with T².
* **What.** The same rules (`cif05b.CIF.attn_head`, now one head's query rows × key rows by absolute row
  index, shared by the whole-stream path, whose results are unchanged: program 376 on `7621d7b1` has the
  same minimum margin bit for bit), evaluated one segment of rows at a time. Per (layer, kv group) only
  the key/value boxes of rows that a later row can still see are kept (`cif05b.VIS`: the v5 eviction
  policy, the same bound as the model's own cache). Memory O(segment + cached rows), time O(T × cached
  rows). Lemma HULL's prefix hull is carried as a running (lo, hi) per (layer, kv group); lemma RDO is
  restated per segment with the same per-row preconditions, its non-anchor value-radius term taken over
  the cached rows (a superset of what any row of the segment sees: sound, and ≤ the whole-stream term).
  The argument that this certifies theorem CIF(τ) of `PROOF_COMPLETE_ALL.md` §2.1 is in the module
  docstring.
* **Checkpoint / resume.** State is pickled between segments (every 600 s, `--ckpt-dir`); a checkpoint is
  resumed only by the same run (digest of the token stream, weights hash, segment size, visibility
  tables). `--budget-s` stops with a checkpoint and prints `INCONCLUSIVE time budget reached … resubmit
  the same command to continue`. No run of this wave needed a resume (`resumed_from` 0 in every result
  file); the checkpoint directory `~/c4_runs/w14_cert/ckpt` is empty.
* **Measured.** Rows held per (layer, kv group) at every segment: 512 for program 450 (16,167 rows) and
  900 (5,613 rows), 606 for 750 (10,678 rows): independent of T. Peak RSS 1.23 GB for program 900 (local
  run, 5,216 emitted tokens, 1,999 s). Program 450 (15,786 emitted tokens, the longest of the sample)
  ran 3,986 s under the queue's 4 GB RSS watch (0.25 s per row); 451: 4,045 s; 750: 2,899 s. All 104
  `w14-cifs-*` jobs finished inside their timeouts with exit 0 or 2 (the "certification fails" branch);
  none was `KILLED_MEMORY`.
* **TEST: streamed == whole-stream** (`cif_v5_run.py --stream S --compare`, same program both ways; pass =
  same uncertified position set, no non-finite mismatch, per-position margins equal to 1e-6 relative):

| record | weights | programs | positions | segment | max relative margin difference | verdict |
|---|---|---|---|---|---|---|
| `w14-cifs-compare-ic-divgate-s64` | 7621d7b1 | divide gate, all 34 (incl. the 25 that fail) | 6,089 | 64 | 6.74e-15 | PROVEN TEST PASS |
| `w14-cifs-compare-ic-mem-s64` | 7621d7b1 | memory set, all 11 (incl. `chained`) | 4,981 | 64 | 6.51e-15 | PROVEN TEST PASS |
| `w14-cifs-compare-ic-c88a-s64` | 7621d7b1 | corpus88 0, 1, 376, 425, 700, 675 | 2,351 | 64 | 6.76e-15 | PROVEN TEST PASS |
| `w14-cifs-compare-ic-c88b-s256` | 7621d7b1 | corpus88 975, 525 | 3,642 | 256 | 3.91e-15 | PROVEN TEST PASS |
| `w14-cifs-compare-c-c88fail-s64` | 78075c1e | corpus88 376, 700, 675 (uncertified on that build) | 1,508 | 64 | 3.19e-15 | PROVEN TEST PASS |

The failures of §8.3 are therefore not streaming artefacts: the whole-stream certifier gives the same
uncertified sets (and, for 1012, the same −inf: `~/c4_runs/w14_cert/local/dbg1012.json`).

### 8.2 Coverage per build

"corpus88" is the 88-program sample of `fast_qwen05b.entries_for(V, "corpus88", A)`; the divide gate is
the 34 programs of `validate_divmod_integrated.cases()`; the memory set is the 10 short dup-gap
store/load programs of `short_dupgap_runs.programs()` plus `chained`.

| build (weights) | certifier | corpus88 (88 programs) | divide gate (34 programs) | memory set (11 programs) | records |
|---|---|---|---|---|---|
| v2 `8306321d` (package battery era, for reference) | whole-stream, widened A5 | 31 of the 48 programs ≤ 5,000 tokens logged (`ca-cif-c88-short-*-r3`); the 9 long ones `KILLED_MEMORY` at 8 GB or withdrawn | 21/34 (`ca-cif-divgate-*-r3`) | 11/11 (`ca-cif-battery-r3`) | `ca-cif-*` (shards INCONCLUSIVE; `PROOF_COMPLETE_ALL.md`, update 2026-11-25) |
| v4+mul `a7339143` (pre-v5, for reference) | whole-stream, before lemmas UNI/CLR/HULL and the einsum fix | **43/79** (programs ≤ 5,033 tokens; the 9 long ones not attempted, memory) | not run on this build | not run on this build | `ogmul-cif-c88-short-{0..15}of16` (all INCONCLUSIVE as shards) |
| v5 `b64acf40` (plain, no `mul`) | — | no certifier run exists for this build | — | — | — |
| v5c+mul `78075c1e` | whole-stream (79 short), streamed (9 long) | **75/88**: 71 of 79 + 4 of 9 (475, 750, 776, 900). Not: 376, 525, 675, 676, 700, 701, 725, 726, 450, 451, 500, 501, 526, all the comparison-flag class (one position per comparison, margin ≈ −2.8e7) | **34/34 PROVEN** (6,089 positions) | **11/11 PROVEN** (4,981 positions) | `v5mul-cif-c88-<id>` (71 PROVEN, 8 INCONCLUSIVE), `w14-cifs-c88-<id>-v5c` (4 PROVEN, 5 INCONCLUSIVE), `v5mul-cif-divgate-{0..3}of4`, `v5mul-cif-mem` |
| v5c+mul+cmp `33e904b6` | whole-stream | the 13 programs that fail on v5c+mul were re-run: **13/13 certify** (376, 700, 701, 675, 676 `v5mul-v5cc-cif-c88fail`; 476, 726, 751, 775 `v5mul-v5cc-cif-c88-<id>`; 725, 525, 901 local runs, §4.5). The other 75 were not re-run on this build | **34/34 PROVEN** (`v5mul-v5cc-cif-divgate`) | not run | `v5mul-v5cc-*` |
| v5i+mul `380633b4` | — | no certifier run exists for this build | — | — | — |
| **v5i+mul+cmp `7621d7b1`** (recommended) | streamed, 256-row segments | **84/88** (129,934 of 130,218 emitted tokens; smallest minimum margin 2.81e6). Not: 1012, 1013, 1031, 1032 (every position, −inf) | **9/34**: certified cmp_signed, div_below, div_equal, div_high, div_near_third, div_remainder_byte2, mod_remainder_byte2, mul_wrap, shr_sign; the other 25 fail at positions 111–114 only (100 of 6,089 positions) | **10/11** (4,977 of 4,981 positions): all but `chained` (111–114) | `w14-cifs-c88-<id>` (84 PROVEN, 4 INCONCLUSIVE), `w14-cifs-divgate` (INCONCLUSIVE), `w14-cifs-mem` (INCONCLUSIVE) |

**What the `cmp` fix changed (7621d7b1 vs 78075c1e).** All 13 comparison-flag programs certify on
`7621d7b1` where each fails on v5c+mul: 376 (failed at 111), 700/701 (356), 675/676 (461), 725 (846,
1511), 726 (1336, 2001, 2771), 525 (496, 1301), and the five long ones 450 (17 positions), 451 (16), 500
(10), 501 (8), 526 (8), one per loop iteration. Records `w14-cifs-c88-{376,525,675,676,700,701,725,726,450,451,500,501,526}`
(all PROVEN; e.g. 376: 246 emitted tokens, minimum logit margin 3.284e6). The class is closed on the
recommended build, as it was on v5c+mul+cmp.

**The 84 programs that certify on `7621d7b1`** (`w14-cifs-c88-<id>`, one PROVEN record each):
0 1 50 51 100 101 150 151 200 201 250 251 275 276 300 301 325 326 350 351 375 376 400 401 425 426 450 451
475 476 500 501 525 526 550 551 575 576 600 601 625 626 650 651 675 676 700 701 725 726 750 751 775 776 800
801 825 826 850 851 875 876 900 901 950 951 975 976 1000 1001 1002 1005 1006 1007 1008 1009 1026 1027 1029
1030 1046 1047 1071 1072. The longest: 450 `loop_sum_0` 15,786; 451 `loop_sum_1` 14,946; 750 `rec_sum_0`
10,361; 500 `loop_mul_0` 8,716; 501 / 526 7,106; 475 5,776; 776 5,461; 900 `gcd_0` 5,216 emitted tokens.

### 8.3 What does not certify on `7621d7b1`, and why

Both classes certify on v5c+mul and v5c+mul+cmp (1012/1013/1031/1032: `v5mul-cif-c88-<id>` PROVEN, 71
positions each; divide gate and memory set PROVEN), so they come from what the v5i line adds (I/O
weights, signed DIV/MOD, selector weights 2,½,1,2, L0 g0 veto), not from `mul` or `cmp` and not from the
streaming (§8.1). No sampled gate has found a wrong token on `7621d7b1` (corpus88 88/88 on CPU, corpus
1,096/1,096, DIV/MOD 464/464, fresh 5,200/5,200, edge 20,402/20,402; §2, §4.5), i.e. the network is
exact in the summation orders that were run. Whether it is order-sensitive at these positions, or only
the interval bound is too weak, is not established; the diagnostics below are not proofs.

**(a) The four 2-instruction programs: 1012 `edge_pow2_0: 2^0`, 1013 `edge_pow2_1: 2^1`, 1031
`edge_literal_0: 2563`, 1032 `edge_literal_1: 5561`** (`w14-cifs-c88-{1012,1013,1031,1032}`: 71 of 71
positions, min margin −inf; `max_head_radius` inf). These are the only corpus88 programs with two
instructions (prompt 85 rows: BOS, anchors 1–32, 16 code rows 33–48, seed frame 49–84).
* `CIF_TRACE_ROW=83` (seed-frame row, 7621d7b1): the residual radius is 1.9e-3 after L1, **1.49 after
  L2** (attention output, lane 94), unchanged through L21; L22's attention output has radius 3.2e147 and
  L22's FFN inf. After L22, 445 residual entries of the stream are infinite (5,276 after L23), every
  prediction row has an infinite logit box, and the whole-stream certifier gives the same −inf.
* `CIF_DEBUG_ROW=83 CIF_DEBUG_L=2`: heads h0 and h7 (the fetch heads) are soft. Row 83's best key is
  code row 40 (byte 7 of instruction 0) at 4172 nats, but code row 48 (byte 7 of instruction 1) has
  centre 4172 as well: gap **0.50 nats** (h7: 0.25) against a radius of 10.8 (5.4). On v5c+mul the same
  keys are 1013 (497) nats apart and the heads are hard.
* `analysis/w14_05b_certifier/l2_tie_probe.py` (L2, same row, both weight sets): the K vectors of rows
  40 and 48 are the same in both builds (they differ only in lane 24: −90 vs +90). The **query** differs:
  v5c+mul puts its −45 selector block on lanes 24–31, where the two keys differ; `7621d7b1` puts it on
  the partner lanes 55–63, where the two keys are identical, an exact tie. With 5 instructions (program
  0) the same seed-frame rows carry the selector on lanes 24–31 (hard: row 40 at 4171, next key 3157).
* `analysis/w14_05b_certifier/seed_fetch_probe.py` (synthetic `IMM 5; HALT` + k never-executed `IMM 7`):
  every position fails for 2 and 3 instructions (prompt 85 and 93 rows: seed-frame rows 12–34 have
  radius > 1e-2 after L2), none for 4 and 5 (prompt 101 and 109). So the failure depends on program
  length, not on the instructions' content.
* Open: why the v5i weights place the L2 fetch selector on the partner lanes at the seed-frame rows of
  programs of ≤ 3 instructions. Closing it is either a weight change in the v5i builder (those rows as
  in v5c) or a sound lemma showing the L2 output at those rows cannot reach the emitted tokens.

**(b) Signed DIV/MOD with a negative dividend and a non-negative divisor: 25 divide-gate programs
and `chained`** (`w14-cifs-divgate`: 100 of 6,089 positions, 25 of 34 programs; `w14-cifs-mem`: 4 of
4,981, `chained`). Every failing program fails at exactly positions 111, 112, 113, 114: the four
result-byte tokens of the DIV/MOD step (step 3, frame offsets 6–9), margin ≈ −1.4e159. The 9 that
certify: both operands non-negative (`div_remainder_byte2`, `mod_remainder_byte2`), both negative
(`div_below`, `div_equal`, `div_high`, `div_near_third`), and the three without a divide (`cmp_signed`,
`mul_wrap`, `shr_sign`). In `chained` (`0xffffffff / 3`, then `% 17`) the first result fails and the
second (`-1 % 17`) certifies, so it is the first divide's frame, not every signed result.
* `CIF_TRACE_ROW=219` (`div_boundary256`, the row that predicts position 111): radius 1.9e-3 at lane 162
  (centre −1.502) from L1 to L22, then **40.2 at L23's FFN output** (lane 9, centre −4): a gain of about
  20,480 = 40 × 512 on lane 162, the pattern of the comparison-flag class of §4.5 (a value with a small
  radius read through a unit that sits in its SiLU transition region).
* Open: the signed DIV/MOD units that write lane 162 at L1 on the v5i line, and the L23 units that read
  it with gain 20,480 at the result-byte rows. The same programme on v5c+mul+cmp certifies (unsigned
  units), so a `cmp`-style exact rewrite of those units is the candidate fix; not attempted here.

### 8.4 Files and rerun

* `analysis/proof_complete_all/cif_stream.py` (new), `cif05b.py` (`CIF.attn_head`, shared by both
  paths), `analysis/rebuild_05b_v5_mul/cif_v5_run.py` (`--stream S`, `--ckpt-dir`, `--ckpt-every`,
  `--budget-s`, `--compare`, `--margins`), `analysis/w14_05b_certifier/submit.py` (queue jobs, groups
  `compare`, `c88`, `c88_v5c`, `divgate`), `analysis/w14_05b_certifier/seed_fetch_probe.py`,
  `l2_tie_probe.py` (diagnostics).
* Debug hooks of the certifier (unchanged): `CIF_TRACE_ROW=<row>` prints, per layer, the row's largest
  residual radius and the attention / FFN output radii; `CIF_DEBUG_ROW=<row> CIF_DEBUG_L=<layer>` prints
  a row's best key, mass and the three closest keys with their centre gaps and radii.

```
cd c4_release/analysis/rebuild_05b_v5_mul
LLMVM_SIGNED_DIVMOD=1 python cif_v5_run.py ~/c4_runs/v5_mul/v5i_mulcmp.sparse.npz --set corpus88 --ids 450 \
    --rdo queue:v5ic --stream 256 --ckpt-dir ~/c4_runs/w14_cert/ckpt --out ~/c4_runs/w14_cert/c88/450.json   # ~66 min, < 4 GB
python cif_v5_run.py ~/c4_runs/v5_mul/v5i_mulcmp.sparse.npz --set corpus88 --ids 1012 --rdo queue:v5ic --verbose   # ~40 s
```
