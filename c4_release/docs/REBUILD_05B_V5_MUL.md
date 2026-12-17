# REBUILD_05B_V5_MUL — v5 + exact MUL: the combined 0.5B candidate, gates, proofs, order gaps

*[draft — AI-written, pending review]*

Branch `rebuild/05b-v5-mul` (worktree `~/c4_wt/v5-mul`), off `minflop-canonical` 1f330a48. Outputs are in
`~/c4_runs/v5_mul/`; scripts in `analysis/rebuild_05b_v5_mul/`. No builder code changed: both candidates
are existing opt-ins (`fixes=('mul',)` composed with `version=5`). The certifier gained two sound,
opt-in extensions (bounded-KV visibility, lemma RDO), §4.

__STATUS__

## 1. Builds

| build | how | state-dict sha256 | non-zeros |
|---|---|---|---|
| v5c (reference) | `build(version=5)` | `b64acf40…` | 863,971 |
| **v5c+mul** | `build(version=5, fixes=('mul',))` (plain v5c layout, unsigned, bank weights 1,1,1,1) | **`78075c1eb939a27af5b8b5abad7306f741bf1fe9a10b4a8c6cfc2cf6bd7212eb`** | 864,499 |
| v5i (reference) | `build_io('neural', version=5)` + signed + SELW 2,½,1,2 | `b5c793ba…` | 891,634 |
| **v5i+mul** | the same with `LLMVM_05B_FIXES=mul` | **`380633b4ddbdf1b8f4768a9d3c187f44c785a9d6827d8c121d31fb3215d8c87e`** | 892,162 |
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

__GATES__

## 3. Proofs on the combined weights (queue)

__PROOFS__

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

__C88__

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
* **v5c+mul+cmp**, state-dict sha256 `33e904b6a8b342632a25162512badefddd376c2db2f67ab6f47c0904bb5ced38`
  (864,499 non-zeros): if_lt_1 and rec_factorial_0 **certify** (CIF, RDO at the proof's E; local runs);
  corpus88 gate 88/88 (lean CPU). Queue: NFLG exactness proof `v5mul-v5cc-cmp-enable`, the v5 proofs on
  these weights, CIF of the five programs (`v5mul-v5cc-cif-c88fail`), divgate CIF; GPU: corpus 1,096,
  464, jump 12M, fresh 5,200 (§2).

## 5. Should v5+mul become the next default version?

__RECOMMEND__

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
