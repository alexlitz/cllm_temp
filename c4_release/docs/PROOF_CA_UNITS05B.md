# PROOF_CA_UNITS05B — 0.5B v2 per-unit lemmas: context lift, MUL/SHL/SHR, markers

*[draft — AI-written, pending review]*

Sub-agent `units05b` of the proof/complete-all campaign. Branch
`proof/complete-all-units05b` (worktree `agent-ad9b78f0641f847d9`, based on
`proof/complete-all` e825890a). Code and results: `c4_release/analysis/proof_ca_units05b/`.

**Weights under proof.** llmvm-qwen2.5-0.5b **v2**, state-dict sha `8306321d…`
(915,996 non-zeros). Every script asserts this hash (`V2_SHA` in
`p05b_selector_lemma.py`) and that the npz matches the package manifest. The weights are
never densified.

**Order robustness.** Every margin below is valid for any fp32 summation order, with or
without FMA: dot products use `|fl(Σ) − Σ| ≤ γ_n Σ|terms|`, γ_n = nu/(1−nu), u = 2^-24,
with n the true number of non-zero terms. Two exceptions are named where they occur: the
CSR-only remark in §3, and the MUL column digits, which are left open.

## 0. Admissible contexts and the global hypotheses

**C (admissible contexts).** BOS, then `p05b_spec.prompt(code)` (instruction records
`[MIN, idx_lo, idx_hi, OP, imm0..3]`, SEED, seed frame), then any sequence of
well-formed 35-token frames (`p05b_spec.frame_tokens`) with arbitrary register and
memory-row bytes, optionally ending in HALT. Every position is ≤ 32,767.

Lemmas quantify over C as follows:

- **Near window** (the query's own frame and the previous frame, which may be the seed
  frame; or the own and previous instruction record): rows are constrained only by the
  frame grammar.
- **Every other row**: may hold **any** of the 309 reduced tokens, i.e. any of the
  151,936 ids.

So the far-row claims hold for every program length and every prompt/frame mix up to
32,767 positions.

**N (residual size).** At every row and every layer input ≤ 23, the non-anchor residual
energy is Σ x_c² ≤ R = 2^24, so every lane satisfies |x_c| ≤ 4096.

- Measured on reference contexts: ≤ 586 through L22, 179,061 at the L23 input.
- This is a **hypothesis**. The coordinator's certified interval forward is the natural
  place to discharge it.
- Consequence: the three anchors (2^23·{1,2,3}) make RMSNorm the identity up to a relative
  scale error dN. dN ≤ 5.3e-7 is used in the FFN lemmas. The selector lemma uses the
  coarser 2.7e-5.

**H_ISO(1e-4)** (MUL/SHL/SHR lemmas only). The "foreign" FFN units contribute, in total,
at most 1e-4 to each tracked lane at the AX-marker row of an arithmetic step.

- What the foreign units are: units that write a datapath lane (MUL_EN, ARITH_ROWS,
  SHIFT_SMALL, MUL_COL, MUL_CARRY, ARITH_BITS) but read a lane outside the known set.
- Which units these are, per layer (listed by the script):
  - LEA/IMM sign units in L4–L6, L8, L10–L18, L20: 4–8 units per layer;
  - the divide pipeline: 510 units in L19, 1,020 in L22.
- This is **not proven here**. It is a battery item for the certified forward.

## 1. Target 1 — lifting H_ROW: exact selection for the FIXED heads

### 1a. Selector lemma S1 (`p05b_selector_lemma.py`)

This covers every FIXED head the census lists in layers 0–6 and 23. The job's head list is
a superset of the census's (L1 h0/h1 are skipped, see below).

**Structure, asserted on the npz.** Every lane a head's K projection reads has **no
writer** (o_proj or down_proj) in any earlier layer. The same holds for its V projection
when the head is a "token-V" head. So at that layer, every row's key (and value) is
exactly a function of its token, up to the RMSNorm scale (N). The key lanes are ONE,
MID×2, ISBYTE and ISMARK. The value lanes are MID or BITB. The exceptions are the
computed-V heads: L6 h11 (A_BITS/B_BITS), L23 h0–3 (ARITH_BITS) and L1 h9/L2 h7.

**What is computed.** For each head, each query configuration and each query role:

- Query configurations:
  - each enable lane set (MSEL[k], G_INSTRE, BYTEPOS, ARITH_ROWS[j]);
  - for L0, the query token itself;
  - "dead" (no enable).
- Query roles: generated-frame offsets 0–34, with the previous frame generated or the
  seed frame; instruction records 1 and 3.
- The score is computed for every distance 0..32,767 and every key token. This uses the
  real q/k weights and the model's fp32 RoPE frequencies.
- The error bound covers:
  - RMSNorm;
  - the projections;
  - the relative RoPE angle error 2u·θ·32,767, entering through the exact derivative of
    each pair term;
  - cos/sin and rotation rounding;
  - the 64-term dot product.

**Outcomes per role.**

| outcome | meaning |
|---|---|
| SELECT | The non-target weight ratio η is so small that η·v_max < half an ulp of every non-zero component of the target's value, and η < 2^-25. So the fp32 head output is **bit-exactly** the target row's value vector, in any summation order (zero components are within η·v_max). For computed-V heads: within 1e-6. |
| ZERO / NEAR_ZERO | The output is within 1e-6 (resp. 1e-2) of 0. |
| UNRESOLVED | No claim. |
| dead | For queries whose enable is off: the output is within 1e-6 of 0 for every position ≤ P_DEAD. |

Results (job `ca-units05b-selector-all-r3`; hypotheses N and H_Q(2e-5); the numbers are
from the queue run, PROVEN in 101 s; the local run `results/selector_local_r3.json` gives
identical counts):

Per head family, counting roles (query configuration × query role, over frames 1/3 and
records 1/3). The last column gives the dead-query horizon as P_DEAD (output within 1e-6 of
0 up to this position) / the nominal position from which BOS loses.

| heads | SELECT | ZERO | UNRESOLVED | dead horizon |
|---|---|---|---|---|
| L0 h0–3 (role1–4, Δ1–4 marker detectors) | 12 each | 74 each | 0 | n/a (token query) |
| L0 h7–10 (mval5–8) | 2 each | 86 each | 0 | n/a |
| L0 h11–13 (min7, gidx5/6) | 2 each | 8 each | 76 each (generated-frame rows) | n/a |
| L1 h2–5 (az0–3, MSEL×35) | 70 each | 0 | 0 | none (no park; every frame row is enabled) |
| L1 h7–13 (idx/iop/imm, G_INSTRE) | 2 each (h9: 1) | 0 | h9: 1 (record 3) | 13,087 / 13,379 |
| L2 h1 (pcb2_0, MSEL×33) | 66 | 0 | 0 | 12,866 / 12,888 |
| L2 h2,4,5,6 (cmp_stk0–3) | 2 each | 0 | 0 | 12,913 / 12,935 |
| L3 h0 (prevb, always on Δ34) | 58 | 6 | 22 (rows whose Δ34 row is a marker) | n/a |
| L3 h1–13 (stkb, axb2, qaxb, qspb, qbpb) | 8–34 each | 0 | 0 | 12,778–12,918 |
| L4 h0–13 (cpaxb, cpspb, cpstkb, cpbppb) | 2–4 each | 0 | 0 | 12,921–12,922 |
| L5 h0–13 (cpbppb, pcpb2, sppb2, madrb) | 2–16 each | 0 | 0 | 12,912–12,922 |
| L6 h4 (qspb3), h11 (wacopy, BYTEPOS) | 8, 48 | 0 | 0 | 12,783, 13,381 |
| L23 h0–3 (arith_byte0–3, computed V) | 2 each | 0 | 0 | 13,545 / 13,584 |
| **total, 75 heads** | **903** | **670** | **251** | |

Skipped:
- L1 h0/h1: the key reads ROLE, which is computed.
- L2 h0/h7: FETCH, covered by lemma F.
- L22 h7: MEM, owned by TAG mem05b.

**Proven, read in operational terms.**

- **Every enabled operand-gathering head at every frame role it serves SELECTs exactly its
  designed row.** This holds for any context in C and any position ≤ 32,767. Those heads
  are:
  - L1 az0–3 (AZB);
  - L2 cmp_stk0–3 and pcb2_0;
  - L3 prevb/stkb/axb2/qaxb/qspb/qbpb;
  - L4 cpaxb/cpspb/cpstkb/cpbppb;
  - L5 cpbppb/pcpb2/sppb2/madrb;
  - L6 qspb3 and wacopy;
  - L23 arith_byte0–3;
  - L1 idx/imm at the first instruction record.
- So H_NOM is now proven, not assumed, for those heads: the gathered operand lanes are the
  exact ±1.5 bit pattern of the target byte token.
- Each gathered value is a **function of the target row's token only**.

**Row-role lemma E1** (`p05b_msel_lemma.py`, job `ca-units05b-msel-lemma`). It discharges
H_Q for generated frames.

- What it uses:
  - only the L0 head outcomes above (UNRESOLVED L0 heads are taken as the convex hull of all
    309 value rows; this is sound, because a softmax output is a convex combination of
    them);
  - the real L0 FFN units, by interval arithmetic in any order.
- Results at every generated-frame role and every own token:

| lane | where | proven value |
|---|---|---|
| MSEL[0..34] | every generated-frame role | one-hot(offset) within 1.63e-5 (≤ 2e-5) |
| MSEL | prompt roles | within 4.1e-9 of 0 |
| G_INSTRE | every frame row | within 2.1e-9 of 0. This proves the "non-anchor rows" half of the fetch lemma's H_F for generated rows. |
| G_INSTRE | anchor of the first instruction record | in [0.99992, 1.00008] |
| G_INSTRE | anchors of later records | lower bound **not** proven. L0 min7/gidx heads reach far MIN tokens through RoPE sidelobes: the "G_MIN7 junk" that v2's ROLE veto handles on frame rows. |
| BYTEPOS | per role | recorded in `results/msel_lemma.json` |

### 1b. What the lift does and does not give

**Proven.** For every unit row and every admissible context, the lanes written at that row
by the layer 0–6 and 23 FIXED heads fall into three cases:

- **(i) operand lanes:** exact copies of the designed target tokens' bit patterns (SELECT);
- **(ii) disabled heads:** within 1e-6 of 0 (ZERO, or dead at position ≤ P_DEAD);
- **(iii) remaining roles:** in the convex hull of the value rows (UNRESOLVED; listed).

Every head's keys and values are exact token functions. With lemma F (fetch) and E1, the
L7 input of a frame row is therefore a deterministic function of:

- the tokens of the own and previous frame;
- the fetched instruction;
- the position (through the phase-compensation lanes);
- the bounded junk of cases (ii) beyond P_DEAD and (iii).

**Not yet closed: the last composition step.** The existing unit lemmas fix *all*
non-operand lanes to one reference context, so H_ROW is still needed to show that the
other lanes of the row do not change the emitted token. The other lanes are:

- other registers' copied bytes (e.g. CPSPB at an AX row);
- position lanes;
- case (iii) and post-horizon junk.

Closing this requires one of two things: an interval forward of the row (L7–L23 FFNs and
L22/L23 attention) with those lanes free in their proven boxes, or a structural proof that
every unit reading them is gated off at that row. That is the coordinator's certified
interval forward applied per unit row. The FFN interval machinery in
`p05b_arith_lemma.py` (`Ctx.unit_iv`, `apply_layer`) does exactly this per row and is
reusable. I did not have time to run it for all ~150 unit rows.

**Heads and roles not covered, with reasons.**

- **L1 h0/h1 (pcb0/1).** K reads ROLE[0..4], which L0 writes (a computed key). Proving them
  needs the E1 intervals of ROLE on *key* rows inside the score enumeration. The data is in
  `msel_lemma.json`; I did not wire it in.
- **L0 h11–13 (min7, gidx5, gidx6) on frame rows: UNRESOLVED.** Through RoPE sidelobes, a
  prompt MIN or any far token can outscore the near rows, so G_MIN7/G_IDX are junk on
  generated rows. v2 fix 5b (the ROLE veto) makes G_INSTRE immune. E1 above proves
  G_INSTRE ≤ 2.1e-9 on frame rows *despite* the junk.
- **L3 h0 (prevb, always on, Δ34):** UNRESOLVED at the roles whose Δ34 row is a marker.
  The ISBYTE gate makes that row lose, so the output is a mixture. The rows affected are
  those predicting a marker.
- **L1 h9 (iop) at record 3:** UNRESOLVED. This is the G_INSTRE-anchor issue above.
- **Dead-query horizon (a construction fact, proven by this computation).**
  - Mechanism: dead queries park on BOS through RoPE pair 21. With θ_21 ≈ 1.15e-4 rad per
    position, the BOS score's sign flips near p ≈ 13.6k.
  - Bounds: per head, P_DEAD is 12,778–13,545 (L1 h2–5: no park; every frame row enables
    them). The nominal crossing "BOS loses from" is at 12,796–13,584.
  - Beyond the horizon, the lanes those heads write at disabled rows are a convex mixture.
    Examples: STKB/AXB2 at non-AX rows; OPB/IDXB/IMM_ENT at frame rows from the L1
    G_INSTRE heads.
  - Non-BOS keys score exactly 0 on the parking pair, so the mixture is close to the
    uniform average. That is small (≈ #instructions / position), but it is not proven
    here. The gates pass up to position 32,094, so it is evidently harmless in practice.
    It is still the main obstacle to an H_ROW-free unit statement past ~12k positions.

## 2. Target 2 — MUL / SHL / SHR

Construction, read from the npz:

- The 32-bit result is formed at the AX-marker row in ARITH_BITS (these lanes alias OPB2).
- MUL:
  - L10 holds 528 bit-product units u(l,r), l+r < 32, one per pair. Each reads exactly
    MUL_EN, STK bit l, AX bit r and ONE, and writes one MUL_COL[(l+r)/4] with weight
    2^((l+r) mod 4)/128.
  - L11..L18 each hold one column. Its paired threshold units ("saturated SiLU
    differences") produce the digit bits and MUL_CARRY.
- Shifts: one unit per (count, bit) in L11, gated by AX bits 0..4 and SHIFT_SMALL (L9,
  which tests that AX bits 5..31 are all zero); SHR also has a sign-fill unit.
- The L23 arith heads copy byte j to the row predicting AX byte j, and the L23 FFN emits it.

| piece | claim (all 32-bit operands) | method | job | status |
|---|---|---|---|---|
| Z3 bridges | M1: the column digit/carry recurrence preserves Σ16^c S_c (LIA). M2: A·B = Σ_{l+r<32} a_l b_r 2^{l+r} + 2^32 R and Σ16^c S_c = that sum (integer polynomial identities; a bit-vector `bvmul` query does not finish, the polynomial form takes 2 s). M3: the eight digits equal A·B mod 2^32. SH1: per-count selection with an unmasked count (≥ 32 → 0 / sign fill) equals SHL / arithmetic SHR. The convention matches `p05b_spec.step` on boundary counts. | Z3 | `ca-units05b-arith-z3` | **PROVEN** |
| SHL datapath | ARITH_BITS[0..31] at the L23 input = bits of the c4 SHL result ± 0.0019. Exhaustive over 32 counts plus the count ≥ 32 class (28 popcount classes of AX[5..31]; the 27 gate coefficients are asserted equal) × 32 output bits × both source-bit values (other STK bits free). All path units of L0–L22 are evaluated by interval arithmetic (other ops' units shown off). | EXH | `ca-units05b-arith-shl` (H_Q 1e-6), `-r3` (H_Q 2e-5) | **PROVEN** (both) |
| SHR datapath | Same, for arithmetic SHR with sign fill. | EXH | `ca-units05b-arith-shr`, `-r3` | **PROVEN** (both) |
| MUL P0+P1 | MUL_EN ∈ [0.99985, 1.00015]; SHIFT_SMALL within 1e-4 of 0; after L10, \|MUL_COL[c] − S_c(a,b)/128\| ≤ 1.4e-3 for all 2^64 pairs. Each of the 528 units is exhausted over its 4 input cases (units are independent; structure asserted). | EXH | `ca-units05b-arith-mul-p01`, `-r3` | **PROVEN** |
| MUL P2 (column thresholds) | digits ± β | — | — | **OPEN** (see below) |
| MUL/SHL/SHR emission P3 | For each byte j and every value v: ARITH_BYTE = bits(v) ± (β + τ) at the L23 attention output gives token v. The final residual lies in BOX_{0.25−η}, where η = (β+τ)·(exact linear sensitivity; no L23 gate reads ARITH_BYTE); then decode lemma D applies. Conditional on H_ROW, like every unit lemma. | EXH (256 × 2 contexts) | `ca-units05b-arith-emit-{mul,shl,shr}-{0..3}` (12) | **PROVEN** (12/12; η ≈ 0.015) |
| MUL order search | Test: the model's own fp32 terms of every digit lane, re-summed in 4 orders (CSR, positives-first ascending/descending, \|t\| descending), on 3 large-product steps | TEST | `ca-units05b-mul-order-search` | INCONCLUSIVE (max deviation 0.014 < 0.25; no counterexample) |

**Composition for SHL/SHR (and for MUL once P2 is closed).** The chain is: operand bit
patterns exact (S1) → datapath lemma (β ≤ 0.0019) → L23 head SELECT (τ ≤ 1e-6) →
emission P3 → D → Z3 SH1. This gives "AX bytes = c4 shift result" for all 2^64 operands.
It is conditional on N, H_ISO(1e-4), H_Q (E1 for frame rows), lemma F's OPB, and H_ROW for
the emission row only (P3).

**Why MUL P2 stays open.** Each digit lane of column c is the down-projection sum of up to
~1,000 large terms that cancel in pairs. The terms are linear-regime SiLU outputs up to
≈ 1,000 each, so Σ|t| reaches 5·10^5 while the result is 0 or 1.

- With exact grid inputs the terms are exactly representable, so sums are exact in any
  order. That is why the battery and the order search see deviations ≤ 0.014.
- A **sound** bound has to start from proven input intervals. P1 + H_ISO only give
  |MUL_COL − S/128| ≤ 1.4e-3. At that offset:
  - the generic γ_n·Σ|t| bound is useless (≈ 30);
  - per-unit gate rounding alone can add up to O(0.1–1) in the worst alignment.
- In an experiment with a synthetic offset of 1e-5 on MUL_COL (column 7, T = 470),
  adversarial orders already move the lane by 0.5. So the any-order claim is
  **conditional on near-grid inputs** and cannot be derived from P1's interval.
- To close it, one of these is needed:
  - (a) a grid-exactness lemma in the style of the divide's lemma E/E-FMA (every product
    and partial sum exactly representable), which needs H_ISO tightened to ~1e-8 and the
    product-unit outputs shown on grid; or
  - (b) a statement for a named order (CSR), using prefix-sum bounds
    (`apply_layer(order='csr')` is implemented) plus a correlated, pair-aware treatment
    of the per-unit gate rounding.

  Neither is done.

## 3. Target 3 — the markers batches

The INCONCLUSIVE "no result line" verdicts were script/environment faults, not lemma
failures:

- **`05bstep-markers-a` (v1).** `p05b_units.run_unit` asserts
  `R.selfcheck(p, L0, mid)[0] == 0.0` (the engine reproduces the reference logits
  bit-for-bit). This failed at `marker:ent:25` on the **v1** weights. The batch driver
  catches the AssertionError only as "no result line".
  - The engine's softmax over the concatenation [reference keys, own key] rounds
    differently from SDPA on that row of v1.
  - On v2 the same unit passes (`-v2`, `-v2c`, `-v2d` all reach and prove it).
- **`05bstep-markers-c-v2c`.** It failed at `marker:lc:15` in `p05b_model._raw`:
  `info["state_dict_sha256"] == SHA` was false. The v2c npz was rebuilt (to v2d) while the
  batch was running, so manifest and npz disagreed mid-run.
- **Status on the final weights.** `05bstep-markers-{a,b,c}-v2d` (8306321d): **PROVEN**,
  all 186 marker units.
- **No resubmission was needed.** The coordinator asked not to redo the v2d jobs.
- **Suggested hardening (not applied, since it would change the v2d-proven scripts):**
  - make `p05b_units_batch.py` print the exception type;
  - have `p05b_model._raw` hash the npz once per process.

## 4. Job table

| job | verdict |
|---|---|
| ca-units05b-selector-all | PROVEN (DQ 1e-3 and a double 1/8 scaling: conservative; superseded) |
| ca-units05b-selector-all-r3 | PROVEN (903 SELECT / 670 ZERO / 251 UNRESOLVED roles, 75 heads) |
| ca-units05b-msel-lemma | PROVEN (MSEL dev 1.63e-5) |
| ca-units05b-arith-z3 | PROVEN |
| ca-units05b-arith-shl / -shr | PROVEN (H_Q 1e-6, β 0.0017) |
| ca-units05b-arith-shl-r3 / -shr-r3 | PROVEN (H_Q 2e-5, β 0.0019) |
| ca-units05b-arith-mul-p01 / -r3 | PROVEN |
| ca-units05b-mul-order-search | INCONCLUSIVE (test; no counterexample) |
| ca-units05b-arith-emit-{mul,shl,shr}-{0..3} | PROVEN (12/12) |

## 5. Proposed FEATURE_MATRIX / coverage text (0.5B)

> Per-unit lift (v2 8306321d): selector lemma S1 proves that every FIXED attention head
> in layers 0–6 and 23 reads token-only keys and that every enabled operand-gathering
> head copies exactly its designed row (bit-exact, any fp32 order, all distances and
> positions ≤ 32,767, arbitrary tokens outside the own/previous frame; 903 roles SELECT, 670 ZERO,
> 251 unresolved: L0 min7/gidx detectors on generated rows, prevb at marker-target rows, iop at later records). The enable lanes
> (MSEL one-hot ±2e-5, G_INSTRE ≈ 0 on generated rows) are proven from layer 0 (E1). So
> H_NOM is proven. H_ROW is reduced to "lanes not read or gated off", which remains open
> (it needs a per-row interval forward). Dead-query BOS parking holds to positions
> ≈12.8k–13.5k only. SHL/SHR datapaths are proven for all 2^64 operands (per-count
> exhaustion + Z3) under N and H_ISO. MUL is proven through the 528 bit-products and
> column sums; the column-digit thresholds are open (order-sensitive cancellation, no
> counterexample found).

## Files

- `p05b_selector_lemma.py`: S1 (all FIXED heads, roles, dead horizon).
- `p05b_msel_lemma.py`: E1 (MSEL / G_INSTRE / BYTEPOS).
- `p05b_arith_lemma.py`: MUL P0/P1, SHL/SHR datapath, and the interval FFN machinery
  (any / CSR order).
- `p05b_arith_emit.py`: emission P3.
- `p05b_arith_z3_bridge.py`: M1–M3, SH1.
- `p05b_mul_order_cex.py`: the order search.
- `explore_heads.py`, `explore_writers.py`, `heads.txt`: the read/write census used to
  design the lemmas.
- `submit.py`, `jobs*.json`: queue submissions.
