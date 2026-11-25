# REBUILD_05B_V4_DIVIDE — an order-free exact radix-16 divide for llmvm-qwen2.5-0.5b (v4 candidate)

*[draft — AI-written, pending review]*

Branch `rebuild/05b-v4-divide` (off `minflop-canonical` 1053c4ca, which contains v2 8306321d).
Composition check with v3: branch `rebuild/05b-v4-divide-on-v3` (this branch merged with
`rebuild/05b-v3-memhead` bee59e4e; worktree `~/c4_wt/v4-on-v3`).

The v4 divide is **opt-in**. It does not change the default build or the package:

* `autonomous_qwen05b_divmod_endpark.build(divide='v4')`, or
* `LLMVM_05B_DIVIDE=v4` for tools that call `build()` with no argument.

The default (`divide='v2'`) still builds v2 `8306321d…` (re-checked, §5).

## Short answer

* **Built:** an opt-in v4 divide: `build(divide='v4')`, state dict `54cb882d…`. The default
  build is unchanged (v2 `8306321d` reproduced).
* **Proven** (queue, on the real built weights): every DIV/MOD accumulator from L2 to L23 is exact
  in every fp32 summation order, including FMA, for all 32-bit a and b. By composition with the
  exact-semantics lemmas, q and r equal the reference for all a and b.
  * The proof assumes A1/A5, N, G, NI and ATT2.
  * The run on the real model shows NI is not literally true on the VBIT lane (§3.2).
* **Measured, v2 vs v4:**
  * Same units, positive-first order: v2 fails, v4 is exact value for value.
  * The v2 counterexample programs (posfirst/negfirst): v4 changes 0 of 6,089 tokens.
* **Gates pass on GPU and CPU:** 464/464, 5,200/5,200, edge 20,402/20,402, corpus88 88/88, and
  the A5 orders (0 wrong).
* **Not yet certified:** the CIF does not yet certify 2 of 34 divgate MOD-big programs. The cause
  is a shared-lane issue at the output emission (§3.2), not the divide's arithmetic.

## 1. The defect being removed

Under some legal fp32 summation orders the v2 radix-16 divide is not token-invariant.

* `ca-cif-ordercex-divgate-posfirst` / `-negfirst` (REFUTED): `mod_below` emits 0 instead of 254
  at position 111 when every matrix is summed positive-first (or negative-first).
* `ca-cif-internal-order-cex` (REFUTED): the L3 down_proj value of BORROW_15 is 15 S in CSR order
  and 22.5 S positive-first.
* The v3 agent localized the token flip to L21 down_proj (`order_localize.py`).

**Cause, measured on the real units** (`order_free.py --no-refine` on `units_v2.json`, REFUTED,
438 accumulator checks over the any-order bound). Each row below gives Σ|terms| as a multiple of
2^24 grid units:

| accumulator (v2) | Σ\|terms\| / 2^24 grid | what it is |
|---|---|---|
| L21 down → BORROW+0/1 | **3.98** | MOD decoder floor(limb/256): 255 paired-SiLU ramps |
| L3/6/…/18 down → BORROW_15 | **3.75** | big-divisor borrow bank: 15·b_l − u_l against 15 multiples of 65536 |
| L4/7/…/16 down → NEXT_HIGH_k | 2.11 | candidate high residue 16e_k + c_k for invalid k (e_k down to −2^20) |
| L5/8/…/17 down → UH | 15.9 (interval bound) | stage-3 selection over unclamped candidates |

These agree with the v3 agent's localization (3.98 × 2^24 at L21 and 3.75 × 2^24 at the borrow
rows).

At the value level the v2 unit chain is not exact even in ascending order. `chain_orders.py` runs
the L2..L23 div units in fp32 under adversarial orders and compares every channel with exact
arithmetic, over 318 pairs:

* ascending order: an invalid-candidate NEXT_HIGH channel deviates by 1.4e-5;
* positive-first: 4 wrong quotients and 47 wrong remainders out of 318 pairs (unit chain only).

## 2. Construction (c4_min/divide_radix16_v4.py)

The raw layout, the stages, the wiring (`_wire_divmod`) and the channel budget (895/896) are all
the same as v2. There are three changes, all derived rather than fitted.

**(a) Integer-offset step ("istep").** For an input t that is an exact integer on every reachable
state, with G = 128:

    unit A: gate G·(t − T + 1), down +w/G        unit B: gate G·(t − T), down −w/G

* t ≤ T−2: both gates are ≤ −128, so silu is −0 in fp32 (A5's OFF regime is ≤ −104).
* t = T−1: A's gate is exactly 0.
* t ≥ T: A's gate is ≥ 128, and silu(x) = x for x ≥ 32.

So A + B = w·[t ≥ T]. The ramps are w·(t−T+1) and w·(t−T): integer multiples of w. v2's step
put its gates at G(t − T + ½ ∓ ¼), so its ramps lay on the w/2 grid and were twice as large. The
istep therefore uses **4× fewer grid units per bank**:

* floor bank: 3.98 → 0.996 × 2^24;
* borrow bank: 3.75 → 0.937 × 2^24.

Every istep threshold in the divide is an integer: borrow·65536 + 1, 0, 4096·c, 256·k and k. G is
a power of two ≥ 104, so no OFF leak remains (v2 needed the ×4 gain rescale for that).

**(b) Clamped candidate high residue.** v2 wrote NEXT_HIGH_k = 16 e_k + c_k for all 16 candidates,
including invalid ones where e_k = u_h − k·b_h − β_k ≥ −983,055. v4 writes
NEXT_HIGH_k = 16·max(e_k, 0) + c_k (digit 7: max(e_k, 0)) using one ReLU unit (gate G·e_k, down
16S/G). Stage 3 reads NEXT_HIGH_k only for valid k (e_k ≥ 0, a prefix), so the selected value is
the same. The gate sums ≤ 2^21 grid units, and every candidate channel is now exact as well.

**(c) IMM_ENT clear at L2.** L2 already clears IMMB (NEXT_HIGH/VALID) exactly. v4 clears the
IMM_ENT band (BORROW/NEXT_LOW) the same way, with 32 predicate units whose up is −x and whose gate
is 256. This turns assumption NI's "scratch is 0 at the L3 input" into a construction fact.

It is safe for other ops, checked on the weights:

* after L2, IMM_ENT is read only by div units (L3–L23 MLP rows) and by the L23 byte-2 copy head;
* no non-div MLP unit and no other attention head reads it.

v2 already overwrote IMM_ENT with divide scratch from L3 onwards on DIV/MOD rows.

Stage 3, small stage 2 and the L2/L8 predicates are unchanged.

**Size.**

| | v2 | v4 |
|---|---|---|
| state-dict sha256 | `8306321d…` | `54cb882dba4753fdf69f18eafb06412917e2444481af54998415689e8ae45bfd` |
| non-zeros | 915,996 | 915,882 (−114: istep thresholds at 0 have no ONE weight; +64 for the L2 clear) |
| div units per layer | — | identical except L2 216 → 248 |
| channels, heads, frame, vocab, config | — | unchanged |

## 3. Proofs (real built weights; queue job ids in `~/c4_runs/proof_queue/done/`)

The units file `analysis/rebuild_05b_v4_divide/units_v4.json` (sha `94c0b654…`) is extracted from
`build(divide='v4')` by `proof_05b_radix16/extract.py` (`RADIX16_DIVIDE=v4`) and records the
state-dict sha.

| job | verdict | what |
|---|---|---|
| `v4div-npz-provenance` | PROVEN | `v4a.sparse.npz` == fresh `build(divide='v4')`, 54cb882d, 581 arrays |
| `v4div-units-provenance` | PROVEN | `units_v4.json` == fresh extraction (sha 94c0b654…) |
| `v4div-order-free` | PROVEN (26 s) | §3.1 step 1, every accumulator L2..L23, all a and b, every order including FMA; worst interval ratio 0.999999 (UH row) |
| `v4div-order-free-refined` | queued | the same check with z3 maxima. The local run on L5 brings the UH row to 0.266 of 2^24 |
| `v4div-ses-z3` | PROVEN | 776 Z3 unsat: B1/B2(clamped)/B3/BA, S1/S2, INV |
| `v4div-l2-setup` | PROVEN | E (any order + FMA), F (flags, b = 0), P (packing), Z (b = 0 ⇒ inert) |
| `v4div-decoders` | PROVEN | MOD decoders bit-exact (deviation 0.0; v2 had ≤ 1e-9 leaks) |
| `v4div-fp32-small` | PROVEN | small digits 0..7, SEQ32 fp32 exhaustive |
| `v4div-ordercex-divgate-posfirst` / `-negfirst` | PASS (TEST) | 34 programs, 108 matrices in the adversarial order: 0 of 6,089 tokens change (v2: REFUTED, mod_below pos 111) |
| `v4div-a5-coo` | PASS (TEST) | CSR / COO / reversed COO: 0 wrong of 6,089 |
| `v4div-chain-orders-v2-control` | PASS (negative control) | the v2 unit chain deviates from exact arithmetic under adversarial orders |
| `v4div-chain-orders` | queued | 10,018 pairs × 6 orders, v4 unit chain against exact arithmetic (BATTERY). The local 318-pair run: exact in seq/posfirst/negfirst |
| `v4div-cif-divgate-{0..3}of4` | 2of4 **PROVEN** (8 programs). 0of4 and 3of4 **INCONCLUSIVE**: mod_below / mod_high (positions 111, 113) and mod_remainder_byte2 (111), plus `mul_wrap` (a MUL program, which fails identically on v2). 1of4 running | §3.2 |
| `v4div-cif-divmod-{0..7}of8` | running / queued | 128-program edge grid |

### 3.2 What the CIF found: the VBIT emission lane is shared with soft base writers (open)

`div_*` and `mod_*` with small b certify. The MOD-big failures were localized with
`CIF_TRACE_ROW` and the probes `/tmp/probe_cif.py` / `/tmp/probe_vbit.py` (inline in this
section's description).

* **The divide lanes are exact.** Every divide lane on the AX row (UL/UH/BL/BH/A, BORROW/NEXT_*,
  VALID, QBIT, flags) carries CIF radius ≤ 2e-44 through L22. The CIF independently confirms the
  order-free result on the real model.
* **The failing lane is VBIT (lanes 2..9), at L23.** The MOD-big low-byte decoder writes 8·bit into
  VBIT through 255 integer ramps, Σ|terms| = 520,200. The same down rows also carry non-divide
  base units:
  * L22 unit 0 and L23 units 512..: soft gates at ±20;
  * their values are −4.0000000678 and +8.2e-9, i.e. off-grid.

  The CIF's lemma SNAP therefore has to treat the whole −4 term as perturbation and falls back
  to γ_n·Σ|terms| ≈ 17 > margin.
* **No token flip found.** In fp32 the off-grid part (≤ 5e-7) is absorbed once the partial sum
  passes magnitude 4. All gates and both adversarial orders emit the right tokens. But this is
  not certified.
* **The same applies to the byte-2 row.** The L23 decoder of the attention-copied scalar writes
  VBIT by ramps too.
* **v2 had the identical mixing, with 2× larger ramps.**

Proposed fix (v4b, not built). Keep large ramp sums off any lane that a base unit also writes:

1. Decode both low bytes at L22. The low byte is t = limb − 256·h, linear in L22's input, so
   split and low merge into one layer. Write the bits to ARITH_BITS only.
2. At L23, write VBIT += 8·bit with one single-term linear unit per lane. Σ|terms| ≈ 12, so the
   CIF fallback bound is ~1e-6.
3. Byte 2: copy the 8 decoded bits of byte 2 (or 8·bit) through 8 v lanes of L23 kv-group 0.
   Rows 34..63 are unused; head 2's o columns 24..32 and 34..41 are free. This replaces the
   scalar copy into NEXT_LOW, and with it the ramp decoder on the byte-2 row.

Then re-run order_free, decoders, the CIF divgate shards, and the gates.

### 3.1 Theorem (q/r for all 32-bit a, b, every summation order)

Assume the following:

* **A1/A5** from PROOF_COMPLETE_ALL §2.1: any summation tree, FMA or not; silu(x) = x for x ≥ 32;
  |silu| ≤ 2^-148 for x ≤ −104; silu(0) within 2^-149.
* **N**: RMSNorm is the identity at these layers.
* **G**: the L1 gather delivers exact ±1.5 operand bits.
* **NI**: no non-div unit and no attention head writes the divide channels on the DIV/MOD row,
  except the attention-written IMMB/IMM_ENT that L2 clears.
* **ATT2**: the L23 byte-2 copy delivers S·v exactly.

Then, on the DIV/MOD row, every fp32 execution of L2..L23 produces:

* the quotient bits of a div b (DIV);
* the remainder bytes of a mod b (MOD);
* 0 and 0 for b = 0.

These hold for every a, b in [0, 2^32).

Proof, by composition:

1. **Order-free exactness** (`order_free.py`). Every gate/up dot product, ON product h = g·u,
   down_proj row and residual add of every div unit in L2..L23 is exact under every summation
   tree, with or without FMA:
   * all terms are multiples of 2^e, and Σ max|term| ≤ 2^(e+24);
   * leaks from OFF/zero gates are below 2^(e−26) (SNAP).

   This is checked symbolically on all reachable states: big path (b ≥ 256), small path
   (1 ≤ b ≤ 255) and b = 0, each for DIV and MOD, plus the MOD byte-2 row. Each state is
   described by the stage outputs that ses_z3 proves under exact semantics. Every gate is shown to
   lie in {≤ −104} ∪ {0} ∪ {≥ 32} wherever its unit's up value can be non-zero. Hence the fp32
   values equal the exact-semantics values (SES).
2. **SES arithmetic** (`ses_z3.py`, 776 Z3 unsat). Covers the digit steps B1/B2 (clamped
   NEXT_HIGH)/B3/BA and S1/S2, plus the radix-16 invariant INV (step, prefix, final, big-init,
   limb range).
3. **L2 setup** (`l2_setup.py`): any-order-exact dot products including FMA, flags for every
   b class including b = 0, and operand packing.
4. **Decoders** (`decoders.py`): MOD bytes for every remainder (exhaustive); DIV writes nothing.
5. Chaining digits exactly as PROOF_05B_RADIX16_DIVIDE §4. That section was proven "SEQ32 only"
   for small b and "SES only" for big b; step 1 now lifts both paths to **every** order.

The tightest proven margins are:

* the UH row of stage 3: 0.999999 of 2^24, from the interval bound;
* the MOD floor bank: 0.996;
* the small-path UL row: 0.996, from the interval bound;
* the borrow bank: 0.937.

All other accumulators are ≤ 0.125 of the bound.

## 4. Gates (v4 54cb882d unless stated; every emitted token compared with the reference VM)

| gate | CPU | GPU |
|---|---|---|
| 464 former step-2 failures (`run_vm_divmod_battery`) | **464/464** (`v4div-cpu-battery-464`) | **464/464** |
| fresh battery seed 20261125, 2,000 uniform + 600 log-uniform × DIV/MOD | queued (`v4div-cpu-battery5200-{0..7}of8`) | **5,200/5,200** |
| edge set (10,201 pairs × DIV/MOD) | queued (`v4div-cpu-edge-{0..15}of16`) | **20,402/20,402** |
| divgate counterexample programs, posfirst / negfirst over all 108 matrices | **0/6,089 changed** each | — (CPU emulation of the order) |
| A5 orders CSR / COO / reversed COO (34-program gate, teacher-forced) | **0/0/0 of 6,089** | — |
| corpus88, lean runner (`LLMVM_05B_NPZ` = v4 export; non-divide regression check) | — | **88/88**, 130,218 tokens |

Gate outputs are in `~/c4_runs/v4_divide/gates/`. Every header records `divide: v4` and sha
54cb882d.

## 5. v3 composition (what is needed to make this v4)

* `rebuild/05b-v4-divide-on-v3` = this branch merged with `rebuild/05b-v3-memhead`. The only
  conflict is the `build()` signature in `autonomous_qwen05b_divmod_endpark.py`; the resolution
  takes `version ∈ {1, 2, 3}` and `divide ∈ {v2, v4}`.
* `build(version=3)` still gives v3 `664819cd…`. `build(version=3, divide='v4')` gives
  `17d40fec48a4fce1d82d2d32ac1c3a81c19554d06a8588f3b151b6e6ae4ef6a4`.
* Array-for-array checks:
  * v3+v4 differs from v4 only in L22 q_proj/k_proj (the memcam recency patch);
  * v3+v4 differs from v3 only in L2–L23 MLP tensors (the divide).

  So the divide units of v3+v4 are identical to `units_v4.json`, and the proofs of §3 carry over
  unchanged. The memread/eviction proofs of v3 touch only L22 attention and are unaffected.

Gates on v3+v4 (`17d40fec`, GPU, from the merged tree):

* 464/464;
* 5,200/5,200;
* edge set running (`v3v4_edge_gpu.jsonl`).

**Steps to make it v4 once v3 lands:**

1. Rebase this branch onto the landed v3 (the same one-hunk resolution).
2. Make `divide='v4'` the default for `version=4`, as `build(version=4)` = v3 + v4 divide, and keep
   `divide` as an explicit override.
3. Re-run the provenance jobs (`npz_provenance.py` on the v4 export, `extract.py --verify`).
4. Run the package gates (smoke/slow, corpus88, 1,096 lean) on the v3+v4 export.
5. Vendor a new package version. Do not swap in place.

## 6. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

FEATURE_MATRIX, 0.5B column, DIV/MOD sentence:

> v4 divide candidate (opt-in `build(divide='v4')`, sha 54cb882d; docs/REBUILD_05B_V4_DIVIDE.md):
> integer-offset steps make every divide accumulator exact in every fp32 summation order,
> including FMA. This is PROVEN for all 32-bit a and b on the real weights (`v4div-order-free`,
> `v4div-ses-z3`, `v4div-l2-setup`, `v4div-decoders`), assuming A1/A5, N, G, NI and ATT2.
> The v2 order counterexample no longer flips a token. Not yet swapped. The CIF does not yet
> certify the MOD-big emission because the VBIT lane is shared with soft base writers (fix
> designed, not built).

STATUS_MAP, 0.5B section:

> | V4-1 | divide accumulators order-free exact, all a and b | PROVEN `v4div-order-free` (+SES/L2/decoders) |
> | V4-2 | v2 order counterexample (posfirst/negfirst) | PASS on v4, 0/6,089 |
> | V4-3 | gates GPU 464 / 5,200 / edge 20,402; CPU 464 | PASS; CPU 5,200/edge queued |
> | V4-4 | CIF divgate | 2 MOD-big programs INCONCLUSIVE (VBIT shared lane, §3.2); mul_wrap pre-existing |

## 8. v4b — NI holds on VBIT (built 2026-11-25, opt-in `build(divide='v4b')`)

The fix proposed in §3.2, built as described with one simplification found on the weights.

The L23 attention heads 0..3 already copy ARITH_BITS[8h..8h+7] from the AX row into ARITH_BYTE
at the byte-h row (v rows 0..31 ← lanes 54..85). This is the path DIV uses for its quotient
bytes. So once all four remainder bytes are in ARITH_BITS before L23, MOD needs nothing of its own:

* **L21:** floor(limb/256) bank, unchanged.
* **L22:** for both limbs, istep byte decoders of the high byte (from h) and of the low byte
  (from t = limb − 256h, an exact integer at the L22 input). They write ARITH_BITS only; 2,040
  units.
* **L23:** no divide unit. The L23 byte-2 scalar copy (head 2 lane 33 → NEXT_LOW) and the byte-2
  ramp decoder are removed.
  * Byte 0 is converted ARITH_BITS → VBIT by the base L23 units, exactly as for DIV.
  * Bytes 1–3 ride the base head copies.
* **The divide no longer writes VBIT or any lane that a base unit writes.** Assumption ATT2 is gone
  too (no attention copy of a divide scalar).

| | v4 | v4b | v3 (e7aad237) + v4b |
|---|---|---|---|
| state-dict sha256 | 54cb882d… | `eb37ad3c07c77c42171d01835961a770f5b63453a0cb0722cb2b4fd632f9d810` | `3528187f2ef599ed274b83c3bb29d62e9541846d2547d28eb2d19ce73574a2f1` |
| units file | units_v4.json 94c0b654 | units_v4b.json 5e8d3ce6 | MLP tensors identical to v4b (array check) |

v3+v4b differs from v4b only in L0/L1 q_proj and L22 q/k (the v3 fixes). It differs from v3
e7aad237 only in L2–L23 MLPs and in L23 v/o (the removed byte-2 copy). Branch
`rebuild/05b-v4-divide-on-v3` was recreated on the latest v3 (b4f4df4b7). `build(version=3)`
reproduces e7aad237.

**Local results (v4b):**

* `order_free.py`: PROVEN on units_v4b. Worst row 0.999999 (UH, interval bound); the L22 byte
  rows are at 0.0039.
* `decoders.py`: PROVEN, deviation 0.0. There is no byte-2 unit and no VBIT write.
* CIF on v4b (`results/cif_divgate_4prog_v4b.json`):
  * **mod_below, mod_high and mod_remainder_byte2 are now certified for every execution in F**
    (min margins 7.3e6 / 6.5e6 / 7.6e6). All three were INCONCLUSIVE on v4.
  * mul_wrap is still INCONCLUSIVE, with the same 65 positions as on v2 and v4.

**mul_wrap is a separate, MUL-side issue with the same shape** (CIF trace, row 187):

* The MUL operand bits come from the L1 gather (lanes 158..189). Their centers are ±1.5 ∓ 0.009,
  not ±1.5, with radius 8e-5.
* The L10 partial-product units read them directly in up_proj, so the products are off-grid.
* The radius appears in ARITH_BITS bit 0 after L11 (0.23) and doubles with each bit through the
  carry cascade (L12..L17), reaching inf at L18.

What it needs (MUL owner, not done here):

* an exact operand snap before the partial products, i.e. L2-style conjunction predicates that map
  ±1.5±0.01 to exact values;
* integer-offset carries, so that every MUL accumulator is on-grid.

The order_free checker can then be pointed at the MUL units in the same way.

**Queued jobs:**

* v4b proofs: `v4bdiv-{npz-provenance, units-provenance, order-free, ses-z3, l2-setup, decoders,
  fp32-small, chain-orders}`.
* v3+v4b: `v3v4bdiv-{npz-provenance, ordercex-divgate-posfirst/negfirst, a5-coo,
  cif-divgate-{0..3}of4, cif-divmod-{0..7}of8}` and CPU `v3v4bdiv-cpu-battery-464,
  -battery5200-{0..7}of8, -edge-{0..15}of16`.
* GPU: v4b and v3+v4b 464 / 5,200 / edge, plus v3+v4b corpus88 (`~/c4_runs/v4_divide/gates/`).
* The v4 CPU 5,200 / edge shards were withdrawn as superseded.

**Results.** Queue job ids are in `~/c4_runs/proof_queue/done/`; GPU gates are in
`~/c4_runs/v4_divide/gates/`.

| item | v4b eb37ad3c | v3+v4b 3528187f |
|---|---|---|
| npz provenance | PROVEN `v4bdiv-npz-provenance` | PROVEN `v3v4bdiv-npz-provenance` (built in the v3-merged tree) |
| units provenance / order-free / ses-z3 / l2-setup / decoders / fp32-small | all PROVEN (`v4bdiv-*`) | same MLP tensors (array check) |
| order-cex posfirst / negfirst (34 programs, 108 matrices) | — | PASS: 0 of 6,089 tokens change in each |
| A5 orders CSR / COO / COO_rev | — | PASS: 0/0/0 |
| CIF divgate | mod_below, mod_high, mod_remainder_byte2 certified (local) | shards 0/4 and 2/4 PROVEN; 1/4 INCONCLUSIVE (`chained`, below); 3/4 INCONCLUSIVE (`mul_wrap`) |
| CIF divmod edge grid (128 programs) | — | **all 8 shards PROVEN** (v4: the MOD-big programs were not certifiable) |
| GPU 464 / 5,200 / edge | 464/464, 5,200/5,200, 20,402/20,402 | 464/464, 5,200/5,200, 20,402/20,402 |
| GPU corpus88 (lean, no CUDA graph) | — | 88/88, 130,218 tokens |
| CPU 464 / 5,200 / edge | — | queued `v3v4bdiv-cpu-*-r2`. The first submission ran in the v4b-only tree, built eb37ad3c, and its hash check correctly REFUTED it; that run was withdrawn |

**The two remaining CIF failures are outside the divide. Both fail identically on v2, v4 and v3+v4b.**

* **`mul_wrap`:** the MUL operand snap and carry chain (above).
* **`chained`** (DIV; PSH; IMM; MOD): positions 196–199 are the STK bytes of the step right after
  the PSH of the quotient. In the CIF trace of row 296, the divide lanes are exact. Lanes 361..365
  get radius 1.5 only at L23, from a read of the just-pushed stack value. This is consistent with
  the open short-gap latest-wins case of the memory read (PROOF_COMPLETE_ALL item 4: gaps 8–14
  OPEN). Not localized further.

The CUDA-graph corpus88 run in the v3 tree's `fast_qwen05b` hit "operation not permitted when
stream is capturing" in `torch.sparse.mm`. That is a runner issue; the no-graph run is exact.

## 9. v4 = v3 + v4b (built 2026-11-25 after v3 landed)

* **Builder.** This branch merges minflop-canonical 193ab3731, where v3 has landed.
  `build(version=4)` = v3 fixes + `divide='v4b'`. Version 4 rejects any other divide.
  * `build(version=4)` → `3528187f…` (913,351 non-zeros). That is the same state dict as the
    v3+v4b candidate, so every gate run on 3528187f is a v4 gate.
  * The same builder reproduces v2 `8306321d` and v3 `e7aad237`.
* **Package.** pkg-05b, branch `release/llmvm-qwen05b`, commit 29530e9ab. **Not uploaded.**
  * `tools/vendor.py` vendors `divide_radix16_v4.py` and pins `DEFAULT_VERSION = 4`; the
    research-only `DEFAULT_DIVIDE` switch is pinned off.
  * `tools/build_weights.py` gives 3528187f, byte-identical to the research export.
  * `api.build(version=3)` = e7aad237 and `version=2` = 8306321d.
  * v3 is kept recoverable: tag `llmvm-qwen05b-v3`, `build_manifest.v3.json`,
    `weights/v3/llmvm_qwen05b.v3.sparse.npz`.

| v4 gate (3528187f) | result |
|---|---|
| GPU 464 / 5,200 / edge (as v3+v4b) | 464/464, 5,200/5,200, 20,402/20,402 |
| GPU corpus88 lean | 88/88 |
| order-cex posfirst / negfirst; A5 orders | 0/6,089 each; 0/0/0 |
| CIF divmod edge grid | 8/8 shards PROVEN |
| prompt-reach probe N = 1500…4000 (prompt ≤ 32,077), GPU | **9/9 exact** |
| I/O wrapper on v4: `build_io('neural')` 4e34b665, `build_io('tool')` decd848c | both build; asm 5/5 lean, 5/5 stock HF; tool_hello + tool_missing 2/2 (stdout = reference = gcc) |
| package smoke + slow | **CPU 6 passed** (corpus sample deselected). GPU: first run 5 passed, 2 CUDA OOM at setup (contention); re-run queued (`gates_v4/gpu_C2.sh`) |
| self-host one-liner, lean 1,096 short/long, plain literal-loop set (pshgap, rec_fib six, loops > 30K) | running (`~/c4_runs/v4_divide/gates_v4/`) |
| rec_fib six without compaction, CPU lean | queued `v4-recfib-lean-cpu-{a,b}` |
| npz provenance (version=4) | queued `v4-npz-provenance` |
| CIF corpus88 | short shards queued `v4-cif-c88-short-{0..7}of8`. The long programs (> ~5K tokens) are not attempted: the CIF holds whole-trace interval state, beyond the 8 GB queue cap |
| CPU 464 / 5,200 / edge | queued `v3v4bdiv-cpu-*-r2` (same weights) |

## 7. Files and rerun

* `c4_min/divide_radix16_v4.py`: istep/relu compilers and the v4 stage/decoder unit lists.
* `c4_min/autonomous_qwen05b_divmod.py`: `_wire_divmod(divide=…)`, the IMM_ENT clear, and
  `vm.div_unit_ranges`.
* `c4_min/autonomous_qwen05b_divmod_endpark.py`: `build(divide=…)` and `LLMVM_05B_DIVIDE`.
* `c4_min/run_vm_divmod_battery.py`: the header records `divide`.
* `analysis/proof_05b_radix16/{core,extract,ses_z3,l2_setup,decoders,fp32_small}.py`:
  * `RADIX16_UNITS` / `RADIX16_DIVIDE` / `RADIX16_SES_OUT` select the units file;
  * the B2 spec is clamped for v4.
* `analysis/rebuild_05b_v4_divide/`:
  * `build_v4.py` (build + sparse export);
  * `order_free.py` (§3.1 step 1);
  * `chain_orders.py` (adversarial-order battery);
  * `on_weights.py` (runs complete-all tools — `cif_run`, `order_cex`, `p05b_coo_locate` — on any
    export);
  * `a5_test.py`, `battery_test.py`, `npz_provenance.py`, `submit_jobs.py`;
  * `units_v4.json`, `units_v2.json`.
* Outputs: `~/c4_runs/v4_divide/` (sparse exports `v4a.sparse.npz` 54cb882d, `v3v4.sparse.npz`
  17d40fec; gates in `gates/`).

```
cd c4_release
PYTHONPATH=. python analysis/rebuild_05b_v4_divide/build_v4.py OUT.sparse.npz --divide v4
cd analysis/rebuild_05b_v4_divide
RADIX16_UNITS=$PWD/units_v4.json python order_free.py --layers 2:24
(cd ../proof_05b_radix16 && RADIX16_UNITS=$PWD/../rebuild_05b_v4_divide/units_v4.json python ses_z3.py)
RADIX16_UNITS=$PWD/units_v4.json python chain_orders.py --n 2000
python on_weights.py OUT.sparse.npz order_cex.py --set divgate --order posfirst --where all
LLMVM_05B_DIVIDE=v4 python -m c4_min.run_vm_divmod_battery --set edge --device cuda:0 --out edge.jsonl
```
