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

__SHORT__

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

__PROOFS__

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

__GATES__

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

__V3__

**Steps to make it v4 once v3 lands:**

1. Rebase this branch onto the landed v3 (the same one-hunk resolution).
2. Make `divide='v4'` the default for `version=4`, as `build(version=4)` = v3 + v4 divide, and keep
   `divide` as an explicit override.
3. Re-run the provenance jobs (`npz_provenance.py` on the v4 export, `extract.py --verify`).
4. Run the package gates (smoke/slow, corpus88, 1,096 lean) on the v3+v4 export.
5. Vendor a new package version. Do not swap in place.

## 6. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

__PROPOSED__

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
