# REBUILD_05B_ORDER_GAPS — closing the remaining 0.5B order-certification gaps (opt-in over v4)

*[draft — AI-written, pending review]*

Branch `rebuild/05b-order-gaps` (worktree `~/c4_wt/order-gaps`), off `minflop-canonical` 8e3d3704,
which contains v4 = `build(version=4)`, state dict `3528187f…`. Outputs are in `~/c4_runs/order_gaps/`.
Scripts are in `analysis/rebuild_05b_order_gaps/`.

The weight fixes are **opt-in**:

* `autonomous_qwen05b_divmod_endpark.build(version=4, fixes=('mul',))` or `fixes=('mul', 'memkey')`;
* or `LLMVM_05B_FIXES=mul[,memkey]` (with `LLMVM_05B_VERSION=4`) for tools that call `build()` with no
  arguments.

`build(version=4)` with no fixes still gives `3528187f` (re-checked in this tree).

## Short answer

* **Gap 1, MUL: fixed and proven.**
  * The operand bits were never the problem; they are exact. The radius is born in the soft MUL_EN
    and the soft products, and the carry chain doubles it.
  * Fix `mul` re-expresses the L8/L10/L11–L18 MUL units as the v4 divide's exact predicates and
    integer-offset steps, in the same slots.
  * `ogmul-mul-order-free` **PROVEN**: every MUL accumulator is exact in every fp32 order incl. FMA,
    and a·b mod 2^32 is correct for all 32-bit a, b. `ogmul-npz-provenance` **PROVEN**.
  * `mul_wrap` and `mul_0` now certify.
* **Gap 3, prompt-row blow-up: certifier looseness, closed.**
  * The source is the L2 `fetch_imm` CAM on prompt rows. It is a near-tie soft mix, which the
    interval rule did not bound by its convex hull.
  * New sound CIF lemma HULL. `if_var_0` (425) goes from 491/491 failing to 489/491 certified;
    `div_1` (151) is certified.
* **Gap 2, `chained` 196–199: localised. Not certifiable on v4's memory CAM, and the cause is real.**
  * It is a latest-wins read at gap 105 between two same-address store keys. The decision rests on
    the key address phases.
  * Lemmas UNI and CLR plus the weight fix `memkey` cut the key-phase radius about 70×, from 1e-3
    to 1.4e-5.
  * What remains is the summation-order freedom of the 1,305-term L9 position spline, about ±250
    nats per key score against about 100 nats of recency. That is a genuine sensitivity of F, not
    certifier looseness.
  * Closing it needs v5's exact phase codes or eviction. No token flip is known (memory battery exact).
* **Proposed next version:** `build(version=4, fixes=('mul',))`, a7339143. Gates so far: 464/464,
  5,200/5,200, edge 20,402/20,402, corpus88 88/88, I/O 5/5 + 5/5 + 2/2, literal-loop set 12/12 (rec_fib six, pshgap, loops > 30K), corpus 1,096
  lean 1,053/1,053 + 35/35, self-host one-liner exact. Every requested gate passes.
  `memkey` stays a research opt-in: it closes no gap by itself.

## 1. Gap 1 — MUL (`mul_wrap`): localised, fixed, proven

### 1.1 What the CIF trace shows (v4 3528187f, `mul_wrap` row 187 = the AX marker of the MUL step)

`cif_trace.py` prints, per layer input, the CIF radius of the named bands at the chosen row.

* **The operand bits are exact.** CMP_STK (lanes 680..711, the popped a) and AZB (325..356, b) have
  radius 0 at every layer. REBUILD_05B_V4_DIVIDE §8 said the operands arrive at ±1.5 ∓ 0.009 on
  lanes 158..189. Those lanes are PCB/PCB2/MQB (the PC and query-address bands), not MUL operands.
  That statement was a misattribution.
* **The radius is born in MUL_EN and in the products.** MUL_EN (L8) gets radius 7.1e-6. Its unit is a
  soft AND with gate 40·(x − 1.5), so ON is at silu(20), in SiLU's transition region (A5 allows 2^-20
  relative error there). The 528 L10 products have the same ON gate, 40·0.5 = 20, so MUL_COL gets
  radius 9.6e-5.
* **The carry chain amplifies it.** The L11..L18 column banks are paired SiLUs at half-integer offsets
  with gain 40, reading 128·MUL_COL. The radius is 0.23 in ARITH_BITS after L11, 6.9 after L12 and
  435 after L13, and it is inf at L18.

### 1.2 Fix `mul` (c4_min/autonomous_qwen05b_order_fixes.py `apply_exact_mul`)

The fix rewrites the old MUL units' slots in place: same layers, same unit counts (1 / 528 / 2·max_c),
no new channels. All three stages use the v4 divide's primitives:

| stage | v4 | fix `mul` |
|---|---|---|
| L8 MUL_EN | soft AND of MSEL[5] and OPB[MUL], ON at silu(20) | predicate P·(OPB[MUL] + MID[AX] − 1.5), P = 512: ON gate exactly 256, OFF ≤ −256; exact one-hot inputs, so MUL_EN ∈ {0, 1} exactly |
| L10 products (l, r), l + r < 32 | gate 40·(MUL_EN + ⅔a_l + ⅔b_r − 2.5) | conjunction predicate P·(1.5·OPB + 1.5·MID + a_l + b_r − 5.5): ON exactly P/2, else ≤ −P. Down 2^(deg mod 4)/128 / (P/2), so MUL_COL[c] = S_c/128 exactly |
| L11+c digit/carry bank | paired SiLUs at t − n + ¼, ¾, gain 40 | istep pair per threshold n = 1..max_c: gates G·(t − n + 1) and G·(t − n), G = 128, plus 1024·G·(MUL_EN − 1); A + B = w·[t ≥ n] exactly. Writes the bits of t mod 16 and (t div 16)/128 |

Here t = 128·MUL_COL[c] + 128·MUL_CARRY[c−1] is an exact integer.

| | v4 | v4 + `mul` |
|---|---|---|
| state-dict sha256 | 3528187f… | `a7339143669f9321bb565325ece3bdc4b371f7625bd506c7145ee3ccfb97b408` |
| non-zeros | 913,351 | 913,879 |
| tensors changed | — | L8, L10..L18 `mlp.{gate,up,down}_proj` (MUL unit rows/columns only) |

### 1.3 Proof (queue)

| job | verdict | claim |
|---|---|---|
| `ogmul-npz-provenance` | **PROVEN** (80 s) | `og_mul.sparse.npz` == a fresh `build(version=4, fixes=('mul',))`, 581 arrays |
| `ogmul-mul-order-free` | **PROVEN** (227 s) | every MUL accumulator is exact in every fp32 summation order incl. FMA, and the recurrence gives a·b mod 2^32, for all 32-bit a, b (details below) |
| `ogmul-tf-mul-orders` | queued | teacher-forced MUL battery (225 edge pairs, 256 random, a MUL/SHL/SHR chain) under CSR / COO / reversed COO (BATTERY) |
| local CIF `mul_wrap` | **certified** (min margin 7.56e6; 176/176 positions; v4: 65 positions failed) | `results` in `~/c4_runs/order_gaps/cif_mulwrap_og.json` |

`mul_order_free.py` reads every unit from the sparse export (nothing retyped) and checks:

* **(U) inventory:** 1 enable unit, 528 products (each (l, r) with l + r < 32 exactly once), 2·max_c
  istep units per column, with exactly the expected gate/up/down support.
* **(G) gates:** on every state, the terms are on a common 2^e grid and Σ max|term| ≤ 2^(e+24).
* **(R) regimes:** every gate on every state lies in {≤ −104} ∪ {0} ∪ {≥ 32}.
* **(D) down rows:** the same grid test for MUL_EN, MUL_COL[c], ARITH_BITS[4c+b] and MUL_CARRY[c];
  the OFF leaks lie below 2^(e−26) (lemma SNAP).
* **(S) semantics, exhaustive:** each product outputs its value iff both bits are set. Every column bank
  maps every t ∈ [0, max_c] (max = 49, 112, …, 496) to bits(t mod 16) and (t div 16)/128 exactly.
* **(Z) composition:** the coefficient map read from the weights gives Σ_c 16^c S_c = Σ_{l+r<32} 2^(l+r)
  a_l b_r ≡ a·b (mod 2^32). Z3 (integer arithmetic, S_c free in [0, raw_c]) gives t_c ≤ max_c and
  Σ 16^c (t_c mod 16) = Σ 16^c S_c mod 2^32: unsat.

The worst grid ratio is 0.0147 of 2^24 (the ARITH_BITS rows).

The proof assumes:

* **G′:** the operand bits are exact ±1.5. The CIF shows this per trace.
* **N:** the norm is the identity.
* **NI′:** no other unit or head writes the MUL lanes on the MUL row except by OFF leaks. The checker
  lists 1,593 such "foreign" OFF writers (SHL/SHR at L11 and the divide's QBIT rows) and finds no
  attention head writing a MUL lane in L8..L18.

This closes the MUL column-digit item that PROOF_COMPLETE_ALL §3 lists as OPEN (`ca-units05b-mul-order-search`).

## 2. Gap 3 — "prompt-row interval blow-up": certifier looseness, and mostly already gone on v4

### 2.1 Which programs, and what fails

On v2 (`ca-cif-c88-short-*-r3`), 11 short corpus88 programs fail from position 0 (151, 325, 326, 425,
426, 476, 525, 875, 901, 1029, 1030). On v4 (3528187f, old certifier):

* **151 (div_1)** is certified: 176/176 positions, min margin 6.5e6.
* **875 (expr_mod_0)** fails only at row 296, which is a memory read (§3).
* **425 (if_var_0)** still fails at every position. So do 550/551 (func_identity), at 44 positions
  from 56 — those are all memory reads (STK rows).

The divide part of the v2 class (2^45-gain divide gates on prompt rows) is gone with the v4 divide.
The rest was localised on 425.

### 2.2 Localisation (425, `inf_rows` in this doc's tools; v4 + mul)

* **Where it starts.** Row 97 is a MIN token in the prompt, the start of record 12. There, the L2 head
  7 `fetch_imm` (the instruction-fetch CAM for the immediate: q = 30·PCB, k = 30·IDXB) has a
  meaningless query. PCB on prompt rows is a soft average with radius 7e-3, so the fetch is a soft
  mix over about 90 keys. Score uncertainty is 35–52 nats, and IMMB gets CIF radius 117.
* **How it grows.** The L2 IMM2P units read IMMB with weight 26.7. Their gates become −140 ± 1.2e4,
  and every later layer multiplies the box: by L23 the rows 98..180 hold an unbounded radius on VBIT
  and ARITH_BITS.
* **Why every later position fails.** Every later query attends (softly, by a tiny weight) to those
  rows. An unbounded key row cannot be excluded, so every prediction fails.
* **Looseness or sensitivity?** The real values on row 97 are genuinely execution-dependent, since the
  weights of a near-tie softmax depend on rounding. But they are a **convex combination** of
  bounded value rows. The interval rule for soft rows (center + Σp_j(v_j − a)) does not use that, so
  the box grew to 117 on ±1.5 lanes. That part is **certifier looseness**.

### 2.3 Fix: lemma HULL (`cif05b.py`)

On a row whose scores are finite in every execution:

* the computed weights are ≥ 0 and sum to 1 within γ_{n+3};
* so every fp32 output lies in the convex hull of the unmasked value boxes, widened by
  γ_{n+3}·max|v| + (n+2)·2^-149. This covers normalised and unnormalised softmax and any tree.

The CIF box is intersected with that hull. Causality makes the hull a prefix min/max, so this is
cheap. With HULL, no row of 425's prompt becomes unbounded: the largest radius on a prompt row is 3.6e4
on VBIT at row 97, finite.

**Result (local CIF with UNI + CLR + HULL, v4 + mul a7339143):**

| program | v2 (r3) | v4, old CIF | v4 + mul, UNI + CLR + HULL |
|---|---|---|---|
| 151 div_1 | 176/176 fail from 0 | certified | **certified** (176/176, margin 6.5e6) |
| 425 if_var_0 | 491/491 fail from 0 | 491/491 fail from 0 | **489/491 certified**; 336–337 fail (row 516 = an STK memory read, §3) |
| 875 expr_mod_0 | 281/281 fail from 0 | 1 fail (row 296, memory read) | 1 fail (196: the same memory read) |
| 100 mul_0 | 2 fail (111–112, MUL) | — | **certified** (176/176, margin 7.6e6) |
| 550 func_identity_0 | 44 fail from 56 | 44 fail | 44 fail (all STK memory reads, §3) |

So the "prompt-row blow-up" class is closed:

* the divide part by the v4 divide (weights);
* the fetch-on-prompt-row part by lemma HULL (certifier).

What is left in these programs is the memory-read class of §3.

Lemma HULL is sound for any weights; `ogmul-cif-box-check` re-checks the interval rules empirically.
It does not help the memory reads (§3): there the hull of the two candidate values is exactly the
ambiguity.

## 3. Gap 2 — `chained` positions 196–199: the memory-CAM latest-wins read

### 3.1 Localisation (v4 3528187f; the tools are `cif_trace.py`, `att_decomp.py`, `ffn_decomp.py`)

* **The failing row.** Positions 196–199 are rows 296..299: the STK marker of step 6 (`IMM 17`) and
  its bytes. STK there is the memory word at SP, read by the L22 memory CAM (h7).
* **The candidate keys.** Two store keys share that address:
  * row 271, frame 5 (`PSH` of the quotient 0x55555555);
  * row 166, frame 2 (`PSH` of 0xFFFFFFFF).

  They are 105 tokens apart. This is a latest-wins read at gap 105, not one of the short gaps 8–14.
  The divide lanes are exact; only LMV (the read value) gets radius 1.5 at L23.
* **Why the CIF cannot decide.** On v4, the score of key 166 relative to key 271 has CIF center −882
  nats and a radius of about 9,400 nats:
  * 5,392 + 4,014 nats come from the key's radius times |q|;
  * only 3.9 nats come from the query's radius, because both keys have the same address, so the
    query's radius enters only through k_271 − k_166.
* **The key radius is the address-phase lanes ADRB (k = G_MEM · ADRB, G_MEM = 2200).** ADRB has radius
  about 1e-3 on both key rows. ADRB is produced in two steps:
  1. L7 writes the base phase cos/sin(2π·nibble/16). The units are soft ANDs, ON at silu(20), and
     their inputs MSEL and G_MEME are themselves soft (radius 3e-6 and 9e-6).
  2. L10 rotates it by the key's own position (`autonomous_phase_compensation`). The cos/sin
     coefficients come from a 1,305-knot spline in x = 1/N (L9). x is read by a uniform head (L0 h4).

### 3.2 What was tightened

Two of these are certifier looseness (fixed in the CIF) and one is a weight fix (`memkey`).

1. **Lemma UNI** (`cif05b.py`, attention). The uniform head has q = 0 exactly, so every unmasked score
   is exactly equal. Then in every execution in F:
   * e_j = exp(0) = 1 and Σe_j = n exactly;
   * x = fl(1/n) exactly, since one value row is exactly 1 and the rest are below the half-gap.

   The old rule kept a γ_n·|v*| term, which put a radius of 3e-5 on x. Through the spline gains
   (about 5e5) that gave a gate radius of 14 and QAXB coefficients at 7e-4. With UNI, x is exact and
   the coefficients are at 5e-7 to 5e-6.
2. **Lemma CLR** (`cif05b.py`, FFN). A "clear" unit silu(g)·h_c·(−1/g), with g ≥ 32 a power of two
   and an identity norm, gives exactly −x_c. So x_c + (−x_c) = 0 in every execution. The interval add
   had doubled the radius instead. This fires at L1 and L8 (QAXB lanes 496..511) and at L23 (the norm
   anchors). On key rows QAXB holds unrelated query bits with radius 1.3e-5, and this was being carried
   into the rotation coefficients.
3. **Fix `memkey`** (weights). The units writing MSEL[6..9] and MSEL[30..33] (L0), G_MEME (L3),
   KCARRY (L6) and the key ADRB phases (L7) are re-expressed as conjunction predicates at P = 512:
   * the same slots and the same literals;
   * ON gate exactly P/2, one violated literal ≤ −P;
   * every input radius below the half-gap snaps away (SNAP).

   The base phases become exact (ADRB radius 3e-43 at the L8 input, was 3.4e-5).

| build / certifier | ADRB radius after L10 (key row 166) | k-radius part of s_166 − s_271 | center gap | certified? |
|---|---|---|---|---|
| v4, old CIF | 1e-3 | 9,406 nats | 882 | no |
| v4 + mul, UNI | 1.8e-4 | 4,297 nats | (center moved) | no |
| v4 + mul + memkey, UNI | 6.8e-5 | — | — | no |
| v4 + mul + memkey, UNI + CLR | **1.4e-5** (2–5e-5 on row 271) | **500 nats** | 67 nats | **no** |

The center gaps in the table are interval midpoints, not measurements. The design recency slope is
0.95 nats/token (v3), so about 100 nats at gap 105.

### 3.3 Why it still does not certify: a real sensitivity of F, not looseness

The remaining radius is the L9 spline's down-row rounding. On key row 166, the cos coefficient lanes
(QAXB 496, 498, …; value about 1) have FFN-output radius 5.0e-6. The propagated input part
Σ|w|·R(h) is only 1.3e-11, so the rest is the γ-bound on summing about 1,300 ramp terms whose partial
sums are about 1.

* **Why this is real.** F allows any summation tree for that row. The terms are products g_u·w_u that
  are not on a common grid. So different executions in F can really differ by about 1e-6..1e-5 in the
  coefficient. The products are not exact, and an FMA and a separately rounded product give different
  values per unit.
* **How it propagates.** The rotation multiplies this by |base phase| ≤ 1, and k = 2200·ADRB. So each
  key's score carries about ±250 nats, against a latest-wins gap of about 67–100 nats at gap 105. For
  the short gaps 8–14 the gap is 7.6–13 nats.
* **So within F as defined (A1), latest-wins is not certifiable for v4's spline-compensated memory
  CAM.** At gaps below a few hundred tokens it cannot be certified by any interval method. No token
  flip is known: the teacher-forced memory battery (11 programs incl. `chained`, 4,981 positions) is
  exact on v4 + mul + memkey.
* **What would close it** is a construction change, not a certifier change:
  * make the key/query position phases exact codes. v5's anchor readouts ("an exact code e^{iφ_j}")
    are exactly this;
  * or make superseded keys unreachable (v5's latest-wins by eviction).

  Both are v5's tensors (L0/L9 heads, L1/L10 rotation inputs, L22 h7), so this branch does not touch
  them (§6).
* **Recommendation.** Certify `chained` and the memory-read class on v5. The lemmas UNI and CLR apply
  there unchanged, and `memkey` is independent of v5's tensors.

## 4. Certification results on the fixed build

CIF certifier at commit f95c72f3, which has lemmas UNI, CLR and HULL; opt-outs are
`CIF_NO_UNIFORM_EXACT`, `CIF_NO_EXACT_CLEAR` and `CIF_NO_HULL`. Weights a7339143.

**Local runs** (per-program; not queue jobs):

| program | positions | result |
|---|---|---|
| divgate `mul_wrap` | 176 | **certified** (v4: 65 failed) |
| divgate `chained` | 281 | 277 certified; 196–199 fail (memory read, §3) |
| corpus88 100 `mul_0` | 176 | **certified** (v2: 111–112 failed) |
| corpus88 151 `div_1` | 176 | **certified** |
| corpus88 425 `if_var_0` | 491 | 489 certified; 336–337 fail (memory read) |
| corpus88 875 `expr_mod_0` | 281 | 280 certified; 196 fails (memory read) |
| corpus88 550 `func_identity_0` (v4 + mul + memkey) | 386 | 342 certified; 44 fail (STK memory reads) |
| box check (psh_add, si_li × CSR/COO/reversed COO) | all residuals and logits | **inside the boxes** (TEST) |

**Queue jobs** (submitted; all use weights a7339143 and the certifier above):

* `ogmul-cif-divgate-{0..3}of4` — the 34-program divide gate;
* `ogmul-cif-divmod-{0..7}of8` — the 128-program edge grid;
* `ogmul-cif-c88-short-{0..15}of16` — corpus88 ≤ 5,000 tokens;
* `ogmul-cif-box-check` (TEST).

At the time of writing they are still pending in the shared queue (about 120 jobs ahead). The
per-program results will be in `analysis/rebuild_05b_order_gaps/results/` and in the job logs.

For comparison: v2 r3 certified 21/34 divgate, 78/128 edge grid and 31/48 logged corpus88 programs.
On v4 the CIF certifies the 128-program edge grid in all 8 shards; the remaining divgate failures
there were `mul_wrap` (fixed here) and `chained` (memory read).

## 5. Gates on the fixed build

All gates run on `og_mul.sparse.npz` = `build(version=4, fixes=('mul',))`, sha a7339143. Every
emitted token is compared with the reference VM. Outputs are in `~/c4_runs/order_gaps/gates/` and
`~/c4_runs/order_gaps/io/`.

| gate | result |
|---|---|
| GPU 464 former step-2 failures (`run_vm_divmod_battery`, header records `fixes: [mul]`) | **464/464** |
| GPU fresh battery seed 20261125 (2,000 uniform + 600 log-uniform × DIV/MOD) | **5,200/5,200** |
| GPU edge set (10,201 pairs × DIV/MOD) | **20,402/20,402** |
| GPU corpus88, lean lanes runner | **88/88**, 130,218 tokens, 3,718/3,718 steps |
| teacher-forced MUL battery (242 programs, CSR) | **42,907/42,907 positions** (local); 3-order queue job `ogmul-tf-mul-orders` queued |
| I/O on top: `build_io('neural')` 80880163, `build_io('tool')` e8e76e64 | both build; asm **5/5** lean and **5/5** stock HF; tool_hello + tool_missing **2/2** (stdout = reference) |
| GPU corpus 1,096 lean, short (≤ 9,000 tokens) / long | **1,053/1,053** short + **35/35** long = **1,088/1,088** halting programs of the 1,096 corpus, `not_exact` empty (the same set and count as v4) |
| rec_fib six + pshgap + loops > 30K, literal lean loop without compaction (GPU) | **12/12 exact**: rec_fib six (25,796 / 15,716 tokens), pshgap35/100/500, loop_sum:37, loop_mix:19 and loop_sum:38 (30,906–31,746 tokens). Output `programs_lean_gpu.json` |
| self-host one-liner compile | **exact**: `cc:oneliner` 543,831 tokens / 15,538 frames HALT, then `run:oneliner` 806 tokens exact (`all_exact: true`) |
| v4 reproduces: `build(version=4)` with no fixes | `3528187f` (unchanged) |

## 6. Coordination with v5 (`rebuild/05b-v5-unbounded`)

The v5 doc (`~/c4_wt/v5-unbounded`, REBUILD_05B_V5_UNBOUNDED) changes:

* L0 attention h4/h5 and L9 h0 (anchor readouts);
* the L0 and L9 FFN splines (removed);
* the L1 and L10 FFN rotation inputs (cos/sin now come from the anchor readouts);
* L22 h7, where the recency is zeroed and latest-wins is done by eviction.

**Tensors this branch changes** (row/column subsets named; nothing else):

| fix | tensors | rows / columns |
|---|---|---|
| `mul` | `model.layers.8.mlp.{gate,up,down}_proj` | the one MUL_EN unit (slot 2082) |
| `mul` | `model.layers.10.mlp.*` | the 528 product units |
| `mul` | `model.layers.11..18.mlp.*` | the 2·max_c column units of each layer (98, 224, …, 992) |
| `memkey` | `model.layers.0.mlp.*` | the 8 MSEL[6..9], MSEL[30..33] units |
| `memkey` | `model.layers.3.mlp.*` | the G_MEME units |
| `memkey` | `model.layers.6.mlp.*` | the KCARRY units |
| `memkey` | `model.layers.7.mlp.*` | the KEY ADRB phase units (gate on G_MEME) |

* No attention tensor is changed.
* No overlap with the v5 list. L10 is shared only as a layer: `mul` uses the product slots, while v5
  uses the phase-rotation units.
* The CIF lemmas UNI and CLR (section 3) are certifier changes, not weight changes. They are sound for
  any weights. v5 removes the uniform head and the L8 clear, so they simply do not fire there.

## 7. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

FEATURE_MATRIX, 0.5B column, after the DIV/MOD sentence:

> Order-certification fixes over v4 (opt-in, docs/REBUILD_05B_ORDER_GAPS.md):
> * `build(version=4, fixes=('mul',))`, sha a7339143, makes every MUL accumulator exact in every fp32
>   summation order, including FMA. This is PROVEN for all 32-bit operands on the real weights
>   (`ogmul-mul-order-free`; `ogmul-npz-provenance`).
> * The certified interval forward gains three sound lemmas, UNI, CLR and HULL. `mul_wrap`, `mul_0`,
>   `div_1` and `if_var_0` (except one memory read) now certify.
> * The memory-CAM latest-wins read (`chained`, the STK reads of the function programs) is not
>   certifiable on v4's spline-compensated phases. The summation-order freedom of the L9 spline alone
>   moves a key score by about ±250 nats, against about 100 nats of recency at gap 105. Closing it
>   needs v5's exact phase codes or eviction.

STATUS_MAP, 0.5B section:

> | OG-1 | MUL accumulators order-free exact, all a and b | PROVEN `ogmul-mul-order-free` (+ provenance) |
> | OG-2 | CIF lemmas UNI / CLR / HULL (certifier) | box-check PASS (local, psh_add + si_li × 3 orders; queue `ogmul-cif-box-check`) |
> | OG-3 | prompt-row interval blow-up (151 / 425 / 875 class) | closed: v4 divide + HULL; only memory reads remain |
> | OG-4 | memory latest-wins (`chained` 196–199, 550/551 STK reads) | OPEN: a real F-sensitivity of the spline phase compensation; v5 design |
> | OG-5 | gates on a7339143 | see §5 |

## 8. Files and rerun

* `c4_min/autonomous_qwen05b_order_fixes.py`: `apply_exact_mul`, `apply_exact_mem_key_phases`.
* `c4_min/autonomous_qwen05b_divmod_endpark.py`: `build(fixes=…)`, `LLMVM_05B_FIXES`, `ORDER_FIXES`.
* `c4_min/run_vm_divmod_battery.py`: the header records `fixes`.
* `analysis/proof_complete_all/cif05b.py`:
  * lemma UNI (exactly equal scores);
  * lemma CLR (exact clear units);
  * opt-outs `CIF_NO_UNIFORM_EXACT` and `CIF_NO_EXACT_CLEAR` reproduce the old certifier.
* `analysis/proof_complete_all/cif_box_check.py`: `CIF_BOX_SET`, `CIF_BOX_OUT`.
* `analysis/rebuild_05b_order_gaps/`:
  * `build_og.py`, `npz_provenance.py`;
  * `mul_order_free.py`;
  * `tf_check.py` (teacher-forced battery, sets mul / divgate / mem);
  * `cif_trace.py`, `att_decomp.py`, `ffn_decomp.py` (CIF radius localisation);
  * `submit_jobs.py`.

```
cd c4_release
PYTHONPATH=. python analysis/rebuild_05b_order_gaps/build_og.py OUT.sparse.npz --fixes mul
cd analysis/rebuild_05b_order_gaps
python mul_order_free.py OUT.sparse.npz
python ../rebuild_05b_v4_divide/on_weights.py OUT.sparse.npz cif_run.py --set divgate --ids mul_wrap chained
python cif_trace.py OUT.sparse.npz --id chained --rows 296 --bands LMV
python att_decomp.py OUT.sparse.npz --id chained --row 296 --keys 271,166
```
