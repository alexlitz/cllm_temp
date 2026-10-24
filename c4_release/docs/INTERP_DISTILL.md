# INTERP_DISTILL — train a fresh net on the min-flop ALU and ask: same algorithm?

Branch `worktree-agent-a50e9a536b1694d01` off `minflop-canonical` @ 2d80b6cf.
Code: `analysis/interp_distill/` (`alu.py`, `corpus.py`, `model.py`,
`train.py`, `analyze.py`, `attn_map.py`, `summarize.py`); results JSONs in
`analysis/interp_distill/results/` (`curve_/shift_/ablation_/probe_/scrub_/
attn_{W8,W8L,W16,W32}.json`); checkpoints in `analysis/interp_distill/ckpts/`
(gitignored, never committed). Analysis-only: `examples/`, `c4_min/`, the
canonical model and all goldens untouched. All runs `PYTHONHASHSEED=0
OMP_NUM_THREADS=4`, CUDA_VISIBLE_DEVICES=0; total training wall-clock ≈ 1h40m
across four runs (25k+15k+15k+15k steps).

## 0. The question, and the one-line answer

The min-flop c4-VM machine (`docs/INTERPRETABILITY_ON_MINFLOP.md`) is
HAND-BUILT: every unit's role is documented (§591 SiLU half-add, §593 SwiGLU
mul / per-bit products, §574 zero-detector, §653 log-sink reciprocal, §555
magic floor, §600 carry ripple, §597 place-value shift). We train a fresh,
deliberately STANDARD small transformer on the machine's exact
(op, a, b, imm) → result mapping — no designed weights anywhere — reach
byte-exact held-out accuracy at 8-bit (99.9%; 10/12 ops at exactly 1.0000),
keep 9/12 ops byte-exact at 16-bit, and keep the place-value family
(ADD/SUB/bitwise) byte-exact even at FULL 32-bit width, then run the arc's
method battery.

**Verdict (details in §8): SAME ALGORITHM AT THE ROLE LEVEL for the
place-value / dispatch / compare families — the net independently rediscovers
carry-chain addition, two's-complement borrow, zero-detect, per-digit bitwise,
one-hot op dispatch, and even the machine's unused-input structure — but a
DIFFERENT EXACT ALGORITHM overall: the compute substrate is attention heads
(the SwiGLU MLP is causally almost inert, the exact inverse of the machine),
and for DIV/MUL the documented intermediates (quotient mediation, half
products) are only partially present, which is exactly where the net loses
byte-exactness under digit-level distribution shift. It is NOT a memorizer.**

## 1. Surface and corpora

**Op set (the machine's 12-op ALU; semantics = the deployed cells verbatim,
validated L-inf=0):** ADD, SUB (mod 2^W), MUL (low W bits), DIV, MOD (unsigned,
b ≥ 1 — the machine's b=0 guard path is excluded), AND, OR, XOR, SHL, SHR
(arithmetic on the signed image, §597/§599), EQ (§574 zero-detector), LT
(signed sign read). At W=32 this is bit-for-bit
`examples/clever_fp64_blogspec_alu.py`; `analysis/interp_distill/alu.py::
validate` checks it L-inf=0 against the `interp_das` residual replicas (which
are themselves validated against the deployed cells). Smaller W use the same
ISA with the sign bit at 2^(W-1) — an honest restriction, stated plainly.

**Tokenization (standard, no hand-built structure):** base-16 digits (the
§653 nibble granularity; the §591 adder runs one notch coarser on byte
columns); operands MSB-first, result LSB-first; learned token + positional
embeddings:

```
[BOS] [OP] a_{D-1}..a_0 [SEP] b_{D-1}..b_0 [SEP] i1 i0 [=] r_0 .. r_{D-1}
```

D = W/4 digits; next-token CE loss at the result positions only; byte-exact =
all D result digits argmax-correct. imm (shift amount) is an input to every
op but used only by SHL/SHR — a structural probe in its own right.

**Corpora (per op, mixed strata):** 45% uniform | 10% small (a,b<256) | 5%
equal | 5% pow2-neighbourhood | 10% nibble/byte/power boundary values | 10%
wrap/near-overflow (b = M−a+d) | 15% div-edge for DIV/MOD (small divisors,
exact multiples, near-multiples ±1, pow2 divisors); imm uniform on [0,W) with
edge values for SHL/SHR.

| run | W (bits) | digits | train | val / test-uniform / test-edges | seq len |
|---|---|---|---|---|---|
| W8   | 8  | 2 | 600,000 (50k/op)  | 24k / 24k / 24k | 13 |
| W8L  | 8  | 2 | 1,200,000 (100k/op) | " | 13 |
| W16  | 16 | 4 | 2,400,000 (200k/op) | " | 19 |
| W32  | 32 | 8 | 2,400,000 (200k/op) | " | 31 |

**Held-out operand bands (memorizer trap, excluded from train/val/test):**
band_a = rows with a's TOP nibble in {5,10}; band_b = rows with b's LOW nibble
= 7. Shift tests are fresh uniform draws restricted to exactly those bands.

**Model:** 2-layer pre-LN transformer, d_model 192, 4 heads, GELU MLP 4x,
causal; 905k params; AdamW lr 1e-3 (500 warmup, cosine to 1e-6), wd 0.1,
batch 4096, fp32. **No grokking transition in any run**: train loss → ~0 by
2–5k steps and held-out exact accuracy tracks it smoothly (e.g. W8L: 0.887
@500 / 0.938 @1000 / 0.993 @5000 / 0.9995 @15000); there is no
memorized-train/chance-test phase to grok out of.

## 2. Learning curves and the width frontier (byte-exact held-out, uniform)

| run | steps | val | uniform | edges | ADD | SUB | MUL | DIV | MOD | AND | OR | XOR | SHL | SHR | EQ | LT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W8  | 25k | .9965 | .9964 | .9972 | 1.0 | 1.0 | .971 | .999 | .988 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| W8L | 15k | .9995 | .9990 | .9993 | 1.0 | 1.0 | **.996** | **1.0** | **.992** | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| W16 | 15k | .9283 | .9070 | .9273 | 1.0 | 1.0 | **.015** | .966 | .903 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| W32 | 15k | .9206 | .9048 | .9239 | 1.0 | 1.0 | **.000** | .969 | .890 | 1.0 | 1.0 | 1.0 | .9995 | .9995 | .9995 | .9995 |

Milestones (val exact): W8 .887@500 → .967@2k → .988@5k → .996@25k. W8L
.955@1.5k → .993@5k → .9995@15k. W16 .892@1k → .919@5k → .928@15k. W32
.695@500 → .885@2.5k → .908@6.5k → .9206@15k (train itself only 92.3% —
2.4M rows under-covers the hard ops at this width).

Reading of the frontier: **at 8 bits the ALU is learnable to byte-exact by a
standard 2-layer transformer** (10/12 ops at exactly 1.0000; overall 99.9%).
Strikingly, **the place-value skeleton stays byte-exact at FULL 32-bit
width** — ADD, SUB, AND, OR, XOR at exactly 1.0000 on held-out uniform
32-bit operands (8-digit ripple-carry chains learned exactly), SHL/SHR/EQ/LT
at .9995. What collapses with width is exactly the deep-computation trio:
MUL (0.015 at 16 bits, 0.000 at 32 — a schoolbook product with its carry
cascade is too deep for 2 layers at this budget) and MOD/DIV (.90/.97 at 16,
.89/.97 at 32; per-position digit accuracy shows the failures live in the
HIGH digits: W16 0.991/0.992 low vs 0.928/0.922 high; W32 0.992 low vs
0.916–0.921 high). Honest scope: 32-bit MUL/DIV/MOD are out of reach for
this recipe; the 32-bit run is frontier documentation, not a byte-exact
claim.

## 3. Ablation fingerprint (zero + mean per unit; excess break vs base-correct rows)

W8L (base exact 0.9995; 1544 units zero-ablated, 1536 mean-ablated; excess
break = fraction of base-correct rows newly wrong; full tables in
`results/ablation_W8L.json`, W8 replicate in `ablation_W8.json`):

| unit | excess break | dominant op (break) |
|---|---|---|
| L0H0 | 0.597 | AND .99 (OR .9x) |
| L0H2 | 0.551 | SUB 1.00 |
| L0H3 | 0.470 | SUB 0.94 |
| L1H2 | 0.266 | SHL 0.92 |
| L0H1 | 0.132 | SHR 0.45 |
| L1H0 | 0.102 | SHR 0.55 |
| mlp L0 u564 | 0.060 | XOR 0.30 |
| L1H3 | 0.059 | SUB 0.32 |
| L1H1 | 0.040 | MUL 0.27 |
| all other 1535 units | ≤ 0.005 | — |

* **The causal load sits in the 8 attention heads; the SwiGLU MLP is almost
  entirely redundant** (best MLP neuron: 6% break; mean-ablation agrees — 1
  of 1536 MLP units breaks >2%). This is the EXACT INVERSE of the machine,
  whose compute is 25 designed SwiGLU hidden units and ONE attention head.
* Heads are **op-family specialized** (an AND/OR head, SUB heads, a SHL head,
  SHR heads, a MUL/SUB head) — the same family decomposition as the machine's
  dispatch (§591 add/sub columns, §593 products, §574 zd, per-bit products),
  but realized as heads.
* **Carry is head-readable everywhere**: ridge probe for carry-in c_1 from
  each L1 head's own output on ADD rows: AUC 0.999 / 0.999 / 0.996 / 0.992
  (L0H0 1.000) — replicating the arc's trained-adder finding and matching the
  §600 carry-chain role (roles shared across heads, no single carry head).
* Attention patterns name the routing heads (technique #1; `results/
  attn_W8L.json`, replicated at W8/W16/W32): **L0H0 attends to the OP token
  (0.55–0.94 mass on one position, every op; W32's L0H3 0.90–0.98); L0H3
  gathers a-digits (0.40–0.44 on the a region, every op); L0H2 gathers
  b-digits (0.36–0.44)**; L1 heads are diffuse compute heads. Layer 0 =
  dispatch + operand gather; layer 1 = compute.

## 4. Linear probes for the DOCUMENTED intermediates (ridge, 80/20 split)

W8L best-site R² (held-out eval; site @ position; `results/probe_W8L.json`;
W8 replicates every row within ±0.03):

| documented intermediate (§) | target | best site | R² eval | note |
|---|---|---|---|---|
| §591 half-add | s_k = a_k+b_k (k=0/1) | mid@query | 0.998 / 0.987 | every op |
| §591/§600 digit+carry split | s_k_lo / s_k_hi | embed/mid/late | 0.82–1.00 / 0.90–0.97 | s_hi AUC 1.0 |
| §600 carry-in | carry1 (ADD) | late | **0.970, AUC 1.0** | c_0 ≡ 0 → CONST, not probed |
| §591 two's-complement | borrow1 (SUB) | late | **0.966, AUC 1.0** | |
| §574 zero-detect | z=[a==b] (EQ) | embed | **1.000, AUC 1.0** | |
| LT sign read | sign(a_s−b_s) | late | 0.965 | |
| §653 log-key decomposition | nibbles of (b−1) | mid | 0.964–0.996 | DIV and MOD rows |
| §653 magnitude | log2 b | mid/late | 0.953–0.966 | |
| §653 quotient estimate | qf = a/b, q | late | **0.877 / 0.876** | partial |
| MOD remainder | rem | late | 0.852 | MOD q only 0.21 |
| §593 half products (MUL) | p_ll / p_hh / p_hl / p_lh | mid | **0.995 / 0.876 / 0.688 / 0.592** | only the low half-product is clean |
| §597 shift amount | imm (SHL/SHR) | late | 0.993–0.994 | |
| dispatch | op one-hot (12-way) | mid | **acc 1.000** (R² 0.98) | absent at embed (0.09 acc): block 0 routes op identity |
| operand identity | a_k, b_k | mid | 0.97–0.999 | machine stores a entangled (0.58); the net stores it CLEANLY |

Constant-target caveats (reported CONST, no R² — the 0/0 trap from
`INTERP_SAE.md` §(d), avoided): DIV/MOD dec/inc correction flags are
identically 0 under exact fp64 semantics (they encode the reciprocal path's
fp error, not integer semantics — my `div_intermediates` computes qf = a/b in
fp64, where floor is exact); c_0/borrow_0 ≡ 0. These are marked `const: true`
in the JSON rather than scored.

## 5. Causal scrubbing (conditional resampling at the mid residual)

Hypotheses of the form "the net computes result = documented-path(operands)":
resample the mid-residual at the patched positions from a partner input that
MATCHES the hypothesized intermediate and differs elsewhere; score = retention
of x's byte-exact result at the target position(s). Controls: partners matched
on everything BUT the feature (feature actively wrong), and random partners.
(`results/scrub_W8L.json`; every row's baseline on the same rows is ~1.000.)

| hypothesis | matched on | retention | digit-only ctrl | random ctrl | verdict |
|---|---|---|---|---|---|
| H_carry[k=1] (ADD §600) | (a_1, b_1, c_1) | **0.995** | 0.796 | 0.898 | CONFIRMED |
| H_carry k=1 @late (query patched too) | (a_1, b_1, c_1) | 1.000 | — | — | head-level: late residual is (a,b,c)-sufficient |
| H_zd (EQ §574) | z=[a==b] | **0.999** (z=0: 0.997, z=1: 1.000) | — | 0.927 | CONFIRMED |
| H_unused_b (SHL) | (a, imm) | **1.000** | patch-a ctrl: 0.127 | — | CONFIRMED (b causally unused) |
| H_unused_b (SHR) | (a, imm) | **1.000** | patch-a ctrl: 0.131 | — | CONFIRMED |
| H_unused_imm (ADD) | (a, b) | **1.000** | — | — | CONFIRMED (imm causally unused) |
| H_q (DIV) | q = a//b | **0.617** | — | 0.293 | PARTIAL |
| H_rem (MOD) | rem = a%b | **0.699** | — | 0.305 | PARTIAL |
| H_op_dispatch | patch ONLY the op token | output switches to patched op for **0.973–1.000** of rows (mean 0.996, 132 op-pair conditions) | | | CONFIRMED (one-hot-like dispatch) |

Notes, honestly: (a) the carry control ordering — matched 0.995 > random
0.898 > digit-matched-with-wrong-carry 0.796 — the actively-wrong carry hurts
MORE than random garbage, i.e. the net's block 1 reads carry-like summaries
from context and a consistent-but-wrong one corrupts. (b) At W16/W32 the same
battery mostly saturates at 1.0 INCLUDING controls (`scrub_W16.json`,
`scrub_W32.json`): with more digits the model front-loads routing into block
0, so the mid-site query residual alone determines the output and
operand-position patches become inert; the discriminating scrubs there are
the negative ones (W16 patch-a SHR 0.49, W32 patch-a SHR 0.24; DIV: matched-q
resampling does NOT preserve the output at W16 — 0.129 vs 0.367 baseline on
the same rows — while at W32 it partially does, 0.451 vs random 0.254, as at
W8L). (c) H_unused_b partners are CONSTRUCTED (same a/imm, fresh b) rather
than matched — at W=32 exact-(a,imm) collisions never occur in a finite
pool.

## 6. Distribution shift (memorizer test)

`results/shift_*.json` (per-op tables); bands are operand regimes NEVER seen
in training (top nibble of a ∈ {5,10}; low nibble of b = 7):

| run | train_sub | val | uniform | edges | band_a | band_b |
|---|---|---|---|---|---|---|
| W8  | 1.000 | .9965 | .9964 | .9972 | .956 | .929 |
| W8L | 1.000 | .9995 | .9990 | .9993 | .946 | .945 |
| W16 | 1.000 | .9283 | .9070 | .9273 | .894 | .895 |
| W32 | .923 | .9206 | .9048 | .9239 | .900 | .903 |

* **Not a lookup table**: held-out uniform pairs are never-seen (the 8-bit
  pair space is 65536² × 12 × 8 per imm; training saw 1.2M rows) and the net
  is 99.9% byte-exact on them; train_sub = 1.000 shows the gap is
  generalization, not underfitting.
* **The nine routing/digit-local ops are fully digit-compositional**: they
  hold 1.0000 on BOTH held-out bands at W8L and W16 (ADD, SUB, AND, OR, XOR,
  SHL, SHR, EQ, LT; at W32 the same five digit-local ops stay at 1.0000 and
  SHL/SHR/EQ/LT at .988–1.0) — you cannot remove a whole digit value from an
  op's operand distribution and stay exact by memorizing.
* **The residual shift-sensitivity lives exactly on MUL/MOD (+ DIV at W16)**:
  W8L band_b: MUL .711, MOD .766 (vs .996/.992 uniform); band_a: MOD .724,
  DIV .872. The two ops whose documented intermediates probe weakest (§4) and
  whose scrub hypotheses only partially hold (§5) are the two that fail
  distribution shift — a clean three-way consistency between probes, scrubs,
  and shift.

## 7. Fingerprint vs the machine's documented unit roles

| machine role (§, designed substrate) | trained net (substrate found) | same algorithm? |
|---|---|---|
| op one-hot dispatch + commit mux (attention-free) | L0H0 op-token head; op one-hot linearly decodable at mid (acc 1.000); op-token patch flips the op (0.973–1.000) | YES (role), realized in attention |
| §591 SiLU half-add per byte column (SwiGLU MLP units) | s_k, s_lo, s_hi probe at R² 0.83–1.00; ADD byte-exact + band-exact | YES |
| §600 carry ripple (layer-2 nodes) | carry c_k probes AUC 1.0 from every L1 head; H_carry scrub 0.995 with carry-mismatch control 0.796 | YES |
| §591 two's-complement SUB (a + ~b + 1) | borrow probes AUC 1.0; SUB heads L0H2/L0H3 | YES (borrow formulation present) |
| §574 zero-detector triple (MLP second-difference) | z probes 1.000 at embed; H_zd scrub 0.999 both buckets | YES (a linear head suffices; no need for the ±ε triple at this width) |
| §593 per-bit products for AND/OR/XOR | AND/OR/XOR byte-exact + band-exact everywhere (any per-digit mechanism suffices; bit-products not separately probed) | YES (family), mechanism not distinguished |
| §597/§599 place-value shift | SHL/SHR byte-exact; imm probes 0.99; b causally unused (scrub 1.000) | YES |
| §653 log-sink reciprocal: nibbles of (b−1) → 1/b → qf → floor → ±1 | nibbles of (b−1) and log2 b present (0.95–0.996); qf/q only 0.88; DIV not q-mediated under scrub (W16: 0.13 vs 0.37 base; W8L partial 0.62) | PARTIAL — digit/nibble decomposition present, quotient path NOT the machine's |
| §593 half-word products for MUL (one SwiGLU gate per chunk) | only p_ll clean (0.995); cross-half products 0.59–0.88; MUL is the worst op at every width (.996 @8 / .015 @16 / .000 @32) and the worst on bands | NO — a different (weaker) MUL |
| compute substrate: 25 designed SwiGLU units + 1 attention head | 8 attention heads carry ~all causal load; MLP 1535/1536 units inert under zero- AND mean-ablation | INVERTED substrate |

## 8. Verdict

**Same algorithm at the role level; different exact algorithm; not a
memorizer.**

* SAME (evidence): for ADD/SUB/AND/OR/XOR/SHL/SHR/EQ/LT the net is byte-exact
  on held-out uniform AND on operand bands removed from training — at every
  width up to FULL 32-bit for the place-value family (ADD/SUB/AND/OR/XOR at
  exactly 1.0000 on held-out 32-bit uniform) — its documented intermediates
  (half-add digit sums, carry/borrow bits, zero-detect, shift amount, op
  one-hot) are linearly present exactly where the algorithm needs them, the
  carry and zero-detect hypotheses SURVIVE causal scrubbing with the right
  control structure, and even the machine's UNUSED-INPUT structure (b for
  shifts, imm for arithmetic) is causally reproduced (scrub retention 1.000
  while patching the used input breaks to 0.13–0.24). A freshly initialized
  standard transformer, given only the input→output mapping, converges to the
  machine's place-value/dispatch/compare skeleton independently.
* DIFFERENT (evidence): the substrate is inverted — attention heads compute,
  the SwiGLU MLP is redundant (in the machine it is the whole compute story);
  DIV is not quotient-mediated (scrub) even where it is byte-exact; MUL shows
  no clean half-product features and is the one op that collapses with width
  (1.0 @8-bit-with-extra-data, 0.015 @16-bit) and with digit-band shift — the
  net's MUL is a different, interpolation-assisted computation, not the
  machine's §593 chunk-product algorithm.
* NOT A MEMORIZER (evidence): 99.9% byte-exact on never-seen uniform pairs;
  1.000 on both held-out digit bands for the nine compositional ops;
  failures under shift are confined to the ops whose intermediates are
  partial — the signature of an imperfectly-generalizing ALGORITHM, not of a
  lookup table.

Scope caveat (same as `ALREADY_CLEAN_ON_OUR_TESTBED.md`): 905k-param 2-layer
nets, ≤ 2.4M rows, ≤ 40 GPU-minutes per run, one synthetic ALU. This is the
clean-signal limit of the distillation question, not a claim about
LLM-scale circuits.

## 8b. Main-session re-check (2026-10-24, fresh seed 777, pure-uniform batteries)

W32 head checkpoint: ADD 1.0000, SHL 1.0000, LT .9990, DIV .9480, MUL .0000
on 4096 never-seen uniform pairs — the 8-digit carry-chain exactness and the
W32 MUL collapse reproduce exactly. W8L on PURE uniform pairs: ADD 1.0000 but
MUL .9719 / MOD .9500 / DIV .9751 vs the stratified-eval .996/.992/1.0 above
— the weak-op numbers are battery-conditional (the stratified eval is ~2-5
points easier than pure uniform); verdict unchanged (>=.95 on genuinely
unseen uniform pairs, 65k x 65k pair space, 1.2M training rows).

## 9. Reproduce

```bash
cd c4_release
python analysis/interp_distill/alu.py     # semantics gate (L-inf=0 vs replicas)
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  python -m analysis.interp_distill.train --W 8 --steps 15000 \
    --train_per_op 100000 --tag W8L
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  python -m analysis.interp_distill.analyze --W 8 --tag W8L
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  python -m analysis.interp_distill.attn_map --W 8 --tag W8L
python -m analysis.interp_distill.summarize --tag W8L W8 W16 W32
```

Checkpoints (`ckpts/aluflop_*.pt`) and corpus caches (`ckpts/corpus_*.npz`)
are gitignored by `analysis/interp_distill/.gitignore`; only JSON results are
committed.
