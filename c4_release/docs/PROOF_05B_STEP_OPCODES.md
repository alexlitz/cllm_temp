# PROOF_05B_STEP_OPCODES — per-step computation of llmvm-qwen2.5-0.5b

*[draft — AI-written, pending review]*

Target: the canonical 0.5B model's single step, excluding divide and long-range memory
attention margins. Given a correct previous frame, do the 35 emitted tokens equal the
reference step for every wired opcode? READ/PRTF are not wired, so they are out of scope.
The GLM workers own the per-opcode unit lemmas. This document covers opcode fetch, the
token decode / argmax margins, dispatch, and the composition step that joins them.

Weights: `hf_release/llmvm-qwen2.5-0.5b/weights/llmvm_qwen05b.sparse.npz`
(state-dict sha `5bccf8bb…`, 881,546 non-zeros). The weights are never densified; every
script loads them in `analysis/proof_05b_step/p05b_model.py`.
Branch `proof/05b-step-opcodes`. Scripts and results are in `c4_release/analysis/proof_05b_step/`.

## Headline

| claim | status | method | queue job |
|---|---|---|---|
| **V. Vocabulary reduction**: all 151,628 non-VM embedding rows equal row 0, and all rows share the 4 constant lanes (ONE plus 3 norm anchors) | **PROVEN** | EXH (every row) | `05bstep-decode-lemma` |
| **D. Decode lemma**: residual in BOX_0.25(target, own) ⇒ argmax over the full 151,936 vocab is the target, for **every summation order** | **PROVEN** | EXH + exact interval / fp32 forward-error bound | `05bstep-decode-lemma` |
| **F. Fetch lemma**: under H_F(0.01), the L2 fetch heads give every non-matching row a softmax weight of exactly 0, for all 2^16 PCs, Δ ≤ 4096 | **PROVEN** | EXH (vertex enumeration of a multilinear bound) | `05bstep-fetch-lemma` |
| F at reach Δ ≤ 8192 | **PROVEN** | same | `05bstep-fetch-lemma-D8192` |
| H_DEC / H_F actually hold on real runs | BATTERY | teacher-forced measurement | `05bstep-hyp-battery` (queued) |
| full-step e2e (35 tokens + HALT) on designed register sweeps, 18 sweeps | BATTERY | teacher-forced, CSR order | local run (prior agent's `P05B_LIMIT=600` pass) |
| dispatch / opcode gating inside the FFN stack | BATTERY only | covered by the e2e sweeps | — |
| **composition**: next frame = reference step | **NOT PROVEN** | the schema is explicit (below); the middle link is battery-only | — |
| summation-order positions (A5's 37/6,089) | measured | located and attributed | `05bstep-coo-locate` |

## Model structure facts used (exact, read from the npz)

- Attention exists only in layers **0–6, 22 and 23**. Layers 7–21 have zero q/k/v/o
  weights, so they act on each position independently.
- RMSNorm is an exact identity before layer 23. Three anchor lanes hold 24·2^20, 16·2^20
  and 8·2^20 (lanes 1, 889, 890), and 24²+16²+8² = 896, so rsqrt is exactly 2^-20 against
  a gain of 2^20. The layer-2 input differs from its norm by at most 7e-40. Layer 23's MLP
  removes the anchors, so the final norm acts on the payload only.
- The tied head reads 71 lanes: ONE, the anchors, BITB×8, PHASE×4, OPB×40, MID×13,
  ISBYTE and ISMARK. The lane roles are derived from the embedding itself in
  `p05b_decode_lemma.semantics` (asserted, not typed in by hand).

## D. Decode lemma (frame emission and token decode)

**Statement.** Let x be the fp32 residual entering the final RMSNorm at an emitting
row. Let t be the reference next token and o the row's own token, where (t, o) is a
frame-grammar pair:

- byte t (all 256 values), with o any byte, a register marker, MST or MNP;
- marker t ∈ {AX, SP, BP, STK, MST, MNP, END}, with o a byte;
- PC marker, with o ∈ {END, SEED};
- HALT, with o = END.

That is 69,123 pairs. If every head lane of x lies in BOX_δ(t, o), then the
argmax of `E · (γ ⊙ fl(x·r))` over the full vocabulary is t. This holds for any positive
rsqrt value r and for every summation order of the head dot products (dense BLAS with or
without FMA, CSR, COO).

**The box.** The box is the nominal emission code ± δ = 0.25 on each lane:

- The own token's embedding payload stays in the residual.
- A byte emission adds ±4 on each bit lane.
- A marker emission adds 8 on the target's MID lane and cancels the own token's ±1.5
  bit lanes.
- The 40 OPB lanes are each free in [−δ, 1+δ].
- The anchors are 0 ± 1e-3.

The code was read off the construction. Every emitting row measured satisfies it
(battery below).

**Method.**

- Exact minimum of the linear logit difference over the box, taken per coordinate in
  float64 with an explicit float64 error term.
- This minimum must exceed the any-order fp32 bound (u + γ_n(1+u))·(Σ|E_t x| + Σ|E_u x|).
  Here u = 2^-24, n is the row's non-zero count, and one rounding of `x·r` is included.
  Multiplying by γ = 2^20 is exact.
- The other 151,627 non-VM tokens are covered by the vocabulary reduction (V).

**Result.** PROVEN. The worst margin after the fp bound is 0.435. It occurs for target
MNP against the own-byte competitor (own byte 226).

Rerun: `python3 p05b_decode_lemma.py --delta 0.25 --delta-anchor 1e-3` (about 30 s).

**Consequence for summation order.** Once the residual is inside the box, no
summation-order change in the head can flip a token. Any order sensitivity must
therefore enter upstream (see the A5 section).

## F. Fetch lemma (program-token lookup by PC)

The fetch heads are L2 head 0 (fetch_op, kv group 0, q gain 30, k gain 60) and L2 head 7
(fetch_imm, kv group 1, gains 30 and 30). They use content lanes on RoPE pairs 24–31,
with bits b and b+8 sharing a pair, and an instruction gate on pair 23.

**Hypothesis H_F(δ)**, on the normalised layer-2 input:

- **Query row:** ONE = 1±δ and PCB_b = ±1.5±δ, encoding the low 16 bits of the PC
  being executed.
- **Instruction anchor row** (the last immediate byte of instruction i; it is the only
  row with G_INSTRE = 1): G = 1±δ and IDXB = ±1.5·bits(i)±δ.
- **Every other row:** G and IDXB are 0±δ.

**Statement.** Fix δ = 0.01, positions ≤ 2^20, and query–key distance ≤ D for the matching
key and for every competing key. Then for every P ∈ [0, 2^16) and every other key (any
index ≠ P mod 2^16, or any non-anchor row), score(match) − score(other) ≥ GAP:

- D = 4096: GAP = 2960.7, which is 370 nats after the 1/8 scale.
- D = 8192: GAP = 2235, which is 279 nats.

Both exceed 104 nats, so every non-matching `exp(s − max)` underflows to exactly 0.0
in fp32. The head output is then exactly the matching anchor row's value vector.

**Method.**

- The q and k weights are read from the npz. The script asserts that the signal lanes
  read only ONE, PCB, IDXB and G_INSTRE.
- The gap is bounded per RoPE pair as a multilinear function of 10 interval variables:
  q_a, q_b, the two keys' lanes, and (cos, sin) for each key. The (cos, sin) box
  over-approximates the arc. The minimum is attained at one of the 1024 vertices,
  which are enumerated.
- The pairs are then combined exactly over all 2^16 query PCs, with the constraint that
  at least one CAM pair differs.
- The fp32 RoPE angle error (8u·pos·θ) and a dot-product error bound (γ_n + 8u)·Σ|q||k|
  are included.

**Scan.** GAP is 3526 at D = 256, 3276 at 2048, 2961 at 4096, 2235 at 8192 and 456 at
16384. At 16384 the match still wins by 57 nats, but the non-matching weights are no
longer exactly zero.

**Capacity.** The fetch keys distinguish 65,536 instruction indices. Positional reach
is proven to Δ ≤ 8192 with exact zeros. A program with prompt and trace tokens within
8192 of the current frame is fully covered. Longer runs rely on compaction
(`proof-05b-compaction`, not mine).

Rerun: `python3 p05b_fetch_lemma.py --delta 0.01 --D 8192` (about 20 s). Add `--scan`
for the D table.

**Not covered here:**

- The anchor row's OPB and IMM_ENT come from the L1 `iop`/`imm*` fixed-distance heads,
  and its IDXB comes from the L1 index heads. These values are measured exact (deviation
  0.0 on every anchor in the battery) but are not proven.
- Side fact, computed from the real L1 q/k gains (q 100, k 600/700): the 4-pair selector
  bank's first near-recurrence that drops below 104 nats is at distance offset 596,513.
  So fixed-distance selectors are not a practical limit.
- The first emitting row of each frame (the previous frame's END token) carries the
  **previous** step's PC in PCB, so its fetch returns the previous instruction. That row
  only emits the constant PC marker, and the decode lemma leaves OPB free, so this does
  not affect decoding. It is still a place where H_F does not hold, and the battery
  reports it separately.

## Hypothesis battery (H_DEC, H_F on real runs)

`p05b_hyp_battery.py` teacher-forces the 34 gate programs plus 300 seeded random programs
over all wired non-divide opcodes, and measures box violations.

- Smoke (3 programs, 2,068 emitting rows): H_DEC holds with every row ≥ 0.001 inside
  the box. H_F holds: query deviation 0.0, anchor deviation 0.0, other rows ≤ 2e-9.
- Full run: **queued** as `05bstep-hyp-battery`. RESULT_HYP

## E2E single-step sweeps (BATTERY)

`p05b_e2e.py` teacher-forces an arbitrary previous frame (scrambled registers), runs one
instruction, and checks all 35 tokens (+HALT) against `p05b_spec.step`. The spec is
checked against `byte_memory_oracle_divmod.byte_ref_steps` by `p05b_spec.selfcheck`.

The sweep designs are:

- every adder (A_j, B_j, carry) triple per byte;
- all byte pairs for OR/XOR/AND;
- byte-position-deciding pairs for the comparisons;
- 8×8 products, single bits and scrambled 32×32 values for MUL;
- all 32 shift counts plus large counts;
- every byte value at every position for register and immediate operations;
- the BZ/BNZ zero test.

Results with a 600-case stride sample per sweep (CSR order): RESULT_E2E

These samples cover a negligible fraction of the 2^160 previous-register domain, so this
is a battery, not a proof.

## Summation order: the A5 "37/6,089" positions

`p05b_coo_locate.py` teacher-forces the 34 `validate_divmod_integrated` gate programs
under the CSR, COO and reversed-COO orders. `p05b_coo_attrib.py` then finds, for each
wrong position, the first sublayer where COO departs from CSR at that position, and
checks whether the COO residual is still inside the decode box.

- Smoke (2 programs): CSR has 0 wrong. COO has 4 wrong, all in DIV/MOD steps of
  `chained` (AX0, AX1, AX2 at step 3, DIV; AX0 at step 6, MOD).
- The first divergence at those positions is L9.mlp (IMMB lane, 0.0625) or L23.attn
  (CPAXB lanes, about 1.0).
- None of the 4 rows are inside the decode box (violation 7.75).

RESULT_COO

**Interpretation.** The decode lemma is order-independent, so it is not where the order
dependence lives. The order dependence is upstream, in the residual reaching the head.
On the evidence so far it is in the divide path (DIV/MOD steps), which is outside this
target.

## Composition (the per-step theorem) — schema, NOT proven

For each emitting row r of the frame for step k:

```
tokens(r) = ref(r)
  <=  Decode lemma D (PROVEN, any order)
   ∧  H_DEC(r): head lanes of x_r in BOX_0.25(ref(r), own(r))
        <=  OPB at r = onehot(op_k)
              <=  Fetch lemma F (PROVEN, Δ ≤ 8192)  ∧  H_F at r and at all rows
                  ∧  anchor OPB/IMM_ENT/IDXB exact (L1 heads)      [BATTERY: dev 0.0]
           ∧  register/byte copy heads L0–L6, L22–L23 deliver prev-frame bytes  [BATTERY]
           ∧  per-opcode FFN units L7–L21 compute the byte                       [GLM lemmas: none landed; BATTERY e2e]
           ∧  dispatch: units of op' ≠ op_k inert                                [BATTERY e2e]
```

Each conjunct is checked over a finite domain. The composition step itself is plain
implication, so the step would be proven if the middle conjuncts were. They are not, so
the per-step theorem stays **battery-only**. The blocking piece is the 0.5B's
saturated-gate FFN stack. Proving its units over all register values needs the per-unit
lemmas the GLM workers own. At the time of writing, none of their 0.5B branches
(`glm/proof-05b_*`) has commits beyond `minflop-canonical` and none has queue jobs, so
there is nothing to cite.

## Proposed rows

For `docs/INTERP_PROOF_COVERAGE.md`, as a new subsection:

```
### llmvm-qwen2.5-0.5b — per-step (fetch / decode / composition) — `docs/PROOF_05B_STEP_OPCODES.md`
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| vocab reduction (151,628 non-VM rows ≡ row 0) | ✅ every row (`05bstep-decode-lemma`) | ➖ | ➖ | ➖ | ❌ |
| decode lemma: box ⇒ argmax = target, full vocab, any summation order | ✅ 69,123 grammar pairs × 309 competitors (`05bstep-decode-lemma`) | ➖ | ➖ | ➖ (exact interval) | ❌ |
| fetch lemma: L2 CAM, 2^16 PCs, Δ≤8192, exact-zero leakage | ✅ conditional on H_F (`05bstep-fetch-lemma`, `-D8192`) | ➖ | ➖ | ➖ (vertex enumeration) | ❌ |
| H_DEC / H_F hold on real runs | 🟡 battery (`05bstep-hyp-battery`) | | | | |
| per-step composition (35 tokens = ref) | 🟡 battery (e2e sweeps); schema explicit, middle links unproven | | | | ❌ |
```

For the "Proofs" row of `docs/FEATURE_MATRIX.md`, 0.5B column, append:

```
; per-step outer lemmas PROVEN on the stored weights (queue): decode (full-vocab argmax under a ±0.25 emission box, any fp32 summation order) and fetch (all 2^16 PCs, reach Δ≤8192, exact-zero leakage); the step itself remains battery-only (docs/PROOF_05B_STEP_OPCODES.md)
```

## Files

- `p05b_model.py`: sparse evaluator (CSR / COO / reversed-COO orders).
- `p05b_spec.py`: reference step and frame codec.
- `p05b_harness.py`: teacher-forced checking.
- `p05b_decode_lemma.py`: decode lemma.
- `p05b_fetch_lemma.py`: fetch lemma.
- `p05b_hyp_battery.py`: hypothesis battery.
- `p05b_e2e.py`: e2e step sweeps.
- `p05b_coo_locate.py`, `p05b_coo_attrib.py`: summation-order location and attribution.
- `results/*.json`: outputs.
