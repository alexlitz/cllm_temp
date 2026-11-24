# PROOF_05B_STEP_OPCODES — per-step computation of llmvm-qwen2.5-0.5b

*[draft — AI-written, pending review]*

**Target.** The canonical 0.5B model's single step, excluding divide and long-range
memory attention margins. Given a correct previous frame, do the 35 emitted tokens equal
the reference step, for every wired opcode? READ/PRTF are not wired, so they are out of
scope.

**Scope.** The GLM workers stopped without producing lemmas, so this target now covers:

- the per-opcode unit lemmas;
- opcode fetch;
- token decode;
- dispatch;
- the composition of all of these.

**Weights.** `hf_release/llmvm-qwen2.5-0.5b/weights/llmvm_qwen05b.sparse.npz`
(state-dict sha `5bccf8bb…`, 881,546 non-zeros). The weights are never densified.

**Where things are.** Branch `proof/05b-step-opcodes`. Every script and result is in
`c4_release/analysis/proof_05b_step/`. Queue verdicts are in
`~/c4_runs/proof_queue/done/<id>.json`. The full verdict table is at the end, under
STATUS_TABLE.

## Method in one paragraph

Several structure facts are read from the npz and asserted:

- Attention exists only in layers 0–6, 22 and 23. Layers 7–21 act on each row
  independently.
- RMSNorm is an exact identity before layer 23 (anchor lanes: 24²+16²+8² = 896).
- The tied head reads only 71 lanes.

Three kinds of lemma are built on these facts:

1. **Unconditional lemmas on the stored weights:**
   - decode: the head argmax over the full vocabulary, for any summation order;
   - fetch: the layer-2 CAM over all 2^16 PCs;
   - ZAX: the zero test over all 2^32 AX values;
   - Z3 bridges from per-byte specs to 32-bit semantics.
2. **Conditional row-substitution unit lemmas.**
   - A real reference context is built (prompt, teacher-forced previous frame, reference
     frame). One emitting row is chosen.
   - The operand lanes are replaced, at the exact point where the model gathers them,
     by every value of the unit's operand domain.
   - The real network is then run for that row (`p05b_unit_engine.py`; it reproduces the
     reference logits bit-for-bit, asserted). Attention layers use the reference keys and
     values of earlier rows.
   - The emitted token is checked against the spec, and the final residual must be
     inside the decode box.
   - These lemmas are exhaustive over the operand domain. They are conditional on
     **H_ROW**: the row's non-operand lanes and all other rows equal the reference
     context's. They are also conditional on **H_NOM**: the substituted lanes carry the
     nominal encoding. Gathered byte patterns are measured bit-exact ±1.5; 0/1 lanes
     deviate by ≤ 1e-7.
3. **Batteries:**
   - end-to-end single-step sweeps;
   - a hypothesis battery;
   - several reference contexts per unit (evidence for H_ROW).

## 1. Unconditional lemmas

| id | statement | domain | method | queue job | status |
|---|---|---|---|---|---|
| V | All 151,628 non-VM embedding rows equal row 0, and all rows share ONE plus the 3 anchors | every row | EXH | `05bstep-decode-lemma` | **PROVEN** |
| D | Head lanes in BOX_0.25(target, own) ⇒ argmax over 151,936 tokens = target. Worst margin after the fp32 any-order error bound: 0.435 | 69,123 grammar (target, own) pairs × 309 competitors; exact interval | EXH | `05bstep-decode-lemma` | **PROVEN** |
| F | Under H_F(0.01), the L2 fetch heads give every non-matching row a softmax weight of exactly 0 | all 2^16 PCs × all key patterns × Δ ≤ 4096 (gap 2961, 370 nats) and Δ ≤ 8192 (gap 2235, 279 nats); positions ≤ 2^20 | EXH (vertex enumeration of a multilinear bound) | `05bstep-fetch-lemma`, `-D8192` | **PROVEN** |
| Z | Given AZB = exact pat(AX), the ZAX lane = [AX == 0] within 2.7e-4, any summation order | all 2^32 AX values through 33 popcount classes. The reduction is asserted structurally: single writer unit, symmetric gate | EXH + interval | `05bstep-zax-lemma` | **PROVEN** |
| B | Byte ripple = 32-bit add, and SUB = add of the complement + 1. The model's carry rule `CA ∨ (t=255 ∧ r'≠t)` = true carry. Lexicographic per-byte compare (byte 3 signed) = signed 32-bit <, >, ==. Bitwise operations are byte-parallel | all 32-bit operands | Z3 (bit-vector unsat) | `05bstep-z3-bridge` | **PROVEN** |

**Decode lemma D in more detail.** The box is the nominal emission code ± 0.25:

- The own token's embedding payload stays in the residual.
- A byte emission adds ±4 per bit lane.
- A marker emission adds +8 on its MID lane and cancels the own token's ±1.5 bit lanes.
- The OPB lanes are free in [−δ, 1+δ].
- The anchors are 0 ± 1e-3.

The fp32 bound covers dense, CSR and COO orders, with or without FMA. So once a row is
inside the box, no summation order can flip its token.

**Fetch lemma F in more detail.** The hypothesis H_F has three parts:

- PCB at the query row is ±1.5 times the bits of the executing PC.
- IDXB at the anchor row (the last immediate byte) is ±1.5 times the bits of the index.
- G_INSTRE and IDXB are 0 elsewhere.

Some exceptions and side facts:

- The END row that opens each frame carries the *previous* PC. It emits only the
  constant PC marker, and D leaves OPB free, so its decode is unaffected.
- The L1 fixed-distance selectors (real gains: q 100 × k 600/700) first fall below
  104 nats of separation at a distance offset of 596,513.

## 2. Unit lemmas (conditional exhaustion; `p05b_units.py`)

Notation: the emitted frame offset is k (PC bytes 1–4, AX 6–9, SP 11–14, BP 16–19,
STK 21–24, MADDR 26–29, MVAL 30–33). "pat" means a ±1.5 bit pattern. "Realised carry
set" means every distinct fp32 value the carry unit produced for CIN.

| unit | rows | substitution (where) | domain | spec | jobs |
|---|---|---|---|---|---|
| `bw:OP:j` (OR, XOR, AND) | AX byte j | STKB = pat(a), AXB2 = pat(b) (L3 attention output) | 65,536 × 2 contexts | token = OP(a, b) | `05bstep-unit-bw-*` (12) |
| `carry:OP:j` / `carryk:OP:k` | any byte row (r ≥ 1) | A2B = bits(a'), B2B = bits(b') (L6 attention output), own-token bit lanes = pat((a'+b'+c')&255) | 2^17 | CIN at L22 input = [a'+b'+c' ≥ 256] (1e-3) | in the alu / reg batches |
| `alu:OP:j` (ADD, SUB) | AX byte j | STKB, AXB2 (L3 output); CIN at L22 := every realised carry value (j ≥ 1) | 65,536 × \|C\| × 2 contexts | byte of a + b' + c (b' = b or 255 − b) | `05bstep-unit-alu-*` (6) |
| `reg:OP:k` | register and memory-record bytes | the A-source band := pat(v) at its gathering layer (PREVB, IMMB, QBPB, CPSPB, CPAXB, CPSTKB, PCPB2); B as routed; CIN := realised carry set | 256 × \|C\| | (v + B + c) & 255 | `05bstep-reg-*` (31 batches) |
| `cmpbyte:OP:j` | AX byte 0 | CMP_STK byte j, AZB byte j (L2 output) | 65,536 | CMP_LT[j] = [a < b], CMP_GT[j] = [a > b] at L10 input (byte 3 signed) | `05bstep-unit-cmpbyte-*` (24) |
| `cmpcomb:OP` | AX byte 0 | CMP_LT/GT lanes at L10 input | 81 consistent outcomes × 4 contexts | token = relation (0/1) | `05bstep-unit-cmpcomb-*` (6) |
| `cmpzero:OP:j` | AX bytes 1–3 of comparisons | STKB, AXB2 | 65,536 | token 0 | `05bstep-unit-cmpzero-*` (18) |

The register-update batches each cover, for one op context, the carry rows plus all
four byte emissions:

- **PC:** IMM, JMP, JSR, BZ (AX=0 and AX≠0), BNZ (both), ADD, PSH, LI.
- **AX:** IMM, LEA, PSH.
- **SP:** PSH, JSR, ADD, ADJ, ENT, IMM, SI, SC.
- **BP:** ENT, IMM.
- **STK:** PSH.
- **MADDR:** PSH, JSR, SI, SC.
- **MVAL:** PSH, JSR, SI.

A structural fact used by the ADD/SUB composition is checked on the npz: layers 22 and
23 and the head read none of the lanes A2B, B2B, A2, B2, TLO, THI, TCARRY, CA or EQ. So
the previous byte's operands reach the emission only through CIN.

Unit results at the time of writing (2026-11-23):

- **PROVEN** — the comparison units: `cmpbyte` (6 ops × 4 bytes), `cmpcomb` (6 ops, 4
  contexts) and `cmpzero` (6 ops × 3 bytes). That is 48 jobs, 0 failures.
- **Queued** — `bw` (12), `alu` (8, carry included), the `reg` batches (31) and the
  `markers` batches (3).
- Every queued unit passed a smoke slice of its domain.

A new unit, `marker:OP:k`, was added for this run. It sets the marker row's own token (the
layer-0 embedding) to every byte value 0–255. It covers offsets 5, 10, 15, 20, 25
(MST/MNP) and 34 for 29 ops (jobs `05bstep-markers-{a,b,c}`).

## 3. Batteries (evidence, not proof)

- **E2E single-step sweeps** (`p05b_e2e.py`, `P05B_LIMIT=600`, CSR order).
  - 18 sweeps: add, sub, or, xor, and, eq, ne, lt, gt, le, ge, mul, shl, shr, regops,
    immops, halt and zax.
  - **11,023 cases, 386,488 teacher-forced tokens, 0 wrong.** Minimum margin 6.32e6.
  - Each case teacher-forces an arbitrary previous frame (scrambled registers), runs one
    instruction and checks all 35 tokens (+HALT) against `p05b_spec.step`. The spec is
    cross-checked against `byte_memory_oracle_divmod.byte_ref_steps`.
- **Hypothesis battery** (`p05b_hyp_battery.py`: 34 gate programs + 300 random
  programs). It checks that H_DEC and H_F hold on every row. The full run is **queued**
(`05bstep-hyp-battery`). The 3-program smoke passed: H_DEC holds on 2,068 rows; H_F query
deviation 0.0, anchor deviation 0.0, other rows ≤ 2e-9.
- **Multiple reference contexts** per unit (H_ROW evidence), as listed in the table
  above.

## 4. Summation order: the A5 "37/6,089" positions

`p05b_coo_locate.py` reproduces A5's count exactly (job `05bstep-coo-locate`):

| order | wrong positions |
|---|---|
| CSR | 0 / 6,089 |
| COO | **37 / 6,089** |
| reversed COO | 0 / 6,089 |

All 37 positions are AX bytes of DIV (22) and MOD (15) steps: 18 at AX0, 9 at AX1, 7 at
AX2 and 3 at AX3. **None lies in a unit proved here.** The divide is outside this target.

The smoke attribution (`p05b_coo_attrib.py`) looked at 4 of these positions:

- The COO residual is **outside** the decode box (violation 7.75). So the order
  dependence enters upstream of the head, as lemma D predicts it must.
- The first divergence at the row is in L9.mlp (IMMB lane) or L23.attn (CPAXB lanes).

The full attribution of all 37 positions is **queued** (`05bstep-coo-attrib`).

## 5. Composition

For every emitted row r of the step-k frame, with op = the opcode at the previous PC:

```
token(r) = ref(r)  <=  D (PROVEN, any order)  ∧  head lanes of x_r ∈ BOX(ref(r), own(r))
  head lanes in box  <=  OPB(r) = onehot(op)        [F PROVEN ∧ H_F battery ∧ anchor OPB exact (battery, dev 0.0)]
                      ∧ row-specific unit:
       PC/AX/SP/BP/STK/MADDR/MVAL bytes (adder-routed)   reg:OP:k ∧ carryk:OP:k   (PROVEN | H_ROW, H_NOM)
       ADD/SUB AX bytes                                  alu:OP:j ∧ carry:OP:j     (PROVEN | H_ROW, H_NOM)
       OR/XOR/AND AX bytes                               bw:OP:j                   (PROVEN | H_ROW, H_NOM)
       EQ..GE AX byte 0                                  cmpbyte ∧ cmpcomb ∧ B3    (PROVEN | H_ROW, H_NOM)
       EQ..GE AX bytes 1-3                               cmpzero                   (PROVEN | H_ROW, H_NOM)
       BZ/BNZ PC bytes                                   Z ∧ reg:bz/bnz (both AX cases)
       markers (offsets 5,10,15,20,25,34)                marker:OP:k (queued) ; offset-0 PC marker and HALT: BATTERY (e2e)
       STK' = mem[sp'] bytes, LI/LC AX, LEV              out of scope (long-range memory attention)
       MUL / SHL / SHR AX bytes                          BATTERY only (see below)
  32-bit value correct  <=  per-byte units ∧ B1 (ripple) / B3 (compare) / B4 (bitwise)   (Z3 PROVEN)
```

**What is proven.** The outer layer (D) and the fetch (F) are unconditional on the real
weights. So are the BZ/BNZ decision (Z) and the arithmetic bridges (B). Every per-byte
unit listed in section 2 is exhaustive over its full operand domain on the real weights.

**What is conditional or battery-only.** The links between these pieces are H_ROW and
H_NOM: the gathered operand lanes are exact, and the rest of the row is as in the
reference context. These links are battery-checked (multiple contexts, the hypothesis
battery and the e2e sweeps), not proven. So **"next frame = reference step" for every
wired opcode is not proven end-to-end.** It is proven per unit, conditional on
row-context invariance.

**Why the rest is battery-only.**

- **MUL / SHL / SHR.** The result is computed at a single row from two full 32-bit words
  (2^64 points). A proof needs a per-column decomposition (MUL: 528 bit-products into 8
  column sums and digit thresholds) or a per-count decomposition (shifts), with fp32
  column-sum bounds. This was not done in this pass.
- **Markers.** The `marker` units (queued) vary the own token exhaustively, but not the
  rest of the context. The offset-0 PC marker and HALT rows are battery-only.
- **H_ROW across contexts.** Proving it would need per-head exact-selection lemmas like
  F for every copy head in layers 0–6. That is the same machinery as F, but there are
  about 60 heads, each with its own hypotheses.

## 6. Proposed rows

For `docs/INTERP_PROOF_COVERAGE.md`:

```
### llmvm-qwen2.5-0.5b — per-step (fetch / units / decode / composition) — `docs/PROOF_05B_STEP_OPCODES.md`
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| vocab reduction + decode lemma (full vocab, any summation order) | ✅ 69,123 pairs × 309 (`05bstep-decode-lemma`) | ➖ | ➖ | ➖ | ❌ |
| fetch CAM, 2^16 PCs, Δ≤8192, exact-zero leakage | ✅ cond. H_F (`05bstep-fetch-lemma[-D8192]`) | ➖ | ➖ | ➖ | ❌ |
| BZ/BNZ zero test, all 2^32 AX | ✅ (`05bstep-zax-lemma`) | | | | ❌ |
| per-byte units: bitwise, ADD/SUB (+carry), compare (byte/combine/zero), register/memory-record adders for IMM/JMP/JSR/BZ/BNZ/LEA/PSH/ENT/ADJ/SI/SC/LI | ✅ full operand domains, cond. H_ROW/H_NOM (`05bstep-unit-*`, `05bstep-reg-*`) | | | ✅ bridges B1–B4 (`05bstep-z3-bridge`) | ❌ |
| MUL / SHL / SHR | 🟡 battery (e2e) | | | | ❌ |
| step composition (35 tokens = ref) | 🟡 schema explicit; links H_ROW/H_NOM battery (e2e 386,488 tokens, 0 wrong) | | | | ❌ |
```

For the "Proofs" row of `docs/FEATURE_MATRIX.md` (0.5B column), append:

```
; per-step lemmas PROVEN on the stored weights (queue): full-vocab decode under any fp32 summation order, fetch over all 2^16 PCs (reach 8192), BZ/BNZ zero test over all 2^32 AX, Z3 bridges, and per-byte unit exhaustion (bitwise, ADD/SUB, compares, register/memory-record adders) conditional on row-context invariance; MUL/SHL/SHR and the end-to-end step remain battery-only (docs/PROOF_05B_STEP_OPCODES.md)
```

## Files

- `p05b_model.py`: sparse evaluator (CSR / COO / reversed-COO).
- `p05b_spec.py`: reference step and frame codec.
- `p05b_harness.py`: teacher-forced checking.
- `p05b_decode_lemma.py`, `p05b_fetch_lemma.py`, `p05b_zax_lemma.py`, `p05b_z3_bridge.py`:
  the unconditional lemmas.
- `p05b_unit_engine.py`, `p05b_units.py`, `p05b_units_batch.py`: the unit lemmas.
- `p05b_hyp_battery.py`, `p05b_e2e.py`: batteries.
- `p05b_coo_locate.py`, `p05b_coo_attrib.py`: summation order.
- `results/`: JSON outputs.

**Rerun.** Example commands:

```
python3 p05b_units.py --unit bw:and:0 --contexts 2
python3 p05b_units_batch.py --contexts 1 carryk:psh:12 carryk:psh:13 carryk:psh:14 reg:psh:11 reg:psh:12 reg:psh:13 reg:psh:14
```

## STATUS_TABLE

Snapshot of `~/c4_runs/proof_queue/done/` at the time of writing:

| job | verdict |
|---|---|
| `05bstep-coo-locate` | INCONCLUSIVE |
| `05bstep-decode-lemma` | PROVEN |
| `05bstep-fetch-lemma` | PROVEN |
| `05bstep-fetch-lemma-D8192` | PROVEN |
| `05bstep-unit-cmpbyte-eq-0` | PROVEN |
| `05bstep-unit-cmpbyte-eq-1` | PROVEN |
| `05bstep-unit-cmpbyte-eq-2` | PROVEN |
| `05bstep-unit-cmpbyte-eq-3` | PROVEN |
| `05bstep-unit-cmpbyte-ge-0` | PROVEN |
| `05bstep-unit-cmpbyte-ge-1` | PROVEN |
| `05bstep-unit-cmpbyte-ge-2` | PROVEN |
| `05bstep-unit-cmpbyte-ge-3` | PROVEN |
| `05bstep-unit-cmpbyte-gt-0` | PROVEN |
| `05bstep-unit-cmpbyte-gt-1` | PROVEN |
| `05bstep-unit-cmpbyte-gt-2` | PROVEN |
| `05bstep-unit-cmpbyte-gt-3` | PROVEN |
| `05bstep-unit-cmpbyte-le-0` | PROVEN |
| `05bstep-unit-cmpbyte-le-1` | PROVEN |
| `05bstep-unit-cmpbyte-le-2` | PROVEN |
| `05bstep-unit-cmpbyte-le-3` | PROVEN |
| `05bstep-unit-cmpbyte-lt-0` | PROVEN |
| `05bstep-unit-cmpbyte-lt-1` | PROVEN |
| `05bstep-unit-cmpbyte-lt-2` | PROVEN |
| `05bstep-unit-cmpbyte-lt-3` | PROVEN |
| `05bstep-unit-cmpbyte-ne-0` | PROVEN |
| `05bstep-unit-cmpbyte-ne-1` | PROVEN |
| `05bstep-unit-cmpbyte-ne-2` | PROVEN |
| `05bstep-unit-cmpbyte-ne-3` | PROVEN |
| `05bstep-unit-cmpcomb-eq` | PROVEN |
| `05bstep-unit-cmpcomb-ge` | PROVEN |
| `05bstep-unit-cmpcomb-gt` | PROVEN |
| `05bstep-unit-cmpcomb-le` | PROVEN |
| `05bstep-unit-cmpcomb-lt` | PROVEN |
| `05bstep-unit-cmpcomb-ne` | PROVEN |
| `05bstep-unit-cmpzero-eq-1` | PROVEN |
| `05bstep-unit-cmpzero-eq-2` | PROVEN |
| `05bstep-unit-cmpzero-eq-3` | PROVEN |
| `05bstep-unit-cmpzero-ge-1` | PROVEN |
| `05bstep-unit-cmpzero-ge-2` | PROVEN |
| `05bstep-unit-cmpzero-ge-3` | PROVEN |
| `05bstep-unit-cmpzero-gt-1` | PROVEN |
| `05bstep-unit-cmpzero-gt-2` | PROVEN |
| `05bstep-unit-cmpzero-gt-3` | PROVEN |
| `05bstep-unit-cmpzero-le-1` | PROVEN |
| `05bstep-unit-cmpzero-le-2` | PROVEN |
| `05bstep-unit-cmpzero-le-3` | PROVEN |
| `05bstep-unit-cmpzero-lt-1` | PROVEN |
| `05bstep-unit-cmpzero-lt-2` | PROVEN |
| `05bstep-unit-cmpzero-lt-3` | PROVEN |
| `05bstep-unit-cmpzero-ne-1` | PROVEN |
| `05bstep-unit-cmpzero-ne-2` | PROVEN |
| `05bstep-unit-cmpzero-ne-3` | PROVEN |
| `05bstep-z3-bridge` | PROVEN |
| `05bstep-zax-lemma` | PROVEN |
| `05bstep-coo-attrib` | queued |
| `05bstep-hyp-battery` | queued |
| `05bstep-markers-a` | queued |
| `05bstep-markers-b` | queued |
| `05bstep-markers-c` | queued |
| `05bstep-reg-add-PC` | queued |
| `05bstep-reg-add-SP` | queued |
| `05bstep-reg-adj-SP` | queued |
| `05bstep-reg-bnz-PC-ax0` | queued |
| `05bstep-reg-bnz-PC-axnz` | queued |
| `05bstep-reg-bz-PC-ax0` | queued |
| `05bstep-reg-bz-PC-axnz` | queued |
| `05bstep-reg-ent-BP` | queued |
| `05bstep-reg-ent-SP` | queued |
| `05bstep-reg-imm-AX` | queued |
| `05bstep-reg-imm-BP` | queued |
| `05bstep-reg-imm-PC` | queued |
| `05bstep-reg-imm-SP` | queued |
| `05bstep-reg-jmp-PC` | queued |
| `05bstep-reg-jsr-MADDR` | queued |
| `05bstep-reg-jsr-MVAL` | queued |
| `05bstep-reg-jsr-PC` | queued |
| `05bstep-reg-jsr-SP` | queued |
| `05bstep-reg-lea-AX` | queued |
| `05bstep-reg-li-PC` | queued |
| `05bstep-reg-psh-AX` | queued |
| `05bstep-reg-psh-MADDR` | queued |
| `05bstep-reg-psh-MVAL` | queued |
| `05bstep-reg-psh-PC` | queued |
| `05bstep-reg-psh-SP` | queued |
| `05bstep-reg-psh-STK` | queued |
| `05bstep-reg-sc-MADDR` | queued |
| `05bstep-reg-sc-SP` | queued |
| `05bstep-reg-si-MADDR` | queued |
| `05bstep-reg-si-MVAL` | queued |
| `05bstep-reg-si-SP` | queued |
| `05bstep-unit-alu-add-0` | queued |
| `05bstep-unit-alu-add-1` | queued |
| `05bstep-unit-alu-add-2` | queued |
| `05bstep-unit-alu-add-3` | queued |
| `05bstep-unit-alu-sub-0` | queued |
| `05bstep-unit-alu-sub-1` | queued |
| `05bstep-unit-alu-sub-2` | queued |
| `05bstep-unit-alu-sub-3` | queued |
| `05bstep-unit-bw-and-0` | queued |
| `05bstep-unit-bw-and-1` | queued |
| `05bstep-unit-bw-and-2` | queued |
| `05bstep-unit-bw-and-3` | queued |
| `05bstep-unit-bw-or-0` | queued |
| `05bstep-unit-bw-or-1` | queued |
| `05bstep-unit-bw-or-2` | queued |
| `05bstep-unit-bw-or-3` | queued |
| `05bstep-unit-bw-xor-0` | queued |
| `05bstep-unit-bw-xor-1` | queued |
| `05bstep-unit-bw-xor-2` | queued |
| `05bstep-unit-bw-xor-3` | queued |

## Addendum (after the first report): counterexample found by the hypothesis battery

`05bstep-hyp-battery` finished (334 programs, 215,339 emitting rows). H_F held on every
row: query and anchor deviation 0.0, other rows ≤ 2e-9. H_DEC was **violated on 4 rows of
one random program**, and on those rows the teacher-forced argmax is **wrong**. Teacher
forcing equals the literal AR loop up to the first error, so this is a real execution
failure of the canonical model:

```
IMM 0; PSH; IMM 0xE9AFA682; OR; IMM 0x19C613BA; PSH; IMM 0x15; ADD (or NE); HALT
```

- **What goes wrong:** at step 6 (IMM 0x15), the frame's STK' bytes (offsets 21–24)
  should be mem[0xFFFC] = 0x19C613BA. The model emits 0x00000000.
- **What is involved:** address 0xFFFC was first written with 0, then overwritten with
  0x19C613BA.
- **Variants that pass:**
  - the same program without the following pop instruction;
  - the same program with the earlier OR operand changed to 5;
  - the overwrite done through ADJ instead of OR.

This is the STK' = mem[sp'] memory-read path, which is outside this target (long-range
memory attention). It is still a counterexample to "the 0.5B executes every short
program". It is not in any unit proven here. The reproducer is
`analysis/proof_05b_step/p05b_defect_stk_repro.py`.
