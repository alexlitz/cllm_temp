# COMPOSITION_THEOREM — a whole-run statement for the fp64 frame network, and what it rests on

*[draft — AI-written, pending review]*

Branch `wave14-composition-theorem` (off `minflop-canonical` `ce8a9c65c`), 2026-12-23. CPU only.
Code: `analysis/composition/FrameCompose.lean` (Lean 4 core, no Mathlib),
`c4_min/minparam_frames/proofs/check_compose.py` (glue checks on the real weights),
`c4_min/minparam_frames/proofs/check_compose_ref.py` (a test). Queue jobs `w14comp-*`
(`~/c4_runs/proof_queue/done/`); per-job records in `analysis/composition/records/`.

Machine: **llmvm-fp64-frames**, the base build `67c15c67` (45 heads, 532 FFN units, 36 sublayers),
then the unbounded build `a0edd29c` (§5). No weight was changed.

## 0. Result

**The proofs now compose, modulo six named assumptions.** There is one Lean theorem,
`FrameCompose.whole_run` (+ `halts`): *for every program and every N inside the stated bounds, the
autoregressive token stream equals the reference VM's frame stream for N steps, and the token after
the frame of a HALT step is HALT*. Lean checks the induction over steps and over the 35 tokens of
each step, the memory argument (attention read = latest store row = the reference VM's memory) and
the operand invariant. Its hypotheses are eight statements about the network ("row-interface
facts", the fields of `Facts`), not axioms hidden in the proof.

What is **not** machine-checked: that the real network satisfies those eight facts. Each fact is a
chain of existing queue-proven lemmas (heads, embedding / role decode / emission, step core,
reciprocal) plus the glue checks added here; the chaining itself is written out in §3 and is by hand
(assumption **C1**, the largest remaining gap). Five smaller assumptions (C2–C6, §2) are about float
evaluation, the evaluator code, and transcriptions of the specification.

Reading the proof scripts (not the summaries) found interface mismatches between the existing proofs
(§4). Four were real holes in coverage and are closed here on the real weights: 35 cells of the base
build were in no proof's scope (24 key/query square cells, the memory-key flag, the memory value word,
and the 9 nibble cells that `check_recip` assumes and attributes to `check_alu`, which cuts its
slices before them); and the head lemma "every head selects exactly one row" is false, as a statement
about every row, for the seven program-entry gather heads (weight exactly ½ sixteen rows after the last
program entry), which matters for the literal dense network and is shown harmless here.

No token-level result changes: every gate in `MINPARAM_35BYTE_FRAMES.md` §4 stands as measured.

## 1. The theorem

### 1.1 In words

Fix a program `code` with 1 ≤ len(code) ≤ 65,536 instructions and 32-bit immediates. The prompt is
`codec.build_prompt(code)`: `BOS`, one 8-token entry per instruction, `SEED`, the 35-token seed frame
(L = 2 + 8·len rows, then the seed frame at rows L … L+34). The run is `run.generate`: every later
token is the network's argmax at the previous row, fed back.

Let `ref` be the reference VM (`validate_autonomous_corpus88.reference`, unsigned DIV/MOD) started at
pc = ax = 0, sp = bp = 0x10000, memory all zero, and `refFrame k` its k-th trace entry (registers,
`stk = mem[sp]`, the store row), `refFrame 0` = the seed frame.

**Domain condition `RunOK N`.** For every k < N: the reference pc before step k addresses an
instruction (pc < len(code)); its opcode is one of the 30 wired opcodes (LEA IMM JMP JSR BZ BNZ ENT
ADJ LEV LI SI PSH OR XOR AND EQ NE LT GT LE GE SHL SHR ADD SUB MUL DIV MOD HALT NOP); and step k is
not HALT unless k = N − 1.

**Theorem (base build, bounded).** If the network satisfies the row-interface facts (§2, §3), then
for every such program and every N with `RunOK N` and **35·N ≤ 2^34 − 24, i.e. N ≤ 490,853,404
steps**:

* rows L + 35·t … L + 35·t + 34 of the token stream are exactly the 35 tokens of `refFrame t`, for
  every t ≤ N (17.2·10^9 tokens at the bound; *derived from the horizon, not run*);
* if step N − 1 of the reference is HALT, the next token (row L + 35·(N+1)) is `HALT`; no earlier
  frame is followed by `HALT`.

Outside the domain (pc out of range, an unwired opcode, more steps than the bound) the theorem says
nothing; the reference VM stops with a status there and the network emits something unspecified.

The step bound is the memory heads' proven latest-write horizon divided by the frame length. It is a
sufficient condition (every read is then young enough); the precise condition is per read ("the
latest write of the address read is at most 2^34 − 24 rows back"), which is what `Facts.mem_hit`
states.

### 1.2 As stated in Lean (verbatim, `FrameCompose.lean`)

```lean
theorem whole_run (F : Facts M N) (n : Nat) (hok : RunOK M n)
    (hage : ∀ d, d ≤ 35 * n → M.ageOK d) (S : Nat → Tok) (hrun : IsRun M N S) :
    ∀ t, t ≤ n → Inv M S t

theorem halts (F : Facts M N) (n : Nat) (hok : RunOK M (n + 1))
    (hage : ∀ d, d ≤ 35 * (n + 1) → M.ageOK d) (S : Nat → Tok) (hrun : IsRun M N S)
    (hh : refHalt M n = true) :
    S (base M (n + 2)) = Tok.halt

theorem fp64_base_horizon : 35 * 490853404 ≤ 2 ^ 34 - 24 ∧ ¬ (35 * 490853405 ≤ 2 ^ 34 - 24)
```

with

```lean
def Inv (S : Nat → Tok) (t : Nat) : Prop :=          -- the context spells reference frames 0..t
  ∀ i, i ≤ t → spells M S (base M i) (refFrame M i) (lastOf i)
def IsRun (M : Machine W I) (N : Net W I) (S : Nat → Tok) : Prop :=   -- run.generate
  (∀ r, r < M.L → S r = M.PT r) ∧ spells M S (base M 0) (seedFrame M) Tok.seed ∧
  ∀ r, stepRow M 0 ≤ r → S (r + 1) = N.net S r
def RunOK (M : Machine W I) (n : Nat) : Prop :=
  ∀ k, k < n → ∃ ins, M.prog (ref M k).pc = some ins ∧ M.wired ins ∧
    (k + 1 < n → refHalt M k = false)
```

`M : Machine W I` fixes the word type, the frame codec's byte function, `core` (the ISA step =
`check_alu.spec_step`), `prog` (index → instruction), the prompt and `ageOK` (the memory-read
distances the memory heads are proven for; `d ≤ 2^34 − 24` for the base build). `N : Net W I` is the
network as the composition sees it: the emitted token `net S r` and four internal values at each
frame's step row (gathered previous frame `G`, fetch result `FI`, memory read `RD`, next-frame lanes
`OUT`). `#print axioms` on every theorem: `propext, Classical.choice, Quot.sound` only (no `sorry`).

The reference VM inside the Lean file reads its left operand from memory (`mem sp`), as the Python
reference does; the network reads it from the previous frame's STK field. `regs_inv` proves the two
agree. `mem_log` proves that the reference memory at any address is the value of the latest frame
that stored there, or 0. `Model.model_facts` proves the eight facts are jointly satisfiable (a
decoding network that replays `core` satisfies them, for every `core` and `prog`), so the theorem is
not vacuously true.

## 2. Trust base

**A. Machine-checked here**

| item | what | record |
|---|---|---|
| A1 | `FrameCompose.lean`: `whole_run`, `halts`, `mem_log`, `regs_inv`, `stk_rule`, `out_eq`, `step_frame`, horizon arithmetic, `Model.model_facts` | `w14comp-lean-framecompose-r2` (LEAN, local core toolchain 4.36.0-rc2) |
| A2 | glue checks K1–K7 on the real base build `67c15c67` (§4.1), incl. the 9 nibble cells over every b < 2^32 | `w14comp-glue-fp64b-{00..15}of16` (EXH) |
| A3 | the same K1–K7 on the unbounded build `a0edd29c` (nibble cells weight-identical to the base build's, checked) | `w14comp-glue-fp64u-r2` (EXH) |

**B. Machine-checked elsewhere (queue records; statements as the scripts prove them are in §3)**

| item | what | record |
|---|---|---|
| B1 | head constants: target vs sink on each family's distance domain, older rows by the family gap, non-match ≤ −T/2, content terms exact on 256×256 byte pairs, memory horizon 17,179,869,160 rows | `mpframes-fp64-heads` (`check_heads.py`) |
| B2 | single-entry softmax1 weight on the evaluator arithmetic for every int64 distance | `hz-int64-horizons` |
| B3 | embedding rows (E1), role decode for every dist < 2^24 (E2), emit select (E3), unembedding argmax for 35 offsets × 256 bytes × flags (E4) | `mpframes-fp64-embed-unembed-exh-r2` |
| B4 | step core: 30 opcodes equal `spec_step` for all 32-bit inputs, byte cells, float exactness on live cells, 4 negative controls | `mpframes-fp64-stepcore-z3-r3` (Z3) |
| B5 | reciprocal: Q0 ∈ ⌊a/b⌋ + {−1, 0, 1}, b = 0 → 0 | `mpframes-fp64-recip-bound` |
| B6 | unbounded build: U1–U5, heads, embed/unembed, step core, reciprocal | `fub-fp64-unbounded-check`, `fub-fp64-heads`, `fub-fp64-embed-unembed-exh`, `fub-fp64-stepcore-z3`, `fub-fp64-recip-bound` |

B1, B3, B4, B5 ran at commits `3350ef59` / `886912f5`; the build fingerprint `67c15c67` is asserted
by A2 at this branch's head, so they are about the same weights.

**C. Assumed (named; each is a gap, §4.2)**

| item | assumption |
|---|---|
| **C1 CHAIN** | The real network satisfies the eight fields of `Facts`. §3 derives each from B1–B5 and A2 by a written chain of two to five links; no tool checks the chains. |
| **C2 SOFTMAX1** | From the numeric conditions of B1 (target logit ≥ U, every other logit trails by ≥ U or is ≤ −T/2, values finite) the evaluator's softmax1 expression returns exactly the target row's value, or exactly 0 with no target. Argued in `check_heads`' docstring; B2 checks the single-entry case on the evaluator arithmetic. |
| **C3 FLOAT** | IEEE-754 binary64, round to nearest even; numpy's `exp` returns exactly 0 for arguments ≤ −747.7 (measured on this machine by the scripts), exactly 1 at 0, is monotone, and is within 2 ulp on the reciprocal cell's arguments (B5's error budget assumes it). Matrix products may sum in any order: every other float claim is integer-exact (B4's certificate), the reciprocal bound is order-free by its γ_n terms. |
| **C4 EVAL** | "The network" is `core.Runner(mode="dense")` on the compiled spec. The proof scripts evaluate cells with their own transcription of the unit formulas (relu, round, swiglu, sink, softmax1) from the same `Spec`; that the runner computes the same is by reading ~120 lines of `core.py`. The fast evaluator (what the 1,096 gate ran) equals dense bit for bit on 88/88 programs (measured); not proven. GPU, ONNX and batch evaluators are outside this theorem. |
| **C5 SPEC** | `check_alu.spec_step` (Z3) is the reference VM's instruction semantics; the Lean `ref` is the reference VM; the Lean `ftok` and E4's `expected()` are the codec. Transcriptions. Tested: `w14comp-ref-test` (40,140 steps, 30/30 opcodes, every frame field equal); the codec ones by inspection. |
| **C6 LAYOUT** | Target distances and gaps of every head family in a well-formed stream are those of B1's family table. Measured by K5 on three real streams (1,388 rows: max distances 8 / 34 / 6 / 34, gaps 1 / 35 / 8 / 35, equal to the table); for all streams it follows from the layout's period (35-row frames, 8-row entries), argued. |

Also trusted, as everywhere: Z3, numpy, mpmath and the Lean kernel.

## 3. The lemmas: what each existing proof states, and how the facts use them

"As proven" below is read from the script, not from its summary line.

### 3.1 Existing lemmas

**L-EMB** (B3, E1). For each of the 308 local token ids the embedding row's non-zeros equal: byte b →
`X = b`; register / MST / MNP / END / MIN / BOS → its `TY_*` one-hot (`MST` also `MSTF`); opcode →
`OP_o`; HALT and unused ids → zero row; `SEED` ≡ `END`. No hypothesis.

**L-ROLE** (B3, E2). For every integer dist in [0, 2^24), evaluated with `P = dist, PM = 0`, and each
of the 9 states of the `LT_*` lanes (one-hot or all zero): `D_d == [dist == d]` and
`ROLE(t, d) == [LT == t ∧ dist == d]`, bit for bit. Hypotheses: `LT_*` exactly one-hot or zero;
the detectors see `P − PM`; **only PM = 0 was evaluated** (K6 extends it: detector weights are ±1 with
integer biases, so the float value depends on P − PM only while rows < 2^52).

**L-HEAD** (B1). Per head, with constants read from the spec and U = 747.7: (1) for every distance
d ≤ dmax of the head's family, exp(−(T/2 − ρ·d)) == 0; (2) exp(−ρ·gap) == 0; (3) exp(−T/2) == 0;
content heads: each byte term 2T·q·a − T·a² − T·q² == −T(q − a)² exactly on 256×256 and ≤ −T on a
mismatch; memory: horizon ⌊(T/2 − U)/ρ⌋ = 17,179,869,160 rows with exp(−(T/2 − ρ·h)) == 0.
Hypotheses, stated in the docstring and *not checked by the script*: the family table (dmax, gap) —
marker 8/1, frame gathers and emit 34/35, program gathers 6/8, memory duplicates ≥ 35 apart; flag
lanes exactly 0 or 1; key and query lanes exact bytes with exact squares; unique fetch keys. Its
headline "selects exactly one row" is the inference C2 from (1)–(3).

**L-CORE** (B4). Per opcode, for all integer inputs: the 20 gathered bytes and 4 immediate bytes in
[0, 255]; `OPC_*` exactly the one-hot of the opcode; `VALID = 1`; the reads `RD_AX, RD_BP, RD_BP4,
RD_SP` in [0, 2^32); `Q0` as L-RECIP gives it. Conclusions: the next-frame bytes of PC, AX, SP, BP,
MA, MV are the bytes of `spec_step`; `STORE`, `HALT_NEXT`; the STK bytes are those of
(STORE ∧ MA = SP′ ? MV : RD_SP); `BP4_b` = bytes of BP + 4 and `NB_SP` = bytes of SP′ (the query
addresses); every partial sum on a live cell is exactly representable in any order, no round unit sees
a tie, every gate is a non-negative integer.

**L-RECIP** (B5). Q0 ∈ ⌊a/b⌋ + {−1, 0, 1} for all a, b < 2^32, b ≥ 1; Q0 = 0 for b = 0; any
summation order. Hypotheses: the `NIB_j` lanes are the exact nibbles of (b − 1) mod 2^32 (the
docstring says "proven by check_alu"; it is not, see §4.1); exp within 2 ulp (C3).

**L-EMIT** (B3, E3 + E4). E3: each of the 28 select units returns EB·ROLE exactly for EB ∈ 0..255,
ROLE ∈ {0, 1}. E4: for each frame offset (role lanes the exact one-hot), each (STORE, HALT) ∈ {0,1}²,
the active byte lane over all 256 values and the other byte lanes all 0 or all 255: the argmax over
the real unembedding is the frame's token at that offset, margin ≥ 1. E3 makes the other lanes'
contribution exactly 0, so E4's two settings of them suffice.

### 3.2 The eight facts

Notation: step row of frame t = the row whose input is the frame's END (SEED for the seed frame).
A context is *well-formed* (`WF`) if it is the prompt followed by complete frames with markers and
byte tokens in the codec's places (any byte values).

| fact (`Facts` field) | statement | chain |
|---|---|---|
| **gather** | at the step row of a WF context, the gathered fields (5 registers, store flag, store address and value) are those the previous 35 tokens spell | L-EMB (X = byte, TY, MSTF) → marker head (L-HEAD; distance ≤ 8, gap ≥ 1: C6) gives `PM`, `LT_*` → L-ROLE + K6 (role lanes exact on **every** row) → frame-family heads (L-HEAD; ≤ 34 / 35: C6) return X of the role's row → `W_GV`, `CAMFLAG`, `GA_sq*` exact (K3) |
| **fetch** | the fetch result is `prog(pc)`: the instruction whose index is pc, none if pc ≥ len | program gathers at entry-last rows (L-HEAD; ≤ 6 / 8) → `I0, I1, IOP_*, IM_b*` exact; `I*SQ`, `PCSQ*` exact (K3) → fetch head (L-HEAD (3) + content terms; keys unique by `build_prompt`; PC bytes 2, 3 must be 0) ; rows with flag 0 weigh 0: exact-byte keys by L-HEAD, the fractional rows by K4b |
| **mem_hit** | a read at address a returns the value of the latest frame i ≤ t that stored at a, if the step rows are ≤ 2^34 − 24 rows apart | keys = (`CAMFLAG`, `GA_b*`, `GA_sq*`), value `W_GV` at the step row of each store frame (gather + K3); queries: gathered AX / BP bytes, `BP4_b`, `NB_SP` (L-CORE byte lemmas) and their squares (K3) → memory head (L-HEAD: mismatch ≤ −T/2, older same-address rows ≥ 35 back, horizon) ; the step row's own key is in its cache (the store of the frame just ended is visible) |
| **mem_miss** | an address no frame stored at reads 0 | same; softmax1 sink (all weights exactly 0) |
| **core** | with a wired instruction fetched, the next-frame lanes are `stepFrame` = `spec_step` on the gathered registers and the three reads, plus the STK rule | L-CORE; its inputs are exactly head outputs (K2: 20 gather bytes, 34 fetch lanes, 4 memory reads, `VALID`; no free lane); `VALID = 1` at every step row after the seed frame (K7); `Q0` by L-RECIP with the nibble cells (K3) |
| **emit0_seed** | the first generated token is the PC marker | the prompt's first `SEED` row is a step row with `VALID = 0`, so `HALT_NEXT = 0` whatever instruction 0 is (K7) → HALT relay → L-EMIT |
| **emit0** | a later step row emits `HALT` if the previous step's `HALT_NEXT` was 1, else the PC marker | emit head (≤ 34 / 35) gives `HALTF` on the frame's rows → gather at the (MEM, 8) row one back → `G_HALT` / `G_PCM` → L-EMIT (E4, offset 0) |
| **emitk** | a row at offset k < 34 of the frame in progress emits token k + 1 of the frame the latest step row computed, given tokens 0..k are in place | role one-hot of the row (as in gather) → emit head returns the step row's `NB_*`, `STORE` → E3 → E4; the unembedding reads only `XO` and the 9 gain lanes (K2) |

Every chain also uses C2 (head output exact), C3 and K4c (all lanes finite on every row, so the
zero-weight terms are 0 × finite).

## 4. Gaps

### 4.1 Found and closed here (`check_compose.py`, on the real weights)

| # | mismatch between existing proofs | closed by |
|---|---|---|
| 1 | **35 cells in no proof's scope.** The union of `check_alu`'s slices (273 units), E2 (69), E3/E4 (32) and `check_recip`'s cells (123) leaves 35 of the 532 units: the 24 `square` cells that form the fetch / memory keys and queries (`I*SQ`, `PCSQ*`, `GA_sq*`, `qax/qbp/qbp4/qsp_sq*`), `CAMFLAG`, `W_GV`, and the 9 nibble-extraction cells. `check_heads` assumes exact squares; `check_alu` checks key cells only for the I/O builds (`check_key_cells`). | K2 (the partition is asserted to be exactly this) + K3: squares bit-exact on all 256 bytes (6,144 cases), `CAMFLAG` on {0,1}², `W_GV` integer weights below 2^53 |
| 2 | **Reciprocal's nibbles.** `check_recip` takes the nibble lanes as exact and cites `check_alu`; `check_alu` stops its slices at `Q0`, so nothing checked them. | K3: `NIB_j` == nibble j of (b − 1) mod 2^32 for **every** b ∈ [0, 2^32), in the evaluator's float operations (16 shards) |
| 3 | **"Exactly one row" is false off the family domain.** The seven program-entry gather heads are read on every row. 16 rows after the last program entry their weight is exactly ½, at 17–21 rows it is 2.6·10⁻⁵⁶ … 1.1·10⁻²⁷⁸ (K4a; consistent with `hz-int64-horizons`: 1 on [0, 15], 0 from 22). So on a few seed-frame rows (six per head) the lanes `I0, I1, IOP_*, IM_b*` hold fractional values. The fast evaluator never caches those rows (flag 0); the literal dense network does. `check_moe.check_finite` also takes "one row or none" as a premise: its interval bounds survive (a softmax1 mixture stays in the hull), its integrality claims for those lanes on those rows do not. | K4b: over every fractional weight, gathered byte and query byte (786,432 cases, exact rationals) the fetch logit of such a row is ≤ −2048.0 + 8·10⁻⁶ < −U, so its weight is exactly 0; K5 confirms no other head family leaves its exact range on any row |
| 4 | **`VALID = 1`.** `check_alu` fixes it; the prompt's first `SEED` row is a step row with `VALID = 0` whose outputs the seed frame's rows read (and relay to the first real step row's HALT gate). | K7: `HALT_NEXT == AND(OPC_HALT, VALID)`, `VALID` is read by no other cell |
| 5 | **All-row finiteness had no record for the base build** (needed so that 0-weight rows and zero matrix entries multiply finite numbers). | K4c: the existing interval analysis `check_moe.check_finite`, run on `67c15c67` and `a0edd29c`: every lane on every row ≤ 3.4·10^38 (its soundness is that tool's own claim; it was written for the Doom / MoE builds) |
| 6 | **Role decode was evaluated at PM = 0 only**; the absolute position was unquantified (noted in HORIZONS.md row 4). | K6: exact for rows < 2^52 (bounded build); the horizon bound keeps rows < 2^35 |
| 7 | **Operand source.** The step core takes its left operand from the previous frame's STK field; the reference takes it from memory. | Lean `regs_inv` |
| 8 | **Memory model.** Heads prove "latest matching row"; the reference has a map. | Lean `mem_log` |
| 9 | **Lane finality.** Chaining slice proofs along the sublayers needs every read lane to have no later writer. Enforced by the builder's assert; no proof re-checked it. | K1 (1,178 reads) |
| 10 | Two horizons in the records: 2^34 − 24 (`mpframes-fp64-heads`, the exp(−l) == 0 criterion) and 2^34 − 2 (`hz-int64-horizons`, the exact end). | the theorem uses the smaller |

### 4.2 Open

1. **C1 CHAIN — the facts are not derived mechanically.** The step from "these slices are each
   proven on their domains, and the plumbing fits (K1, K2, K5)" to "the row function satisfies fact
   X" is the written chain of §3.2. A wrong link there would not be caught by any tool. *Closes
   with*: a lane-level model of the row function in Lean with one imported statement per record
   (the eight facts become theorems), or a symbolic row-class evaluator in the style of
   `check_roles.py` (which exists for the Doom / fp32 builds, not for this build) that outputs the
   facts.
2. **C2 SOFTMAX1.** `check_heads` certifies constants; the inference to the evaluator's output on an
   arbitrary cache is prose. *Closes with*: a small float lemma (Lean or Z3 FP): for logits l_i with
   l_target ≥ U ≥ … the expression `e / (exp(−m) + Σ e) @ V` equals V_target; plus monotonicity of the
   platform `exp`.
3. **C3 FLOAT.** Platform assumptions, the `exp` accuracy assumed by the reciprocal bound in
   particular. *Closes with*: a verified enclosure of the platform `exp` on the reciprocal cell's arguments,
   and the same for the −747.7 underflow point on the other evaluators' platforms.
4. **C4 EVAL.** dense == the scripts' formulas by code reading; fast == dense measured on 88
   programs. The 1,096-corpus and 10.7M-token results were produced by the fast evaluator. *Closes
   with*: a row-class proof that step-scoped lanes are unread on non-step rows and that flag-0 rows
   carry weight 0 for this build (L-HEAD (3) and K4b give the second; the first is `check_roles`'
   method).
5. **C5 SPEC.** Transcriptions (Z3 `spec_step`, Lean `ref`, Lean `ftok`, E4 `expected()`); tested on
   40,140 steps, not proven equal to the Python reference or to c4.
6. **C6 LAYOUT.** Measured on three streams; the general statement is a property of the token
   grammar. *Closes with*: 100–200 lines of Lean over the frame layout (latest marker and role rows
   as functions of the offset).
7. **Consistency of the records with head.** B1–B5 were produced at earlier commits with the same
   fingerprint; the scripts at head were not re-run here except through A2's imports.
8. **Not covered at all:** the fp32 frame build, the I/O builds (input rows, byte memory, tool
   requests), signed DIV/MOD, the Doom / MoE / mixed variants, speculation and rollback, the GPU and
   ONNX evaluators, the 0.5B. The Lean file is parametric (`core`, `prog`, `ageOK`), so the same
   theorem applies to a build once its eight facts are argued; the I/O builds need a different
   memory fact (byte keys) and prompt.

## 5. The unbounded build `a0edd29c` (bounded-KV eviction)

The same Lean theorem, two instances.

* **With eviction** (`Runner(mode="fast", evict=True)`, the intended decode path). `ageOK` is
  always true: a single cached entry weighs exactly 1 at any distance and eviction (D) leaves one
  entry per address (B6: U4, U5), a zero-valued sole entry reads as a miss (Z). The positional lane is
  `row mod 2^22` and its decode is exact for every raw value (U3; K6 here). **No step bound from the
  network**: `whole_run` holds for every N with `RunOK N` (the evaluator's integers bound distances
  below 2^63: N < 2.6·10^17 steps, *derived*).
  Extra assumptions on top of C1–C6: the facts are now about the fast evaluator with eviction, so
  C4 reads "the eviction code in `core.Runner._insert` implements criteria (D) and (Z) as proven"
  (code reading; gated by 88/88 bit-identical residuals and the mis-eviction mutants,
  FRAMES_UNBOUNDED_EVICTION.md §5).
* **Literal full cache** (no eviction). The capped memory distance ties a rewritten word once both
  writes are past the cap, so `ageOK d` is `d ≤ 2^33 − 24` (cap − g, U4): **N ≤ 245,426,701 steps**
  (`fp64_unb_fullcache_horizon`). Sufficient, not necessary (a word written once reads at any age).

U2 (B6) shows the unbounded build is cell for cell the bounded one except the 27 extra dist
detectors and the cap, and A3 re-runs K1–K7 on its weights.

## 6. Verdict lines

Filled from the queue records (`analysis/composition/records/`, `~/c4_runs/proof_queue/done/w14comp-*.json`).

* `w14comp-lean-framecompose-r3` (LEAN, 5.2 s): **PROVEN**

  `PROOF_RESULT: PROVEN FrameCompose.lean compiled (Lean 4.36.0-rc2 core): whole_run, halts, mem_log, regs_inv, out_eq, step_frame, horizon arithmetic, Model.model_facts (Facts satisfiable); 8 '#print axioms' lines, no sorryAx (only propext, Classical.choice, Quot.sound)`

* `w14comp-glue-fp64b-{00..15}of16` (EXH, 56.3–61.7 s each): **16/16 PROVEN**; nibble inputs summed over the shards: 4,294,967,296 = 2^32 (True). Shard 00 (the others differ only in the shard index):

  `PROOF_RESULT: PROVEN fp64 frame build 67c15c67 composition glue: K1 every read lane final (1178 reads); K2 all 532 units partitioned (core 273, front 69, emission 32, reciprocal 123, uncovered 35 = 24 squares + CAMFLAG + W_GV + 9 nibble cells), step-core inputs are head outputs only, 45 head interfaces as listed; K3 squares exact on all 256 bytes, CAMFLAG, W_GV, nibble cells on 268435456 inputs (shard 0/16); K4 recency profiles (protocol dmax inside the exact range; program gathers fractional at 16..21 rows), fetch logit of a fractional non-entry row <= -2048.0 over 786432 cases, all lanes finite on every row (max 3.42e+38); K5 layout on 1388 rows within every family's dmax / gap; K6 dist detectors exact for rows < 4503599627370496; K7 HALT_NEXT == AND(OPC_HALT, VALID), VALID read by no other cell`

* `w14comp-glue-fp64u-r2` (EXH): **PROVEN**

  `PROOF_RESULT: PROVEN (nibble cells: identical weights to the base build 67c15c67, covered by its --nib-exh shards; here sampled) fp64 frame build a0edd29c (unbounded) composition glue: K1 every read lane final (1232 reads); K2 all 559 units partitioned (core 273, front 96, emission 32, reciprocal 123, uncovered 35 = 24 squares + CAMFLAG + W_GV + 9 nibble cells), step-core inputs are head outputs only, 45 head interfaces as listed; K3 squares exact on all 256 bytes, CAMFLAG, W_GV, nibble cells on 340000 inputs (shard 0/1); K4 recency profiles (protocol dmax inside the exact range; program gathers fractional at 16..21 rows), fetch logit of a fractional non-entry row <= -2048.0 over 786432 cases, all lanes finite on every row (max 3.42e+38); K5 layout on 1388 rows within every family's dmax / gap; K6 dist detectors exact for rows < 4194304; K7 HALT_NEXT == AND(OPC_HALT, VALID), VALID read by no other cell`

* `w14comp-ref-test` (TEST, sampled; the queue's verdict word PROVEN means PASS for a TEST job): **PASS**

  `PROOF_RESULT: PROVEN TEST (sampled): FrameCompose reference model with core = check_alu.spec_step equals validate_autonomous_corpus88.reference on 8025 programs, 40140 steps, every frame field (pc, ax, sp, bp, stk, store row, halt); opcodes exercised 30/30`

* Superseded records of this branch: `w14comp-lean-framecompose` and `-r2` (earlier versions of the Lean file, PROVEN), `w14comp-glue-fp64u` (before K7 was added, PROVEN). Four `w14comp-glue-fp64b-*of4` jobs were withdrawn before they started and replaced by the 16 shards.


## 7. Reproduce

```
bash analysis/composition/check_lean.sh
python c4_min/minparam_frames/proofs/check_compose.py --nib-exh --nib-shard i/16     # i = 0..15
python c4_min/minparam_frames/proofs/check_compose.py --unbounded --nib-by-identity
python c4_min/minparam_frames/proofs/check_compose_ref.py
```
