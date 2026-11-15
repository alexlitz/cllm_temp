# INTERP_VM1096_PROOF — W-1096: the wiring-proof layer for the FULL 1096-VM (scoping + tranche 1 + phases 1-4)

Artifacts: `analysis/interp_vm1096/` — `build_wiring_map.py` (the scoping
map generator → `results/wiring_map.json`), `proof_tranche1.py` (the
first-tranche prover → `results/tranche1.json`), `proof_phase1.py`
(phase 1 → `results/phase1.json`), `proof_phase2.py` (phase 2 →
`results/phase2.json`), `proof_phase3.py` (phase 3 → `results/phase3.json`),
`proof_phase4.py` (phase 4 → `results/phase4.json`),
`anchor_golden_hash.py` / `anchor_golden_hash_e50521f3.py` (the golden-hash
reproducers).  This doc is the wiring map, the per-op cost estimate, the
tranche-1 verdicts, the phase-1 verdicts (JMP + BNZ + the IMM disposition),
the phase-2 verdicts (the attention-mediated ops + the JMP root-cause),
the phase-3 verdicts (the ALU rule families + the MUL NaN), the phase-4
verdicts (PUTCHAR + GETCHAR + the syscall tail at the I/O boundary), the
phased plan, and the blockers — the deliverable that
outlives the session.  **Wave W-1096 is explicitly multi-session**; this is
the foundation + four tranches, honestly bounded.

**Standard of proof** — the W-A5 pattern (`docs/INTERP_DEPLOYED_PROOF.md`)
adapted to the declarative golden: component exhaustion over the op's operand
domain through the **ACTUAL lowered weights** of the real bake; the shared
cell lemmas of `docs/INTERP_PROOF.md` (L1 silu exact linearity, L2 byte-lane
dust, L4 stream purity, L7 full-domain dust) cited where the same cells
appear; **the DSL interpreter (`FaithfulInterpreter` / `IRBlockForward`) as
the step-semantics oracle** — with oracle TRUST itself being wave W-O's
separate subject, cited here, not re-proven; Z3 optional (none needed for
tranche 1).  Not a Lean formalization (same standard as every interp wave).

---

## 0. The subject, and how it was recovered (read-only)

The production golden c4-VM — the machine gated by the 1096 suite + the
golden `state_dict` hashes — was **surgically DELETED from
`minflop-canonical`** on 2026-09-10 (`docs/GOLDEN_DELETED.md`, branch
`golden-deleted`, authorized).  It is fully recoverable from git history; the
W-1096 analysis therefore runs against a **read-only `git archive`
extraction** (no worktree mutation, no build-path modification):

* **Canonical subject**: branch **`hf-release-consolidated` @ `dc59f9d6`**
  (the tip — the FINAL retired golden).  Default build
  `compile_full_vm_dynamic(disk_cache=False)` reproduces
  **`state_dict_sha256 = 1c04c3fd58f4…fd18339d01`** bit-exactly (verified
  in-process by `proof_tranche1.py` T1-a; `anchor_golden_hash.py`).
* **Lineage anchor**: commit **`16940bec`** reproduces
  **`e50521f32b0ed952…3c90e86`** bit-exactly
  (`anchor_golden_hash_e50521f3.py`) — the golden CLAUDE.md names as "the
  current default".  `174ece66` is the intermediate default golden (not
  re-derived this session; the P5 flag-retirement commits between
  `16940bec` and the tip name both).

**Shape — and a correction to the brief.**  The W-1096 brief (and
`CLAUDE.md`) describe the machine as "27 logical layers / 37 physical
blocks, d_model 872".  That is the June-era shape.  The actual retired
golden at `1c04c3fd` is:

| quantity | value |
|---|---|
| compiler layers (`layout.n_layers`, auto-computed from the op DAG) | **23** |
| physical blocks after `_expand_wrapper_blocks` | **60** (23 primary + **37** post-op wrapper blocks) |
| d_model | **1221** (base 872 + auto-widened residual bands, head-dim-aligned) |
| FFN hidden units (active, all PureFFN-family modules) | **35,275** |
| parameters | 518,463,696 |
| neural ISA | **34 opcodes** (the `OPCODE_FLAGS` lanes 262..295: LEA…EXIT, NOP, PUTCHAR, GETCHAR — `len(_OPCODES) == 34`, verified P4-b; this doc's earlier "35" was an off-by-one) plus the **12-member host-boundary syscall tail** (OPEN/READ/CLOS/PRTF/MALC/FREE/MSET/MCMP/POP/BLT/BGE/PRINTF2 — no lane; §4c P4-b/P4-f) |

Build cost on CPU: **~13–160 s wall (host-load dependent), peak RSS
2.6 GB** — comfortably inside the < 8 GB rule.  The historical ~108 GB OOM
is the analysis-time DENSIFY of attention weights; nothing in this wave
densifies (all weight access is per-unit row extraction).

## 1. The wiring map (scoping deliverable)

`build_wiring_map.py` → `results/wiring_map.json` (201 declarative ops; 23
compiler layers; 237 residual dims; per-op FFN rule inventory + attention
head inventory; per-opcode decode/consumer sets; 1096-corpus static opcode
usage).  Per-ISA-opcode digest (compiler-layer indices; "gated rules" = FFN
rules whose conditions read `OP_<name>` — the op's OWN wiring, not the
shared stages):

| op | gated rules | by layer (compiler idx: count) | attn heads | corpus progs (static count) | tier |
|---|---|---|---|---|---|
| GETCHAR | 35 | 6:32, 21:3 | 0 | 0 (0) | A* (I/O protocol) |
| PUTCHAR | 68 | 14:32, 21:3 | 0 | 0 (0) | A* (I/O protocol) |
| **PSH** | **135** | 6:32, 10:32, 20:65, 21:6 | 0 | 1064 (3270) | **A — tranche 1** |
| **NOP** | **179** | 6:32, 10:32, 14:32, 21:3 | 0 | 602 (602) | **A — tranche 1** |
| LI / LC | 221 / 221 | 10:32, 14:32, 21:157 | 0 | 602 (1956) / 0 | B (memory CAM) |
| SI / SC | 223 / 221 | 10:32, 20:32, 21:159 | 0 | 277 (729) / 0 | B (memory CAM) |
| **BZ** | **407** | 6:81, 10:32, 21:133, 22:81 | 0 | 455 (480) | **A — tranche 1** |
| EXIT | **403** | 6:96, 10:32, 14:32, 20:160, 21:3 | 3 | 1096 (1826) | **A — tranche 1** |
| BNZ | 535 | 6:130, 10:32, 21:133, 22:160 | 0 | 0 (0) | A |
| JMP | 751 | 6:224, 10:32, 14:32, 20:176, 21:207 | 0 | 152 (152) | A |
| DIV / MOD | 396 / 396 | 10:32, 14:32, 20:32, 21:300 | 0 | 78 (78) / 126 (126) | C (lookup ALU + composites) |
| JSR | 841 | 6:34, 10:32, 18:37, 20:376, 21:330 | 3 | 602 (1202) | B (frame + model-level heads) |
| LE/NE/GT/GE | 757–759 | 9:1, 10:32, 14:304, 20:32, 21:389 | 0 | 50–151 each | C (cmp family) |
| LT | 726 | 9:1, 14:304, 20:32, 21:389 | 0 | 151 (151) | C |
| EQ | 1014 | 9:1, 10:32, 14:560, 20:32, 21:389 | 0 | 50 (50) | C |
| LEV | 961 | 3:48, 9:34, 10:54, 18:1, 20:639, 21:41 | 3 | 375 (600) | B |
| ADJ | 1062 | 6:64, 9:378, 10:544, 21:76 | 0 | 375 (600) | B |
| **IMM** | **1267** | 6:96, 9:508, 10:32, 13:32, 14:32, 20:66, 21:389 | 0 | 1096 (3018) | **A — tranche 1** |
| ENT | 2144 | 6:77, 9:478, 10:544, 18:36, 19:2, 20:452, 21:443 | 3 | 602 (1027) | B |
| OR / XOR / AND | 1442 each | 10:32, 14:1118, 21:292 | 0 | 0 (0) | C |
| ADD / SUB | 1372 / 1504 | 9:376, 10:768, 14:32, 20:32, 21:164/296 | 0 | 354 (429) / 202 (252) | C |
| SHL / SHR | 2379 / 2376 | 14:34, 17:2048, 15/18:1–4, 21:293 | 0 | 0 (0) | C (shift tables) |
| MUL | 8715 | 10:32, 14:288, 15:4096, 16:4096, 18:4, 20:32, 21:167 | 0 | 329 (329) | C (schoolbook passes) |

Shared stages (serve ALL ops, proven once): **decode** `opcode_decode_ffn`
@L5 (56 OP_-writing rules — D0 below), routing `layer6_routing_ffn` @L6
(1315 rules), operand gather / memory heads @L7 (attention), the l10 tail
post-ops @L21 (18 wrapper FFNs), the BZ/BNZ PC override @L22, emission
@L20 (`layer16_lev_routing` legacy) + model-level head/embedding rules.

**Corpus evidence (static bytecode census, all 1096 programs compiled, 0
failures).**  11 of the 34 neural opcodes are NEVER emitted by the 1096
corpus's compiler path (BNZ, LC, SC, OR, XOR, AND, GE, SHL, SHR, PUTCHAR,
GETCHAR): their
behavioral evidence today is the smoke suites + the 67 edge-corpus entries,
NOT the 1096 rows.  Conversely IMM/EXIT appear in all 1096 programs, PSH in
1064, LEA/JSR/ENT/LI/NOP in 602.  (Counts include the linked stdlib.)

## 2. Tranche 1 — the proofs (`proof_tranche1.py` → `results/tranche1.json`)

Tranche ops chosen by the map's cost ranking (smallest own-wiring with real
semantics, no attention CAM, no ALU composite): **NOP, EXIT, PSH, IMM, BZ**
— plus the shared **decode lemma D0** which all 35 opcodes inherit.

**T1-a — subject anchor (PASS).**  In-process bake of the tip tree:
`state_dict_sha256 = 1c04c3fd58f4…` == golden; 60 blocks (37 wrappers);
d_model 1221; 518,463,696 params; peak RSS 2.63 GB.  Every subsequent
lemma runs on THIS bake's actual weights.

**T1-b — the FFN wiring bijection (the L4 "stream purity" analog).  26,760 /
35,275 active unit rows (75.8%) match a declared `FFNRule` lowering
BITWISE (fingerprint = the exact `lower_ffn` arithmetic: `W_up` row,
`b_up`, `W_gate` row, `b_gate`, `W_down` column, float32-grid quantized);
**0 undeclared rows** in 14 of 18 FFN-bearing layers** — for those layers
the bake's FFN wiring IS exactly the declaration set (no undeclared units,
no missing rules except documented-dead ones).  The remaining **8,515
undeclared rows sit in 5 layers and are NOT a mystery**:

| layer | undeclared rows | what they are |
|---|---|---|
| L14 | 4,616 | the 7 post-op wrapper FFNs = the composite ALU modules' inner `PureFFN`s (AddSub/Shift/carry-pass stages) — imperative modules, outside the `FFNRule` IR by design (the `CompositeFFNFragment` story) |
| L21 | 2,473 | the 18 l10 tail wrapper FFNs (byte-zeroing / carry / SE-recover post-ops) — hand-baked post-ops, rebaked as vanilla PureFFN at expansion |
| L6 | 609 | partial: routing wrapper FFNs + ops whose IR factory is flag-gated off in this build |
| L18 / L19 / L20 / L22 | 131 / 42 / 51 / 240 | memory-lookup FFN rows (L19 = 42 rows of the legacy L15 memory FFN), lev-routing tail, the BZ/BNZ PC-override block (L22: 240/241) |

Honest scope: the bijection CLOSES for the declarative layers; the
undeclared rows are the known imperative surface (composites + tail
post-ops).  Covering them needs either per-module `CompositeFFNFragment`
exhaustion (phase 3) or an IR migration of the tail post-ops (a build
change — out of scope for a read-only wave).  **This is the wave's central
declarative-coverage measurement: 75.8% of active FFN units are
declaration-exact; the rest is enumerated above.**

**T1-c — decode exhaustion D0 (PASS; all 35 opcodes).**  All **256 opcode
bytes** through the ACTUAL baked L5 decode FFN (synthetic nibble-one-hot
frame + the decode rules' gate lanes): (i) baked-layer delta == the DSL
rule semantics with max identity error **1.93e-21**; (ii) selectivity: for
every neural opcode byte the matching `OP_*` lane is the unique winner
(winner amplitude exactly 5.0 = silu(100·0.5)·0.1; every other lane ≤
1e-6; min winner margin **5.0000**); for every non-neural byte all 35
lanes stay ≤ 1e-6.  This is W-A5's W5 dispatch-exhaustion analog, and it
is inherited by EVERY op's proof downstream.

**T1-d — per-op threshold-snap exhaustion (PASS ×5).**  For every FFN rule
gated on `OP_<X>` (X ∈ {NOP 99, EXIT 323, PSH 135, IMM 1155, BZ 327}),
its baked unit row located by the T1-b fingerprint, the rule's full
{0,1} condition-product enumerated (full exhaustion up to 2^16 dims; rules
with more cond dims capped at 65,536 seeded-random assignments — counts in
the JSON; e.g. IMM: 669 rules full + 192 capped, 19.2 M assignments), and
the silu-linear snap verified in fp64 over the actual weights:
`silu(up)·gate == up·gate` for up ≥ 36 and `== 0` for up ≤ −36
(interp_proof **L1** exact-linearity cited; the |up| < 36 band is counted
as interpreter-defined, e.g. IMM 221,291 assignments).  Max snap dust
across all five ops: **9.64e-21** (NOP 2.77e-85).  With T1-b this says:
the tranche ops' gated wiring computes EXACTLY its declared DSL semantics
on the entire one-hot value domain.

**T1-e — step differential (the wiring-vs-semantics-vs-ISA triangle).**
11 edge programs (below), production teacher-forced tape (`_build_context`
+ post-step slices, exactly `interp_oracle_gate`'s construction), three-way
compare per arbitrated PC/AX byte:

* **REAL model (`ModelExactForward`, bit-exact to `model.forward`) vs DSL
  interpreter (`IRBlockForward`): 0 mismatches at EVERY tape position of
  EVERY program** (1,440 positions total).  The wired bake and the DSL
  semantics are argmax-identical end-to-end on these frames — the
  tranche's headline result.
* **REAL model vs DraftVM ISA oracle on the arbitrated PC/AX bytes:
  8/10 verdict programs 0 mismatches (PASS)** — `nop_basic`, `exit_imm`,
  `exit_after_psh`, `psh_zero`, `psh_repeat`, `bz_taken`, `bz_not_taken`,
  `bz_chain`.

### Failures, verbatim (not fixed — read-only wave)

1. **`psh_max24` — 8 PC/AX byte mismatches** (steps 0–4, AX bytes 1–3):
   after `IMM 0xFFFFFF` / `IMM 0x7FFFFF` the model emits AX =
   `0x000FFFFF` / zero-extended forms where the ISA oracle sign-extends
   the 24-bit immediate (AX = 0xFFFFFFFF / 0xFF7FFFFF).  Sample (step 1):
   `{'slice_offset': 7, 'real': 15, 'oracle': 255}`, `{'slice_offset': 9,
   'real': 0, 'oracle': 255}`.  **The model zero-extends; the ISA
   sign-extends.**  The 1096 corpus's compiler never emits an IMM ≥
   0x800000 (its constants are small; negative offsets go through LEA,
   which passes), so the suite is blind to this edge.  Interpreter ==
   model on every one of these bytes (the wiring is faithful; the SEMANTICS
   diverge from the oracle on this operand class).
2. **`imm_edges` — 3 mismatches**: the same sign-extension class (steps 1,
   2: `IMM 0xFFFFFF`, `IMM 0x800000` AX byte3 model 0 vs oracle 255), plus
   one post-EXIT AX byte2 relay miss (step 5, after `IMM 0x010101` then
   EXIT: `{'slice_offset': 8, 'real': 0, 'oracle': 1}` — AX byte2 read
   after the EXIT step, not reproduced by the model).
3. **`bz_byteaddr_ambiguous_INFO` — 1 mismatch (informational, excluded
   from verdicts)**: branch immediate encoded as a BYTE ADDRESS
   (`imm = 8·idx + 2`, the `idx_to_pc` form).  DraftVM's
   `_resolve_static_target_idx` resolves it pc-form (→ idx); the model
   resolves it index-form (→ `idx_to_pc(imm)`, emitting PC byte0 = 210 for
   target instr 3).  The C compiler emits INSTRUCTION-INDEX targets only
   (verified: `BEQ imm=13` for a branch to instr 13), so the ambiguous
   encoding is out-of-corpus; recorded because it is a genuine
   model-vs-oracle divergence on a form hand-written tests may use.
4. **T1-b's 8,515 undeclared rows** (§ T1-b table) — the imperative
   composite/tail surface, enumerated per layer, not yet under
   declaration-exhaustion.
5. **T1-d caps**: 481 of 2,039 gated rules across the five ops exceeded the
   2^16 full-product budget and were verified on 65,536 seeded assignments
   + all boundary patterns instead (per-rule flags in the JSON).

## 3. Tranche-1 verdicts

| op | decode (D0) | wiring bijection (its layers) | snap exhaustion (T1-d) | step differential (T1-e) | verdict |
|---|---|---|---|---|---|
| NOP | PASS | PASS (L6/L10/L14/L21 clean-adjacent; L21 tail rows are post-op surface) | PASS (99 rules, 4.2M assignments, dust 2.8e-85) | PASS (nop_basic) | **wiring proven; semantics = shared PC path** |
| EXIT | PASS | PASS | PASS (323 rules, 6.6M, dust 9.6e-21) | PASS (exit_imm, exit_after_psh) | **proven on its batteries** |
| PSH | PASS | PASS | PASS (135 rules, 2.7M, dust 9.6e-21) | PASS (psh_zero, psh_repeat); FAIL class on ≥24-bit-sign immediates (the IMM operand, not PSH's own wiring — psh_max24) | **proven for in-range operands; inherits the IMM edge failure** |
| IMM | PASS | PASS | PASS (1,155 rules, 19.2M, dust 9.6e-21) | PASS in-range; **FAIL imm ≥ 0x800000** (sign-extension, verbatim §2.1–2.2) | **wiring proven; semantic edge FOUND (out-of-corpus operand class)** |
| BZ | PASS | PASS | PASS (327 rules, 6.3M, dust 9.6e-21) | PASS (bz_taken, bz_not_taken, bz_chain) | **proven on its batteries** (canonical idx targets) |

What "proven" means here (and what it does NOT): every gated rule of the op
fires exactly its declared DSL semantics over the full one-hot condition
domain (T1-b + T1-d), the decode lane is exact for all 256 bytes (T1-c),
and on real frames the wired model is argmax-identical to the DSL
interpreter at every position and to the ISA oracle on all arbitrated
PC/AX bytes of the battery programs (T1-e).  It does NOT include: the
attention-side machinery (operand gather / memory CAM), the shared emission
path beyond what the frames exercise, the step induction, or operand
classes the batteries did not reach (the IMM sign edge above).

## 4. Phase 1 (W-1096-P1) — JMP + BNZ + the IMM disposition (`proof_phase1.py` → `results/phase1.json`)

Phase 1 completed the pure-wiring tier (its plan §5 below): JMP and BNZ
through the T1 pattern, plus the IMM sign-edge disposition.  It also CLOSED
a tranche-1 machinery gap (the `branch_override_patch` overlay) and found
two new honest semantics findings (the JMP immediate-convention fork and the
IMM-B re-emission class).  Everything runs against a **fresh `git archive`
re-extraction** of the golden tree; the branch tip had NOT moved.

**P1-a — subject anchor re-pinned (PASS).**  `hf-release-consolidated` still
resolves to `dc59f9d6…` (asserted in-process); the fresh extraction's default
build reproduces `state_dict_sha256 = 1c04c3fd…` bit-exactly (60 blocks,
d_model 1221, 518,463,696 params; the tranche-1 numbers stand).

**P1-b — the `branch_override_patch` overlay (NEW machinery; corrects T1-b's
L22 row).**  T1-b counted L22 as "240/241 undeclared" and T1-d silently
skipped those rules as "no-bake-row".  Root cause (found this phase): the
model op **`branch_override_patch`** (`ops/model_ops.py`, phase 1100,
`declarative_authority="structural_model"`, **empty `compiler_ir` by
design**) introspects every baked FFN unit with (W_up[u, MARK_PC] > 50) ∧
(W_down into OUTPUT_LO/HI) ∧ (a first matching trigger in {OP_JMP, OP_LEV,
OP_BZ, OP_BNZ, CMP+0} with weight > 5) and **sets
`W_up[u, other-opcode] = min(cur, −S)`** on that trigger's 31-opcode blocker
list — a whole-model defensive opcode-exclusivity surgery over the declared
rows.  P1 mirrors this transformation in the analysis-side fingerprint
(`overlay_fingerprint`), verified by closure: **BNZ's L22 block matches
160/160 rules fingerprint-exactly through the overlay** (the whole
post_l9 BZ/BNZ block is patched), and **JMP's L6 band closes 128/224 via
the overlay** (the direct_copy all-step override; the other 96 L6 rules
match raw).  Two lemmas:

* **P1-b wiring bijection** — per op, every declared `OP_X`-gated rule in
  THIS bake is either fingerprint-exact at its own layer (raw or via the
  overlay) or provably absent from every layer's bake (inert: the l10-tail
  wrapper families whose weights the post-op classes bake, not the FFNRule
  path — the T1-b documented imperative surface; per-op attribution in the
  JSON).  **No rule matches a baked row at the wrong layer (0
  found-elsewhere; PASS ×2).**

  | op | declared gated (this bake) | matched raw | matched overlay | inert (wrapper surface) | verdict |
  |---|---|---|---|---|---|
  | JMP | 671 | 400 | 128 | 143 (all L21 tail) | PASS |
  | BNZ | 455 | 227 | **160 (the whole L22 block)** | 68 (L21 tail) | PASS |

  (The wiring map's 751/535 are the `declarations_only` view; the deltas are
  the flag-gated families not lowered into this bake.)
* **P1-b overlay-veto lemma** — for every overlay-patched rule, every one of
  its 31 blocker columns vetoes the unit below threshold in pure weight
  arithmetic at unit activation (JMP: 3,968 checks, min margin 3.5; BNZ:
  4,960 checks, min margin 1.3; the measured lane amplitude is 5.0, so the
  real margin is ~5× larger).  PASS ×2.

**P1-c — snap exhaustion (PASS ×2).**  T1-d with overlay-aware row location
(now the L22 rules are actually exhausted — T1-d skipped them): JMP 671
gated rules, 10.79 M assignments, snap dust 9.64e-21; BNZ 455 rules
(160 located via the overlay), 8.40 M assignments, dust 9.64e-21.  D0 decode
re-run on this bake as a consistency gate: PASS, same numbers as T1-c.

**P1-d — the step differential (the JMP finding).**  16 hand-written
programs (taken/not-taken × distances × back-edges × stationary self-loop ×
mixed control × both immediate forms) + one real corpus program
(`loop_sum_0`, 39 instrs, compiler-emitted JMPs).  REAL vs DSL interpreter: **0 mismatches
at every tape position of every program** — the wiring is declared-faithful
everywhere, including every divergent byte below.  REAL vs DraftVM oracle:

* **BNZ: 5/5 battery PASS** (taken, not-taken, chain, far, back-edge-taken-
  once; canonical instruction-index targets).
* **JMP: FAIL at every taken-JMP step when the immediate is INDEX-form**
  (the compiler's canonical form — `compiler.py::current_addr` documents
  "compiler output should use the neural-native form" = instruction
  indexes): the model emits the immediate VERBATIM as PC byte 0 (e.g.
  `JMP 3` → PC=3) where the oracle emits the encoded PC `idx_to_pc(3)=26`.
  The declared cause is visible in the wiring: the L6 all-step JMP override
  is a **`direct_copy` of the FETCH bytes** ("the immediate is staged as an
  already-encoded PC byte"), i.e. the implemented convention is the
  BYTE-FORM immediate — while BZ/BNZ's post-L9 override implements
  `imm_to_byte_addr` (index-form).  With byte-form immediates
  (`imm = 8·idx+2`) the PC emission matches (`jmp_byteform_far_last`
  PASS; `jmp_byteform_forward` clean at PC, 1 AX-byte glitch).
* Residual non-JMP classes in the same battery (both forms): a late-tape
  stationary-loop AX-band corruption (steps ≥ 18 of `jmp_*_selfloop`:
  AX bytes 1–3 emit 0x0A where the oracle emits 0), and the corpus loop's
  pre-existing AX/LEA emission classes (below).
* `corpus_jmp_loop` (loop_sum_0): 8+ arbitrated mismatches — the JMP
  index-form class at the back-edge PC byte plus the AX high-byte / LEA
  negative-offset relay classes.

**P1-e — random-program arbitration.**  24 seeded random programs over
{IMM≤255, NOP, PSH, JMP, BZ, BNZ, EXIT} with random in-range index targets:
interpreter == model at every position (0 mismatches); oracle arbitration
6/24 clean.  Failure attribution (DraftVM replay labels each recorded
mismatching byte with its executing op + taken-ness): the taxonomy is
**56/126 samples the JMP-taken class** (PC byte0 = raw index: 30; AX byte0
at the same steps: 26) and the remainder a **late-tape AX-band class**
(AX bytes 1–3 emitting stale nonzero values, appearing only at step ≥ 13
of looping programs — the same class as the bounded self-loop batteries'
step-≥18 corruption).  **BNZ-taken steps contribute at most one attributed
sample byte** (1/126); BNZ itself is clean.

**P1-g — production full_trace verdicts (the criterion that gates the
machine).**  `FaithfulAutoregressiveRunner` (model-authority AR decode —
run_vm: "the model emission overrides any mismatching draft"), short
batteries for both tranches:

| program | verdict |
|---|---|
| nop_basic / exit_imm / psh_zero / psh_repeat | **pass** (tranche-1 ops hold in production) |
| bz_taken / bz_not_taken | **pass** |
| **bnz_taken / bnz_not_taken / bnz_backedge** | **pass** |
| jmp_forward_idxform / jmp_forward_byteform / jmp_backedge_idxform | **fail — divergence at the first taken-JMP step (1/1/3)** |
| corpus_jmp_loop (loop_sum_0) | **fail (divergence_step 11)** |

BNZ works end-to-end in the machine.  **Every program with a taken JMP
fails the production criterion — including the corpus loop and the
byte-form immediate whose arbitrated PC emission is clean** — i.e. the
taken-JMP step also diverges in emission lanes the PC/AX arbitration does
not see.  Root-causing that desync (and whether the compiler's index-form
JMP convention can be reconciled with the model's byte-form copy) is phase
2+ work; W-1096-P1 records it with witnesses, it does not fix.

**P1-f — the IMM sign-edge disposition.**

*Authority.*  The ISA family sign-extends: the T1-e oracle (DraftVM fetch,
`speculative.py` "Sign extend 24-bit immediate"), the authoritative 32-bit
oracles and gcc ground truth (W-O's matrix — IMM/LEA full-width signed),
and c4.c's full-width `a = *pc++`.  The authoritative semantics for the
packed 24-bit field ≥ 0x800000 is therefore SIGN-extension; the model
zero-extends.

*Reachability.*  Corpus scan (all 1096 programs compiled, 19,838 instrs):
**zero** immediates ≥ 0x800000; the compiler's negative constants are
emitted as raw negative ints, whose 4-byte token encoding
(`run_vm._build_context`) is 32-bit two's complement.  The 24-bit-masked
packing that triggers the fork is reachable only by hand-written bytecode.

*Disposition — DOCUMENT, DO NOT FIX (two classes).*

* **IMM-A (the tranche-1 sign edge): a documented latent model/ISA fork**
  (the W-A6 G-class pattern).  Witnesses `immA_fork_24bit_0xffffff` /
  `_0x800000`: model AX = 0x00·imm24 vs oracle 0xFF·imm24.  A fix
  (sign-extend the immediate materialization on the FETCH byte-2 high
  nibble) is compute-path-only but NOT off the golden path — the IMM
  lowering is in the 1096 weights, so fixing would re-pin the golden hash;
  forbidden in a read-only wave.
* **IMM-B (NEW this phase): the AX register re-emission truncates byte 1's
  high nibble (and higher bytes) for immediates ≥ 0x1000** — nibble-shaped:
  0x27→0x07, 0xFF→0x0F, 0x12→0x02; 0x0100/0x0FFF clean.  Corpus-REACHABLE
  (max corpus IMM 9999 = 0x270F; 11 corpus instrs ≥ 0x1000, all
  IMM — `edge_9999` + the `edge_literal_*` family), and
  **wiring-faithful**: the DSL interpreter
  agrees with the model on every divergent byte (it is the declared
  semantics of the AX emission bands — the known H-band/byte-1 surface),
  so the 1096 suite judges it under its own criterion, not the oracle's
  re-emission.  Witness `immB_corpus_max_9999`.
  **[Closed by the FX-8 amendment §6: full 11-instruction
  characterization, verdict-impact determination (UNAFFECTED — early-exit
  reads the producing step), and the weight-rebake fix SPEC.]**

### Phase-1 failures, verbatim (not fixed — read-only wave)

1. **JMP index-form PC emission** — every taken JMP with a compiler-form
   (instruction-index) immediate emits the raw index as PC byte 0 (witness
   `jmp_forward`: `{'slice_offset': 1, 'real': 3, 'oracle': 26}`); the
   model's implemented convention is the byte-form immediate (direct_copy),
   the compiler's is index-form.
2. **JMP production desync** — all three JMP production batteries +
   `corpus_jmp_loop` FAIL full_trace at the first taken-JMP step even when
   the arbitrated PC byte is correct (byte-form) — additional divergent
   emission lanes at taken-JMP steps.  **ROOT-CAUSED in phase 2 (§4b
   P2-h): the AX byte-0 lane — the L20 `jmp_ax_preserve` family relays a
   ~zero staged AX while its cancel arms suppress the residual nibbles,
   so the initial-PC constant (PC_OFFSET = 2) wins the decode.**
3. **IMM-B** AX byte-1 high-nibble truncation on register re-emission
   (immediates ≥ 0x1000), corpus-reachable, wiring-faithful (see above).
4. **Late-tape stationary-loop corruption** — `jmp_*_selfloop`: from step
   ~18 the AX bytes 1–3 emit 0x0A against the oracle's 0 on a tape whose
   state never changes (a long-horizon KV effect; both immediate forms).
5. **The 143/68 inert JMP/BNZ-gated rules** (L21 tail wrappers) remain
   outside declaration-exhaustion (the T1-b imperative surface; phase 3).
6. T1-d's "no-bake-row" attribution for the L22 rules is CORRECTED by the
   overlay: they were lowered and patched, not inert (see P1-b).

## 4b. Phase 2 (W-1096-P2) — the attention-mediated ops + the JMP root-cause
(`proof_phase2.py` → `results/phase2.json`)

Phase 2 is the plan's Tier B: **LI, LC, SI, SC** (memory: CAM select +
address formation), **LEA, ADJ** (byte arithmetic through the bands),
**JSR, ENT, LEV** (stack frames) — through the T1 pattern plus the NEW
attention-head machinery the plan called for, and the phase-1 JMP
production-desync root-cause.  Everything runs against a fresh
`git archive` extraction (`/tmp/vm1096_golden_p2`); the branch tip had
NOT moved.

**P2-a — subject anchor re-pinned (PASS).**  `hf-release-consolidated` =
`dc59f9d6…` (asserted); the fresh extraction's default build reproduces
`state_dict_sha256 = 1c04c3fd…` bit-exactly (60 blocks, d_model 1221,
518,463,696 params).  One environment fact this phase pinned explicitly:
the tip's bare-env default IS the 30-token frame (`Token.STEP_TOKENS
== 30`; `C4_NO_STACK0_EMIT` and `C4_OPERAND_FROM_MEMSP` default `"1"` at
the tip — the campaign config became the default build), so all phase-2
tapes/arbitration use the 30-token slice layout (PC 0-4, AX 5-9, SP
10-14, BP 15-19, MEM 20-28, STEP_END 29).

**P2-b — the ATTENTION-HEAD WRITE BIJECTION (NEW machinery; PASS).**
The attention-side analog of T1-b.  For every (layer, head) key the
phase-2 ops touch — 26 keys: the L7 memory/operand heads 0-7, the L15
memory-lookup heads 0-3/8-15, the L5/L6 function-call heads, the L9 LEV
relays — every one of the bake's **6,131 nonzero attention cells matches
BITWISE a declared `DeclarativeAttentionHeadSpec` cell** (the exact
`Primitives.generate_attention_head` arithmetic: q/k/v at
`head_idx·HD + slot`, `W_o[out_dim, head_idx·HD + slot]`, HD =
`W_q.rows // num_heads` of the real bake; float32-grid equality;
**bake closure 100.0%**, 0 undeclared cells, 0 weight mismatches).  The
lowering ≡ declared-semantics half is W-IR's proven cell algebra
(`docs/INTERP_IR_PROOF.md` — cited, not re-proven); P2-b proves the BAKE
side.  16 declared cells are ABSENT from the bake — the documented
suppress-fragment wipes (L19/h0 overlay slot-58/62 rows; the L19/h9
pop_d8 wipe+rewrite) — i.e. the declarations are a documented slight
superset of the bake, never a deficit.  Three machinery findings were
needed to close it:

* **Model-op head resolution** — `function_call_weights` (L5 heads 5/6 =
  the ENT BP/SP→TEMP relays, L6 head 7 = the JSR PC relay) bakes three
  blocks from one informational IR; resolved to unique layers by exact
  cell containment.
* **Empty-IR bakes with real specs (a documentation gap, recorded)** —
  `layer8_mem_to_alu` (L8 heads 5/7: the **live mem[SP]→ALU /
  STACK0_BYTE_VAL_1 CAM** — the SI/SC operand read in this default
  build) and `lookahead_opcode_fetch` (L5 head 6) carry
  `compiler_ir=CompilerIR()` while their bake_fns lower real generated
  specs; the bijection declares them by invoking the same builders under
  the same env flags (mirroring the bake).
* **The L15 LEV heads 4-11 are DORMANT in the golden bake** — the bake
  keys fragment selection on `attn.alibi_base_heads` (= 10 < 12), so the
  declared saved-BP/RA head specs never lower (baked: a 6-cell Q stub
  each, zero K/V/O).  The audit path (`num_heads=None`) emits them, which
  is why the wiring map's declared inventory over-states the bake.  LEV's
  live frame machinery is **head 14** (`lev_pc_restore`, 421 Q cells) +
  **head 15** (`savedra`, the 30-token RA delivery) + the L9/L10 relays.

**P2-c — CAM SELECT EXHAUSTION (NEW machinery; the W-C/W-B latest-wins
lemmas instantiated on this bake).**  `docs/INTERP_RUNTIME_PROOF.md` §B +
`docs/INTERP_OPT_PROOF.md` MO-1..MO-4 proved latest-wins ordinal CAM
selection ∀ for the c4_min Qwen machine (Z3 UNSAT lemmas + 6.8M-sequence
exhaustion + a score model grounded in that bake's constants); P2-c
instantiates the SAME select semantics on THIS bake's own constants: for
every LI/LC load of the memory battery, through the REAL per-head
attention (exact score model: the baked W_q/W_k rows, `scale`, the baked
per-head ALiBi slope — 0.05 on the load heads, "keeps the most-recent
write dominant" — causal mask, softmax1 anchor; heads are independent so
the per-head computation is exact), on the real tape residual entering
the L15 block:

* the load head's firing row (empirically discovered as the max-|write|
  row of the step slice) is the AX emission row of its byte (offset 5+h);
* the select lands at **probability 1.0 with margin 1.0** on the MEM
  value row of the **LATEST store** to the queried address — latest-wins
  holds on hits, overwrites (`si_li_overwrite_latest_wins`), two-address
  interleaves, and cross-step persistence;
* the relayed OUTPUT nibble write matches the expected value byte;
* ZFOD misses resolve to the anchor or a zero-value row (value decodes
  0);
* heads whose value byte is zero stay silent (write ≈ 0) — the byte is
  delivered by the emission default, so their select is not asserted.

10/11 active-head checks PASS.  The 1 FAIL is the **phantom-value match**
(witness `li_chain_pointer` step 6): a store whose VALUE (0x180) decodes
into the ADDR_KEY band (the L14 `addr_key_neural_decode`) phantom-matches
the next query address 0x180 → the head selects the wrong row and the
model emits 0x80 where the ISA reads ZFOD 0 — a genuine LI semantics
class, predicted by the select lemma and confirmed by the differential.

**LEV frames (P2-c/lev):** head 15 (savedra) selects the AX-MARKER row of
the latest prior JSR — 5/5 on every JSR-returning frame (asserted PASS;
key OP_JSR+MARK_AX; the LOOKAHEAD_PC band there carries the return
address).  Head 14's select is recorded.  The two no-JSR degenerate frames
(`lev_top_frame`, `ent_lev_no_jsr`) have no RA row and fail the anchor
expectation — recorded.  **SI/SC store heads 12/13 are ~dormant in this
build** (max write 0.068): the store address reaches the MEM emission
through the L14 `mem_generation` + tail rules, not these heads — recorded
(the wiring map's head inventory over-states them too).

**P2-d — per-op wiring bijection + snap exhaustion (PASS ×9).**  The
T1-b/T1-d/P1-b/P1-c pattern (overlay-aware) over all nine ops' FFN-gated
rules: **0 found-elsewhere** everywhere; per-op (matched raw / inert =
the L21 tail wrapper surface): LI 64/157, LC 64/157, SI 64/159, SC 64/157,
LEA 97/294, ADJ 98/76, JSR 473/332, ENT 657/383, LEV 726+49(overlay)/42.
Snap exhaustion: **110.8M assignments** across the nine ops (JSR 27.7M,
ENT 26.7M, LEV 31.1M; LI/LC/SI/SC 4.2M each), max snap dust **1.19e-15**
— every located gated rule computes its declared boolean semantics over
its full/capped condition domain.  D0 re-anchored on this bake: PASS.

**P2-e — the step differential (the wiring-vs-semantics triangle).**  22
edge programs (load/store hit+miss+overwrite+two-address+cross-step,
frame enter/leave nesting ×4, LEA/ADJ arithmetic edges, pointer chains)
+ 24 seeded random programs.  **REAL vs DSL interpreter: 0 mismatches on
21/22 batteries** — the wiring ≡ declaration invariant extends over the
whole phase-2 surface.  The one exception is itself a finding:
**`ent_lev_no_jsr` — 47 positions where the DSL interpreter itself
diverges from the model** (a FaithfulInterpreter gap on the no-JSR LEV
frame; recorded verbatim, W-O scope).  REAL vs DraftVM oracle: **ADJ
passes 2/2 (`adj_pos`, `adj_neg_raw`)**; every other battery fails with a
classified taxonomy (verbatim samples in the JSON):

1. **The tail AX-byte-1 residue class** (slice offset 7; the model emits
   1/2/0x0A where the oracle holds 0 on post-load NOP/EXIT tails) — the
   P1 late-tape AX-band class, inherited by the batteries' tails, not the
   memory ops' own wiring.
2. **The LI/SC byte-0 high-nibble truncation on the load path** — SC
   stores 0xFF; the LI reload emits 0x0F (witness `sc_li_byte_mask`
   `{'slice_offset': 6, 'real': 15, 'oracle': 255}`; the same class the
   P2-c nibble check flagged).
3. **The phantom-value CAM match** (`li_chain_pointer`: AX byte0 128 vs
   0 — predicted by P2-c).
4. **The JSR/LEV return-address fork** — after an idx-form JSR the
   restored PC = (the JSR step's emitted PC)+8 = **target+8** (byte
   evidence `jsr_ent_lev_simple`: `{'slice_offset': 1, 'real': 26,
   'oracle': 10}`), not the ISA's jsr_idx+1.  The corpus compiler emits
   index-form JSR targets, so this class is corpus-reachable (the
   `func_*` cluster's documented desyncs).
5. **The initial-frame convention** — programs whose FIRST instruction is
   LEA/LEV/ENT emit the baked initial PC (idx_to_pc(3) = 26 — the corpus
   `JSR main` layout) at step 0 (`lea_zero`, `lea_pos`, `lev_top_frame`,
   `ent_lev_no_jsr`); out-of-corpus frame shape, recorded.
6. **The LEA negative-offset byte classes** (`lea_neg_raw`: AX byte1 240
   vs 255 — the sign-relay band class).

**P2-f — random-program arbitration.**  24 seeded programs over the
cumulative opcode set: 2/24 oracle-clean; interpreter == model on
23/24 (the exception `rand_17`: ONE position, interp 8 vs real 0 — an
argmax tie-flip class, recorded verbatim; plus the `ent_lev_no_jsr`
battery case above).

**P2-g — production full_trace verdicts.**  `adj_pos` / `adj_neg_raw`
**PASS** — ADJ works end-to-end in the machine.  All other batteries FAIL
at divergence steps matching the P2-e taxonomy (per-program rows in the
JSON).

**P2-h — the JMP production-desync ROOT CAUSE (phase 1's open item,
closed).**  Instrumented production decode (the real `_run_fail_fast`
loop with `_ff_check_new_steps` wrapped — verdict logic untouched) dumps
the first diverging step slice verbatim:

| battery | status | got pc/ax | oracle pc/ax | first SAFE-offset diff |
|---|---|---|---|---|
| jmp_forward_idxform | fail @1 | 3 / 1 | 26 / 1 | PC[0]: emitted 3 (the index-form fork; AX clean) |
| jmp_forward_byteform | fail @1 | 26 / 2 | 26 / 1 | **AX[0]: emitted 2, oracle 1 — the PC lane is CLEAN** |
| bnz_taken control | **pass** | — | — | — |

full_trace decodes (pc, ax) from ALL FOUR bytes of each register, so the
byte-form battery fails on the AX byte-0 lane alone.  Firing attribution
on the real block-input residual at the diverging AX-marker row (every
branch-gated OUTPUT-writing rule located by fingerprint and evaluated on
the actual row): the ONLY active rules are the L20
**`l16_jmp_ax_preserve_{lo,hi}_{k}` family** (`layer16_lev_routing` — the
emission layer; OP_JMP-gated, gate = the staged `OUTPUT_LO` nibble k,
measured `up` ≈ 58.4 ≫ threshold, **gate value 0.0-0.012**); the BNZ
control row has ZERO active branch-gated OUTPUT rules and passes.  Root
cause: **at a taken-JMP step the previous-AX nibbles are never staged
into `OUTPUT` at the AX marker row** (the L6 all-step JMP override
diverts the band machinery to the FETCH/PC path), so the preserve
correctors FIRE but relay ≈nothing while their symmetric ±cancel arms
suppress the residual OUTPUT nibbles — and the LM head decodes the
PC-lane constant **2** (= `PC_OFFSET` = `idx_to_pc(0)`, the initial-PC
`REG_PC` embedding bake / instruction-0 PC that survives in the residual)
as AX byte 0.  Emitted byte 2 == PC_OFFSET is the fingerprint.  The wiring
itself is proven (interpreter == model on these frames): the divergence
is declared-semantics vs ISA on the AX re-emission at taken-JMP steps —
the L6 override ∥ the L20 preserve family ∥ the initial-PC bake interact;
NOT an L25 defect.  A fix must stage the held AX (or gate the preserve
family on a live staged nibble); that is fix-fleet scope, W-1096 records
it with the dump + the attribution.

### Phase-2 failures, verbatim (not fixed — read-only wave)

1. The six P2-e differential classes above (tail AX residue; LI/SC
   byte-0 nibble truncation; phantom-value match; JSR/LEV RA fork =
   target+8; initial-frame PC bake; LEA negative-offset bytes).
2. `ent_lev_no_jsr` — 47 positions where the DSL interpreter ≠ the model
   (the largest interpreter-fidelity gap found in three tranches; the
   no-JSR LEV degenerate frame), plus the single-position `rand_17`
   argmax tie-flip (interp 8 vs real 0).
3. The phantom-value CAM match (L14 ADDR_KEY VALUE-decode creates keys
   from stored VALUES; any store whose value equals a later query
   address phantom-matches).
4. The dormant-declaration surface: L15 heads 4-11 + heads 12/13
   declared-but-not-live; `layer8_mem_to_alu` / `lookahead_opcode_fetch`
   bake real specs through empty `compiler_ir`s (an IR-coverage gap, not
   a wiring defect — the bijection closes through the builders).
5. P2-c caps: heads 1-3 asserted only when their value byte is nonzero
   (zero-byte heads are silent by construction — their select is not
   observable through the write).

## 4c. Phase 3 (W-1096-P3) — the ALU rule families: cmp / ADD-SUB / bitwise / shifts / MUL / DIV-MOD
(`proof_phase3.py` → `results/phase3.json`)

Phase 3 is the plan's Tier C: the sixteen ALU opcodes (EQ/NE/LT/GT/LE/GE,
ADD/SUB, AND/OR/XOR, SHL/SHR, MUL, DIV/MOD).  In THIS bake their wiring
splits into three surfaces, each with its own lemma family:

* **the DECLARED FFNRule surface** — the `OP_X`-gated rules (the shared
  L9/L10 comparator+carry band, the L14/L20 emission relays, the L21 tail
  correctors) and the NON-OP-gated table families (`layer9_alu` 3,405
  rules — the comparator itself; `layer11_mul_partial` 4,096 +
  `layer12_mul_combine` 4,096 — the MUL tables; `layer13_shifts` 4,096 —
  the shift tables; `l10_alu_postop_attach` 1,536 — the bitwise lookup);
* **the IMPERATIVE COMPOSITE surface** — the ALU slice of T1-b's 8,515
  undeclared rows: the six L10 post-op wrapper PureFFNs (exactly T1-b's
  4,616 L14 rows), the whole-module composites (`AddSub5StageBlock` ×2,
  `FlattenedDivMod`, `FlattenedALUMul`, `ALUShiftComposite`), and the
  declared-but-dormant `cmp_h4_qveto` patch;
* **the SEMANTICS** — component exhaustion over the operand domain through
  REAL frames (full 16×16 nibble-pair matrices for the seven family cores,
  stratified 64-pair matrices for the other nine, packed boundary batteries,
  sign-crossing cmp pairs, 24 random programs).

Everything runs against a fresh `git archive` extraction
(`/tmp/vm1096_golden_p3`); the branch tip had NOT moved.

**P3-a — subject anchor re-pinned (PASS).**  `hf-release-consolidated` =
`dc59f9d6…` (asserted); the fresh extraction's default build reproduces
`state_dict_sha256 = 1c04c3fd…` bit-exactly (60 blocks, d_model 1221,
518,463,696 params).  D0 decode re-anchored on this bake: PASS.

**P3-b — per-op wiring bijection, overlay-aware (PASS ×16).**  The
T1-b/P1-b pattern over every `OP_X`-gated rule of the sixteen ops: **0
found-elsewhere everywhere**; per-op (declared in THIS bake / matched raw /
inert):

| op | declared | matched raw | inert (L21-tail surface) | op | declared | matched | inert |
|---|---|---|---|---|---|---|---|
| EQ | 486 | 161 | 325 | LT | 453 | 129 | 324 |
| NE | 486 | 161 | 325 | GT | 486 | 161 | 325 |
| LE | 487 | 161 | 326 | GE | 485 | 161 | 324 |
| ADD | 228 | 128 | 100 | SUB | 360 | 128 | 232 |
| AND | 356 | 128 | 228 | OR | 356 | 128 | 228 |
| XOR | 356 | 128 | 228 | SHL | 329 | 96 | 233 |
| SHR | 326 | 97 | 229 | MUL | 267 | 160 | 107 |
| DIV | 396 | 160 | 236 | MOD | 396 | 160 | 236 |

(The wiring map's 726–8,715 counts are the `declarations_only` view — the
flag-gated families; the inert slice here is attributed by owning op:
`l10_add_high_byte_adder` 1,792 + `tail_bit32_result_correction` 1,182 +
`l10_exit/ent_axcarry` 512+512 + `layer14_jsr_ax_bytes_zero` 8 — the
documented L21 tail wrapper surface, same story as P1/P2.)  The overlay
veto lemma runs vacuously (no ALU rule matches the branch overlay).

**P3-c — table-owner closure (PASS ×5).**  The ALU compute tables are
declared but NOT OP-gated (their conditions are `MARK_SE`/`MARK_AX` +
operand one-hots — why T1-d never reached them): every rule of
`layer9_alu` (3,405/3,405 — the shared nibble comparator + carry band =
the cmp family's compute), `layer11_mul_partial` (4,096), `layer12_mul_
combine` (4,096), `layer13_shifts` (4,096), and `l10_alu_postop_attach`
(1,536, the bitwise lookup) matches a baked row at its own layer — 0
inert, 0 elsewhere.

**P3-d1 — the L10 post-op fragment provenance (PASS; closes T1-b's L14
gap at the module level).**  Re-running the `l10_post_op_attach`
construction VERBATIM (the same post-op classes, the same
strengthen/suppress weight mutations, this build's dim_positions) and
fingerprint-matching against the bake: **all 4,616 undeclared L14 wrapper
rows match, multiplicity-exact** — zeroing (BinaryOpByteZeroingPostOp,
8), addsub byte-propagation (1,536), carry0/1/2 (512 each, the declared
`_l10_carry_propagation_rules` lowerings + the strengthen/suppress
mutations), bitwise byte-propagation (1,536).  T1-b's "7 post-op wrapper
FFNs" are now exactly attributed: the seventh (#23, also 1,536) is the
DECLARED bitwise lookup (P3-c).  Nothing unattributed remains on the ALU
PureFFN surface.  (The out-of-scope undeclared wrapper rows at
L4/L6/L7/L21 — 288+10+64+1+911 — are the non-ALU tail surface T1-b
enumerated; recorded, not re-attributed.)

**P3-d2 — whole-module composite provenance (PASS ×5).**  The composites
carry no `W_up` of their own (invisible to the unit bijection by
construction); provenance = param-exact regeneration through the attach
ops' own constructors: `AddSub5StageBlock` → blocks #14 AND #16 (both
param-exact), `FlattenedDivMod` → #30 (param-exact),
`ALUShiftComposite` → #36 (param-exact), `FlattenedALUMul` → #34
(param-exact modulo `right_size_ffns`: 160 dead units pruned after the
attach, bitwise row-subset verified).

**P3-d3 — the `cmp_h4_qveto` patch is DORMANT (verified).**  The declared
unconditional post-bake Q-veto (phase 1450, the retired
`C4_ALU_OPERAND_SURVIVE` companion) does NOT fire in this bake: its
trigger surface does not exist — blocks[17] (11 heads here, vs the
authoring shape's 13) has head-4 K@CONST all-zero, so the bake loop is a
no-op, and no −1e5-at-CMP-lane cell exists anywhere in the model.  The
cmp proof therefore rests entirely on the declared wiring — the same
dormant-declaration pattern as P2-b's LEV heads 4-11.

**P3-d4 — LOAD-BEARINGNESS (the brief's explicit finding).**  Identity-
swapping each composite / post-op wrapper on the op's real battery frame
(byte-crossing operand values):

| block | module | load-bearing for |
|---|---|---|
| #16 L10 | `AddSub5StageBlock` (the L10-anchored one) | **ADD, SUB** (byte-0 compute) |
| #14 L9 | `AddSub5StageBlock` (the L8-anchored twin) | nothing — redundant duplicate |
| #30 L14 | `FlattenedDivMod` | **DIV, MOD** |
| #23 L14 | bitwise lookup (declared family) | AND's producing-step byte-0 (see below) |
| #34 L16 | `FlattenedALUMul` | nothing — see the MUL NaN caveat |
| #36 L17 | `ALUShiftComposite` | nothing — the DECLARED L17 `layer13_shifts` table owns shifts |
| #24-#29 | zeroing / addsub_prop / carry0-2 / bitwise_prop | nothing on these batteries |

Reading: **the imperative AddSub (at its L10 anchor) and FlattenedDivMod
ARE load-bearing for their ops** — the phase-3 answer to "are the
imperative blocks load-bearing?" is YES for ADD/SUB/DIV/MOD.  The L8
AddSub twin, the L12 `FlattenedALUMul`, and the L13 `ALUShiftComposite`
are attached but NOT load-bearing (their compute is owned by the declared
band / the L15-L17 tables — the same redundancy pattern as the removed
L11 MUL double-fire).  CAVEAT: the MUL column's "not load-bearing" rows
are measured against a NaN-collapsed baseline (the MUL NaN below) — not
sound verdicts; MUL's true compute path is the declared L15/L16 tables.

**P3-e — snap exhaustion (PASS ×16 ops + ×5 owners + ×6 wrappers).**  T1-d
over every OP_X-gated rule (16 ops; 128-161 rules each, 6.3-10.5 M
assignments per op, max snap dust 9.64e-21) AND over the table owners by
name: `layer9_alu` 3,405 rules (10.6 M assignments, dust 1.45e-19),
`layer11_mul_partial` / `layer12_mul_combine` / `layer13_shifts` (4,096
rules each, full exhaustion — 32/64 assignments per rule — dust
≤ 9.64e-21), `l10_alu_postop_attach` (1,536, dust 0), plus the
threshold-snap of every MUTATED L10 wrapper row over its own condition
domain (268 M assignments, dust 0) — the honest substitute for a raw rule
snap where the strengthen/suppress helpers mutate the lowered rows.

**P3-f — the operand-domain differential (the semantics triangle; the
battery = 322 programs: full 16×16 nibble matrices for ADD/SUB/AND/LT/
MUL/DIV/SHL, stratified matrices for the other nine, packed boundary
batteries, sign-crossing pairs, re-emission probes; 73 programs run the
full three-way triangle).**  REAL vs DSL interpreter: **0 mismatches on
every non-MUL triangle program** (the wiring ≡ declaration invariant
extends over the whole ALU surface) — with ONE exception family: **MUL
programs diverge real-vs-interpreter (87-494 positions)**, root-caused
below as the REAL side NaN-poisoning (the interpreter's own execution is
finite; the NaN is in the real forward, so the invariant's premise — a
finite real — fails, not the declaration).  REAL vs DraftVM oracle: the
per-op classes, verbatim:

1. **the MUL NaN (NEW, the phase's headline defect).**  Every MUL-context
   tape NaN-poisons the real forward from **block #43** (an L21 tail
   wrapper PureFFN, H=694, one of T1-b's undeclared tail surface) onward:
   its always-veto units (e.g. 220-231) carry 1e14-scale marker blockers
   (`MARK_PC`/`MARK_AX`/`MARK_STACK0` at −1.0014e14, `MARK_SP` +1e12, …,
   b_up −2004); on the MUL steps' PC rows the up-dot **overflows fp32 to
   −inf and silu(−inf) = NaN** (IEEE −inf·0), which spreads through
   attention — every arbitrated position decodes argmax 0.  Witnesses:
   `mul_m00` (53/53 arbitrated mismatches, all real=0), `mul_boundary_00`,
   `mul_reemit_0x1100`; reproduced on a fresh process, first NaN at block
   43 (15,873 cells).  The ADD tape of identical shape is clean — MUL's
   products push residual magnitudes past the overflow threshold.  The
   interpreter cannot match a NaN forward (its finite execution is why
   `real_vs_interp` explodes on exactly the MUL programs).  **This is
   inside the 1096 weights (the L21 wrapper bakes); any fix re-pins the
   golden hash — documented, not fixed (read-only wave).**
2. **the producing-step byte-0 emission lag (NEW, all ops).**  At the ALU
   op's OWN step the AX byte-0 emission is wrong for most operand pairs
   (bitwise/OR emit the constant 1; SHR/cmp emit 0 where the result is 1;
   AND emits operand-derived garbage e.g. 0xF0∧0x0F → 40), and the
   byte-0 becomes CORRECT at the re-emission from the next step on
   (witnesses `or_boundary_00` step 3 real 1 vs 255, step 4 real 255;
   `lt_signx_00` step 7 real 0 vs 1; `and_boundary_00` steps 3/27).
3. **the result byte-1/2/3 re-emission classes (shared with IMM-B).**
   Results ≥ 0x1000 re-emit byte-1 with the high nibble dropped (ADD
   0x1234+1 → byte1 0x02 vs 0x12; SUB wrap 0−1 → byte1 0x0F, bytes 2-3
   zeroed; SHL 0xFF<<4 → byte1 0), OR/XOR carry operand A's byte-1
   (0xF0) instead of the result's, DIV 0xFFFF/3 drops byte-1 (85) —
   the 16-value cross-step byte-1 carry one-hot + the AX_CARRY
   high-byte-zero families, inherited from IMM-B, now measured on ALU
   results.
4. **the stale-AX residue class (P1's late-tape class, GENERALIZED).**
   On every long battery the non-final steps' AX bytes 1-3 emit
   0x0A/106/122/138 residue where the oracle holds 0 — the P1
   `jmp_*_selfloop` class appears from ~step 4 of ANY program (it was
   "late-tape" only because P1's tapes were short).  It dominates the
   matrix mismatch counts and is NOT an ALU-wiring defect (the
   interpreter agrees with the model on every one of these bytes).
5. **the cmp sign fork (NEW, semantics — model SIGNED vs oracle
   UNSIGNED).**  On sign-crossing pairs the model emits the SIGNED order
   (`LT(0, 0xFFFFFFFF)` → 0; witness `lt_signx_00` step 7 real 0 vs
   oracle 1) — the §574 two's-complement fold, exactly W-A5's deployed
   signed CMP (T1g Z3 fold-order lemma; the W-A6 `fb6859c0` oracle fix
   that made the small machine's reference fold signed).  The DraftVM
   oracle (T1-e's column) compares the RAW 32-bit ints UNSIGNED — the
   same reference-oracle divergence W-A5 recorded and fixed for the
   small machine, still present here.  **Corpus reachability: 0
   sign-crossing cmp pairs in ALL 2,394 executed cmp steps of the 1096
   corpus** (the dynamic census; also 0 negative operands) — the fork is
   out-of-corpus; disposition: document, do not fix; the AUTHORITATIVE
   semantics is the signed fold.
6. **DIV/MOD by zero (documented-domain violation).**  b=0 → the model
   emits the dividend (`MOD 5/0` → 5) or 0xFF (`DIV 5/0` → 255) where
   the oracle returns 0 (witnesses `div_boundary_00` step 15,
   `mod_boundary_00` step 15).  The FlattenedDivMod spec is b ≥ 1.
7. **shift ≥ 8 amounts.**  `0xFF << 8` emits the stale operand byte-0
   (0xF0-class) — the byte-crossing re-emission of amounts past the
   nibble table's per-byte coverage (witness `shl_edge_00` steps 15/19).
8. **`cmp_consume_bz` — 0 mismatches**: the cmp→BZ consumption path is
   CLEAN end-to-end (result 0 → taken branch, PC, AX all exact).

**P3-g — random arbitration.**  24 seeded programs over the cumulative
opcode set (all 16 ALU ops + PSH/IMM/NOP/BZ/EXIT): 4/24 oracle-clean;
interpreter == model on 20/24 — the 4 exceptions (`rand_12/16/17/20`, the
exactly-MUL-containing programs) are real-side NaN poisonings recorded
with the same class; the non-clean remainder is the residue/byte-1
taxonomy above.

**P3-h — production full_trace.**  `FaithfulAutoregressiveRunner` on 16
representative batteries:

| program | verdict | divergence_step | program | verdict | div |
|---|---|---|---|---|---|
| add_boundary_0 (0xFF+1) | **pass** | — | xor_boundary_0 (0xF0^0x0F) | fail | 3 |
| add_m00 (3-pair chain) | **pass** | — | and_boundary_0 (0xF0&0x0F) | fail | 3 |
| add_wrap32 (−1+1) | fail | 1 | shl_edge_0 (0xFF<<4) | fail | 3 |
| sub_boundary_0 (0−1) | fail | 4 | shr_edge_0 (0xFF>>4) | fail | 3 |
| lt_signx_0 (0<−1) | fail | 1 | **mul_boundary_0 (0xFF×0xFF)** | **fail — the NaN reaches PRODUCTION** | 2 |
| eq_boundary_0 (0x35,0x35) | **pass** | — | div_boundary_0 (255/7) | **pass** | — |
| or_boundary_2 (0xAA\|0x55) | **pass** | — | mod_boundary_0 (255%7) | **pass** | — |
| cmp_consume_bz | **pass** | — | div_boundary_3_zero (5/0) | fail | 3 |

7/16 pass.  Reading: the ADD byte-carry chain (0xFF+1), multi-byte DIV and
MOD, EQ, one OR pattern, the cmp→BZ consumption, and a 3-pair ADD chain
all work end-to-end in the machine; the failures are exactly the
differential's classes — **MUL fails in production at step 2 (the NaN
is verdict-relevant, not just a teacher-forced artifact)**, the wrap32/
sign-cross batteries fail at the staging steps (the native-negative IMM
class), XOR/AND/SHL/SHR boundary programs at the producing step (the
byte-0 lag), sub_boundary at step 4 (the wrap re-emission), DIV b=0 at
step 3.

**P3-i — shared-class disposition (which ALU ops inherit the P2 classes).**

| class | inherited by | clean |
|---|---|---|
| byte-1 high-nibble truncation (IMM-B) | ADD, SUB (wrap), SHL, DIV, MUL(NaN-masked) — every op whose result ≥ 0x1000 | cmp (0/1 results), byte-0-only results |
| byte-2/3 zero-drop | SUB wrap, ADD ≥ 0x10000, DIV ≥ 0x10000 | byte-1-fitting results |
| stale-AX residue (0x0A/106/122/138) | ALL (every long program's non-final steps) | short/tail-clean programs |
| tail AX residue (P2 class 1) | all ALU batteries' NOP/EXIT tails | — |
| byte-0 producing-step lag | ALL ALU ops (the re-emission is correct) | — |
| NEW: MUL NaN | MUL only (all frames) | everything non-MUL |
| NEW: cmp signed-vs-oracle fork | LT/GT/LE/GE on sign-crossing pairs (out-of-corpus) | EQ/NE (sign-agnostic) |

**Cell-construction citations (shared, cited not re-proven).**  The
1096 bake's ALU cells are the §-construction lineage of the proven
machines: nibble compare lanes ↔ §574 (W-A5's width-aware signed CMP,
T1g Z3 fold lemma; L8 zero detector), ADD/SUB byte lanes ↔ §591/§600
(interp_proof L2/L3/L11), bitwise per-bit products ↔ §593 (L6), MUL
half-product tables ↔ §593 (L7, W2c's full 2³²-pairs-per-term), shifts ↔
§597 (T1f/W2b), DIV/MOD long division ↔ §653/§555 (L9/L10, W2d/W2e).
This phase proves the 1096 bake's OWN wiring (P3-b/c/d/e) and its
semantics on real frames (P3-f); the cell algebra is the cited layer.

### Phase-3 failures, verbatim (not fixed — read-only wave)

1. **The MUL NaN** (§4c P3-f class 1) — every MUL program NaN-poisons
   the forward from the L21 tail wrapper #43's 1e14-blocker units;
   block #43 is part of T1-b's undeclared L21 tail surface (911 rows
   there); a fix is a tail-wrapper rebake (re-pins the golden hash).
2. **The MUL ablation caveat** — P3-d4's MUL "not load-bearing" rows
   are unsound (NaN baseline); MUL's compute attribution rests on P3-c
   (the declared L15/L16 tables close) + the NaN's location OUTSIDE the
   MUL tables.
3. **The producing-step byte-0 lag** — every ALU op's own-step AX byte-0
   emission (correct from the next step; the 1096 suite's own criterion
   — see FX8-d's early-exit analysis — judges producing steps, so this
   class is verdict-relevant only for non-early-exit programs).
4. **The cmp signed/unsigned oracle fork** — model signed (authoritative
   per W-A5/W-A6), DraftVM oracle unsigned; 0 corpus exposure.
5. **DIV/MOD b=0** — model violates the oracle's b=0→0 (out of the
   composite's specified domain b ≥ 1).
6. **Interpreter gap on MUL** — the real-vs-interpreter invariant
   (0 mismatches in three tranches) breaks on MUL programs — caused by
   the real-side NaN (the interpreter stays finite); recorded as the
   second interpreter-invariant exception after `ent_lev_no_jsr`.

## 4d. Phase 4 (W-1096-P4) — the I/O boundary: PUTCHAR, GETCHAR, the syscall tail
(`proof_phase4.py` → `results/phase4.json`)

The plan (§5) left the last three table rows as "phase 4, battery-only"
because they cross the host I/O boundary (BLOG_SPEC.md:851 — the
tool-call / FileRunner interface).  Phases 1-3 built the machinery, so
phase 4 proves everything the boundary PERMITS proving, and states the
boundary itself.  Everything runs against a fresh `git archive` extraction
(`/tmp/vm1096_golden_p4`); the branch tip had NOT moved.

**P4-a — subject anchor re-pinned (PASS).**  `hf-release-consolidated` =
`dc59f9d6…` (asserted); the fresh extraction's default build reproduces
`state_dict_sha256 = 1c04c3fd…` bit-exactly (60 blocks, d_model 1221,
518,463,696 params; D0 decode re-anchored: PASS, same numbers as T1-c).

**P4-b — the ISA census + a correction to this doc.**  The
`OPCODE_FLAGS` pin list has **34 lanes** (`len(_OPCODES) == 34`, pin
`OPCODE_FLAGS@262` width 34; the corpus census counts 34) — §0's earlier
"35 opcodes" was an off-by-one.  The `Opcode` class exposes 46 distinct
opcode BYTES: 34 laned + the **12-member syscall tail** (OPEN 30, READ 31,
CLOS 32, PRTF 33, MALC 34, FREE 35, MSET 36, MCMP 37, POP 40, BLT 41,
BGE 42, PRINTF2 66; the other unlanned names — CALL/RET/BEQ/BNE/LOAD/
STORE/PUSH/HALT — are byte-aliases of laned opcodes and decode through
their lane).  D0's 256-byte exhaustion covers every tail byte: **no lane
fires** (all 34 lanes ≤ 1e-6) — the tail opcodes decode to NOTHING.

**P4-c — PUTCHAR wiring bijection (PASS, with the phase's headline
finding).**  Two surfaces:

* *the per-layer rules* (the P1-b machinery): L14's 32
  `l10_ax_passthrough` blockers **match raw 32/32**; L21's 3
  `tail_sp_pop_carry` blockers are the documented inert tail-wrapper
  surface; 0 found-elsewhere.  Overlay veto vacuous (PUTCHAR is not a
  branch trigger).  PASS.
* *the model-op band* — `io_putchar_routing` (kind="model", phase 998,
  **33 rules pinned at L6 units 1500..1532**: 1 `io_putchar_detect` →
  `IO_IS_PUTCHAR` + 16 `route_lo_k` (gate `AX_CARRY_LO+k` →
  `OUTPUT_LO+k`) + 16 `route_hi_k`).  All 33 rules are located **unique
  by term-exact containment** in the bake — and every located row carries
  EXTRA terms.  Attribution: the io band (1500..1532) **OVERLAPS the
  `l6_psh_stack0_marker_override` band (1492..1587)** — a pinned-unit-range
  collision.  `CompilerIR.lower_ffn` merges W_up/W_gate/W_down with `+=`
  while `b_up`/`b_gate` are ASSIGNED, so the phase-998 io lowering
  superposed its terms onto 33 of the override band's units (the overlap
  1500..1532 = override units 8..40) and overwrote their thresholds.
  All **33/33 merged rows attribute
  term-exactly** to `io rule ⊕ override rule` (0 unattributed weights) —
  the bijection CLOSES at the superposition level.

**P4-d — GETCHAR wiring bijection (PASS) + the read side is UNBAKED.**
L6's 32 `l6_getchar_ax_to_output_{lo,hi}_k` rules (OP_GETCHAR & MARK_AX &
!MARK_PC, gate `AX_CARRY_k` → `OUTPUT_k` — the AX **passthrough**) match
raw 32/32; L21's 3 inert; 0 elsewhere.  The **READ side does not exist in
the weights**: the V9 phase-2 ops (`layer5_user_input_gather`,
`layer6_getchar_routing`) are registered `enable=False` with empty IR and
bake bodies that raise `NotImplementedError` if enabled; **no
STDIN_BYTE / MARK_USER_INPUT dim exists in the built layout**; L5's 11
attention heads are all owned by the fetch/decode bakes (P2-b's 6,131-cell
bijection); and the runner-side `_inject_getchar` shim was REMOVED (Wave
B, 2026-06-09).  The golden machine cannot read stdin.

**P4-e — snap exhaustion (PASS ×2 + the merged band).**  PUTCHAR 35 gated
rules (2.10 M assignments, dust 6.7e-107), GETCHAR 35 (512 assignments,
dust 2.8e-85), and — the honest form for superposed rows — the 33 BAKED
merged rows over their own condition/gate domains (2,080 assignments,
dust 7.4e-42): every row computes exact silu-linear threshold semantics.

**P4-f — the I/O surface (the boundary's weights-side proof).**

* `IO_IS_PUTCHAR` is a **DEAD WRITE**: exactly 1 FFN writer (the detect
  unit), 0 FFN readers, 0 attention V/O cells — its consumer (the
  THINK-protocol / TOOL_CALL dispatch) is not baked.
* **every tail / tool-call / THINK dim has ZERO FFN readers and writers
  and ZERO embedding rows** (`ACTIVE_OPCODE_PRTF/READ`, `IO_IS_PRTF/
  READ/TOOL_CALL`, `NEXT_TOOL_CALL`, `IO_IN_OUTPUT_MODE/OUTPUT_COMPLETE/
  STATE/OUTPUT_COUNT`, `NEXT_THINKING_*`) — the flag-gated bakes
  (`enable_tool_calling` / `enable_conversational_io` /
  `enable_neural_io_think_protocol`, all default False) are absent; the
  residual at those positions is identically zero, so any q/k cell there
  is inert by construction.
* the **USER_INPUT markers (269/270)** carry only the generic 1-cell
  marker embedding and are **unemittable** (head row all-zero, bias −50);
  TOOL_CALL/THINKING markers are near-unemittable (one 20-weight cell,
  bias −10).  The stdin block is present in the tape but the model can
  neither read nor produce it.

**P4-g — the step differential (the semantics triangle, stdin in the
tape).**  33 batteries (6 PUTCHAR edges + the 16-value lo-nibble sweep +
chain/ALU-fed/default-AX + 4 GETCHAR + the echo round trip + 3 tail
no-ops), the tape built with the USER_INPUT block (`_build_context`
stdin).  **REAL vs DSL interpreter: 0 mismatches at every position of
every battery** — the wiring ≡ declaration invariant holds over the whole
I/O surface (the merged rows included: the interpreter runs the same
weights).  REAL vs DraftVM oracle and vs the **ISA I/O-stream reference**
(the `symbolic_program` declarative opcode table — PUTCHAR appends
`chr(AX & 0xFF)` to `state.output`, GETCHAR writes the next stdin byte /
−1 into AX):

1. **the PUTCHAR byte-0 corruption (the phase's headline defect).**  At
   the PUTCHAR step the model emits a WRONG AX byte-0 for 14 of the 16
   lo-nibble values: imm 0→9, 1→9, …, 7→9, 10→9, …, 14→9, 15→8; only
   lo 8 and lo 9 are correct (witnesses `putchar_A` `{'step': 1,
   'slice_offset': 6, 'real': 72, 'oracle': 65}`, `putchar_lo3` real 9 vs
   3; 0xFF → 0xF8; the ALU-fed 42 → 40).  The model-side OUTPUT stream
   (the AX byte-0 the deleted runner capture would append) is therefore
   wrong on 5 of the 6 non-sweep putchar batteries + 14 of the 16 sweep
   values (`putchar_chain`'s 'H'/'i' — lo nibbles 8/9 — and the lo-8/
   lo-9 sweep entries survive by luck of the nibble).
2. **P4-g2 — the causal attribution (ablation, PASS 19/19).**  Subtracting
   EXACTLY the attributed marker-override terms from the 33 merged unit
   rows (an in-memory weight copy, restored after) makes every tested
   PUTCHAR byte emit correctly (imm 0-15, 65, 42, 255 → exact).  The
   declared io rules are CORRECT in isolation; **the pinned-range
   collision is the entire cause of the corruption.**  A fix is a unit
   repin (io band → 1588+) — a weight rebake that re-pins the golden
   hash; documented, not fixed (read-only wave).
3. **GETCHAR = the passthrough convention, NOT getchar semantics
   (measured).**  At every GETCHAR step the model re-emits the incoming
   AX byte-0 (0 or the pre-set 7) where the ISA table specifies the stdin
   byte / −1 at EOF — `getchar_ax_match` False on all four batteries
   (`getchar_x` model 0 vs ISA 120; `getchar_after_imm` model 7 vs ISA
   81).  real-vs-oracle is CLEAN (0 mismatches): the DraftVM oracle also
   treats GETCHAR as a no-op — the wiring faithfully implements the no-op
   convention; the ISA read semantics are simply absent (P4-d).
4. **the tail is behaviorally transparent.**  MALC / OPEN batteries: real
   == interpreter == oracle at every position (the model executes
   no-lane opcode steps as PC-advance no-ops).  POP: 1 AX byte-0 mismatch
   at the POP step (real 0 vs held 5) — POP is in the tail (no lane), and
   unlike MALC/OPEN its byte value (40 = 0x28) hits the L6 emission
   families' un-gated surface; recorded verbatim.  The ISA table declares
   POP/BLT/BGE/PRINTF2 as unsupported (`ValueError` — the neural-VM
   extensions), itself a census finding.

**P4-h — production full_trace on the I/O battery** (the validated CPU
criterion, `stdin_list` threaded through the production context builder).
Reading (33 rows, `results/phase4.json` `P4h_production_full_trace`):
the PUTCHAR sweep fails at the PUTCHAR step on exactly the corrupted
nibble values (16/22 fail at divergence_step 1; `putchar_chain`,
`putchar_lo8`, `putchar_lo9` pass) — **the superposition corruption is
verdict-relevant in production, not just a teacher-forced artifact**;
`putchar_after_alu` fails at step 3 (the ADD producing-step lag + the
corrupted PUTCHAR byte), `putchar_default_ax` at step 0.  GETCHAR passes
3/4 — the no-op convention works end-to-end (`getchar_x`, `getchar_eof`,
`getchar_after_imm` all pass); the tail passes 2/3 (MALC/OPEN clean; POP
drops AX byte-0 at its step).  The `getchar_chain` failure is NOT
GETCHAR's — the stdin-block controls prove it: `nop_stdin_abc` /
`imm_stdin_abc` fail at step 0 while `imm_stdin_x` (1-byte stdin)
passes — see P4-g3 below.

**P4-g3 — the stdin-block resumption emission (the fifth finding).**
Instrumented production decode (`_ff_check_new_steps` wrapped, the P2-h
pattern): every program whose stdin block has **≥ 2 bytes** fails
production at step 0 — including pure `nop_stdin_abc` / `imm_stdin_abc`
— with the emitted slice collapsing to the first stdin byte repeated
(witness `nop_stdin_abc`: emitted `[0, 97, 97, …]` vs oracle `[257, 10,
0, …]`, got pc/ax = None/None; 1-byte stdin clean).  On the
teacher-forced tape the same class is measurable where the T1-e
arbitration never looks (offset 0 — the step-slice marker): the model's
emission for the FIRST step-slice token (the PC marker 257) is **0** for
every ≥2-byte stdin battery (4/7 stdin batteries clean — the failures
are exactly the ≥2-byte blocks).  The class sits at the
prompt/step-slice boundary the harness contract (`stdin_bytes` → the
USER_INPUT block) crosses; inside the 1096 weights; not a GETCHAR
defect.

**P4-i — corpus reachability (PASS).**  All 1096 programs compile; 19,838
instructions: **0 PUTCHAR, 0 GETCHAR, 0 tail opcodes**.  The compiler CAN
emit them (`src/compiler.py` registers getchar/putchar/printf symbols);
the 0-count is a corpus property — no 1096 verdict depends on any I/O
opcode.

**P4-j — the I/O boundary statement** (verbatim in `results/phase4.json`
`P4j_boundary_statement`):

* **Provable, and proven (model side).**  PUTCHAR's character path
  (AX_CARRY → OUTPUT at the PUTCHAR step's AX marker: bijection + snap +
  differential + the ablated-correct emission), GETCHAR's passthrough
  band, and the tail's weights-side absence.  The model-side computation
  of every I/O opcode is a deterministic function of (operand state,
  emitted-register state) already covered by the shared bands.
* **NOT in the weights (and therefore not provable of them).**
  GETCHAR's stdin→AX read (V9 unbaked; the machine cannot read — the
  divergence class is measured, not hypothesized); PUTCHAR's host-side
  stdout append (runner state; `IO_IS_PUTCHAR` is a proven dead write);
  the tail's syscall compute (100% the host tool-call interface —
  `run_vm.py`'s deleted handler surface / `c4_min.nibble_filesys.
  FileRunner` is the reference implementation of the same
  ToolCall→ToolResponse contract).  The input-stream state enters the
  tape through the USER_INPUT block / tool responses — channels the
  golden bake can neither read nor produce; whatever crosses them is
  host code, outside the `state_dict`, and its guarantee is the runner
  protocol's (a pure function of (syscall, args, host state)), not the
  transformer's.

### Phase-4 failures, verbatim (not fixed — read-only wave)

1. **the io_putchar pinned-band collision (1500..1532 ⊂ 1492..1587)** —
   the golden bake corrupts the PUTCHAR character emission (14/16 lo
   nibbles; §4d P4-g class 1), causally attributed by ablation (P4-g2);
   the fix is a unit repin → weight rebake → re-pin the golden hash.
2. **GETCHAR's read side is absent from the weights** (V9 phase-2
   NotImplementedError; no STDIN dims; shim deleted) — the model
   implements the no-op passthrough, the ISA specifies stdin/−1; the
   divergence class is recorded per battery.
3. **POP's AX byte-0 drop at the POP step** (`tail_pop_noop` step 2:
   real 0 vs held 5) — the tail opcodes are laneless, but POP's byte
   value still interacts with the un-gated emission surface.
4. **`IO_IS_PUTCHAR` dead write** + the whole THINK/tool-call surface
   dims with zero writers — recorded as the boundary's weights-side
   signature.
5. **the ≥2-byte stdin-block resumption failure (P4-g3)** — the first
   step-slice PC-marker emission decodes 0 (production: the decode
   collapses to the first stdin byte); NOP/IMM programs included; 1-byte
   blocks clean; inside the 1096 weights.
6. **the ISA census off-by-one** — this doc's §0 previously said "35
   opcodes"; the lanes are 34 (+ the 12-member tail row = the cumulative
   table's 35 rows).  Corrected above.

## 5. Per-op proof-cost estimate + the phased plan

Cost model (W-A5-pattern units): each op = D0 (done, shared) + wiring
bijection at its layers (machinery done; ~free) + snap exhaustion
(machinery done; cost ∝ gated rules, vectorized — minutes) + step
differential batteries (cheap) + the op-specific hard part: semantic
composition lemmas over the operand domain and/or attention-side lemmas.
New machinery needed per tier:

* **Phase 1 — pure-wiring ops (Tier A).**  **DONE (W-1096-P1, this doc
  §4):** BZ/BNZ/JMP proven at the wiring level with the NEW
  `branch_override_patch` overlay machinery (also closing T1-b's L22 gap),
  NOP/EXIT/PSH/IMM from tranche 1, and the IMM disposition settled
  (IMM-A latent fork documented; IMM-B found).  **Open item handed
  forward: the JMP semantics fork** — the model's byte-form direct_copy vs
  the compiler's index-form immediates, plus the production full_trace
  desync at taken-JMP steps (§4 P1-d/P1-g); reconciling them is a fix-fleet
  / phase-2 decision, W-1096 records with witnesses.
* **Phase 2 — attention-mediated ops (Tier B), ~2–4 sessions, NEW
  machinery: attention-head exhaustion.**  **DONE (W-1096-P2, this doc
  §4b):** LI/LC/SI/SC/LEA/ADJ/JSR/ENT/LEV proven at the wiring level
  with the NEW attention-head write bijection (6,131/6,131 baked cells
  declaration-exact) + the CAM select exhaustion (latest-wins
  instantiated on the bake's own constants through the real per-head
  softmax1; 10/11 + the phantom-match witness); **ADJ passes its battery
  AND production end-to-end**; the phase-1 JMP production desync
  ROOT-CAUSED (§4b P2-h: the AX byte-0 lane, the L20 `jmp_ax_preserve`
  family + the initial-PC bake).  Open items handed forward: the six
  P2-e semantics classes (§4b), the interpreter gap on no-JSR LEV frames.
  This was the wave's main new build.
* **Phase 3 — ALU rule-family ops (Tier C), ~3–6 sessions.**  **DONE
  (W-1096-P3, this doc §4c):** all sixteen ALU opcodes proven at the
  wiring level (bijection PASS ×16 + table owners PASS ×5 + snap PASS
  everywhere), the imperative composite surface CLOSED (P3-d1: all 4,616
  L14 undeclared rows = regenerated post-op construction; P3-d2: all five
  composites param-exact), the load-bearingness question answered (YES
  for the L10 AddSub + FlattenedDivMod; the Mul/Shift composites inert —
  the declared tables own those ops), and the semantics triangle run over
  the operand domain — finding the **MUL NaN** (the L21 tail wrapper's
  1e14-blocker units overflow to silu(−inf) on every MUL tape), the
  producing-step byte-0 lag (all ops), the result byte-1/2/3 re-emission
  classes (shared with IMM-B), the generalized stale-AX residue, and the
  cmp signed-vs-unsigned oracle fork (model = the authoritative §574
  signed fold; 0 corpus exposure).  Open items handed forward: the MUL
  NaN fix (a tail-wrapper rebake), the producing-step lag, the DIV/MOD
  b=0 domain, the interpreter gap on MUL.
* **Phase 4 — the I/O boundary (PUTCHAR/GETCHAR + the syscall tail).**
  **DONE (W-1096-P4, this doc §4d):** the last three table rows proven to
  the boundary — PUTCHAR's model side fully (bijection incl. the
  pinned-band superposition finding, snap, differential, and the ablation
  that proves the declared routing emits the exact ISA character stream
  once the collision terms are stripped), GETCHAR's passthrough band +
  the measured proof that the READ side is not in the weights (V9
  unbaked), the syscall tail's weights-side absence (12 opcodes, no lane,
  zero FFN/embedding surface, behaviorally transparent no-ops), and the
  boundary statement itself (§4d P4-j).  Two new inside-the-weights
  defects found and causally attributed: the io_putchar pinned-band
  collision (corrupts the character emission; production-verdict-relevant)
  and the ≥2-byte stdin-block resumption failure.  The I/O ops are
  therefore NOT "battery-only" anymore — the model side is proven over
  its batteries' operand domains; what remains outside proof scope is
  exactly the host side (runner / FileRunner), which is not a property
  of the weights.  Composition + induction lemmas remain future work
  (below).

### Cumulative op coverage (tranche 1 + phases 1-4) — 35 / 35 rows (34 neural opcodes + the syscall-tail row)

| op | D0 decode | wiring bijection | snap exhaustion | attention bijection / CAM select | oracle-tape differential | production full_trace | verdict |
|---|---|---|---|---|---|---|---|
| NOP | PASS (T1-c) | PASS (T1-b) | PASS (T1-d) | — | PASS | PASS | wiring proven |
| EXIT | PASS | PASS | PASS | — | PASS | PASS | wiring proven |
| PSH | PASS | PASS | PASS | — | PASS in-range | PASS | wiring proven (inherits IMM edges) |
| IMM | PASS | PASS | PASS | — | in-range PASS; IMM-A fork + IMM-B class | PASS (single-byte batteries) | wiring proven; dispositions §4 P1-f |
| BZ | PASS | PASS (L22 via P1-b overlay) | PASS (T1-d; L22 now exhausted) | — | PASS | PASS | proven on its batteries |
| **BNZ** | PASS | PASS (overlay-aware; L22 160/160) | PASS (8.4M assign, dust 9.6e-21) | — | **PASS 5/5** | **PASS (3/3)** | **proven, end-to-end** |
| JMP | PASS | PASS (overlay-aware) | PASS (10.8M assign, dust 9.6e-21) | — | FAIL: index-form PC fork; byte-form PC clean | FAIL (all 3 + corpus loop) | wiring proven; PC fork + AX desync **root-caused** §4b P2-h |
| **LI** | PASS | PASS | PASS (dust ≤ 1.2e-15) | **PASS (P2-b cells + P2-c latest-wins select 10/11)** | FAIL: nibble truncation + phantom match + tail AX class | FAIL | **wiring + CAM proven; memory-read semantics classes documented §4b** |
| **LC** | PASS | PASS | PASS | **PASS (P2-b; select = the LI CAM)** | FAIL: tail AX class only (LC's own masking clean) | FAIL | wiring + CAM proven; inherits the tail class |
| **SI** | PASS | PASS | PASS | **PASS (P2-b; store heads 12/13 dormant — recorded)** | FAIL: tail AX class | FAIL | wiring proven; the store path runs through L14+tail (documented) |
| **SC** | PASS | PASS | PASS | **PASS (P2-b)** | FAIL: reload nibble truncation (witness sc_li_byte_mask) | FAIL | wiring proven; store-mask semantics clean, reload class documented |
| **LEA** | PASS | PASS | PASS | PASS (P2-b incl. the frame-relay head 1) | FAIL: initial-frame + negative-offset byte classes | FAIL | wiring proven; address-arithmetic edges documented |
| **ADJ** | PASS | PASS | PASS | — | **PASS 2/2** | **PASS 2/2** | **proven, end-to-end (±raw immediates)** |
| **JSR** | PASS | PASS | PASS (27.7M assign) | PASS (P2-b; L6 head 7 + savedra select) | FAIL: RA fork (restored PC = target+8) | FAIL | wiring proven; RA-convention fork documented §4b |
| **ENT** | PASS | PASS | PASS (26.7M assign) | PASS (P2-b; L5 heads 5/6 relays) | FAIL: frame AX-byte classes | FAIL | wiring proven; ENT-frame AX classes documented |
| **LEV** | PASS | PASS | PASS (31.1M assign; 49 overlay) | PASS (P2-b; h14/h15 select — legacy heads 4-11 dormant) | FAIL: inherits the JSR RA fork | FAIL | wiring proven; restore path documented (heads 14/15 + L9/L10 relays) |
| **EQ/NE** | PASS | PASS | PASS (10.5M assign, dust 9.6e-21) | — (qveto DORMANT, verified) | producing-step lag only on cmp results; signed-vs-unsigned fork = LT/GT/LE/GE only | see P3-h | **wiring proven (layer9_alu 3405-rule comparator closes); semantics: EQ/NE sign-agnostic clean, cmp→BZ consumption 0-mismatch** |
| **LT/GT/LE/GE** | PASS | PASS | PASS | — | + the sign fork on sign-crossing pairs (model = signed §574 fold, oracle raw-unsigned; 0/2394 corpus cmp steps sign-crossing) | see P3-h | **wiring proven; signed order = the authoritative semantics (W-A5 T1g); fork documented out-of-corpus** |
| **ADD** | PASS | PASS | PASS (8.4M, 2.8e-85) | — | byte-0 + carry-into-byte-1 CORRECT (0xFF+1 clean); ≥0x1000 results hit the byte-1 nibble / byte-2/3 classes; producing-step lag | see P3-h | **wiring proven; byte-0 arithmetic + carry chain proven through real frames; imperative AddSub #16 load-bearing (P3-d4)** |
| **SUB** | PASS | PASS | PASS | — | byte-0 + borrow CORRECT; wrap 0−1 re-emits byte1 0x0F + bytes2-3 zeroed (IMM-B family) | see P3-h | **wiring proven; load-bearing: AddSub #16 + addsub_prop on SUB-byte paths** |
| **AND/OR/XOR** | PASS | PASS | PASS (6.7e-107) | — (bitwise lookup #23 declared-closed) | producing-step byte-0 lag/wrong; byte-1 carries operand A; lookup load-bearing for AND's producing byte | see P3-h | **wiring proven (1,536-rule lookup + 3,405-rule band both close)** |
| **SHL/SHR** | PASS | PASS | PASS | — | amounts 0-7 clean (byte-0); ≥8 byte-crossing classes; producing-step lag | see P3-h | **wiring proven (4,096-rule table closes); the attached ShiftComposite is INERT — the declared table owns the op (P3-d4)** |
| **MUL** | PASS | PASS | PASS (10.5M) | — | **NaN: every MUL tape collapses (L21 wrapper #43's 1e14 blockers → silu(−inf))** | FAIL expected | **wiring proven (L15/L16 tables close 8,192/8,192; Mul composite inert); the NaN is the phase's headline defect — documented with witnesses, fix = tail-wrapper rebake** |
| **DIV/MOD** | PASS | PASS | PASS (10.5M) | — | byte-0 + multi-byte division correct (0xFFFF/3 byte-0); b=0 violates oracle (dividend/0xFF); ≥0x10000 byte-1 drops | see P3-h | **wiring proven; FlattenedDivMod #30 param-exact AND load-bearing (the imperative block IS the op)** |
| **PUTCHAR** | PASS | PASS (L14 32/32 raw; L21 3 inert-tail; **the 33 io band rules: 33/33 located, 33/33 attributed to the marker-override SUPERPOSITION — the pinned bands 1500..1532 ⊂ 1492..1587 collide**) | PASS (2.1M assign, dust 6.7e-107; + the 33 merged baked rows, dust 7.4e-42) | — (0 heads by construction; P2-b closes the attention surface) | real==interp 0-mismatch ∀33 batteries; **byte-0 corruption at PUTCHAR steps: 14/16 lo nibbles** (imm 3→9, 65→72, 0xFF→0xF8) — **causally attributed + FIXED-in-ablation 19/19** (P4-g2) | **16/22 fail at the PUTCHAR step (exactly the corrupted nibbles; lo8/lo9/'H''i' pass) — verdict-relevant** | **wiring proven + declared semantics proven CORRECT in isolation; the golden bake's collision corrupts the emission (defect #1 §4d); host stdout append = boundary (dead-write IO_IS_PUTCHAR)** |
| **GETCHAR** | PASS | PASS (L6 32/32 raw; L21 3 inert) | PASS (512 assign, dust 2.8e-85) | — (the spec'd V9 gather heads UNBAKED — enable=False/NotImplementedError, no STDIN dims) | real==interp 0-mismatch; real==oracle CLEAN (both the no-op convention); **vs ISA read semantics: FAIL ∀4 batteries** (model re-emits AX 0/7; ISA says stdin byte/−1) | **3/4 pass** (getchar_chain's failure = the ≥2-byte stdin class P4-g3, NOT getchar) | **wiring proven (the passthrough band); the READ side is provably NOT in the weights — the machine cannot read stdin (finding #2 §4d)** |
| **syscall tail** (OPEN/READ/CLOS/PRTF/MALC/FREE/MSET/MCMP/POP/BLT/BGE/PRINTF2) | PASS (no lane fires — D0 all 256 bytes) | **vacuous by measurement: 0 FFN readers/writers + 0 embedding rows on every IO dim** (P4-f) | vacuous | vacuous (0 cells) | real==interp==oracle clean on MALC/OPEN; POP drops AX byte-0 at its step (recorded) | 2/3 (MALC/OPEN pass; POP fail @2) | **proven absent from the weights — the tail's compute is 100% the host tool-call interface (boundary statement §4d P4-j); 0/19,838 corpus instrs** |

("production full_trace" = `FaithfulAutoregressiveRunner`, the validated
CPU form of the 1096 criterion; per-program rows live in
`results/phase1.json` `P1g_production_full_trace`,
`results/phase2.json` `P2g_production_full_trace`,
`results/phase3.json` `P3h_production_full_trace`, and
`results/phase4.json` `P4h_production_full_trace`.  The oracle-tape
differential is T1-e's teacher-forced construction — interpreter ==
model at EVERY position for every program in all five tranches except
the recorded gaps `ent_lev_no_jsr` (47 positions), the `rand_17`
single-position tie-flip (§4b), and the phase-3 MUL NaN family (§4c:
every MUL-containing tape, caused by the real-side NaN, not the
declaration).)

## 6. FX-8 — the IMM-B disposition closed (characterization + verdict impact + fix SPEC)

**FX-8 amendment (wave FX-8, item 1; analysis-only, no weight change).**
`analysis/interp_vm1096/fx8_immb.py` → `results/fx8_immb.json` closes the
IMM-B open item handed forward from §4 P1-f, on the same anchored subject
(tip `dc59f9d6` pin-matched, bake `1c04c3fd` re-hashed in-process, 60
blocks, d_model 1221, peak RSS 2.62 GB, CPU).

**FX8-a — the full 11-instruction table.**  Every corpus instruction with
`imm >= 0x1000` (phase 1 sampled 8 of 11): all 11 are **IMM**, each the
whole body of a **2-instruction `int main() { return val; }` program**
`[IMM val; EXIT]` — ids **1025, 1032, 1034, 1036, 1037, 1038, 1040, 1042,
1043, 1044, 1045** (`edge_9999` + 10 `edge_literal_*`), val ∈ [5172, 9999],
byte-1 ∈ [0x14, 0x27] → truncated to [0x04, 0x09], expected == val in all
11.

**FX8-b — the trace.**  Per program the DraftVM executes exactly 2 steps:
step 0 `IMM val` (**producing** — rewrites AX, and its own emission is
full-precision: the L9 immediate decode off the FETCH tape), step 1 `EXIT`
(**carried** — AX merely re-emitted, the truncated class).  The production
runner's **neural-authoritative early exit** fires at step 0's STEP_END
(`batched_pure_neural._dispatch_pure_neural`: the model-emitted PC points
at the next-op EXIT → `exit_code = last_ax`, the CURRENT step's emitted AX,
and **no EXIT frame is ever generated**).

**FX8-c — the step differential (the instrument that found IMM-B).**  On
all 11 compiled corpus programs: **real == interpreter at every tape
position** (0 mismatches × 11 — the class is declared-semantics, not a
wiring defect) and **exactly 1 real-vs-oracle mismatch per program**, all
of them the carried byte-1 class at the EXIT step: step 1, slice_offset 7
(AX byte-1), `real = val's byte-1 low nibble` vs `oracle = val's byte-1`
(e.g. id 1025: `real 7, oracle 39`; id 1032: `real 5, oracle 21`; id 1034:
`real 5, oracle 37`).  Zero mismatches in any other lane.

**FX8-d — the 1096-suite verdicts are UNAFFECTED.**  The production
criterion (P1-g's `FaithfulAutoregressiveRunner`, `full_trace`) on all 11:
**11/11 `pass`, 11/11 decoded exit == expected** (9999, 5561, 9647, 5831,
5182, 6521, 9849, 5172, 9257, 6271, 5481), `divergence_step = None`
everywhere.  **No 1096 verdict depends on the truncated re-emitted AX
byte-1**: the exit code is captured from the IMM *producing* step's own
(correct) emission via the early exit, and the per-step full_trace compare
only ever sees the completed producing step — the one frame that would
carry the truncation (the EXIT frame) is never generated.  The class
remains visible on the *oracle-arbitrated teacher-forced tape* (FX8-c) —
differential divergence without verdict impact.

**FX8-e — the fix SPEC for a future weight-rebake wave** (verbatim in
`results/fx8_immb.json` `FX8e_fix_spec`; mechanism): the byte-1 cross-step
carry is a **16-value one-hot, not a byte** — the L13 carry head
(`cross_step_carry(_AX_BYTE1_CARRY_SPEC)`, `l11_ops.py`) V-copies the
previous step's H1/H2/H3 one-hot bands (7 cells each, the map covering v ∈
0..15 only, sized to "the whole add/sub corpus, whose high byte is 0..7")
into `H*_PREV_STEP`; the L25 `ax_byte1_dump_repopulate` copies them to
`H*_DUMP_OUT` and `b1_to_output` decodes `OUTPUT_LO+(v&0xF)` +
`OUTPUT_HI+(v>>4)` — for v ≤ 15 always `OUTPUT_HI+0`, i.e. the high nibble
is dropped by construction; carried bytes 2-3 route through the
`ax_hibyte_clear_allstep` zero-default.  The spec: **carry the previous
byte-1 row's OUTPUT nibbles** (the canonical full-precision representation
the producing step already writes) instead of the 16-value H-band one-hot —
(1) L13 head: two new `OB1_{LO,HI}_PREV_STEP` bands (16 cells each)
V/O-copied from the previous byte-1 row's `OUTPUT_{LO,HI}+0..15`; (2) L25:
32 nibble-relay rules `OB1_*_PREV_STEP+j → OUTPUT_*+j` with the same gate
signature as `b1_to_output_v{v}` (IS_BYTE + ADDR_B1_HI+8 + ADDR_B0_LO+5 +
the lit one-hot as hard discriminator + marker blockers + the
AX_CARRY_OVERFLOW kill) — generalizing 16 → 256 values with 32 units, no
256-row table; (3) retire the 16 `b1_to_output_v{v}` rules in the same
rebake (single-wave coordinated sweep, not stacked); (4) bytes 2-3
(`ax_hibyte_clear_allstep`) are the same class and optional second-wave
scope — the IMM corpus (max 9999 < 0x10000) does not need them; (5) NOT
off-golden: new state_dict hash → flag-gated first, the shared-OUTPUT-band
lint (`lint_cross_op_ffn`), `flag_regression_gate`, golden re-pin, and a
re-probe of the AX_CARRY band-pass kill margins (measured on the 0..15
band) at the widened value domain.  Expected effect on the suite: **zero
verdict flips** (FX8-d — the 11 already pass); the fix closes the
oracle-arbitrated differential class for hand-written programs that carry a
≥ 0x1000 AX across steps.

## 7. Blockers (honest)

1. **Oracle trust is W-O's subject** (stated in the brief): T1-e's
   interpreter column and the DraftVM column are trusted here.  The
   triangle result (real == interpreter ≠ oracle on the IMM sign edge)
   shows the two oracles can DISAGREE — resolving which oracle is right is
   W-O + a semantics decision, not W-1096's.
2. **The imperative composite/tail surface (8,515 FFN rows + runtime
   attention fragments)** cannot be declaration-exhausted without either
   per-module fragment proofs (phase 3 tooling) or IR migration (a build
   change — forbidden this wave).  Phase 1 additionally attributes the
   JMP/BNZ-gated slice of it (143/68 rules, the L21 tail wrappers) per-op.
3. **The JMP semantics fork + production desync (phase 1; root-caused
   phase 2)** — the model's JMP wiring is proven exact, but the machine
   fails production full_trace on every taken JMP (both immediate forms,
   incl. a corpus loop).  **P2-h closed the desync**: the AX byte-0 lane
   (L20 `jmp_ax_preserve` relays a ~zero staged AX; the initial-PC
   constant wins the decode).  Reconciling the compiler's index-form
   convention with the model's byte-form copy AND staging the held AX at
   taken-JMP steps is fix-fleet scope; W-1096 records witnesses + the
   attribution.
4. **The phase-2 semantics classes (§4b)** — LI/SC byte-0 nibble
   truncation, the phantom-value CAM match, the JSR/LEV RA fork
   (target+8), the initial-frame PC bake, the LEA negative-offset bytes,
   and the tail AX residue class are all inside the 1096 weights (fixes
   re-pin the golden hash — forbidden in a read-only wave).
5. **The phase-3 findings (§4c)** — the MUL NaN (an L21 tail-wrapper
   rebake), the producing-step byte-0 lag, the ALU result byte-1/2/3
   re-emission classes, DIV/MOD b=0, and the cmp signed/unsigned oracle
   fork are all inside the 1096 weights / the oracle (same rule).
6. **The phase-4 findings (§4d)** — the io_putchar pinned-band collision
   (fix = unit repin → rebake), GETCHAR's absent read side (fix = the V9
   phase-2 bake chain), the POP byte-0 drop, and the ≥2-byte stdin-block
   resumption failure are all inside the 1096 weights / the unbaked V9
   surface (same rule: any fix re-pins the golden hash).
7. **The FaithfulInterpreter gap on no-JSR LEV frames** (`ent_lev_no_jsr`,
   47 positions, §4b) and the MUL NaN family (§4c — the real side
   NaNs, the interpreter stays finite) — the only interpreter≠model
   divergence classes in five tranches; W-O scope.
8. **`174ece66` not re-derived** (only the tip and `16940bec` were); a
   future session can bisect it if the middle golden matters.
9. **The step induction is stated, not mechanized** — same status as
   W-A5; the random-program differential landed its phase-1 (P1-e: 24
   seeded programs), phase-2 (P2-f: 24 more), phase-3 (P3-g: 24 more,
   ALU mixes), and phase-4 (P4-g: 33 I/O batteries) forms but the
   induction itself is future work.
10. **No GPU this wave** — nothing here needed one; the 1096-suite-scale
   batteries of later phases will want the validated CPU verdict runner
   (~85 s/program; the P2-g battery of 22 programs took ~50 min CPU) or a
   GPU tripwire.

## 8. Reproduce

```bash
# one-time: extract the golden source read-only (~19 MB).  NOTE: run from a
# repo root where neural_vm lives under c4_release/ (the archive paths carry
# the c4_release/ prefix — strip it into the target).
mkdir -p /tmp/vm1096_golden_p3/c4_release && cd <repo-root>
git archive hf-release-consolidated c4_release/neural_vm c4_release/src \
  c4_release/tools c4_release/tests | tar -x -C /tmp/vm1096_golden_p3/c4_release --strip-components=1
touch /tmp/vm1096_golden_p3/c4_release/__init__.py

cd c4_release
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/build_wiring_map.py        # ~3 min, 2.6 GB
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/proof_tranche1.py           # ~9 min, 2.7 GB (stages: VM1096_STAGE=t1e reruns only the differential)
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/proof_phase1.py             # ~45 min, 2.3 GB (fresh-extraction root below)
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/fx8_immb.py                 # ~2 min, 2.6 GB (the FX-8 IMM-B closure, §6)
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/proof_phase2.py             # stages: wiring ~1 min | snap ~2 min | cam ~3 min | t1e ~17 min | production+P2-h ~50 min; all < 2.9 GB
VM1096_GOLDEN_ROOT=/tmp/vm1096_golden_p3 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/proof_phase3.py  # stages: wiring ~4 min | composite ~4 min | snap ~4 min | corpus ~3 min | t1e ~2-6 h (322+24 programs, load-dependent) | production ~30-60 min; all < 3.1 GB
VM1096_GOLDEN_ROOT=/tmp/vm1096_golden_p4 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/proof_phase4.py  # stages: wiring ~35 s | t1e+ablation ~2.5 min | corpus ~2 min | production ~10-20 min; all < 2.7 GB (fresh extraction /tmp/vm1096_golden_p4, same archive command)
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/anchor_golden_hash.py        # 1c04c3fd (tip)
# anchor_golden_hash_e50521f3.py needs the 16940bec extraction in /tmp/vm1096_e505 (see its header)
```

Environment: torch CPU, `PYTHONHASHSEED=0`, golden tree via
`VM1096_GOLDEN_ROOT` (tranche 1 default `/tmp/vm1096_golden`; phase 1 used
`/tmp/vm1096_golden_p1`; phase 2 used `/tmp/vm1096_golden_p2`; phase 3
used the fresh `/tmp/vm1096_golden_p3`; phase 4 used the fresh
`/tmp/vm1096_golden_p4`).
All artifacts:
`analysis/interp_vm1096/results/{wiring_map.json, tranche1.json,
phase1.json, phase2.json, phase3.json, phase4.json, fx8_immb.json}`.
