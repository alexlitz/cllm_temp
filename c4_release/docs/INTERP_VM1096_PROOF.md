# INTERP_VM1096_PROOF — W-1096: the wiring-proof layer for the FULL 1096-VM (scoping + tranche 1 + phases 1-2)

Artifacts: `analysis/interp_vm1096/` — `build_wiring_map.py` (the scoping
map generator → `results/wiring_map.json`), `proof_tranche1.py` (the
first-tranche prover → `results/tranche1.json`), `proof_phase1.py`
(phase 1 → `results/phase1.json`), `proof_phase2.py` (phase 2 →
`results/phase2.json`),
`anchor_golden_hash.py` / `anchor_golden_hash_e50521f3.py` (the golden-hash
reproducers).  This doc is the wiring map, the per-op cost estimate, the
tranche-1 verdicts, the phase-1 verdicts (JMP + BNZ + the IMM disposition),
the phase-2 verdicts (the attention-mediated ops + the JMP root-cause),
the phased plan, and the blockers — the deliverable that
outlives the session.  **Wave W-1096 is explicitly multi-session**; this is
the foundation + three tranches, honestly bounded.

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
| neural ISA | **35 opcodes** (the `OPCODE_FLAGS` lanes: LEA…EXIT, NOP, PUTCHAR, GETCHAR); the rest of the `Opcode` enum is the host-boundary syscall tail |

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
failures).**  10 of the 35 neural opcodes are NEVER emitted by the 1096
corpus's compiler path (BNZ, LC, SC, OR, XOR, AND, GE, SHL, SHR, PUTCHAR,
GETCHAR — 11 counting BNZ's zero count as compiler-emitted-never): their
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
* **Phase 3 — ALU rule-family ops (Tier C), ~3–6 sessions.**  cmp family
  (EQ/NE/LT/GT/LE/GE — the L14 comparator bands), ADD/SUB (byte adder +
  carry chains — interp_proof L2/L3/L11 cite directly), OR/XOR/AND (per-bit
  product cells — L6 cites), SHL/SHR (the L17 2,048-rule shift tables),
  MUL (the L15/L16 schoolbook passes — the biggest single object at 8,715
  rules), DIV/MOD (lookup mode's tables + the composite `FlattenedDivMod`
  wrapper: the arithmetic itself is already proven at the cell level in
  W-A5/W-A6/L9/L10 — the gap is the WRAPPING rules and the imperative
  composite units from T1-b's undeclared surface).
* **Phase 4 — composition + induction.**  Cross-op band-composition
  lemmas (the shared OUTPUT/ALU/STACK0 bands — the authoring-side
  counterparts are `lint_cross_op_ffn.py`/`lint_cross_op_attention.py`,
  but PROOF-side composition needs its own machinery), the stated
  per-step induction (W-A5 §3 form), and the I/O boundary (PUTCHAR/
  GETCHAR protocol + the syscall tail) which stays battery-only exactly
  as in W-A5 §4/§5.

### Cumulative op coverage (tranche 1 + phases 1-2) — 16 / 35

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
| remaining 19 neural opcodes | D0 inherited (T1-c, all 256 bytes) | — | — | — | — | — | phases 3–4 |

("production full_trace" = `FaithfulAutoregressiveRunner`, the validated
CPU form of the 1096 criterion; per-program rows live in
`results/phase1.json` `P1g_production_full_trace` and
`results/phase2.json` `P2g_production_full_trace`.  The oracle-tape
differential is T1-e's teacher-forced construction — interpreter ==
model at EVERY position for every program in all three tranches except
the recorded gaps `ent_lev_no_jsr` (47 positions) and the `rand_17`
single-position tie-flip, §4b.)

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
5. **The FaithfulInterpreter gap on no-JSR LEV frames** (`ent_lev_no_jsr`,
   47 positions, §4b) — the only interpreter≠model divergence in three
   tranches; W-O scope.
6. **`174ece66` not re-derived** (only the tip and `16940bec` were); a
   future session can bisect it if the middle golden matters.
7. **The step induction is stated, not mechanized** — same status as
   W-A5; the random-program differential landed its phase-1 (P1-e: 24
   seeded programs) and phase-2 (P2-f: 24 more) forms but the induction
   itself is phase 4.
8. **No GPU this wave** — nothing here needed one; the 1096-suite-scale
   batteries of later phases will want the validated CPU verdict runner
   (~85 s/program; the P2-g battery of 22 programs took ~50 min CPU) or a
   GPU tripwire.

## 8. Reproduce

```bash
# one-time: extract the golden source read-only (~19 MB).  NOTE: run from a
# repo root where neural_vm lives under c4_release/ (the archive paths carry
# the c4_release/ prefix — strip it into the target).
mkdir -p /tmp/vm1096_golden_p2/c4_release && cd <repo-root>
git archive hf-release-consolidated c4_release/neural_vm c4_release/src \
  c4_release/tools c4_release/tests | tar -x -C /tmp/vm1096_golden_p2/c4_release --strip-components=1
touch /tmp/vm1096_golden_p2/c4_release/__init__.py

cd c4_release
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/build_wiring_map.py        # ~3 min, 2.6 GB
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/proof_tranche1.py           # ~9 min, 2.7 GB (stages: VM1096_STAGE=t1e reruns only the differential)
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/proof_phase1.py             # ~45 min, 2.3 GB (fresh-extraction root below)
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/fx8_immb.py                 # ~2 min, 2.6 GB (the FX-8 IMM-B closure, §6)
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/proof_phase2.py             # stages: wiring ~1 min | snap ~2 min | cam ~3 min | t1e ~17 min | production+P2-h ~50 min; all < 2.9 GB
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/anchor_golden_hash.py        # 1c04c3fd (tip)
# anchor_golden_hash_e50521f3.py needs the 16940bec extraction in /tmp/vm1096_e505 (see its header)
```

Environment: torch CPU, `PYTHONHASHSEED=0`, golden tree via
`VM1096_GOLDEN_ROOT` (tranche 1 default `/tmp/vm1096_golden`; phase 1 used
`/tmp/vm1096_golden_p1`; phase 2 used the fresh `/tmp/vm1096_golden_p2`).
All artifacts:
`analysis/interp_vm1096/results/{wiring_map.json, tranche1.json,
phase1.json, fx8_immb.json}`.
phase1.json, phase2.json}`.
