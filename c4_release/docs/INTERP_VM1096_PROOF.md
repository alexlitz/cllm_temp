# INTERP_VM1096_PROOF — W-1096: the wiring-proof layer for the FULL 1096-VM (scoping + tranche 1)

Artifacts: `analysis/interp_vm1096/` — `build_wiring_map.py` (the scoping
map generator → `results/wiring_map.json`), `proof_tranche1.py` (the
first-tranche prover → `results/tranche1.json`),
`anchor_golden_hash.py` / `anchor_golden_hash_e50521f3.py` (the golden-hash
reproducers).  This doc is the wiring map, the per-op cost estimate, the
tranche-1 verdicts, the phased plan, and the blockers — the deliverable that
outlives the session.  **Wave W-1096 is explicitly multi-session**; this is
the foundation + first tranche, honestly bounded.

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

## 4. Per-op proof-cost estimate + the phased plan

Cost model (W-A5-pattern units): each op = D0 (done, shared) + wiring
bijection at its layers (machinery done; ~free) + snap exhaustion
(machinery done; cost ∝ gated rules, vectorized — minutes) + step
differential batteries (cheap) + the op-specific hard part: semantic
composition lemmas over the operand domain and/or attention-side lemmas.
New machinery needed per tier:

* **Phase 1 — pure-wiring ops (Tier A), ~1–2 sessions.**  BZ/BNZ (done
  this tranche for BZ), JMP, NOP/EXIT/PSH (done), IMM (done except the
  sign edge — either prove the zero-extension IS the machine's spec
  against `c4_min/isa.py`'s authoritative semantics, or record it as a
  machine bug for the fix fleet; W-1096 does not fix).  All reuse T1
  machinery as-is.
* **Phase 2 — attention-mediated ops (Tier B), ~2–4 sessions, NEW
  machinery: attention-head exhaustion.**  LI/LC/SI/SC (the L7/L15 memory
  CAM: per-head Q/K/V/O write-support + CAM select exhaustion over the
  address×value domain — partial cover exists in W-C's latest-wins Z3 +
  the honest sorted-KV equivalence), LEA/ADJ (byte arithmetic through the
  L9/L10 bands), JSR/ENT/LEV (frame chains, model-level
  `function_call_weights` heads).  This is the wave's main new build.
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

## 5. Blockers (honest)

1. **Oracle trust is W-O's subject** (stated in the brief): T1-e's
   interpreter column and the DraftVM column are trusted here.  The
   triangle result (real == interpreter ≠ oracle on the IMM sign edge)
   shows the two oracles can DISAGREE — resolving which oracle is right is
   W-O + a semantics decision, not W-1096's.
2. **The imperative composite/tail surface (8,515 FFN rows + runtime
   attention fragments)** cannot be declaration-exhausted without either
   per-module fragment proofs (phase 3 tooling) or IR migration (a build
   change — forbidden this wave).
3. **`174ece66` not re-derived** (only the tip and `16940bec` were); a
   future session can bisect it if the middle golden matters.
4. **The step induction is stated, not mechanized** — same status as
   W-A5; the random-program differential (W-A5's W7) is phase-4 work
   (needs the CPU `cpu_full_trace`-style battery over the tranche ops).
5. **No GPU this wave** — nothing here needed one; the 1096-suite-scale
   batteries of later phases will want the validated CPU verdict runner
   (~85 s/program) or a GPU tripwire.

## 6. Reproduce

```bash
# one-time: extract the golden source read-only (~19 MB)
mkdir -p /tmp/vm1096_golden/c4_release && cd <repo-root>
git archive hf-release-consolidated neural_vm src tools tests | tar -x -C /tmp/vm1096_golden/c4_release
touch /tmp/vm1096_golden/c4_release/__init__.py

cd c4_release
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/build_wiring_map.py        # ~3 min, 2.6 GB
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/proof_tranche1.py           # ~9 min, 2.7 GB (stages: VM1096_STAGE=t1e reruns only the differential)
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_vm1096/anchor_golden_hash.py        # 1c04c3fd (tip)
# anchor_golden_hash_e50521f3.py needs the 16940bec extraction in /tmp/vm1096_e505 (see its header)
```

Environment: torch CPU, `PYTHONHASHSEED=0`, golden tree via
`VM1096_GOLDEN_ROOT` (default `/tmp/vm1096_golden`).  All artifacts:
`analysis/interp_vm1096/results/{wiring_map.json, tranche1.json}`.
