# Composed-step proof for the min-param machines (llmvm-fp64, llmvm-fp32)

*[draft — AI-written, pending review]*

Branch `proof/minparam-composed-step`. Code: `c4_release/analysis/proof_minparam_step/`.
Packages: `hf_release/c4-vm-minflop` (fp64, `Fp64WholeFullISAVM`, last package commit
`a28384f7`) and `.claude/worktrees/pkg-fp32/hf_release/c4-vm-minflop-fp32` (fp32,
`Fp32LimbFullISAVM`, last package commit `218b8934`). Queue verdicts:
`~/c4_runs/proof_queue/done/minparam-*.json`. Status words: **PROVEN** = a queue
verdict or a completed run says PROVEN on the stated domain; **queued** = submitted,
no verdict yet; **BOUNDED** = exhaustive over a finite sub-domain only; **BATTERY** =
sampled evidence.

## 1. The step theorem

For machine X in {fp64, fp32}, opcode `op` in 0..39 except 34..37, every immediate
`imm` in [-2^31, 2^32) (branch immediates JMP/JSR/BZ/BNZ: `imm >= 0`), every abstract
state satisfying the invariant I_X, and both control bits (`0 <= PC < n` or not;
halted or not):

* one call of the SHIPPED `step()` commutes with one iteration of the SHIPPED
  reference loop body (`abi.ref_trace_compiler_abi`, AST-extracted, not
  transcribed) under alpha = (registers mod 2^32, memory as a function Z -> [0,2^32)):
  PC, AX, SP mod 2^32, BP mod 2^32, the halted flag, and the (at most one) memory
  write (key mod 2^32, value) are equal; for I/O ops (OPEN/READ/CLOS/PRTF) the
  request handed to the file runner (kind + every argument) and the register commit
  are equal, for argument counts 0..`max_argc`;
* every floating-point operation on the path is exact (its exact real result is
  representable: |mantissa| <= 2^53 resp. 2^24), discharged per operation by Z3;
* out-of-range or halted: the machine is frozen (registers unchanged, no write, halted);
* I_X is preserved.

I_fp64: AX, PC in [0,2^32); |SP|,|BP| <= 2^53 - 2^35; memory values in [0,2^32).
Per step max(|SP|,|BP|) grows by at most 2^34+8 (checked). The fp64 machine does
NOT wrap SP/BP (they are congruent, not equal, to the reference's — witness X3).
I_fp32: every register half in [0,2^16); memory values in [0,2^32). Preserved
outright (the fp32 machine wraps everything).

Method (`proof_step.py`): the shipped `step` / `_step_candidates` / `_neural_step`
run on `symtorch` values (exact dyadic rationals over Z3 Ints); the only
replaced producers are the unit lemmas of section 2, each logged per case; the
reference body runs on path-forking symbolic Python ints; every feasible (machine
path, reference path) pair is checked and the union of pair conditions is checked
to cover the whole state space (`paths_cover_all_states`). Nothing is sampled.
Mutation selftest (`--selftest`): drop the 32-bit wrap, widen |SP| to 2^54, drop the
fp32 SUB borrow, unsigned-for-signed compare (pre-G3), JSR return address masked
to a byte (pre-G4) — all 5 must be rejected. (The pre-G4 mutation in the WIP
snapshot counted fp_mask calls and silently missed its site; it is now located by
source line and the test fails if the site is never reached.)

Local completed runs on this branch (2 threads): fp64, all ops, argc <= 5:
164/164 cases, 60,292 exactness obligations, 43 s; fp32 sample (PSH LT SHR MUL DIV
ADJ PRTF): 30/30; selftest 5/5 rejected. The full runs are on the queue.

### Multi-step composition and the supported step count (deliverable)

By induction on steps, the per-step theorem gives trace equality under alpha as
long as I_X holds at every step. Memory lookup is an integer-keyed CAM on both
machines (Python dict + sorted index / sorted int64 keys with in-place update), so
there is **no attention margin and no step-index arithmetic on the step path**: the
only finite horizon comes from the fp64 integer range of the unwrapped SP/BP.

* **fp32: no step bound.** I_fp32 is preserved by every step, so the theorem holds
  for every number of steps.
* **fp64: 524,285 steps from boot, for every program** = floor((2^53 - 2^35 -
  STACK_TOP) / (2^34 + 8)), STACK_TOP = 2^22. **This bound is real, not slack in
  the proof:** `ADJ -1; JMP 0` (raw ADJ imm 0xFFFFFFFF, SP += 2^34-4 per
  iteration) diverges from the reference (SP mod 2^32) first at **step 4,194,305**
  (SP_k = 2^22 + k(2^34-4) stops being a binary64 integer at k = 2,097,153).
  Witness X4 shows the divergence by injecting the exact reachable pre-state
  (1 step); the end-to-end run from boot (~4.2M steps at ~265 steps/s on this
  loaded machine) is queued as `minparam-x4-long`. Programs whose SP/BP stay in a
  bounded band (e.g. compiler output, where LEV restores SP from BP) are not
  limited, but that needs a program-class invariant this campaign did not prove.
* I/O boundary (not on the step path): the fp64 READ head is byte-exact only for
  buffers <= 65,534 bytes (Nov-13 W6, margin 0.4915; re-run in `gaps-stale-deployed-fp64pkg`).

## 2. Unit lemmas the composition cites

| Lemma | Statement (shipped code) | Method | Artifact / job | Status |
|---|---|---|---|---|
| U-MASK | fp_mask(x,2^32-1) = x mod 2^32, exact, \|x\| <= 2^53 | Z3 via code | proof_units / `minparam-units` | PROVEN (local), queued |
| U-SHIFT64 | `_shift_candidates` SHL/SHR every count | Z3 via code | same | PROVEN (local), queued |
| U-MUL64 | `mul_direct_halves` = a*b mod 2^32, all fp ops exact | Z3 via code + U-ALG | same | PROVEN (local), queued |
| U-BIT64 | `_bitwise_candidates` OR/AND/XOR | EXH per-lane + lane-independence (hand argument) | same | per-lane PROVEN; composition hand-checked |
| DIV64 | `_divmod_candidates` = (v//d, v%d), (0,0) at d=0, all v,d in [0,2^32) | EXH all 2^32-1 reciprocals + exact-rational bound + Z3 correction lemma | `div64_exh.py`, `minparam-div64-s0..7` (8 disjoint divisor shards) | queued |
| U-MUL32 / U-DIV32 / U-SHR32 / U-POW2 / U-GATE / U-ALG / U-BRIDGE | fp32 limb units | Z3 via code / EXH real torch / Z3 NIA / Z3 BV | proof_units / `minparam-units` | PROVEN (local), queued |
| U-BIT32 | `BitSerialBitwise.forward` on 16-bit halves | Z3 via code + U-GATE | `minparam-units` | queued |
| U-FETCH | `CodeCAM.fetch`, `_fetch` | code length 1..5 x boundary imms x in/out PCs | `minparam-units-bounded` | BOUNDED (+ Nov-13 W5, `gaps-stale-deployed-fp64pkg`) |
| U-CAM | latest-write-wins, ZFOD 0, key mod 2^32 | all op sequences <= 3 over 5 address classes + 20,000 random logs | `minparam-units-bounded` | BOUNDED + BATTERY; inductive invariant (index == sorted(keys) when not dirty) hand-checked |

DIV64 argument: (E) every divisor's shipped reciprocal r has |r d - 1| <= E (fp64
max + 2^-53); (B) q = round(fl(v r)) satisfies |q - v/d| <= 1/2 + 2^32 D < 1 with
D = E + 2^-53 + E 2^-53 (smoke shard: E = 1.44e-15, slack 0.5000067); (C) Z3:
from |q d - v| < d the shipped one-round ±1 correction yields q' d <= v < q' d + d
with all int64 products < 2^63 (unsat). (C) is a transcription of four lines; the
script hashes the shipped source and refuses if it changed. Only the default
`C4_OPT_MAGIC_FOLD=1` path is covered.

## 3. Staleness of the Nov-13 artifacts (`drift_check.py`)

* Source identity: every step-path package module (fp64 and fp32: vm_runtime,
  vm_fullisa, fp64_whole / fp32_limb, isa, nibble_io_position, nibble_filesys;
  partial vendors limbs, abi) equals its research source modulo the vendoring
  import rewrite. So research-source artifacts do describe the shipped code.
* `interp_deployed/results/deployed_proof{,_full}.json` (Nov-13 04:26 / 05:07) are
  **STALE**: `clever_vm_runtime.py`, `clever_vm_fullisa.py`,
  `clever_fp64_whole_runtime.py` changed afterwards (1b3b9a34, fb6859c0; the G3/G4/G5
  fixes). Re-run: the proof-coverage-gaps agent already queued the stronger form
  (Nov-13 script executed with `sys.modules` aliased to the SHIPPED package modules,
  every verdict leaf compared): `gaps-stale-deployed-fp64pkg`; I withdrew my
  duplicate (`rerun_nov13.py --which deployed`, kept on the branch as a fallback).
  The artifact mixes exhaustive parts with batteries W2b/W2e/W4/W7, so it is not a
  proof as a whole; DIV64 above replaces its W2d/W2e role for the step theorem.
* `interp_fp32limb/results/proof_limbs.json` (11:35) is fresh by commit order; its
  package re-run is `gaps-stale-limbs-fp32pkg` (same agent).

## 4. The fp64 wide-MUL defect (G5)

**Not present in the shipped package.** `Fp64WholeFullISAVM._mul_candidate` is
`mul_direct_halves` (16-bit half products, every intermediate < 2^53; U-MUL64 proves
it for all 2^64 operand pairs). MUL(0xFFFFFFFF, 0xFFFFFFFF) = 1 on the shipped
class, on the base `FullISACleverVM._mul_candidate` (the G5 fix), end to end on both
machines, and on the reference (witness X5).

## 5. Out of domain (executed witnesses, `witnesses.py`)

* X1: opcodes 34..37 (MALC/FREE/MSET/MCMP) are reference intrinsics but NOPs on
  both machines (the shipped compiler never emits them) — differ.
* X2: opcode ids >= 40: reference raises; machines zero all registers and loop.
* X6: negative branch immediates: both halt out of range, final PC -1 vs 2^32-1.
* X3: fp64 SP/BP unwrapped (congruent mod 2^32; covered by alpha).
* X4: fp64 step horizon (section 1).

## 6. Queue jobs

Per-opcode step lemmas (the GLM workers stopped without producing any, so these
are owned here): one job per machine x opcode, `minparam-op-{fp64,fp32}-<OP>` (72
jobs; `proof_step.py --machine X --ops K --max-argc 7`). Each covers, for that
opcode, all four control cases (dispatch/gating over in-range x halted), candidate
routing, register commit, memory write, the per-op fp exactness obligations
(fp64 mantissa <= 2^53; fp32 <= 2^24 and limb halves in [0,2^16)) and invariant
preservation. The composition theorem is `compose_check.py`: it requires all 72
per-op verdicts + `minparam-units` + the 8 DIV64 shards (and checks their divisor
ranges tile [1,2^32)) + the selftest to be PROVEN, then evaluates the fp64
induction horizon; PROVEN only "modulo FETCH/CAM" (bounded lemmas).

Whole-machine jobs:

`minparam-step-fp64`, `minparam-step-fp32` (all ops, I/O argc 0..7),
`minparam-step-selftest`, `minparam-units`, `minparam-units-bounded`,
`minparam-div64-s0`..`s7`, `minparam-x4-long`; cited: `gaps-stale-deployed-fp64pkg`,
`gaps-stale-limbs-fp32pkg`. Rerun any by its `cmd` in the job JSON, e.g.
`cd c4_release/analysis/proof_minparam_step && OMP_NUM_THREADS=2 python3 proof_step.py --machine fp64 --max-argc 7`.

## 7. Proposed rows (not applied to the shared files)

INTERP_PROOF_COVERAGE.md:

| Item | Method | Status | Artifact |
|---|---|---|---|
| fp64 min-param composed step (36 ops x control, \|SP\|,\|BP\| <= 2^53-2^35) | Z3 symbolic execution of shipped step vs AST-extracted reference + unit lemmas | see queue `minparam-step-fp64` | docs/PROOF_MINPARAM_COMPOSED_STEP.md |
| fp32 min-param composed step (all states, unbounded steps) | same | see queue `minparam-step-fp32` | same |
| fp64 DIV/MOD all 2^64 pairs (shipped log-sink) | EXH reciprocals + Z3 | see queue `minparam-div64-s*` | same |
| fp64 step horizon 524,285 (all programs); counterexample at step 4,194,305 | invariant arithmetic + witness | PROVEN bound / REFUTED beyond | same |
| fetch / KV-CAM latest-write | bounded EXH + hand invariant | BOUNDED | same |

FEATURE_MATRIX.md "Proofs" row, min-param columns: "per-step theorem (shipped step ==
reference, every fp op exact) by Z3 symbolic execution modulo unit lemmas; fp32
unbounded steps, fp64 first 524,285 steps (real divergence at 4,194,305 for an
adversarial program); fetch/CAM lemmas bounded-exhaustive only".
