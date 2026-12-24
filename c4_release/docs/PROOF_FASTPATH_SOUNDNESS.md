# PROOF_FASTPATH_SOUNDNESS — speculate-and-verify, own-forward self-emulation, verdict authorities

*[draft — AI-written, pending review]*

Branch `proof/fastpath-soundness` (worktree `.claude/worktrees/proof-fastpath-soundness`).
Artifacts are in `c4_release/analysis/proof_fastpath/`. Queue verdicts are in
`~/c4_runs/proof_queue/done/<id>.json`. A claim is **PROVEN** below only when a queue
verdict says PROVEN. Anything still waiting in the queue is marked **queued**. Sampled
checks are **BATTERY**.

## 0. Summary

| # | statement | method | status | queue id |
|---|---|---|---|---|
| S1 | The shipped tier-2 acceptance rule (`verify_pack`: lane (pc,AX,SP,BP) == draft at every step) is sound against an arbitrary draft | concrete counterexamples, CPU, stock `step()` | **REFUTED**: 6 adversarial drafts are accepted with 0 divergences | `fastpath-adversarial` (queue verdict REFUTED, 85 s) |
| S2 | A checkpoint verifier that enforces C0 (boot) + C1 (per-step registers) + C2 (seam registers) + C3 (seam memory) accepts only the serial trace, and its accepted prefix equals the serial prefix. Every proper subset of {C0, C2, C3} **added to C1**, including the shipped C1-only rule, is unsound (the search always keeps C1; subsets without C1 were not searched). The model covers C0–C3 only: C4–C7 are in neither solver model (`fastpath-control-z3`: C0–C3; `mirror-c1prime-control-z3`: {C0, C1′, C3}) and are tamper-tested only (§1.2 drafts: A6→C4, A4→C5, A5b→C6; Doom soundness gates: `C4_io_error`, `C7_shape`) | Z3: unbounded induction with uninterpreted F, plus BMC over all F on 64 states, K≤4, S≤4 | **PROVEN** | `fastpath-control-z3` |
| S3 | Lane step == serial step: DeviceLog == map semantics (R1), SHL/SHR copy == shipped (R2), no host data-dependent control flow (R5) | EXH on a small scope + Z3 + AST scan | **PROVEN** (R1 on its stated scope) | `fastpath-lane-refines` (queue verdict PROVEN, 319 s; R4 memo + R3 2^26 stride sample also 0 bad, BATTERY) |
| S4 | The tier-2 `_recip` copy is bit-identical to the shipped `reciprocal_logsink_batched` for all 2^32 divisors | EXH in 16 disjoint shards | **PROVEN**: all 16 shards PROVEN, 0 mismatches over all 2^32 divisors | `fastpath-recip-shard-{00..15}of16` |
| S5 | The own-forward emulator C is an op-by-op transcription of the fp64 package step for 25 opcodes, with DIV/MOD restricted to divisor ≤ 32768 (exact ranges in §2) | Z3 translation validation of the whole generated source | **PROVEN** | `fastpath-ownforward-tv` (queue verdict PROVEN, 120 s) |
| S6 | The own-forward emulator equals the machine on every program | concrete runs of the unchanged gate | **REFUTED** for SHR of a negative operand, for SHL with count ≥ 2^31 and for MOD with divisor > 32768 (70000 % 40000 gives 161072), all three reproduced on the machine; positive-SHR control equal | `fastpath-ownforward-cex` (queue verdict REFUTED, 767 s) |
| S7 | The sound rule `tier2_sound.sound_verify` (C0–C7) rejects every adversarial draft, and its accepted prefix equals the stock serial prefix | 9 concrete drafts | BATTERY (not a proof; the proof is S2 + S3/S4 + §1.4) | part of `fastpath-adversarial` |

## 1. Speculate-and-verify (tier-2, `analysis/specdecode/tier2_core.py`)

### 1.1 What the verifier recomputes and what it takes from the draft

The line numbers refer to `tier2_core.py` at `06c1a8f8`.

| quantity | source | checked? |
|---|---|---|
| Lane starting registers (pc,AX,SP,BP) of segment i | draft checkpoint `cps[i][:4]` (`SegmentPack.add_program` l.460; seeded at l.523) | **no**: no comparison with the previous lane's end state, and `cps[0]` is never compared with boot |
| Lane starting memory | draft checkpoint `cps[i][4]` becomes the DeviceLog base table (l.463, `DeviceLog.read` l.233-246) | **no**: `memcheck` (l.542-556) is opt-in and only a diagnostic. It runs after `acc` is counted (l.535) and is not part of the return value that gates acceptance |
| Reads within a segment | the lane's own write log, else the draft base table | log part: model-computed; base part: **draft-trusted** |
| Registers after each step | lane computes them (`Fp64Adapter.step_body` l.349-373) and compares them with the draft (l.531-541) | **yes** (C1) |
| Halt claim, I/O-free claim | `dr.halted` and `dr.io` from the draft; `run_tier2.py:228` filters on them | **no**: these are the draft's own flags |
| Op set | lanes execute I/O ops (OPEN/READ/CLOS/PRTF) as the datapath's no-op candidate. The serial `FullISACleverVM.step` (`vm_fullisa.py:576`) intercepts them | **no** |
| Address range | the lane compares raw float addresses. The shipped CAM masks addresses mod 2^32 | **no** |

**Answer to "are memory reads still draft-trusted in tier-2?"** Partly. A read inside a
segment of an address written earlier in that segment is computed by the model. A read
of any address the segment has not written comes from the draft's checkpoint memory,
and nothing ties that memory to the previous lane's writes. The registers at each
segment boundary are draft-trusted in the same way.

### 1.2 Counterexamples (run on CPU against the stock shipped `step()`, B=1, from boot)

`spec_adversarial.py` checks every row against the stock machine, `results_spec_adversarial.json`:

| case | hole | verify_pack | draft vs serial | sound_verify |
|---|---|---|---|---|
| A1 wrong store, read in a later segment | H1 seam memory | accepts 323/323, div 0 | final AX 6 vs serial 5 (step 321) | rejects at C3, prefix 16 |
| A2 AX += 0x100 at a seam | H2 seam registers | 51/51, div 0 | wrong from step 16 | C2, prefix 16 |
| A3 boot SP/BP − 64 | H3 boot | 323/323 | wrong from step 0 | C0, prefix 0 |
| A4 halt claimed after 2K steps | H4 halt | 32/32 | serial has not halted | C5 |
| A5b `ADJ -1` non-canonical SP; draft mimics the lane | H5 range | 6/6 | wrong at step 4 | C6, prefix 1 |
| A6 `printf` executed as a no-op | H6 I/O | 19/19 | wrong from step 10 | C4, prefix 10 |
| controls A0 (honest), A1b (same-segment), A5a (honest, non-canonical) | — | A0 accepted; A1b and A5a rejected (A5a is a false alarm: completeness, not soundness) | — | correct prefix |

A1b shows the in-segment read path is model-computed: the same bad store is caught when
the load is in the same segment.

The honest `machine_draft` does not produce H1–H6. Soundness of the shipped pipeline
therefore depends on trusting the draft. "machine_draft == serial machine" is BATTERY:
84,908 steps of the corpus.

### 1.3 The transition system (S2, `spec_control_z3.py`)

- **State:** s = (reg, mem). F is any deterministic step function (uninterpreted). The serial run is s₀ = boot, s_{t+1} = F(s_t).
- **Draft:** d_t and checkpoints cp_i = (creg_i, cmem_i), all untrusted.
- **Lanes:** l_{i,0} = cp_i and l_{i,j+1} = F(l_{i,j}). Lanes are independent of each other, so batching and pipelining order do not matter (the code argument is in §1.4).
- **Lemma A** (unsat): within a segment, lane = serial is preserved by a step.
- **Lemma B** (unsat with C1+C2+C3): at a seam, the next lane starts on the serial state. Without C2 or without C3, Z3 finds a model (sat).
- **Lemma C:** lane = serial together with C1 implies the draft equals the serial registers.
- **Base:** C0.
- **Theorem S** composes these by induction on t, which is a one-line composition. The bounded model check independently confirms it for K≤4, S≤4 over **all** F on 64 states, and the prefix form "checks hold for the first m segments ⇒ the first mK draft states are serial" for m ≤ S.
- **Result:** **PROVEN** (`fastpath-control-z3`). For C1 alone and every partial subset of {C0, C2, C3} added to C1, Z3 returns sat for every bound, so the shipped rule is unsound even in the abstract. The subset search always keeps C1 (`spec_control_z3.py`: `checks = ("C1",) + sub`); subsets without C1 were not searched. The model has C0–C3 only: C4–C7 are in neither solver model (nor in `mirror-c1prime-control-z3`, which covers {C0, C1′, C3}); they are exercised by the concrete drafts of §1.2 (A6→C4, A4→C5, A5b→C6) and the Doom soundness gates' tampers (`C4_io_error`, `C7_shape`) only.

### 1.4 Why the lane F is the serial F (refinement), and on which domain

The serial `FullISACleverVM.step` (vm_fullisa.py:576-604) is an I/O intercept followed by
`CleverVM.step` (vm_runtime.py:338-371). `Fp64Adapter.step_body` (tier2_core.py:349-373)
is a statement-by-statement copy of `CleverVM.step`. It calls the same `code.fetch`,
`one_hot_opcode`, `_step_candidates` and `commit_onehot` with the same `alive`/halt
logic, writes registers in place with `copy_` instead of rebinding them, and adds
`mem.begin_step()` (which only clears the memo). It differs from the serial step in
exactly these places:

1. **Memory object:** a DeviceLog replaces the sorted CAM. R1: the real DeviceLog equals map semantics, checked exhaustively on K=4, addresses {0,4,8}, values {1,2}, all 2401 write sequences × 37 base tables, and the write beyond K is dropped. *Assumption, not machine-checked:* the code only compares addresses for equality, so this small scope stands in for the full domain. The write-count bound is K per lane by construction. **PROVEN on that scope** (`fastpath-lane-refines`).
2. **Shift-family copy:** R2, Z3: equal to the shipped function for all 32-bit v and n, with every node fp64-exact. **PROVEN** (`fastpath-lane-refines`).
3. **Reciprocal copy:** R3 / S4, all 2^32 divisors. **PROVEN** (16/16 shards).
4. **Read memo keyed on `id(q)`:** R4, an instrumented run of 541 steps with 0 bad hits. **BATTERY.** It is sound if no query tensor is freed and its id reused within one step. That is not proven.
5. **I/O ops:** not lane-executable. This is check C4.
6. **Address canonicality:** the lane must keep SP/BP integral in [0, 2^32−8) and write addresses in [0, 2^32), because outside that range the CAM's mod-2^32 masking differs from the raw float log (A5a/A5b). This is check C6.

`sound_verify` adds C0, C2, C3, C4, C5, C6 and C7 (segment shape). Under C4 and C6 the
remaining differences are items 1–4. With S3 and S4 PROVEN, and R1's small-scope →
general step accepted, Theorem S gives: **every step accepted by `sound_verify` equals
the stock serial fp64 machine.** That holds against an arbitrary draft, up to the R4
memo assumption. B-lane batching is safe because every tensor op in `step_body` and
DeviceLog is column-wise over B. R1 checks 88,837 lanes jointly.

The fp32 adapter (`tier2_fp32.py`) is not covered by S3 or S4. It is BATTERY only:
84,908/84,908 corpus steps.

**Proposed fix (not applied to tier2_core):** make `tier2_sound.sound_verify` the
acceptance rule in `run_tier2.py`, or fold C0/C2/C3/C4/C6 into `verify_pack`. C2 and C3
are cheap: one comparison per segment, plus the memcheck the corpus already runs at
about 50% throughput cost.

## 2. Own-forward self-emulation (`c4_min/ownforward/gen_emulator.py`)

`ownforward_tv.py` executes the package's own `_step_candidates` and `fp_mask` symbolically
through a torch shim, using exact integers with float constants entered verbatim. It
parses the **whole** generated C source with a parser for exactly that dialect; any
construct it does not recognise aborts the check. It then proves per-opcode equality
with Z3.

| item | result |
|---|---|
| T0b C operator → opcode table == compile_c | ✅ |
| T1 embedded code table == program, boot registers, empty log (7 programs; the step text is identical across programs, sha `ca567c3cb98f`) | ✅ |
| T2/T4 next (pc,sp,bp,ax) and write (act,addr,val), mod 2^32; log append, nlog, halt flag, trace row | ✅ for ADD ADJ BNZ BZ ENT EQ GE GT HALT IMM JMP JSR LC LE LEA LEV LI LT MUL NE NOP PSH SC SI SUB |
| DIV/MOD | wiring ✅; `divmod()` correct for divisor in [0, 32768] (32-iteration invariant, Z3) and **wrong** beyond. Z3 counterexample v=4109064068, d=3547106304; 70000 % 40000 gives 161072 |
| SHL | equal for count < 2^31; **counterexample** at count ≥ 2^31 (`5 << -1`: machine 0, emulator 5) |
| SHR | equal for operand < 2^31, and for count 0 or 32 ≤ count < 2^31; **counterexamples** for a negative operand with 1 ≤ count ≤ 31 (`-8 >> 1`: machine 0xFFFFFFFC, emulator 0x7FFFFFFC) and for count ≥ 2^31 |
| AND OR XOR, OPEN READ CLOS PRTF, MALC FREE MSET MCMP | outside the emulator's op set (they commit zeros) |
| T3 camread == latest active matching row, else 0, for any log length ≤ 4095 | ✅ |
| T5 every arithmetic node of the machine term is fp64-exact (78 nodes, 2 pow side-conditions) | ✅ |
| T6 next AX and stored values stay in [0, 2^32); wact ∈ {0,1} | ✅ |
| negative controls (4 mutated emulators) | all rejected ✅ |
| fp32 generator | emits byte-identical text. Its limb machine side is **not** traced |

**Ranges where C arithmetic equals the float forward exactly** (T5 + T6): PC ∈ [0, 2^31),
SP and BP ∈ (−2^52, 2^52), AX, imm and every memory read ∈ [0, 2^32), shift exponents
within 0..64. On this domain every intermediate of the package forward is an integer of
magnitude < 2^53, or such an integer times a power of two. Each IEEE operation is
therefore exact, and the float forward equals the integer term the C computes mod 2^32.

The machine's MUL/DIV/MOD/bitwise cells are replaced by their specification. That
specification is proven of the shipped cells in INTERP_DEPLOYED_PROOF (coverage A5),
which is an assumption of S5. The check also assumes that c4-on-machine executes the
emulator's C with `compile_c`'s semantics, which is the operator table T0b.

**Defects:** emulator SHR/SHL (`shr()`/`shl()`), and `divmod()` for divisors above 2^15.
These were never exercised by the battery (6/6). Proposed fixes, not applied:
- SHR: sign-extend through `v - 2^32` when v ≥ 2^31.
- SHL and SHR: saturate the count with an unsigned compare (`n >= 32`) instead of a signed one.
- `divmod()`: keep the remainder in 33 bits, or compare the divisor halves without assuming `dhi == 0`.

## 3. Verdict authorities (what the gates trust)

| tool | role | equal to the neural forward? |
|---|---|---|
| `c4vm_minflop/abi.py:92` `ref_trace_compiler_abi` (`reference_run_c`) | exit/stdout oracle for test_corpus, test_selfemu, spec-decode program gating | BATTERY (W-O oracle-vs-anchor, 1,112 cases with 0 divergences after fixes; 1096 corpus) |
| fp64 `Fp64WholeFullISAVM` / fp32 `Fp32LimbFullISAVM` (`run_c`) | the machines themselves; serial truth for tier-2 | per-op PROVEN (INTERP_DEPLOYED_PROOF EXH+Z3; INTERP_FP32LIMB_PROOF). The whole-trace induction is not mechanised. No check found that the vendored package equals the proved `examples/` revision |
| `tier2_core.machine_draft` + `verify_pack` | per-step trace claim 84,908/84,908 | BATTERY; the rule is **unsound** against an arbitrary draft (§1). `sound_verify` + S2 give a proof modulo R4 (memo, BATTERY) and R1's small-scope generalisation |
| stock `step()` lockstep (`*_stock` rows) | second authority | BATTERY 1096/1096 + per-op proofs |
| c4vm32 bridge (`bridge_c4vm32.py`) | ABI-iso state equality | BATTERY 1096; known semantic forks (signed DIV/MOD, `&63` shifts) not exercised |
| own-forward emulator gate | real trace is the authority | the emulator is S5-PROVEN only on the stated op subset; S6 refuted |
| 0.5B `byte_memory_oracle_divmod.py` (`ref_steps`) | frame oracle for the 0.5B smoke/slow tests and the 88/88 battery | **neither**: only literal-answer unit tests |
| Doom `c4vm32.C4VM32` (out of repo) / `bytecam.FlatM3` / title SHA gate | Doom lockstep | BATTERY (title run; DRAWPATCH fold 765,216/765,216 vs gcc) |
| 1096-VM `decl_verifier`, `FaithfulInterpreter`/`IRBlockForward`, `run_1096_canonical` | retired golden model only | BATTERY (1,680 positions); IR lowering per-constructor EXH |
| fp32 self-host `compiler32.compile_c` | byte-identical bytecode | single-program check; no proof |

## 4. Rerun

```
cd c4_release
OMP_NUM_THREADS=2 PYTHONHASHSEED=0 python3 analysis/proof_fastpath/spec_control_z3.py          # S2, 2 s
OMP_NUM_THREADS=2 PYTHONHASHSEED=0 python3 analysis/proof_fastpath/spec_adversarial.py         # S1/S7, 45 s
OMP_NUM_THREADS=2 python3 analysis/proof_fastpath/spec_lane_refines.py                         # S3 (+R4, R3 sample)
OMP_NUM_THREADS=2 python3 analysis/proof_fastpath/spec_lane_refines.py --recip-shard i/16      # S4 shard i
OMP_NUM_THREADS=2 python3 analysis/proof_fastpath/ownforward_tv.py                             # S5, 1 min
OMP_NUM_THREADS=1 python3 analysis/proof_fastpath/ownforward_counterexamples.py                # S6, ~25 min
```

Torch jobs need an address-space limit of at least 6 GB. Under `prlimit --as` at 3–4 GB,
`import torch` fails to map libtorch.

## 5. Proposed rows (do not edit the shared files from this branch)

INTERP_PROOF_COVERAGE.md, new section "Fast paths":

| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| tier-2 verify_pack soundness vs arbitrary draft | ❌ REFUTED (6 adversarial drafts accepted; spec_adversarial.py) | ➖ | ➖ | ✅ C1-only rule sat | ❌ |
| checkpoint verifier C0+C1+C2+C3 ⇒ accepted prefix = serial prefix | ✅ BMC all F, 64 states, K,S≤4 | ➖ | ➖ | ✅ unbounded induction (spec_control_z3.py) | ❌ |
| tier-2 lane step == serial step (DeviceLog, shift copy, recip copy, memo) | ✅ R1 small-scope; ✅ R3 all 2^32 (16 shards) | ➖ | ➖ | ✅ R2 | ❌; R4 memo 🟡 battery |
| own-forward emulator == fp64 step | ➖ | ➖ | ➖ | ✅ 25 ops + DIV/MOD (d≤32768) (`fastpath-ownforward-tv`); ❌ SHL/SHR/DIV-MOD(d>32768) REFUTED | ❌ |

FEATURE_MATRIX "Proofs" row, append to the fp64 cell: "spec-decode: checkpoint-verifier
control logic Z3-proven (C0–C3 needed; the shipped C1-only rule is unsound, with
counterexamples); own-forward emulator Z3-validated for 25 ops, with SHL/SHR/large-divisor
DIV/MOD defects found."
