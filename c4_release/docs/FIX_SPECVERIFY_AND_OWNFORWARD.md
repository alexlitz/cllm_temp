# FIX_SPECVERIFY_AND_OWNFORWARD — sound tier-2 acceptance by default; own-forward emulator SHL/SHR/DIV/MOD fixed

*[draft — AI-written, pending review]*

Branch `fix/specverify-sound-and-ownforward` (worktree
`.claude/worktrees/fix-specverify-ownforward`), off `minflop-canonical` with
`proof/fastpath-soundness` merged in. Fixes the two defects of
`docs/PROOF_FASTPATH_SOUNDNESS.md` (S1 and S6), and the lock-step I/O defect of
`docs/PROOF_OPTIMIZATIONS.md` O2 (branch `proof/optimizations`; §2b). No stored weights changed: every edit is
in analysis drivers, the tier-2 adapters, and the own-forward C generator.

Verdict sources: `~/c4_runs/proof_queue/done/fixsv-*.json`. Section 4 lists every
job and its status. A job still waiting in the queue when this was written is marked
**queued**.

## 1. Defect 1 — tier-2 speculate-and-verify accepted wrong drafts

### What changed

`analysis/specdecode/tier2_core.verify_pack` now uses the **sound rule by default**.
The fp64 and fp32 adapters both use it. It checks:

| check | what it ties down | where |
|---|---|---|
| C0 boot | `cps[0]` == (pc0, 0, sp0, sp0, boot memory) | host, `SegmentPack.add_program` |
| C1 step | lane (pc, AX, SP, BP) == draft at every step | device |
| C2 seam registers | `cps[s+1]` registers == segment s's last state, which C1 has already verified | host, vectorised |
| C3 seam memory | the lane's memory after segment s (seed + write log, with `DeviceLog.read` semantics) == `cps[s+1]` memory, compared as functions over base ∪ log ∪ next addresses | device (`seam_memory_equal`) |
| C4 ops | every step's pre-state PC lies in **this program's** code, and its op is one the lane executes itself (not OPEN/READ/CLOS/PRTF) | host, vectorised |
| C5 halt | a halt claim must be a fetched HALT at the last step | host |
| C6 canonical | all four lane registers are integers in [0, 2^32), with SP, BP ≤ 2^32−8; every active write address and value is canonical; checkpoint registers and memory keys are canonical. fp32: every half is an integer in [0, 65535], and the address halves are now recorded in `HalfDeviceLog` | device + host |
| C7 shape | one checkpoint per K steps | host |

A program's accepted steps are its **verified prefix**: the steps before the first
failed check. A program is accepted only if the prefix covers every step and C5 holds.
The old C1-only rule is still reachable through
`verify_pack(..., unsafe_register_only=True)` and the CLI flag
`run_tier2.py --unsafe-register-only-acceptance`. Its only use is to measure what the
checks cost. `run_tier2.py bench --measure-unsafe-baseline` runs both rules back to back
on the same pack.

Differences from the proof agent's reference `tier2_sound.sound_verify`. It is still
present and still run as a cross-check:
- C6 is stricter. AX and PC are range-checked too. fp32 non-canonical halves are caught
  at the half level. The reference maps such a half to −1 and checks range only on SP/BP.
- C4 bounds PC by the program's own code range inside the corpus mega-image, not by the
  whole image.
- C3 runs on the device. It is chunked over lanes, and the padding shared by all lanes
  in a chunk is trimmed off. The seed table of segment s+1 doubles as the
  "next checkpoint" table of segment s, so the extra memory upload is one int64 copy of
  the seed tables.

The control logic is S2 of PROOF_FASTPATH_SOUNDNESS (`fastpath-control-z3`, PROVEN):
C0+C1+C2+C3 ⇒ the accepted prefix equals the serial prefix, for any step function F.
Lane F == serial F rests on the same items as before: S3 (PROVEN), S4 (recip, sharded,
queued at the time of writing), and the R4 memo assumption (battery evidence). C4 and
C6 restrict the domain to where those hold. fp32 has no lane-refinement proof: its lane
step is a statement-for-statement copy of `Fp32LimbFullISAVM._neural_step`, which is
battery evidence, not a proof.

### Regression gate: the six adversarial drafts

`analysis/proof_fastpath/spec_adversarial.py [--machine fp64|fp32]` runs every draft
through three rules: the UNSAFE rule, the DEFAULT rule, and `tier2_sound`. The serial
truth is the stock shipped `step()` at B=1. The gate passes when the default rule
accepts none of the wrong drafts in full, its prefix is always a prefix of the serial
trace, and the honest draft A0 is accepted in full.

fp64 (`fixsv-adversarial-fp64`, **PASS**, 57 s):

| case | UNSAFE rule | DEFAULT prefix | first failed check |
|---|---|---|---|
| A0 honest | 323/323 | 323 (complete) | — |
| A1 wrong store read in a later segment | 323/323 accepted | 16 | C3 |
| A1b same, read in the same segment (control) | 321/323 | 321 | C1 |
| A2 AX += 0x100 at a seam | 51/51 accepted | 16 | C2 |
| A3 wrong boot checkpoint | 323/323 accepted | 0 | C0 |
| A4 halt claimed after 2K steps | 32/32 accepted | 32, halt not verified | C5 |
| A5a non-canonical SP, honest draft (completeness control) | 4/6 | 1 | C1/C6 (false alarm, sound) |
| A5b non-canonical SP, draft mimics the lane | 6/6 accepted | 1 | C1/C6 |
| A6 printf executed as a no-op | 19/19 accepted | 10 | C4 |

The prefixes are identical to `tier2_sound.sound_verify` in every row.

fp32: the gate passed in a local smoke run (same script, CPU, 2 threads,
`results_spec_adversarial_fp32.json`). Prefixes and checks match fp64 except for A5.
The fp32 machine handles `ADJ -1` without a non-canonical SP: the honest A5a draft is
accepted in full (prefix 6), and the lane-mimicking A5b draft is rejected by C1 at
prefix 4. A5b is therefore not an unsound acceptance on fp32 under either rule. Queue
job `fixsv-adversarial-fp32`: **PASS** (652 s), with the same rows as the local smoke run.

### Honest drafts: the 1,096 corpus, per step

Each program is compiled, relocated into one image, drafted, and verified under the
default rule. Accepted means: every step's (pc, AX, SP, BP) is lane-verified, every seam
is tied to the previous lane's registers and memory, and the halt is verified. Under
Theorem S, the accepted trace then equals the serial machine on the relocated image.
Separately, the `*_stock` corpus rows of SPECDECODE_E2E_THROUGHPUT ran the same draft
against the stock `step()` from boot: 84,908/84,908 steps.

| run (B, K=64) | rule | programs accepted | steps accepted | first failed checks | verify acc-steps/s | e2e acc-steps/s | contention |
|---|---|---|---|---|---|---|---|
| fp64 CPU eager, B=512 | **sound** | 1096/1096 | 84,908/84,908 | none | 28,823 | 21,198 | CPU load avg 75 → 74 |
| fp64 CPU eager, B=512 | UNSAFE | 1096/1096 | 84,908/84,908 | — | 38,976 | 26,190 | 74 → 72 |
| fp32 CPU eager, B=512 | **sound** | 1096/1096 | 84,908/84,908 | none | 3,955 | 3,791 | 72 → 68 |
| fp32 CPU eager, B=512 | UNSAFE | 1096/1096 | 84,908/84,908 | — | 4,546 | 4,218 | 68 → 65 |
| fp64 GPU graph, B=4096 | **sound** | 1096/1096 | 84,908/84,908 | none | 107,641 | 45,698 | GPU0 100% / 23,908 MiB, GPU1 100%, 8 compute procs, load 67 |
| fp64 GPU graph, B=4096 | UNSAFE | 1096/1096 | 84,908/84,908 | — | 132,041 | 51,527 | same snapshot, load 64 |
| fp32 GPU graph, B=4096 | **sound** | 1096/1096 | 84,908/84,908 | none | 16,236 | 13,334 | GPU0 65%, GPU1 100%, 8 procs, load 63 |
| fp32 GPU graph, B=4096 | UNSAFE | 1096/1096 | 84,908/84,908 | — | 16,923 | 14,557 | GPU0 99%, GPU1 100%, 8 procs, load 65 |

Every draft exit equals the corpus's expected value, 1096/1096. Queue jobs:
`fixsv-sound-corpus-cpu` (PASS, 72 s) and `fixsv-throughput-gpu-corpus` (PASS, 49 s).
The GPU jobs ran on physical GPU 1, which the wait loop picked; nvidia-smi
snapshots are in `results_sound_vs_unsafe_*.json`.

The full 1,096-program corpus was run. No subset was needed.

### Throughput: old rule vs new rule

The same programs and configurations as `docs/SPECDECODE_E2E_THROUGHPUT.md`. Both rules
ran back to back in one process (bench) or in consecutive processes (corpus), so they
saw the same contention. The **verify** rate includes seeding, the lane run, the device
checks (C1/C3/C6), and the host-side draft checks (C0/C2/C4/C5/C7). When only some
rounds are verified (`--max-rounds`), the host checks are charged pro rata. **e2e** also
includes the draft and the packing.

All rows were measured on 2026-11-23 between 19:18 and 20:04. **Every row is contended.**
The CPU load average was 63–78 on 64 cores for all runs. The GPU snapshot was taken
before each config: GPU0 at 65–100% utilisation with 23,908/24,564 MiB used by other
jobs, GPU1 at 100% utilisation with 15.7–16.4 GB used, and 8 compute processes
across the two GPUs. Treat the rates as lower bounds. The old/new ratio inside a row
pair is the meaningful number, not the absolute rate.

| config (as in SPECDECODE_E2E_THROUGHPUT) | rule | accepted | verify acc-steps/s | e2e acc-steps/s | run / device-checks / host-checks / seed (s) | doc's earlier figure (old rule, other contention) |
|---|---|---|---|---|---|---|
| fp64 loop300k, GPU graph, B=4096, K=250, 2 rounds | **sound** | 2,048,000 | **340,618** | **155,738** | 4.03 / 0.26 / 0.76 / 0.96 | 958,741 / 1,440,677 verify; 278,062 / 288,281 e2e |
| ″ | UNSAFE | 2,048,000 | 347,021 | 157,063 | 3.99 / 0.06 / 0 / 1.86 | |
| fp64 loop300k, GPU eager, B=4096, K=250 | **sound** | 2,048,000 | **249,792** | **134,865** | 5.55 / 0.24 / 0.40 / 2.01 | 500,911 / 223,525 verify |
| ″ | UNSAFE | 2,048,000 | 310,211 | 150,714 | 5.00 / 0.06 / 0 / 1.55 | |
| fp32 shiftmix, GPU graph, B=4096, K=100, 1 round | **sound** | 409,600 | **48,589** | **43,827** | 8.10 / 0.10 / 0.06 / 0.17 | 79,878 verify / 67,555 e2e |
| ″ | UNSAFE | 409,600 | 50,670 | 45,514 | 7.97 / 0.03 / 0 / 0.09 | |
| 1096 corpus fp64 GPU graph B=4096 | **sound** / UNSAFE | 84,908 | **107,641** / 132,041 | 45,698 / 51,527 | 0.39 / 0.09 / 0.14 / 0.16 vs 0.45 / 0.04 / 0 / 0.15 | 199,922 |
| 1096 corpus fp32 GPU graph B=4096 | **sound** / UNSAFE | 84,908 | **16,236** / 16,923 | 13,334 / 14,557 | | 22,720 |
| 1096 corpus fp64 CPU B=512 | **sound** / UNSAFE | 84,908 | **28,823** / 38,976 | 21,198 / 26,190 | 2.52 / 0.28 / 0.13 / 0.02 vs 2.14 / 0.02 / 0 / 0.01 | 53,421 |
| 1096 corpus fp32 CPU B=512 | **sound** / UNSAFE | 84,908 | **3,955** / 4,546 | 3,791 / 4,218 | 21.1 / 0.26 / 0.10 / 0.03 vs 18.6 / 0.05 / 0 / 0.02 | 6,060 |

In the bench rows (`--max-rounds`), "accepted" is the verified prefix of the first rounds
× B segments. The rest of the program is not verified, and the sound rule reports it as
`unverified`, which is not a failure. The **old/new verify ratio is 0.74–0.98**: 0.98 on
loop300k graph, 0.81 on loop300k eager, 0.96 on fp32 shiftmix, 0.82 / 0.96 on the GPU
corpus, and 0.74 / 0.87 on the CPU corpus. The **e2e ratio is 0.81–0.99**. Back-to-back
pairs still vary by about ±10% from contention alone. For example, seeding took 0.96 s
under the sound rule and 1.86 s under the unsafe rule in the same graph pair.

Cost attribution: the sound rule does not ask the model to compute anything it previously
trusted. The lanes already compute every in-segment read, and C3 compares the lanes'
computed end memory with the next seed instead of trusting it. The extra cost is
bookkeeping:
(i) the device seam-memory compare plus the canonical-state checks: 0.02–0.06 s → 0.09–0.28 s
per run, i.e. about 3–10% of the lane-run time, and largest on the CPU corpus;
(ii) host draft checks (C0/C2/C4/C5/C7), vectorised numpy at about 0.2–0.4 µs per draft
step under this load: 0.06–0.76 s per run, charged pro rata;
(iii) one int64 upload of the seed tables. The lane datapath itself is unchanged. The
fp32 adapter writes two extra raw-address half buffers per step, which is within noise
on the run times above.

## 2. Defect 2 — own-forward emulator vs machine on SHL/SHR/DIV/MOD

### What changed (`c4_min/ownforward/gen_emulator.py`, `gen_emulator_fp32.py`; identical text)

In the machine's C dialect, `<` and `>=` are **signed** and `/` and `%` are
**unsigned**. This is the T0b operator table. The old helpers assumed C semantics.

- `shl(v, n)`: `if (n < 0) return 0;` comes first. An unsigned count ≥ 2^31 is negative
  in the dialect, and the machine saturates such a count at 32, giving 0. The old code
  left v unchanged (`5 << -1` gave 5).
- `shr(v, n)`: the same saturation, with sign fill. A negative operand is now floored
  through its complement: `(0 - 1) - ((0 - 1 - v) / p)`, where `0 ≤ -1-v < 2^31`, so the
  unsigned division is the correct one. The old `v / p` divided the 32-bit pattern
  unsigned (`-8 >> 1` gave 0x7FFFFFFC; the machine gives 0xFFFFFFFC).
- `divmod`: the restoring step subtracts d from the remainder with an explicit 16-bit
  borrow (`rlo + 65536 - dlo`, `rhi - dhi - 1`). The old code derived the borrow from an
  unsigned `t / 65536` of a negative `t`, which gave 65535 instead of 1. That is
  invisible while the remainder fits in 16 bits, which holds for every d ≤ 32,768.
  `70000 % 40000` gave 161072; it now gives 30000.

### Translation validation over the new generated C (`fastpath-ownforward-tv` script)

Changes to `analysis/proof_fastpath/ownforward_tv.py`:
- The SHL/SHR case split now follows the new guards: n = 0..31 concretely,
  32 ≤ n < 2^31, and n ≥ 2^31, with both signs of v for SHR.
- T7 proves the divmod loop invariant for **every d ≠ 0** (32 iterations). It was
  d ≤ 32,768. d = 0 gives (0, 0).
- New T8 checks 20 concrete regressions: `-8>>1`, `5<<-1`, `70000%40000`, the old Z3
  witness 4109064068 / 3547106304, and edge cases. Each compares the emulator's committed
  AX with the traced machine term.
- New negative controls re-inject each old defect: SHR unsigned floor, unsaturated SHL,
  and the dropped borrow. All three must be rejected.
- The PROVEN line now requires every op of the emulator set, including SHL, SHR, DIV
  and MOD, to be equal on the full domain.

A local partial run (CPU, 1 thread, loaded host) gave: T8 20/20 equal. SHL PROVEN in
every case. T7 32/32 iterations PROVEN for d ∈ [1, 2^32) (803 s). The unrolled
32-iteration bounded search for d > 32,768 timed out (`unknown`) at 300 s. That search
is only a second route; the invariant proof covers the domain.

Queue verdict (`fixsv-ownforward-tv`): **PROVEN** (655 s). The whole generated source of 9 programs was checked: the
battery, divide, shiftsign and divbig, all with step-text sha `d1af6e8742ad`. The fp32
generator emits identical text. Results:
- All **29** emulator opcodes equal the fp64 package step, including SHL/SHR for every
  count and operand in [0, 2^32) and DIV/MOD for every dividend and divisor (d = 0 → 0).
- T7: 32/32 iterations PROVEN for d ≠ 0.
- T8: 20/20 regressions equal.
- All 7 negative controls are rejected, including the three re-injected old defects.
- T3, T5 and T6 PROVEN.
- The unrolled search for d > 32,768 returned `unknown` (timeout). It is a second route
  only and does not affect the verdict.
- OR/AND/XOR and the 8 syscall/library ops remain outside the emulator's op set: they
  commit zeros and are not claimed.
The machine's MUL/DIV/MOD cells are replaced by their specification, which
INTERP_DEPLOYED_PROOF proves of the shipped cells. That is an assumption of this
check, unchanged from S5. Results: `analysis/proof_fastpath/results_ownforward_tv.json`.

### On-machine gates

- `--only helpers` runs the emulator's own `shl`/`shr`/`divmod` text **on the machine**,
  next to the machine's native `<<`, `>>`, `/`, `%` on the same operands, and against
  the ISA spec. 22 cases, including the three counterexamples.
- `--only shiftsign` and `--only divbig` put the counterexamples through the **whole**
  emulator, compared against the real machine's trace and write log.
- straightline / branch / cmpmix are the cheapest default gates. They are re-run to show
  nothing regressed.

| gate (fp64 machine, fixed generator) | queue job | verdict | emulated steps | machine steps | wall (loaded) |
|---|---|---|---|---|---|
| helpers: 22 cases incl. -8>>1 → 0xFFFFFFFC, 5<<-1 → 0, 70000%40000 → 30000; emulator == machine-native == spec | `fixsv-ownforward-gate-helpers` | **PASS** 22/22 | — | 148,777 | 338 s |
| shiftsign (`-8 >> 1`, `5 << (0-1)` through the whole emulator) | `fixsv-ownforward-gate-shiftsign` | **PASS**, trace 48/48, writes 17/17 | 48 | 387,430 | 870 s |
| divbig (`70000 % 40000`, `70000 / 40000`) | `fixsv-ownforward-gate-divbig` | **PASS**, trace 36/36, writes 12/12 | 36 | 273,914 | 617 s |
| straightline (no-regression) | `fixsv-ownforward-gate-straightline` | **PASS**, 21/21, 9/9 | 21 | 108,602 (was 105,566) | 245 s |
| branch (no-regression) | `fixsv-ownforward-gate-branch` | **PASS**, 21/21, 8/8 | 21 | 108,204 (was 105,222) | 223 s |
| cmpmix (no-regression) | `fixsv-ownforward-gate-cmpmix` | **PASS**, 35/35, 11/11 | 35 | 234,130 (was 229,154) | 509 s |
| helpers on the **fp32** machine | `fixsv-ownforward-gate-helpers-fp32` | **running** when this was written (fp32 runs at about 30 steps/s; about 150K steps) | — | — | — |

There are about 3% more machine steps per emulated step. Every emulated step evaluates
`shl()` and `shr()` for the commit, and the new guards add a few branches to each.

**fp32 own-forward runs that predate the fix.** `gen_emulator_fp32 --only loopsum` and
`--only divide` were started at 13:31 on 2026-11-23 from the **old** generator, as PIDs
4185176 and 4185180, logging to `/tmp/ownforward_fp32_{loopsum,divide}.log`. They were
left running. Their verdicts describe the pre-fix emulator. Neither program executes
SHR, or DIV/MOD with a divisor above 32,768 (divide uses 100 / 7). The pre-fix and
fixed emulators agree on everything those programs compute, so a PASS from either run
stays valid evidence for its own program, but it says nothing about the fixed shl/shr/divmod.

## 2b. Defect 3 — lock-step lane batching of the shipped `step()` with I/O (PROOF_OPTIMIZATIONS O2)

**Defect.** Queue job `opt-minparam-lockstep-io-cex` returned REFUTED. The shipped
`FullISACleverVM.step` (fp64, `vm_fullisa.py:576`) and `Fp32LimbFullISAVM.step` (fp32,
`fp32_limb.py:419`) decide whether a step is an I/O step from lane 0's opcode only. They
run lane 0's syscall and broadcast lane 0's AX and SP to every lane. When lane 0 is not
at an I/O op, another lane's OPEN/READ/CLOS/PRTF runs as the datapath no-op. No error
is raised.

**Fix (harness layer; packages and weights unchanged).**
`analysis/specdecode/lockstep_guard.py` provides:
- `install_io_guard(vm)` wraps `vm.step`. When B > 1 and any **live** lane (not halted,
  PC in range) fetches an I/O op, it raises `MixedIOBatch` before the step commits
  anything. It uses the same fetch as the shipped step. An all-lanes-at-I/O batch is
  refused too, because the shipped step would still broadcast lane 0's result.
- `split_lanes(vm, make_vm1)` moves each lane's registers, halt flag and memory into its
  own B=1 machine, where the shipped intercept is correct, so the caller can finish the
  stretch serially.
- The stock lock-step harness `e2e_specdecode.VerifyLanes` installs the guard. On
  `MixedIOBatch` it stops the round and does not accept the remaining steps; they must
  be verified serially.

The tier-2 core never calls `step()`. Its lanes run `step_body` with no intercept, so
I/O there is covered by C4 (§1).

**Regression gate.** `analysis/proof_fastpath/lockstep_io_regression.py --machine
fp64|fp32` runs the queue counterexample: a 3-iteration printf loop, with one lane
k ∈ {1, 2, 5} steps ahead and **either** lane leading (6 runs per machine).
- **Unguarded:** the shipped step diverges silently in all 6 runs on **both** machines.
  This is the first run of the fp32 case; the proof doc had it from code reading only.
  With lane 1 leading, lane 1's PRTF leaves AX 0 where serial gives 2 (batched step
  24 at k=1). With lane 0 leading, the lagging lane receives lane 0's AX/SP and skips
  its own instruction.
- **Guarded:** the guard raises at exactly that step, before committing. Every state
  committed before the raise equals serial. After `split_lanes`, both lanes' per-step
  traces to HALT and their stdout (`0\n1\n2\n`) equal the serial B=1 run.
- Queue: `fixsv-lockstep-io-fp64` PASS (17 s), `fixsv-lockstep-io-fp32` PASS (109 s).

**Did any published lane-batched result hit a mixed I/O batch? No.** Each user of B > 1
`step()` / `step_body` was checked:
- `e2e_specdecode.py`, the stock-harness rows of SPECDECODE_E2E_THROUGHPUT (13,777/s
  etc.): its draft aborts on any non-compute op, and such programs are dropped before
  batching (`ok=False`). Every batched lane therefore ran compute-only code.
- `tier2_core` / `tier2_fp32` (all tier-2 rows and the 1,096 corpus): lanes use
  `step_body` with no intercept. `machine_draft` stops at the first I/O op, and those
  programs are not packed. All 1,096 corpus programs were packed, with
  `programs_other.draft_io = 0` in the published corpus JSONs, so no corpus program
  executes I/O.
- `graph_verify.py` (the 2026-11-21 prototype, superseded by tier2_core): it has its own
  `step_body` and the same compute-only battery. It also uses the register-only
  acceptance and is not fixed here; use tier2_core.
- `examples/coreutils_on_minflop_cpu.py --batch B` and
  `analysis/world_memory/run_world_memory.py` batch **replicated** lanes: the same
  program, stdin and boot state in every lane. Lane 0's decision is then every lane's
  decision, so the broadcast is correct for them. The guard is not installed there
  because it would refuse their I/O.

## 3. Proposed FEATURE_MATRIX text (not applied)

Columns: 0.5B | fp64 | fp32.

**Acceleration: draft → verify**, replace the ⚠ soundness note in the fp64 and fp32
cells with:

> Acceptance is **sound by default since 2026-11-23**
> (`fix/specverify-sound-and-ownforward`). `verify_pack` checks C0–C7: boot, per-step
> registers, seam registers, and seam memory tied to the previous lane; lane-executable
> ops; verified halt; canonical state. Accepted = verified prefix. The six adversarial
> drafts are rejected at a serial prefix (`fixsv-adversarial-fp64`, `fixsv-adversarial-fp32`). The
> 1,096 corpus is accepted 1096/1096 per step (CPU and GPU-graph, fp64 and fp32, 84,908/84,908 steps). Re-timed with the sound
> rule: verify at 0.74–0.98× the unsafe rule's rate in back-to-back contended pairs (fp64 loop300k graph 341K vs 347K, eager 250K vs 310K; fp32 shiftmix graph 48.6K vs 50.7K; corpus GPU 108K vs 132K / 16.2K vs 16.9K). The old register-only rule exists only behind
> `--unsafe-register-only-acceptance`. Proof status: control logic Z3 (`fastpath-control-z3`),
> fp64 lane = serial (S3) proven, recip S4 sharded; fp32 lane refinement is battery only.

**Speculation (draft→verify)**: same replacement for the ⚠ note in the fp64 and fp32
cells. Also prefix the throughput sentence with "under the pre-2026-11-23 unsound
register-only rule" and append the sound-rule figures above.

Also append to the fp64 and fp32 cells of both rows: "Lock-step batching of the shipped
`step()` (stock harness) is fail-closed at I/O since 2026-11-23: `lockstep_guard` refuses
any B>1 step with a live lane at OPEN/READ/CLOS/PRTF and splits lanes to B=1
(`fixsv-lockstep-io-fp64/-fp32`). No published batched figure ran a mixed I/O batch."

**Emulation A — own-forward**, fp64 and fp32 cells, replace the ⚠ note with:

> **2026-11-23 fixed** (`fix/specverify-sound-and-ownforward`). The generator's shl/shr
> now treat the count as unsigned and floor negative SHR operands correctly; divmod has
> a correct borrow. Z3 translation validation over the new C: all 29 emulator opcodes equal on the full 32-bit domain (`fixsv-ownforward-tv` PROVEN). On-machine:
> helpers 22/22 (emulator == machine-native == spec), shiftsign, divbig, straightline, branch and cmpmix all PASS on fp64 (queue `fixsv-ownforward-gate-*`). fp32 loopsum/divide verdicts come from runs started before the fix (they
> exercise neither defect).

## 4. Jobs

| queue id | kind | verdict | wall |
|---|---|---|---|
| `fixsv-adversarial-fp64` | TEST: default rule rejects the 6 wrong drafts, accepts the honest one | PASS | 57 s |
| `fixsv-adversarial-fp32` | same, fp32 | PASS | 652 s |
| `fixsv-sound-corpus-cpu` | TEST: 1096 corpus under the sound rule, fp64 + fp32, plus old/new timing | PASS | 72 s |
| `fixsv-throughput-gpu-bench64` | measurement, GPU, fp64 loop300k graph/eager | done | 97 s |
| `fixsv-throughput-gpu-bench32` | measurement, GPU, fp32 shiftmix graph | done | 37 s |
| `fixsv-throughput-gpu-corpus` | TEST + measurement, GPU-graph corpus fp64/fp32 | PASS | 49 s |
| `fixsv-ownforward-tv` | Z3: fixed emulator == fp64 step, all 29 ops, full domain | **PROVEN** | 655 s |
| `fixsv-ownforward-gate-{helpers,shiftsign,divbig,straightline,branch,cmpmix}` | TEST, on-machine fp64 | PASS ×6 | 223–870 s |
| `fixsv-ownforward-gate-helpers-fp32` | TEST, on-machine fp32 | **running** | — |
| `fixsv-lockstep-io-fp64` / `-fp32` | TEST: lock-step I/O counterexample, guard + serial split == serial | PASS / PASS | 17 s / 109 s |

The verdict names "PROVEN" in `done/*.json` are the queue's shared name for a TEST
pass. Only `fixsv-ownforward-tv` is a proof.

## 5. Rerun

```
cd c4_release
python3 analysis/proof_fastpath/spec_adversarial.py --machine fp64      # gate, ~1 min
python3 analysis/proof_fastpath/spec_adversarial.py --machine fp32      # gate, slow (stock fp32 serial)
python3 analysis/specdecode/run_tier2.py corpus --machine fp64 --B 512 --K 64 --gate
python3 analysis/specdecode/measure_sound_vs_unsafe.py --part cpu|gpu
python3 analysis/proof_fastpath/ownforward_tv.py                         # Z3, ~30-60 min loaded
python3 -m c4_min.ownforward.gen_emulator --only helpers|shiftsign|divbig|straightline|branch|cmpmix
```
