# fp32 Doom under sound speculation, and SGD-stability for fp32 and the 0.5B

*[draft — AI-written, pending review]*

Branch `feat/fp32-doom-and-sgd` (worktree `.claude/worktrees/fp32-doom-sgd`), 2026-11-24/25.
The branch was started off `minflop-canonical` `33b9847f`. On 2026-11-25 it was **rebased onto
`628abd6b`**, which contains the speculation-verifier soundness fix (`c2f067ff`,
`FIX_SPEC_VERIFIER_SOUNDNESS.md`). No stored weight of any canonical package was
changed. fp32 package used: `release/llmvm-fp32` checkout (`pkg-fp32` worktree, commit
`218b8934`), `fp32_limb.py` sha256 prefix `cff4d9c3f77cfd8b`.

**Conditions.** One shared workstation (64 logical CPUs, 2× RTX A5000). CPU load average
was 50–160 throughout (other agents' jobs). Every number below is from a run that
finished; result JSONs record loadavg. Nothing is projected; derived numbers are labelled.

## 1. llmvm-fp32 Doom under sound speculation

Code: `analysis/speculation_all/doom/doom_verify.py --machine fp32`, `e1m1_verify.py
--machine fp32`, `negative_controls.py --machine fp32`, `e1m1_negative_controls.py`.
Results: `analysis/speculation_all/doom/results_fp32/`.

**What the fp32 lanes run.** The fp64 verifier of `SPECULATION_ALL_MODELS.md` §4, with one
batched `Fp32LimbFullISAVM` (the shipped fp32 package) in place of the fp64 machine:

- Each lane step calls the package's own `_fetch` and `_neural_step` — exactly the code
  its `step()` runs for a non-I/O op. `step()` itself is not called at B > 1 because it
  decides the I/O branch from lane 0 only.
- I/O ops (OPEN/READ/CLOS/PRTF + Doom's LSEEK/FSTAT/GETCHAR/PUTCHAR, the same widened gate
  as `run_machine_fp32.py`) run per lane through the serial run's boundary class
  (`run_machine_bc._make_io_bc(run_machine_fp32.DoomIO)`). They are committed as the
  package's I/O branch commits them: AX and SP split into halves, PC + 1, BP unchanged.
- **Memory is byte-coherent per lane.** The verifier's own byte layers (checkpoint pages,
  then earlier segments' deltas, then the lane's own stores) sit behind the
  `HalfLimbCAMMemory` interface `read(qhi, qlo) / write(ahi, alo, vhi, vlo, active)`.
  They round and mask exactly as the driver-side shim `HalfLimbByteCoherentCAM` does.
  The store width is the SC lane of the machine's own decode one-hot, as in
  `ShimmedFp32VM.step`.
- This is the driver-side shim that passed the fp32 gates. The designed fp32 byte cell is
  wrong from 2^24+1 and is not used.

**Verifier versions (which code each run used).**

| verifier | code | runs |
|---|---|---|
| **pre-fix** | fp32 port on `33b9847f` (pre-rebase commits `d1286a8f` / `2cc995d3`) | 1a/1c "pre-fix" rows; first negative controls |
| **fixed** | fp32 port re-applied onto the soundness-fixed verifier (rebased `40f7fb8e`); verifier files unchanged through `55d21bdc` | 1a/1c "fixed" rows (**the verified results**); `-fixedverif` negative controls; `short_round_fp32` |

The pre-fix verifier had the six holes of `FIX_SPEC_VERIFIER_SOUNDNESS.md`. All drafts
were honest, and both pre-fix runs produced the same accepted steps, I/O steps, stdout,
title line, frame hashes and end digest as the fixed re-runs. They are kept as records
only.

**The fixes as applied to the fp32 port:**
- `LayeredByteMemFp32.write` honours the short-round store mask (`live`).
- The lane loop sets `live` before every step and turns an I/O-dispatch exception into
  `C4_io_abort`.
- The fd seam state uses `fd_path` / `fd_reopen`.
- `LiteHost` carries the fromhex state.
- `bytecam.HalfLimbByteCoherentCAM.bulk_load_pages` replaces the lane state instead of
  overlaying it (fixed upstream).

**New regression: `soundness_regress/short_round_fp32.py`.** It is the fp64 short-round
regression on `LaneVerifierFp32`, with the shipped fp32 machine + shim as serial truth.
PASS:
- The attack is rejected in round 0 (`C3_seam_mem`).
- Honest short rounds are accepted, 13/13 == serial.
- The unmasked control accepts the attack and diverges at step 12. So **the pre-fix fp32
  port did have the hole.**

The fp64 `short_round`, `fromhex` and `fd_ext` regressions still pass on the ported
`doom_verify.py` / `e1m1_verify.py`.

**Checks.** C0–C6 as for fp64, plus one fp32 addition to C6. A lane's register halves
must be integers in [0, 2^16) after every step, and so must the address and value halves
of every store. Without it, `lo = 65536, hi = 0` would compare equal to `hi = 1, lo = 0` in
C1 while being a different machine state.

The shim assumption is the same one that is argued, not proven, for fp64: a 4-byte cell
always holds the word composed from its bytes. Here the wrap-fixed `bytecam.py` is used
(D1/D2 of `PROOF_BYTE_MEMORY.md`; the C6 domain keeps every access away from the wrap
anyway).

### 1a. Whole program, boot → HALT, one process

`doom_verify.py --machine fp32 --boot --B 1024 --K 200 --workers 8`; CPU, 8 verifier
processes + the draft in the main process, 1 thread each.

| verifier | steps | wall | accepted steps/s | lane I/O steps | result |
|---|---|---|---|---|---|
| **fixed (2026-11-25)** | **97,552,051 (0 → HALT)** | **1,393 s** | **70,009** | 129,457 | **all accepted, HALT verified.** Verified stdout (135,377 B, sha `f2a03561…`) == the reference's. Title-frame line sha256 **`2e883404c9eb…`** (== golden). End-state digest `d82cfee4…` == the fp64 run's. Load 77 → 100. Worker RSS ≤ 678 MiB. Verdict line `PROOF_RESULT: PROVEN (TEST)` |
| pre-fix (2026-11-24, record only) | 97,552,051 | 1,726 s | 56,510 | 129,457 | identical outcome; load 53 → 156 |

- **Start state (C0).** Built by `run_machine_bc.build` with the fp32 adapter: the shipped
  fp32 machine plus shim, loaded from the program image. Its digest `0c400719…` equals the
  plain-bytes reference's boot digest.
- No checkpoint and no segment seeding.
- Results: `results_fp32/fixed_verifier/boot_to_halt_cpu_w8.json` (+ `.log`). Pre-fix:
  `results_fp32/boot_to_halt_cpu_w8.json`.

Before this run, the longest fp32 Doom executions were 100,000 translated steps (unshimmed)
and a 14,665-step shimmed window. Derived, not run: at the serial machine's measured
28.6 steps/s (`fp32_doom_100000.json`), 97.55M steps would take about 39 days.

**Per-worker lane throughput (measured, single round, cProfile on, contended):** B=256:
3,909 steps/s. B=1,024: 9,970 steps/s. About 60% of the time is the package's bit-serial
bitwise and half-limb divmod cells, which run for every op every step.

### 1b. Negative controls

Fixed verifier: queue `fp32doom-negative-controls-fixedverif`, PASS, 667 s. Pre-fix:
`fp32doom-negative-controls`, PASS, 655 s.

The same eight cases as fp64. Windows: the 41.5M checkpoint (300K steps) and the 61.47M
I/O checkpoint (60K steps). Each tamper is rejected at the predicted step and check:

| case | rejected by |
|---|---|
| wrong AX at step 123,457 | C1 at 123,457 |
| wrong register at a seam | C1 at 59,999 |
| wrong stored byte | C3 memory at 150,200 |
| unstored byte | C3 memory at 150,200 |
| wrong printf byte | C3 I/O at 5,400 |
| wrong AX after printf | C1 at 5,277 |
| wrong file offset | C3 I/O at 20,000 |
| tampered checkpoint | refused (C0) |

Both honest windows were accepted in full on both verifiers.
`results_fp32/fixed_verifier/negative_controls.json` (pre-fix: `results_fp32/negative_controls.json`).

### 1c. E1M1 gameplay (looping image) from boot

All runs start from boot. They use the same signed-divide translated stream and the
same input-feed / frame-drain host rules (checked seam state, now including the fromhex
state) as the fp64 E1M1 run. CPU, 10 verifier workers, B = 1024, K = 200.

| verifier | run | steps (from boot) | wall | accepted steps/s | lane I/O steps | frames | result |
|---|---|---|---|---|---|---|---|
| **fixed (2026-11-25)** | **`--frames 12`** | **434,585,600** | **4,759 s** | **91,327** | 1,541,525 | **12** | **all accepted; 12/12 frame hashes == the committed c4vm32 reference**; verified stdout == draft; load 77 → 116 |
| pre-fix (record only) | `--frames 12` | 434,585,600 | 4,832 s | 89,937 | 1,541,525 | 12 | identical outcome |
| pre-fix (record only) | `--frames 16 --max-draft-wall 5400` | 359,014,400 | 5,451 s | 65,866 | 1,028,557 | 8 | all accepted; 8/8 == committed; the draft stopped at its wall budget |

- **The 12 frames are the fp64 run's 12 frames, with the same hashes:**
  - Frame 0 is `615cc11b…`.
  - Frames 1–7 are all `794e7974…`; the scripted input has no key event before frame 8.
  - Frames 8–11 (`ea2797fa…`, `fbade662…`, `fdd3e2e0…`, `b0350fc2…`) are the first ones
    after key input.

  So the check covers 6 distinct pictures, 4 of them after input.
- **Timing (fixed run):** frame 0's round was verified at 2,497 s (224.7M steps); each
  later frame took about 19.1M steps.
- **Conditions.** The single Python draft ran at 135K steps/s, close to the verifier rate.
  Worker RSS ≤ 753 MiB.
- **Boot state.** Built by the fp32 adapter; its digest equals the reference's
  (`32099ee3…`).
- Results: `results_fp32/fixed_verifier/e1m1_boot_12frames_w10.json` (+ `.log`). Pre-fix:
  `results_fp32/e1m1_boot_12frames_w10.json` and `e1m1_boot_frames_w10.json`.

**E1M1 negative controls.** Fixed verifier: queue
`fp32doom-e1m1-negative-controls-fixedverif`, PASS, 842 s. Pre-fix:
`fp32doom-e1m1-negative-controls`, PASS, 1,278 s. The
first 1M steps from boot are accepted when honest. Each tamper is rejected at the
predicted step and check:

| tamper | rejected by |
|---|---|
| wrong signed quotient | C1 at step 82 |
| wrong pending input byte at a seam | C3_seam_io at 600,000 |
| wrong frame count at a seam | C3_seam_io at 800,000 |

These are the same rejections as fp64, on both verifiers. Result:
`results_fp32/fixed_verifier/e1m1_negative_controls.json`.

## 2. llmvm-fp32: the SGD-stable construction on the limb machine

Script: `c4_min/_agent_sgd_fp32_limb_machine.py`. Results:
`c4_min/_agent_sgd_fp32_limb_machine_{private,shared}_results.json`,
`c4_min/_agent_sgd_fp32_limb_machine_long_wd0_results.json`. Logs:
`~/c4_runs/fp32_doom_sgd/sgd32_*.log`.

**What "the construction" is.** It is the E2(2) composed stepping machine of
`SGD_FULLISA_ATTRACTOR.md`. Every byte of every next-state register and every store's
address and value byte comes out of the same trainable bounded softmax-LUT read-out:
`W_key[40 ops, 6 roles, 37 lanes]`, T = 30, the `2v·x − v²` head. The decoded bytes are
the next state. Arms: private key lanes (a fixed 0/1 lane mask: 147 live key entries) and
shared lanes (all 5,106 entries). Margin loss, **wd = 0 in every GD run.**

**What is new for fp32.** The fixed plumbing and the state now belong to the fp32 limb
machine instead of Python integers:

1. **Candidate lanes are computed by the shipped package's own half-limb datapath.**
   `Fp32LimbFullISAVM._candidates` is called (package code, not a copy) on a batch of
   states with fp32 half registers.
   - From its outputs come: address adders, branch targets, MUL/DIV/MOD/OR/XOR/AND/SHL/SHR
     words, the signed-compare booleans, and the LI/LC/LEV loads.
   - Only the operand bytes and the per-byte ADD/SUB carry/borrow chain are formed outside
     it, in fp32 on values < 2^9.
   - Every lane was asserted equal to the exact-integer lane of the fp64 script on all
     **90,379 step records** of the gate, held-out, supplementary and full-1096 programs.
2. **Registers are (hi, lo) 16-bit halves between steps.** Decoded bytes are packed as
   b0 + 256·b1 and b2 + 256·b3; no 32-bit scalar is formed on the machine path.
3. **Memory is a half-keyed bounded softmax CAM in float32.** Score is
   −Tm((qhi−khi)² + (qlo−klo)²), Tm = 200, with a zero sink at −Tm/4. Every read was
   asserted crisp (|v − round(v)| < 1e-6).
4. **The read-out argmax is taken on the float32 logits.** The fp64 script cast them to
   float64 first.

The 50-program gate's reference records were also checked against the **shipped fp32
machine** (`Fp32LimbFullISAVM.step`, B=1): 50/50 programs, 2,877 steps, every step's
PC/AX/SP/BP equal. Programs were compiled with the fp32 package compiler, and each
reference trace was checked against the fp32 package interpreter's final state and the
corpus expected value.

**Results.** Private arm 6,704 s; shared arm same budgets. Both ran with 2 threads on
CPU at load 100–160, RSS 1.2 GB.

- **W0, autoregressive (the fp32 limb machine stepping itself):** 50/50 gate, 50/50
  held-out, 42/42 supplementary. **Full corpus: 1096/1096** (1,071 s); the teacher-forced
  verdict is also 1096/1096. Min margin 1.000.
- **Batched AR == serial AR** on the first 10 gate programs.
- **AR verdicts == teacher-forced verdicts** at every perturbation tried (σ 5e-5 … 3e-3,
  2 draws each, both arms).
- **(a) PRESERVED (wd = 0):**
  - Configs: AdamW and SGD at lr 1e-3 / 1e-4 × 400 steps, and AdamW lr 1e-3 × 12,000 steps.
  - All gave 50/50 gate and 50/50 held-out, with grad-norm 0 at W0 and **max |ΔW| = 0
    exactly**. AR confirmation after the last run: 50/50.
  - Long run: AdamW lr 1e-3, wd 0, **40,000 steps**, past E2's ≈16.5k-step weight-decay
    horizon. Gate 50/50 and held-out 50/50 at every 5k checkpoint, ΔW = 0, AR-confirmed
    50/50. With wd = 0 the plateau is stationary.
- **(b) Static basin** (20 draws per σ; full corpus scored on the first 5):

| σ | private: 50/50 in | private full corpus | shared: 50/50 in | shared full corpus |
|---|---|---|---|---|
| ≤ 1e-4 | 100% | 1096 | 100% | 1096 |
| 2e-4 | 100% | 1096 | 50% (mean 46.5) | 1025.4 |
| 3e-4 | 100% | 1096 | 0% (19.8) | 395.2 |
| 5e-4 | **100%** | **1096** | 0% (2.5) | 25.6 |
| 1e-3 | 5% (21.1) | 377.2 | 0% | 0 |
| ≥ 2e-3 | 0% | 0 | 0% | 0 |

**Static basin width: private 5e-4, shared 1e-4.** These are the fp64 composed machine's
widths (5e-4 / 1e-4). Every static cell above reproduces the fp64 E2 table to the digit.
That is expected, not a coincidence: the fp32 lanes are the same integers (checked on
90,379 records), and the read-out, its perturbation draws and its argmax are the same
float32 computation. **The basin is a property of the bounded read-out. Moving the
plumbing, registers and CAM to the fp32 limb datapath does not change it.**

- **(c) Recovery** (perturb, then AdamW with wd = 0 on the gate's step rows; 5 trials; %
  = trials back to 50/50 gate):

| arm | σ | lr 1e-3 × 300 | lr 1e-4 × 1500 | lr 1e-5 × 4000 |
|---|---|---|---|---|
| private | 3e-4 | 100% (full 1096) | 100% (1096) | 100% (1096) |
| private | 1e-3 | 60%; mean 43.4/50; full 956.8 | **100%; held-out 50/50; full 1096/1096** | 100%; held-out 49.8; full 1093.0 |
| private | 3e-3 | 20%; mean 38.0 | 0%; mean 16.4 | 0%; mean 10.4 |
| shared | 3e-4 | 0% (GD destroys 23.4 → 0) | 100%; full 1074.8 | 100%; full 1083.8 |
| shared | 1e-3 | 0% | 0%; mean 31.8; full 575.8 | 0%; mean 17.4 |
| shared | 3e-3 | 0% | 0% | 0% |

- **Comparison with fp64 E2.** It ran with wd 1e-4 in recovery. Every cell agrees within
  noise, except private σ = 1e-3 at lr 1e-3, which is 60% here against 80% there.
- **Supplementary battery after private recovery from σ = 1e-3:** 40.0–40.2 / 42. GD only
  repairs rows it has data for, as on fp64.
- AR-confirmed on trial 0 of every configuration.

**Verdict (fp32).** The fp32 limb machine carrying the bounded-LUT read-out is:
- **byte-exact on the full 1096 corpus**;
- **GD-preserved**, and stationary at wd = 0 through 40k steps;
- **an attractor in the private-lane arm through σ = 1e-3 at lr ≤ 1e-4.** Every trial
  returns to 50/50, and the recovered weights are 1096/1096.

It is not an attractor at σ = 3e-3, and the shared arm only holds through σ = 3e-4.

**Scope.** Same limits as E2:
- This is the research construction (the fixed plumbing is now the fp32 package's own
  datapath). **It is not the shipped `llmvm-fp32` weights.** The shipped package has no
  trainable read-out to perturb.
- Memory is the value-per-slot model.
- Basins are on the corpus operand distribution.

## 3. llmvm-qwen2.5-0.5b (v2): what it takes to be an SGD attractor

PLACEHOLDER_05B

## 4. Proposed FEATURE_MATRIX / STATUS_MAP text

*Proposals only; the shared files were not edited.*

**FEATURE_MATRIX, row "Doom", llmvm-fp32 cell — append:**
> **2026-11-25 (fixed verifier, after `c2f067ff`): whole Doom program from boot to HALT in
> ONE process under sound speculate-and-verify: 97,552,051 steps, all accepted by the
> shipped fp32 machine**
> (`Fp32LimbFullISAVM._fetch/_neural_step` per lane). HALT verified. Stdout (135,377 B,
> sha `f2a03561`) == reference. Title line `2e883404`. End-state digest == the fp64 run's.
> 1,393 s wall (70.0K accepted steps/s, CPU, 8 workers, load 77–100). Byte-coherent memory
> per lane (driver-side shim; one shim assumption argued, not proven).
> `results_fp32/boot_to_halt_cpu_w8.json`.
>
> **GAMEPLAY — the looping E1M1 image from boot, 12 frames**, every step verified by the
> fp32 machine: 434,585,600 steps, 12/12 frames == committed c4vm32 hashes (frames 8–11
> after key input), stdout equal, 4,759 s (91.3K steps/s, CPU, 10 workers, load 77–116).
> Negative controls PASS on the fixed verifier (queues
> `fp32doom-negative-controls-fixedverif`, `fp32doom-e1m1-negative-controls-fixedverif`). `FP32_DOOM_AND_SGD.md` §1.

**FEATURE_MATRIX, row "SGD-stable", llmvm-fp32 cell — replace "same construction family,
not yet applied" with:**
> **Applied (research construction, not the shipped weights; `FP32_DOOM_AND_SGD.md` §2).**
> - The E2 bounded-LUT composed machine runs on the fp32 limb datapath: the package's own
>   `_candidates` as plumbing, half registers, and a half-keyed fp32 CAM.
> - Autoregressive **1096/1096**; GD-preserved (ΔW = 0; wd = 0 stationary through 40k steps).
> - Static basin: private **5e-4**, shared 1e-4 (identical to fp64).
> - Private recovery from σ = 1e-3 in 100% of trials at lr ≤ 1e-4 (recovered weights
>   1096/1096); not from 3e-3.

**FEATURE_MATRIX, row "SGD-stable", 0.5B cell:** see §3.

**STATUS_MAP:**

| id | claim | status | proof / queue | next |
|---|---|---|---|---|
| S13 (update) | fp32 Doom: byte shim chained from step 0 | PASS 11-24 (whole program boot→HALT, one process, speculative; neg. controls PASS) | TEST `fp32doom-negative-controls` | shim cell-invariant proof |
| new | fp32 Doom E1M1 gameplay, 12 frames (4 after input) | PASS 11-24 | TEST `fp32doom-e1m1-negative-controls` | more frames = more wall time only |
| S11 (update) | SGD fp32: same family applied | PASS 11-24 (research construction) | NONE (battery, not proof) | — |
