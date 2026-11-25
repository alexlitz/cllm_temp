# fp32 Doom under sound speculation, and SGD-stability for fp32 and the 0.5B

*[draft — AI-written, pending review]*

Branch `feat/fp32-doom-and-sgd` (worktree `.claude/worktrees/fp32-doom-sgd`, off
`minflop-canonical` `33b9847f`), 2026-11-24. No stored weight of any canonical package was
changed. fp32 package used: `release/llmvm-fp32` checkout (`pkg-fp32` worktree, commit
`218b8934`), `fp32_limb.py` sha256 prefix `cff4d9c3f77cfd8b`.

**Conditions.** One shared workstation (64 logical CPUs, 2× RTX A5000). CPU load average
was 30–70 throughout (other agents' jobs). Every number below is from a run that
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

**Checks.** C0–C6 as for fp64, plus one fp32 addition to C6. A lane's register halves
must be integers in [0, 2^16) after every step, and so must the address and value halves
of every store. Without it, `lo = 65536, hi = 0` would compare equal to `hi = 1, lo = 0` in
C1 while being a different machine state.

The shim assumption is the same one that is argued, not proven, for fp64: a 4-byte cell
always holds the word composed from its bytes. Here the wrap-fixed `bytecam.py` is used
(D1/D2 of `PROOF_BYTE_MEMORY.md`; the C6 domain keeps every access away from the wrap
anyway).

### 1a. Whole program, boot → HALT, one process (2026-11-24)

`doom_verify.py --machine fp32 --boot --B 1024 --K 200 --workers 8`; CPU, 8 verifier
processes + the draft in the main process, 1 thread each; load average 53 → 156 during
the run.

| steps | wall | accepted steps/s | I/O steps executed by lanes | result |
|---|---|---|---|---|
| **97,552,051 (0 → HALT)** | **1,726 s** | **56,510** | 129,457 | all accepted, HALT verified. Verified stdout (135,377 B, sha `f2a03561…`) == the reference's. Title-frame line sha256 **`2e883404c9eb…`** (== golden). End-state digest `d82cfee4…` == the fp64 run's end-state digest. Worker RSS ≤ 675 MiB, main 1.58 GB |

- **Start state (C0).** Built by `run_machine_bc.build` with the fp32 adapter: the shipped
  fp32 machine plus shim, loaded from the program image. Its digest `0c400719…` equals the
  plain-bytes reference's boot digest.
- No checkpoint and no segment seeding.
- Result: `results_fp32/boot_to_halt_cpu_w8.json`.

Before this run, the longest fp32 Doom executions were 100,000 translated steps (unshimmed)
and a 14,665-step shimmed window. Derived, not run: at the serial machine's measured
28.6 steps/s (`fp32_doom_100000.json`), 97.55M steps would take about 39 days.

**Per-worker lane throughput (measured, single round, cProfile on, contended):** B=256:
3,909 steps/s. B=1,024: 9,970 steps/s. About 60% of the time is the package's bit-serial
bitwise and half-limb divmod cells, which run for every op every step.

### 1b. Negative controls (queue `fp32doom-negative-controls`: PASS, 655 s)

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

Both honest windows were accepted in full. `results_fp32/negative_controls.json`.

### 1c. E1M1 gameplay (looping image) from boot

PLACEHOLDER_E1M1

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

PLACEHOLDER_SGD32_RESULTS

## 3. llmvm-qwen2.5-0.5b (v2): what it takes to be an SGD attractor

PLACEHOLDER_05B

## 4. Proposed FEATURE_MATRIX / STATUS_MAP text

PLACEHOLDER_MATRIX
