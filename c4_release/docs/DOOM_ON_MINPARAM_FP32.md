# fp32 Doom smoke and recovered self-emulation evidence

*[draft — pending review]*

On 2026-11-20, the real fp32 machine passed **10,000 of 10,000 translated
transitions**, with PC, AX, SP, BP, halt status, and stdout equal to the replica
at every step. Execution plus checking took **314.907 seconds (31.755 steps/s)**
on one CPU thread; construction took another 3.701 seconds. Peak process RSS was
**804.020 MiB**. The exact report is
[`fp32_doom_10000.json`](../c4_min/doom_minparam/results/fp32_doom_10000.json).

The trace executed 6,557 source-mapped instructions and 3,443 inserted
instructions. It remained unhalted at the requested limit, with identical final
`(PC, AX, SP, BP) = (26610, 1126664, 8388536, 8388544)` and empty stdout. No
file or output syscall executed in this window; in particular, READ and WAD
parsing remain untested. The measured rate includes replica execution and
comparison overhead.

The fp32 Doom runner executes the translated Doom instruction stream with
`Fp32LimbFullISAVM` from `hf_release/c4-vm-minflop-fp32`. Registers use two
16-bit limbs with 32-bit semantics, and memory uses `HalfLimbCAMMemory`.
The adapter translates the existing eight-byte Doom stack convention to the
machine's four-byte slots and extends its syscall boundary. It does not replace
the machine's instruction execution with a host interpreter.

This is a compact fp32 runtime result. It is not a stock Qwen autoregressive
35-token-frame result. It compares PC, AX, SP, BP, halt status, and stdout with
`MachineABIReplica` after every executed transition; it does not compare every
memory cell, execute a frame gate, or measure FPS. The replica uses the same
translated ABI and slot-memory convention, so agreement does not establish
equivalence to byte-coherent native Doom memory.

## Reproduce the Doom measurement

Run from the repository root, with the existing local Doom bytecode asset at
`c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl`:

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u c4_release/c4_min/doom_minparam/run_machine_fp32.py \
  --steps 10000 \
  --report c4_release/c4_min/doom_minparam/results/fp32_doom_10000.json
```

The runner checks the current tree for the fp32 package, then the existing
`pkg-fp32` sibling worktree. Set `LLMVM_FP32_PACKAGE` to an explicit package root
when using another checkout. `--pkl` selects an explicit bytecode asset. The
asset is a local pickle and must come from a trusted build.

The report records source hashes, the package path, thread count, exact
executed and verified counts, source versus translator-inserted steps, opcode
counts, elapsed execution and build time, and process peak RSS. Checkpoints
have `complete: false`; only a finished gate has `complete: true`. A mismatching
step is executed but is not counted as verified. Diagnostics use the PC before
execution, including its source map, instead of indexing by the iteration count.

Harness regression checks:

```sh
PYTHONPATH=c4_release PYTHONHASHSEED=0 OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
  c4_release/c4_min/doom_minparam/test_run_machine_fp32.py
```

The four tests cover zero-step/initial-halt counts, mismatched initial halt
state, stdout disagreement with equal registers, pre-execution-PC diagnostics,
and stopping at the actual halt count.

## Recovered fp32 self-emulation battery

The already-running `python tests/test_selfemu.py --machine` completed its
existing five-program battery. Its saved output was recovered from
`/tmp/fp32_selfemu_alu.log`, whose final line is
`SELF-EMULATION PASS (ALU battery)`. The raw log and a parsed JSON record are
preserved under `c4_min/doom_minparam/results/fp32_selfemu_alu_recovered.*`.
This was not rerun while collecting the evidence.

| Interpreted program | Emulated return value | Outer machine steps |
|---|---:|---:|
| Sum 1 through 5 | 15 | 29,341 |
| 100 / 7 | 14 | 4,655 |
| 100 % 7 | 2 | 4,655 |
| 5 - 7 | 4,294,967,294 | 4,649 |
| 12,345 * 6,789 | 83,810,205 | 4,649 |
| Greater-than and equality | 2 | 8,437 |

Each case checks the final return value and halt status. These are depth-two
self-emulation checks, not complete-ISA coverage or an every-step state trace.
The log records no elapsed time or RSS, so neither is claimed. The JSON hashes
the test and fp32 limb sources observed at recovery; the original process did
not record source hashes at launch. The test source was uncommitted in the
`pkg-fp32` worktree at recovery and is not modified by this Doom change.

The prior [fp64 Doom report](DOOM_ON_MINPARAM_SHIPPED.md) documents the separate
byte-write/word-read issue at WAD parsing. No title frame or FPS result follows
from either this prefix measurement or the self-emulation return values.


## 100,000-step extension (2026-11-20)

Run under the same harness and checkpoint-report path
(`results/fp32_doom_100000.json`; runner/fp32_limb/pkl hashes recorded inside):

- **100,000 / 100,000 translated steps verified — 0 divergence** (63,358 doom
  source steps + 36,642 inserted ABI steps; `(pc, AX, SP, BP)` identical to the
  replica at every step, stdout equal, halt states equal).
- 3,497.6 s wall → **28.59 verified steps/s** sustained; peak RSS 686.9 MiB.
- The 100K JSON records **32 configured Torch threads**, as does the 50K
  report; these are distinct from the one-thread 10K measurement above.
  The 100K opcode counts contain no I/O opcode, stdout is empty, and the
  machine remains unhalted at the requested limit.
- Same honest scope as the 50K pass: init prefix of the real translated Doom
  stream on the REAL shipped fp32 limb machine (neural fetch/decode/dispatch,
  HalfLimbCAMMemory); no completed frame, no full-memory audit, no fps claim.

The 2026-11-21 UTC ledger audit verified the recorded runner hash, step/opcode
totals and report completion flags; all four runner regression tests passed.
No long Doom run was repeated for that audit.
