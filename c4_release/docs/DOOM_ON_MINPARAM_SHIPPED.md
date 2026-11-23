# Doom on the SHIPPED min-param machines (llmvm-fp64) — measured, 2026-11-19

Question: can the shipped `alexlitz/llmvm-fp64` package (the real machine —
neural fetch/decode/one-hot dispatch, value-per-slot CAM memory, exact §593
MUL/bitwise cells) run the real Doom bytecode byte-exact?  This is a STRONGER
claim than the prior 30K-step evidence (`docs/MINFLOP_DOOM_AUDIT.md`), whose
compact-cell runner used a host-dict memory and verified only PC/AX/SP/BP.

## What was measured (all runs from a cwd containing `doom1.wad`)

| stage | what ran | result |
|---|---|---|
| **A. memory-model equivalence** | native `c4vm32` oracle (flat bytearray) vs the machines' value-per-slot model (pure-python replica, same syscalls) over the doom bytecode | **7,000,000 steps, (pc, AX) identical at every step; stdout equal (82 B)** — but the window contains only OPEN×7 / CLOS×1 / PRTF×2: **no READ fired**, so the byte-write→word-read hazard (below) is NOT covered by this stage |
| **B. ABI translation gate** | the translated instruction stream (8-byte-slot c4vm32 ABI → the machine's 4-byte-slot contract, `translate.py`) vs the doom-ABI replica | **60,000 doom steps, AX identical** at every source-mapped step (553,730 → ~861K instructions, 1.56×) |
| **C. the REAL machine** | `Fp64WholeFullISAVM` from the shipped package executing the translated stream, lockstep vs the machine-ABI replica: full committed state (pc, AX, SP, BP) compared **every step** | **47,000 translated steps (~30 K doom steps) identical at every step; 857 machine-steps/s** (matches the corpus-measured 793–810/s — the 861K-instruction code table costs nothing extra). Syscall EXECUTE crosses the machine's own I/O boundary, extended driver-side with LSEEK/FSTAT/PUTCHAR/GETCHAR handlers matching the oracle's services; args read at the translated 8-byte push spacing |
| **D. title frame** | — | **BLOCKED**, two independent measured reasons (below) |

## Why the title frame is blocked (measured, not guessed)

> **CORRECTED 2026-11-23 — see "B6" at the end of this file.**  Both numbered
> reasons below were wrong as written.  (1) This bytecode halts after
> **67,768,103** doom steps, not 114.9M (that figure belongs to a different
> build).  (2) The WAD parse does NOT need a byte-write→word-read: the code
> cited (`doom_run.c:53470-53472`) is the dead `W_Reload`; the live `W_AddFile`
> unpacks with bytewise `__rd32`, and the unshimmed value-per-slot memory
> passes it.  The first real byte→word load is at doom step 22,052,517.  The
> original text is kept below for the record.

1. **Runtime.** this bytecode's init-to-title is **114,852,806 steps**
   (`c4_min/doom_nameeq_work/nameeq_measure.json`), ≈ 178 M translated steps ≈
   **57 hours** at the measured 857 machine-steps/s.
2. **Memory model.** the WAD header parse does exactly the pattern the
   value-per-slot CAM cannot express: `read(handle, &header, 6*sizeof(int))`
   lays BYTES, then `lumpcount = header[4]` LI-loads a WORD
   (`doom_run.c:53470-53472`).  The oracle composes 4 little-endian bytes; the
   CAM returns the single byte-valued cell.  Stage A never reached a READ, so
   this is identified statically + by construction, not yet by trace
   divergence.  A byte-coherent fix exists (back the CAM with byte ground
   truth and maintain overlapping word views per write — a runtime memory
   shim, ~7 cell-writes per 4-byte store, no weight or datapath change) but it
   is NOT built; until it is, no value-per-slot machine can pass the WAD parse.

## What is verified vs what is not

Verified: the machine's datapath (fetch/decode/dispatch/ALU/memory CAM) is
byte-exact vs the reference for the first 47 K translated steps of real Doom
code (string/path setup region), at full-state granularity every step.  NOT
verified: any step past that window; the file-READ path on the real machine;
the framebuffer (never reached).  The ABI translation is mechanical and gated
(stage B), but it is a translation — the machine runs 1.56× the doom
instruction count.

## Files (branch `test/doom-on-minparam`, worktree doom-minparam)

- `c4_min/doom_minparam/m2_probe.py` — stage A harness (oracle vs slot model).
- `c4_min/doom_minparam/translate.py` — the ABI translator (+ rationale).
- `c4_min/doom_minparam/m3_translate_check.py` — stage B gate.
- `c4_min/doom_minparam/run_machine.py` — stage C driver (real machine,
  doom-syscall IO extension, lockstep gate).
- Assets (NOT committed, by path): bytecode
  `c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl`; WAD extracted from
  `variants/browser-e2e-checkpoint-pipeline:c4_release/web/programs/doom1.wad`.

## Extension (2026-11-20): 500,000 steps, still byte-exact

After fixing a driver bug (a double-`decode` on `rd_str` — `read_cstring` already
returns `str` — which had killed the first long run at ~240K steps at its first
PRTF-format), the shipped fp64 machine ran **500,000 translated steps (~318K doom
steps) with (pc, AX, SP, BP) identical to the replica at every step**: wall 774.4 s,
**646 machine-steps/s** (vs 857 on the shorter run — same machine, colder host).
Nothing else changed: same gated ABI translation, same oracle.

## 1M-step extension (2026-11-21)

After two further driver fixes (format-string encoding; progress-printer index
past the source map), the shipped fp64 machine completed **1,000,000 translated
steps** with **(pc, AX, SP, BP) identical to the replica at every step** and
**stdout lengths of 98 B each** — wall 2,363.2 s → **423 machine-steps/s** (rate
lower than the 500K run's 646/s: CPU contention from sibling agent processes).
Recovered log: `/tmp/mach_1m.log` (committed audit snapshot below).

*[draft — pending review; source audit 2026-11-21 UTC]* The legacy runner compares
only PC/AX/SP/BP at each transition. Its final stdout diagnostic compares neither
the bytes nor halt status; equal lengths do not establish equal output. The
saved log has no early-halt message and reaches its million-step success line.
A committed copy and the runner's audit-time hash are under
`analysis/campaign_audit/results/`. Those hashes were not captured at launch.

## B6 (2026-11-23): the byte-coherent CAM view shim — built, gated, and what it changed

*[draft — AI-written, pending review]*  Branch `test/doom-on-minparam`; files
`c4_min/doom_minparam/{bytecam,gate_bytecam,stage_a_bytecam,stage_b_bytecam,run_machine_bc,segments_bc}.py`;
result files under `c4_min/doom_minparam/results/bytecam_*`.

### What the shim is — and that it is DRIVER-SIDE

`bytecam.py` replaces the machine's memory object.  Ground truth becomes a
sparse byte store; the CAM's cell at address `c` is kept equal to the
little-endian word of bytes `c..c+3`.  A word store (SI, PSH, JSR, ENT, fstat)
rewrites 4 bytes and refreshes the 7 overlapping cells `a-3..a+3`; a byte store
(SC, file READ, data-segment init) rewrites 1 byte and refreshes 4 cells.  The
machine's read path is untouched: `ByteCoherentCAM` subclasses the package's
`SortedWholeCAMMemory` and inherits `read` verbatim, so LI gets the composed
word, LC gets its low byte, a pop gets the composed stack word.  One extra
control bit per step — "this store is a byte store" — is copied from the SC
lane of the machine's own decode one-hot by a `step` override.

**This is a driver-side shim, not one of the machine's designed cells.**  The
designed memory is one cell per address with one write per step; the fan-out
(up to 7 cell refreshes per store) and the byte ground truth have no
counterpart in the weight census (217 stored / 444 unrolled).  A designed
version would hold one row per byte and read four rows per LI; that is not
built.  Every result below that says "shimmed" carries this caveat.

### Gate 1 — a small C program, against the native oracle: PASS

`gate_bytecam.py` compiles a C program with the same compiler and ABI as the
Doom bytecode (819 instructions, 30 distinct opcodes).  It reads 16 bytes from
a file and loads them as words at aligned and unaligned addresses, patches one
byte inside a word, stores an unaligned word across two words, re-reads a file
range over existing words, reads `fstat`'s size word, sums 29 overlapping
unaligned word loads, and builds words from 8 single-byte stores.

| run | result |
|---|---|
| native `c4vm32` oracle | 2,030 steps, 25 stdout lines, exit `0xf433fff1` |
| **shimmed fp64 machine** (translated stream, lockstep vs an independent plain-bytes reference) | **2,891 translated steps, PC/AX/SP/BP/halt identical at every step**; 3 file READs; stdout == oracle; exit == oracle; **0 heap+data byte mismatches vs the oracle's memory**; cell invariant holds (466 cells) |
| unshimmed package machine (negative control) | halts, but **19 of 25 stdout lines differ** from the oracle and the exit code differs (e.g. `w0=11` instead of `w0=14131211`) |

So the gate discriminates, and the shim closes it.  Result:
`results/bytecam_gate.json`.

### Gate 2 — stage A rerun on windows that contain READs: PASS

`stage_a_bytecam.py` locks the native oracle to a pure-python model whose every
memory read returns one cell of the shim's cell model (`bytecam.ByteCells`, the
same class the machine-side CAM wraps).

| window | file READs inside | result |
|---|---|---|
| doom steps 0 – 12,000,000 | 4 READs, 32,274 bytes (header 12 B at step 8,142,793; directory 20,224 B at 8,143,253; two lump reads) | (instruction index, AX) identical at every step; stdout equal (3,701 B); **0 mismatches over all 251,658,240 heap+data bytes**; invariant holds over 240,961 cells |
| doom steps 0 – **67,768,103 = program HALT** | **631 READs, 1,009,722 bytes**; 128,001 PUTCHARs | identical at every step; both halt, exit 0; stdout equal (135,377 B, sha256 `f2a03561113d068a`); 0 heap+data byte mismatches; invariant holds over 1,373,253 cells; 18,810,333 word stores + 1,970,548 byte stores → 136,454,957 cell refreshes |

The stdout of that complete run contains the title framebuffer line; its
sha256 **including the trailing newline** is `2e883404…`, the canonical title
artifact (the raw 64,000 bytes hash to `23ab4a99…`).  This is a statement about
the oracle and the shim's memory MODEL, not about the machine.
Results: `results/bytecam_stage_a_12m.json`, `results/bytecam_stage_a_to_halt.json`.

### The correction this produced

Running the UNSHIMMED value-per-slot model against the oracle over the same
windows (the original stage A, extended) shows where the hazard really is:

* It does **not** bite in the WAD parse.  `W_AddFile` (doom steps 8,142,708 –
  8,794,466) reads the header and directory with bytewise `__rd32`; the
  unshimmed model is identical to the oracle through all of it.
* It first bites at **doom step 22,052,517** (instruction 292826, an LI): the
  oracle loads `0x4f4f5254` — the ASCII bytes `TROO`, the first sprite name,
  as one word — and the value-per-slot model returns `0x54`.
  (`results/bytecam_slot_model_divergence.txt`.)

The same thing on the REAL machine, checkpoint-started at doom step 22,040,000
(the machine did not execute the earlier steps in these two runs):

| machine | compared against | result |
|---|---|---|
| unshimmed package machine | plain-bytes reference | **diverges at translated step 31,863,185 = doom step 22,052,517**: machine AX `0x54`, reference AX `0x4f4f5254` (`results/bytecam_machine_unshimmed_hazard.json`) |
| shimmed machine | plain-bytes reference | **passes it**: 200,000 translated steps (doom 22,040,000 → 22,179,784) with PC/AX/SP/BP/halt identical at every step and full memory + stdout equal at both periodic checks; 434 steps/s (`results/bytecam_machine_shim_hazard_window.json`; run stopped by hand, so it has no end-of-run record) |

### The reference chain for the whole program

`stage_b_bytecam.py` locks the machine's lockstep reference (`FlatM3`: machine
ABI on the translated stream, plain bytes) to the oracle-gated shim model at
every doom instruction, for the whole program: **67,768,103 doom steps =
97,552,051 translated steps**, (doom index, AX, BP) identical at each, both
halt with exit 0, stdout equal (135,377 B), heap+data pages equal, framebuffer
line `2e883404`.  (`results/bytecam_stage_b_to_halt.json`.)  So: native oracle
≡ shim model (stage A) ≡ translated plain-bytes reference (stage B); the
machine is then locked to that reference.

### The machine through the WAD parse

Machine = `hf_release/c4-vm-minflop` `Fp64WholeFullISAVM`, B=1, CPU, 1 torch
thread, stack base `0x10000000` (the oracle's).  "Parse complete" = the
function frame that issued the first file READ (`W_AddFile`) returns.

| run | what the machine executed | result |
|---|---|---|
| **segment-parallel chain, shimmed** (`segments_bc.py`, 16 processes) | doom steps **0 → 8,140,000 = 11,471,990 translated steps**, in 16 segments | **every segment ok**: PC/AX/SP/BP/halt identical at every translated step, full memory + stdout equal at every periodic check and at the end; **every boundary linked** (machine end-state digest of segment *i* == start-state digest of segment *i+1*, over registers, all nonzero memory bytes, stdout, fd table).  281.9–298.4 verified steps/s per process, 2,417–2,641 s each (39,790 s summed), peak RSS 684 MiB per process |
| **next chain segment, shimmed** (start digest == previous end digest; still running when this was written) | doom steps 8,140,000 → 8,794,467 so far | header READ (12 B) and directory READ (20,224 B): machine AX == reference AX; **PARSE COMPLETE at translated step 12,423,925 (doom step 8,794,467)**; 951,936 translated steps with no divergence, 4/4 memory checks equal |
| checkpoint-started, shimmed (independent single process from doom step 8,140,000) | 951,936 translated steps to the same point | same two READs; **parse complete at the same step**; 9/9 memory checks equal; 286 steps/s.  Stopped by hand after the parse (no end-of-run record) |
| checkpoint-started, **unshimmed** package machine vs the value-per-slot replica | 1,100,000 translated steps (doom 8,140,000 → 8,900,224) | **parse complete at the same step, no shim needed**; registers identical every step, 11/11 memory checks + final memory (67,650 cells) + stdout (208 B) equal; 289.6 steps/s.  The value-per-slot replica is tied to the doom-ABI slot model through 9,000,000 doom steps (`m3_translate_check.py`), and that model to the oracle until step 22,052,517 |

So, with the stated method: **the shimmed machine is verified from program
start through the WAD parse — 12,423,926 translated steps (8,794,467 doom
steps) — and the parse completes.**  That is a segment-parallel result: 17
processes, each started from a reference checkpoint and each ending in a state
whose digest equals the next one's start; it is not one continuous machine
execution.  The longest single continuous shimmed process from step 0 is
reported below when it ends.

Checkpoint-started and segment runs are sound only together with the boundary
digests: a segment alone shows the machine reproduces the reference *given*
the reference state at its start.

### The machine through the WHOLE program — title frame, segment-parallel

The same chain was then extended to the end of the program
(`results/bytecam_chain_0_to_halt.json`, per-segment files in
`results/bytecam_segments/`):

| | |
|---|---|
| segments | **47**, every one ok, every boundary digest-linked |
| covered | doom steps **0 → 67,768,103 (program HALT)** = **97,552,051 translated steps** executed by the machine |
| compared | PC, AX, SP, BP, halt at every translated step; full memory + stdout every 200,000 steps and at each segment end; complete-state digest at every boundary |
| file I/O inside | all **631 READs** (1,009,722 bytes), 630 LSEEKs, 128,001 PUTCHARs |
| end state | machine **halted**, exit 0; final memory byte-equal (39 nonzero 64 KiB pages, 1,365,440 CAM cells, invariant holds); **stdout 135,377 bytes, sha256 `f2a03561113d068a` == the native oracle's** — it contains the 320×200 title framebuffer line whose sha256 (with newline) is the canonical **`2e883404`** |
| cost | 240,304 s summed over segments (66.8 CPU-hours), 282–442 verified steps/s per process (median 425), ≤ 726 MiB RSS per process; about 2 h 46 min of wall clock with up to 40 processes at once |

The first real byte→word load (doom step 22,052,517) lies inside segment
20,562,521 → 23,047,025, which passed.

**What this result is.**  The shipped fp64 machine, with a driver-side
byte-coherent memory shim and a driver-side ABI translation of the bytecode,
executed every one of the 97,552,051 translated steps of the Doom title run in
47 separate processes.  Each process started from a reference checkpoint;
each ended in a complete machine state whose digest equals the next process's
start state.  Under that chain the machine, started at step 0, goes through
exactly these states and prints the canonical title frame.  **It is not one
continuous machine execution**, and no frame-rate follows from it (66.8
CPU-hours for one frame).

**One finding on the way.**  The first run of the final segment matched the
reference for all 3,512,574 of its steps and then differed on the LAST
instruction of the program in the halt flag only: Doom ends with opcode 34,
which the source VM (`c4vm32`) treats as exit, while in the machine's ISA 34 is
the non-halting MALC library alias, so the machine did not halt
(`results/bytecam_final_segment_before_exit_opcode_fix.json`).  The ABI
translator now maps 34 → HALT (38); the tail (doom 65,283,598 → HALT) was rerun
as 8 linked segments with that translator and halts.  Segments before that
point ran with the earlier translator; the two translated streams differ only
at the four `exit()` sites, none of which executes before the final step (the
reference would have halted), so the executed instruction stream is the same.

**Longest single continuous shimmed process from step 0:** 3,584,000
translated steps (2,505,722 doom) in 9,001.5 s, 398.2 steps/s, registers
identical every step, 35/35 memory + stdout checks and the final check equal
(`results/bytecam_machine_shim_fromzero_continuous.json`; stopped by its wall
budget).

### Everything that is driver-side in these runs

1. the byte-coherent memory shim (`bytecam.py`) — replaces the memory object;
2. the ABI translation of the bytecode (`translate.py`, 553,730 → 863,695
   instructions), including the exit-opcode mapping above;
3. the syscall services for LSEEK / FSTAT / PUTCHAR / GETCHAR and the 8-byte
   argument spacing at the machine's I/O boundary (`run_machine.py`
   `DoomIO`), plus two log-table names (`isa.NAMES[64/65]`);
4. checkpoint seeding and lockstep comparison (`run_machine_bc.py`,
   `segments_bc.py`).

The machine's fetch, decode, one-hot dispatch, ALU cells, CAM read and
register commit are the package's, unmodified.

### What is still not shown

* A designed-cell (in-weights) byte-coherent memory.  The shim is driver-side.
* One continuous machine process for the whole program (97.6M translated
  steps is about 2.5–4 days at the measured 282–442 steps/s).
* A frame rate.  Nothing here is a throughput claim for Doom.
* The fp32 package with the shim (not run).
* Gameplay frames; this bytecode renders the title frame and exits.

## B6 follow-ups (2026-11-23)

*[draft — AI-written, pending review]*  Verdicts below are read from the named
log / JSON files.

### "Never executed": the four `exit()` sites, counted over the full run

`count_exit_sites.py` single-steps the whole program on two independent traces
and counts every execution of each source-opcode-34 site
(`results/bytecam_exit_site_execution_counts.{json,log}`):

| trace | steps | executions at doom index 4942 / 19592 / 19652 / 19792 | before the final step |
|---|---|---|---|
| native `c4vm32` oracle | 67,768,103 | **0 / 0 / 0 / 1** (the one at step index 67,768,102, the last) | **0** |
| machine's lockstep reference (translated stream; sites at translated index 7308 / 29552 / 29643 / 29839) | 97,552,051 | **0 / 0 / 0 / 1** (at step index 97,552,050, the last) | **0** |

The script also asserts that the old and fixed translations differ at exactly
those four translated indices.  So the 39 segments that ran with the old
translator executed the same instruction stream they would have under the
fixed one, and none needed a rerun.

### fp32 package with the shim — small-C gate: PASS

Machine = `Fp32LimbFullISAVM` from the pkg-fp32 worktree
(`.claude/worktrees/pkg-fp32/hf_release/c4-vm-minflop-fp32`), B=1, CPU, one
thread.  The shim is the same rule in the fp32 memory's own storage
(`bytecam.make_machine_classes_fp32`: `HalfLimbByteCoherentCAM` subclasses the
package's `HalfLimbCAMMemory`, keeps its `read` verbatim, and writes the
composed word cells as two fp32 16-bit halves; the store-width bit is the SC
lane of the machine's own one-hot).  Driver-side, as for fp64.

Same gate program as fp64 (`gate_bytecam.py --machine fp32`,
`results/bytecam_gate_fp32.{json,log}`):

| run | result |
|---|---|
| shimmed fp32 machine vs plain-bytes reference | 2,891 translated steps, PC/AX/SP/BP/halt identical at every step, 5/5 memory checks + final memory equal, 3 READs, both halt; stdout == native oracle, exit == oracle (`0xf433fff1`), **0 heap+data byte mismatches vs the oracle**; invariant holds (466 cells); 21.4 verified steps/s |
| unshimmed fp32 machine (negative control) | halts; **19 of 25 stdout lines differ**, exit differs |

### fp32 package with the shim — the Doom window around the first byte→word load

Checkpoint-started from the reference at doom step 22,050,000 (the machine did
not execute the earlier steps).  One process, one thread
(`run_fp32_hazard_window.sh`; `results/bytecam_fp32_{shim,unshimmed}_hazard_window.{json,log}`).

| fp32 machine | compared against | result |
|---|---|---|
| **shimmed** | plain-bytes reference | **OK**: doom 22,050,000 → 22,060,000 = 14,665 translated steps, PC/AX/SP/BP/halt identical at every step, 7/7 memory + stdout checks and the final check equal, machine end-state digest == reference digest; includes the load at doom step 22,052,517; 21.7 verified steps/s, 927 MiB peak RSS |
| unshimmed (negative control) | plain-bytes reference | **diverges at translated step 31,863,185 = doom step 22,052,517** (instruction 292826, LI): machine AX `0x54`, reference AX `0x4f4f5254` — the same step and values as the fp64 machine |

Not run on fp32: anything outside this 10,000-doom-step window with the shim,
and no chain to step 0 (at ~22 steps/s the whole program is roughly 50
CPU-days).

### One continuous fp64 run from step 0 — started, not finished

`launch_continuous_fp64.sh` runs a single detached process (one thread) with the
shim and the fixed translator, lockstep-checked every step, from step 0 toward
HALT at 97,552,051 translated steps.  Files are under
`~/c4_runs/doom_fp64_continuous/`: `run.log` (a line per 100,000 steps),
`progress.json` (rewritten every 100,000 steps: `translated_step_abs`,
`verified_steps_per_s`, `divergence`, `updated_utc`), `machine.ckpt` (the
machine's own state every 250,000 steps, written only right after a full
memory + stdout equality check).  Re-running the script resumes from that
checkpoint; on resume the reference re-runs to the same step and its
full-state digest must equal the checkpoint's.

Started 2026-11-23 19:40 UTC.  At 19:52 UTC it had verified 300,000 translated
steps with no divergence at about 420 steps/s; at that rate the run needs
about 2.7 days.  **No result is claimed from it until `run.log` ends with
`OK:` and `progress.json` shows `"halted": [true, true]`.**
