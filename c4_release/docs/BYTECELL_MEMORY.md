# Byte-addressed memory as a designed cell of the fp64 machine (2026-11-23)

*[draft — AI-written, pending review]*

Branch `selfemu/ownforward-fp64`. Code: `c4_min/bytecell/` (a variant; the
shipped package `hf_release/c4-vm-minflop` is imported and not modified).
Result files: `c4_min/bytecell/results/`.

## Why

The shipped min-param machines keep one value cell per address, so bytes laid
by `SC` or a file `READ` cannot be loaded back as a word. Doom needs that from
doom step 22,052,517 on. Until now the fp64 machine got past it only with a
driver-side shim (`c4_min/doom_minparam/bytecam.py`): byte ground truth held
outside the machine, and up to 7 composed word cells rewritten per store. That
shim has no counterpart in the weights.

## The cell

`bytecell.ByteMemoryCAMCell` extends the census's `MemoryCAMCell`:

- **Store table:** one row per byte, `(byte address, byte value)`, append-only.
- **Word store** (SI, PSH, JSR, ENT): the value is decomposed into its four
  little-endian bytes (`x_{k+1} = floor(x_k / 256)`, `byte_k = x_k − 256·x_{k+1}`)
  and four rows are appended at `a, a+1, a+2, a+3`.
- **Byte store** (SC): one row. Rows 1–3 are switched off by the SC lane of the
  machine's own decode one-hot (`active_k = wact · (1 − SC)`).
- **Word read** (LI, the pop, LEV's two frame reads): four byte reads at
  `a..a+3`, each the unchanged nibble-match CAM read (latest matching row wins,
  0 if none), summed with place values 1, 2⁸, 2¹⁶, 2²⁴. LC takes the low byte
  through the existing mask.

There are no composed word cells and no store touches a neighbouring address.
The machine class `ByteAddrFp64VM` is the shipped `Fp64WholeFullISAVM` with
this memory, the SC-lane gate, and an I/O boundary shim that keeps the store
width (the shipped boundary shim drops it).

## Cost

Census script and convention unchanged (`examples/clever_fp64_machine_census.py`;
the memory head is one shared cell, stored once). Computed by
`python -m c4_min.bytecell.bytecell`.

| | shipped | byte cell | change |
|---|---|---|---|
| memory cell positions | 10 | 21 | +11 |
| whole machine, stored | 217 | 228 | +11 |
| whole machine, unrolled (shared head, the census convention) | 444 | 455 | +11 |
| whole machine, unrolled if the 4 heads, 3 decompose rounds and 3 gated rows are each counted separately | 444 | 495 | +51 |
| distinct values | 21 | 25 | +4 (−256, 1/256, 65536, 16777216) |

The +11: 4 place values, 3 address offsets, 3 decompose weights, 2 gate weights.

Per-step work:

- **Reads.** The step function has 4 distinct word reads (`mem[SP]`, `mem[AX]`,
  `mem[BP]`, `mem[BP+4]`), so 4 head evaluations become 16. The runtime
  actually calls `read` 6 times per step (two reads are repeated by the
  full-ISA subclass), so it measured 24 byte-head reads per step.
- **Rows.** A word store appends 4 rows where the shipped machine writes 1
  cell. Measured: 119,076 rows for 34,701 stores on the corpus (3.4×);
  293,199 rows for 93,402 stores in the Doom window (3.1×).
- **Depth.** Not measured in the census's realised-layer convention. The
  compose is a linear sum of four head outputs. The decompose as written is
  three sequential floor units; a parallel form exists but needs two more
  constants.

## Is the runtime shortcut equal to the cell?

The runtime does not run attention over rows; it keeps a sparse byte array.

Argument: a byte read in the cell returns the value of the last row whose
32-bit address equals the query (all 8 nibbles match), or 0 if there is none.
The byte array holds, at each address, the last value written there, or 0. By
induction over appended rows these agree. The compose and decompose are exact
in fp64 (all values below 2³², scaling by powers of two).

Check: with `audit=True` the memory also keeps the row log and evaluates every
word read and every store decomposition through the cell, raising on any
difference.

| run | word reads through the cell | stores through the cell | differences |
|---|---|---|---|
| gate 1 (small-C program) | 17,498 of 17,498 | 1,477 of 1,477 | 0 |
| gate 2 (full corpus), audited run | still running: first 700 programs (28,617 steps) done with every read audited | same | 0 so far; final verdict will be in `/tmp/bytecell_gate2_audit.log` and `results/gate2_corpus_audit.json` |

Not covered by the audit: runs seeded from a checkpoint (gate 3), because a
seeded start has no row log. The select itself (take the last row with a full
match) is the same hard select the shipped cell uses; this work adds no new
assumption there.

## Gates

**Gate 1 — small-C byte/word program, no driver shim: PASS.**
`gate1_smallc.py`; same program, compiler, native `c4vm32` oracle and
plain-bytes lockstep reference as the shim's gate. 2,891 translated steps with
PC/AX/SP/BP/halt identical at every step; stdout and exit code equal to the
native oracle; 0 heap/data byte mismatches; 3 file READs. The unshimmed shipped
machine still fails the same program (19 of 25 stdout lines differ).
Result: `results/gate1_smallc.json`.

**Gate 2 — full 1,096 corpus, per-step state: PASS (plain run).**
`gate2_corpus.py` runs the shipped machine and the byte-cell machine in
lockstep on every program. 1096/1096 programs halt with the expected exit code
and equal stdout; 84,908/84,908 steps equal on PC/AX/SP/BP/halt.
Result: `results/gate2_corpus.json`. Limit: the corpus contains no SC stores
(its 6,576 byte stores are all the initial argv string), so it tests that word
programs are unchanged, not the byte path. Gate 1 and gate 3 test the byte path.

**Gate 3 — Doom window around doom step 22,052,517, no driver shim: PASS.**
`gate3_doom_window.py`, checkpoint-started at doom step 22,040,000 exactly as
the shim's hazard-window run (the machine did not execute the prefix).
200,000 translated steps (doom 22,040,000 → 22,179,784) with PC/AX/SP/BP/halt
identical at every step; 4/4 full-memory + stdout checks equal; final memory
equal (33 nonzero 64K pages); the digest of the complete end state is the same
from the machine and the reference (`89355458…`). 460 verified steps/s
(the shimmed machine measured 434 on the same window, on a differently loaded
host). The window contains 66,599 word stores and 26,803 byte stores.
Result: `results/gate3_doom_window.json`.

## Not done

- The title frame has not been rerun on the byte-cell machine; only the window
  above.
- No continuous run from step 0.
- No fp32-limb variant.
- Address wrap at 2³² is implemented but not exercised by any gate.

## Proposed package change (not applied)

1. `fp64_whole.py`: replace `SortedWholeCAMMemory` with the byte-row memory
   (`ByteRowMemory`); set its SC gate from the decode one-hot in `step`.
2. `vm_fullisa.py`: make `_CAMemShim.store_int` pass the width through, so
   READ lays byte rows and word-valued syscalls lay four.
3. `abi.py`: lay the argv pointer array as words (four byte rows each), and
   change `ref_trace_compiler_abi` to plain byte memory. Its current
   value-per-slot model would otherwise disagree with the machine on any
   byte→word program.
4. Census: memory cell 10 → 21 positions; headline 217 → 228 stored,
   444 → 455 unrolled, 21 → 25 distinct.
5. Re-run the package's own gates (corpus sample, self-host, self-emulation)
   after the change; none of them has been run against this variant except the
   corpus.
