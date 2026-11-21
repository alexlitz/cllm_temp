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
