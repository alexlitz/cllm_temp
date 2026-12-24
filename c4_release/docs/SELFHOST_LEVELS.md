# SELFHOST_LEVELS — the kinds of self-hosting, told apart

*[draft — AI-written, pending review]*

Branch `feat/selfhost-levels-minparam` (worktree `~/c4_wt/selfhost-levels`, off
`minflop-canonical` 903de11e). This file is the **shared taxonomy**: the 0.5B levels
agent (`feat/selfhost-05b-levels`) fills the 0.5B column with the same definitions. The
fp64 / fp32 cells are filled here. No stored weight and no package file was changed.

## 1. Definitions

Terms. **Machine** = one of the three canonical models in one execution **form**:

* **R** = the state-vector runtime package (`hf_release/c4-vm-minflop`,
  `c4-vm-minflop-fp32`; `Fp64WholeFullISAVM` / `Fp32LimbFullISAVM`, one `step()` per VM
  instruction, memory in the package's CAM shim);
* **F** = the 35-byte-token frame network (`c4_min/minparam_frames`, shared frame + I/O
  protocol, one forward per token, memory = attention over emitted frames);
* **Q** = the 0.5B Qwen2 (35-byte frames, `input_ids` only).

**Compiler C0** = the seed: `system_prompt.c` (= `examples/transpiler_m5/selfhost.c` plus a
data-segment listing, 1,016 lines, reads its source with `read(0, …)`, prints the result
with `printf`) compiled ONCE by the host compiler `compiler32` into
`system_prompt.json` (6,379 code words + 456 data bytes; equal to
`compiler32.compile_c(system_prompt.c)` word for word, checked). **Host compiler** =
`compiler32.compile_c` (c4.c at WORD = 4). Equality of bytecode means: every code word
equal mod 2^32 **and** every data byte equal (both are compared here; the earlier gates
compared code only, see §4.1).

Every level requires that every step / token the machine emits is verified against the
reference (plain run, or sound speculation whose accepted prefix is proven equal to the
plain run). A level names **its host assists** — anything the host does besides feeding
tokens / bytes and routing them.

| level | name | passes when |
|---|---|---|
| **L1** | compile-a-program | the machine runs a compiler (C0 or a machine-made one) on a user program's C source; the listing it outputs equals the host compiler's bytecode for that source; the listed program then runs on the machine with the right exit code / stdout. Record: which compiler (original READ/PRTF `system_prompt.c`, or a memory-I/O variant), how source enters (stdin bytes / tokens, or initial memory) and how bytecode leaves (stdout / output frames, or memory), and every host assist. |
| **L2** | compile-the-compiler | the machine, running C0, compiles **the compiler's own source**; the produced compiler C1 equals the host compiler's bytecode for that source (code and data). Since C0 is itself the host's compile of that source, C1 == C0 is a fixed point. |
| **L3** | bootstrap | C1 — **read from the machine's own output**, not from the host — is loaded and run on the machine. **L3a**: C1 compiles user programs (== host) that then run. **L3b**: C1 compiles its own source again; C2 == C1 (second-generation fixed point). |
| **L4** | self-hosted toolchain end to end | after the seed C0, no host compiler is used anywhere: seed → (L2) C1 → (L3b) C2 → C2 compiles programs → they run, all on the machine; the host compiler appears only as an independent check. The remaining host roles are listed. |
| **L5** | self-simulation | the machine runs a C program that implements **the network itself** (its step / forward function, with its cells or weights as data), and that simulated network executes a target program, checked step by step against the real network. **L5a** mechanism form: the C program reproduces the network's cells and attention logic (CAM score-and-argmax over the write log, one-hot decode, mul-add commit) with integer arithmetic, not the literal float ops. **L5b** literal forward: the C program evaluates the network's actual stored weights with the network's float operations, bit-exact (every intermediate value equal to the real forward's). **Depth d**: the simulated network itself runs the C simulator (d = 2), and so on. |

Not a level (kept separate, as the owner asked): **ISA self-emulation** — the machine runs
a c4 *bytecode interpreter* written in C (depth 2, 3, …). It is interpretation of the ISA,
not of the network.

### 1.1 Host roles common to all R-form runs (stated once)

* **Text-level stdlib link**: `api.link_stdlib` appends `stdlib/memory.c4` (malloc, free,
  memset, memcmp) to the source when it calls one of them without defining it; the
  machine then compiles the library with the program (compiler32 does the same append).
* **Loader** (`api._load_words`): splits each listed word into op and 24-bit signed imm;
  `abi.tag_syscalls` folds the syscall's following `ADJ` argc into its imm and divides
  LEA/ENT/ADJ byte offsets by 4 (the runtime's slot units); lays out argv (`["cc"]` for a
  compiler); prepends the 4-instruction `main(argc, argv)` start stub and relocates branch
  targets by +4; places data bytes at 0x10000.
* **Listing parse**: the decimal numbers of the accepted stdout are split into NCODE,
  words, NDATA, data.
* **I/O boundary**: READ / PRTF / OPEN / CLOS are executed by the package's shipped
  `CompilerABINeuralIO.dispatch` (neural stdin) — the same boundary the plain runtime uses.
* **Speculation** (when used): an untrusted draft proposes steps; only the verifier's
  accepted prefix counts (§3).

## 2. The table

Legend: **PASS** = gate passed as stated, with the verification named; **—** = not done,
reason in the footnote; *derived* = computed from a measured rate, not run.

Rows = levels, columns = model × form. **R** = runtime package (state vector), **F** = 35-byte
frame network. 0.5B column: `SELFHOST_05B_LEVELS.md` (branch `feat/selfhost-05b-levels`).

| level | fp64 R | fp32 R | fp64 F | fp32 F |
|---|---|---|---|---|
| **L1** compile a program | **PASS** 3/3 [^l1r] | **PASS** 3/3 [^l1r] | **PASS** 3/3 [^l1f] | **PASS** 3/3 [^l1f] |
| **L2** compile the compiler | **PASS** 22,455,206 steps [^l2r] | **PASS** 22,455,206 steps [^l2r] | **PASS** (GPU verifier): 1,049,360,306 tokens / 29,981,723 steps exact, listing == compiler32 (sha `429054a9…`), 3,341 s, 314K tok/s [^l2fgpu] | bounded build: **FAIL at the fp32 position horizon** [^l2f32]; **unbounded build: PASS** (GPU verifier): 1,049,360,306 tokens exact, listing == compiler32 (sha `429054a9…`), 3,481 s, 301K tok/s [^l2fgpu] |
| **L3a** machine-made C1 compiles programs | **PASS** 3/3 [^l3r] | **PASS** 3/3 [^l3r] | **PASS** 3/3 (GPU verifier), **no host link**: C1 from the network's own L2 listing (host-free seed, §12) [^hf]; earlier: 3/3 with compiler32's symbol table (host assist, §11.1) | **PASS** 3/3 (GPU verifier, unbounded build `b0b4387d`), no host link [^hf]; also 3/3 with compiler32's symbol table (host assist; C1 from a fp32 selfio L2, 1,152,598,896 tokens exact, §11.2) [^l3af32] |
| **L3b** C1 compiles itself, C2 == C1 | **PASS** C2 == C1 [^l3r] | **PASS** C2 == C1, 22,455,206 steps, 14,865 s [^l3b32] | **PASS** (GPU verifier, unbounded build): 901,932,921 tokens exact, C2 == C1 == compiler32, 2,495 s [^hf] | **PASS** (GPU, unbounded): 901,932,921 tokens exact, C2 == C1 == compiler32, 2,568 s [^hf] |
| **L4** no host compiler after the seed | **PASS** [^l4r] | **PASS** 3/3 [^l4r32] | **PASS** 3/3 (C2 compiles one-liner / if-else / loop, exits 42 / 10 / 45) [^hf] | **PASS** 3/3, exits 42 / 10 / 45 [^hf] |
| **L5a** mechanism-form self-simulation, depth 1 | **PASS** 10 programs [^l5a] | **PASS** 8 programs [^l5a] | **PASS** at the token interface (the 0.5B's own-step emulator run on the unbounded build `a0edd29c`): `addsi`, `cnt5` (9,872,451 tokens exact, emulated 771 tokens == the real network's stream), `sum` (the ISA self-emulation guest, 139 steps: 117,074,756 tokens exact, emulated 4,866 tokens == the real network's stream); mixed F the same; §14 (2026-12-23). A cell-level mechanism emulator: not built [^l5a] | **PASS**, the same gate on `514959f5` (§14) |
| **L5a** depth 2 | — not run [^l5a] | — | — | — |
| **L5b** literal float forward | **PASS** (wave 8): imm2, addsi, cnt5. The fp64 package, every step verified by its own lanes, runs the L5b program over llmvm-fp64's **frame-form** weights; inner tokens == the real stream. A literal forward of the R step itself is not built (`SELFSIM_L5B.md` §7) | **PASS** (wave 8): imm2; addsi; cnt5 (wave 8b, 791,966,516 outer steps) (`SELFSIM_L5B.md` §7) | **PASS** fp64 on fp64, targets imm2 + addsi [^l5b] | **PASS** fp32 (unbounded build) on itself, imm2 + addsi [^l5b] |

[^l1r]: `levels.py l1` (`results/fp64_l1_local.json`, `fp32_l1_local.json`): C0 (the shipped
    `system_prompt.json`) on the shipped package datapath, every step verified by
    `chain_verify` (sound rule), source on stdin **without** NUL, listing from the accepted
    stdout; **code and data == compiler32** for one-liner / if-else / loop (17,744 / 65,216 /
    74,602 steps incl. 25 / 173 / 199 I/O); the compiled programs, also verified, exit 42 / 10
    / 45. Host assists: §1.1. Compiler: original READ/PRTF `system_prompt.c`; source in as
    stdin bytes (READ), bytecode out as printf'd decimal text.
[^l1f]: `frames_selfhost.py` (`results/frames_{fp64,fp32}_*_local.json`): the original
    compiler linked by `io05b_link.compile_io` (7,125 instructions incl. the neural libc) on the
    frame I/O network (neural mode; fingerprints fp64 `74cb0371`, fp32 `fe150408`), source as
    stdin rows + EOF without NUL, listing out as `</think> BYTE <think>` frames; sound chunked
    verify (`perf/spec-frames` fd4ab502 `batch.speculate`), every emitted token == the
    reference stream, compared on the fly: 810,951 / 3,421,741 / 3,914,226 tokens
    (23,170 / 97,764 / 111,835 steps), ~11.8K–13.9K tok/s, 1 CPU thread. Listing from the
    network's own stdout: **code and data == compiler32**; the compiled program runs exact on
    the frames, exits 42 / 10 / 45. Host assists: the host link step `compile_io` (compiler32 +
    libc source + site rewriting + data rows), prompt building, routing.
[^l2f32]: `frames_selfhost.py --kind fp32 --src self`: every token exact through **16,000,320**
    emitted tokens (457,152 steps of the 29,981,723-step self-compile), then the fast
    evaluator's support assertion fails (`gather_byte#72: support flag != 1`) before the next
    progress mark. Prompt ≈ 100K tokens, so this is where positions pass 2^24 = 16,777,216, the
    fp32 build's stated exact-position limit (`MINPARAM_35BYTE_FRAMES.md` §1). By design: the
    fp32 frame build cannot run a 1.05·10^9-token program without position re-basing / compaction.
    Log `results/logs/frames_l2_fp32.log`.
[^l3f]: (Superseded by §12, which removes the link step.) The frame path's compiler is linked by `io05b_link.compile_io`, which rewrites PRTF/READ
    sites to the neural libc using **compiler32's symbol table** (function addresses of
    `__lib_printf`, `__raw_inreq`, `main`). The machine's listing has no symbol table, so a
    machine-made C1 cannot be linked for the frames without the host compiler. Options: the
    compiler emits its symbol table (a compiler change), or a frame build whose PRTF/READ are
    native ops (as in R). Not done.
[^l2r]: `parallel.py` (results `fp64_l2par_local.json`, `fp32_l2par_local.json`): C0 runs on the
    shipped package datapath with `system_prompt.c` + `stdlib/memory.c4` (37,998 bytes) on
    stdin; 22,455,206 steps verified (937 before the 2 READs, 18,899,391 compute, then the
    printf phase), cut into 4 chained segments (§3.1), every step under the sound rule. The
    accepted stdout lists **6,379 code words and 456 data bytes == compiler32's compile of the
    same source == C0** (listing sha `429054a9…`, both machines). Wall 15,989 s (fp64, B=128) /
    24,783 s (fp32, B=256), 4 processes × 2 threads, nice 15, load 70–140; 1,404 / 906
    verified steps/s aggregate. Neural stdin read bounded as §4.2.
[^l3r]: C1 is read from the L2 result file, i.e. parsed from the machine's accepted stdout, and
    loaded with the package loader (§1.1). L3a (`levels.py l3`, `fp64_l3a_local.json`,
    `fp32_l3a_local.json`): C1 compiles the three programs, code and data == compiler32, the
    programs run verified, exits 42 / 10 / 45 (17,744 / 65,216 / 74,602 steps, the same counts as
    C0 — C1 is word-identical to C0). L3b (`parallel.py --compiler … --key c1`,
    `fp64_l3bpar_c1_local.json`): C1 compiles its own source on the machine, 22,455,206 steps,
    5 chained segments, 8,825 s; **C2 == C1 == compiler32** (sha `429054a9…`).
[^l4r]: The chain seed → C1 → C2 → programs ran entirely on the machine with no host compiler
    after the seed: C0 (`system_prompt.json`, built once by compiler32) → L2 → C1 → L3b → C2 →
    `levels.py l3 --key c2` (`fp64_l3a_c2_local.json`): C2 compiles one-liner / if-else / loop,
    == host, programs exit 42 / 10 / 45. compiler32 was used only as the independent check.
    Remaining host roles: the stdlib text append, the loader (24-bit imm decode,
    `tag_syscalls` argc fold + LEA/ENT/ADJ ÷4, argv layout, 4-instruction start stub, branch
    +4 relocation, data placement), parsing the decimal listing, the I/O boundary executor,
    and the speculation draft (untrusted).
[^l2f64]: `frames_selfhost.py --kind fp64 --src self` (frozen worktree q2, log
    `selfhost-levels-q2/.../results/frames_fp64_self_local.log`, not committed): progress marks every
    10M tokens, `bad: null` at all 21 marks through **210,000,000** tokens (6,000,000 steps,
    36,462 s, 5.8K tok/s, cache 1.33M rows); the process died in the ~2026-11-26 reboot before the
    run ended. Not re-run here.
[^l3b32]: *[draft — AI-written, pending review]* Re-run 2026-12-17 on branch
    `feat/selfhost-levels-rerun` (the Nov run died in the reboot with its last segment at 4,512,200
    accepted steps and produced no C2): `parallel.py --machine fp32 --P 8 --workers 2 --B 256
    --B-last 64 --K 512 --last-frac 0.3 --compiler results/fp32_l2par_local.json --key c1
    --ckdir …` (`results/fp32_l3bpar_c1_rerun.json`, logs `fp32_parallel_rerun.log`,
    `logs/fp32_l3b_rerun_main.log`). C1 is parsed from the fp32 L2 run's accepted stdout. **22,455,206
    steps verified** under the sound rule (2 READ + the PRTF phase), 8 chained segments, chain
    checks all true: 7 compute segments of 2,588,672 steps (662–1,038 s each, 2.5K–3.9K steps/s)
    + the last segment (4,333,565 steps incl. the printf phase, 14,829 s). **C2 == C1 ==
    compiler32**, code and data (6,379 words / 456 data bytes, sha `429054a9…`). Wall 14,865 s, 2
    worker processes × 2 threads, nice 15 (1,511 verified steps/s aggregate). No segment needed a
    resume (checkpoints were written; `resumed` all null).
[^l4r32]: *[draft — AI-written, pending review]* 2026-12-17: seed C0 → fp32 L2 (C1, from the
    machine's stdout) → fp32 L3b (C2, from the machine's stdout, [^l3b32]) → `levels.py l3 --machine
    fp32 --c1 results/fp32_l3bpar_c1_rerun.json --key c2` (`results/fp32_l3a_c2_rerun.json`): C2
    compiles one-liner / if-else / loop on the fp32 runtime, every step verified (17,744 / 65,216 /
    74,602 steps), **code and data == compiler32**, the compiled programs run verified and exit 42 / 10
    / 45. compiler32 used only as the independent check. Host roles as [^l4r].
[^l5a]: §6.1.

*[draft — AI-written, pending review]* **Frames batch evaluator on the unbounded builds**
(2026-12-17, needed for fp32 F L2 past 2^24): `batch.py` now takes the positional lane mod
pos_mod, the ALiBi distance as an exact integer clipped to dcap, (D) dominance pruning for capped
heads, and `start_pos` (core.Runner semantics). `batch_unbounded_check.py`
(`results/batch_unbounded_check.json`): **PROVEN 149/149 as expected** — 88-corpus programs on the
fp64 / fp32 unbounded builds from rows 0, 2^24−3000, 2^31+5 with honest and shift1 drafts exact;
the long_run program on the cam_dcap=2048 test builds exact with pruning and diverging without
(fp64 at token 232,546, as the core.Runner control); the bounded fp32 build from 2^24−3000
diverges. Bounded builds unchanged: frames fp64 / fp32 one-liner re-run PROVEN, 810,951 tokens
(`frames_*_oneliner_idcheck.json`).
[^l5b]: §6.2 (blockers), §6.3 (built: `SELFSIM_L5B.md`).

[^l2fgpu]: *[draft — AI-written, pending review]* §11 (GPU frame verifier, 2026-12-17).
[^l3af32]: *[draft — AI-written, pending review]* §11.2 (2026-12-18): fp32 selfio L2 on the c4-24bit libc
    (1,152,598,896 tokens exact, listing == compiler32), then L3a with that C1: 816,411 / 3,439,381 /
    3,933,756 tokens exact, listings == compiler32, exits 42 / 10 / 45.
[^hf]: *[draft — AI-written, pending review]* §12 (2026-12-18): self-contained compiler source `selfhost_hostfree.c`; the host only loads the listing (c4 loader), feeds rows and parses stdout — no symbol table, site rewriting, DLEN patch or stdlib append. New seed, so L2 was re-run: 901,932,921 tokens exact, C1 == C0.

## 3. Verifier for the long runs (`analysis/selfhost_levels/chain_verify.py`)

`io_hybrid.run_io` (the self-host speculation of SPECULATION_ALL_MODELS §3.2) drafts the
whole run first and keeps a full memory checkpoint per segment; on the self-compile
(≈ 21M steps, tens of thousands of live cells, thousands of PRTF steps) that is tens of GB
(a measurement attempt here reached 47 GB RSS and was killed). `chain_verify.py` applies the
same acceptance rule window by window, so memory is bounded by one window:

* the run is a sequence of **pieces**, drafted from the trusted state at the window start:
  compute pieces (end at an I/O op, at HALT, or after (b−1)·K+1 steps when b lanes are left,
  the last step being a one-step tail segment whose seed is the piece's end state) and I/O
  steps;
* one `SegmentPack` + `verify_pack` (default sound rule C1–C7, `fast_c3` sorted seam
  compare) per window; **C0′** per compute piece (its first checkpoint — registers and
  non-zero memory — equals its trusted start); **C3-END** for pieces ending at I/O; the I/O
  step is executed by the shipped `CompilerABINeuralIO.dispatch` on the verified pre-state;
* acceptance in program order; the run stops at the first failure.

The soundness argument is the one of `pipelined_tier2` (C0′ chaining of chunks) and
`io_hybrid` (C3-END + executor between stretches), composed. Negative controls:
`negative_controls.py` (§5).

**Negative controls** (`negative_controls.py`, both machines, `results/*_negative_controls.json`):
on the one-liner compile with B=4, K=64 (so windows split, pieces end at I/O and seams occur
every few hundred steps) the honest draft is accepted to a verified HALT (17,744 steps) and
five wrong drafts stop at a correct prefix with the predicted check: register lie → C1 (401),
memory lie in a tail checkpoint → C3 (384), memory lie at an I/O op → C3-END (900), wrong
piece start → C0′ (576), false HALT claim → C5 (192). Identical on fp64 and fp32.

**Verifier-side memory read** (`sorted_mem.py`): the lanes' seeded base table (≈ 38K live
cells here) is read by per-lane `searchsorted` instead of the all-pairs compare; the same
function when a lane's base table has unique addresses, which `reset` asserts. Random-table
self-test: 0 mismatches vs the original `DeviceLog.read`.

### 3.1 Parallel chained segments (`parallel.py`)

The self-compile is ~19M compute steps between the last READ and the first PRTF. An
untrusted draft fixes boundary states D_p at t0 + p·L (L a multiple of K); segment p is
verified by its own process from D_p and stops exactly L steps later at a verified tail
checkpoint E_p; the last segment starts with the executor state (stdin consumed, syscall
count, empty stdout) set and runs to a verified HALT. The main process then requires
E_p == D_{p+1} exactly (registers and every non-zero memory cell) and that segment 0's executor
really ended in the assumed state. Controls (`parallel_negative.py`, loop compile, P=3): honest
passes; a one-cell change in D_1, a register change in D_1 and a wrong assumed stdin position
each fail the chain.

## 4. Existing evidence, classified (read, not rerun unless stated)

| evidence | what it actually is | level / form | caveats found here |
|---|---|---|---|
| fp64 "20.93M-step chain, 4-way byte-exact" (`TRANSPILER_M5_REPORT.md`, task #969) | `examples/transpiler_m5/selfhost.c` (= `system_prompt.c` minus the data listing) compiling **its own source** (self-contained input, inline bump `malloc`), 20,961,313 steps (20,932,265 non-I/O verified + 29,048 I/O); listing == `selfhost_ref.py` == compiler32 (6,049 instructions) and the self-compiled compiler, *executed*, compiles a gcd probe == gcc-built selfhost | **L2** (fp64, research cell) + an L3a-shaped check **on the Python reference VM, not on the machine** | (1) the verifier is `Fp64FusedVerifyCell` from `examples/coreutils_fp64_gpu_fused`, not the shipped package `step()`; (2) memory reads are injected from the draft (`_Fp64InjectedCAM`) and acceptance is per-step registers + writes vs the draft — the register-only rule that `PROOF_FASTPATH_SOUNDNESS` S1 shows is unsound against an arbitrary draft (the draft here was the honest reference, so the run is not wrong, but it is not a sound-rule verification); (3) gate 5 ran the produced compiler on `ref_trace_compiler_abi` (Python), so it is not L3; (4) the blog's "2.92 s" is the warm verify time on GPU, excluding the 51 s CPU draft. Not re-run (the soundly verified L2 replaces it, §5). |
| fp64 / fp32 one-liner, if/else, loop (`selfhost_pkg.py`, `test-fp64-selfhost-*`, `fp64h-selfhost-*`, `test-fp32-selfhost-*`, 8529c8c5, b1ea3e3b; spec `svfix-rerun-selfhost-fp64/-fp32`) | C0 on the shipped R-form package compiles three small programs, source on stdin (+ a NUL byte), listing on stdout; the compiled program runs on the package | **L1, form R**, both machines | code words compared; **data never compared**. With the NUL the on-machine compiler lists 4 extra zero data bytes (§4.1). Steps 19,815 / 67,092 / 76,478 are with the NUL; without it the one-liner takes 17,744. |
| fp32 "if/else 45,219 steps" (STATUS_MAP 11-23 S5, b1ea3e3b) | the same L1 gate on the fp32 package with that recheck's own if/else source (45,219 steps; loop 76,657) | **L1, form R**, fp32 | as above |
| frames self-host 3/3 each (`MINPARAM_35BYTE_FRAMES.md` §10, `selfhost_io.py`, commit 50505774) | original READ/PRTF compiler linked by `io05b_link.compile_io` (7,125 instructions incl. the neural libc; 464 data rows) on the frame I/O network, source + NUL as stdin rows + EOF, listing out as `</think> BYTE <think>` frames; the compiled program runs on the frames; plain one-token loop | **L1, form F**, both machines | data compared "up to the 4 trailing zero bytes" — that is the NUL artefact of §4.1, not a host/machine difference |
| own-forward gates (`OWNFORWARD_SELFEMU.md`, `FIX_SPECVERIFY_AND_OWNFORWARD.md`) | a generated c4 program implementing the R-form fp64 step in its designed-cell form (CodeCAM fetch, CAM score-and-argmax over the write log, one-hot decode, mul-add commit), run on the machine, trace + write log == the real machine; the fp32 machine runs the same text | **L5a depth 1, form R**, fp64 and fp32 | integer arithmetic, not the float ops (so not L5b). fp64: straightline, branch, cmpmix, callchain, array, loopsum, divide (`test-fp64-ownforward-*`) + helpers, shiftsign, divbig on the fixed generator (`fixsv-ownforward-gate-*`); `fixsv-ownforward-tv` Z3 PROVEN (all 29 emulator ops == the fp64 step, full 32-bit domain). fp32: five 11-21/22 gates, loopsum and divide (pre-fix generator, programs outside the fixed cases), `fixsv-ownforward-gate-helpers-fp32` PASS |
| ISA self-emulation depth 2/3 (`selfemu`, `plain_selfemu.py`) | a c4 interpreter of c4 bytecode on the machine | not a level (interpretation of the ISA) | — |

### 4.1 The NUL byte

`api.compile_on_machine` (and `chat`, `selfhost_io`, `io_hybrid`) append `b"\0"` to the
source. The compiler slurps stdin to EOF, so the NUL becomes the last source character;
at top level it is lexed as an identifier-like token and parsed as a global declaration,
which reserves one more 4-byte zero slot. Every machine compile therefore listed 4 extra
trailing zero data bytes (measured on six sources on the reference engine: code always
equal, data always host + `00 00 00 00`; without the NUL, code and data both equal). No
compiled program reads that slot, so exit codes were unaffected. **All runs in §5 feed the
source without the NUL and compare code and data exactly.** Proposed package fix (not
applied; package files are not edited here): drop `+ b"\0"` in `api.compile_on_machine`.

### 4.2 The shipped neural stdin read does not scale to the compiler's own source

`IOPositionBuffer._read_run_rope_sink` (both packages) evaluates one un-cached
`blogspec_model.Attn` forward over the whole stdin buffer, i.e. an [S, S] score matrix. For
the self-compile's 41,9xx-byte source that is a 12.8 GB allocation, which fails (measured).
So the **plain package `compile_on_machine` cannot compile the compiler** on this machine.
`chain_verify.bound_neural_read` evaluates the same module's own cached path
(`past_kv` + `q_positions`) in 512-row blocks and checks every read byte for byte against
the buffer slice; it raises on any difference (none occurred).

## 6. L5 self-simulation

### 6.1 L5a (mechanism form)

The own-forward emulator (`c4_min/ownforward/gen_emulator.py`, `gen_emulator_fp32.py`, same
C text) is L5a for **form R**: it is the R-form step's designed-cell mechanism (CodeCAM
fetch; the four CAM reads as `score = 4096·active·match − age` over the append-only write
log, argmax against the sink; one-hot decode; `next = Σ onehot_k · candidate_k`) written
with c4 integer arithmetic. The §593 bitwise product, the half-limb MUL and the log-sink
DIV are evaluated as the integer functions they equal (`fixsv-ownforward-tv`: Z3, every
emulator op == the fp64 package step on the full 32-bit domain), not as the float ops.

| | fp64 R | fp32 R | fp64 F | fp32 F |
|---|---|---|---|---|
| L5a depth 1 | **PASS** 10 gate programs (`test-fp64-ownforward-*`, `fixsv-ownforward-gate-*`; plain shipped machine, one CPU thread; 5,000–24,000 machine steps per emulated step) + Z3 TV | **PASS** 8 gate programs (five 11-21/22, loopsum, divide, helpers) | **PASS** at the token interface with the 0.5B's own-step emulator (§14, 2026-12-23): `addsi`, `cnt5`, `sum` on the unbounded build. Not built: an emulator of the frame network's own cells (35-token frames, byte heads, recency / frame-position heads as cells); L5b covers the literal forward | **PASS**, the same (§14) |
| L5a depth 2 | — not run (the emulator would emulate the machine running the emulator: ≥ 5,000² machine steps per target step; *derived*) | — | — | — |

### 6.2 L5b (literal forward) — the blockers as measured before it was built (built: §6.3)

L5b needs a C program that evaluates the network's stored weights with the network's own
float operations, every intermediate equal bit for bit. c4 has 32-bit `int` and `char` only,
so every fp64 / fp32 operation would be a software routine on 32-bit integers. Two
measurements decide what such a program must contain:

* **Op inventory per token, frame networks** (`l5b_inventory.py`, the `call` battery
  program, 518 forwards, the fast evaluator the gates use): fp64 F reads ≤ 2,059 non-zero
  weights per forward and evaluates 42.1 `exp` elements per forward, of which **0.96 are
  non-trivial** (result neither exactly 0 nor exactly 1); fp32 F: ≤ 5,956 non-zeros, 90.0
  `exp` per forward, **5.1 non-trivial**. Non-trivial exps occur on every program: their
  last bits reach the residual stream (softmax weights, the log-sink reciprocal).
* **`exp` is not one function** (`l5b_exp_check.py`, 20,000 arguments in [−20, 20]): in
  float64, torch's CPU `exp` differs from libm in **110** cases, numpy's equals libm in all;
  in float32, numpy and torch differ in **7,884** cases. The R form computes its `exp` (the
  DIV log-sink reciprocal, `fp64_whole.py:117`) with torch; the frame networks with numpy.
  So a bit-exact literal forward must reproduce *a named library's* exp algorithm (glibc's
  table + polynomial for fp64 F; PyTorch's vectorised kernel for R), on top of IEEE-correct
  soft add/multiply/divide/floor in 32-bit integer c4.

Not attempted here: the soft-float library and the forward in c4 subset C. With the
inventory above, one fp64 F token is ≥ 2,059 soft multiply-adds plus the attention
softmaxes; no machine-steps-per-soft-op figure was measured, so no run time is quoted.
Matrix-product summation order is a second, smaller issue: the designed cells are exact on
integers (order-free), the exp-derived weights are not, so the C program must fix the
order the reference uses (numpy `@` for F) or the claim must name the order.

| | fp64 R | fp32 R | fp64 F | fp32 F |
|---|---|---|---|---|
| L5b | — not built (the R form's exp is torch's) | — | **PASS** (§6.3) | see §6.3 (fp32 *unbounded* build) |

### 6.3 L5b built (branch `feat/selfsim-l5b`, `SELFSIM_L5B.md`)

*[draft — AI-written, pending review]* The blockers above were removed as follows. Soft
binary64 / binary32 in the c4 subset (native gates against hardware: 0 failures on 2·10^7 random
pairs per width, exhaustive binary32 unary ops, a 4.29·10^9-pair binary32 grid). The named exp is
fdlibm `e_exp` (= Java `StrictMath.exp`, checked bit for bit). The named forward fixes the
summation order: sequential over non-zero weights, no FMA. It gives the same tokens as the shipped
evaluator on the full 1,096 corpus. Its values differ from numpy's only in the DIV log-sink lanes
(order-free by `mpframes-fp64-recip-bound` + the ±1 corrector) and in 10⁻²⁸ fp32 attention
residues.

The c4 program (an interpreter over the network's own weight tables) equals the named forward
bit for bit at every sublayer of every row on the 1,096 corpus. On the frame network itself
(GPU-verified, every outer token == reference): **fp64 on fp64, target `IMM 7; HALT`:
3,163,212,396 outer tokens, the emulated network's 71 tokens == the real network's stream**
(2,120 s, 17.2 s per inner token); **addsi (7 steps, store + load): 8,889,897,276 outer tokens, 246/246 emulated tokens == real** (4,216 s). fp32 on fp32 (unbounded build): imm2 3,626,336,771 and addsi 10,764,047,946 outer tokens, 71/71 and 246/246 emulated tokens == real. fp64 cnt5 on the *bounded* build was REFUTED at its memory-read horizon (a word unwritten for > 2^34 − 24 rows is lost; SELFSIM_L5B §5.2) and is rerun on the unbounded build. Further runs and fp32-on-fp32 (the unbounded
fp32 build; the bounded one stops at 2^24 positions) are reported in `SELFSIM_L5B.md` §5.


## 0.5B column (Q form) — from `feat/selfhost-05b-levels`

*[draft — AI-written, pending review]* Filled by the 0.5B levels agent with the definitions
above; details, weights and run files in `docs/SELFHOST_05B_LEVELS.md`. Weights: **v3** =
candidate e7aad237 (`rebuild/05b-v3-memhead`, not merged), **v3+io** = v3 + `build_io('neural')`
(`cffb9405`); v2 = canonical `8306321d`. Q-form host assists in every run: code paging (the
host selects verbatim program entries by decoded PC), frame-selection compaction (R1–R4 + R_Z),
the input section placed in the prompt, READ requests answered with the next stdin block, the
listing parsed from stdout, the loader (`abi.tag_syscalls`, data bytes as T_IB rows), and sound
speculation (reference as untrusted draft, every kept token the model's argmax).

| level | Q (0.5B), v2 | Q (0.5B), v3 / v3+io (newest) |
|---|---|---|
| L1 | one-liner does not fit v2's proven read reach (sim) | **PASS** one-liner, original READ/PRTF `system_prompt.c` through neural I/O (source as stdin rows, listing on stdout): 929,741 tokens exact, listing == host, exit 42; also PASS with the source in 2 stdin blocks (1 READ request). if/else, loop: do not fit (working set 35.6K / 38.5K tokens > 32,768 positions, sim). (Memory-I/O variant: one-liner/if-else/loop PASS, v2-reach / v3, SELFHOST_05B.md.) |
| L2 | does not fit | does not fit: 36,951 input rows > N_MAX 1,024 and > the window; working set 73,127 kept frames at step 3M (sim) |
| L3a / L3b | blocked by L2 | blocked by L2 |
| L4 | blocked by L2 | blocked by L2 |
| L5a depth 1 | PASS 5-step target (EMULATION_05B) | PASS 7-step target `addsi` (2,603,511 tokens exact, output == the real 0.5B's stream); PASS 22-step `cnt5` (9,872,451 tokens exact) |
| L5a depth 2 | — | — (not attempted: time + live memory) |
| L5b | does not fit | does not fit: ≥ 3,507 live words for a 1-step target (measured on the real forward with ideal eviction and weights as code immediates) vs ≤ 936 store frames in the window |

## 7. Rates (measured, shared machine, CPU, nice 15, load 70–140)

| run | steps / tokens | wall | rate |
|---|---|---|---|
| L1 R fp64, 3 programs (1 process, 2 threads, B=64 K=256) | 17,744 / 65,216 / 74,602 steps | 13 / 26 / 35 s | 1.4K–2.5K steps/s |
| L1 R fp32, same | same | 46 / 180 / 167 s | 0.4K–0.45K steps/s |
| L2 R fp64 (4 segments × 2 threads, B=128 K=512) | 22,455,206 steps | 15,989 s | 1,404 steps/s |
| L2 R fp32 (4 × 2, B=256) | 22,455,206 | 24,783 s | 906 |
| L3b R fp64 (5 × 2, B=128) | 22,455,206 | 8,825 s | 2,545 |
| L3b R fp32 (8 segments on 2 workers × 2 threads, B=256 / last 64; 2026-12-17) | 22,455,206 | 14,865 s (last segment 14,829 s) | 1,511 |
| L1 F fp64 / fp32, 1 thread | 0.81M–3.9M tokens | 62–323 s | 11.8K–13.9K tok/s |
| L2 F fp64, 1 thread (running) | 210,000,000 tokens exact (6,000,000 steps), then killed by the reboot | | 4.8K–7.9K tok/s, slowing as the cache grows |
| L2 F fp32, 1 thread | 16,000,320 tokens exact, then the horizon | 2,112 s to that point | 7.6K tok/s |

The plain shipped `step()` runs ~430 (fp64) / ~20 (fp32) steps/s
(SPECULATION_ALL_MODELS §1); the plain package cannot run L2 at all (§4.2).

## 8. Proposed FEATURE_MATRIX rows (replace the single "Self-host" row; not applied)

| | llmvm-qwen2.5-0.5b | llmvm-fp64 | llmvm-fp32 |
|---|---|---|---|
| Self-host L1: compiles a program | see SELFHOST_05B_LEVELS | **yes**, runtime and frame network [^shl1] | **yes**, runtime and frame network [^shl1] |
| Self-host L2: compiles the compiler (fixed point) | see SELFHOST_05B_LEVELS | **yes** (runtime): 22.46M steps, output == host == seed [^shl2]; frames: not finished (run killed by reboot at 210M tokens, all exact) | **yes** (runtime) [^shl2]; frames: no — past the 2^24-position limit [^shl2] |
| Self-host L3: machine-made compiler bootstraps | see SELFHOST_05B_LEVELS | **yes** (runtime): compiles programs; compiles itself, C2 == C1 [^shl3] | **yes** (runtime): L3a, and L3b C2 == C1 (re-run 2026-12-17) [^shl3] |
| Self-host L4: no host compiler after the seed | see SELFHOST_05B_LEVELS | **yes** (runtime); host still loads/links bytecode [^shl3] | **yes** (runtime); host still loads/links bytecode [^shl3] |
| Self-simulation L5a / L5b | see SELFHOST_05B_LEVELS | L5a **yes** (runtime, depth 1); L5b no [^shl5] | L5a **yes** (runtime, depth 1); L5b no [^shl5] |

[^shl1]: `SELFHOST_LEVELS.md` §2: one-liner / if-else / loop; code **and data** equal to
    compiler32 (source fed without the NUL byte, §4.1); runtime under the sound windowed
    verifier, frames under sound chunked verify with on-the-fly token comparison.
[^shl2]: `SELFHOST_LEVELS.md` §2, §3.1. Every step verified under the sound rule (4 chained
    segments). The plain package OOMs on the 38 KB stdin read (§4.2). The earlier "20.93M-step
    chain" (TRANSPILER_M5) used a research verify cell with draft-injected memory reads (§4).
[^shl3]: C1 parsed from the machine's own stdout; C1 compiles the 3 programs, and C1 compiles
    its own source (22.46M steps) to C2 == C1; C2 compiles the 3 programs. Host roles: stdlib
    text append, loader (imm decode, syscall argc fold, slot scaling, start stub, relocation),
    listing parse, I/O boundary. Frames: not possible without the host linker (§2 [^l3f]).
[^shl5]: `SELFHOST_LEVELS.md` §6: own-forward emulator = L5a (mechanism, integer). L5b needs
    soft-float plus a named library's `exp` (torch and numpy disagree on 110 / 7,884 of 20,000
    arguments in fp64 / fp32); not built.

## 9. Proposed STATUS_MAP rows (not applied)

| id | item | status | proof level |
|---|---|---|---|
| F6a / S4a | self-host L1, R and F, code+data | PASS 3/3 × 4 cells (`results/*_l1_local.json`, `frames_*_local.json`) | TEST (fixed set) |
| F6b / S4b | self-host L2, R | PASS fp64 and fp32: 22,455,206 verified steps, listing == host == seed | TEST (one run, every step verified) |
| F6c | self-host L3a/L3b/L4, R fp64 | PASS | TEST |
| S4c | self-host L3a/L3b/L4, R fp32 | PASS (L3b/L4 re-run 2026-12-17) | TEST |
| F6d | self-host L2, F fp64 | PASS (GPU teacher-forced verifier, every token == reference): 1,049,360,306 tokens, listing == compiler32 | TEST (one run) |
| S4d | self-host L2, F fp32 | bounded build: FAIL at token ~16.7M (2^24 positions), by design; unbounded build: PASS (GPU verifier), 1,049,360,306 tokens, listing == compiler32 | TEST (one run) |

## 11. Frames self-host on the GPU (2026-12-17)

*[draft — AI-written, pending review]* Branch `feat/frames-selfhost-gpu`.
Driver: `analysis/selfhost_levels/frames_selfhost_gpu.py`. The run is the same as `frames_selfhost.py`:
* same prompt, same I/O (source as stdin rows + EOF);
* same reference draft (`io05b_oracle.Machine`, stepped lazily);
* same stream hash (sha256 chain over 2^20-token blocks of u32le ids).

Only the evaluator differs: `gpu_frames2.GpuFrameRunner2` (DOOM_REAL_VERIFY.md §3), with `check=True`.
* **What one pass does.** The verifier evaluates one causal chunk of ≤ 1,000,000 teacher-forced rows. The
  draft is the reference, so a mismatch is a FAIL: there is no rollback. The cache holds only accepted
  rows.
* **Cache policy on bounded builds.** The same window prune as the CPU `BatchRunner.prune`: a support row
  older than the latest row of its head (and cam key) by more than 800/ρ + 1 is never read again. There is
  no (D)/(Z) eviction. A cam-hash group holding two different keys raises.
* **Cache policy on unbounded builds.** (D) + (Z) as in the Doom GPU runs, plus the CPU evaluator's
  past-the-cap rule for capped content heads.
* **Summation order.** Sums run over non-zeros in an order different from numpy's. This is exact on the
  dyadic sublayers; the log-sink reciprocal lanes are covered as in DOOM_REAL_VERIFY §3.2. The fp64 Doom
  build's `fdoom-fp64-recip-bound` was not re-run on these I/O builds; every token is compared with the
  reference instead.
* **Hardware.** cuda:1 (RTX A5000), shared with other jobs.

| run | build | result | rate |
|---|---|---|---|
| L1 gate, one-liner | fp64 bounded `74cb0371` | **PROVEN**: 810,951 tokens, stream `7bbfbb46…` == the CPU result (`frames_fp64_oneliner_idcheck.json`), listing == compiler32, phase 2 exit 42 (`results/frames_fp64_oneliner_gpu_gate.json`) | 0.6 s GPU for the decode |
| **L2, compiler compiles itself** | fp64 bounded `74cb0371` | **PROVEN**: **1,049,360,306 tokens / 29,981,723 steps, every token == reference**, HALT; listing from the network's stdout == compiler32 (6,379 words, 456 data bytes, listing sha `429054a9…` == the R-form C1); stream `9d324271cd4c4f28…` (the detached CPU re-run `~/c4_runs/selfhost_rerun/frames_fp64_l2` was stopped by owner decision, 2026-12-19; not a result); cache ≤ 146,305 rows, peak GPU 6.09 GiB (`results/frames_fp64_self_gpu.json`) | **3,341 s wall, 314K tok/s**; GPU 711 s (1.48M tok/s), Python reference draft 2,543 s, host 84 s |
| L1 gate, one-liner | fp32 unbounded | **PROVEN**: 810,951 tokens, same stream hash, listing == compiler32, exit 42 (`results/frames_fp32_oneliner_gpu_unb_gate.json`) | 167 s wall (first-call kernel build included) |
| **L2** | fp32 unbounded `b0b4387d` | **PROVEN**: **1,049,360,306 tokens / 29,981,723 steps, every token == reference**, HALT; listing == compiler32 (sha `429054a9…`); stream `9d324271cd4c4f28…` (same as fp64, as expected for two exact runs); cache ≤ 124,987 rows, peak GPU 5.59 GiB (`results/frames_fp32_self_gpu_unb.json`). Positions reach 1.05·10^9, past 2^24: the unbounded build's positional lane is row mod 2^22, and no host rebasing is used | **3,481 s wall, 301K tok/s**; GPU 803 s, reference 2,614 s |

### 11.1 L3a on frames: what blocked the link and what was done

The frame path's compiler is linked by `io05b_link.compile_io`. It compiles **compiler + neural libc +
memory.c4** with compiler32, then rewrites the PRTF/READ sites. A machine-made C1 can only be linked if the
machine compiled that same text, so L2 was re-run on it (`--src selfio`). Three things came up:

1. **The `__c4_prtf` alias.** The libc's raw output primitive `__c4_prtf(c)` exists only in compiler32. The
   original compiler C0 compiles it as `JSR 0`.
   * Run 1 (`results/frames_fp64_selfio_gpu.json`): the network was exact for **1,138,773,756 tokens**, but
     C0's listing ≠ compiler32 in 9 of 7,159 words, all in `__pf_u` and `__lib_printf`.
   * `--libc-printf` writes `printf(c)` instead. The linked compiler is instruction-for-instruction the default
     one, so the earlier runs are unaffected.
   * Run 2 (`…_libcprintf.json`): **PROVEN**, 1,143,114,876 tokens, listing == compiler32.
2. **c4's 24-bit immediates.** A listing word is op | imm << 8 in 32 bits. The c4 loader (`api.py`) decodes
   imm as signed 24-bit.
   * Six immediates of the linked compiler do not fit: 0xE00000, 0xC00000 and 0xD00000 (the I/O bases),
     2147483647 and the link placeholder 0x7E1DA7A0 (all in the libc), and C0's own `IMM24 = 0xFFFFFF`.
   * So the run-2 C1 cannot be decoded to the same program.
   * `--libc-c4` writes the libc constants as shifts, `(7 << 21)` and so on, and moves the placeholder to
     0x5DA7A0. This is a **new seed C0** (7,183 instructions).
   * Run 3 (`…_libcc4.json`): **PROVEN**, 1,152,598,896 tokens / 32,931,397 steps, listing == compiler32
     (7,174 words, 464 data bytes), 2,597 s.
3. **The symbol table.** Linking needs `__lib_printf`, `__lib_read`, `__raw_inreq` and the libc start. The
   listing has no symbols, so they are taken from compiler32's compile of the same source. This is a
   **host assist**, recorded in each result's `link_assist`.
   * C1's words and data are the machine's, decoded with the signed-24 rule.
   * Linked C1 differs from linked C0 in exactly one instruction: `IMM24`, IMM 0xFFFFFFFF in C1 against
     0x00FFFFFF in C0. It is used only as a mask, before a 32-bit shift.

**L3a result** (`results/frames_fp64_{oneliner,ifelse,loop}_gpu_l3a.json`): the machine-made C1 runs on the
fp64 frames and compiles the three programs.

| program | tokens, every one == reference (reference = the oracle running linked C1) | listing | compiled program |
|---|---|---|---|
| one-liner | 816,411 | == compiler32 | exit 42 |
| if/else | 3,439,381 | == compiler32 | exit 10 |
| loop | 3,933,756 | == compiler32 | exit 45 |

**Not done here** (all superseded on fp64 by §12): L3b and L4 on frames; a link without compiler32's symbols
(§12 removes the link step instead). fp32 L3a with this link: done, §11.2.

The wall time is set by the Python reference draft (~11.8K steps/s), not by the network. The CPU
driver's rate on the same run is 7K tok/s (1 thread).

### 11.2 fp32 L3a (2026-12-18)

*[draft — AI-written, pending review]* Branch `wave8/fp32-frames-l3a-e1m1`. Same driver, same flags as
§11.1, on the fp32 **unbounded** I/O build `b0b4387d` (`--kind fp32 --unbounded --libc-c4`), cuda:1
(RTX A5000; cuda:0 was busy with another job). Nothing in the driver or the build was changed.

1. **fp32 selfio L2** (`results/frames_fp32_selfio_gpu_unb_libcc4.json`): the fp32 network runs the c4-24bit
   seed C0 (7,183 instructions) on the compiler's own compile_io source. **PROVEN: 1,152,598,896 tokens /
   32,931,397 steps, every token == reference**, HALT; the listing parsed from the network's stdout ==
   compiler32 (7,174 words, 464 data bytes, listing sha `eb5629a4…`). Stream `d8a03149…`, the same as the
   fp64 run (two exact runs of the same reference). 2,363 s wall, 488K tok/s (GPU 386 s, Python reference
   draft 1,892 s, host 35 s); cache ≤ 136,982 rows, peak GPU 5.59 GiB.
2. **fp32 L3a** (`results/frames_fp32_{oneliner,ifelse,loop}_gpu_unb_l3a.json`): `--compiler-from` that fp32
   result, so C1 is the listing **the fp32 network printed**, decoded with the signed-24 rule. The link takes
   the symbol table from compiler32 (**host assist**, recorded in `link_assist`). Linked C1 differs from
   linked C0 in the one `IMM24` instruction, as on fp64.

| program | tokens, every one == reference | steps | listing | compiled program (CPU `core.Runner`) | wall | stream hash |
|---|---|---|---|---|---|---|
| one-liner | 816,411 | 23,326 | == compiler32 (5 words) | exit 42 | 52.0 s (kernel build included) | `0d41b625…` |
| if/else | 3,439,381 | 98,268 | == compiler32 (34 words) | exit 10 | 9.3 s | `5dd9645a…` |
| loop | 3,933,756 | 112,393 | == compiler32 (39 words) | exit 45 | 10.7 s | `a8f5ad69…` |

The three stream hashes and listing hashes equal the fp64 L3a runs' (§11.1). L3b and L4 on fp32 F were done
without a host link in §12.

## 12. Frames self-host without a host link (2026-12-18)

*[draft — AI-written, pending review]* Branch `selfhost-frames-l3b-l4` (off `minflop-canonical` f0b41094b).
This section removes the host assist of §11.1 item 3. It is a new seed, so L2 was run again.

### 12.1 The compiler source needs no link step

`c4_min/minparam_frames/selfhost_hostfree.py` writes `selfhost_hostfree.c` (39,416 bytes, sha256 `a3d01d75…`).
It is `system_prompt.c` with five one-line edits, plus a short input library and the stdlib, all as C text:

* **Input.** The two `read(0, …)` calls become `__lib_read(0, …)`. `__lib_read` is the read section of the
  neural libc (`io05b_libc_neural.c`), with its I/O bases written as shifts. On the frame network, READ is an
  input *request*, not a read. `__raw_inreq` is a plain C function that runs `read(0, 0, 0)`, i.e. a READ.
* **Output.** `printf("%c", x)` becomes `printf(x)` (2 sites). On the frame network PRTF is the raw output
  primitive: one byte, AX & 255, and AX holds x at the PRTF.
* **Immediates.** `IMM24 = 16777215` becomes `65535 * 256 + 255`. No immediate is then outside c4's signed 24-bit
  field, so every generation decodes to the same program.
* **Stdlib.** `stdlib/memory.c4` is part of the source text. No host text append is needed.
* **Data length.** The libc's input cursor starts at DLEN, the number of data-segment rows. Before, the host
  patched DLEN into the code. Now the program computes it, from the address of its last global `__data_end`:
  DLEN = (&__data_end − 0x10000)/4 + 4. This uses c4's data layout: all strings first, then each global at
  DATA_BASE + 4·(data length so far), followed by 4 zero bytes. Checked against the listing (460 = 460).

What the host still does, for every generation:
* the c4 loader: split each listing word into op and signed 24-bit imm, then `abi.tag_syscalls` (syscall argc
  fold; LEA/ENT/ADJ ÷ 4);
* data bytes in as T_IB rows, the source in as T_IS rows + T_IEOF;
* building the prompt; routing tokens; parsing the decimal listing from the network's stdout.

That is the R form's loader role (§1.1). The host no longer uses: a symbol table, call-site rewriting, stubs,
the DLEN patch, or the stdlib text append. The compiler that runs at generation g ≥ 1 is exactly the listing the
network printed at generation g − 1. `frames_selfhost_gpu.py --hostfree` asserts this: it accepts
`--compiler-from` only from a passing `--hostfree --src selfhf` result.

Reference check (`hostfree_ref_check.py`, `results/hostfree_ref_check.json`): on `io05b_oracle`, the seed
compiles the 3 programs, listing == compiler32 (code and data), and the programs exit 42 / 10 / 45.

### 12.2 Results, fp64 unbounded build `958136bd` (GPU verifier, cuda:1)

Setup:
* Evaluator: `gpu_frames2.GpuFrameRunner2`, `check=True`, (D) + (Z) eviction.
* Every emitted token is compared with the `io05b_oracle` reference; the stream hash is as in §11.
* Chain driver: `analysis/selfhost_levels/hostfree_chain.sh fp64`. Checkpoints go under
  `~/c4_runs/frames_selfhost_hostfree/` (none needed a resume).

| level | compiler that runs | input | tokens (every one == reference) / steps | result | stream sha (chain1M) | wall |
|---|---|---|---|---|---|---|
| L1 | seed C0 (compiler32 compile of the source) | one-liner | 689,046 / 19,687 | listing == compiler32; exit 42 | `677f22c1…` | 54 s |
| **L2** | C0 | its own source (39,416 B) | **901,932,921 / 25,769,512** | listing == compiler32 == C0 (6,544 words, 460 data bytes, listing sha `9b2ec30b…`): **C1 == C0** | `a7126324a9314a24…` | 2,371 s (380K tok/s; GPU 902 s, reference draft 1,455 s); cache ≤ 128,274 rows |
| **L3a** | C1 = the network's L2 listing | one-liner / if-else / loop | 689,046 / 2,488,396 / 2,838,081 | listing == compiler32 (5 / 34 / 39 words); exits 42 / 10 / 45 (phase 2 on the frames, CPU, every token exact) | `677f22c1…` / `9e779e30…` / `9b880e79…` | 50 / 8 / 9 s (+ phase 2) |
| **L3b** | C1 | its own source | **901,932,921 / 25,769,512** | listing sha `9b2ec30b…` = C1's: **C2 == C1** (== C0 == compiler32, code and data) | `a7126324a9314a24…` (== L2) | 2,495 s (361K tok/s); cache ≤ 128,274 rows |
| **L4** | C2 = the network's L3b listing | one-liner / if-else / loop | 689,046 / 2,488,396 / 2,838,081 | listing == compiler32; exits 42 / 10 / 45 (phase 2 exact) | `677f22c1…` / `9e779e30…` / `9b880e79…` | 3 / 8 / 8 s (+ phase 2) |

**L4 chain.** seed C0 (compiler32, once) → L2 → C1 (the network's stdout) → L3b → C2 (the network's stdout) →
C2 compiles the three programs → the programs run on the frame network. compiler32 is used after the seed only as
the independent check. The host roles are those of §12.1.

**Stream comparison.**
* The L3a and L4 stream hashes equal the generation-0 L1 runs' (`677f22c1…`, and the if-else and loop
  hashes are the same in L3a and L4).
* The L3b stream equals L2's.
* All of this is expected: C2 == C1 == C0 word for word, so the loaded program, the prompt and the token
  stream are identical at every generation. The three-generation equality of streams is a direct
  consequence of the fixed point, checked token by token.
* The L2 stream differs from §11's `9d324271…` because the compiler and its source differ (new seed).
* No CPU re-run of these streams was made.

**Rates and budget.** Measured prefix: 365–380K tok/s from the first 10M tokens. Each long run (L2, L3b) is
0.90·10^9 tokens and took ~40 min. The reference draft (Python `io05b_oracle`) takes ~60% of the wall time.

**fp32 (unbounded build).** Same chain on the fp32 unbounded build `b0b4387d` (`hostfree_chain.sh fp32`):
* **L2**: 901,932,921 tokens exact, C1 == C0, 2,656 s (340K tok/s, cache ≤ 128,274 rows, peak GPU 1.97 GiB).
* **L3a**: 3/3.
* **L3b**: 901,932,921 tokens exact, C2 == C1, 2,568 s.
* **L4**: 3/3, exits 42 / 10 / 45.

The stream hashes are identical to fp64's at every stage (`a7126324…` for L2 / L3b; `677f22c1…`, `9e779e30…`,
`9b880e79…` for the programs), as expected for two exact runs of the same programs. Positions reach
9.0·10^8 > 2^24, on the unbounded build's positional lane mod 2^22, with no host rebasing. Results:
`results/frames_fp32_*_gpu_hf_*.json`. This is independent of the host-assisted fp32 L3a (the §11.1 link), which is §11.2.

Results files: `results/frames_fp64_*_gpu_hf_{l1,l2,l3a,l3b,l4}.json` (+ `.log`).

### 12.3 llmvm-mixed under its dtype plan (2026-12-18)

*[draft — AI-written, pending review]* Branch `wave8/mixed-frames-closeout`. The same chain, the same driver
and flags, only the kind changed: `hostfree_chain.sh mixed-plan` (`frames_selfhost_gpu.py --kind mixed-plan
--unbounded --hostfree`; the driver's `--kind` choices gained `mixed-plan`, nothing else changed). The network is
the mixed unbounded neural I/O build `08271248`. It is evaluated by `GpuFrameRunner2` under the
mixed-precision plan (`LLMVM_MIXED.md` §5.5): the 864 fp32-designated cells run in float32 and everything else
in float64. Every token was checked. Phase 2 (the compiled programs on the frames) ran on the CPU `core.Runner`, also under the plan.
cuda:1 (RTX A5000), cuda:0 busy with another job.

| level | tokens (every one == reference) / steps | result | stream sha (chain1M) | wall |
|---|---|---|---|---|
| **L2** | **901,932,921 / 25,769,512** | listing == compiler32 == C0 (6,544 words, 460 data bytes, sha `9b2ec30b…`): **C1 == C0** | `a7126324a9314a24…` | 1,738 s (519K tok/s; GPU 297 s, reference draft 1,378 s, host 11 s); cache ≤ 128,274 rows, peak GPU 3.38 GiB |
| **L3a** (C1) | 689,046 / 2,488,396 / 2,838,081 | listing == compiler32 (5 / 34 / 39 words); phase 2 exact, exits 42 / 10 / 45 | `677f22c1…` / `9e779e30…` / `9b880e79…` | 2.1 / 5.4 / 6.0 s (+ phase 2) |
| **L3b** (C1 compiles itself) | **901,932,921 / 25,769,512** | listing sha `9b2ec30b…`: **C2 == C1** | `a7126324a9314a24…` | 1,669 s (540K tok/s; GPU 295 s, reference 1,365 s) |
| **L4** (C2) | 689,046 / 2,488,396 / 2,838,081 | listing == compiler32; phase 2 exact, exits 42 / 10 / 45 | `677f22c1…` / `9e779e30…` / `9b880e79…` | 1.9 / 5.3 / 6.0 s |

**The stream hashes are identical to fp64's and fp32's at every stage.** This is expected: all three runs are
exact runs of the same reference stream. The wall time is ~35% below fp64/fp32 (~40 min each). That gap comes
from the Python reference draft on a less loaded CPU (ref 1,378 s vs 1,455 s on fp64) and from a less contended
GPU (GPU 297 s vs 902 s). It is not a property of the build. Results:
`results/frames_mixed-plan_*_gpu_hf_{l2,l3a,l3b,l4}.json` (+ `.log`); chain output `results/mixed-plan_chain.out`.

## 13. mixed R (llmvm-mixed runtime package): L2 → L4 (wave 8, 2026-12-18/19)

*[draft — AI-written, pending review]* Branch `wave8-runtime-mixed-selfhost-l5b-doom`. The procedure is the
fp32 R one (§2 [^l2r], [^l3b32], [^l4r32]), with `LLMVM_RUNTIME=mixed`: the lanes are the mixed package's
`MixedFullISAVM`, and every result file records `runtime: mixed`, `lane_vm_class: MixedFullISAVM`. Host roles
are those of §1.1. No package file was changed.

| level | command (queue record, TEST) | result |
|---|---|---|
| L1 | earlier (`results/fp32_l1_mixed.json`) | 3/3 |
| **L2** | `parallel.py --machine fp32 --P 8 --workers 1 --B 128 --B-last 64 --K 512 --last-frac 0.3 --tag mixed` (`w8rt-mixed-selfhost-l2-r2`) | **PASS**: 22,455,206 steps verified under the sound rule, 8 chained segments, chain checks true. C1 = 6,379 code words + 456 data bytes == compiler32 == C0 (sha `429054a9…`). 10,721 s, 2,094 steps/s, 1 worker × 2 threads (`results/fp32_l2par_mixed.json`). The first attempt (`w8rt-mixed-selfhost-l2`, 2 workers, B = 256) was KILLED_MEMORY at the queue's 6 GB job limit after 156 s; it is not a result |
| **L3a** | `levels.py l3 --machine fp32 --c1 results/fp32_l2par_mixed.json --key c1 --tag mixed` (`w8rt-mixed-selfhost-l3a`) | **PASS 3/3**: C1, parsed from the machine's own L2 stdout, compiles one-liner / if-else / loop (17,744 / 65,216 / 74,602 verified steps). Code and data == compiler32; the programs run verified and exit 42 / 10 / 45 (`results/fp32_l3a_mixed.json`) |
| **L3b** | `parallel.py … --compiler results/fp32_l2par_mixed.json --key c1 --tag mixed` (`w8rt-mixed-selfhost-l3b`) | **PASS**: C1 compiles its own source, 22,455,206 steps verified, chain true. **C2 == C1 == compiler32** (code and data). 10,560 s, 2,126 steps/s (`results/fp32_l3bpar_c1_mixed.json`) |
| **L4** | `levels.py l3 --machine fp32 --c1 results/fp32_l3bpar_c1_mixed.json --key c2 --tag mixed` (`w8rt-mixed-selfhost-l4`) | **PASS 3/3**: C2, parsed from the machine's own L3b stdout, compiles one-liner / if-else / loop (17,744 / 65,216 / 74,602 verified steps). Listings == compiler32 (independent check only); exits 42 / 10 / 45 (`results/fp32_l3a_c2_mixed.json`) |

So the chain seed C0 → (L2) C1 → (L3b) C2 → C2 compiles programs runs entirely on the mixed runtime. The host
compiler is used only as the independent check.

## 14. L5a on the frame networks (form F), depth 1 (wave 14, 2026-12-23)

*[draft — AI-written, pending review]* Branch `wave14-open-cells-gpu`. §6.1 listed L5a for form F as "not built: the
frame network's mechanism has no emulator". One exists, written for the 0.5B: `c4_min/emulation05b/ownstep_emulator.py`
(EMULATION_05B.md §A). It is a c4 program over a **token context**:

* the frame clock (the next token's offset is the context length mod 35; the previous frame is the 35 tokens before);
* the instruction fetch as a scan over the prompt's instruction rows with an exact index match on the previous
  frame's PC bytes;
* the memory read as a scan over the emitted frames whose marker is `MST`, exact address match, the latest match
  wins, no match reads 0;
* the datapath in integer arithmetic, then the 35 frame tokens.

The base (non-I/O) frame builds use the 0.5B's token interface: `codec.build_prompt` and the reference frame
stream are equal to the 0.5B adapter's (asserted in the tool for every target and for the emulator itself). The
frame networks' mechanisms at that interface are the same ones (MINPARAM_35BYTE_FRAMES.md §1: frame position decode,
an exact-match fetch head over the program entries, exact-match memory heads over the emitted MEM rows with latest
write wins and a never-written address reading 0). So the same emulator program is the mechanism form of a frame
network at its token interface, and the 0.5B's L5a gate can be run on form F unchanged.

**What this is not.** The emulator does not reproduce a frame network's cells, lanes, head layout or float
operations, and its datapath is plain integer C (the fp32 build's half-limbs, the log-sink or restoring divide,
the recency heads' scores do not appear in it). That level is L5b, which is done on all three frame networks
(SELFSIM_L5B.md). L5a here is the token-interface mechanism form, the same level as the 0.5B's L5a row. Not
covered, as on the 0.5B: LC/SC and the I/O opcodes (the targets use word memory only).

Gate (`analysis/wave14_open_cells/l5a_frames.py`, the three parts of EMULATION_05B.md §A.2):

1. the real frame network (unbounded build, eviction on, plain greedy loop, one forward per token) runs the target
   P; its stream must equal the reference stream;
2. the emulator E(prompt(P)), all 27 opcode bodies compiled in, runs **on the frame network** (unbounded build with
   KV eviction, CPU, `batch_u.EvictBatchRunner`, chunks of ≤ 1,120 rows): every emitted token is the network's own
   argmax given the emitted prefix and is compared with E's reference trace, to HALT;
3. E's output context is decoded from the MST rows **the network itself emitted** while running E (latest write per
   word) and must equal prompt(P) followed by the real network's own stream for P, token for token.

Results (queue records, TEST; one thread pair on the shared box; unbounded builds fp64 `a0edd29c`, fp32 `514959f5`,
mixed `13c24264` under its dtype plan):

| target | steps | emulator on the network | fp64 F | fp32 F | mixed F (plan) |
|---|---|---|---|---|---|
| `addsi` (IMM; PSH; IMM; SI; IMM; LI; HALT) | 7 | 2,683 instructions, 74,386 machine steps, **2,603,511 tokens** | **PASS** `w14oc-l5a-fp64-addsi`: every token == reference; emulated 246 tokens == the real network's stream; 53 s | **PASS** `w14oc-l5a-fp32-addsi`, 56 s | **PASS** `w14oc-l5a-mixed-plan-addsi`, 58 s |
| `cnt5` (countdown loop with a store, 5 iterations) | 22 | 2,639 instructions, 282,070 machine steps, **9,872,451 tokens** | **PASS** `w14oc-l5a-fp64-cnt5`: every token == reference; emulated 771 tokens == the real network's stream; 233 s (42.4K tok/s, 0.094 emulated steps/s) | **PASS** `w14oc-l5a-fp32-cnt5`, 242 s (40.8K tok/s) | **PASS** `w14oc-l5a-mixed-plan-cnt5`, 253 s (39.0K tok/s) |
| `sum` (the ISA self-emulation guest, `selfemu.SRC`: `s = 0; i = 1; while (i < 6) { s = s + i; i = i + 1; } return s;`, 39 instructions, exit 15) | 139 | 3,475 instructions, 3,344,993 machine steps, **117,074,756 tokens** | **PASS** `w14oc-l5a-fp64-sum`: every token == reference; emulated 4,866 tokens == the real network's stream; 3,082 s (38.0K tok/s, 0.045 emulated steps/s) | **PASS** `w14oc-l5a-fp32-sum`, 3,280 s (35.7K tok/s) | **PASS** `w14oc-l5a-mixed-plan-sum`, 3,461 s (33.8K tok/s) |

The three networks emit the same stream on each target (`09eb508f…` for addsi, `fdb28782…` for cnt5, `83e21d12…` for
sum; sha256 over the u32 tokens), and the token counts of addsi and cnt5 equal the 0.5B's runs of the same emulator
(2,603,511 and 9,872,451, SELFHOST_05B_LEVELS.md §5.1; `sum` was not run at L5a on the 0.5B). The live cache stays
under 3,000 rows on addsi and cnt5 and at 5,074 rows on sum (eviction; 104,532 rounds). 10,627 / 12,821 / 24,065
machine steps per emulated step on addsi / cnt5 / sum.

Negative control (`w14oc-l5a-fp32-pshli-tamper-ctl`, verdict REFUTED as intended): one executed `IMM` of the
emulator as run is changed by 1 while the draft stays the true emulator's; the network emits the changed program's
token at index 172,941 (got 1, expected 0) and the gate fails there.

**Not done.** L5a depth 2 (the emulated network running the emulator: about 12,800² machine steps per target step,
*derived*); a cell-level mechanism emulator of the frame network (L5b covers the literal forward instead); targets
with LC/SC or I/O.

## 10. Files and commits

`analysis/selfhost_levels/`: `chain_verify.py` (windowed verifier), `sorted_mem.py`,
`levels.py` (L1/L2/L3 driver), `parallel.py` (chained segments), `negative_controls.py`,
`parallel_negative.py`, `frames_selfhost.py` (streamed frame driver; needs a
`perf/spec-frames` checkout, used at fd4ab502), `l5b_inventory.py`, `l5b_exp_check.py`,
`results/`. Runs used frozen worktrees of this branch (q2 a44a4a7b, q3 1811b3c6, q4 a8e260ff).
Branch commits: see `git log minflop-canonical..feat/selfhost-levels-minparam` (head 622f5cf1); merged on `integrate/2026-12-05`.
