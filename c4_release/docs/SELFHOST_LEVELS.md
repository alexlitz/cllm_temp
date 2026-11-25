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

(filled in §5 after the runs; see §4 for the evidence classification)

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
| L5a depth 1 | **PASS** 10 gate programs (`test-fp64-ownforward-*`, `fixsv-ownforward-gate-*`; plain shipped machine, one CPU thread; 5,000–24,000 machine steps per emulated step) + Z3 TV | **PASS** 8 gate programs (five 11-21/22, loopsum, divide, helpers) | — not built: the frame network's mechanism (35-token frames, byte heads, recency/frame-position heads) has no emulator | — same |
| L5a depth 2 | — not run (the emulator would emulate the machine running the emulator: ≥ 5,000² machine steps per target step; *derived*) | — | — | — |

### 6.2 L5b (literal forward) — not done; what blocks it, measured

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
| L5b | — not built (blocker above) | — | — | — |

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
| L5a depth 1 | PASS 5-step target (EMULATION_05B) | PASS 7-step target `addsi` (2,603,511 tokens exact, output == the real 0.5B's stream); 22-step `cnt5`: see SELFHOST_05B_LEVELS §5.1 |
| L5a depth 2 | — | — (not attempted: time + live memory) |
| L5b | does not fit | does not fit: ≥ 3,507 live words for a 1-step target (measured on the real forward with ideal eviction and weights as code immediates) vs ≤ 936 store frames in the window |
