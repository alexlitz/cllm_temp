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

## 4. Existing evidence, classified

(see §5)
