# IO_05B — stdin, stdout and tool calls on llmvm-qwen2.5-0.5b

*[draft — AI-written, pending review]*

Branch `feat/05b-io` (off `minflop-canonical` 5ddb8078, which contains the v2 weights
8306321d). Everything here is an **opt-in wrapper**: `c4_min/autonomous_qwen05b_io.build_io(mode)`
builds the v2 model with the unchanged default builder and then adds weights. The default
build is untouched. Rebuilt from this branch it still hashes to 8306321d
(`analysis/io_05b/default_build_hash.py`). P3 below also checks, entry by entry, that every v2
weight is kept and that every new entry sits in a documented place.

The model keeps the stock Qwen2.5-0.5B config. It is causal, takes `input_ids` only and runs in
the literal greedy loop. The 35-token step frame is unchanged except for the I/O tokens
described below.

## 0. Results (2026-11-25)

All runs below are measured. Every emitted token is compared with the I/O reference VM
(`io05b_oracle`). For C programs, stdout and exit status are also compared with gcc running the
same source on the same stdin, files and argv. Every re-prefill replay was consistent: the model
re-emits every replayed frame. Machine: contended CPU (load 110–125); both GPUs were held by
other jobs. JSONs: `analysis/io_05b/results/`.

| gate | runner | result |
|---|---|---|
| asm I/O battery (data loads, flag reads, stdin loads, putc frames, READ request + re-prefill), neural | lean CPU | **5/5** |
| same | plain stock HF `Qwen2ForCausalLM` loop, CPU | **5/5** |
| asm, tool mode | lean CPU | **1/1** |
| neural stdout C programs: hello, print_ints (incl. INT_MIN, %u/%x/%X), print_chars (putchar, %c %s %%), print_loop_sum, print_strings (global + heap strings, printf's return value) | lean CPU, compaction | **5/5**, 10,527 VM steps, 1–23 compactions each |
| print_widths (`%5d %-5d %05d %.3d %3c %-8X %08x %-4s %.2s`, full printf) | lean CPU | still running at commit time (9.6K steps) |
| neural stdin C programs: echo, upper, read_buffer (`read(0, buf, 64)`), sum_numbers (parsing), count_lines, interactive (3 deliveries, 2 READ requests answered mid-run) | lean CPU, compaction | **6/6**, 10,990 steps |
| tool-call mode: tool_hello (printf via tool), tool_cat_file (open/read/close of a file + putchar), tool_missing (open → −1), tool_stdin (getchar via read tool) | lean CPU, compaction | **4/4**, 7,927 steps, runner call log identical to the reference's |
| argv (`main(argc, argv)`), neural and tool | lean CPU | **2/2** |
| 1,096 corpus, I/O on (input section [T_IEOF]), programs with prompt + trace ≤ 32,768 | lean GPU lanes, 16 per batch, CUDA graph | **1056/1056** exact, stdout empty, no I/O token (progress log; the process then stopped on a 30-min wait for GPU memory taken by another job) |
| the remaining 32 of those (the longest) | lean CPU + compaction | running at commit time (`corpus_rest_*.json`) |
| 1,096 corpus, I/O on, the 8 programs beyond the window (42K–293K tokens) | lean CPU + compaction | **8/8** exact |
| GPU I/O gates (`io05b-gpu-gate-{neural,tool}`) | queued TEST jobs | not yet started: both GPUs were held by other jobs |
| speculation path (`spec_qwen05b` + `io05b_spec_source.py`) | — | not run (GPU unavailable) |

Probe, measured: one stock forward over a prompt with all 1,024 input rows of mixed kinds.
At the L10 input, the ADRB error is ≤ 8.8e-8, G_MEME and MBYTE are exact, and MSEL, ROLE and
G_MNPE are ≤ 4e-9 on every input row.

Proven (proof queue, EXH, on the real exported weights, worst-case fp32 bounds for any
summation order):

* `io05b-p1-offset-bank-neural-c188dc7f`, `io05b-p1-offset-bank-tool-61f0c8ad`: offset
  recovery for all 1,024 rows × 3 row kinds. ADRB is within 1e-5 of the exact address phases.
* `io05b-p2-putc-route-neural-c188dc7f`: the char head has a ≥ 53-nat margin over every key
  distance up to 32,767. The route units are correct for 256 bytes × 64 gate assignments.
* `io05b-p3-token-decode-{neural-c188dc7f,tool-61f0c8ad}`: every v2 weight is kept and new
  entries appear only where documented. The I/O token embeddings are exact. The emission lane
  is right for every one-hot assignment. Input tokens are never emitted.

The default v2 build is unchanged: it rebuilds to 8306321d from this branch.

## 1. Token protocol

New token ids are in the VBASE range the base already uses (VBASE = 100,000).

| token | id | meaning |
|---|---|---|
| `T_IB(v)` | VBASE+320+v | input-section byte, data segment |
| `T_IS(v)` | VBASE+600+v | input-section byte, stdin / tool result |
| `T_IE` | VBASE+576 | input boundary: "more input may follow" |
| `T_IEOF` | VBASE+577 | end of input |
| `T_THINK_END` (`</think>`) | VBASE+578 | leave the hidden VM trace |
| `T_THINK_START` (`<think>`) | VBASE+579 | re-enter it |
| `T_TOOL_CALL` | VBASE+580 | replaces a frame's END: the host must act |

**Prompt.** The prompt is `BOS, program, input section, SEED, seed frame`. The input section is
a list of T_IB / T_IS / T_IE / T_IEOF tokens. Row `i` (its 0-based index in the section) is a
memory write:

* `T_IB(v)` writes byte v at `0x10000 + i`. The program's initialised data segment (string
  literals) is the first rows, so it lands at the addresses compiler32 gave it.
* `T_IS(v)` writes byte v at `0xC00000 + i`.
* `T_IE` / `T_IEOF` write byte 1 / 2 at `0xE00000 + i`.

The host supplies only the tokens. The model computes each row's index `i` (mechanism 1–3 in
§2) and keys the row into the same memory attention that holds ordinary stores. A program's
loads read the rows like any other memory. The rows are older than every frame, and programs
never store to the stdin or flag regions.

**Neural stdout (mode `neural`).** Opcode PRTF (33) is the one-byte output primitive. Its frame
is:

```
PC AX SP BP STK  </think>  BYTE(AX & 255)  <think>  0 0 0 0 0 0  END
```

The MEM section's marker, address-byte-0 and address-byte-1 tokens become the three output
tokens. The registers behave as for NOP. Generation starts inside the think block (the prompt's
SEED token opens it), so the visible text is exactly the bytes between `</think>` and
`<think>`. That is one end/restart of the think block per output character.

**Requests.**

* Mode `neural`: READ (31) is "need more stdin". The frame is a NOP frame whose END is
  `T_TOOL_CALL`.
* Mode `tool`: OPEN/READ/CLOS/PRTF (30–33) each emit a NOP frame ending in `T_TOOL_CALL`.

When the host sees `T_TOOL_CALL`:

* In neural mode it appends the user's next input to the input section: T_IS bytes, then T_IE
  (or T_IEOF at end of input).
* In tool mode it performs the call and appends the result: 4 T_IS bytes (little-endian result),
  then for READ the bytes read.

The host reads the call's arguments at SP+8.. from the memory that the model's own tokens
wrote: the input section plus the MST frames. A frame's op is `code[previous frame's PC]`.
Formatting and file access are the runner's job. No value enters the machine except as tokens.

**Re-prefill.** After appending, the host re-prefills `BOS, program, input section, SEED, seed
frame` followed by the model's own emitted frames, verbatim and in order. It then continues
greedy generation. The host never creates or alters a frame token. It only places
host-supplied input tokens, which is the same kind of host power as context compaction
(`AUTONOMOUS_VM_LONGRUN.md`). On every re-prefill the runner checks that the model's argmax at
each replayed frame position equals the replayed token. Every gate below reports an empty
inconsistency list.

Long runs use the same frame-selection compaction (rules R1–R4 of `autonomous_longrun`,
unchanged). The input section is part of the prompt, so it is always kept.

**Deviation from the blog, stated.** The blog has the VM emit the buffer *address* before
input arrives, and then writes the input bytes at that address. Here input lands at a fixed
region (`0xC00000 + global row index`), and the C library copies it into the caller's buffer
with ordinary stores. The request frame carries no address. The blog's ALiBi-signature +
comparison-cascade offset recovery becomes, under RoPE, a zero-key uniform-attention count plus
threshold banks (§2). Markers are not pinned for eviction; the input section is simply never
evicted.

## 2. Mechanisms (weights)

Every addition asserts that the lanes, heads and units it uses were free in v2.

1. **Counting head**, L0 q-head 5 / kv group 0.
   * Key lane 31 is `16·(INB + INS + INMARK + BOS − ONE)`. It is exactly 0 on the 515 input
     ids and BOS, and exactly −16 on every other id: power-of-two weights, so it is exact under
     FMA and in any summation order.
   * The query is the constant 24, so every other key scores ≤ −47.9 at any distance ≤ 32,767.
   * The value is the BOS one-hot.
   * So the head outputs `x = 1/(i+2)` on input row i, into a free channel.
2. **Offset banks.** A step `[i ≥ k]` is a SiLU pair with gates `G(t_k − x) ± 128`.
   * L0, coarse: 63 steps at k = 16, 32, … build the nibble-1 and nibble-2 one-hots of i by
     telescoping, in scratch lanes (ANIB/BNIB, which are dead before L21).
   * L1: those one-hots are sharpened in place.
   * L2, fine: 960 steps (k = 16j + r). Each step carries `2^20·(N1[j&15] + N2[j>>4] − 2)` in
     its gate, so only the row's own block can fire. Together they build the nibble-0 one-hot.
   * Every scratch lane is therefore a sum of at most about 16 terms, which keeps the fp32
     error bound small and order-independent.
3. **Phase stage**, L3.
   * Each one-hot drives a G=512 SiLU pair whose ON output is the nibble's exact cos/sin,
     written into ADRB (the memory-CAM address phases).
   * The high nibbles of the three bases come from the kind lanes. G_MEME is set to 1 at L0.
   * Scratch is cleared.
   * From there the existing L4 MBYTE copy, the L10 phase compensation and the L22 memcam treat
     the row exactly like a stored byte.
4. **Output byte route** (neural).
   * An L7 head in a fresh kv group copies the AX byte-0 token (Δ19) at frame row 25.
   * 8 L7 FFN units route it into the adder's A operand on PRTF frames, so row 25 emits
     BYTE(AX & 255).
5. **Emission.**
   * `T_THINK_END`, `T_THINK_START` and `T_TOOL_CALL` are the rows of MNP, BYTE(0) and END,
     plus 1 on a channel D that no weight reads. L23 writes D = −12 on every row, and +12
     instead on the rows that must emit one of these tokens: rows 24 and 26 of a PRTF frame,
     and row 33 of a request frame.
   * Input-section tokens carry no ISBYTE/PHASE lanes. L23 writes −24 on their kind lanes, so
     they never win against the matching BYTE token.
6. **Op aliasing.** The T_OP token of each I/O op also carries the NOP lane, so register / STK /
   MEM routing is NOP's. The op's own lane gates mechanisms 4 and 5.

Added weights:

| mode | sha256 | non-zeros (v2: 915,996) | added FFN units (L0/1/2/3/7/23) |
|---|---|---|---|
| neural | `c188dc7f38a1bd2649803f91113d3ab78833c264e0ed72ffe459907c3f9186c9` | 935,907 | 128 / 60 / 1,920 / 126 / 8 / 5 |
| tool | `61f0c8ad4b08b7da6e541aed21e45cfbb239ee104e9eb1de1d0806c4bb0b88cc` | 935,799 | 128 / 60 / 1,920 / 126 / 0 / 6 |

Plus 2 q-heads in neural mode (1 in tool mode), 2 + 4 channels and 517 vocabulary rows.

## 3. Software: libc and linker

`c4_min/io05b_link.compile_io(src, mode)`:

* compiler32 (the canonical compiler) compiles the user program plus the mode's C library, then
  the linker rewrites every syscall site (`printf/read/open/close/getchar/putchar`) into `JSR`.
* Stubs are appended, so no address moves.
* Only the library sections that the program names are linked.

Neural mode (`io05b_libc_neural.c`):

* printf formats **in transformer-executed bytecode**:
  `%[-0][width][.prec][l|h]{d,i,u,x,X,c,s,%}`. It reads its varargs through a per-argc stub.
  This covers what the system-prompt compiler uses (`printf("%c")`, `read(0, …)`) and the
  flags, widths and precision in the Doom sources.
* A "lite" printf (no flags/width) is linked when no format string needs more.
* getchar/read walk the stdin rows and flags. At a T_IE flag they execute the READ request.
* open/close return −1 (files need tool mode).

Tool mode (`io05b_libc_tool.c`): per-(op, argc) stubs `ENT 0; <op argc>; JSR __lib_tres; LEV`.
The result and READ bytes come back as T_IS rows.

Costs (measured on the reference VM): c4 codegen is about 29 VM steps per literal character
printed. The lite printf is 639 instructions (5.1K prompt tokens); the full one is about
1,220 instructions.

## 4. Limits

* **Input-section rows: N_MAX = 1,024.** This covers data, stdin, tool results and markers
  together, and is the threshold bank's range. The host refuses a longer section. Raising it
  needs more fine/coarse units (L2 has about 2,550 free) and a matching proof run.
* **Memory reach.** Reads of input rows older than about 12K tokens are subject to the same
  zero-sink limit as any store (`PROOF_05B_MEMORY_READ_PATH.md`). Compaction resets the age,
  because the input section sits next to the kept frames.
* **One re-prefill per request.** In tool mode every printf is a request, so cost is quadratic
  in the number of calls. Neural stdout needs no request.
* **argv** is wired for programs linked by `io05b_link.compile_io(..., argv=...)` (§5; gated
  2/2, neural and tool, `argv_{neural,tool}.json`); only the corpus adapter runs `main()`
  without arguments.
* `printf` output is bounded by VM speed: 29 steps per character, 35 tokens per step.

Proposed FEATURE_MATRIX text (0.5B column, I/O row):

> Opt-in I/O build (`build_io`; default v2 weights unchanged). Neural stdout uses
> `</think>`/byte/`<think>` frames; printf runs in transformer-executed bytecode. Stdin and the
> data segment are input-section memory rows whose offsets the model recovers itself, proven
> for 1,024 rows. Tool-call mode uses TOOL_CALL frames for OPEN/READ/CLOS/PRTF, with results
> returned as tokens. Gated against the reference VM and gcc (see IO_05B.md). Limits: 1,024
> input rows; one re-prefill per request.


## 5. Interface for other branches (self-host: `feat/05b-selfhost-paging`)

* **Weights.** Call `autonomous_qwen05b_io.build_io("neural" | "tool")`. It returns the vm
  (`vm.model`, `vm.io`), built on the unchanged v2 builder. Sparse exports come from
  `analysis/io_05b/build_export.py <mode>`.
* **Compiling.** Call `io05b_link.compile_io(src, mode, argv=None)`. It returns:
  * `code`: isa.Instr list, already linked;
  * `data`: the bytes of the data-segment rows;
  * `input_tokens`: the T_IB rows;
  * `symbols`.

  printf/read/open/close/getchar/putchar may be used freely. In neural mode, `read(0, buf, n)`
  returns the bytes delivered so far (at least 1), requesting more at a boundary, and 0 at EOF.
  This matches the compiler's slurp loop.
* **Prompt.** `build_prompt_io(code, input_tokens + io05b_link.stdin_tokens(stdin_bytes,
  eof=True))`. The input section is at most 1,024 rows in total.
* **argv / the compiler ABI.** Pass `compile_io(..., argv=[b"prog", ...])`; a `main` with
  parameters gets `[b"prog"]` by default.
  * The data rows are zero-padded to cover every compiler32 global slot (4·len(data)).
  * After the padding come the argv strings, then the word-aligned pointer array with a NULL
    terminator.
  * `code[0]` becomes `JMP` to an appended stub `IMM argc; PSH; IMM argv; PSH; JSR main;
    ADJ 2; HALT`.
  * The stack stays the 0.5B's SP_INIT = 0x10000, below the data.
* **Running.** `io05b_run.run_io(engine, code, mode, input_tokens, stdin_blocks=...,
  tool_runner=..., compact_tokens=...)` is the host loop: re-prefill on TOOL_CALL plus
  R1–R4 compaction. `io05b_run.reference(...)` is the matching reference VM.

## 6. Files

* `c4_min/autonomous_qwen05b_io.py` — the wrapper (`build_io`, token ids, `build_prompt_io`).
* `c4_min/io05b_oracle.py` — the reference VM and token serialiser.
* `c4_min/io05b_link.py`, `c4_min/io05b_libc_neural.c`, `c4_min/io05b_libc_tool.c` — compiler
  driver, linker and library.
* `c4_min/io05b_run.py` — host loop: re-prefill, compaction, tool runner, token memory,
  LeanEngine / HFEngine.
* `c4_min/io05b_gate.py`, `c4_min/io05b_programs.py` — I/O gates (vs reference VM and gcc).
* `c4_min/io05b_corpus.py`, `c4_min/io05b_spec_source.py` — the 1,096 corpus with I/O on (lanes
  / compaction / speculation).
* `analysis/io_05b/build_export.py` — build + sparse export, to `~/c4_runs/io05b/`.
* `analysis/io_05b/proofs/p{1,2,3}_*.py` — the proofs.
* Gate outputs: `~/c4_runs/io05b/gates/*.json`.

## 7. Wave 14 (2026-12-23): the same I/O gates through the C4-C runtime

The 18 neural-I/O programs of §0 (asm 5, argv 1, print 6, stdin 6 incl. `interactive` with 2 mid-run
READ requests) run by the C4-C ONNX runtime's 0.5B driver (native gcc `-m32` build of
`c4_min/onnx_c4/c4onnx.c`, the rank-2 graph of the recommended build v5i+mul+cmp `7621d7b1`), which now
places the input-section rows and the mid-run deliveries itself. Gate `c4_min/onnx_c4/gate05b_io.py`:
prompt == `build_prompt_io` token for token, every emitted token == `io05b_run.reference` (signed
DIV/MOD), stdout == reference == gcc, READ requests == reference. Queue records, all PROVEN (TEST):
`w14-c4onnx05b-io-asm-argv` (6/6, 24,331 tokens), `w14-c4onnx05b-io-print-<name>` (6/6, 626,576 tokens),
`w14-c4onnx05b-io-stdin-<name>` (6/6, 386,756 tokens): 18/18 programs, 1,037,663 emitted tokens, the
same count as the onnxruntime chain on this build. Not through the C4-C driver: delivery-relative
input and tool mode. Tables and verbatim record lines:
`CHECKLIST_ONNX_BUNDLER_QUINE.md` §9.6, `ONNX_05B.md` §5. Code paging (non-I/O programs over 65,536
instructions): `w14-c4onnx05b-paging` 4/4, same section.
