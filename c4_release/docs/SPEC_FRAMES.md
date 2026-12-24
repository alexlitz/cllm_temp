# Sound speculation (chunked verify) on the fp64 / fp32 35-byte frame networks

*[draft — AI-written, pending review]*

Branch `perf/spec-frames` (off `minflop-canonical` 903de11e), 2026-11-25. No weight of any
build or package was changed: every network here is the merged frame build
(`MINPARAM_35BYTE_FRAMES.md`), with the same build fingerprints: fp64 `67c15c67`, fp32
`6844352e`, fp64-io neural `74cb0371` / tool `bd21c0c4`, fp32-io neural `fe150408` / tool
`ffb07cc1`. Code: `c4_min/minparam_frames/{batch,spec_run,spec_gate,spec_bench,doom_probe}.py`,
plus `--engine spec` options in `selfhost_io.py` and `selfemu.py`. Results are in
`analysis/spec_frames/`. Every run used the CPU with 1 thread per process, on the shared
machine (load average 70–130 on 64 logical CPUs, swap in use). Rates for the same
configuration varied up to ~2× between runs. Nothing below is projected. The one
time estimate is labelled *derived*.

## 1. What was built

**Chunked verify** (`batch.speculate`). The network decodes as before (prompt, then the
greedy loop), but each round feeds a drafted chunk `[e_last, d_1 … d_{S-1}]` through the
network in **one batched pass**:
* it accepts the longest prefix with `argmax_i == d_i`;
* it appends the network's own argmax at the first mismatch (or after the chunk);
* it rolls the cache back to the accepted rows.

Every emitted token is therefore the network's argmax at its position, given the emitted
prefix. That is the plain greedy stream **for any draft**: a wrong draft only costs time.
The draft is cut at the first token outside the unembedding's id set, since such a token
can never be accepted. It is also cut after a stop token (`HALT`, `TOOL_CALL`). The chunk
size adapts: it doubles up to 1,120 rows on full acceptance and shrinks to about the
accepted length on a mismatch (minimum 2).

**Batched evaluator** (`batch.BatchRunner`). Same weights, and the same semantics as the
fast evaluator `core.Runner(mode="fast")`:
* step-scoped cells run only on step rows;
* each head sums only over its support rows, inside the same ALiBi window rule.

It works sublayer by sublayer over all rows of the chunk. At an attention sublayer the
keys and values of all chunk rows are appended to the cache first. Then each query row
attends only to cached rows at positions ≤ its own, which keeps it causal. Content
(CAM) heads look up the query's key, then drop entries later than the query row.
Weight matrices are used in gathered form: each sublayer multiplies only the lanes its
cells read and adds only into the lanes they write. The dense lane width is never
multiplied through.

**Why the float results are identical.** The only change from `Runner.feed` is how the
float work is grouped: a matrix product over the chunk instead of one matrix-vector
product per row, and a padded softmax over each query's window.
* Products of dyadic or integer operands are exact in any order (the proven bounds in
  `MINPARAM_35BYTE_FRAMES.md` §3).
* Every head selects exactly one row with weight exactly 1, or nothing (`*-heads` proofs),
  so the padded softmax sums one nonzero term.
* The one deliberately inexact path is fp64's log-sink reciprocal: its PWL-ln layer
  (112 relu cells) and its sink cell. The runner detects it mechanically (any non-dyadic
  weight in a sublayer group) and evaluates it **row by row with the per-token code
  itself**, so its rounding is identical too.

This is checked, not assumed. The gates compare every residual lane of every row with
the plain evaluator (`np.array_equal`, values; −0.0 and +0.0 count as equal), as well as
every token.

**Cache eviction for long runs** (`BatchRunner.prune`). A support row older than "the
latest committed support row of the same head (for content heads, of the same key) −
800/ρ − 1" lies outside every later query's window, so the fast evaluator never reads it
again. Prune drops these rows. The host is evicting entries the network gives weight
exactly 0; it computes no value. On the depth-3 run this kept the cache at 24–85K rows
while 39M rows were dropped.

**Drafters** (`spec_run`). Any callable `drafter(pos, n) -> ids` works:
* `TokenDrafter(ref_tokens, kind)` with kind honest, empty, corrupt (every 97th token
  changed), shift (one position early), random, or io_tamper (stdout bytes after
  `</think>` flipped, `TOOL_CALL`→`END`, and a third of `END`s→`TOOL_CALL`);
* `TraceStream(trace)`, which serves the reference trace lazily for long runs.

The drafts here come from the reference VM (`validate_autonomous_corpus88.reference` /
`io05b_oracle`). Any faster VM would do, because the draft is untrusted.

**Import surface** (for the self-host levels agent and others):

```python
from c4_min.minparam_frames import spec_run as S
g = S.generate(code, "fp64", drafter=S.TokenDrafter(ref_tokens))       # base builds
eng = S.SpecFrameEngine("fp64", "neural", S.TokenDrafter(ref["tokens"]))  # I/O builds:
io05b_run.run_io(eng, code, "neural", inp, ...)                         # drop-in for io_gate.FrameEngine
S.generate_stream(code, S.TraceStream(trace))                           # long runs, streamed check
python -m c4_min.minparam_frames.selfhost_io --kind fp64 --src loop --engine spec --out x.json
python -m c4_min.minparam_frames.selfemu --kind fp64 [--depth 3] --engine spec --out y.json
```

`SpecFrameEngine` also batches the re-prefill after each `TOOL_CALL`. The replay check
(the network's argmax over the replayed frames must equal them) is computed from the
same batched pass.

**Not built:** a GPU or torch evaluator, and multi-thread evaluation. After batching,
the cost per chunk is mostly Python/numpy calls per sublayer (36 sublayers in fp64, 208
in fp32), plus per-query dictionary lookups for the CAM heads. A GPU would pay a kernel
launch per call instead. Bit-identity of the fp64 reciprocal path would also need its
rows on the CPU. Nothing was measured, so no claim is made.

## 2. Gates (proof queue, TEST jobs; frozen worktree at `fd4ab502`): 30/30 PROVEN

Every emitted token of every speculative run is compared with the reference stream. That
is the stream the plain decoder of the same build fingerprint was gated equal to
(`MINPARAM_35BYTE_FRAMES.md` §4, §10). Jobs marked "+ plain" also ran the plain
one-token-per-forward decoder in the same job and required:
* tokens identical to it;
* for corpus jobs, **every residual lane of every row** equal to the per-token fast
  evaluator (`np.array_equal`).

Verdicts are copied in `analysis/spec_frames/queue_verdicts/`; per-program JSONs are in
`analysis/spec_frames/gates/`.

| gate | fp64 | fp32 | fp64-io neural | fp64-io tool | fp32-io neural | fp32-io tool |
|---|---|---|---|---|---|---|
| corpus88, drafts honest / empty / corrupt / shift / random (+ io_tamper on I/O builds) + plain tokens + residuals (`specf-*-c88-adv-{0,1}of2`) | **88/88**, residuals 88/88 | **88/88**, 88/88 | **88/88**, 88/88 | **88/88**, 88/88 | **88/88**, 88/88 | **88/88**, 88/88 |
| full 1,096 corpus, drafts honest + corrupt, 2,819,436 tokens per draft (`specf-*-c1096-{0,1}of2`) | **1096/1096** | **1096/1096** | **1096/1096** | **1096/1096** | **1096/1096** | **1096/1096** |
| I/O sets asm + argv + stdin through `run_io` (incl. interactive re-prefills), drafts honest / io_tamper / corrupt, + plain FrameEngine tokens (`specf-*-neural-io-small`) | — | — | **36/36** (12/12 == plain) | — | **36/36** (12/12 == plain) | — |
| I/O set print (612,856 tokens), same drafts + plain (`specf-*-neural-io-print`) | — | — | **18/18** (6/6 == plain) | — | **18/18** (6/6 == plain) | — |
| tool sets asm + tool + argv incl. tool_cat_file (22 re-prefills), same drafts + plain (`specf-*-tool-io-all`) | — | — | — | **18/18** (6/6 == plain; tool_cat_file: spec 138 s vs plain 7,616 s in the same job) | — | **18/18** (6/6 == plain; tool_cat_file: spec 144 s vs plain 10,185 s in the same job) |

The fp32 tool_cat_file was also run locally, speculative only, with drafts honest /
io_tamper / corrupt: **3/3 exact**, honest in 153 s, against 6,099 s for the merged plain
run (`gates/io_fp32-tool_catfile_speconly.json`).

(The PROOF_RESULT line of the I/O-set jobs says "+ plain decode & residuals". For I/O
sets only the tokens are compared with the plain FrameEngine; residuals are compared in
the corpus jobs.) The I/O rows also require stdout == reference, requests (and the tool log) == reference,
and no replay inconsistency across re-prefills.

**Adversarial drafts cost time, never tokens.**

| draft, corpus88 total over both shards | fp64 | fp32 | fp64-io neural |
|---|---|---|---|
| honest | 9 s | 13 s | 14 s |
| corrupt (every 97th token) | 21 s | 35 s | 28 s |
| io_tamper | — | — | 36 s |
| shift (one early: nothing accepted) | 394 s | 571 s | 458 s |
| empty | 491 s | 670 s | 533 s |
| random | 510 s | 690 s | 586 s |
| plain decoder, same jobs (prefill + decode) | 269 s | 349 s | 346 s |

A draft that is never right costs 1.5–2× plain, since each round evaluates at least
2 rows per emitted token. The emitted stream was identical in every case.


## 3. Speed, plain vs speculative (CPU, 1 thread, B = 1)

`spec_bench` on corpus88 programs 501, 900 and 575 (13,918 tokens). Plain means
`core.Runner(fast)`, decode only. Spec means the honest draft, timed end to end
**including the prompt prefill**, as the median of 3 runs after a warm-up. Both streams
were asserted equal to the reference. Load average was 97–131. Files:
`analysis/spec_frames/bench_*.json`.

| build | plain tok/s | spec tok/s, chunk 280 | **spec tok/s, chunk 1,120** | speed-up (1,120) |
|---|---|---|---|---|
| fp64 | 522 | 14,940 | **17,811** | 34× |
| fp32 | 410 | 9,507 | **16,858** | 41× |
| fp64-io neural | 428 | 10,278 | **16,818** | 39× |
| fp64-io tool | 390 | 8,707 | **12,365** | 32× |
| fp32-io neural | 344 | 7,291 | **9,910** | 29× |
| fp32-io tool | 348 | 7,434 | **12,473** | 36× |

With 35 tokens per VM step, 17K tok/s is about 490 VM steps/s through the frame network.
That is of the same order as the packages' state-vector `step()` (793–810 fp64 / 43–45
fp32 steps/s, quoted from `MINPARAM_35BYTE_FRAMES.md` §6). On the long workloads below
it reached 14–23K tok/s end to end (depth 3: 23.3K tok/s, 665 steps/s).

## 4. The slow frame workloads, with chunked verify

Every row below compares every emitted token with the reference. The "plain" column is
the merged branch's plain run of the same build and command
(`MINPARAM_35BYTE_FRAMES.md` §4 and §10). Those runs were made at a different time
under a different load, so the ratio is indicative only.

### 4.1 Self-host L1 through frames (neural I/O build)

The original READ/PRTF compiler (7,125 instructions) runs through the frame path. Pass
requires all of:
* every token equals the reference;
* the words parsed from the model's own stdout equal the host compiler32's;
* the compiled program, re-run on the frame machine, is exact with the right exit code.

| program | tokens | fp64 spec | fp64 plain (§10) | fp32 spec | fp32 plain (§10) |
|---|---|---|---|---|---|
| one-liner `return 6*7` | 929,741 | **pass, 65.6 s** | 2,633 s | **pass, 59.6 s** | 3,268 s |
| if/else | 3,533,706 | **pass, 257.2 s** | 10,218 s | **pass, 223.0 s** | 13,764 s |
| loop | 4,026,191 | **pass, 293.5 s** | 12,053 s | **pass, 269.4 s** | 15,348 s |

All six give bytecode equal to the host (5 / 34 / 39 words) and exits 42 / 10 / 45. The
plain runs took 44 min to 4.3 h each; the speculative runs take 1–5 min. Files:
`analysis/spec_frames/selfhost_*_spec.json`.

### 4.2 Self-emulation (base builds)

| run | steps | tokens | fp64 spec | fp32 spec | plain (§4) |
|---|---|---|---|---|---|
| depth 2, sum (exit 15) | 13,651 | 477,786 | **pass, 26.5 s** | **pass, 20.4 s** | fp64 1,958 s, fp32 1,848 s |
| depth 2, ALU div/mod/subneg/mul/cmp | 1,935–3,949 | 67,726–138,216 | **5/5**, 3–8 s each | **5/5**, 4–6 s each | 5/5 |
| **depth 3**, sum: E2 = emulator of E1 = emulator of the guest (14,193 instructions) | 1,337,090 | 46,798,151 | **pass, 2,011 s** (23.3K tok/s, 665 steps/s), exit 15 | not run: 46.8M positions exceed fp32's exact-position limit 2^24 | not run before |

Depth 3 is new on the frame path. It was streamed with `generate_stream`: every token is
checked on the fly against the reference trace, and the stream is hashed. Pruning held
the cache at 24–85K rows. File: `analysis/spec_frames/selfemu3_fp64_sum_spec.json`.

#### 4.2.1 Depth 2 and 3 on the unbounded builds with eviction: fp32, fp64 and mixed (wave 14, 2026-12-23)

*[draft — AI-written, pending review]* Branch `wave14-open-cells-gpu`. The fp32 depth-3 run was open because the
bounded fp32 build's positions are exact only below 2^24 rows and the stream is 46.8M tokens. The unbounded builds
(`build(unbounded=True)`: periodic position lane, anchor readouts, (D)+(Z) eviction) have no such limit.
`analysis/wave14_open_cells/selfemu_unbounded.py` runs the same programs as `selfemu.py` (same guest, same E1 and
E2 = the interpreter of E1) on an unbounded build through `batch_u.EvictBatchRunner`, with the greedy draft → verify
rule of §1: chunks of ≤ 1,120 rows; every emitted token is the network's argmax given the emitted prefix and is
compared with the reference trace on the fly; each round is committed, so eviction is final. CPU, 2 threads, queue
records (TEST). The tool can resume from a checkpoint; no resume was needed.

| run | steps | tokens | fp64 unbounded `a0edd29c` | fp32 unbounded `514959f5` | mixed unbounded `13c24264`, dtype plan |
|---|---|---|---|---|---|
| depth 2, sum (exit 15) | 13,651 | 477,786 | not re-run | **pass**, 10 s (`w14oc-isa-depth2-fp32-unbounded`) | **pass**, 10 s (`w14oc-isa-depth2-mixed-plan-unbounded`) |
| **depth 3**, sum (E2, 14,193 instructions) | 1,337,090 | 46,798,151 | **pass**, 1,169 s, 40.0K tok/s (`w14oc-isa-depth3-fp64-unbounded`) | **pass**, 1,219 s, 38.4K tok/s (`w14oc-isa-depth3-fp32-unbounded`) | **pass**, 1,191 s, 39.3K tok/s (`w14oc-isa-depth3-mixed-plan-unbounded`) |

In every run all tokens equal the reference, HALT is reached and the exit is 15, the guest's; the depth-3 runs took
41,785 rounds with no rejected row. The three depth-3 streams have the same hash `c6cdec86…` (sha256 over the u32
tokens), which is also the bounded fp64 run's above. The live cache ends at 15,504 rows (peak logged 15,512), against
24–85K under the bounded build's window prune. Negative control `w14oc-isa-depth2-fp32-unbounded-tamper-ctl`
(verdict REFUTED, as intended): one byte token is flipped in both the draft and the reference at index 300,001, and
the network emits the true token there (got 248, the flipped value was 249). Results:
`analysis/wave14_open_cells/results/isa{2,3}_*_unbounded.json`. mixed is evaluated under its dtype plan
(`mixed.compile_plan`: the fp32-designated cells in float32). Not run: the ALU guests at depth 3.

### 4.3 Doom on the frame networks: blocked before step 0 (measured)

`doom_probe.py` loads the Doom bytecode used by `test/doom-on-minparam` and translates
it with that branch's `translate.py` to the 4-byte-slot ABI the frame networks speak.
It then tries to build the frame prompt. Result: `analysis/spec_frames/doom_probe.json`.

| fact | value |
|---|---|
| Doom instructions (c4vm32 ABI) → translated | 553,730 → **863,695** |
| frame prompt / fetch head range | 2 index bytes per entry → **65,536 instructions**; `codec.build_prompt` raises *"The prompt encodes only 16 instruction-index bits"* |
| instructions beyond the fetch range | 798,159 |
| opcodes outside the frame networks' 40 opcode one-hots | LSEEK (40) ×3, FSTAT (41) ×2, GETCHAR (64) ×1, PUTCHAR (65) ×3 |

So neither the title boot→HALT nor the E1M1 frames can start on any of the six frame
builds: the program does not fit the prompt. No frame hash can be compared. Getting
there needs a new build version (not a speculation change):
1. A 3-byte instruction index in the prompt entry, and a 3-byte fetch match. This changes
   the entry layout the frame codec shares with the 0.5B, so it is a codec decision for
   the owner.
2. Opcode one-hots plus tool-request frames for LSEEK, FSTAT, GETCHAR and PUTCHAR, with
   matching ToolRunner and oracle handlers.
3. Doom's 24,032-byte data segment placed as input rows at the addresses its ABI uses.
4. Re-running the embed/heads/step-core proofs for the new build.

The frame I/O builds already have the byte-coherent memory Doom needs, so no
driver-side shim would be required.

*Derived, not measured:* boot→HALT is 97.55M translated steps (from
`DOOM_ON_MINPARAM_SHIPPED.md`). At 35 tokens per step that is 3.41G tokens. At the
25–30K tok/s measured on the depth-3 run, that is about 32–38 h in one process.

## 5. What remains, and why

* **Doom on frames** (§4.3) needs a new build with 24-bit fetch and four more syscall
  opcodes. That is a codec and build change, not a speculation change, and is not done.
* **fp32 depth 3** is beyond the bounded fp32 build's exact-position limit (2^24 tokens). Done 2026-12-23 on the
  unbounded build with eviction (§4.2.1), together with fp64 and mixed.
* **GPU / threaded evaluator**: not built (§1).
* **Adversarial drafts on the full 1,096**: run for honest and corrupted drafts only. The
  empty, shift and random drafts cost about as much as plain decoding (1–2 rows per
  emitted token), so they were run on the 88 corpus and the I/O sets.

## 6. Proposed FEATURE_MATRIX / STATUS_MAP text (the owner decides; shared files not edited)

* **Speculation / draft-verify** (fp64, fp32 frame builds): "Chunked verify on the
  35-byte frame networks (`perf/spec-frames`, `SPEC_FRAMES.md`). A drafted chunk is
  evaluated in one batched causal pass. The longest prefix equal to the network's argmax
  is accepted, plus the network's own next token, so the output equals plain greedy
  decoding for any draft. Gated token-identical on 88 / 1,096 / the I/O sets on all six
  builds, with residuals equal to the per-token evaluator. 29–41× plain tokens/s at
  1 thread (≈10–18K tok/s); depth-3 self-emulation (46.8M tokens) in 2,011 s."
* **Self-hosts** (fp64, fp32), frame-path clause: append "with chunked verify: one-liner /
  if-else / loop in 66 / 257 / 294 s (fp64) and 60 / 223 / 269 s (fp32), vs 44 min–4.3 h
  plain."
* **Self-emulation** (fp64, fp32), frame-path clause: "depth 2 in 20–27 s (fp64/fp32);
  **depth 3 through the frame path: fp64, 1,337,090 steps, 46,798,151 tokens all equal to
  the reference, exit 15, 2,011 s**; fp32 depth 3 exceeds the 2^24 position limit."
* **Doom** (fp64, fp32), frame-path clause: "frame builds cannot load Doom: 863,695
  translated instructions vs the prompt's 65,536-instruction (16-bit) fetch range, plus
  four syscall opcodes outside the frame vocabulary (measured, `doom_probe.json`)."
* STATUS_MAP: "frame-path speculation DONE (gates §2); Doom-on-frames BLOCKED on a
  24-bit-fetch build."

