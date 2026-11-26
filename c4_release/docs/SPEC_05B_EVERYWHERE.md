# SPEC_05B_EVERYWHERE — sound speculation on every slow 0.5B workload, re-measured on current weights

*[draft — AI-written, pending review]*

Branch `perf/spec-05b-everywhere` (worktree `~/c4_wt/spec-05b-everywhere`, off `minflop-canonical`
`903de11e`). No stored weight and no package file was changed. Everything here is an opt-in runner,
a flag on an existing runner, or a measurement. Result JSONs: `analysis/spec_05b_everywhere/results/`;
tables regenerate with `analysis/spec_05b_everywhere/make_report.py`.

**Conditions.** One shared workstation (64 logical CPUs, 2× RTX A5000 24 GB). The CPU load average was
70–150 for the whole session, and both GPUs were at 87–100 % utilisation from other jobs during
almost every GPU run (each JSON records `loadavg` and an `nvidia-smi` snapshot). Several GPU runs were
retried after CUDA OOMs caused by other processes (`*.oom*.log`). Rates are tokens divided by the wall
time of a finished run. The same configuration on the three weight sets (whose compute is identical:
they differ in a few thousand weight values) varied by up to 2.1× between runs, which is contention,
not the weights. Nothing below is projected. Ratios against recorded earlier runs (other days) are labelled as such; two whole-run plain times are *derived* and labelled.

## Short answer

* **Every slow 0.5B workload now has a sound-speculation path** with the same rule as
  `spec_qwen05b.py` (one causal chunk forward over [last emitted token, draft…], emit the model's
  argmaxes up to and including the first disagreement; the draft decides only how many tokens a
  forward yields). New in this branch: the **I/O builds** (`io05b_run.SpecLeanEngine`, the I/O gate and
  the 1,096-with-I/O corpus, lanes and compaction), **KV eviction + speculation**
  (`spec_evict_qwen05b.SpecEvictVM`), and `--npz` on the emulation runner. Self-host and emulation
  already used it (paged driver).
* **`--rowblock` is not needed on v2, v3 or v3+v4b.** Without it, the full ≤ 9,000-token corpus is
  **1,053/1,053** on all three at B=64, S=140, and the DIV/MOD shape sweep that broke v1 is 64/64 at
  every shape on all three. The same harness on **v1 fails 61/64** at those shapes (negative control),
  so the test still discriminates. The fix that removed the need is v2's FMA-exact divide setup (4b),
  not v4b's order-free divide (v2 already passes). Rowblock stays available; it costs about 2× here.
* **1,096 corpus on every weight set, under speculation** (§3): **v2 1,096/1,096** (1,082 uncompacted
  + 14 with compaction), **v3 1,096/1,096** and **v3+v4b 1,096/1,096** (1,088 uncompacted + the 8
  beyond the 32,768 window with compaction). The compaction runs moved to the GPU host engine: the
  longest program (292,916 tokens) takes 865 s, vs 5,895 s on CPU for v1.
* **I/O builds under speculation (was "not run")** (§4): the 1,096 corpus with I/O on, every token
  vs the I/O reference: v2 I/O 1,088/1,088 window-fitting programs (16 with compaction), v3+v4b I/O
  1,088/1,088 uncompacted, v3 I/O 16/16 longest + 1,024 of the rest (run cut by a GPU-memory wait);
  9.1× the recorded plain lanes run on the same 1,056 programs. C programs on GPU: print 6/6
  (including print_widths, which IO_05B had not finished) and stdin 6/6 on v2 I/O; asm, argv, hello,
  tool_hello/tool_missing on all three I/O builds (CPU). A new **v3+v4b I/O build** was exported for
  this (`4e34b665` / `decd848c`).
* **Plain vs speculative, same weights, run back to back (measured):**
  * GPU B=1, 3 programs (5,183 tokens): package `run_ar` 18.6–22.8 tok/s; lean CUDA-graph one-token
    loop 283–318 tok/s; **spec 515–1,096 tok/s**; spec == package token for token 3/3 on every weight set.
  * CPU 1 thread, 8 corpus88 programs: plain lean 38–41 tok/s; **spec 120–144 tok/s (3.1–3.8×)**, 8/8
    identical on every weight set (load 130–150).
  * Self-host paged compile (one-liner, first 1,500 frames = 52,500 tokens, GPU): plain paged loop
    **1,584 s (33 tok/s)**, spec **35 s (1,498 tok/s)**, both exact (v3+v4b).
  * KV eviction (drop mode), CPU: corpus88 plain evicting loop 29–32 tok/s, **spec + eviction 82–91
    tok/s**, 88/88 identical on v2 and on v3; `loop_sum:37` (31K positions) 25 → 49–51 tok/s, same
    evictions and drops as plain.
  * Self-host whole compiles (v3+v4b, spec): one-liner 758 s, if/else 6,928 s (v2-reach: 1,627 s /
    13,186 s), both bytecode == host; 80–91 % of the wall is rebuild prefill.
  * Emulation (v3+v4b): B depth-2 `div` 78 s spec vs 2,200 s plain paged loop (28×); A own-step PASS.
* **Adversarial drafts reproduce plain decoding everywhere they were run**: 96/96 (program × A0–A7 ×
  engine) per weight set vs both the lean loop and the package `run_ar`; I/O-protocol attacks (wrong output
  byte, missing `</think>`, missing/early `TOOL_CALL`, spurious output, random) 5/5 programs × all
  kinds on the asm battery, tool_hello/tool_missing and hello on all three I/O builds (33/33 per
  build); eviction + speculation 24/24 per weight set; a mis-evicting mutant (`age70`) is still caught
  under speculation.

## 0. Weights measured

| label | what | state dict sha256 | sparse export |
|---|---|---|---|
| v2 (canonical) | package weights | `8306321d…` | `hf_release/llmvm-qwen2.5-0.5b/weights/llmvm_qwen05b.sparse.npz` |
| v3 | `rebuild/05b-v3-memhead` (e7aad237) | `e7aad237…` | `~/c4_runs/v3_memhead/v3b.sparse.npz` |
| v3+v4b | `rebuild/05b-v4-divide-on-v3` (3528187f) | `3528187f…` | `~/c4_runs/v4_divide/v3v4b.sparse.npz` |
| v1 (control only) | first release | `5bccf8bb…` | `weights/v1/llmvm_qwen05b.v1.sparse.npz` |
| v2 I/O neural / tool | IO_05B | `c188dc7f…` / `61f0c8ad…` | `~/c4_runs/io05b/` |
| v3 I/O neural / tool | REBUILD_05B_V3 §7 | `cffb9405…` / `b24ee1e3…` | `~/c4_runs/v3_memhead/io05b_v3b/` |
| **v3+v4b I/O neural / tool (new build, this branch)** | `build_io` on `build(version=3, divide='v4b')` (unchanged `analysis/io_05b/build_export.py`, run in the v4-on-v3 worktree) | `4e34b665…` / `decd848c…` (933,262 / 933,154 non-zeros = base + the same 19,911 / 19,803 I/O entries as on v2) | `~/c4_runs/spec05b_everywhere/io05b_v3v4b/` |

The v3+v4b I/O builds are new weight files (not a package change). They are gated here only by
runs (asm battery, argv, and the sets in §4); the I/O proofs P1–P3 were not re-run on them.

## 1. What was added (code)

* `c4_min/io05b_run.py`: `SpecLeanEngine` (prefill and its replay-consistency check unchanged;
  generation in speculative rounds, cut after the first `HALT`/`TOOL_CALL` and at the context limit;
  `run_io` passes the emitted-token offset so the draft stays aligned across re-prefills and
  compactions).
* `c4_min/io05b_gate.py`: `--engine spec`, `--bench-plain` (plain lean loop first, same process; the
  row passes only if the two streams are identical), `--adversarial` / `--adv-kinds` (I/O-protocol
  wrong drafts), `IO05B_NPZ_DIR` to select the build.
* `c4_min/io05b_corpus.py`: `--spec` (lanes: `SpecLanes` with the I/O reference stream as draft;
  long: `SpecLeanEngine` + compaction), `--npz`, `--rowblock`, `--max/min-tokens`.
* `c4_min/spec_evict_qwen05b.py` (new): `SpecEvictVM`, eviction + speculation (§5).
* `c4_min/run_evict_gate.py`: `--spec`, `--S`, `--bench-plain`, `--adversarial`, `--npz`, `--linear`.
* `c4_min/spec_qwen05b.py`: `--opfilter DIV,MOD`, `--queue`.
* `c4_min/emulation05b/run_paged_emulation.py`: `--npz` (the v2 hash is still asserted when it is
  not given).
* Harness: `analysis/spec_05b_everywhere/` (GPU chains with OOM retry, `qcheck.py` → PROOF_RESULT
  lines, `localq.py`, `make_report.py`).

All gates are TEST jobs (measurements), not proofs. Exact-arithmetic soundness of the rule is the
argument of SPECULATION_ALL_MODELS §2.1; in fp32 the chunk forward has other GEMM shapes, so
token-for-token equality with the plain loop is measured on every row that says so.

## 2. Re-gate: is `--rowblock` still needed? (GPU, lanes, CUDA graph)

v1 needed `--rowblock S` on GPU: with all B·S rows in one GEMM the DIV/MOD AX byte flipped with the
GEMM shape (189/1,053 wrong at B=64, S=140; SPECULATION_ALL_MODELS §2.4). Re-run here without
rowblock on the current weights, plus v1 as a negative control:

| B × S, no rowblock | v1 `5bccf8bb` (control) | v2 `8306321d` | v3 `e7aad237` | v3+v4b `3528187f` |
|---|---|---|---|---|
| 64 shortest DIV/MOD corpus programs, 16×35 | **3/64** | 64/64 | 64/64 | 64/64 |
| same, 32×140 | **3/64** | 64/64 | 64/64 | 64/64 |
| same, 64×140 (v1) / 64×70 (others) | **3/64** | 64/64 | 64/64 | 64/64 |
| full ≤ 9,000-token corpus (1,053 programs, 1,282,018 tokens), 64×140 | (189 wrong, v1 doc) | **1,053/1,053** | **1,053/1,053** | **1,053/1,053** |

So the shape dependence is gone on every current weight set, and the harness still catches it on v1.
It went away with v2, which made the L2 divide operand setup exact under FMA (REBUILD_05B_V2 fix 4b:
v1's 2^i/3 packing was exact only for individually rounded products). v4b's order-free divide is
therefore not what removes the need; it is a stronger property (every accumulator exact in every
order, REBUILD_05B_V4_DIVIDE) that the GPU gates above do not distinguish. This is a measured gate,
not a proof: it covers these shapes and these programs.

Cost of keeping rowblock (same corpus, same day, contended GPU): v2 7,939 tok/s without vs 3,638 with
(B=32 rowblock 140); v3 5,990 vs 2,494; v3+v4b 3,893 (B=64, no rowblock) vs 4,264 (B=64 rowblock;
this pair ran under heavier GPU load for the no-rowblock run). **Recommendation:** drop the
"needs `--rowblock` on GPU" caveat for v2/v3/v3+v4b; keep the flag for v1.

## 3. The 1,096 corpus under speculation, per weight set

Every token of every program compared with the reference VM. GPU lanes use the CUDA graph; the
compaction runs are `spec_longrun` on the GPU host engine (B=1, S=140, trigger 9,000 tokens; the
round-cap assertion never fired).

| part | v2 | v3 | v3+v4b |
|---|---|---|---|
| ≤ 9,000 trace tokens (1,053), lanes B=64 S=140, no rowblock | 1,053/1,053, 161 s, 7,939 tok/s | 1,053/1,053, 214 s, 5,990 tok/s | 1,053/1,053, 329 s, 3,893 tok/s |
| 9,000–32,768 tokens (35), lanes B=8, rowblock 140, no compaction | **29/35**; the 6 rec_fib programs first differ at tokens 16,086 (×5) and 15,596 (id 746), the same tokens as v1 and as the plain package loop (age limit); 10,964 s, of which 10,752 s are the two batches whose divergent lanes advance one token per round (draft-useless regime) | **35/35**, 686 s, 739 tok/s | **35/35** (B=4: the B=8 run hit CUDA OOM from other jobs 4×), 1,359 s, 373 tok/s |
| the 6 rec_fib programs with compaction | **6/6**, 144,696 tokens, 16 compactions, 190 s (763 tok/s) | not needed | not needed |
| beyond the 32,768 window (8 programs, 42K–293K tokens), compaction | **8/8**, 1,030,408 tokens, 151 compactions, 2,754 s (374 tok/s; longest 292,916 tokens in 865 s) | **8/8**, 2,776 s (371 tok/s) | **8/8**, 1,511 s (682 tok/s) |
| **total** | **1,096/1,096** (1,082 uncompacted + 14 compacted) | **1,096/1,096** (1,088 + 8) | **1,096/1,096** (1,088 + 8) |

For comparison (v1, SPECULATION_ALL_MODELS §1): the 14 compaction programs ran on CPU at 45–78 tok/s
per process (longest 5,895 s); on the GPU host engine here the longest takes 865 s.

## 4. I/O builds under speculation (docs/IO_05B.md: "speculation path … not run")

Draft = the I/O reference VM's token stream (`io05b_oracle`), I/O tokens included; the host still
only routes tokens (input sections, re-prefill, tool calls). Every row compares every token with the
reference, stdout with the reference and with gcc, the request/tool-call sequence with the
reference's, and the replay-consistency check after each re-prefill.

**1,096 corpus with I/O on** (input section `[T_IEOF]`, I/O neural build; every token vs the I/O
reference, stdout empty, no I/O token emitted; GPU lanes, CUDA graph, no rowblock):

| part | v2 I/O `c188dc7f` | v3 I/O `cffb9405` | v3+v4b I/O `4e34b665` (new) |
|---|---|---|---|
| trace ≤ 13,651 tokens (1,072 programs), 16 lanes, spec | **1,072/1,072**, 1,488,957 tokens, 2,795 s (incl. waits for GPU memory) | 1,024/1,024 exact when the run was stopped by a 30-min wait for GPU memory (other jobs); rerun pending | **1,072/1,072**, 1,488,957 tokens, 2,693 s (incl. waits for GPU memory) |
| the 16 longest ≤ 32,768 (13,651–32,094 tokens, incl. the 6 rec_fib), 4 lanes, spec, **no compaction** (v2: B=1 with compaction, the age limit) | **16/16 with compaction**, 300,071 tokens, 26 compactions, 677 s | **16/16**, 300,071 tokens, 710 s | **16/16**, 300,071 tokens, 566 s |
| beyond the window (8), compaction, spec | not finished at hand-back (stopped); IO_05B has them 8/8 exact with plain compaction on CPU | not run | not run |
| plain baseline (IO_05B, same v2 I/O build, 16 lanes, graph, recorded 2026-11-25) | 1,056/1,056 in 5,016 s (log stops there: the process then waited on GPU memory) | — | — |
| spec, same 1,056 programs, first (killed) run's progress log | **1,056/1,056 in 553 s (9.1× the recorded plain run, different day)**; 1,072/1,072 at 692 s | — | — |

So v3 and v3+v4b I/O builds run the 1,088 window-fitting corpus programs uncompacted (v3+v4b
1,088/1,088 here); v2 I/O needs compaction for the 6 rec_fib programs, like the v2 base.

**I/O C programs** (every token vs the reference, stdout vs reference and gcc, replay check):

| set | where | v2 I/O | v3 I/O | v3+v4b I/O |
|---|---|---|---|---|
| asm battery (5), spec == plain in-process | CPU | **5/5**, 5/5 == plain | **5/5**, 5/5 | **5/5**, 5/5 |
| neural print (hello, print_ints, print_chars, print_loop_sum, **print_widths**, print_strings) | GPU, spec | **6/6**, 612,856 tokens; hello 91 s, print_ints 1,216 s, print_widths 2,624 s (246,156 tokens, 41 compactions; IO_05B had not finished this program), 94–241 tok/s | — | not run |
| neural stdin (echo, upper, read_buffer, sum_numbers, count_lines, interactive) | GPU, spec | **6/6**, 384,656 tokens (interactive: 2 READ requests answered mid-run), 135–642 s per program | — | not run |
| tool_cat_file, tool_stdin | — | **not re-run under speculation** (GPU run stopped to free the GPU for the v3+v4b corpus) | — | — |
| tool_hello + tool_missing, spec == plain in-process | CPU | **2/2**, == plain, 1.22–1.30× | **2/2**, 1.12–1.80× | **2/2**, 1.11–1.86× |
| hello, spec == plain in-process | CPU | **1/1**, == plain, 0.91× | **1/1**, 0.84× | **1/1**, 0.81× |
| argv (neural + tool) | CPU, spec (proof queue) | **2/2** (1,076 s / 696 s) | **2/2** | **2/2** |

Recorded plain runs on the same v2 I/O build (IO_05B, CPU): hello 1,370 s, print_ints 12,024 s,
print_chars 4,527 s, print_loop_sum 6,165 s, print_strings 4,367 s; argv neural 1,672 s, tool 1,077 s.

**I/O-protocol adversarial drafts** (`io05b_gate --adversarial`; each output must equal the plain
lean loop's): `io_wrong_byte` (the first output byte +1), `io_no_think_end` (the first `</think>`
replaced by a byte), `io_no_tool_call` (the first `TOOL_CALL` replaced by `END`), `io_early_tool_call`
(a `TOOL_CALL` claimed at frame 2), `io_spurious_output` (`</think> A <think>` claimed in a plain
frame), `random`.

| build | programs | wrong drafts run | output == plain |
|---|---|---|---|
| v2 / v3 / v3+v4b neural, asm battery (5 programs, every kind that applies, incl. random) | 5 each | 23 each | **23/23 each**; spec == plain 5/5 each |
| v2 / v3 / v3+v4b tool, tool_hello + tool_missing (I/O kinds, no random) | 2 each | 6 each | **6/6 each**; runner call log == reference |
| v2 / v3 / v3+v4b neural, hello (16,836 tokens, 1 compaction; I/O kinds that apply, no random) | 1 each | 4 each | **4/4 each**; spec == plain 1/1 each |

`random` was dropped for the C programs: with a random draft every round advances one token, and a
plain + speculative + 6-draft run of a 16K-token program with compaction re-prefills on CPU exceeded
the 2-hour budget (first attempt: TIMEOUT, no result). It is covered on the asm battery.

**Why the CPU I/O speed-up is small (1.1–1.9×).** The I/O programs link a C library, so the prompt
alone is thousands of tokens, and every READ / tool call / compaction re-prefills the whole context.
On CPU the per-token cost at these contexts is attention FLOPs, which speculation does not reduce
(SPECULATION_ALL_MODELS §2.3), and the re-prefills are unchanged. GPU rows: §4 table.

## 5. KV eviction combined with speculation (`c4_min/spec_evict_qwen05b.py`)

`SpecEvictVM` extends `EvictVM`:

* **Mask on an evicted cache.** Cache slots are no longer positions. Inside the chunk, slot n0+r is
  hidden from chunk query i < r (by position); every pre-chunk slot is visible, as for a one-token
  decode at that position; evicted slots stay `-inf` (mask mode) or absent (drop mode).
* **Roll-back.** After acceptance only the rows of the m accepted chunk positions are kept
  (`n = n0 + m`), so the cache holds exactly the rows the plain loop would.
* **Eviction points.** The plain loop evicts after every `every` decode forwards (at
  t = plen + k·every). A round is capped so it never crosses the next point, and the eviction runs
  exactly there, on the same rows (the policy reads only cached keys' classes, positions and content
  lanes). An assertion fails the run if a round ever crosses a point.
* **Monitors** (H_K key classes, H_Q query classes, H_P fetch-head prompt bound) run on the accepted
  rows only, after acceptance, with the arguments the plain loop uses for those rows. A rejected
  draft row is never classified, so a wrong draft can neither trip nor satisfy a monitor.

Gates (CPU, 1 thread, drop mode, tolerant policy: v2 `policy_tol.json`, v3 `policy_tol_v3b.json`;
`--bench-plain` runs the plain evicting loop in the same process and requires the two streams to be
identical):

| run | v2 `8306321d` | v3 `e7aad237` |
|---|---|---|
| corpus88, 88 programs (130,218 tokens), shards 0+1 | **88/88** exact, **88/88 spec == plain evicting loop**; spec 81.7 / 85.6 tok/s vs plain evicting 29.3 / 29.7 tok/s (2.8–2.9×) | **88/88**, **88/88 == plain**; spec 90.7 / 87.7 vs plain 32.1 / 29.5 tok/s (2.8–3.0×) |
| `src:loop_sum:37` (30,906 tokens, to position ~31.2K) | exact, == plain; **spec 51.0 tok/s (606 s) vs plain evicting 25.1 tok/s (1,230 s)**; both runs made 257 evictions and dropped 435,221 entries; live cache 1.68M floats vs 15.97M without eviction | exact, == plain; **spec 48.7 tok/s (635 s) vs plain evicting 25.7 tok/s (1,202 s)**; 257 evictions / 435,213 dropped in both runs |
| adversarial A0–A7, corpus88 150 / 875 / 1046 | **24/24 == plain evicting loop**, 0 monitor errors | **24/24** |
| mis-evicting mutant `age70` (drops every generated row older than 70 tokens), same 3 programs, spec on | **caught**: 1046 leaves the reference stream at token 321 (the gate fails, as required) | — |

The identical eviction and drop counts on `loop_sum:37` (spec vs plain) are what the
eviction-point cap is for: the two runs evict at the same positions from the same rows. Recorded
earlier for the same program and weights (KV_EVICTION_05B §6, a different day): plain uncompacted
12.1 tok/s, plain evicting 24.0 tok/s.

No eviction policy exists for v3+v4b (it must be regenerated from real forwards and re-proven,
KV_EVICTION_05B §4; not done here), so eviction is not measured on it.

## 6. Self-host (paged driver) and emulation

The paged driver (`run_selfhost_05b.py` → `paged_longrun.run_paged`) already speculates with
`--spec`; these are re-measurements on current weights. **v2 canonical cannot run the on-machine
compile**: it needs reads older than v2's ~12K-token live-read limit (SELFHOST_05B §5 used the
v2-reach weights; v3 removes the limit). So self-host is measured on v3 and v3+v4b.

All on one shared GPU (other jobs at 90–100 %), lean runner, last-dim softmax, R_Z; every token
compared with the byte-memory reference; bytecode decoded from the model's own store frames.

| run | config | v3 `e7aad237` | v3+v4b `3528187f` | earlier (v2-reach `a822f1a4`, SELFHOST_05B §5) |
|---|---|---|---|---|
| compile one-liner, spec | frames ≤ 22,000, code ≤ 10,400, page 8, prefetch 2 | **exact**, 543,831 tokens, bytecode == host, compiled program exit 42; **1,091 s** (869 s prefill), 499 tok/s | **exact**, same; **758 s** (606 s prefill), 717 tok/s | 1,627 s (1,265 s prefill), 334 tok/s |
| compile one-liner, first 1,500 frames (52,500 tokens): **plain paged loop** | same | exact, **1,605 s (32.7 tok/s)**, 15 s prefill | exact, **1,584 s (33.1 tok/s)**, 13 s prefill | — |
| same prefix, **spec** | same | exact, **31.1 s (1,688 tok/s)**, 15 s prefill — **52× plain** | exact, **35.0 s (1,498 tok/s)**, 18 s prefill — **45× plain** | — |
| compile if/else, spec | frames ≤ 24,000, code ≤ 8,400, page 4, prefetch 3 | not run | **exact**, 1,668,346 tokens / 47,667 steps, bytecode == host (34 words), compiled program exit 10; **6,928 s** (6,279 s = 91 % prefill), 241 tok/s, 1,512 rebuilds, max context 32,501 | 13,186 s (12,006 s prefill), 127 tok/s |
| compile loop | same | not run | not re-run (stopped to free the GPU; SELFHOST_05B: exact on v2-reach, 10,284 s) | 10,284 s |

The plain paged loop was run only on a prefix (a full plain compile would take ~4.6 h for the
one-liner at the measured 33 tok/s — *derived*, not run). Over that prefix, rebuild prefills are
1 % of the plain wall and 50 % of the spec wall. Over a whole compile, prefill is 80–91 % of the spec
wall: speculation has removed the per-token cost, and what is left is re-prefilling up to 32.5K
tokens at each of 257–1,512 rebuilds, which it cannot touch (prefix-KV reuse at a rebuild is the
remaining lever, SELFHOST_05B §7).

Emulation (EMULATION_05B kinds A and B) through the same paged driver, v3+v4b only (v2 numbers are
in EMULATION_05B, also speculative; v3 not run):

| program | tokens | result | spec wall (v3+v4b) | v2 (EMULATION_05B, spec) |
|---|---|---|---|---|
| B depth 2 `div` | 77,386 | exact, exit 14 | **78 s** (990 tok/s) | 87 s |
| B depth 2 `mod` | 77,596 | exact, exit 2 | 74 s | 76 s |
| B depth 2 `mul` | 74,026 | exact | 73 s | 73 s |
| B depth 2 `subneg` | 74,866 | exact | 76 s | 73 s |
| B depth 2 `cmp` | 144,726 | exact, exit 2 | 229 s | 221 s |
| B depth 2 `sum` | 494,166 | exact, exit 15 | 631 s | 526 s |
| **A own-step** `pshli` (frames ≤ 11,000) | 1,571,571 | **GATE PASS**: exact, HALT; the emulated continuation equals the real 0.5B's own stream on P | 3,130 s (502 tok/s) | 1,833 s |
| B depth 2 `div`, **plain paged loop** (same driver, no draft) | 77,386 | exact, exit 14 | **2,200 s (35 tok/s) — spec is 28× faster** | — |

B depth 2 total: 6/6 exact, 942,766 tokens (the same count as EMULATION_05B). The v3+v4b and v2 spec rows ran on different days
under different GPU contention; the weights' compute is identical.

## 7. Adversarial drafts (plain corpus path)

`spec_qwen05b --stage adversarial`, CPU, S=70, programs corpus88 150 (DIV), 875 (MOD), 1046, 0,
400, 800; drafts A0 honest, A1 wrong stored value, A2 AX+0x100, A3 wrong boot SP, A4 early HALT, A5
non-canonical token id, A6 dropped step, A7 random; engines host and lanes. Each output must equal
the lean one-token loop and the package `run_ar` (stock HF), and no wrong draft token may be emitted.

| weights | runs (6 programs × 8 drafts × 2 engines) | output == lean plain | output == package `run_ar` | wrong draft tokens emitted | wall (CPU, 1 thread) |
|---|---|---|---|---|---|
| v2 `8306321d` | 96 | **96/96** | **96/96** | 0 | 1,931 s |
| v3 `e7aad237` | 96 | **96/96** | **96/96** | 0 | 1,890 s |
| v3+v4b `3528187f` | 96 | **96/96** | **96/96** | 0 | 1,890 s |

## 8. Workload × weights: plain vs speculative

"Plain" is the loop each workload used before this branch, on the same weights, the same machine
and (where both were run) the same process. All on a contended machine; ratios between rows of
different days are not meaningful.

| workload | weights | device | plain (loop, rate, wall) | **spec (rate, wall)** | output check |
|---|---|---|---|---|---|
| 3 programs, 5,183 tokens (corpus88 425, 1046, 775), B=1 | v2 | GPU | package `run_ar` 22.5 tok/s (231 s); lean one-token 31.1 tok/s (167 s); lean CUDA graph 283 tok/s (18.3 s) | **1,096 tok/s (4.7 s)** | spec == package 3/3, == lean 3/3, == reference 3/3 |
| same | v3 | GPU | 22.8 (227 s); 31.6 (164 s); graph 318 (16.3 s) | **704 tok/s (7.4 s)** | 3/3, 3/3, 3/3 |
| same | v3+v4b | GPU | 18.6 (278 s); 30.8 (169 s); graph 315 (16.4 s) | **515 tok/s (10.1 s)** | 3/3, 3/3, 3/3 |
| 8 corpus88 programs (6,483 tokens), B=1, 1 thread, same process | v2 / v3 / v3+v4b | CPU | lean 40.5 / 39.0 / 38.0 tok/s | **125 / 120 / 144 tok/s** (1.1–11× per program) | 8/8 == plain each |
| 1,053 corpus programs ≤ 9,000 tokens, 64 lanes | v2 / v3 / v3+v4b | GPU | not run (≈14 h at 25 tok/s, SPECULATION_ALL_MODELS) | **7,939 / 5,990 / 3,893 tok/s (161 / 214 / 329 s)** | 1,053/1,053 == reference each |
| 8 beyond-window programs (1.03M tokens), compaction, B=1 | v2 / v3 / v3+v4b | GPU | not run on GPU; v1 CPU lean compaction 26–42 tok/s per process | **374 / 371 / 682 tok/s (2,754 / 2,776 / 1,511 s)** | 8/8 each |
| 1,096 corpus with I/O on (lanes ≤ 32,768) | v2 I/O | GPU | recorded plain lanes (IO_05B, same build, 16 lanes, graph): 1,056 programs in 5,016 s | **1,056 in 553 s; 1,072 in 692 s (progress log of the first run)**; see §4 for the finished runs | every token == I/O reference |
| self-host one-liner, first 1,500 frames | v3 / v3+v4b | GPU | paged plain 32.7 / 33.1 tok/s (1,605 / 1,584 s) | **1,688 / 1,498 tok/s (31 / 35 s)** | both exact |
| self-host compile one-liner / if-else, whole run | v3+v4b | GPU | not run (derived ≥ 4.6 h / 14 h at 33 tok/s) | **758 s / 6,928 s** (80 % / 91 % prefill) | exact, bytecode == host, exits 42 / 10 |
| emulation B depth-2 `div` | v3+v4b | GPU | paged plain 35 tok/s (2,200 s) | **990 tok/s (78 s)** | exact, exit 14 |
| emulation A own-step `pshli` | v3+v4b | GPU | not run | **502 tok/s (3,130 s)** | GATE PASS |
| KV eviction, corpus88 (130,218 tokens), 1 thread | v2 / v3 | CPU | evicting loop 29.3–29.7 / 29.5–32.1 tok/s | **81.7–85.6 / 87.7–90.7 tok/s** | 88/88 == plain each |
| KV eviction, `loop_sum:37` (31K positions) | v2 / v3 | CPU | evicting loop 25.1 / 25.7 tok/s | **51.0 / 48.7 tok/s** | == plain |
| I/O asm battery (5 programs, ≤ 430 positions) | all three I/O builds | CPU | (in-process plain run) | 500–1,360 tok/s per program | 5/5 == plain each |
| I/O C programs (tool_hello, tool_missing, hello, argv) | all three I/O builds | CPU | plain 14.9–32.7 tok/s | 17–61 tok/s (**0.8–1.9×**) | all == plain / reference |
| I/O C programs, GPU (print 6 + stdin 6, 997,512 tokens) | v2 I/O | GPU | no GPU plain run; recorded CPU plain on the same build (IO_05B): 12–17 tok/s, e.g. print_ints 12,024 s | **94–303 tok/s**, e.g. print_ints 1,216 s | 12/12 == reference, stdout == gcc |
| 1,096 corpus with I/O (lanes) | v2 / v3+v4b I/O | GPU | recorded plain, v2 I/O: 1,056 in 5,016 s | **1,072/1,072 lanes + 16/16 longest, each build** | every token == I/O reference |

## 9. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

FEATURE_MATRIX, 0.5B column (replacing the v1 numbers):

* **Throughput, plain loop:** `GPU B=1: package run_ar 18.6–22.8 tok/s, lean one-token 30.8–31.6
  tok/s (v2, v3, v3+v4b, 5,183 tokens). CPU 1 thread: lean 38–41 tok/s on 8 corpus88 programs.
  Contended machine. [^tp05]`
* **Throughput, fast paths (same weights):** `lean CUDA graph B=1: 283–318 tok/s. **Spec: 515–1,096
  tok/s B=1** (== package run_ar 3/3 on each weight set); **3,893–7,939 tok/s over the 1,053
  corpus programs ≤ 9,000 tokens at 64 lanes, no rowblock** (1,053/1,053 on v2, v3, v3+v4b); CPU
  1 thread 120–144 tok/s (3.1–3.8× lean, 8/8 identical). [^tp05]`
* **Self-host speed:** `v3+v4b, spec, GPU: compile one-liner 758 s (v3: 1,091 s), if/else 6,928 s
  (v2-reach: 1,627 / 13,186 s); bytecode == host, exits correct. Over the first 1,500 frames the plain
  paged loop takes 1,584 s, spec 35 s (45×; v3 52×). Whole compiles are 80–91 % rebuild prefill,
  which speculation does not reduce. v2 cannot run the compile (age limit). [^sh05]`
* **Emulation rows (A / B):** append `v3+v4b under spec, GPU: A own-step pshli PASS (1,571,571
  tokens, 3,130 s); B depth 2 6/6 (942,766 tokens); B div 78 s vs 2,200 s for the plain paged loop.`
* **KV eviction:** append `Composes with speculation (spec_evict_qwen05b): corpus88 88/88 and
  loop_sum:37 token-identical to the plain evicting loop on v2 and v3, same evictions and drops;
  2.0–3.0× its tok/s on CPU; adversarial 24/24; the age70 mutant is still caught.`
* **Draft → verify:** `greedy chunked verify on every 0.5B workload: corpus lanes, compaction,
  I/O builds (gate + 1,096 corpus with I/O), paged self-host and emulation, KV eviction. Equality
  with plain decoding measured on every row that ran both (3/3 vs package run_ar on GPU per weight
  set; 96/96 adversarial vs lean and package per weight set; I/O-protocol wrong drafts 33/33 per
  I/O build). **`--rowblock` no longer needed on GPU** (v2, v3, v3+v4b: 1,053/1,053 and the DIV/MOD
  shape sweep 64/64 without it; v1 fails the same sweep 61/64). [^tp05]`
* **Long runs:** append `under spec on the GPU host engine: 8/8 beyond the window in 1,511–2,776 s
  (longest 292,916 tokens in 865 s, v2).`
* **I/O row** (0.5B): append `Speculation path run: see SPEC_05B_EVERYWHERE §4.`

New footnote text for `[^tp05]`: `SPEC_05B_EVERYWHERE.md §2, §3, §8 (v2 8306321d, v3 e7aad237,
v3+v4b 3528187f; 2026-11-25, contended GPUs, rates vary ~2× run to run). The v1 numbers
(SPECULATION_ALL_MODELS §1) are superseded for the 0.5B column.`

STATUS_MAP, 0.5B section (TEST rows, not proofs):

> | S5-1 | `--rowblock` re-gate | PASS: no rowblock needed on v2/v3/v3+v4b (1,053/1,053; DIV/MOD sweep 64/64 ×3 shapes); v1 control 3/64 |
> | S5-2 | 1,096 under spec | v2 1,082 + 14 compacted; v3 1,088 + 8; v3+v4b 1,088 + 8 (all 1,096/1,096) |
> | S5-3 | adversarial (plain path) | 96/96 vs lean and package run_ar, on each of v2/v3/v3+v4b (localq `spec05b-adv-cpu-*`) |
> | S5-4 | I/O under spec | asm 5/5 + 23 wrong drafts, argv 2/2, tool small 2/2 + 6 wrong drafts, hello + 4 wrong drafts, on all three I/O builds; corpus and C sets §4 |
> | S5-5 | eviction + spec | corpus88 88/88 == plain evicting loop (v2, v3); loop_sum:37 == plain; adversarial 24/24; mutant caught |
> | S5-6 | self-host / emulation under spec | v3+v4b one-liner + if/else exact; v3 one-liner exact; emulation A PASS, B 6/6 (v3+v4b) |

## 10. Caveats

* Token-for-token equality with the plain loop is measured, not proven: the chunked forward has
  other fp32 shapes than one-token decoding. Every "spec == plain" in this doc is a comparison of two
  finished streams.
* Where a row compares spec with the reference only, equality with plain follows only where plain
  was also measured to equal the reference (the recorded runs cited in the row).
* "No rowblock needed" is a GPU gate on the shapes and programs listed, on A5000s, torch 2.10/cu128.
* Rates vary up to ~2× with load; every JSON records loadavg and GPU state.
* v3+v4b I/O builds are new, unproven exports (P1–P3 not re-run).
* **Not done / stopped at hand-back:** I/O corpus beyond the window under spec (8 programs; IO_05B
  has them 8/8 with plain compaction); v3 I/O lanes ≤ 13,651 tokens finished only to 1,024/1,024
  (killed by a 30-min GPU-memory wait; the wait is now 600 min); I/O C programs on v3 / v3+v4b on GPU,
  and tool_cat_file / tool_stdin under spec on any build (the CPU print/stdin/tool queue jobs were
  withdrawn as ≥ 10 h each on the saturated CPU queue); a GPU plain baseline for the I/O C programs;
  self-host `loop` compile on v3/v3+v4b (stopped to free the GPU); emulation on v3; an eviction
  policy for v3+v4b (needs regeneration + proof); lanes combined with compaction (still B=1).
* The CPU proof queue was saturated (≈90 pending jobs); most CPU TEST jobs here ran through
  `analysis/spec_05b_everywhere/localq.py` (1 thread each, niced, same record format) instead, with
  records in `~/c4_runs/spec05b_everywhere/localq/done/`; three argv jobs ran in the queue.

## 11. Files and rerun

* Code: `c4_min/io05b_run.py` (`SpecLeanEngine`), `io05b_gate.py`, `io05b_corpus.py`,
  `spec_evict_qwen05b.py`, `run_evict_gate.py`, `spec_qwen05b.py`,
  `emulation05b/run_paged_emulation.py`.
* Harness and results: `analysis/spec_05b_everywhere/` (`gpu_chain2.sh` lanes/rowblock/compaction,
  `gpu_io.sh` I/O corpus, `gpu_iogates.sh` I/O C programs on GPU, `gpu_paged*.sh` self-host and
  emulation, `gpu_extra.sh` lean graph B=1, `submit.py` / `localq.py` CPU TEST jobs, `qcheck.py`,
  `make_report.py`, `results/*.json`).

```bash
cd c4_release
# corpus lanes, no rowblock (GPU) and the DIV/MOD shape sweep
python c4_min/spec_qwen05b.py --stage gate --set corpus1096 --npz NPZ --device cuda:0 --graph --batch 64 --S 140 --max-tokens 9000
python c4_min/spec_qwen05b.py --stage gate --set corpus1096 --npz NPZ --device cuda:0 --graph --batch 16 --S 35 --max-tokens 9000 --opfilter DIV,MOD --limit 64
# compaction on the GPU host engine
python c4_min/spec_qwen05b.py --stage longrun --set corpus1096 --npz NPZ --device cuda:0 --S 140 --compact-tokens 9000
# I/O
IO05B_NPZ_DIR=DIR python -m c4_min.io05b_gate --engine spec --mode neural --set asm --adversarial --bench-plain
python -m c4_min.io05b_corpus --stage lanes --spec --device cuda:0 --linear dense --graph --batch 16 --npz DIR/llmvm_qwen05b_io_neural.sparse.npz --output OUT
# eviction + speculation
python -m c4_min.run_evict_gate --npz NPZ --policy POLICY --mode drop --spec --bench-plain --set corpus88 --output OUT
# self-host, emulation
python c4_min/run_selfhost_05b.py --task compile --src oneliner --npz NPZ --spec --rz --frame-tokens 22000 --code-tokens 10400 --page 8 --device cuda:0 --output OUT
python c4_min/emulation05b/run_paged_emulation.py --what depth2:div --npz NPZ --spec --rz --device cuda:0 --output OUT
```
