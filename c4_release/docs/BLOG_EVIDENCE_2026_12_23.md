# Blog draft: evidence for the open `[check:]` notes (2026-12-23)

*[draft — AI-written, pending review]*

Branch `wave14-blog-evidence` (off `minflop-canonical` ce8a9c65c). The blog draft itself was not
edited. One section per item: finding, evidence, recommended wording. "Body N" is line N of the
draft body the review was run against (`/tmp/blog_review2/body_after.md`); "notes/partK:N" is the
moved-out text (`/tmp/blog_review2/notes/`). Commits marked *(recovered)* are reachable only
through `refs/recovered/all/*`. Everything in items 1, 3 and 4 was run in this session; the
commands are given with each result. Nothing was pushed or uploaded.

| item | verdict |
|---|---|
| 1 Mandelbrot | confirmed runnable: 60×30 on fp64 and fp32 frame networks, 109,997,721 tokens == reference, stdout == gcc (signed-divide builds only) |
| 1 Eliza | confirmed runnable: 6-line conversation on fp64 and fp32 frame networks, 3,628,836 tokens == reference, stdout == gcc |
| 2a carries 150 → 28 → 22 | confirmed (the audit's 137 belongs to a different divide) |
| 2b four checker bugs | three have a repo source; "probe read the wrong layer" has none |
| 2c six compiler-VM defects | confirmed, all six are in `INTERP_VM1096_PROOF.md` and the rebake README |
| 2d seven-minute out-of-arena read | corrected to "my port" (site not recorded for the September read; inferred) |
| 2e multiplication in 6 weights | confirmed as the spec's two-unit multiply; the census cell stores 5 |
| 2f tables replicated 16 times | confirmed for the original nibble VM (16 nibbles per register) |
| 2g1 gate constant about 120 | confirmed, September flag-dim build only |
| 2g2 memory read about 900 times faster | corrected: toy-harness figure against a block-sparse read; sorting alone 6.7× |
| 2h September mirror 0.732 ms | confirmed with caveats (render-only span, quoted native time) |
| 3a 0.5B memory margins | corrected to: gap ≥ 13,168 nats proven on `7621d7b1`; smallest measured on corpus88 22,623 nats; off-slot weight exactly 0 (the "16" is the retired host-driven build) |
| 3b 0.5B one-ulp basin | confirmed on `7621d7b1` (re-measured with a lean-load re-implementation of the one-ulp stage): ~10 one-ulp changes always pass; ~890 fail in 4 of 5 seeds |
| 4 range-check figure | done: `docs/figures/range_check.svg` / `.png`; the draft's three error figures confirmed |

## 1. Example programs on a current frame network

Both programs exist in the repository as c4-subset C and both now run, token for token, on the
current float64 and float32 frame networks.

**Sources.** `old/mandelbrot_c4.c` (166 lines: fixed-point 10.10 Mandelbrot, escape-time loop,
`printf` output, width and height from `argv`) and `old/eliza_simple.c` (103 lines: keyword Eliza,
`getchar` / `putchar`, a `malloc`ed line buffer). Both are unmodified. Other variants are in `old/`
(`mandelbrot_putchar_c4.c`, `mandelbrot_png_c4.c`, `eliza_c4.c`, `eliza_moe.c`, ...) and
`demos/mandelbrot_color_png_c4.c`; they were not run.

**How they were run** (`examples/blog_examples_frames.py`, new):

* compiled with compiler32 and linked with the neural-mode libc by `io05b_link.compile_io`
  (printf, getchar and putchar are C library code compiled to ordinary bytecode; output leaves as
  `</think> BYTE <think>` tokens, input arrives as input-section rows);
* network: the 35-token frame network with neural I/O, unbounded positions and eviction
  (`minparam_frames.io_gate.get_io_net(kind, "neural", unbounded=True)`), base ISA plus the I/O
  opcodes, no macro-instructions;
* evaluator: `gpu_frames2.GpuFrameRunner2` on one RTX A5000 (cuda:0), the driver pattern of
  `analysis/selfhost_levels/frames_selfhost_gpu.py`: the reference VM's token stream is the draft,
  the network is evaluated in causal teacher-forced chunks of up to 350,000 rows, and every emitted
  token is the network's own argmax given the emitted prefix. A mismatch anywhere is a failure.
  This is the token-level computation by the network; it is **not** the plain one-token-per-forward
  loop (that loop runs these networks at 245-358 tokens/s on a CPU, `FEATURE_MATRIX.md` §3.1, which
  would be 3.5 to 5 days for the Mandelbrot below, *derived*; not run);
* reference: `io05b_oracle.Machine` (the reference VM the I/O builds are gated against); stdout is
  read from the network's own output tokens and compared with the reference VM's stdout and with
  gcc (`gcc -std=gnu89`, same source).

Each run held `flock ~/c4_runs/gpu_bench.lock`. "decode" is the GPU time of the teacher-forced
chunks; "wall" includes the Python reference VM that produces the draft, which is most of it.

| program | network (fingerprint) | instructions | steps | emitted tokens | == reference | stdout == gcc | decode | wall |
|---|---|---|---|---|---|---|---|---|
| Mandelbrot 60×30, 50 iterations | fp64, signed DIV/MOD `94663906` | 1,187 | 3,142,792 | 109,997,721 | every token | yes | 38.9 s (2.83M tok/s) | 215.0 s |
| Mandelbrot 60×30 | fp32, signed DIV/MOD `cdd71098` | 1,187 | 3,142,792 | 109,997,721 | every token | yes | 42.8 s (2.57M tok/s) | 216.7 s |
| Mandelbrot 16×8 | fp64, signed `94663906` | 1,187 | 236,059 | 8,262,066 | every token | yes | 2.6 s | 16.9 s |
| Eliza, 6 lines, one input request per line | fp64 `958136bd` | 729 | 103,681 | 3,628,836 | every token | yes | 1.6 s + 4.4 s re-prefill | 11.8 s |
| Eliza, same, interactive | fp32 `b0b4387d` | 729 | 103,681 | 3,628,836 | every token | yes | 2.4 s + 5.7 s re-prefill | 13.8 s |
| Eliza, all of stdin in the prompt | fp64 `958136bd` | 729 | 103,387 | 3,618,546 | every token | yes | 2.1 s | 8.3 s |
| Mandelbrot 32×12 on the **default (unsigned DIV/MOD)** build | fp64 `958136bd` | 1,187 | 312,384 | 10,933,441 | every token | **no** | 6.1 s | 24.2 s |

Verdict lines (verbatim):

```
PROOF_RESULT: PROVEN mandel ['60', '30'] on fp64 frames (94663906, signed_divmod=True, unbounded=True), GPU teacher-forced: 109,997,721 tokens == reference (3,142,792 steps) exact True; stdout == reference True, == gcc True; 1 prefills; 215.0 s wall
PROOF_RESULT: PROVEN mandel ['60', '30'] on fp32 frames (cdd71098, signed_divmod=True, unbounded=True), GPU teacher-forced: 109,997,721 tokens == reference (3,142,792 steps) exact True; stdout == reference True, == gcc True; 1 prefills; 216.7 s wall
PROOF_RESULT: PROVEN eliza  on fp64 frames (958136bd, signed_divmod=False, unbounded=True), GPU teacher-forced: 3,628,836 tokens == reference (103,681 steps) exact True; stdout == reference True, == gcc True; 7 prefills; 11.8 s wall
PROOF_RESULT: PROVEN eliza  on fp32 frames (b0b4387d, signed_divmod=False, unbounded=True), GPU teacher-forced: 3,628,836 tokens == reference (103,681 steps) exact True; stdout == reference True, == gcc True; 7 prefills; 13.8 s wall
PROOF_RESULT: REFUTED mandel ['32', '12'] on fp64 frames (958136bd, signed_divmod=False, unbounded=True), GPU teacher-forced: 10,933,441 tokens == reference (312,384 steps) exact True; stdout == reference True, == gcc False; 1 prefills; 24.2 s wall
```

These are single runs of single programs (TEST, not proof). Result files:
`analysis/blog_evidence/results/{mandel,eliza}_*.json` (stream hashes, stdout, timings).

**Two things the draft should know.**

1. **Mandelbrot needs the signed-divide build.** The source divides negative fixed-point values
   (`zx * zy / SCALE`). The default frame builds divide unsigned, so on them the network still
   matches its own reference VM on every token but the picture is wrong (last table row; sample
   below). The picture equals gcc's on the opt-in signed builds (`LLMVM_SIGNED_DIVMOD=1`,
   `docs/SIGNED_DIVMOD.md`). The two fingerprints used, `94663906` (fp64) and `cdd71098` (fp32),
   are the neural-I/O + unbounded + signed combination; that combination is not listed in
   `FEATURE_MATRIX.md` "Builds" and has no other gate run on it than these two programs.
2. **Eliza's input is a replayed script, not a person typing**, and each input request
   re-prefills the context. The program asks for input when it has none; the driver then appends
   the next line's rows to the input section, re-feeds the prompt and everything emitted so far
   from position 0, and checks that every re-fed position reproduces its token (7 prefills, 0
   inconsistent). That is the I/O protocol of `docs/IO_05B.md` as the frame networks implement it.

**Output samples** (the network's own output tokens).

Mandelbrot 60×30, fp64 and fp32 signed builds (identical, stream sha256 `3b346d89752baad3…`):

```
Mandelbrot Set 60x30 (C4 Fixed-Point)
+------------------------------------------------------------+
|                                     ....-.-.               |
|                                    .....::...              |
|                                   ....::#+:...             |
|                                  .....:####:....           |
|                                .......:####.......         |
|                              ...-+..+--+##-::-...:.        |
|                           ......:##+#########=:-:%.        |
|                        .........:################...       |
|                     ..........:#-###############:...       |
|                    ...........:-#################::.       |
|                  ....::.::....=###################*.       |
|                 .....:+#%#=-::+###################..       |
|                .....::=#####+-####################:.       |
|              .....-.:=#######=####################..       |
|          .........:*#############################...       |
|         ..::#:---=##############################:...       |
|          .........:##############################...       |
|              .....-::+#######=###################*..       |
|               ......:#*######-###################+..       |
|                ......:=###=-::=###################..       |
|                  ....::.:::...-###################@.       |
|                   ............:-#################::.       |
|                     ..........:+-###############:...       |
|                        .........:################...       |
|                          .......:##+#########=:#=-.        |
|                             ....*#::#-++##--:=...:.        |
|                                .......:####:......         |
|                                  .....:####.....           |
|                                   ....:-##::...            |
|                                    .....::...              |
+------------------------------------------------------------+
```

Eliza, interactive, fp64 and fp32 (identical streams, sha256 `1e116cf1a1682b3c…`). Input lines:
`hello`, `i feel sad today`, `my mother never listens`, `no`, `i had a dream about a computer`,
`bye`.

```
=================================
  ELIZA - Neural MoE Chatbot
=================================
Hello! I am ELIZA. How can I help?
(Type 'bye' to exit)

ELIZA: Hello! How are you feeling today?
ELIZA: I'm sorry to hear that. Why do you feel sad?
ELIZA: Tell me more about your mother.
ELIZA: Why not?
ELIZA: What do your dreams mean to you?
ELIZA: Goodbye. It was nice talking to you.
=================================
```

The banner "Neural MoE Chatbot" is the old source's own text; change the string if the output is
shown in the post.

Mandelbrot 32×12 on the default unsigned build (network == reference VM, but not gcc):

```
Mandelbrot Set 32x12 (C4 Fixed-Point)
+--------------------------------+
|                                |
|                                |
|                                |
|                                |
|                         ...    |
|                        ###.    |
|                       ###..    |
|            :#     ####         |
|           ..      ####         |
|                   ####         |
|                     .#         |
|                     :=         |
+--------------------------------+
```

**Not run:** the 0.5B (not attempted; at its measured 120-600 tokens/s the 60×30 Mandelbrot would
take 2 to 11 days, *derived*); the mixed network; the plain one-token loop; the PNG and colour
Mandelbrot variants.

**Recommended wording** for the "Example programs" stub: "First a classic, the Mandelbrot set
(60 by 30 characters, fixed-point, 50 iterations). Compiled with the project's compiler it is 1,187
instructions and runs for 3.1 million steps, 110 million tokens. The float64 and float32 frame
networks each reproduce the reference VM on every token and print the same picture gcc does; a GPU
checks the 110 million tokens in about 40 seconds (the network verifying a draft in parallel, not
generating one token at a time). This needs the build with signed division: the default build
divides unsigned and draws a torn picture. Eliza (729 instructions, a six-line scripted
conversation, 3.6 million tokens) runs the same way, asking for each input line as it needs it."


## 2. History claims

### 2a. Carries: "150 layers to 28, then 22" (body 751): confirmed

The body's chain is the recorded one. The audit's "137 → 22" (`docs/BLOG_CLAIM_AUDIT.md`,
2026-11-20) joins two different constructions.

* **150 layers**, radix-2^16 digit recurrence with carries as FFN ripples: commit `9c0860ecb`
  (2026-09-03, *recovered*), subject "strategy F radix-2^16: honest MEASURED deliverable (150L
  single-forward, 99.971%=31390/31399 byte-exact)". This version was **not** exact: 9 of 31,399
  battery cases wrong.
* **28 layers**, the same radix-2^16 recurrence with attention carries: commit `3083af23e`
  (2026-09-04, *recovered*), body: "Both radices byte-exact FULL 31,399 battery at stock 0.5B geom:
  radix-2^8=48L (256-row preamble, clean +-1 snap), radix-2^16=28L (256-row preamble, multi-step
  correction). vs reciprocal-multiply 22L/19,741 rows." In the tree:
  `docs/recovered/c4_min/DIV_RADIX_ATTN_SRT.md:84` ("collapses F's 150 L → **48 L (radix-2^8) / 28 L
  (radix-2^16)**"), table at line 55.
* **22 layers**, the reciprocal-multiply byte-stream divide on the same carry layers: commit
  `47459e4c3` (2026-09-04, *recovered*), "byte-stream divide: FULL 31,399 battery BYTE-EXACT on
  stock 0.5B geom (q_Linf=r_Linf=0, 0 float64, 22L, 17.3GB)". It needs a 19,741-row reciprocal
  table in the prompt.
* **137 → 35** is commit `eed17a921` (2026-08-14, *recovered*), "#916 FINAL PUSH: the three FEASIBLE
  divmod levers close inline+FF depth 137 -> 35": the August fit-solver inline divide, neither the
  radix-2^16 recurrence nor the 22-layer divide.

Recommended wording: keep "from 150 layers (carries as FFN ripples) to 28, and the
reciprocal-multiply divide built on these carry layers came to 22". If space allows add that the
150-layer version still missed 9 of 31,399 test cases while the 28- and 22-layer versions were
exact on all of them, and that the 22-layer divide carries a 19,741-row reciprocal table. Keep the
existing sentence that these are earlier builds.

### 2b. The four checker bugs (body 704): three sourced, one not

The sentence is not in git history (`git log --all -S'frame-slicing'` finds nothing); it first
appears in the AI-marked text of the draft.

1. **Frame-slicing bug in a harness**: commit `9ad7abeee` (2026-11-19), "STAGE-1 SUBSTRATE COMPLETE:
   imm_halt 2/2 frames byte-exact incl clean T_HALT termination (frame-slicer stride fix)";
   `docs/GOALS.md:254-255` ("harness bugs get called out as harness bugs (the frame-slicer and the
   probe-rule lessons)").
2. **A probe that read the wrong layer**: **no repo source.** The only record is an AI-written
   memory note outside the repository ("The earlier 'uniform L3' was a probe artifact (indexed
   layer-23 head 3, not L3 h3)").
3. **Hand-computed RoPE with a sign error**: one commit subject, `01266ece6` (2026-11-20), "WIP:
   memcam probe (fork died at router 5h limit; was capturing the model's true attention weights vs
   the sign-buggy hand-rope)". It was a probe script's own RoPE (`c4_min/_probe_memcam.py`), not a
   table in a model.
4. **Three driver crashes in the Doom runner**: `docs/DOOM_ON_MINPARAM_SHIPPED.md:66-68` ("After
   fixing a driver bug (a double-`decode` on `rd_str` ...) which had killed the first long run at
   ~240K steps") and `:75-76` ("After two further driver fixes (format-string encoding;
   progress-printer index past the source map)"). Three driver bugs; the doc says only the first
   killed a run.

Recommended wording: "the gates flagged a harness that sliced frames at the wrong stride, a probe
script whose hand-computed RoPE had a sign error, and three driver bugs in the Doom runner, the
first of which killed a long run". Drop "a probe that read the wrong layer" unless the owner
remembers it; there is nothing in the repository to cite.

### 2c. Six defects in the old compiler-generated VM (notes/part8:21): confirmed

All six are documented; the three the reviewer could not find are there under other names. The
six-item list is `analysis/interp_vm1096/rebake/README.md` ("Golden rebake — the six weight-level
defects", table lines 12-17; commit `80828bee6`, 2026-11-16).

| # | README name | draft's phrase | `docs/INTERP_VM1096_PROOF.md` |
|---|---|---|---|
| 1 | MUL NaN | multiplication producing NaN | line 785 |
| 2 | PUTCHAR collision | PUTCHAR writing a band another rule wrote | lines 1020, 1196 |
| 3 | IMM-A sign-ext | immediates zero-extended | line 201 ("The model zero-extends; the ISA sign-extends") |
| 4 | IMM-B byte-1 carry | a carry between steps that dropped the high half of a byte | line 392 ("the AX register re-emission truncates byte 1's high nibble ... for immediates ≥ 0x1000"); lines 809-813 |
| 5 | JMP AX preserve | a taken jump not preserving the accumulator | line 606 ("at a taken-JMP step the previous-AX nibbles are never staged into `OUTPUT` at the AX marker row") |
| 6 | JSR return address | a call saving the wrong return address | line 562 ("after an idx-form JSR the restored PC = ... target+8 ... not the ISA's jsr_idx+1") |

Caveats in the record: the proof doc lists more defect classes than six (lines 1338-1362); six were
chosen for rebake patches. The MUL NaN existed only in the "lookup" golden build ("the efficient
production build never had the NaN", README line 12). The transpiler bugs are D1-D3 in
`docs/PROOF_LEDGER_2026_11_24.md:122`.

Recommended wording: keep the six and say "among others". For the fourth: "the accumulator's
second byte lost its high half when carried to the next step (immediates of 0x1000 and above)".

### 2d. "Seven minutes in, the game reads past its arena" (body 917): corrected to "my port"

* The source of "seven minutes" is commit `4a774e66d` (2026-09-15, *recovered*): "The game goes
  out-of-arena at ~7min of play; the interpreter paths read past the arena via get_unchecked
  (silent UB, no panic) while run_draft's slicing helpers panicked. Now both helpers are
  bounds-checked (in-arena bit-identical, OOB read=0 / store dropped ...)". It records no step,
  tic, address or function. Note the checked path **panicked** (and crash-looped the server); it
  did not "define the read and disagree". `BLOG_REVISION_NOTES.md:463-466` paraphrases this commit.
* `docs/DOOM_MIRROR_DRAFT.md:806-808` (December): "Both out-of-arena reads are the same
  instruction, image code index 263,628: the combat seed-11 read of 0xffffc168 at frame 78; the
  idle read of 0xffffc0c0 at frame 144", in `P_SpawnMissile+229`; §15.1 concludes vanilla
  linuxdoom does not do this and that it is a port bug (`angle_t` lowered to `int`).
* Link between the two (**inference, not recorded**): both are the `doom_interactive_level32`
  image, and the September server ran at 0.37-0.40 fps (commit `7722ded8c`), so seven minutes is
  about 155-170 frames, next to the idle read at frame 144. No source states that the September
  read was code index 263,628.

So the record does not support "the game" (vanilla Doom). Recommended wording: "around seven
minutes in, my port read past the end of its memory arena (months later traced to an angle that the
port had lowered to a signed int; vanilla Doom does not do this). Every unchecked path silently
read whatever was there, and the one bounds-checked path panicked." If the sentence about what
"byte-exact" means under undefined behaviour is kept, it should say the undefined behaviour was
the port's.

### 2e. Multiplication "as few as 6 weights" (body 45): confirmed, and it is not the census cell

* The 6 is the spec's two-unit multiply: `docs/BLOG_SPEC.md:593`, "Multiplication similarly can be
  done with two nodes, one with positive SCALE weight for a in gate and another with -SCALE weight
  in gate and both with weight 1 for b, weight 1/SCALE for down ... which accomplishes
  multiplication in 6 weights."
* The census cell is leaner because operands there are non-negative, so the negative half is dead:
  `analysis/optimizer/optdecomp.py:213`, pass "P1 §593-neg-half collapse (6-weight motif -> 3)"
  (flag `C4_OPT_MUL_LEAN`, default on).
* Run today (`python examples/clever_fp64_machine_census.py`, CPU):
  `mul (§593 direct)  distinct 4  looped 5  unrolled 20  positions 5`.

Recommended wording: "a general multiply takes 6 weights (two SwiGLU units); when the operands are
known to be non-negative half of that is dead, and the multiply cell in the table below stores 5".

### 2f. Nibble tables "replicated 16 times" (notes/part3:112): confirmed for the original nibble VM

That build held each register as 16 nibbles, not 8: `docs/BLOG_SPEC.md:571` ("all values are
handled as 32 bit integers. We represent each as 16 4 bit nibbles"), `c4_min/blogspec_layout.py:36`
(`NIB_PER_REG = 16`), `c4_min/nibble_bitwise.py:152` ("The identical table is applied to every one
of the 16 nibbles"). `nibble_bitwise.py:80-84` adds a later compact mode that uses only the 8
nibbles a 32-bit value occupies. The reviewer's other points stand: c4 has no NOT opcode, and no
current model uses per-nibble tables.

Recommended wording (if the passage stays as history): "replicated 16 times, because that build
kept every register as 16 nibbles, of which a 32-bit value uses 8".

### 2g. Tricks section (body 752-753)

**g1, the gate constant "about 120": confirmed, for one retired build.**
`docs/recovered/docs/FLAGDIM_GATE_SUBTRACTION_PACKING_2026_09.md:77-81`: "`S = 60`", "Recommended K
for the full op set: **K = 2·S = 120**", "an inactive expert's `up ≤ −1.5·S = −90`, and `silu(−90)`
underflows to EXACTLY 0.0 in fp32". Code: `c4_min/fp32_flagdim_gate.py:78` (`K_ZERO = 2.0 * S`) in
commit `94d6ca58c` (2026-09-05), the September 24-layer 0.5B-geometry build (branch
`variants/llm-qwen05b-exact-doom-measured`). No current build uses it. Recommended: keep the
paragraph and add "(used in the September 0.5B-shaped build; the current models route with top-1
selection or use a dense FFN)".

**g2, "about 900 times faster": corrected.**
`docs/HONEST_REALTIME_FPS_KV_STRATEGY_2026_08_24.md:47-49`: "LEVER S address-sorted read: 267.5 ns
vs 1,796 ns block-sparse = **6.72× faster** ... byte-exact N/N at S = 8K/65K/262K"; line 60: "the
read collapses to ~1–2 ns at real width". The 900 is 1,796 ns / about 2 ns (1,796/1.9 = 945), the
sorted search plus an integer compare, on a standalone d_model-64 harness (commit `ae5b44e66`,
2026-08-20, *recovered*, "O(log S) shared-heap read 1.9 ns ... @262K"). The baseline was already a
block-sparse read, not attention over every past write. On the real 0.5B frame the same idea gave
"no wall-clock win (−4.9 %, actually slower)"
(`docs/recovered/docs/DOOM_STOCK05B_QKV_HIERSCREEN_2026_09_06.md:104-105`).

Recommended wording: "In an August benchmark on a small test machine (up to 262K stored writes), a
sorted binary-search read took about 2 ns against 1,796 ns for the block-sparse attention read it
replaced, with byte-identical results; sorting alone was 6.7 times faster. On the 0.5B-shaped
model's short frames it gave no gain." Or drop the number and keep the idea.

### 2h. September compiled mirror, 0.732 ms (notes/part7:8): confirmed with two caveats

`docs/recovered/docs/C4_DRAFT_CLOSE_TO_NATIVE_CONSOLIDATED_2026_09_07.md:9-10`: "Same
8,934,938-c4-op E1M1 render frame throughout; native anchor = optimized gcc linuxdoom E1M1 render
**0.464 ms / 2150 fps**"; `:25-26`: "1.130 native-instr/c4-op, ~1367 fps (0.732 ms), 1.573× native,
byte-exact (framebuffer SHA `5ee3dd86` == gcc)". So the frame is the 8.93M-instruction one and the
rate is 8,934,938 / 0.732 ms = 12.2 billion c4 instructions per second (*derived*).

* What was timed: the best of 200 runs of a **render-only span** started from a snapshot, with
  per-step output compiled out (lines 113-114, 213). The session's recorded re-run is 0.7416 ms,
  1.594× (`examples/c4_draft_consolidated_measured.json` at commit `5fabbdffb`, *recovered*).
* The native 0.464 ms was **quoted, not measured on that machine**:
  `docs/recovered/docs/C4_MIRROR_CLOSE_NATIVE_2026_09_07.md:116` ("Prompt's cited native ... 0.464
  ms / 2150 fps") and `:121-127` (that machine's own native render span: mean 0.10 ms, fullest
  frame 0.17-0.27 ms, "a different, fuller, paused frame and a different span boundary").
* Not re-measured here: the code survives in commit `5fabbdffb`, but the render snapshot it starts
  from lived in `/tmp` and is gone. The current mirror's 1,130-1,166M steps/s
  (`docs/DOOM_MIRROR_DRAFT.md:38`) is whole frames of about 21M steps with checkpoints on another
  image; the two are different artifacts.

Recommended wording: "The best byte-exact version drew one E1M1 render span (8.93 million c4
instructions, rendering only, no per-step output) in 0.732 ms at 1.13 native instructions per c4
instruction. Against a quoted 0.464 ms for the Doom source compiled with gcc that is 1.57×; the
native time was not measured on the same machine." Drop "1.57× native" as a headline if a
same-machine native figure is wanted.

## 3. Measurements on the recommended 0.5B build `7621d7b1`

Build: v5i + mul + cmp, `7621d7b1787d249b…` (`~/c4_runs/v5_mul/v5i_mulcmp.sparse.npz`, 892,162
non-zero of 494,032,768). Lean sparse load only (`fast_qwen05b.LeanVM`, CSR, CPU float32); the
dense model was never built.

### 3a. Memory and readout attention margins: the "gap of 16" does not describe this build

**Finding.** In the current build the memory read is decided by tens of thousands of nats, not 16,
and the attention weight off the selected slot is exactly 0 in float32, not about 10^-7. The
"about 16" in the draft is the retired host-driven build's design constant
(`c4_min/qwen_full_vm.py:1470`).

**Measured** (`analysis/blog_evidence/margins_05b.py`, new; result
`analysis/blog_evidence/results/margins_7621d7b1_corpus88.json`):

```
python analysis/blog_evidence/margins_05b.py --npz ~/c4_runs/v5_mul/v5i_mulcmp.sparse.npz \
    --set corpus88 --out analysis/blog_evidence/results/margins_7621d7b1_corpus88.json
```

Battery: the 88-program corpus (`corpus88`; opcodes ADD ADJ BZ DIV ENT EQ GT HALT IMM JMP JSR LE
LEA LEV LI LT MOD MUL NE NOP PSH SI SUB), v5 bounded-KV runner with eviction, plain one-token loop:
**88/88 programs exact, 130,218 emitted tokens**, 1,479 s on 2 CPU threads. At every generated row
the pre-softmax scores of the memory head (layer 22, query head 7) were read and the cached rows
classed by their key (zero sink / stored byte / other).

| memory head, layer 22 head 7 | rows | minimum margin (nats) | largest softmax weight off the winner |
|---|---|---|---|
| a stored byte wins (a read of a written byte) | 12,868 | **23,378.5** over the best other row (the sink); 46,034.5 over the best other stored byte | 0.0 exactly |
| the zero sink wins, on the frame's memory-read rows (offsets 20-23: a byte never written) | 4,584 | **22,623.0** over the best non-sink row | 0.0 exactly |
| the zero sink wins, other rows (the head is idle) | 112,678 | 4,816,957 | 0.0 exactly |

At most 269 stored-byte keys and 432 rows were in that head's cache at any query.
The two readout heads (layer 1 head 6 for the fetch, layer 9 head 0 for memory; they read the
row's own position off the 32 anchor tokens): over 130,130 generated rows each, the softmax weight
on rows outside the 33-token prompt header was exactly 0.0, with up to 399 such rows in the cache.

**Proof on the same file** (existing prover, run today, 5 s):

```
python analysis/rebuild_05b_v5/prove_memcam_v5.py --npz ~/c4_runs/v5_mul/v5i_mulcmp.sparse.npz
PROOF_RESULT: PROVEN v5 memcam: live hit wins by >= 13230 nats and the zero sink by >= 13168 nats (need 29.1) at every query position < 2^24, every key age, every cache of <= 2^40 rows satisfying the eviction invariant (E_comp <= 0.001, E_RAW <= 2e-06)
```

This is an analytic interval bound on the real weights with two stated inputs (the readout residual
bound E_comp from the readout proofs, and the assumption E_RAW carried over from v3,
`docs/REBUILD_05B_V5_UNBOUNDED.md` §4). The measured minima (22,623 and 23,378) sit above the
proven bounds (13,168 and 13,230), as they should.

Scope: this is a battery of 88 short programs (the longest over 15,000 tokens), not the 1,096
corpus and not a long run; margins of the other selecting heads (the fixed-offset selector bank,
the fetch CAM) were not measured here; they have their own proofs in
`REBUILD_05B_V5_UNBOUNDED.md`.

**Recommended wording** (body 759): "Selecting one memory slot cleanly needs sharp scores. In the
current build the right slot beats the sink, and the sink beats every wrong slot, by more than
13,000 in the logit (proven for every position and cache the protocol allows; the smallest gap
seen on an 88-program battery was 22,600), so in float32 the weight on everything else is exactly
zero." Drop "about 16" and "$e^{-16} \\approx 10^{-7}$", or keep them only as a description of the
earlier host-driven build. The reviewer's side remark stands: $e^{-16}$ is above float32's
half-ulp at 1, so a gap of 16 would not by itself make the selection exact.

### 3b. One-ulp basin of `7621d7b1`

**Finding.** Re-measured on the current build: the basin is the same as on the November build. About
ten one-ulp weight changes always pass; at 70-99 one seed in five loses programs; at about 890 four
seeds in five fail.

The existing tool (`c4_min/_agent_a5_canonical_basin.py`) could **not** be run on this build: it
builds the dense pre-v5 module and gates it with `validate_divmod_integrated.run_batch`, while a v5
build needs the anchor-header prompt and the eviction runner. `analysis/blog_evidence/basin_ulp_v5.py`
(new) repeats only that tool's one-ulp stage on the lean sparse execution: same perturbation rule
(each stored non-zero weight moved by exactly one float32 ulp, random direction, with probability
f; zeros and all other weights bit-identical), same 34 programs (`validate_divmod_integrated.cases()`),
a program passes only if its whole emitted stream equals the reference (signed-divide reference,
as the build's manifest says), `LeanVM` (CSR, CPU float32) + `BoundedVM` with eviction, plain
one-token loop, 5 seeds per fraction.

```
python analysis/blog_evidence/basin_ulp_v5.py --npz ~/c4_runs/v5_mul/v5i_mulcmp.sparse.npz \
    --out analysis/blog_evidence/results/basin_ulp_7621d7b1.json
```

Unperturbed: 34/34. 1283 s on 2 CPU threads.

| fraction f | weights moved (of 892,162) | programs exact (mean of 5 seeds) | min | seeds at 34/34 |
|---|---|---|---|---|
| 1e-05 | 4–10 | 34.0/34 | 34 | 5 of 5 |
| 0.0001 | 70–99 | 33.2/34 | 30 | 4 of 5 |
| 0.001 | 855–917 | 27.4/34 | 21 | 1 of 5 |
| 0.01 | 8,757–8,977 | 10.0/34 | 0 | 0 of 5 |

For comparison, the November build (`docs/A5_CANONICAL_05B_BASIN.md`, 881,546 non-zero, the tool's
CSR execution): 34.0 / 33.8 / 28.6 / 11.0 of 34 at the same four fractions, with 5, 4, 0 and 0 seeds
at 34/34.

Limits: five seeds per point, one execution order (CSR on CPU; the old doc shows dense and CUDA
executions of the same perturbed weights can score differently), only the 34-program divide gate,
only the one-ulp stage (no per-family or per-layer attribution, no σ grid, no COO-order test on
this build). The draft's "at about 890 every seed fails" is true of the November build; on this
build one seed of five passed at 858 moved weights.

**Recommended wording** (body 791): "On a 34-program divide gate, about ten weights moved by one
float32 ulp still pass in every seed; at about 90, one seed in five fails; at about 890 most
seeds fail (four of five on the current build, all five on the November one). The current build
was re-measured and its basin is the same ten-or-so weights." Keep the COO-order sentence as a
statement about the earlier version; it was not re-run.

## 4. Range-check figure

`docs/figures/range_check.svg` and `docs/figures/range_check.png`, generated by
`python docs/figures/range_check_figure.py` (matplotlib, float64 throughout).

![range check](figures/range_check.png)

Definitions, as in the draft: $H_\varepsilon(x) = \frac{\mathrm{silu}(S(x+\varepsilon)) -
\mathrm{silu}(S(x-\varepsilon))}{2S\varepsilon}$ (one SwiGLU step pair) and $R_{a,b}(x) =
H_\varepsilon(x-a) - H_\varepsilon(x-b)$ (four hidden units). The figure uses the integer range
3..6, so $a = 2.5$, $b = 6.5$, with $\varepsilon = 0.3$. Top panel: the two steps with their signs
and down weights. Bottom panel: their sum, with the ideal value at each integer.

Measured maximum of $|R_{a,b}(n) - [a < n < b]|$ over the integers $n \in [-1000, 1000]$, float64
(the script's output; the maximum is at $n = 3$, half a unit inside an edge):

| S | maximum error at integer inputs | one step, 0.5 inside the edge | one step, 0.5 outside |
|---|---|---|---|
| 10 | 3.93e-2 | +3.93e-2 | −3.93e-2 |
| 30 | 8.24e-4 | +8.24e-4 | −8.24e-4 |
| 100 | 6.87e-10 | +6.87e-10 | −6.87e-10 |

These confirm the draft's sentence at body 308 ("about 4% at S = 10, under 0.1% at S = 30 and about
10^-9 at S = 100"). The error of the bump equals the error of the nearer step: the other edge is
at least 3.5 away and contributes less than 1e-13 even at S = 10.

Recommended: replace "[Diagram owed by the author ...]" with the figure and the caption "A range
check for the integers 3 to 6: a step up at 2.5 minus a step up at 6.5 (ε = 0.3). At integer
inputs the error is 3.9% for S = 10, 0.08% for S = 30 and 7·10⁻¹⁰ for S = 100."
