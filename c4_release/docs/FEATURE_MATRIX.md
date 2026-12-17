# llmvm feature matrix: canonical models (rewritten 2026-12-17)

*\[draft — AI-written, pending review\]*

**What changed (2026-12-17) †.** Every cell marked † was rewritten on 2026-12-17 from the source it
names (a committed doc §, a queue verdict `~/c4_runs/proof_queue/done/<id>.json`, or a run log). Cells
without † are carried over from the 2026-11-25 / 2026-12-05 text and are still true as far as the sources
show. Queue and run-log states are a snapshot of **2026-12-17 ~18:10 local**. The matrix now has five
columns:

| column | what it is | checklist status |
|---|---|---|
| **0.5B** | `llmvm-qwen2.5-0.5b`: stock `Qwen2ForCausalLM`, Qwen2.5-0.5B config, `input_ids` only | the token-level model |
| **fp64 F** | `llmvm-fp64` as a **35-byte-token frame network** (`c4_min/minparam_frames`, float64) | **the token-level, checklist-compliant form** of llmvm-fp64 |
| **fp32 F** | `llmvm-fp32` as a frame network (float32 16-bit half-limbs) | **the token-level, checklist-compliant form** of llmvm-fp32 |
| **fp64 R** | the shipped **state-vector runtime package** (`hf_release/c4-vm-minflop*`) | **fast path**: one `step()` per instruction, CAM write-log memory, host loader and I/O boundary. Not checklist-compliant by design |
| **fp32 R** | `hf_release/c4-vm-minflop-fp32*` | fast path, as fp64 R |

Words used in cells: **met** / **partial (exact count)** / **not met** / **n.a. by design**; **PROVEN**
= a queue proof on the real built weights; **BATTERY** = a sampled test; *derived* = arithmetic on
measured numbers; **IN PROGRESS** names the owning branch. "Verified by the network" is used only for
the token-level computation (0.5B, F columns). The Doom realtime numbers come from a ported step
function that re-checks every step (flat memory; equal to the package by battery), never from the network.

Builds referenced below *(†)*:

| model | builds (sha256 prefix) | source |
|---|---|---|
| 0.5B | v2 `8306321d`; v3 `e7aad237`; v4 = v3+v4b `3528187f`; v4+signed `c92176ac`; v4+`mul` `a7339143`; v5c `b64acf40`; v5h `04b4999c`; v5i `b5c793ba`; v5i-tool `ea314623`; candidates v5c+mul `78075c1e`, v5i+mul `380633b4` (unmerged) | `REBUILD_05B_V5_UNBOUNDED.md` §12.1; `REBUILD_05B_V5_MUL.md` §1 on `rebuild/05b-v5-mul` |
| fp64 F | base `67c15c67`; I/O `74cb0371` (neural); unbounded `a0edd29c`; signed `dee00d9b`; **Doom variant** `cc937c27` (fetch24 + ext_io + tool + signed + unbounded); **MoE variant** `68fc2cb9` | `FRAMES_DOOM.md` §2; `FRAMES_E1M1_MOE.md` §4.1 (branch copy) |
| fp32 F | base `6844352e`; I/O `fe150408`; unbounded `514959f5`; signed `997d312c`; Doom variant `8b5d4fe1`; MoE variant `3adb06f6` | same |
| fp64 R | `c4-vm-minflop` v1 (uploaded); v2 (SP/BP wrap, swap pending owner); v3 (signed DIV/MOD, prepared) | `FIX_FP64_HORIZON.md`; `SIGNED_DIVMOD.md` |
| fp32 R | `release/llmvm-fp32` v1 (packaged, not uploaded); v2 (signed, prepared) | [^pkg32]; `SIGNED_DIVMOD.md` |

The frame-network Doom and MoE variants are opt-in and **not approved by the owner** (9-token program
entries, four new opcode tokens, mid-run input rows at reserved positions; `FRAMES_DOOM.md` intro).

## 1. Testing checklist × model *(†, all cells)*

One row per `TESTING_CHECKLIST.md` item. Evidence is in the cell; the last column is the gate that
closes the open cells.

| # | item | 0.5B | fp64 F | fp32 F | fp64 R | fp32 R | gate that closes it |
|---|---|---|---|---|---|---|---|
| 1 | All 1000+ tests pass | **met**: 1,096/1,096 every token (v1 package loop, 31 with compaction [^c05]; v5c and v5h 1,096/1,096 with no compaction [^v5]; v5c+mul, v5i+mul 1,096/1,096 [^x-v5mul]) | **met**: 1,096/1,096 every token on base, I/O, unbounded+eviction, signed, Doom variant (`fdoom-fp64-c1096-*of4`, 4×274) and MoE variant (`fmoe-fp64-c1096-*of4`) [^x-fc1096] | **met**: same builds, `fdoom-fp32-c1096-*of4`, `fmoe-fp32-c1096-*of4` [^x-fc1096] | **met**: 1,096/1,096, per-step 84,908/84,908 (v1); v2 `fp64h-corpus-perstep-s0..3`; v3 `sdm-pkg-fp64-corpus1096` [^c64] | **met**: 1,096/1,096, 84,908/84,908; v2 `sdm-pkg-fp32-corpus1096` [^c64] | — |
| 2 | 100% autoregressive, no external memory or logic, standard layers | **met**: stock config, `input_ids` only, literal generate loop; memory = attention over the model's own MEM rows. Host only selects/evicts cached rows (eviction; v1–v4 compaction past ~12K-token live reads; v5 code paging). **Exception:** v5 rebasing past 2^24 re-rotates keys on the host (opt-in, labelled, owner ruling pending; used by the v5 Doom run) [^x-v5doom] | **met**: code and memory reads are attention over the KV cache; proven-exact eviction; tool calls run by the host on arguments it reads from its copy of the memory the network's tokens wrote; Doom variant adds mid-run input rows at reserved positions (opt-in) [^x-fdoom] | **met**, as fp64 F | **n.a. by design**: state-vector `step()`, CAM cell whose latest-wins read is code (hard argmax) [^mem], host loader + I/O boundary | **n.a. by design**, as fp64 R | 0.5B: owner ruling on rebasing, or re-origin by token routing (`REBUILD_05B_V5_UNBOUNDED.md` §12.4, not built) |
| 3 | ONNX export runs and passes the tests | **not done**: no export of the canonical 0.5B; assigned to `feat/frames-selfhost-gpu` part 2 (PLAN §1), no committed result | **partial 896/1,096**: Doom variant `cc937c27`, onnxruntime 1.23.2 (graph optimisations off), dense graph, every emitted token == reference; programs ≤ 3,000 tokens; 200 longer skipped (dense O(N²) memory; the ≤ 8,000 try was KILLED_MEMORY) (`fonnx-fp64-c1096-*of4-r2`) [^x-onnx] | **partial 1,032/1,096**: `8b5d4fe1`, ≤ 8,000 tokens, 64 skipped (`fonnx-fp32-c1096-*of4`); 896/896 at ≤ 3,000 (`-r2`) [^x-onnx] | **n.a. by design** (not a transformer forward) | **n.a. by design** | F: the 200 / 64 long programs under onnxruntime (shard by length, or an ONNX decoder with a KV cache); 0.5B: export + 1,096 under onnxruntime. Owner: `proof/close-open-2026-12` (F), `feat/frames-selfhost-gpu` (0.5B) |
| 4 | I/O (read/write user messages) through the pure AR model | **met** on the I/O builds: v3+io asm 5/5 (lean and stock HF loop), C stdout 5/5, stdin 6/6, argv 2/2, 1,096 corpus with I/O on 1056/1056 + 8/8 beyond the window [^x-io05b]; v5i mid-run input without re-prefill: asm 5/5, stdin 6/6 incl. `interactive`, print 6/6, argv 1/1; 102,000-byte input, 99 requests, 3,608,501 tokens exact [^v5] | **met** on the I/O builds: neural asm+argv 6/6, print 6/6, stdin 6/6, corpus 1096/1096; `mpfio-*` heads, embed/unembed, step core (36 opcodes) PROVEN [^x-fio] | **met**, same gates and proofs [^x-fio] | **n.a. by design**: PRTF/READ run in the host I/O boundary | **n.a. by design** | 0.5B: GPU gates `io05b-gpu-gate-{neural,tool}` (still pending in the queue) |
| 5 | Tool-use I/O | **met**: v3 tool mode 4/4 C + 1/1 asm [^x-io05b]; v5i-tool `ea314623` 5/5 with relative deliveries (incl. `tool_cat_file`, 22 calls; `05b-v5c-tool-gate-r2` PASS) [^x-v5doom] | **met**: tool set 5/5 + `tool_cat_file` 1/1 [^x-fio]; Doom variant `fdoom-fp64-iosets-tool` 6/6 and Doom-ABI I/O program `fdoom-fp64-io-gate-r2` 1/1 [^x-fdoom]; MoE variant `fmoe-fp64-iosets-tool` **IN PROGRESS** (running; `feat/frames-e1m1-moe`) | **met**, as fp64 F (`fdoom-fp32-iosets-tool` 6/6, `-io-gate-r2` 1/1); MoE `fmoe-fp32-iosets-tool` running | **n.a. by design** (Doom driver serves I/O host-side) | **n.a. by design** | `fmoe-*-iosets-tool` verdicts |
| 6 | KV eviction correct over long runs | **met**: dropped entries weigh exactly 0, PROVEN (v2) [^kv]; v5: cache constant ~1,302 rows from 18K to 1.0M tokens, 10M-token runs 2/2 exact [^v5]; v5i-tool Doom boot run 4: 4,972,453 tokens exact so far (running) [^x-v5doom] | **met**: U1–U5 PROVEN, 10,749,621-token runs exact, 1,096 with eviction [^fub]; Doom title run 416,694,677 of 3,568,231,241 tokens exact so far (running); E1M1 2,003,735,965 tokens exact on GPU [^x-fdoomrun] [^x-e1m1] | **met**: as fp64 F; Doom title run 457,222,619 tokens exact so far (running) [^x-fdoomrun] | **n.a. by design** (no KV cache; write log) | **n.a. by design** | Doom title HALT on both frame networks |
| 7 | ONNX runtime written in C4 C passes the 1000+ tests | **not met**: not built for any canonical model. **IN PROGRESS** `feat/checklist-onnx-bundler-quine` (no committed result) | not met; same branch | not met; same branch | n.a. by design | n.a. by design | tokens from the C4-C runtime == onnxruntime == reference on the corpus |
| 8 | Bundler (model + bytecode + runtime in one file), plus a C4-C bundler; 1000+ tests | **not met** for canonical models (the July bundle `CHK4_BUNDLE_SMALL_2026_07_16.md` is on a retired 8-bit substrate). **IN PROGRESS** `feat/checklist-onnx-bundler-quine` | not met; same branch | not met; same branch | n.a. by design | n.a. by design | bundled programs == reference output on the corpus, Python and C4-C bundlers |
| 9 | Quine in C4 C, run via the model, with runtime + weights + bytecode | **not met** for canonical models (July quine `CHK5_QUINE_SMALL_2026_07_16.md`: retired substrate). **IN PROGRESS** same branch | not met; same branch | not met; same branch | n.a. by design | n.a. by design | bundled quine's output == its source |
| 10 | Vanilla transformer (MoE, SwiGLU, vanilla attention), ONNX, 1000+ tests | **partial**: stock Qwen2 (RoPE attention, SwiGLU MLP); **no MoE layer** (the 0.5B config is dense); ONNX not run (item 3) | **partial**: MoE variant `68fc2cb9`, top-1 router = opcode family, every skipped cell dead, PROVEN (`fmoe-fp64-check`, `-r2`), 1,096/1,096; attention is softmax1 + ALiBi; FFN cells include ReLU, round `(z+C)−C` and the log-sink reciprocal besides SwiGLU gates; ONNX exported for the all-cells form only (routing not in ONNX) [^x-moe] [^x-onnx] | **partial**: MoE `3adb06f6` PROVEN (`fmoe-fp32-check-r2`; first try REFUTED by an interval-overflow in the checker, not the weights), 1,096/1,096 [^x-moe] | **not met by design** (vanilla Qwen2 carrier 86/88, a reduced carrier, not the package [^van]) | **not met by design** (carrier 86/88 [^van]) | F: ONNX with the data-dependent top-1 routing, corpus under onnxruntime; 0.5B: owner decision whether a dense stock config satisfies "MoE" |

## 2. GOALS.md rules × model *(†, all cells)*

Rules from `GOALS.md` "The rules" and `CANONICAL_MODELS.md`.

| rule | 0.5B | fp64 F | fp32 F | fp64 R | fp32 R | gate that closes it |
|---|---|---|---|---|---|---|
| 32-bit everything | **met** (32-bit registers, addresses, words) | **met** (4-byte fields; one float64 per value) | **met** (16-bit half-limbs) | **met** | **met** | — |
| Causal + token input | **met**; rebasing past 2^24 is the labelled exception (row 2 above) | **met** | **met** | **n.a. by design** (state vector; host loader) | **n.a. by design** | as checklist row 2 |
| 35-byte-token step frame | **met** | **met** (same codec and ids as the 0.5B; the Doom variant adds 9-token program entries and 4 opcode tokens, opt-in) [^x-fdoom] | **met** | **not met by design** (one `step()` per instruction; the frame form is fp64 F) | **not met by design** (frame form is fp32 F) | owner approval of the Doom-variant codec |
| Full c4 ISA in-model | **met on opt-in builds**: I/O in v3+io / v5i; signed DIV/MOD in v4+signed / v5h / v5i. `sdm-05b-l2-*of32` (signed setup, EXH): 18/32 PROVEN, **6 REFUTED** (12-06 11:51, AssertionError, recorded during the crash window, not re-run), 8 records corrupted [^x-sdm05b] | **met**: base 30 opcodes Z3 PROVEN; I/O 36 PROVEN; Doom variant 40 opcodes PROVEN (`fdoom-fp64-stepcore-z3`) [^x-fdoom] | **partial**: base 30/30 PROVEN (r3 + r5-divmod); I/O 36 PROVEN; **signed DIV/MOD step core INCONCLUSIVE** (`sdm-frames-fp32-stepcore-divmod`, `fdoom-fp32-stepcore-z3-divmod`: Z3 `unknown` at assembly); signed build's other 28 opcodes PROVEN (`sdm-frames-fp32-stepcore-nodiv`); Doom variant `-nodiv` pending | **met**: composed step PROVEN, v2 no step bound [^p64]; signed v3 cells PROVEN [^sdiv] | **met**: composed step PROVEN for every step count [^p32]; signed v2 PROVEN [^sdiv] | 0.5B: re-run the 6 refuted + 8 corrupted `sdm-05b-l2` shards; fp32 F: signed DIV/MOD step core PROVEN (owner `proof/close-open-2026-12`) |
| Self-host | **partial**: L1 only (v3+io original compiler; v5h; v5i with mid-run input); L2 does not fit v3 (36,951 input rows > N_MAX 1,024) [^sh05l] [^v5] | **partial**: L1 3/3; L2 **IN PROGRESS** (CPU run: 140,000,000 tokens / 4,000,000 steps exact of ~1.05·10^9); L3–L4 blocked (no linker without the host compiler) [^x-shf] | **partial**: L1 3/3; L2 **IN PROGRESS** on the unbounded build (10,000,480 tokens exact; the bounded build stops at 2^24 by design) [^x-shf] | **met** L1–L4 [^shl1] [^shl2] [^shl3] | **met** L1–L4 (L3b and L4 PROVEN 2026-12-17) [^x-shl32] | F: L2 listing == host (owner: `feat/frames-selfhost-gpu` + detached CPU runs) |
| Self-emulate | **partial**: L5a to a 22-step target; depth 2 6/6; depth 3 blocked (live set); host-embed (D) yes [^x-emu05] | **partial**: depth 2 and depth 3 (46,798,151 tokens) [^x-ffemu]; own-forward (L5a) not built on frames | **partial**: depth 2; depth 3 beyond 2^24 on the bounded build, not re-run on the unbounded build [^x-ffemu] | **met**: own-forward 7/7, depth 2, depth 3 [^of] [^d23]; L5b not built | **met**: as fp64 R [^of] [^d23] | L5b (literal float forward) **IN PROGRESS** `feat/selfsim-l5b` (no committed result) |
| Fit a named standard LLM host | **met**: is the Qwen2.5-0.5B config; host-embed into Qwen2.5-1.5B runs [^x-emu05] | **not measured** for the frame builds (census: `MINPARAM_35BYTE_FRAMES.md` §2, `FRAMES_DOOM.md` §2) | **not measured** | **partial**: static census fits ProtGPT3-MSA; the runnable carrier does not fit [^fit] | **partial**: static fit APT3-275M; carrier as fp64 [^fit] | F: host-fit census on the frame builds |
| Vanilla implementation (stock code) | **met** | **partial**: standard ONNX ops (op list [^x-onnx]); no stock-Qwen2 implementation (softmax1 + ALiBi) | **partial**, as fp64 F | **partial**: Qwen2 carrier 86/88 [^van] | **partial**: 86/88 [^van] | F: a stock-code implementation, or owner acceptance of the ONNX graph |
| Measure, don't project | **met** in this matrix: *derived* figures labelled | same | same | same | same | — |

## 3. Main table

| | **0.5B** | **fp64 F** | **fp32 F** | **fp64 R** | **fp32 R** |
|---|---|---|---|---|---|
| Family | LLM-shaped (stock Qwen2) | min-param, frame network † | min-param, frame network † | min-param, state vector | min-param, state vector |
| Shape | stock Qwen2.5-0.5B: hidden 896, 24 L, 14q/2kv heads, FFN 4,864, vocab 151,936 | base: 18 layers, 45 heads, 532 FFN units, 480 lanes; Doom variant: 22 layers (44 sublayers), 56 heads † [^x-census] | base: 104 layers, 45 heads, 1,071 FFN units; Doom variant: 111 layers (222 sublayers), 56 heads † [^x-census] | 21 distinct / 217 stored / 444 unrolled values [^census] | 26 / 332 / 2,418 (39-op I/O head: 412 / 2,498) [^census] |
| Parameters, non-zero | **915,996** (v2 `8306321d`); v5c 863,971; v5i 891,634 † [^v2] [^x-v5mul] | base 1,999 stored / 3,521 unrolled; Doom variant 3,192 / 6,303 † [^x-census] | base 1,898 / 7,531; Doom variant 3,048 / 10,782 † [^x-census] | 217 stored; vanilla d64 6 L carrier 182,784 dense [^census] | 332 stored; d64 32 L carrier 956,992 dense [^census] |
| Number format | float32 | float64 | float32 half-limbs | float64 | float32 half-limbs |
| Package | v2 built locally, **not uploaded**; v4 local `release/llmvm-qwen05b`; v5 family opt-in; owner picks the version † [^pkg05] | not packaged: opt-in builds in `c4_min/minparam_frames`; package proposal pending owner † [^x-fpkg] | same † | `c4-vm-minflop` v1 uploaded; v2 (SP/BP wrap) built, swap pending; v3 (signed) prepared [^fp64v2] [^sdiv] | packaged, not uploaded; v2 (signed) prepared [^pkg32] [^sdiv] |
| Step format | 35 byte tokens per step, one stock forward per token | **35 byte tokens per step, one forward per token** (0.5B codec) † | same † | one state-vector `step()` per instruction | same |
| Program input | prompt tokens; then only the model's own tokens (plus input rows on I/O builds) | prompt tokens (0.5B format); Doom variant: 9-token entries, reserved input rows † | same † | host loader, or the compiler as system prompt | host loader |
| Vanilla `transformers` | yes: real config, `input_ids` only, literal generate loop [^v2] | no stock-code version; ONNX graph of standard ops † [^x-onnx] | same † | carrier 86/88 [^van] | carrier 86/88 [^van] |
| MoE † | n.a.: dense stock config | **MoE variant `68fc2cb9` PROVEN**; routing removes 42.3% of FFN units per step row on E1M1's opcode mix (14% of weights incl. router) [^x-moe] | **MoE variant `3adb06f6` PROVEN** [^x-moe] | n.a. | n.a. |
| ONNX † | not run | 896/1,096 (≤ 3,000 tokens) [^x-onnx] | 1,032/1,096 (≤ 8,000 tokens) [^x-onnx] | n.a. | n.a. |
| Whole ISA † | yes on opt-in builds (I/O: v3+io, v5i; signed: v4+signed, v5h/v5i) [^x-io05b] [^v5] [^sdiv] | yes: 30 base opcodes, +LC/SC/PRTF/READ/OPEN/CLOS (I/O builds), +LSEEK/FSTAT/GETCHAR/PUTCHAR (Doom variant); all PROVEN [^x-fio] [^x-fdoom] | yes; signed DIV/MOD step core INCONCLUSIVE (§2) [^x-fdoom] | yes. DIV/MOD signed (C) in v3 [^sdiv] | yes. DIV/MOD signed in v2 [^sdiv] |
| DIV/MOD | radix-16 inside the frame. v2: 464/464 former failures, 5,200/5,200 fresh, edge 20,402/20,402 [^v2] [^div05]. Signed opt-in (`c92176ac`): `sdm-05b-gpu-464`, `-battery5200` PASS †; setup proof 18/32 shards (§2) [^x-sdm05b]. `mul` order fix PROVEN on v4 and on v5c/v5i [^og] [^x-v5mul] | fp64 log-sink reciprocal + ±1 corrector; `recip-bound` PROVEN † [^x-fdoom] | 32-round restoring long division PROVEN (unsigned) † | log-sink divide; DIV64 PROVEN for all v, d [^p64] | long division; U-DIV32 PROVEN [^p32] |
| Corpus, full 1,096 † | 1,096/1,096 every token (v1; v5c; v5h; v5c+mul; v5i+mul) [^c05] [^v5] [^x-v5mul] | 1,096/1,096 on every build incl. Doom and MoE variants [^x-fc1096] | same [^x-fc1096] | 1,096/1,096, per-step 84,908/84,908 [^c64] | same [^c64] |
| Context and positions † | v1–v4: 32,768-token window, live reads older than ~12K tokens fail (compaction beyond) [^age]. **v5 family**: no position counter; positions proven to 12.9M (v5c) / 2^24 (v5h, v5i); jump runs exact to 14M (v5c) and 16.7M (v5i+mul 182/184; misses at 2^24+2) [^v5] [^x-v5mul] | unbounded build: positions as row mod 2^22; exact at start rows 2^31, 2^40; memory age horizon 1.7·10^10 rows (bounded build) [^fub] | unbounded build exact from row 12.78M to 23.5M; bounded build exact below 2^24 [^fub] | unbounded write log | same |
| KV cache † | see checklist row 6; v5 cache ~1,302 rows constant to 1M tokens [^kv] [^v5] | bounded by prompt + live words; Doom title live KV ~977K rows (864,032 fetch + ~113K memory) [^fub] [^x-fdoomrun] | same; ~987K rows [^x-fdoomrun] | n.a. | n.a. |
| I/O and tool use † | checklist rows 4–5 | checklist rows 4–5 | checklist rows 4–5 | host I/O boundary | same |
| Self-host L1 † | original compiler through neural I/O: v3+io one-liner 929,741 tokens exact; v5h one-liner and if/else exact; v5i one-liner with mid-run input 935,796 tokens [^sh05l] [^v5] | **3/3**, listing == compiler32 [^shl1] | **3/3** [^shl1] | **3/3** [^shl1] | **3/3** [^shl1] |
| Self-host L2 † | does not fit (v3: 36,951 input rows > N_MAX 1,024) [^sh05l] | **IN PROGRESS**: 140M tokens exact (re-run after the Nov reboot) [^x-shf] | **IN PROGRESS** on the unbounded build: 10.0M tokens exact [^x-shf] | **yes**: 22,455,206 steps, output == host == seed [^shl2] | **yes** [^shl2] |
| Self-host L3 / L4 † | blocked by L2 | blocked: no linker without the host compiler [^shl3] | blocked [^shl3] | **yes** (C2 == C1; L4 3/3) [^shl3] | **yes**: L3b C2 == C1 (22,455,206 steps), L4 3/3, 2026-12-17 [^x-shl32] |
| Self-simulation L5a / L5b † | L5a PASS to a 22-step target (`cnt5`, 9,872,451 tokens); L5b does not fit [^sh05l] | L5a not built; L5b not built [^x-shf] | not built | L5a yes (depth 1); L5b **IN PROGRESS** `feat/selfsim-l5b` [^shl5] | same [^shl5] |
| Emulation A: own-forward † | mechanism form PASS (L5a row); v3+v4b A own-step 1,571,571 tokens [^spec05b] | not built | not built | **7/7 gates**; emulator ≡ machine PROVEN [^of] | **7/7 gates** [^of] |
| Emulation B: depth 2 † | 6/6 (v2, 942,766 tokens) [^x-emu05] | **yes**: sum exit 15 + ALU 5/5 [^x-ffemu] | **yes** [^x-ffemu] | **yes**: 14,716 steps [^d23] | **yes** [^d23] |
| Emulation C: depth 3 † | blocked, measured: 1,230 frames exact, then `code_set_too_large` [^x-emu05] | **yes**: 1,337,090 steps, 46,798,151 tokens, exit 15 [^x-ffemu] | not run (bounded build passes 2^24) [^x-ffemu] | **yes**: exit 15, 1,437,850 steps [^d23] | **yes** under spec [^d23] |
| Emulation D: host-embed † | **yes**: v2 VM inside Qwen2.5-1.5B (52 layers); VM 1,054/1,054 + 88/88; host perplexity 10.3591 vs 10.3591 [^x-emu05] | not done | not done | no runnable carrier fits the named hosts [^embed] | same |
| SGD-stable † | v4 not stable on DIV/MOD (~10 one-ulp weights on divmod34); bounded_decode keeps σ=1e-5 off the divide [^tfu] | not attempted | not attempted | research construction 1,096/1,096, recovers from σ=1e-3 (wd=0) [^sgd] | battery only: basin 5e-4 private / 1e-4 shared; attractor through σ=1e-3 at lr ≤ 1e-4 [^x-sgd32] |
| Trained from random † | not reached: 11,611/24,352 units exact, composed 0/62 [^tfu] | not attempted | not attempted | yes, with the routing sparsity given [^tfu] | yes (2 seeds), 1,096/1,096, 18/18 unit lemmas PROVEN [^tfu] |
| Doom title (boot→HALT) † | v5i-tool boot **IN PROGRESS** (`rebuild/05b-v5c-input` run 4: 4,972,453 tokens exact; rebasing opt-in); the first WAD read is at ~25.5M positions [^x-v5doom] | **IN PROGRESS**: 416,694,677 / 3,568,231,241 tokens exact, every token vs reference [^x-fdoomrun] | **IN PROGRESS**: 457,222,619 tokens exact [^x-fdoomrun] | **yes**: 97,552,051 steps in one process under the fixed verifier; v2 and v3 re-runs PASS; serial plain run 205,302 s (resumed 3× after crashes) [^doom64] | **yes**: 97,552,051 steps, one process, fixed verifier, 1,393 s [^x-doom32] |
| Doom E1M1 gameplay † | not run | **frames 1–3 == committed, 2,003,735,965 tokens exact on GPU**, 0.00156 verified fps; seeded once from the frame-0 checkpoint (21.46M tokens), boot not re-verified in that run [^x-e1m1]; CPU lanes exact (30K–60K steps) [^x-e1m1] | not run (GPU gate on 70K title tokens bit-identical) [^x-e1m1] | **12/12** under the fixed verifier (`svfix-rerun-e1m1-12frames`); v3 signed 12/12 (`sdm-doom-pkg-e1m1`) [^doom64] | **12/12**, 434,585,600 steps, fixed verifier [^x-doom32] |
| Doom realtime (fast path) † | n.a. | n.a. (network rate is the row above) | n.a. | **ported step function re-checks every step (flat memory; equal to the package by battery)**: 41.02 fps contended (39.32–45.45), 57.21 quiet window; 2 GPUs + 24 CPU, rule C1′ (opt-in); latency p95 79–84 ms on 1,100-frame determinism runs; 10-min soak on the patched image ran 6,752 frames with no rejection at 10.2 fps under memory pressure [^x-mirror] | port's fp32 kernel: 5.44 fps base ISA, 1 GPU [^x-rt2] |
| Browser demo | not built [^web] | not built | not built | `/doom/canonical/`: a JS port of the fp64 step verifies Doom; E1M1 12/12 and title HALT [^web] | not built |
| Proofs † | v2: 145 PROVEN / 0 REFUTED; divide not order-invariant (REFUTED) [^p05]; v5h readouts 8/8, selector bank 16/16, memcam, L0 g0 veto PROVEN [^v5]; v5-mul: `chained` order gap certified with bounded-KV visibility [^x-v5mul] | heads, embed/unembed, step core, recip bound PROVEN on base, I/O, unbounded, Doom builds; U1–U5 PROVEN; MoE PROVEN; batch evaluator on unbounded builds 149/149 [^x-fproofs] | same, except the signed DIV/MOD step core (INCONCLUSIVE) [^x-fproofs] | composed step PROVEN, no step bound on v2 [^p64] | composed step PROVEN for every number of steps [^p32] |
| Fits inside | is the exact Qwen2.5-0.5B config | not measured † | not measured † | static census fit ProtGPT3-MSA (21M); runnable carrier does not fit [^fit] | static fit APT3-275M [^fit] |
| Throughput, plain loop | GPU B=1: package 18.6–22.8 tok/s, lean 30.8–31.6 tok/s; CPU lean 38–41 tok/s [^tp05] | 358 tok/s = 10.2 steps/s (CPU, 1 thread, fast evaluator) † [^x-fspeed] | 245 tok/s = 7.0 steps/s † [^x-fspeed] | 793–810 steps/s (CPU, 1 thread, idle host) [^bench] | 43.1–44.5 steps/s [^bench] |
| Throughput, fast paths (same weights) | lean CUDA graph 283–318 tok/s; spec 515–1,096 tok/s B=1; 3,893–7,939 tok/s at 64 lanes [^tp05] | chunked verify 29–41× plain (≈10–18K tok/s, CPU 1 thread); GPU teacher-forced verify 2.62–2.85M tok/s on one A5000, 3.13–3.21M on two † [^x-fspeed] | chunked verify as fp64 F; GPU 1.67M tok/s (2.1M-token chunks, no fused kernels) † [^x-fspeed] | sound pipelined spec, GPU: median 381K–511K accepted steps/s [^spec] | 315K–406K accepted steps/s [^spec] |
| Self-host speed | v3+v4b spec GPU: one-liner 758 s, if/else 6,928 s [^spec05b]; v5i CPU 592 tok/s (one-liner, 2 blocks) † [^x-v5doom] | chunked verify: one-liner / if-else / loop 66 / 257 / 294 s; L2 run ~7.2K tok/s † [^x-fspeed] [^x-shf] | 60 / 223 / 269 s; L2 run ~8.8K tok/s † [^x-fspeed] [^x-shf] | L2 under the windowed sound verifier: 22,455,206 steps in 15,989 s [^shl2] | L2: 24,783 s; L3b 14,865 s † [^shl2] [^x-shl32] |
| Doom speed † | v5i-tool boot ~330 tok/s CPU [^x-v5doom] | title: 21.9K tok/s CPU 1 thread (626 steps/s); E1M1: 0.00156 verified fps on a shared GPU [^x-e1m1] | title: run log rate [^x-fdoomrun] | boot→HALT 1,150 s (4 workers), 1,885 s fixed verifier [^doom64]; realtime row above | boot→HALT 1,393 s (8 workers); E1M1 91.3K steps/s [^x-doom32] |
| Step anatomy | 35 tokens per step. Stock KV cache 24 KiB per token (*derived*). Lean runner caches only non-zero K/V [^kv] | 35 tokens per step; the frame-end row computes the step, the other 34 decode their position and emit one byte or marker † [^x-census] | same † | no token stream | same |

## 4. Acceleration (all opt-in; no package default changed unless stated)

| technique | 0.5B | fp64 F / fp32 F | fp64 R / fp32 R |
|---|---|---|---|
| Incremental decode | KV loop; lean runner: preallocated cache of non-zero K/V [^fast] | KV cache; fast evaluator keeps only rows that can carry weight † [^x-fspeed] | n/a |
| KV eviction | **exact** (PROVEN); ~10× smaller cache at 31K positions; composes with speculation [^kv] [^spec05b] | proven-exact eviction (U4/U5); cache bounded independent of run length; `EvictBatchRunner` == `core.Runner` bit-identical (`fdoom-*-batchu-c88-*`, 4/4 each) † [^fub] [^x-fdoom] | n/a |
| Memory reads | attention over emitted MEM rows | exact-match attention over emitted MEM rows (latest wins by underflow margins, PROVEN) † | CAM cell; latest-wins from the cell's code [^mem] |
| Sparse kernels | lean runner skips exact zeros (PROVEN on v2) [^fast] | GPU evaluator: non-zeros only, fused sparse-linear kernel; every shortcut proof-backed or gated (`DOOM_REAL_VERIFY.md` §3.2) † | n/a |
| Lane batching | 1,053/1,053 at 16 lanes × 8 processes [^fast] | one long causal chunk (no seeding); token-seeded lanes exact on CPU † [^x-e1m1] | tier-2 lanes PROVEN; `step()` lock-step negative [^spec] |
| Draft → verify | greedy chunked verify on every 0.5B workload; `--rowblock` no longer needed [^tp05] | chunked sound verify: output == plain greedy for any draft (30/30 gates) † [^x-fspeed] | sound C0–C7 rule; pipelined verifier PROVEN (Lean); C1′ (opt-in) control PROVEN (`mirror-c1prime-control-z3`) † [^spec] [^x-mirror] |
| CUDA graphs | 170 tok/s at B=1 vs 25.0 plain [^fast] | not used | in the spec rows |
| Long runs | compaction by frame selection (v1–v4); v5 needs none [^fast] [^v5] | 10.7M-token runs; Doom title runs in flight † [^fub] | Doom in one process |
| fp16 / bf16 | **unsound** (0/11, 4/11) [^fast] | n/a | n/a |
| Mixed precision † | n/a | fp32 build cells proven exact at 24 bits; fp64 reciprocal layers stay fp64 | port only: mixed kernel (fp32 limbs + fp64 islands) step PROVEN (`rt2-mixed-step-z3-s*of4`, `rt2-mixed-units`) — not llmvm-fp64 [^x-rt2] |
| Macro instructions † | n/a | n/a | port only: `llmvm-fp64-mx`, 19.09M → 7.39M steps per E1M1 frame; step PROVEN (`rt2-mx-step-z3`, 316/316) [^x-rt2] |
| Model-change folds | none | none | none |

d3200 was removed from the canonical set on 2026-11-23 (`D3200_GLOGIC_FPS_2026_11_21.md`). Legacy
builds, not canonical: the #923 token pipeline, the 8-bit builds (and the July ONNX/bundle/quine
checklist work on them, `CHK2`/`CHK4`/`CHK5`), the retired Qwen2 Doom model, the nibble VM, and the 1096
compiler-DSL model.

## How the min-param runtimes execute *\[draft — AI-written, pending review\]*

The min-param machines are *defined* by designed weight cells: attention + softmax1, SiLU/SwiGLU
MLPs, and a CAM memory cell. The runtimes (R columns) evaluate the same functions with exact
arithmetic shortcuts checked equal to the cells; memory semantics come from the CAM cell's selection
code [^mem]. The frame networks (F columns) evaluate every unit as its designed cell, read code and
memory by attention over the KV cache, and do not call the runtimes (`MINPARAM_35BYTE_FRAMES.md` §1,
§3) †.

## How they relate

- **Families.** *Min-param* (min-flop in older docs) is the hand-built c4 VM, with every weight
  designed. fp64 holds each 32-bit value in one float64; fp32 splits it into half-limbs. *LLM-shaped*
  builds express the machine in stock Qwen2 blocks; the canonical one uses the exact 0.5B config.
- **Shared harnesses.** The frame networks use the 0.5B's codec, reference streams and I/O protocol
  (every F gate compares against the 0.5B reference stream) †. The R speculation verifiers (C0–C7), the
  Doom driver and the corpus are shared between fp64 R and fp32 R.
- **The token pipeline** (#923) fits inside the stock 0.5B dimensions, but its divide takes 1/b
  from the host. It is not the canonical 0.5B.

## Historical checkpoints (superseded; provenance only)

The 0.5B's pre-END-park checkpoints are in `AUTONOMOUS_QWEN05B_RESUME.md`,
`AUTONOMOUS_MEMORY_HISTORY.md`, `AUTONOMOUS_COMBINED_VM.md` and `AUTONOMOUS_DIVIDE_05B.md`. The
reduced-vocabulary vanilla carrier is in `VANILLA_MINPARAM_QWEN2.md`. Earlier cell texts (11-21 to
12-05, three columns) are in this file's git history.

## Footnotes added 2026-12-17 † *\[draft — AI-written, pending review\]*

[^x-fc1096]: Base: `mpframes-{fp64,fp32}-c1096-*` (`MINPARAM_35BYTE_FRAMES.md` §4, 2,819,436 tokens).
    I/O: `MINPARAM_35BYTE_FRAMES.md` §10. Unbounded + eviction: [^fub]. Signed: `sdm-frames-{fp64,fp32}-c1096-*of8`
    (8 × 137). Doom variant: `fdoom-{fp64,fp32}-c1096-{0..3}of4` (4 × 274, drafts honest + flip97,
    signed reference). MoE: `fmoe-{fp64,fp32}-c1096-{0..3}of4` (4 × 274). All PROVEN (TEST) 2026-12-17.
[^x-onnx]: `FRAMES_E1M1_MOE.md` §5 (branch `feat/frames-e1m1-moe`, live copy; not yet on minflop-canonical).
    Graph: opset 17, inputs `tokens`, `positions`; ops Add, ArgMax, Cast, Concat, Div, Exp, Gather,
    GreaterOrEqual, MatMul, Max, Min, Mod, Mul, Neg, ReduceMax, ReduceSum, Relu, Sigmoid, Sub,
    Transpose, Unsqueeze, Where; 1,531 nodes, 19.6 MB (fp64 Doom). Dense semantics, no KV cache or
    eviction in the graph. Queue: `fonnx-fp64-c1096-{0..3}of4-r2` 228+227+219+222 = 896 programs
    (200 skipped > 3,000 tokens); `fonnx-fp64-c1096-{0,1}of4` (≤ 8,000) KILLED_MEMORY;
    `fonnx-fp32-c1096-{0..3}of4` 260+259+254+259 = 1,032 (64 skipped > 8,000);
    `fonnx-fp32-*-r2` 896. Teacher-forced argmax at every position == the next reference token.
[^x-moe]: `FRAMES_E1M1_MOE.md` §4 (branch copy). `fmoe-fp64-check` / `-r2` PROVEN (720 router cases,
    14,163 dead (op, cell) pairs, lane bound 4.6e41); `fmoe-fp32-check` REFUTED (interval overflow at
    sublayer 49: the checker could not see the divider's 0/1 compare flag), `fmoe-fp32-check-r2`
    PROVEN (integrality-aware abstract interpretation; 4,725 router cases, 37,264 dead pairs, lane
    bound 2.4e25). Gates: battery 1,334/1,334 both (`fmoe-*-battery`); corpus 1,096 both; corpus88 from
    row 2^31+5 88/88 both; `fmoe-fp64-batchu-c88-*` 4/4. Work removed: §4.3 (`moe_work.py`).
[^x-fio]: `MINPARAM_35BYTE_FRAMES.md` §10: gates on the I/O builds (neural asm + argv 6/6, print 6/6,
    stdin 6/6 incl. 3 re-prefills, tool 5/5, `tool_cat_file` 1/1, corpus 88/88 and 1096/1096; stdout ==
    reference == gcc) and proofs `mpfio-*-heads`, `-embed-unembed-exh`, `-stepcore-z3-r2/r3` (36 opcodes),
    `mpfio-fp64-*-recip-bound`, all PROVEN.
[^x-fdoom]: `FRAMES_DOOM.md` §1–6 (its result placeholders are unfilled; verdicts read from the queue):
    `fdoom-{fp64,fp32}-heads`, `-unbounded-check`, `-embed-unembed-exh`, `-battery` (1,334/1,334),
    `-c88-row{16773216,2147483653,1099511627783}` (88/88 each), `-batchu-c88-*of4`, `-io-gate-r2`,
    `-iosets-tool` (6/6, 293,551 tokens), `fdoom-fp64-recip-bound`, `fdoom-fp64-stepcore-z3` (40
    opcodes): PROVEN. `fdoom-fp32-stepcore-z3-divmod`: INCONCLUSIVE; `-nodiv`: pending. First
    `-io-gate` attempts KILLED_MEMORY.
[^x-fdoomrun]: `FRAMES_DOOM.md` §3, §7; run logs `~/c4_runs/frames_doom/{fp64,fp32}/log.jsonl` at
    2026-12-17 18:09: fp64 accepted 416,694,677, fp32 457,222,619, `bad: null`, 18 requests, live
    cache 977,309 / 987,112 rows. Reference: 101,949,464 steps = 3,568,231,241 tokens, stdout
    `f2a03561…`. CPU rate 21.9K tok/s (626 steps/s) on fp64: `DOOM_REAL_VERIFY.md` §2.
[^x-e1m1]: `DOOM_REAL_VERIFY.md` §0.1 (`e1m1_gpu.py`, fp64 Doom build `cc937c27`, cuda:1 shared): frames
    1–3 == committed, 2,003,735,965 tokens (57,249,599 steps) exact, 1,925 s, 0.00156 verified fps;
    the context was seeded once from the frame-0 checkpoint (21,464,730 tokens), §4. fp32 GPU gate:
    §3.1 (35K × 2 tokens, every residual lane bit-identical). CPU lanes: `FRAMES_E1M1_MOE.md` §1.5
    (from start 30,016 steps; from frame 0 30,016; from step 150M 60,006, 2 tool requests). Reference:
    26/26 frames == committed, ~672M tokens per frame (§1.3).
[^x-census]: `MINPARAM_35BYTE_FRAMES.md` §2 (base), §9 (step anatomy); `FRAMES_DOOM.md` §2 (Doom
    variant stored / unrolled); `FRAMES_E1M1_MOE.md` §4.1 (sublayer depth 44 / 222).
[^x-fpkg]: `MINPARAM_35BYTE_FRAMES.md` §9 and `FRAMES_UNBOUNDED_EVICTION.md` §8 (package proposals; owner decides).
[^x-fproofs]: `MINPARAM_35BYTE_FRAMES.md` §5 (`mpframes-*`: fp64 step core r3; fp32 r3 28/30 + r5-divmod
    2/2), §10 (`mpfio-*`); [^fub] (`fub-*`; fp32 embed-unembed r1 REFUTED by the check's position range,
    r2 PROVEN); [^x-fdoom]; [^x-moe]; `SELFHOST_LEVELS.md` §2 note (`batch_unbounded_check`, 149/149).
    Signed: `sdm-frames-fp64-stepcore` PROVEN; `sdm-frames-fp32-stepcore-divmod` INCONCLUSIVE
    (2026-12-17), `-nodiv` PROVEN (28 opcodes).
[^x-shf]: `SELFHOST_LEVELS.md` §2 (`[^l1f]`, `[^l2f64]`, `[^l2f32]`, `[^l3f]`). Re-runs 2026-12-17:
    `~/c4_runs/selfhost_rerun/frames_fp64_l2/main.log` (tokens 140,000,000, steps 4,000,000,
    `bad: null`, 20,194 s, ~7.2K tok/s) and `frames_fp32_l2_unb/main.log` (10,000,480 tokens, 285,728 steps,
    `bad: null`, 8,829 tok/s). The fp64 self-compile is 29,981,723 steps ≈ 1.05·10^9 tokens.
    Owner: detached CPU runs + `feat/frames-selfhost-gpu` (PLAN_2DAY §2).
[^x-shl32]: `SELFHOST_LEVELS.md` §2 `[^l3b32]`, `[^l4r32]` (merge c358c5be, `feat/selfhost-levels-rerun`).
[^x-ffemu]: `MINPARAM_35BYTE_FRAMES.md` §4 (depth 2: sum 13,651 steps / 477,786 tokens, ALU 5/5 per
    build); `SPEC_FRAMES.md` §4.2, §6 (fp64 depth 3: 1,337,090 steps, 46,798,151 tokens, exit 15,
    2,011 s; fp32 depth 3 exceeds the bounded build's 2^24 positions).
[^x-emu05]: `EMULATION_05B.md` "Proposed FEATURE_MATRIX text" (v2): A 5-step target 1,571,571 tokens;
    B 6/6, 942,766 tokens; C blocked (1,230 frames exact, then `code_set_too_large`); D host-embed in
    Qwen2.5-1.5B, VM 11/11 + 88/88 + 1,054/1,054 (≤ 9.5K tokens), wikitext-2 perplexity 10.3591 vs
    10.3591. L5a 22-step `cnt5` on v3: `SELFHOST_05B_LEVELS.md` §5.1.
[^x-io05b]: `IO_05B.md` §0 (v2+io `c188dc7f` / `61f0c8ad`; later v3+io `cffb9405`): asm 5/5 (lean)
    and 5/5 (stock HF loop), C stdout 5/5, stdin 6/6, tool 4/4 + 1/1, argv 2/2, corpus with I/O
    1056/1056 + 8/8 beyond the window; proofs `io05b-p1/p2/p3-*` PROVEN.
[^x-v5doom]: `REBUILD_05B_V5_UNBOUNDED.md` §12 (`rebuild/05b-v5c-input`, merged 51925de4): v5i-tool
    `ea314623`; delivery-relative input; code paging; `05b-v5c-paging-regress` 6/6 and
    `05b-v5c-tool-gate-r2` 5/5 PASS; long input r2 3,608,501 tokens; self-host one-liner 2 blocks r2
    935,796 tokens at 592 tok/s. Doom boot §12.6: runs 1–3 diverged on host paging bugs (fixed); run 4
    log `~/c4_runs/v5c_input/doom/doom_v5_rebase.log` at 2026-12-17 18:09: 4,972,453 tokens,
    position 4,585,380, no divergence, running with `--rebase-above 16,000,000` (labelled
    "rebase: host re-rotates cached keys; pending owner ruling").
[^x-v5mul]: `REBUILD_05B_V5_MUL.md` (branch `rebuild/05b-v5-mul` 62e1e4aa, **unmerged**): v5c+mul
    `78075c1e`, v5i+mul `380633b4`; corpus 1,096/1,096 each; DIV/MOD 464, 5,200, edge 20,402; jumps
    v5i+mul 16.7M 182/184, v5c+mul 14M 184/184; proofs re-run PROVEN; `v5mul-cif-divgate-1of4` PROVEN
    (`chained` 196–199 certified with bounded-KV visibility). Remaining: the `cmp` soft unit (5 corpus88
    programs). Non-zeros v5c 863,971, v5i 891,634 (§1).
[^x-sdm05b]: queue: `sdm-05b-gpu-464` (464/464) and `sdm-05b-gpu-battery5200` (5,200/5,200) PASS on
    `c92176ac`; `sdm-05b-l12` PROVEN; `sdm-05b-l2-*of32`: PROVEN shards 0, 2–10, 13–17, 26, 30, 31
    (2026-12-17); REFUTED 1, 11, 12, 19, 20, 24 (all at 2026-12-06 11:51, `AssertionError(('DIV', …))`,
    log is one line); 18, 21–23, 25, 27–29 done-files unreadable (blank). `sdm-05b-gpu-corpus88-r2`
    REFUTED 0/88 after 5 s with no forward calls (harness failure). `sdm-05b-l23`, `-gpu-edge`,
    `-cpu-battery` pending.
[^x-doom32]: `FP32_DOOM_AND_SGD.md` §1 and its proposed text (fixed verifier, 2026-11-25): boot→HALT
    97,552,051 steps, stdout `f2a03561`, 1,393 s, 8 workers; E1M1 434,585,600 steps 12/12, 4,759 s, 10
    workers; negative controls `fp32doom-*-negative-controls-fixedverif` PASS. Byte-coherent memory is a
    driver-side shim.
[^x-sgd32]: `FP32_DOOM_AND_SGD.md` (SGD sections, battery only).
[^x-mirror]: `DOOM_MIRROR_DRAFT.md` (live copy on `perf/doom-mirror-draft` 29297f03; canonical has the
    merged ce5da07e text): §13.2 (26 frames, 3 interleaved runs, 26/26 == committed; contended load ~24;
    quiet window 49.65–58.45), §14.2–14.3 (1,100-frame determinism runs walk / combat / turns, p50 / p95
    59/79, 64/84, 58/82 ms; tampers 9/9), §15 (four unmasked angle shifts; patched image `8988d0bf`).
    Soak on the patched image: commit 29297f03 message (660 s, 6,752 frames, every frame == refvm,
    10.2 fps, p50 281 / p95 542 ms under memory pressure; RSS growth not shown bounded). Proof:
    `mirror-c1prime-control-z3` PROVEN. Every fps here: port verifier, not the network.
[^x-rt2]: `DOOM_REALTIME_2.md` (branch `perf/doom-realtime-2` c0f55eed; doc not on minflop-canonical)
    §1, §4–6: mx 13.13 fps on 2 GPUs (series 3); base ISA one GPU fp64 6.15, fp32 5.44, mixed 6.73 fps;
    in-kernel fp64 182M, fp32 892M, mixed 822M steps/s. Queue: `rt2-mx-step-z3` PROVEN 316/316;
    `rt2-mixed-step-z3-s{0..3}of4` PROVEN (unsharded job TIMEOUT); `rt2-mixed-units` PROVEN.
[^x-fspeed]: `MINPARAM_35BYTE_FRAMES.md` §6 (CPU 1 thread, load 137–145); `SPEC_FRAMES.md` §3, §6
    (chunked verify, 30/30 gates, self-host timings); `DOOM_REAL_VERIFY.md` §3.1 (GPU evaluator v2 +
    fused kernels, Doom title chunks, cuda:1; two GPUs via host-staged copies).

## Footnotes carried over (2026-11-25 / 2026-12-05)

[^census]: `examples/clever_fp64_machine_census.py` (import fixed 6a8a4af0) and queue
    `test-minparam-census` (11-23: fp64 21/217/444, fp32 26/332/2418);
    `docs/FP64_VS_FP32_AND_PYTHIA_FIT.md`.
[^v2]: `REBUILD_05B_V2.md` §1, §3 (gates on 8306321d, CPU + GPU; package smoke + slow tests,
    88/88, `pshgap` 35/100/500, 3/3 runs over 30K tokens uncompacted, A5 order 0/6,089 under
    CSR/COO/reversed COO); merge a07f1a1f.
[^pkg05]: `release/llmvm-qwen05b` 906e88d1 (v2 card; v1 tag `llmvm-qwen05b-v1`); v4 package
    29530e9a (`COVERAGE_CHECKLIST.md` §G). Not merged and not uploaded.
[^fp64v2]: `FIX_FP64_HORIZON.md` §2–5, merge de299fe8. Re-gates on v2: `fp64h-corpus-perstep-s0..3`,
    `fp64h-selfhost-{oneliner,ifelse,loop}`, `fp64h-selfemu-d2`, `fp64h-selfemu-d3`,
    `fp64h-doom-boot-halt`, `fp64h-x4-long-v2` (4,400,000 steps through the SP wrap) all PASS.
[^pkg32]: `release/llmvm-fp32` 218b8934, verified 88/88.
[^van]: `VANILLA_MINPARAM_QWEN2.md` (a28384f7). The failures are `loop_sum_0/1` at step 377.
    The carrier is the vendored pre-END-park engine, not a d64-shaped model.
[^sdiv]: `SIGNED_DIVMOD.md`: fp64 v3 = sign cells around the unchanged log-sink divider;
    cells PROVEN exhaustively; corpus 1,096/1,096 (`sdm-pkg-fp64-corpus1096`); battery 1,276/1,276
    (`sdm-pkg-{fp64,fp32}-battery`); Doom title boot→HALT (`sdm-doom-pkg-title`) and E1M1 12/12
    (`sdm-doom-pkg-e1m1`, 432,998,400 steps, 894,100 translated instructions) without the
    signed-divide bridge. fp32 v2: `sdm-pkg-fp32-{mag,restore}` PROVEN on every word. Frame builds
    with `signed_divmod=True`: fingerprints `dee00d9b` / `997d312c`.
[^div05]: The edge set is from 967356b8 (0.5B divide operand battery).
[^c05]: 11-24 96be2f83: 1,065 plain + 31 with compaction, on v1 5bccf8bb, through the
    package's literal generate loop (`analysis/corpus1096_05b/`). Spec run d661771e: 1,082
    uncompacted + 14 compacted.
[^c64]: v1: `SPECDECODE_E2E_THROUGHPUT.md` (tier-2 core and stock `step()`, every step on
    (pc,AX,SP,BP), memory at every K=64 checkpoint). Re-run under the fixed sound verifier:
    `svfix-rerun-corpus-fp64/-fp32`. fp64 v2: `fp64h-corpus-perstep-s0..3`.
[^age]: `PROOF_05B_MEMORY_READ_PATH.md`, `REBUILD_05B_V2.md` §2. The upper bracket 12,070 is from
    `KV_EVICTION_05B.md` (TAIL rule). Compaction: `AUTONOMOUS_VM_LONGRUN.md`, `PROOF_05B_COMPACTION.md`.
    v3 memory head proves a live hit wins at every age ≤ 32,767 (`REBUILD_05B_V3.md`).
[^embed]: `ZOO_HOST_EMBED_VALIDATION.md`; checklist E.
[^sgd]: fp64: `SGD_FULLISA_ATTRACTOR.md`. With weight decay on, exactness is lost after about
    16K steps; with wd=0 it holds.
[^doom64]: boot→HALT: 6abc37a5 (1,150 s, 4 workers). Fixed verifier: `svfix-rerun-doom-boot-halt`
    (97,552,051 accepted, HALT, stdout `f2a03561`, title line `2e883404`, 1,885 s). v2:
    `fp64h-doom-boot-halt`. E1M1 under the fixed verifier: `svfix-rerun-e1m1-12frames` PROVEN
    (434,534,400 steps, 12/12). Serial plain run: `COVERAGE_CHECKLIST.md` §B
    (`analysis/doom_fp64_continuous/result_2026-12-17.json`; 205,302 s, resumed 3 times from its
    own checkpoints). Driver-side, not cells: the byte-coherent memory shim, the I/O boundary,
    ABI translation.
[^web]: `WEB_CANONICAL_DEMO.md` (merge dcbfee5c); fixed JS verifier `fix/spec-verifier-soundness`
    (merged). It is not a transformer forward.
[^cif]: `PROOF_COMPLETE_ALL.md` §2. `ca-cif-battery-r2` PROVEN 11/11, conditional on A1–A8;
    A5 (silu) REFUTED on this torch (`ca-cif-impl-cpu-2of8`, `ca-cif-impl-cuda`).
[^p05]: `REBUILD_05B_V2.md` §4 (150 v2d jobs: 145 PROVEN, 5 INCONCLUSIVE by design).
    `PROOF_LEDGER_2026_11_24.md` §3. **REFUTED:** `ca-cif-ordercex-divgate-posfirst/-negfirst`
    (`mod_below` at position 111 under a legal fp32 order; L21 `down_proj`). Per-trace order
    invariance [^cif].
[^p64]: `PROOF_LEDGER_2026_11_24.md` §1, `PROOF_CA_mpstep.md`. v1: `ca-mpstep-compose` (first
    524,285 steps). v2: `fp64h-op-fp64-*` 36/36, `fp64h-units-fp64`, `fp64h-compose-v2` PROVEN, so
    no step bound. DIV64: `minparam-div64-s0..7`.
[^p32]: `ca-mpstep-step-fp32` (172/172 incl. PRTF), `ca-mpstep-compose`, `ca-mpstep-units`
    (incl. U-BIT32, U-DIV32), `ca-mpstep-camfetch-r3`.
[^fit]: `CANONICAL_MODELS.md` zoo fits (11-18, static) and `ZOO_HOST_EMBED_VALIDATION.md`. The
    runnable carrier needs 894 dims, 24 L, 4,102 FFN units and 14 heads.
[^tp05]: `SPEC_05B_EVERYWHERE.md` §2, §3, §8 (v2, v3, v3+v4b; 2026-11-25, contended GPUs, rates
    vary ~2× run to run).
[^bench]: `analysis/bench_variants/cpu_2026_11_18.json` (CPU, 1 thread, B=1, 4 programs).
[^spec]: `SPECULATION_ALL_MODELS.md` §1, §3; `FIX_SPEC_VERIFIER_SOUNDNESS.md`. Lane memory PROVEN:
    `ca-verify-lane-devicelog-z3`; pipeline: `ca-verify-pipe-lean`.
[^kv]: `KV_EVICTION_05B.md` (merge 78cc1448), on v2. Proofs: `kvevict05b-softmax-underflow-cpu`,
    `-dominance-policy-{exact,tol}`, `-policy-code(-tol)`, `-compose-lean`. The 24 KiB per token is
    24 L × 2 kv heads × 64 × (K+V) × 4 B.
[^fast]: `CANONICAL_FASTPATHS.md` §1–2, §6 (v1, contended). Lean exact-zero skipping PROVEN on v2:
    `ca-opt-05b-lean-support-v2`.
[^mem]: The CAM cell stores 10 weights. Its read semantics (latest write wins; never-written reads 0)
    come from the cell's code: an exact-match gate and a hard argmax over matching rows. Read as a
    literal softmax, writes 5 then 7 read 6.0 (`PROOF_OPTIMIZATIONS.md` O1′; `PROOF_BYTE_MEMORY.md`).
    The CAM invariant is PROVEN for every op sequence (`ca-mpstep-camfetch-r3`). Applies to the R
    columns only.
[^og]: `REBUILD_05B_ORDER_GAPS.md` §1–5. `ogmul-mul-order-free`, `ogmul-npz-provenance` PROVEN;
    gates on a7339143 as listed there. `ogmul-cif-c88-short-*` 16/16 INCONCLUSIVE and
    `ogmul-cif-divgate-1of4` INCONCLUSIVE at `chained` on v4.
[^v5]: `REBUILD_05B_V5_UNBOUNDED.md` short answer, §1–8 (v5c `b64acf40`), §10 (v5h `04b4999c`), §11
    (v5i `b5c793ba`), §12 (v5i-tool, delivery-relative input, `05b-v5iio-l0g0-veto` PROVEN). Selector
    bank on v5c PROVEN N < 12,582,912; v5h `05b-v5hio-selbank-*` 16/16, readouts 8/8, memcam PROVEN.
    Eviction invariant: runtime monitor plus `05b-v5-evict-invariant-lean` (weight-independent).
[^fub]: `FRAMES_UNBOUNDED_EVICTION.md`: fingerprints fp64 `a0edd29c`, fp32 `514959f5`; U1–U5 PROVEN
    (`fub-*-unbounded-check`); 1,096 with eviction per build; 88/88 at start rows 2^24−3,000, 2^31+5,
    2^40+7; long runs 3/3 exact (10,749,621 tokens each).
[^shl1]: `SELFHOST_LEVELS.md` §2: one-liner / if-else / loop; code **and data** equal to compiler32;
    R under the sound windowed verifier, F under sound chunked verify (810,951 / 3,421,741 /
    3,914,226 tokens).
[^shl2]: `SELFHOST_LEVELS.md` §2, §3.1 (4 chained segments, every step under the sound rule).
[^shl3]: `SELFHOST_LEVELS.md` §2 (`[^l3r]`, `[^l4r]`, `[^l3f]`): host roles = stdlib append, loader,
    listing parse, I/O boundary. Frames: not possible without the host linker.
[^shl5]: `SELFHOST_LEVELS.md` §6. L5b needs soft-float plus a named library's `exp`; not built.
    `feat/selfsim-l5b` has no committed result (2026-12-17).
[^sh05l]: `SELFHOST_05B_LEVELS.md` §0–§6 (v3 e7aad237, v3+io cffb9405). Host assists: code paging,
    frame-selection compaction, input section in the prompt, READ requests answered with the next
    stdin block, listing parse, loader, sound speculation.
[^spec05b]: `SPEC_05B_EVERYWHERE.md` §5, §6, §8 (v2, v3, v3+v4b; contended GPUs).
[^tfu]: `TRAIN_FOLLOWUPS.md` §1–3; `TRAIN_BYTEEXACT_FROM_RANDOM.md`.
[^of]: `OWNFORWARD_SELFEMU.md`, `FIX_SPECVERIFY_AND_OWNFORWARD.md`; `fixsv-ownforward-tv` PROVEN.
[^d23]: `test-fp64-selfemu-depth2`, `test-fp64-selfemu-depth3-machine`, `test-fp32-selfemu-depth2`;
    fp32 depth 3 under sound spec fe145633; fixed-verifier re-runs `svfix-rerun-selfemu-fp32` and
    `svfix-rerun-selfemu-fp64-r2` PROVEN.
