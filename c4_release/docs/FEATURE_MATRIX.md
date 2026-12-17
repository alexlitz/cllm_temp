# llmvm feature matrix: canonical models (refreshed 2026-11-25; partial refresh 2026-12-05)

*\[draft — AI-written, pending review\]*

All three models are **32-bit**. Cells are short, and every number has a footnote naming the
committed doc, commit or queue verdict it comes from (`~/c4_runs/proof_queue/done/<id>.json`).
**IN PROGRESS** means an unmerged agent branch, and it quotes that branch's latest committed
numbers. *Derived* means arithmetic on measured numbers. "Spec" means speculate-and-verify:
a draft proposes, the model or machine checks every accepted token or step. Per-claim test and
proof status: `STATUS_MAP_2026_11_25.md`. One-page summary: `STATE_OF_LLMVM_2026_11_25.md`.

**2026-12-05 integration refresh** *\[draft — AI-written, pending review\]*: rows marked † were rewritten from the
proposed text in `SPEC_05B_EVERYWHERE.md` §9, `TRAIN_FOLLOWUPS.md` §4, `REBUILD_05B_ORDER_GAPS.md`
§7, `SELFHOST_LEVELS.md` §8, `SELFHOST_05B_LEVELS.md` §6, `REBUILD_05B_V5_UNBOUNDED.md` §8 + §10–11,
`FRAMES_UNBOUNDED_EVICTION.md` §8 and `SIGNED_DIVMOD.md` §8 (counts and caveats as those docs state
them). Cells without † still read as of 2026-11-25; several of their IN PROGRESS branches have since
merged (35-byte frames, 0.5B I/O, emulation, v3/v4) and their cells are not yet rewritten.
**Hash note (found at integration, fixed 2026-12-17):** commit `e92c3261` (v5f anchor move + anchor flag
lane) had changed what `build(version=5)` produced (`ffb84d96…`). The anchor layout is now opt-in
(`v5_layout='v5c'` default, `'v5f'` for the I/O builds), so `build(version=5)` again gives the v5c
`b64acf40…` the v5 gates and proofs ran on; v5h `04b4999c…` and v5i `b5c793ba…` are unchanged.
v2 / v3 / v4 / v4+signed / v4+`mul` reproduce.

Release rules (2026-11-19): **full c4 ISA**, **self-host**, **self-emulate**, the **35-byte-token
step frame**, and **fit a named standard LLM host** (novel configs allowed). Cells that do not
meet a rule yet say so.

## Main table

| | **llmvm-qwen2.5-0.5b** (canonical) | **llmvm-fp64** | **llmvm-fp32** |
|---|---|---|---|
| Family | LLM-shaped (stock Qwen2) | min-param | min-param |
| Shape | stock Qwen2.5-0.5B: hidden 896, 24 L, 14q/2kv heads, FFN 4,864, vocab 151,936 | 21 distinct / 217 stored / 444 unrolled values | 26 / 332 / 2,418 (39-op I/O head: 412 / 2,498) [^census] |
| Parameters, dense | 494,032,768 | 182,784 (vanilla d64, 6 L) | 956,992 (vanilla d64, 32 L) [^census] |
| Parameters, non-zero | **915,996** (v2, sha `8306321d`; v1 `5bccf8bb` 881,546 recoverable) [^v2] | 217 stored | 332 stored |
| Number format | float32 | float64 | float32 half-limbs |
| Depth | 24 | 6 | 32 |
| Package | v2 built locally, **not uploaded** [^pkg05] | `c4-vm-minflop` uploaded; **v2 (SP/BP wrap) built, swap pending owner** [^fp64v2] | packaged, not uploaded [^pkg32] |
| Step format | **35 byte tokens per step**, one stock forward per token | one machine step per instruction. 35-byte-frame cell builds: IN PROGRESS [^frames] | same as fp64 |
| Program input | prompt tokens; after that only the model's own tokens | host loader, or the compiler as system prompt | host loader |
| Vanilla `transformers` | yes: real config, `input_ids` only, literal generate loop [^v2] | the 0.5B engine retargeted as a carrier: 86/88 [^van] | same carrier: 86/88 [^van] |
| Whole ISA † | yes, except I/O. Opt-in I/O build IN PROGRESS [^io05]. Speculation path run: see SPEC_05B_EVERYWHERE §4 | yes. **DIV/MOD signed (C) in v3** (prepared, not uploaded) [^sdiv] | yes. **DIV/MOD signed in v2** (prepared) [^sdiv] |
| DIV/MOD † | radix-16 inside the frame. v2: 464/464 former failures, 5,200/5,200 fresh, edge set 20,402/20,402 [^v2] [^div05]. **Signed DIV/MOD opt-in** `build(version=4, signed_divmod=True)` (`c92176ac`), sign cells PROVEN exhaustively on the weights; gates in `SIGNED_DIVMOD.md` §7 [^sdiv]. Order-certification fix over v4 (opt-in): `build(version=4, fixes=('mul',))`, sha a7339143, makes every MUL accumulator exact in every fp32 summation order, including FMA — PROVEN for all 32-bit operands on the real weights; the memory-CAM latest-wins read (`chained`) is not certifiable on v4's spline-compensated phases [^og] | log-sink divide; DIV64 PROVEN for all v, d [^p64] | long division; U-DIV32 PROVEN [^p32] |
| Corpus, full 1,096 | **1,096/1,096**, every token (v1, package loop) [^c05]. v2: 1,082/1,088 uncompacted, rest with compaction [^v2] | **1,096/1,096**, per-step 84,908/84,908 (v1). v2: per-step 1,096/1,096 [^c64] | **1,096/1,096**, per-step 84,908/84,908 [^c64] |
| Context and memory reach | 32,768-token window. Live reads older than ~12K tokens fail (design limit, bracketed [11,956, 12,070]). Compaction beyond that [^age] | unbounded write log | same as fp64 |
| Unbounded positions / bounded KV † | **v5 candidate** (opt-in, `build(version=5)`, sha `b64acf40…` — see the hash caveat above): phases read from RoPE through 32 anchor tokens; no 1/N head, no splines, no memory recency. Cache constant in the run length (~1,300 rows at 1M tokens vs 577M floats plain). Gates (every token, no compaction): 1,096/1,096; 1.0M-token runs; 10M-token runs 2/2 exact; DIV/MOD 464, 5,200, edge 20,402/20,402; stock HF loop to 14M. Proofs: readout residual ≤ 2.75e-4 for every position < 2^24 (EXH); memory reads win by ≥ 13k nats given the eviction invariant; FIXED selector bank proven < 12.9M. **v5h** (`04b4999c`, selector (2, ½, 1, 2) + signed DIV/MOD + neural I/O): bank PROVEN for every N < 2^24, jump 16.7M 182/182. Protocol changes: a 33-token prompt header; eviction required [^v5] | frame builds `build(unbounded=True)`: positions enter only as row mod 2^22 and integer ALiBi distances; memory heads cap the distance. Token-exact on 10.7M-token runs and at start rows 2^31, 2^40. Bounded builds: memory age horizon 1.7·10^10 rows [^fub] | same, fp32: exact on a 10.7M-token run from row 12.78M to 23.5M (past the old 2^24 ceiling). Bounded build: exact below 2^24 positions; memory age horizon 3.4·10^7 rows [^fub] |
| Self-host L1: compiles a program † | one-liner compiled with the **original READ/PRTF compiler through the neural I/O build** (v3 + I/O wrapper, opt-in): 929,741 tokens exact, listing equal to the host compiler's, exit 42. if/else and loop compile exactly with the memory-I/O variant (v2-reach); with the original compiler and paging their live set exceeds the 32,768-position window [^sh05l]. **v5h (no paging, no compaction, eviction + spec): one-liner and if/else exact** (929,741 / 3,533,706 tokens, listing == host) [^v5] | **yes**, runtime and frame network [^shl1] | **yes**, runtime and frame network [^shl1] |
| Self-host L2: compiles the compiler (fixed point) † | does not fit (v3): 36,951 input rows > N_MAX 1,024; one store frame per live word [^sh05l] | **yes** (runtime): 22.46M steps, output == host == seed [^shl2]; frames: not finished (run killed by reboot at 210M tokens, all exact) | **yes** (runtime) [^shl2]; frames: no — past the 2^24-position limit [^shl2] |
| Self-host L3: machine-made compiler bootstraps † | blocked by L2 | **yes** (runtime): compiles programs; compiles itself, C2 == C1 [^shl3] | L3a **yes** (runtime) [^shl3]; L3b not finished (run killed by reboot) |
| Self-host L4: no host compiler after the seed † | blocked by L2 | **yes** (runtime); host still loads/links bytecode [^shl3] | not finished (needs L3b; run killed by reboot) |
| Self-simulation L5a / L5b † | L5a PASS depth 1: 5-step target (v2), 7-step target `addsi` (v3, 2,603,511 tokens exact, output == the real 0.5B's stream), 22-step `cnt5` (v3, 9,872,451 tokens exact); L5b does not fit: ≥ 3,507 live words for a 1-step target, ≤ 936 possible [^sh05l] | L5a **yes** (runtime, depth 1); L5b no [^shl5] | L5a **yes** (runtime, depth 1); L5b no [^shl5] |
| Emulation A: own-forward † | mechanism-form own-step (L5a) PASS: see the L5a row. v3+v4b under spec, GPU: A own-step pshli PASS (1,571,571 tokens, 3,130 s) [^spec05b] | **7/7 gates**; emulator ≡ machine PROVEN (Z3, 29 ops) [^of] | **7/7 gates** (loopsum and divide ran on the pre-fix generator) [^of] |
| Emulation B: depth 2 † | v3+v4b under spec, GPU: B depth 2 6/6 (942,766 tokens); B div 78 s vs 2,200 s for the plain paged loop [^spec05b] | **yes**: 14,716 steps [^d23] | **yes**: loop + 5 ALU programs [^d23] |
| Emulation C: depth 3 | not built | **yes**: exit 15, 1,437,850 steps [^d23] | **yes** under spec: exit 15, 1,437,850 steps [^d23] |
| Emulation D: host-embed | IN PROGRESS (code only) [^emu05] | no runnable carrier fits the named hosts. The carrier ran 14/14 inside Qwen2.5-0.5B, but the host's own outputs were destroyed [^embed] | same as fp64 |
| SGD-stable † | **v4 measured, not stable on DIV/MOD.** The v4 order-free divide does not widen the basin. On divmod34 it holds about 10 one-ulp weights, the same as v2. One ulp on the divide's 50K weights gives 12/34 and 7/34, while one ulp on the other 203K FFN weights gives 34/34. AdamW recovery diverges at relative lr 1e-5 and 1e-6. bounded_decode + v4 (`edfd9839`) keeps σ = 1e-5 on the non-divide programs, and one ulp on every weight still passes 28/28 of them. An attractor needs a re-quantizing divide [^tfu] | research construction: 1,096/1,096, recovers from σ=1e-3. Not the shipped cells [^sgd] | IN PROGRESS: same construction, 1,096/1,096 [^sgd] |
| Trained from random weights † | **not reached.** End to end: 0/77 (rung 2). Unit by unit inside the v4 sparsity: 11,611 of 24,352 constrained FFN units reach bit-exact on their observed domain, but no layer reaches 100 %. Attention v/o is exact in 7 of 8 groups and q/k in 0 of 8. Composed: 0/62. With the canonical weights kept for the non-exact units: 55/62 and corpus-88 87/88. The v4 divide proofs REFUTE the trained divide units [^tfu] | yes, with the routing sparsity given (`TRAIN_BYTEEXACT_FROM_RANDOM.md`) | **yes, with the routing sparsity given (2 seeds)**: trained from random and snapped to fp32; 1096/1096 corpus programs and 84,908/84,908 steps equal to the shipped machine; 18/18 unit lemmas PROVEN on the trained weights (`tfu-fp32-masked-seed{0,1}-unit-*`); held-out 20,000/20,000 steps per seed (BATTERY); composed-step Z3 theorem not re-run; dense routing diverged [^tfu] |
| Doom | not reachable with the current memory representation (stops at 1,048 exact steps) [^sh05] | **boot→HALT, 97.55M steps in one process**, every step verified (fixed verifier). **E1M1, 12/12 frames**: re-run under the fixed verifier pending [^doom64] | IN PROGRESS: boot→HALT and E1M1 12/12 under spec [^doom32] |
| Browser demo | not built [^web] | `/doom/canonical/`: a JS port of the fp64 step verifies Doom; E1M1 12/12 and title HALT [^web] | not built |
| Proofs | v2: 145 PROVEN / 0 REFUTED. Per-trace order invariance PROVEN 11/11 (conditional, [^cif]). **Divide not order-invariant: REFUTED** [^p05] | composed step PROVEN for 524,285 steps (v1); **no step bound on v2** [^p64] | composed step PROVEN for every number of steps [^p32] |
| Fits inside | is the exact Qwen2.5-0.5B config | static census fit ProtGPT3-MSA (21M). The runnable carrier does not fit [^fit] | static fit APT3-275M. Carrier: same as fp64 [^fit] |
| Throughput, plain loop † | GPU B=1: package run_ar 18.6–22.8 tok/s, lean one-token 30.8–31.6 tok/s (v2, v3, v3+v4b, 5,183 tokens). CPU 1 thread: lean 38–41 tok/s on 8 corpus88 programs. Contended machine [^tp05] | 793–810 steps/s (CPU, 1 thread, idle host) [^bench] | 43.1–44.5 steps/s [^bench] |
| Throughput, fast paths (same weights) † | lean CUDA graph B=1: 283–318 tok/s. **Spec: 515–1,096 tok/s B=1** (== package run_ar 3/3 on each weight set); **3,893–7,939 tok/s over the 1,053 corpus programs ≤ 9,000 tokens at 64 lanes, no rowblock** (1,053/1,053 on v2, v3, v3+v4b); CPU 1 thread 120–144 tok/s (3.1–3.8× lean, 8/8 identical) [^tp05] | **sound pipelined spec, GPU: median 381K–511K accepted steps/s** [^spec] | 315K–406K accepted steps/s [^spec] |
| Self-host speed † | v3+v4b, spec, GPU: compile one-liner 758 s (v3: 1,091 s), if/else 6,928 s (v2-reach: 1,627 / 13,186 s); bytecode == host, exits correct. Over the first 1,500 frames the plain paged loop takes 1,584 s, spec 35 s (45×; v3 52×). Whole compiles are 80–91 % rebuild prefill, which speculation does not reduce. v2 cannot run the compile (age limit) [^spec05b] | plain: 19,815 steps in 59 s. Spec, CPU: 7.3K–11.0K steps/s [^shspeed]. L2 under the windowed sound verifier: 22,455,206 steps in 15,989 s (1,404 steps/s, 4 × 2 threads) [^shl2] | plain: 463 s. Spec, CPU: 2.0K–2.6K steps/s [^shspeed]. L2: 24,783 s (906 steps/s) [^shl2] |
| Doom speed | n/a | boot→HALT: 1,150 s (4 workers), 1,885 s on the fixed-verifier re-run. E1M1: 129.6K steps/s, ≈280 s per frame (*derived*) [^doom64] | IN PROGRESS: E1M1 89.9K steps/s [^doom32] |
| Step anatomy | 35 tokens per step. Stock KV cache 24 KiB per token (*derived* from the config). The lean runner caches only non-zero K/V (511 floats per position) [^kv] | no token stream | same as fp64 |

## Acceleration (all opt-in; no package default changed unless stated)

| technique | 0.5B | fp64 | fp32 |
|---|---|---|---|
| Incremental decode | KV loop. Lean runner: a preallocated cache of the non-zero K/V only [^fast] | n/a | n/a |
| KV eviction † | **exact** (dropped entries have fp32 weight 0; PROVEN). About 10× smaller cache at 31K positions, about 2× tok/s; 1,082/1,088 [^kv]. Composes with speculation (spec_evict_qwen05b): corpus88 88/88 and loop_sum:37 token-identical to the plain evicting loop on v2 and v3, same evictions and drops; 2.0–3.0× its tok/s on CPU; adversarial 24/24; the age70 mutant is still caught [^spec05b] | frame builds: proven-exact eviction (dominance + zero words; `check_unbounded` U4/U5, PROVEN). The cache is bounded by 40 + program length + memory heads × live words, independent of run length; 1096/1096 with eviction on (2,819,436 tokens per build); full cache vs eviction residuals bit-identical on 88/88 [^fub] | same as fp64 [^fub] |
| Memory reads | attention over emitted MEM rows. No host lookup | exact sorted/dict lookup. Latest-wins comes from the cell's code [^mem] | same as fp64 [^mem] |
| Sparse kernels | lean runner skips exact zeros (PROVEN on v2). 23× over plain on CPU [^fast] | n/a | n/a |
| Lane batching | 1,053/1,053 at 16 lanes × 8 processes, 425 tok/s [^fast] | `step()` lock-step is a negative result (496→81 steps/s); tier-2 lanes PROVEN [^spec] | same (43→20) |
| Draft → verify † | greedy chunked verify on every 0.5B workload: corpus lanes, compaction, I/O builds (gate + 1,096 corpus with I/O), paged self-host and emulation, KV eviction. Equality with plain decoding measured on every row that ran both (3/3 vs package run_ar on GPU per weight set; 96/96 adversarial vs lean and package per weight set; I/O-protocol wrong drafts 33/33 per I/O build). **`--rowblock` no longer needed on GPU** (v2, v3, v3+v4b: 1,053/1,053 and the DIV/MOD shape sweep 64/64 without it; v1 fails the same sweep 61/64) [^tp05] | sound C0–C7 rule is the default. Pipelined verifier PROVEN (Lean) [^spec] | same as fp64 [^spec] |
| CUDA graphs | 170 tok/s at B=1 vs 25.0 plain [^fast] | in the spec rows above | same |
| `torch.compile` | no gain [^fast] | not used | not used |
| Long runs † | compaction by frame selection: 8/8 programs beyond the window; a 100,066-token run exact [^fast]. Under spec on the GPU host engine: 8/8 beyond the window in 1,511–2,776 s (longest 292,916 tokens in 865 s, v2) [^spec05b] | Doom in one process (row above) | IN PROGRESS |
| fp16 / bf16 | **unsound** (0/11, 4/11) [^fast] | n/a | n/a |
| Model-change folds | none; a fold would add opcodes, which the release rule forbids | none | none |

d3200 was removed from the canonical set on 2026-11-23: through its genuine forward it does
not carry values above one byte (`D3200_GLOGIC_FPS_2026_11_21.md`). Legacy builds, not
canonical: the #923 token pipeline (a per-token fit, not a runnable model), the 8-bit builds,
the retired Qwen2 Doom model, the nibble VM, and the 1096 compiler-DSL model.

## Footnotes

[^census]: `examples/clever_fp64_machine_census.py` (import fixed 6a8a4af0) and queue
    `test-minparam-census` (11-23: fp64 21/217/444, fp32 26/332/2418);
    `docs/FP64_VS_FP32_AND_PYTHIA_FIT.md`.
[^v2]: `REBUILD_05B_V2.md` §1, §3 (gates on 8306321d, CPU + GPU; package smoke + slow tests,
    88/88, `pshgap` 35/100/500, 3/3 runs over 30K tokens uncompacted, A5 order 0/6,089 under
    CSR/COO/reversed COO); merge a07f1a1f.
[^pkg05]: `release/llmvm-qwen05b` 906e88d1 (v2 card; v1 tag `llmvm-qwen05b-v1`). Staged with
    fp32 on `release/prep-2026-11-25` e0ac6ea0. Not merged and not uploaded.
[^fp64v2]: `FIX_FP64_HORIZON.md` §2–5, merge de299fe8. `hf_release/c4-vm-minflop-v2` differs
    from v1 only in `fp64_whole.py`, `vm_runtime.py`, `cells.py` and the README. Re-gates on v2:
    `fp64h-corpus-perstep-s0..3` (1,096/1,096 every step), `fp64h-selfhost-{oneliner,ifelse,loop}`,
    `fp64h-selfemu-d2` and `fp64h-doom-boot-halt` all PASS. `fp64h-selfemu-d3` and
    `fp64h-x4-long-v2` are queued.
[^pkg32]: `release/llmvm-fp32` 218b8934, verified 88/88.
[^frames]: IN PROGRESS, `feat/minparam-35byte-frames` 631285b5, `MINPARAM_35BYTE_FRAMES.md`.
    New fp64 cells (1,999 stored / 3,521 unrolled) and fp32 cells (1,898 / 7,531) that speak
    the 0.5B's 35-token frame. Both pass 88/88, 1,096/1,096 (2,819,436 tokens), the operand
    battery 1,320/1,320 and depth-2 self-emulation. PROVEN: `mpframes-*-embed-unembed-exh-r2`,
    `-heads`, `mpframes-fp64-stepcore-z3-r3`. The fp32 step-core verdict is still running.
[^van]: `VANILLA_MINPARAM_QWEN2.md` (a28384f7). The failures are `loop_sum_0/1` at step 377.
    The carrier is the vendored pre-END-park engine, not a d64-shaped model.
[^io05]: IN PROGRESS, `feat/05b-io` 20d5f314, `IO_05B.md`. An opt-in `build_io(neural|tool)`
    (shas c188dc7f, 61f0c8ad). asm I/O battery 5/5 on the lean runner and 5/5 on the HF loop;
    `hello`, `echo` and `tool_hello` pass. The 1,096 corpus with I/O was 960/960 at last
    report, still running. PROVEN: `io05b-p1-*`, `io05b-p2-putc-route-neural-c188dc7f`,
    `io05b-p3-token-decode-*`. GPU gates are queued.
[^sdiv]: † `SIGNED_DIVMOD.md`: fp64 v3 = sign cells around the unchanged log-sink divider;
    cells PROVEN exhaustively, unsigned core = DIV64; corpus 1,096/1,096; Doom title boot→HALT and
    E1M1 12/12 frames without the signed-divide bridge (sound speculation). fp32 v2 and the frame
    builds: proofs and gates as listed in `SIGNED_DIVMOD.md` §3, §4, §7 (several were queued at
    that doc's snapshot). Doom rows: driver-side ABI translation, byte shim, I/O services; the
    signed-divide bridge is not needed on v3. Earlier text: `DOOM_INDEFINITE_AND_SITE.md` §1.2 (the
    v1/v2 package reference defines unsigned DIV/MOD; Doom's signed divide ran as a driver-side
    helper). Integration check 2026-12-05 (CPU): frame builds with `signed_divmod=True` reproduce
    fingerprints `dee00d9b` (fp64) / `997d312c` (fp32); corpus 1,096 shard 0/16 69/69 on each.
[^div05]: The edge set is from 967356b8 (0.5B divide operand battery).
[^c05]: 11-24 96be2f83: 1,065 plain + 31 with compaction, on v1 5bccf8bb, through the
    package's literal generate loop (`analysis/corpus1096_05b/`). Spec run d661771e: 1,082
    uncompacted + 14 compacted.
[^c64]: v1: `SPECDECODE_E2E_THROUGHPUT.md` (tier-2 core and stock `step()`, every step on
    (pc,AX,SP,BP), memory at every K=64 checkpoint). Re-run under the fixed sound verifier:
    `svfix-rerun-corpus-fp64/-fp32`. fp64 v2: `fp64h-corpus-perstep-s0..3`.
[^age]: `PROOF_05B_MEMORY_READ_PATH.md`, `REBUILD_05B_V2.md` §2 (six rec_fib programs diverge at
    tokens 16,086 and 15,596). The upper bracket 12,070 is from `KV_EVICTION_05B.md` (TAIL rule).
    Compaction: `AUTONOMOUS_VM_LONGRUN.md`, `PROOF_05B_COMPACTION.md`. IN PROGRESS fixes:
    `rebuild/05b-v3-memhead` bee59e4e (`REBUILD_05B_V3.md`) proves a live hit wins at every age
    at every position ≤ 32,767 (`05b-memread-memcam-*-v3`, 16 PROVEN); rec_fib 727 ran exact
    uncompacted (26,137 positions). `feat/05b-selfhost-paging` v2-reach doubles the proven
    reach (24,638 / 26,123).
[^sh05]: IN PROGRESS, `feat/05b-selfhost-paging` 67713cd5, `SELFHOST_05B.md` §5, on the opt-in
    v2-reach weights `a822f1a4` (3 entries changed). One-liner: 543,831 tokens / 15,538 steps
    exact, bytecode equal to the host's (5 words), exits 42; 1,627 s, 9.55 steps/s, shared GPU.
    If/else: 1,668,346 tokens / 47,667 steps exact, 34 words equal, exits 10; 13,186 s. The
    loop compile is not done. The host selects code pages and frames; it computes no value.
    43/43 paging, reach and init-section proofs PROVEN (`selfhost05b-*`). Doom: 1,048 exact
    steps, then `code_set_too_large`; verdict "not reachable" (§6).
[^sh64]: fp64: the 20.93M-step chain is from `TRANSPILER_M5_REPORT.md`. The three programs are
    `test-fp64-selfhost-*` (11-23) and `fp64h-selfhost-*` on v2. fp32: 8529c8c5 (one-liner,
    19,815 steps), `test-fp32-selfhost-{oneliner,ifelse}`, b1ea3e3b (if/else, loop). Under spec on both machines:
    `svfix-rerun-selfhost-fp64/-fp32` (3/3, bytecode equal to the host's). Programs here are
    compared as 32-bit words.
[^emu05]: IN PROGRESS, `feat/05b-emulation` 6c56f301: code only (`c4_min/emulation05b/`). It
    includes a host-embed into Qwen2.5-1.5B. No doc and no committed results.
[^of]: `OWNFORWARD_SELFEMU.md`, `FIX_SPECVERIFY_AND_OWNFORWARD.md`. fp64: straightline,
    branch, cmpmix, callchain, array, loopsum and divide (`test-fp64-ownforward-*`, 11-23)
    plus the post-fix gates helpers/shiftsign/divbig (`fixsv-ownforward-gate-*`). Proof:
    `fixsv-ownforward-tv` PROVEN. fp32: the five 11-21/22 gates, plus loopsum (143/143 rows,
    90,812 s, 33b9847f) and divide (59/59, 28,324 s, checklist C), both on the pre-fix
    generator (neither program uses the fixed cases), and `fixsv-ownforward-gate-helpers-fp32`.
[^d23]: fp64 depth 2 and depth 3: `test-fp64-selfemu-depth2`, `test-fp64-selfemu-depth3-machine`
    (11-23). fp32 depth 2: `test-fp32-selfemu-depth2`. fp32 depth 3 under sound spec: fe145633
    (CPU 1,382 s) and `svfix-rerun-selfemu-fp32` (fixed verifier, 7/7 programs). The fp64 re-run
    under the fixed verifier, `svfix-rerun-selfemu-fp64-r2`, is queued.
[^embed]: `ZOO_HOST_EMBED_VALIDATION.md`; checklist E.
[^sgd05]: `A5_CANONICAL_05B_BASIN.md` (v1). IN PROGRESS, `feat/fp32-doom-and-sgd-05b` a4928186,
    `FP32_DOOM_AND_SGD_05B_SECTION.md`: v2 is not an attractor either. Variant `bounded_decode`
    (61549bec) passes 34/34 and 28/28 and tolerates one-ulp moves of all weights on the
    non-divide set. Its divide part is unchanged.
[^sgd]: fp64: `SGD_FULLISA_ATTRACTOR.md`. With weight decay on, exactness is lost after about
    16K steps; with wd=0 it holds. fp32, IN PROGRESS: `feat/fp32-doom-and-sgd` f34b37df,
    `FP32_DOOM_AND_SGD.md`. Battery only: basin 5e-4 private / 1e-4 shared; recovers from
    σ=1e-3 at lr ≤ 1e-4.
[^doom64]: boot→HALT: 6abc37a5 (1,150 s, 4 workers). Re-run under the fixed verifier:
    `svfix-rerun-doom-boot-halt` (97,552,051 accepted, HALT, stdout sha `f2a03561` equal to the
    reference, title line `2e883404`, 1,885 s, 3 workers). On v2: `fp64h-doom-boot-halt`.
    E1M1: 96a87267 (434,534,400 steps, 12/12 frames equal the committed c4vm32 hashes, 3,353 s,
    7 workers). That run used the pre-fix lane verifier, which had three holes; honest drafts
    do not need the holes. Its re-run, `svfix-rerun-e1m1-12frames`, is queued
    (`FIX_SPEC_VERIFIER_SOUNDNESS.md` §3). Driver-side, not cells: the byte-coherent memory
    shim (invariant PROVEN on the verifier's domain), the I/O boundary, ABI translation and the
    signed divide.
[^doom32]: IN PROGRESS, `feat/fp32-doom-and-sgd` c8fc4652 / e8d62270, `FP32_DOOM_AND_SGD.md`.
    boot→HALT: 97,552,051 accepted, stdout sha `f2a03561`, 1,726 s, 8 workers. E1M1: 434,585,600
    steps, 12/12 frames, 4,832 s, 10 workers. Negative controls: `fp32doom-negative-controls`,
    `fp32doom-e1m1-negative-controls`. These ran before the verifier fixes were merged (00:15
    11-25); it is not recorded whether they used the fixed `live` mask.
[^web]: `WEB_CANONICAL_DEMO.md` (merge dcbfee5c). Fixed JS verifier and redeploy:
    `fix/spec-verifier-soundness` 7efa493c (not yet merged). Deployed copy in headless Chromium:
    E1M1 12/12 frames in 48.5 s, title HALT in 13.5 s, 6/6 tampers rejected. Memory, I/O and the
    signed divide are driver-side. It is not a transformer forward. The 0.5B page needs its
    own token gate first.
[^cif]: `PROOF_COMPLETE_ALL.md` §2. `ca-cif-battery-r2` PROVEN 11/11 (1,831 tokens). It is
    conditional on assumptions A1–A8. **A5 (silu) is REFUTED on this machine's torch, CPU and
    CUDA** (`ca-cif-impl-cpu-2of8`, `ca-cif-impl-cuda`: silu(−88.72) returns −0.0 where A5 needs
    ≈ −2.6e-37). So the CIF certificates cover only executions whose silu meets A5, until the
    rule is widened and re-run. Divide gate: 19/31 certified; edge grid 59/87. corpus88 is
    queued.
[^p05]: `REBUILD_05B_V2.md` §4 (150 v2d jobs: 145 PROVEN, 5 INCONCLUSIVE by design): decode,
    fetch to 32,767 for all 65,536 PCs, memory read path, radix-16 divide incl. FMA-exact
    setup. `PROOF_LEDGER_2026_11_24.md` §3: H_NOM PROVEN; SHL/SHR all 2^64 operands; H_ROW
    open except per trace; MUL column digits open; latest-wins at gaps 8–14 open (battery
    10/10). **REFUTED:** `ca-cif-ordercex-divgate-posfirst/-negfirst`: under a legal fp32
    order, `mod_below` emits 0 instead of 254 at position 111. Localized to L21 `down_proj`
    (bee59e4e; checklist G). CSR, COO and GPU orders pass.
[^p64]: `PROOF_LEDGER_2026_11_24.md` §1, `PROOF_CA_mpstep.md`. v1: `ca-mpstep-step-fp64` (172/172),
    `ca-mpstep-compose` (first 524,285 steps), `minparam-x4-long` REFUTED at 4,194,305 (the
    expected limit). v2: `fp64h-op-fp64-*` 36/36, `fp64h-units-fp64`, `fp64h-compose-v2`
    PROVEN, so no step bound. Fetch and CAM PROVEN unbounded (`ca-mpstep-camfetch-r3`). DIV64:
    `minparam-div64-s0..7`.
[^p32]: `ca-mpstep-step-fp32` (172/172 incl. PRTF), `ca-mpstep-compose`, `ca-mpstep-units`
    (incl. U-BIT32, U-DIV32), `ca-mpstep-camfetch-r3`. The tier-2 lane datapath against the
    machine is still battery only (84,908 steps).
[^fit]: `CANONICAL_MODELS.md` zoo fits (11-18, static) and `ZOO_HOST_EMBED_VALIDATION.md`. The
    runnable carrier needs 894 dims, 24 L, 4,102 FFN units and 14 heads.
[^tp05]: † `SPEC_05B_EVERYWHERE.md` §2, §3, §8 (v2 8306321d, v3 e7aad237, v3+v4b 3528187f;
    2026-11-25, contended GPUs, rates vary ~2× run to run). The v1 numbers (SPECULATION_ALL_MODELS
    §1) are superseded for the 0.5B column. Superseded v1 text, for provenance:
    `SPECULATION_ALL_MODELS.md` §1–2 (v1 5bccf8bb): package plain 19.3 tok/s on GPU B=1;
    spec 968 tok/s at B=1; 6,569 tok/s over 1,053 programs at 64 lanes with `--rowblock 140`
    (without it, 189/1,053 GEMM-shape DIV/MOD flips on v1). `CANONICAL_FASTPATHS.md` §2: plain
    25.0 tok/s GPU, 3.0 CPU. All on a contended machine; not re-gated on v2
    (`ca-test-gpu-norowblock-v2` produced no result line).
[^bench]: `analysis/bench_variants/cpu_2026_11_18.json` (CPU, 1 thread, B=1, 4 programs).
    Under load on 11-23 the same bench gave 220–400 (fp64) and 12.8–16.8 (fp32) steps/s
    (`CANONICAL_FASTPATHS.md` §2).
[^spec]: `SPECULATION_ALL_MODELS.md` §1, §3. fp64: loop300k and mulmod, C draft, GPU graph.
    fp32: shiftmix and loop300k. Under the sound rule, Packer chunk-label fix included
    (`FIX_SPEC_VERIFIER_SOUNDNESS.md`: the GPU rates came from honest drafts and the native
    mode, so they are unaffected). Lane memory PROVEN: `ca-verify-lane-devicelog-z3`;
    pipeline: `ca-verify-pipe-lean`. `step()` lock-step batching (negative): `CANONICAL_FASTPATHS.md`.
[^shspeed]: fp64 59 s: `STATUS_MAP_2026_11_23.md` F19 (load ~200). fp32 463 s: 8529c8c5. Spec:
    `SPECULATION_ALL_MODELS.md` §1 (I/O hybrid).
[^kv]: `KV_EVICTION_05B.md` (merge 78cc1448), on v2. Proofs: `kvevict05b-softmax-underflow-cpu`,
    `-dominance-policy-{exact,tol}`, `-policy-code(-tol)`, `-compose-lean`. Cached floats:
    1.68M vs 15.97M on `loop_sum:37`; 24.0 vs 12.1 tok/s. The 6 non-exact programs are the age
    limit, at the same tokens as plain. Eviction cannot pass 32,768 positions on its own; it
    composes with compaction. The 24 KiB per token is 24 L × 2 kv heads × 64 × (K+V) × 4 B.
[^fast]: `CANONICAL_FASTPATHS.md` §1–2, §6 (v1, contended). Lean exact-zero skipping PROVEN on v2:
    `ca-opt-05b-lean-support-v2`. Lane separation: `opt-05b-lane-separation`.
[^mem]: Memory on **llmvm-fp64 / llmvm-fp32** (and the byte-cell variant). The CAM cell stores
    10 weights. Its read semantics (the latest write to an address wins; an address never
    written reads 0) come from the cell's code: an exact-match gate on the address score and a
    hard argmax that takes the last matching row, falling back to 0. Read as a literal softmax
    over those weights, the cell is wrong: writes 5 then 7 read 6.0, and a miss reads 5
    (`PROOF_OPTIMIZATIONS.md` O1′; `PROOF_BYTE_MEMORY.md`). The CAM invariant is PROVEN for
    every op sequence (`ca-mpstep-camfetch-r3`). This does not apply to llmvm-qwen2.5-0.5b,
    whose memory is attention over emitted MEM rows in its stock weights.

## How the min-param runtimes execute *\[draft — AI-written, pending review\]*

The min-param machines are *defined* by designed weight cells: attention + softmax1, SiLU/SwiGLU
MLPs, and a CAM memory cell. The census counts those cells and the proofs cover them. The
runtimes evaluate the same functions with exact arithmetic shortcuts checked equal to the cells
(the composed-step proofs run through the shipped code). Only the fp64 divide (softmax1 sink)
and bitwise (SiLU) units run as neural units on the step path. Memory semantics come from the
cell's selection code [^mem]. Full 35-byte-token cell versions of both machines are IN PROGRESS
[^frames].

## How they relate

- **Families.** *Min-param* (called min-flop in older docs) is the hand-built c4 VM, with every
  weight designed and as few as possible. fp64 holds each 32-bit value in one float64; fp32
  splits it into half-limbs so it runs in pure float32. *LLM-shaped* builds express the
  machine in stock Qwen2 blocks; the canonical one uses the exact 0.5B config.
- **Shared harnesses.** The speculation verifiers (C0–C7), the Doom driver (byte shim, ABI
  translation, I/O boundary) and the corpus are the same across fp64 and fp32. The 0.5B
  verifies itself: every accepted token is its own argmax.
- **The token pipeline** (#923) fits inside the stock 0.5B dimensions, but its divide takes 1/b
  from the host. It is not the canonical 0.5B.

## Historical checkpoints (superseded; provenance only)

The 0.5B's pre-END-park checkpoints are in `AUTONOMOUS_QWEN05B_RESUME.md`,
`AUTONOMOUS_MEMORY_HISTORY.md`, `AUTONOMOUS_COMBINED_VM.md` and `AUTONOMOUS_DIVIDE_05B.md`:
the 128/128 combined gate, the 79/79 history gate, the 61/61 standalone divider, and the
Newton divide unit's 260,000/260,000 battery (not the divide the canonical model uses). The
reduced-vocabulary vanilla carrier (25/25 per dtype) is in `VANILLA_MINPARAM_QWEN2.md`. The
earlier cell texts (11-21 to 11-24) are in this file's git history.

## Footnotes added 2026-12-05 † *\[draft — AI-written, pending review\]*

[^og]: `REBUILD_05B_ORDER_GAPS.md` §1–5 (merged 2026-12-05). `ogmul-mul-order-free` and
    `ogmul-npz-provenance` PROVEN. The certified interval forward gains three sound lemmas (UNI,
    CLR, HULL); `mul_wrap`, `mul_0`, `div_1` and `if_var_0` (except one memory read) now certify.
    The memory-CAM latest-wins read (`chained`, the STK reads of the function programs): the
    summation-order freedom of the L9 spline alone moves a key score by about ±250 nats, against
    about 100 nats of recency at gap 105; closing it needs v5's exact phase codes or eviction.
    Gates on a7339143: 464/464, 5,200/5,200, edge 20,402/20,402, corpus88 88/88, I/O 5/5 + 5/5 +
    2/2, literal-loop set 12/12, corpus 1,096 lean 1,053/1,053 + 35/35, self-host one-liner exact.
    `memkey` stays a research opt-in. Integration (2026-12-05): `build(version=4, fixes=('mul',))`
    re-built on the merged builder, sha a7339143 reproduces.
[^v5]: `REBUILD_05B_V5_UNBOUNDED.md` §1–8 (v5c `b64acf40`), §10 (v5h `04b4999c`), §11 (v5i
    `b5c793ba`: mid-run input without re-prefill; asm 5/5 incl. the READ request, C stdin 6/6 incl.
    `interactive`, argv 1/1; no separate proof for the L0 g0 veto). Selector bank on v5c PROVEN
    N < 12,582,912 (`05b-v5-selbank-00..11of16`), REFUTED from 12,917,856; v5h
    `05b-v5hio-selbank-*` PROVEN 16/16, readouts 8/8, memcam PROVEN. Self-host on v5f+io / v5h:
    §10.6, §11.1. Rebasing past 2^24 is measured but needs an owner ruling (host-side RoPE
    application). Eviction invariant: runtime monitor, not machine-checked. Still open (§11.4): the
    1,024-row input limit; Doom (tool mode on v5 not wired). The v5i C print set and the 2-block
    self-host row are unfilled in the source doc. See the hash caveat at the top.
[^fub]: `FRAMES_UNBOUNDED_EVICTION.md` (merged 2026-12-05): fingerprints fp64 `a0edd29c`, fp32
    `514959f5` (+ I/O builds); U1–U5 PROVEN 6/6 (`fub-*-unbounded-check`); 1,096 corpus with
    eviction 1096/1096 per build; 88/88 at start rows 2^24−3,000, 2^31+5, 2^40+7; long runs 3/3
    exact (10,749,621 tokens each); mutants caught; speculation + eviction 8/8 == plain per build.
    Doom on frames: blocked by the frame codec (16-bit instruction index, missing opcodes), not the
    cache. Integration check 2026-12-05 (CPU): all 14 frame fingerprints reproduce on the merged
    code; corpus 1,096 shard 1/16 unbounded + eviction 69/69 per build; fp64 `check_unbounded` PROVEN.
[^shl1]: `SELFHOST_LEVELS.md` §2: one-liner / if-else / loop; code **and data** equal to
    compiler32 (source fed without the NUL byte, §4.1); runtime under the sound windowed
    verifier, frames under sound chunked verify with on-the-fly token comparison.
[^shl2]: `SELFHOST_LEVELS.md` §2, §3.1. Every step verified under the sound rule (4 chained
    segments). The plain package OOMs on the 38 KB stdin read (§4.2). The earlier "20.93M-step
    chain" (TRANSPILER_M5) used a research verify cell with draft-injected memory reads (§4).
    fp64 frames L2: every token exact through 210,000,000 tokens (6,000,000 steps) when the run was
    killed by the ~2026-11-26 reboot; fp32 frames L2 fails at the 2^24-position limit by design.
[^shl3]: C1 parsed from the machine's own stdout; C1 compiles the 3 programs, and C1 compiles
    its own source (22.46M steps) to C2 == C1; C2 compiles the 3 programs. Host roles: stdlib
    text append, loader (imm decode, syscall argc fold, slot scaling, start stub, relocation),
    listing parse, I/O boundary. Frames: not possible without the host linker. fp32 L3b: 4 of 5
    segments verified, the last killed by the reboot at 4,512,200 accepted steps; no C2.
[^shl5]: `SELFHOST_LEVELS.md` §6: own-forward emulator = L5a (mechanism, integer). L5b needs
    soft-float plus a named library's `exp` (torch and numpy disagree on 110 / 7,884 of 20,000
    arguments in fp64 / fp32); not built.
[^sh05l]: `SELFHOST_05B_LEVELS.md` §0–§6 (v3 e7aad237, v3+io cffb9405) and the 0.5B column of
    `SELFHOST_LEVELS.md`. Host assists: code paging, frame-selection compaction, input section in
    the prompt, READ requests answered with the next stdin block, listing parse, loader, sound
    speculation. Memory-I/O variant: `SELFHOST_05B.md` §5 (v2-reach `a822f1a4`).
[^spec05b]: `SPEC_05B_EVERYWHERE.md` §5, §6, §8 (v2, v3, v3+v4b; contended GPUs).
[^tfu]: `TRAIN_FOLLOWUPS.md` §1–3 (v4 SGD basin; 0.5B unit-wise from random; fp32 rung 1).
