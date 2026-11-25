# llmvm feature matrix: canonical models (refreshed 2026-11-25)

*\[draft — AI-written, pending review\]*

All three models are **32-bit**. Cells are short, and every number has a footnote naming the
committed doc, commit or queue verdict it comes from (`~/c4_runs/proof_queue/done/<id>.json`).
**IN PROGRESS** means an unmerged agent branch, and it quotes that branch's latest committed
numbers. *Derived* means arithmetic on measured numbers. "Spec" means speculate-and-verify:
a draft proposes, the model or machine checks every accepted token or step. Per-claim test and
proof status: `STATUS_MAP_2026_11_25.md`. One-page summary: `STATE_OF_LLMVM_2026_11_25.md`.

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
| Whole ISA | yes, except I/O. Opt-in I/O build IN PROGRESS [^io05] | yes. DIV/MOD unsigned [^sdiv] | yes. DIV/MOD unsigned [^sdiv] |
| DIV/MOD | radix-16 inside the frame. v2: 464/464 former failures, 5,200/5,200 fresh, edge set 20,402/20,402 [^v2] [^div05] | log-sink divide; DIV64 PROVEN for all v, d [^p64] | long division; U-DIV32 PROVEN [^p32] |
| Corpus, full 1,096 | **1,096/1,096**, every token (v1, package loop) [^c05]. v2: 1,082/1,088 uncompacted, rest with compaction [^v2] | **1,096/1,096**, per-step 84,908/84,908 (v1). v2: per-step 1,096/1,096 [^c64] | **1,096/1,096**, per-step 84,908/84,908 [^c64] |
| Context and memory reach | 32,768-token window. Live reads older than ~12K tokens fail (design limit, bracketed [11,956, 12,070]). Compaction beyond that [^age] | unbounded write log | same as fp64 |
| Self-host | IN PROGRESS: one-liner and if/else compiled on the machine exactly, with opt-in v2-reach weights and host code paging [^sh05] | **yes**: 20.93M-step chain; one-liner, if/else and loop bytecode equal the host's [^sh64] | **yes**: one-liner, if/else and loop equal the host's [^sh64] |
| Emulation A: own-forward | not built (branch has code, no results) [^emu05] | **7/7 gates**; emulator ≡ machine PROVEN (Z3, 29 ops) [^of] | **7/7 gates** (loopsum and divide ran on the pre-fix generator) [^of] |
| Emulation B: depth 2 | not built | **yes**: 14,716 steps [^d23] | **yes**: loop + 5 ALU programs [^d23] |
| Emulation C: depth 3 | not built | **yes**: exit 15, 1,437,850 steps [^d23] | **yes** under spec: exit 15, 1,437,850 steps [^d23] |
| Emulation D: host-embed | IN PROGRESS (code only) [^emu05] | no runnable carrier fits the named hosts. The carrier ran 14/14 inside Qwen2.5-0.5B, but the host's own outputs were destroyed [^embed] | same as fp64 |
| SGD-stable | **no**: about 10 one-ulp weight moves break it (v1). v2 also fails; a bounded-decode variant is IN PROGRESS [^sgd05] | research construction: 1,096/1,096, recovers from σ=1e-3. Not the shipped cells [^sgd] | IN PROGRESS: same construction, 1,096/1,096 [^sgd] |
| Doom | not reachable with the current memory representation (stops at 1,048 exact steps) [^sh05] | **boot→HALT, 97.55M steps in one process**, every step verified (fixed verifier). **E1M1, 12/12 frames**: re-run under the fixed verifier pending [^doom64] | IN PROGRESS: boot→HALT and E1M1 12/12 under spec [^doom32] |
| Browser demo | not built [^web] | `/doom/canonical/`: a JS port of the fp64 step verifies Doom; E1M1 12/12 and title HALT [^web] | not built |
| Proofs | v2: 145 PROVEN / 0 REFUTED. Per-trace order invariance PROVEN 11/11 (conditional, [^cif]). **Divide not order-invariant: REFUTED** [^p05] | composed step PROVEN for 524,285 steps (v1); **no step bound on v2** [^p64] | composed step PROVEN for every number of steps [^p32] |
| Fits inside | is the exact Qwen2.5-0.5B config | static census fit ProtGPT3-MSA (21M). The runnable carrier does not fit [^fit] | static fit APT3-275M. Carrier: same as fp64 [^fit] |
| Throughput, plain loop | GPU B=1: 19.3–25.0 tok/s (0.55–0.71 steps/s). CPU: 3.0 tok/s (v1) [^tp05] | 793–810 steps/s (CPU, 1 thread, idle host) [^bench] | 43.1–44.5 steps/s [^bench] |
| Throughput, fast paths (same weights) | lean runner, CPU: 70 tok/s. GPU graph: 170 tok/s. **Spec: 968 tok/s B=1; 6,569 tok/s (188 steps/s) at 64 lanes** (v1) [^tp05] | **sound pipelined spec, GPU: median 381K–511K accepted steps/s** [^spec] | 315K–406K accepted steps/s [^spec] |
| Self-host speed | IN PROGRESS: one-liner 1,627 s (9.55 steps/s, GPU) [^sh05] | plain: 19,815 steps in 59 s. Spec, CPU: 7.3K–11.0K steps/s [^shspeed] | plain: 463 s. Spec, CPU: 2.0K–2.6K steps/s [^shspeed] |
| Doom speed | n/a | boot→HALT: 1,150 s (4 workers), 1,885 s on the fixed-verifier re-run. E1M1: 129.6K steps/s, ≈280 s per frame (*derived*) [^doom64] | IN PROGRESS: E1M1 89.9K steps/s [^doom32] |
| Step anatomy | 35 tokens per step. Stock KV cache 24 KiB per token (*derived* from the config). The lean runner caches only non-zero K/V (511 floats per position) [^kv] | no token stream | same as fp64 |

## Acceleration (all opt-in; no package default changed unless stated)

| technique | 0.5B | fp64 | fp32 |
|---|---|---|---|
| Incremental decode | KV loop. Lean runner: a preallocated cache of the non-zero K/V only [^fast] | n/a | n/a |
| KV eviction | **exact** (dropped entries have fp32 weight 0; PROVEN). About 10× smaller cache at 31K positions, about 2× tok/s; 1,082/1,088 [^kv] | n/a | n/a |
| Memory reads | attention over emitted MEM rows. No host lookup | exact sorted/dict lookup. Latest-wins comes from the cell's code [^mem] | same as fp64 [^mem] |
| Sparse kernels | lean runner skips exact zeros (PROVEN on v2). 23× over plain on CPU [^fast] | n/a | n/a |
| Lane batching | 1,053/1,053 at 16 lanes × 8 processes, 425 tok/s [^fast] | `step()` lock-step is a negative result (496→81 steps/s); tier-2 lanes PROVEN [^spec] | same (43→20) |
| Draft → verify | greedy chunked verify. Equality with the plain loop is measured (88/88, 96/96 adversarial). GPU needs `--rowblock` (v1) [^tp05] | sound C0–C7 rule is the default. Pipelined verifier PROVEN (Lean) [^spec] | same as fp64 [^spec] |
| CUDA graphs | 170 tok/s at B=1 vs 25.0 plain [^fast] | in the spec rows above | same |
| `torch.compile` | no gain [^fast] | not used | not used |
| Long runs | compaction by frame selection: 8/8 programs beyond the window; a 100,066-token run exact [^fast] | Doom in one process (row above) | IN PROGRESS |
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
[^sdiv]: `DOOM_INDEFINITE_AND_SITE.md` §1.2: the package reference defines unsigned DIV/MOD.
    Doom's signed divide runs as a driver-side translated helper.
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
[^tp05]: `SPECULATION_ALL_MODELS.md` §1–2 (v1 5bccf8bb): package plain 19.3 tok/s on GPU B=1;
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
