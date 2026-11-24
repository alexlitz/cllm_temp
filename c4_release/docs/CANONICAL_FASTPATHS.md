# Fast paths on the three canonical models

*[draft — AI-written, pending review]*

Branch `perf/canonical-fastpaths` (off `minflop-canonical` `9b9c9469`, with `minflop-canonical` `8889f499` merged in for the context-compaction loop), 2026-11-23.
Scope: `llmvm-fp64`, `llmvm-fp32`, `llmvm-qwen2.5-0.5b`. Every speed technique built on
earlier substrates is listed with its status on each of the three. No stored weight and no
package default path was changed; everything new is an opt-in runner
(`c4_min/fast_qwen05b.py`).

**All timings in this document were taken on a heavily loaded machine** (64 logical CPUs,
load average 47–182 during the session; 2× 24 GB GPUs, both at 100 % utilisation and
17–24 GB used by other jobs for nearly all of it). They are labelled *contended*. No quiet
GPU became available. Ratios between a plain and a fast run taken minutes apart on the same
device are more reliable than the absolute rates. Nothing here is a projection: every rate
is tokens (or steps) produced divided by wall time of a run that finished.

## 1. Technique × model

Status words: **measured** (implemented, gated, timed) · **exists** (implemented and gated
before this work; numbers cited, not re-run) · **not ported** · **n/a** (with the reason).

| technique | llmvm-fp64 | llmvm-fp32 | llmvm-qwen2.5-0.5b |
|---|---|---|---|
| Sparse / non-zero-support execution (never densify) | n/a — 217 stored weights; the runtime evaluates the cells directly | n/a — 332 stored weights | **measured (new)**: `LeanVM` runs from the 1.5 MB sparse file, 0.64–1.2 GB RSS, dense model never built. CPU 1 thread: 70 tok/s vs 3.0 plain on the same programs (23×). Full 1,096 corpus token-exact on lean paths (1,082 uncompacted, 14 with compaction; §3a) |
| KV-cache incremental decode | n/a — no token stream | n/a | **exists** in the plain loop (`run_ar`). New runner keeps its own preallocated cache holding only the K/V dimensions that can be non-zero (§3) — **measured** |
| Batched execution across programs | **exists**: tier-2 core, B up to 65,536. Lock-step batching of the shipped `step()` is a measured negative (496 → 81 steps/s at B=256, CPU) | **exists**: tier-2 core; shipped `step()` negative (43 → 20 steps/s) | **measured (new)**: `LaneStepper`, per-lane positions so programs of different prompt length share a batch. CPU 11 lanes 190–208 tok/s on one thread; GPU 22 lanes 810–910 tok/s on equal-length batches. Validators previously batched ≤ 4 equal-length prompts, unmeasured |
| Sorted / integer-CAM memory reads | **exists** in the shipped runtime (exact lookup checked equal to the softmax cell) and as the tier-2 bounded write-log | **exists**, same | n/a — memory reads ARE attention over emitted MEM rows; a host lookup would supply a host-computed value (forbidden). The exact analogue, attention restricted to non-zero key dimensions, is in the new runner |
| Fused attention / fused emit / megakernel | **exists**: the tier-2 core is one fused step function | **exists**, same core | **partly (new, measured)**: q/k/v applied as one stacked map, gate/up as one, dead heads and dead MLP units dropped, vocabulary scored over its 309 distinct rows. A single hand-fused kernel is **not ported** |
| CUDA graphs | **exists**: verify step replayed, up to 1.44M accepted steps/s verify-only | **exists**: 660K verify-only | **measured (new)**: one token for all lanes is a static sync-free graph; 5.3–5.9 ms per token at B=1 vs 40 ms plain (25.0 → 170 tok/s on the same GPU, same programs) |
| `torch.compile` | not ported (graph replay already removes the dispatch cost in tier-2) | not ported | **measured, no gain**: GPU, `--graph --compile` (Inductor/Triton kernels captured in the CUDA graph) 3/3 programs token-exact, 5.9–6.5 ms per token (GPU 1) vs 5.3–5.9 ms graph-only (GPU 0, earlier; both GPUs shared), plus 84–95 s of compilation per new KV capacity. Needs `LIBRARY_PATH` pointing at a `libgcc_s.so` symlink (the host lacks the dev link). CPU Inductor segfaults on this host (gcc 16.1, torch 2.7) |
| Speculate-and-verify (reference VM drafts, model verifies every accepted step) | **exists**: 140–346K accepted steps/s end to end, 1096/1096 per-step | **exists**: up to 252K end to end, 1096/1096 per-step | **exists (other agent, `perf/vm-specdecode` `8dd6e4a4`)**: teacher-forced verify, 88/88 at batch 1 × chunk 512, 41–44 accepted steps/s (1,454–1,545 tok/s) on a shared GPU; larger batch × chunk shapes flip DIV/MOD verdicts (82/88, 77/88), so only the gated shape is usable. Not combined with the new runner |
| Pipelined verify (draft and verify overlapped) | **not ported**: end-to-end is bound by the single Python draft (21.6 s draft vs 1.56 s verify in the 65,536-lane run) | **not ported**, same | **not ported** |
| Step-fold (DRAWPATCH-style superinstructions) | n/a under the release rule — it adds opcodes, i.e. changes the stored model and the ISA; Doom-specific work is owned elsewhere | n/a, same | n/a, same |
| Context compaction (long runs) | n/a — no context | n/a | **measured (ported to the lean runner)**: `--stage longrun` drives the landed loop (`autonomous_longrun.run_longrun`, `8889f499`) unchanged with the lean forward. Forced every 20 frames: corpus88 **88/88**, 130,218 tokens, 148 compactions. 1,096-corpus programs longer than the 32,768 window (8, 42K–293K tokens): **8/8 exact**, 1,030,408 tokens, 29,440 steps, 151 compactions. `loop_mix` n=60 (100,066 tokens): **exact**, 12 compactions, max context 8,969 (same as the plain run), 3,615 s on one contended CPU thread (27.7 tok/s) vs 6,805 s plain on a shared GPU. Host-side frame selection (see AUTONOMOUS_VM_LONGRUN.md) |
| fp16 / bf16 / quantised execution | n/a — one 32-bit value per float64 needs the 53-bit mantissa | n/a — float32 half-limbs need the 24-bit mantissa | **measured negative**: bfloat16 4/11 battery programs, float16 0/11. float64 passes 11/11 but is slower (9.4 vs 38.6 tok/s, dense CPU lanes) |
| Per-opcode gather / activation-conditional sparsity (d3200 levers) | n/a | n/a | **not ported**: MLP gates are smooth SiLU, so skipping a unit for an "inactive" opcode drops a small non-zero term; needs its own exactness gate |
| Many independent processes | **exists**: digest-linked segments (Doom title, 47 processes) | serial only | **measured**: 8 single-thread CPU processes ran the 88 gate at 193 tok/s aggregate |

## 2. Measured rates

### llmvm-qwen2.5-0.5b (35 tokens per VM step)

"Exact" = every emitted token equals the reference trace serialised with the validator's
own frame function (PC, AX, SP, BP, STK, MEM marker/address/value, END for every step,
then HALT). All rows are genuine autoregressive generation: the next input token is the
runner's own argmax.

| path | device | lanes | tokens/s | steps/s | gate | note |
|---|---|---|---|---|---|---|
| plain `run_ar` (package default) | CPU, 1 thread | 1 | 3.0 | 0.086 | 3/3 streams identical to lean | 283 tokens in 94.2 s; RSS 3.3 GB; contended |
| plain `run_ar` | CPU, 8 threads | 1 | 2.9 | 0.082 | 5/5 identical | 565 tokens in 197.5 s; contended |
| lean (`--linear csr --attn compact --head dedup`) | CPU, 1 thread | 1 | 70 (same 283 tokens, 4.04 s); 76–80 on the 11-program battery | 2.0–2.3 | battery 11/11; **88/88, 3,718/3,718 steps, 130,218 tokens** | 8 processes ran the 88 gate at 44.8 tok/s each, 193 aggregate, RSS ≤ 0.66 GB each; contended |
| lean, steady state by context | CPU, 1 thread | 1 | 71.6 at 600 positions · 56.6 at 4,000 · 24.7 at 15,784 | 2.05 · 1.62 · 0.70 | timed tokens exact | 14.0 / 17.7 / 40.6 ms per token |
| lean lanes | CPU, 1 thread | 11 | 190–208 | 5.4–5.9 | battery 11/11 | 26 ms per 11-lane forward |
| lean lanes | CPU, 1 thread × 8 processes | 16 | 54.3–56.2 per process, **425 aggregate** (1,282,018 tokens in 3,019 s wall) | 12.1 aggregate | **1053/1053, 36,599 steps** | the 1,053 programs of the 1,096 corpus with ≤ 9,000 trace tokens; RSS ≤ 0.96 GB each; load average 148–182 |
| lean lanes + CUDA graph, growing capacity | GPU 1 | 8 | 109 · 75 · 57 · 47 · 22 per batch; 48.5 overall (500,970 tokens, 10,337 s) | | **29/35** (13,091/14,485 steps before first divergence) | the 35 programs with 9,000 < trace tokens and prompt + trace ≤ 32,768; GPU 1 at 100 % from other jobs. The 6 non-exact are discussed in §3a |
| lean + compaction (`--stage longrun`) | CPU, 1 thread × 4 processes | 1 | 26.5–30.9 per process | | **88/88** with compaction forced every 20 frames | prefill after each compaction is included in the time |
| lean + compaction, 9,000-token trigger | CPU, 1 thread × 5 processes | 1 | 26.2–42.2 per process | 0.75–1.2 | **8/8** 1,096 programs beyond the window, 1,030,408 tokens | rec_fib fib(8)–fib(12); the longest (293K tokens, 8,369 steps, 46 compactions) took 9,090 s |
| lean + compaction, `loop_mix` n=60 | CPU, 1 thread | 1 | 27.7 | 0.79 | exact, 100,066 tokens | plain HF loop + compaction: 6,805 s on a shared GPU (14.7 tok/s); lean CPU 3,615 s |
| plain `run_ar` | GPU 0 | 1 | 25.0 | 0.71 | 3/3 identical to lean, 3/3 equal reference | 6,338 tokens in 253.5 s; GPU at 25–49 % from other jobs, 21–24 GB used |
| lean eager (`--linear dense`) | GPU 0 | 1 | 34.7 | 0.99 | 3/3 | same programs, 182.7 s — eager GPU is dispatch-bound, little gain |
| lean lanes + CUDA graph | GPU 0 | 1 | **170** | **4.9** | 3/3 | same programs; 5.3–5.9 ms per token; GPU 31–100 % from other jobs |
| lean lanes + CUDA graph, fixed capacity | GPU 0 | 22 | 812–908 on the three short batches; **123 over the whole 88** | 3.5 overall | **88/88, 130,218 tokens** | 1,060 s total vs 2,955 s for the plain validator run on a shared GPU. The last batch (22 longest, 16K positions, lanes of unequal length) ran at 65 ms per forward and 31 % useful lane slots; GPU 100 % from other jobs |
| lean lanes + CUDA graph, growing capacity | GPU 0 | 22 | 772 · 1,957 · 1,706 on the three short batches (5.3–7.4 ms per forward) | | 66/66 | the fourth batch (22 longest) was not run: 2.9 GB did not become free on GPU 0 within 30 min. Rerun as 2 × 11 lanes (growing capacity): **22/22**, 107,402 tokens in 808 s (505 and 115 tok/s per batch) vs 1,031 s for the same 22 at fixed capacity; growing capacity over the whole 88: **88/88** |
| lean lanes + CUDA graph | GPU 0 | 88 | not run | | | 7.1 GB never became free on GPU 0 within 30 min (other jobs) |
| teacher-forced draft→verify (other agent) | GPU 0 | 1, chunk 512 | 1,454–1,545 accepted | 41–44 accepted | 88/88, streams equal the recorded AR | not autonomous generation: verifies a reference draft |

Precision experiment (lean dense, CPU, 11-program battery): float32 11/11 · float64 11/11 ·
bfloat16 4/11 · float16 0/11. The bfloat16/float16 failures also serve as the negative
control for the gate (it reports the first wrong token).

Linear-map kernel on CPU (11 lanes, battery): CSR 190 tok/s, dense sub-matrices 38.6 tok/s.
On GPU the dense form is used (sparse CUDA kernels are not graph-capturable).

### llmvm-fp64 and llmvm-fp32 (one machine step per instruction)

| path | fp64 | fp32 | source |
|---|---|---|---|
| plain shipped runtime, CPU 1 thread, today (contended, load 47–182) | 294 / 362 / 400 / 220 steps/s (arith / loop_sum_1000 / fib_15 / sort_20), output equal to the Python reference | 16.0 / 16.8 / 13.9 / 12.8 steps/s, same programs, all equal | `analysis/canonical_fastpaths/minparam_plain_cpu_2026_11_23.json` (`bench_cpu.py`) |
| same, quiet machine 2026-11-18 | 793–810 | 43.1–44.5 | `analysis/bench_variants/cpu_2026_11_18.json` |
| stock spec-decode harness, CPU, B=256 | 13,777 accepted steps/s | — | `docs/SPECDECODE_E2E_THROUGHPUT.md` |
| tier-2 sync-free core, shared GPU 1, graph replay | 1.44M verify-only; 140–346K end to end | 660K verify-only; 252K end to end | `analysis/specdecode/results_tier2_bench_*` (not re-run) |
| full 1,096 corpus through the tier-2 core | 1096/1096, 84,908/84,908 steps | 1096/1096, 84,908/84,908 | `results_tier2_corpus_*` (not re-run) |

Nothing new was built for the two min-param machines: every technique that applies was
already ported and gated (table in §1). What remains for them is the draft side — the
reference VM that feeds the verifier is one Python process and bounds the end-to-end rate.

## 3. What the 0.5B runner does, and what it does not

`c4_min/fast_qwen05b.py` loads the non-zero entries from the package's sparse export (the
file whose rebuilt state dict hashes to `5bccf8bb…`) and evaluates the stock Qwen2 forward
on them. Exact zeros are not multiplied:

* linear maps go through their non-zero entries (CSR) or the dense sub-matrix of their
  non-zero rows; q/k/v are one stacked map and so are gate/up (same per-row arithmetic);
* 81 of 336 query heads have a non-zero `o_proj` column; the others are not evaluated;
* 27,988 of 116,736 MLP units have a non-zero gate row, up row and down column;
* K and V are cached only in the dimensions that can be non-zero (RoPE pairs kept
  together), keys pre-multiplied by the scale `sdpa` applies each call;
* 151,628 vocabulary rows are bit-identical (they carry only the three anchor columns);
  one of them (the lowest id) is scored, with the 308 others, and the argmax is taken in
  token-id order.

Rule check. Inputs are token ids; the mask is causal; each lane's next token is its own
argmax; the reference VM is consulted only after generation. **Nothing is draft-trusted.**
Two things differ from the letter of the plain path and are stated here: (1) in the lane
runner a causal mask is expressed as "positions after this lane's current one are hidden"
over a fixed-capacity buffer, which is the default causal mask written for a preallocated
cache, not a custom one; (2) a lane that has halted keeps running until its batch is done
and its tokens after HALT are discarded.

The arithmetic is not bit-identical to the stock dense forward: summation order differs
wherever zeros were removed. This model is exact only at float32-ulp resolution
(`A5_CANONICAL_05B_BASIN.md`), so a configuration is trusted only where it was gated:

| configuration | gate passed |
|---|---|
| CPU, CSR, grouped attention (all 64 dims), B=1 | 88/88 |
| CPU, CSR, compact attention, B=1 | battery 11/11, 88/88; streams identical to plain `run_ar` on 3/3 (1 thread) and 5/5 (8 threads) |
| CPU, CSR, compact, lanes (11, 16) | battery 11/11; 1,096 corpus 1053/1053 (all programs ≤ 9,000 trace tokens) |
| CPU, CSR, compact, B=1, chunked prefill + compaction | corpus88 88/88 (forced every 20); 1,096 programs beyond 32,768 tokens 8/8 |
| CPU, dense sub-matrices, lanes 11 | battery 11/11 |
| GPU, dense, eager B=1 | 3/3 identical to plain GPU `run_ar` |
| GPU, dense, CUDA graph, B=1 / 8 / 22 | 3/3 · 29/35 (1,096 programs of 9K–32K tokens, 8 lanes; §3a) · 88/88 (fixed capacity) and 88/88 (growing: 66/66 at 22 lanes + 22/22 at 11) |
| GPU, dense, CUDA graph + `torch.compile`, B=1 | 3/3 |

Not gated: `--attn stock` beyond one 149-step program; `--head full` beyond the same
program; any other lane count; any GPU other than the RTX A5000s here.

## 3a. The full 1,096 corpus on the lean paths

| programs (by trace length) | path | result |
|---|---|---|
| 1,053 with ≤ 9,000 trace tokens | CPU lanes, 16 per batch, 8 processes | 1053/1053 token-exact |
| 35 with 9,000–32,768 tokens (prompt + trace) | GPU lanes + CUDA graph, 8 per batch | 29/35 token-exact |
| 8 beyond the 32,768-position window (42K–293K tokens) | lean + compaction (9,000-token trigger) | 8/8 |
| the 6 non-exact above, rerun | lean + compaction | 6/6 (144,696 tokens, 1–3 compactions each, ~52 tok/s per CPU process) |

So every one of the 1,096 programs produced its reference token stream on a lean path,
1,082 without compaction and 14 with it. The 6 uncompacted divergences are five copies of
`rec_fib(7)` (25,796 tokens, first wrong token 16,086, step 459, at absolute position
16,427) and `rec_fib_21: fib(6)` (15,716 tokens, first wrong token 15,596, step 445). They
diverge at **the same token** on lean CPU CSR at batch 1 (`q05b_lean_cpu_id727.json`,
`q05b_lean_cpu_id746.json`), lean GPU dense eager at batch 1 (id 727), and lean GPU
CUDA-graph lanes — three different summation orders — consistent with a model property (the END-anchored-park build was gated to
16k contexts; the previous build's wall was at ~12.5K). Plain package `run_ar` (stock HF forward, CPU 4 threads) on the same programs diverges
at **the same tokens** (727: 16,086; 746: 15,596; `q05b_plain_cpu_id727_16200tok.json`,
`q05b_plain_cpu_id746.json`, 3.7 and 4.3 tok/s): this is the canonical model's reach without
compaction, not a fast-path error. The lean paths agree with the plain path token for token
up to and including the divergence. The landed protocol (other agent, `agent-a7c54ce4…`) already routes
programs longer than 257 steps through compaction.

## 4. How to run

```bash
cd c4_release
# gate, CPU, one program at a time (default: csr / compact / dedup, 1 thread)
python c4_min/fast_qwen05b.py --set corpus88 --shard 0 8 --output out.json
# same, also run the package's plain loop on the N shortest programs and compare streams
python c4_min/fast_qwen05b.py --set battery --compare-plain 3
# lanes on CPU
python c4_min/fast_qwen05b.py --stage lanes --set corpus1096 --batch 16 --shard 0 8
# lanes on GPU with CUDA-graph replay (waits for free memory before allocating)
CUDA_VISIBLE_DEVICES=0 python c4_min/fast_qwen05b.py --stage lanes --set corpus88 \
    --batch 22 --device cuda:0 --linear dense --graph
# lean + context compaction: corpus programs beyond the window, or one long program
python c4_min/fast_qwen05b.py --stage longrun --set corpus1096            # prompt+trace > 32,768
python c4_min/fast_qwen05b.py --stage longrun --set corpus88 --min-total 0 --compact-every 20
python c4_min/fast_qwen05b.py --stage longrun --set battery --source loop_mix 60
# torch.compile inside the graph (GPU; needs a libgcc_s.so on LIBRARY_PATH on this host)
LIBRARY_PATH=/path/with/libgcc_s.so python c4_min/fast_qwen05b.py --stage lanes ... --graph --compile
# steady-state rate at given context lengths
python c4_min/fast_qwen05b.py --stage bench --set corpus88 --ids 450 --contexts 600 4000 16000
```

`--set` is `battery` (the builder's 11 programs), `corpus88` or `corpus1096`. Every run
prints and stores the exact count, first wrong token per failing program, load average and
an `nvidia-smi` snapshot at start and end. Reports: `analysis/canonical_fastpaths/*.json`.

fp64 / fp32 fast paths are unchanged: `analysis/specdecode/run_tier2.py`
(`selftest | bench | corpus`, `--mode eager|graph`), documented in
`SPECDECODE_E2E_THROUGHPUT.md`.

## 5. Not done

* Lean runner + draft→verify is not combined (the teacher-forced verifier lives on
  `perf/vm-specdecode`). Lean runner + compaction is combined, at batch 1 only (no lanes).
* No quiet-GPU timing. The graph path's per-token time (5.3–5.9 ms at B=1) was taken while
  other jobs held the GPU; the uncontended figure is unknown.
* Lanes of unequal length waste slots (31 % useful in the longest fixed-capacity batch;
  growing capacity cut that batch from 1,031 s to 808 s); there is no lane refill.
* Compaction runs at batch 1 only; lanes + compaction is not combined.
* An 88-lane GPU batch never got its 7.1 GB on the shared GPUs and was not run.
* CPU per-token time is dominated by PyTorch operator dispatch (about 1,700 small ops per
  token), not arithmetic; `torch.compile` could not be tried here and a hand-written kernel
  was not attempted because its float order would need its own gate.
* Pipelined / parallel drafting for the min-param tier-2 core.
* The package README still says "No draft-and-verify or other acceleration is included";
  the package was not edited.

## 6. Proposed replacement text for `FEATURE_MATRIX.md` acceleration rows

Columns: 0.5B · fp64 · fp32. Unchanged cells are marked "(keep)".

**Max full-ISA throughput** — 0.5B cell: `Plain loop: 25.0 tok/s (0.71 steps/s) GPU B=1, 3.0 tok/s CPU 1 thread (2026-11-23, contended). Opt-in lean runner (c4_min/fast_qwen05b.py, same weights, token-exact on the 88 sample): CPU 1 thread 70 tok/s (2.0 steps/s); GPU CUDA-graph 170 tok/s (4.9 steps/s) at B=1 and 812–908 tok/s at 22 lanes on equal-length batches; all contended. See CANONICAL_FASTPATHS.md` · fp64 (keep) · fp32 (keep).

**Acceleration: incremental decode** — 0.5B: `KV-cache token-by-token loop in the plain path. Lean runner: preallocated cache of the non-zero K/V dimensions only; 14.0 / 17.7 / 40.6 ms per token at 600 / 4,000 / 15,784 positions, CPU 1 thread, contended` · (keep) · (keep).

**Acceleration: memory reads** — 0.5B: `attention itself (a host lookup would be a host-computed value); the lean runner restricts that attention to non-zero key dimensions, exact on the gated sets` · (keep) · (keep).

**Acceleration: lane batching** — 0.5B: `measured 2026-11-23: per-lane-position lanes (different prompt lengths in one batch). CPU 16 lanes × 8 processes: 1,096 corpus programs with ≤ 9,000 trace tokens 1053/1053 token-exact, 425 tok/s aggregate; GPU CUDA-graph 22 lanes 772–1,957 tok/s on short batches, 88/88 token-exact over the 88 sample; 1,096 programs of 9,000–32,768 tokens 29/35 at 8 GPU lanes (the other 6 diverge at the same token on every lean configuration tried and pass under compaction); all contended` · (keep) · (keep).

**Acceleration: draft → verify** — 0.5B: `teacher-forced verify (perf/vm-specdecode): 88/88 at batch 1 × chunk 512, 41–44 accepted steps/s on a shared GPU; other batch × chunk shapes flip DIV/MOD verdicts. Not autonomous generation` · (keep) · (keep).

**Acceleration: CUDA graphs** — 0.5B: `measured 2026-11-23: one token for all lanes captured and replayed, host readback once per 35 tokens; 5.3–5.9 ms per token at B=1 (170 tok/s vs 25.0 plain on the same contended GPU); 88/88 token-exact at 22 lanes` · (keep) · (keep).

**Acceleration: sparse / gathered kernels** — 0.5B: `measured 2026-11-23: lean runner executes the 881,546 non-zero weights without building the dense model (RSS 0.64 GB CPU): 81/336 heads, 27,988/116,736 MLP units, 309 distinct vocabulary rows. CPU 1 thread 70 tok/s vs 3.0 plain (23×), 88/88 token-exact. bf16/fp16 fail (4/11, 0/11)` · (keep) · (keep).

**Acceleration: torch.compile** — 0.5B: `measured 2026-11-23, no gain: Inductor kernels inside the CUDA graph 3/3 token-exact, 5.9–6.5 ms vs 5.3–5.9 ms per token, 84–95 s compile per capacity` · fp64 / fp32: `not used (graph replay already removes dispatch)`.

**Acceleration: model-change folds** — all three: `none; not applicable under the release rule (a fold adds opcodes to the stored model)`.

**Acceleration: long runs** — 0.5B: `context compaction by frame selection (8889f499), also under the lean runner (fast_qwen05b.py --stage longrun): 100,066-token loop_mix exact in 3,615 s CPU 1 thread vs 6,805 s plain GPU; corpus88 with compaction forced 88/88; the 8 corpus programs beyond the 32,768 window (42K–293K tokens) 8/8 token-exact, 26–42 tok/s per CPU process; all contended` · (keep) · (keep).

**Speculation (draft→verify)** — 0.5B: same text as the draft → verify row · (keep) · (keep).
