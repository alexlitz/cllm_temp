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
not the weights. Nothing below is projected; the one ratio against a recorded earlier run is labelled.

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
* **1,096 corpus on every weight set, under speculation** (details §3): v2 1,082 uncompacted + 14
  with compaction = 1,096; v3 and v3+v4b need compaction only for the 8 programs beyond the 32,768
  window (see §3 for the long-lane rows still running at writing time).
* **Plain vs speculative, same weights, same machine state (measured):**
  * GPU B=1, 3 programs (5,183 tokens): package `run_ar` 18.6–22.8 tok/s; lean CUDA-graph one-token
    loop 283–318 tok/s; **spec 515–1,096 tok/s**; spec == package token for token 3/3 on every weight set.
  * CPU 1 thread, 8 corpus88 programs: plain lean 38–41 tok/s; **spec 120–144 tok/s (3.1–3.8×)**, 8/8
    identical on every weight set (load 130–150).
  * Self-host paged compile (one-liner, first 1,500 frames = 52,500 tokens, GPU): plain paged loop
    **1,584 s (33 tok/s)**, spec **35 s (1,498 tok/s)**, both exact (v3+v4b).
  * KV eviction (drop mode), corpus88 on CPU: plain evicting loop 29.3 tok/s, **spec + eviction 81.7
    tok/s**, 44/44 identical (first shard, v2).
* **Adversarial drafts reproduce plain decoding everywhere they were run**: 96/96 (program × A0–A7 ×
  engine) on v2 vs both the lean loop and the package `run_ar`; I/O-protocol attacks (wrong output
  byte, missing `</think>`, missing/early `TOOL_CALL`, spurious output, random) 5/5 programs × all
  kinds on the asm battery for all three I/O builds; eviction + speculation 24/24 per weight set;
  a mis-evicting mutant (`age70`) is still caught under speculation.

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

PENDING: §2–§9 are being filled from the result JSONs.
