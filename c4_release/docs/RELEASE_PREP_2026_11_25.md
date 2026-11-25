# RELEASE_PREP_2026_11_25 — local release packages for the three canonical models

*[draft — AI-written, pending review]*

Branch `release/prep-2026-11-25` (off `minflop-canonical` 1053c4ca; merges
`release/llmvm-qwen05b` 906e88d1 and `release/llmvm-fp32` 218b8934). **Nothing was
uploaded or pushed. No Hugging Face or GitHub call was made.** Each package directory
has an `UPLOAD_CHECKLIST.md` with the exact commands for the owner to run. No stored
weight changed.

| package (local dir) | HF repo | state | upload decision |
|---|---|---|---|
| `hf_release/llmvm-qwen2.5-0.5b` (v2, `8306321d…`) | `llmvm-qwen2.5-0.5b` | STATE_05B | owner |
| `hf_release/c4-vm-minflop` (v1, the uploaded one) | `llmvm-fp64` | unchanged; tests pass; card has 2 stale claims (§3) | keep, or replace by v2 |
| `hf_release/c4-vm-minflop-v2` (SP/BP wrap) | `llmvm-fp64` (proposed swap) | STATE_V2 | owner (swap) |
| `hf_release/c4-vm-minflop-fp32` | `llmvm-fp32` | STATE_FP32 | owner |

## 1. Method (same for every package)

* **Clean copy.** Each package directory was exported with `git archive` at 8e2b8dbd (the
  commit with all code changes; later commits change only cards, checklists, the 0.5B
  `test_slow.py` docstring and `SHA256SUMS`) to
  `~/c4_runs/release_prep/clean_8e2b8dbd/`.
* **Isolated interpreter** (`analysis/release_prep/run_pkg_tests.py`).
  * A fresh venv whose only extra path is the base site-packages, added without
    processing its `.pth` files, so the repo's editable install (`src`, `neural_vm`,
    `bundler`) is invisible.
  * `PYTHONPATH` unset, user site off, cwd = the package directory.
  * After every step, each imported module's file must lie under the package, the stdlib
    or site-packages.
  * Negative control: a script that imports `src/compiler32.py` from the repo is
    REFUTED.
* **Where tests ran.** All package tests ran as proof-queue TEST jobs, ids below.
* **Hygiene** (`analysis/release_prep/scan_pkg.py`). Every file was scanned for absolute
  paths (`/home/…`, `/tmp/…`, worktree paths), the owner's name, handle and e-mail, HF,
  GitHub, OpenAI and AWS token shapes, private keys, secret assignments and IPv4
  addresses. `.npz` files were scanned as member names plus raw bytes.
* **Checksums.** `analysis/release_prep/write_sha256sums.py` writes `SHA256SUMS` in each
  package: the sha256 of exactly the files the checklist uploads.
* **Uploads.** `UPLOAD_CHECKLIST.md` in each package gives the exact `huggingface-cli`
  commands. **None of them were run.**

## 2. llmvm-qwen2.5-0.5b (v2)

What changed in the package on this branch:
* **Card rewritten.**
  * v2 changes;
  * an evaluation table in which every number names its source;
  * proofs on v2;
  * which results exist only for v1;
  * three ways to run: the stock loop, the lean runner, speculation;
  * limits: 32,768 window without compaction, the [11,956, 12,070]-token age frontier,
    the adversarial-order divide counterexample, ulp fragility, no I/O;
  * license.
* **Removed:** `push.sh`.
* **`tests/test_slow.py`:** docstring corrected. It claimed the battery covers
  compares, bitwise, shifts and DIV/MOD; the 11 programs have none of them. Test code is
  unchanged.
* **New evidence files:** `analysis/release_prep/evidence_05b_v2/`. These are the
  long-run results copied from `~/c4_runs`; one of them post-dates REBUILD_05B_V2's
  "still running".

Tests from the clean copy:

T05B

Hygiene: FILES05B. Pattern hits: none; the only hit was the example namespace in the
removed `push.sh`.

**Card claims corrected because they could not be traced:**
* "1,096 sample through this package's literal loop (v2): 234 programs, all exact". The
  real figure is 338 runs of 176 distinct programs; the sample was stopped early.
* "every program's token stream reproduced", which at the time had 2 of the 8
  beyond-window programs unfinished. The evidence files now show 8/8.
* "the divide is exact … under any summation order". Only the layer-2 setup is; the
  posfirst/negfirst counterexample is on v2.
* "proven limit of the recency term". The limit is measured; it is bracketed by proofs
  on both sides.
* "The model has not run any program longer than its context window". It has, with
  research compaction, up to 292,916 tokens.
* "Instruction fetch exercised up to 256 instructions". Replaced by the fetch proof plus
  the `compile_c` limit.

**Still v1-only (labelled as such in the card):**
* the 1,096 corpus through the literal loop;
* all speculation numbers;
* the plain-loop speed figures;
* the A5 ulp-basin measurement;
* the MUL/SHL/SHR single-step batteries. MUL/SHL/SHR have no unit proof, and no package
  test or corpus program uses shifts or bitwise operators.

## 3. llmvm-fp64: shipped v1 (`c4-vm-minflop`) and proposed v2 (`c4-vm-minflop-v2`)

**v1, unchanged.** Clean-copy tests: TV1. Hygiene: FILESV1.

Two claims in the uploaded v1 card are not supported by the current record:
* "567 nonzero weights by the strict count". The census (STATUS_MAP F1, queue
  `minparam-census`) is 217 stored / 444 unrolled, 21 distinct values.
* The speculation table: 13,777 / 224–501K / up to 1.44M / 140–346K. Those figures were
  measured under the acceptance rule that took memory reads and seam registers from the
  draft, which was found unsound on 2026-11-23. The sound-rule figures are in
  `SPECULATION_ALL_MODELS.md`.

The v1 card was not edited, because it is the uploaded artifact. Both claims are
corrected in the v2 card.

**v2.** Changes on this branch:
* the card's "Version 2" section restated: what is proven, and what stays
  bounded-exhaustive (fetch, CAM);
* a version-1 vs version-2 results table covering every result the v1 card publishes;
* census corrected; speculation numbers replaced by the sound-rule ones;
* license section;
* new files `CHANGELOG.md` and `tests/v2_regate_2026_11_24.txt` (the queue verdicts).

v2 against every published v1 result:

TV2

Hygiene: FILESV2.

**Proposed swap.** `UPLOAD_CHECKLIST.md` in `c4-vm-minflop-v2`:
1. tag the remote `v1`;
2. upload v2 over it (every v1 path exists in v2);
3. tag `v2`.

Locally this is a directory rename. Owner decision.

## 4. llmvm-fp32 (`c4-vm-minflop-fp32`)

* **Re-vendor.** `tools/vendor.py` was run against this branch's research tree, which
  contains the merged fix/fp64-horizon-and-wording. Only `cells.py` and `vm_runtime.py`
  change, and they now equal the fp64 v2 copies byte for byte: the memory-wording
  docstrings and comments, no code change.
* **Card refresh.**
  * full corpus 1,096/1,096 and the per-step trace;
  * self-host: one-liner + if/else;
  * self-emulation depth 2 (depth 3 only in the research harness);
  * own-forward 7/7;
  * Doom 100K prefix;
  * memory-semantics section;
  * speed;
  * sound-rule speculation numbers.
* **Removed:** `push.sh`. It ran `hf repo create` **without `--private`**, which creates a
  public repo when none exists.

Tests from the clean copy: TFP32. Hygiene: FILESFP32.

Not carried over from the 2026-11-23 card patch:
* the loop self-host figure (76,657 steps, FEATURE_MATRIX), which has no queue verdict;
* the matrix's if/else step count (45,219), which disagrees with the queue verdict
  (67,092). The card uses the queue figure.

## 5. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

* **Hugging Face (private) row.**
  * 0.5B: "v2 package release-ready locally (`release/prep-2026-11-25`): clean-copy
    smoke + example PASS, deterministic rebuild of v2 and v1 PASS, SHA256SUMS, upload
    checklist; NOT uploaded."
  * fp64: "uploaded v1; v2 (SP/BP wrap) release-ready as the proposed next revision;
    v2 reproduces every published v1 result (`docs/RELEASE_PREP_2026_11_25.md` §3)."
  * fp32: "release-ready locally, memory wording re-vendored, clean-copy tests PASS;
    NOT uploaded."
* **0.5B Corpus row.** Append: "v2 (8306321d): lean runner 1,096/1,096 (1,082 plain +
  14 compaction); the literal-loop 1,096 run is v1."
* **STATUS_MAP Q16 / F18 / S17.** Point to this doc and the per-package
  `UPLOAD_CHECKLIST.md`.
* **fp64 Parameters row.** Note that the uploaded v1 card's "567" is stale.
