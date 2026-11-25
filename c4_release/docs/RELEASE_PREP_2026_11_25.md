# RELEASE_PREP_2026_11_25 — local release packages for the three canonical models

*[draft — AI-written, pending review]*

Branch `release/prep-2026-11-25` (off `minflop-canonical` 1053c4ca; merges
`release/llmvm-qwen05b` 906e88d1 and `release/llmvm-fp32` 218b8934). **Nothing was
uploaded or pushed. No Hugging Face or GitHub call was made.** Each package directory
has an `UPLOAD_CHECKLIST.md` with the exact commands for the owner to run. No stored
weight changed.

| package (local dir) | HF repo | state | upload decision |
|---|---|---|---|
| `hf_release/llmvm-qwen2.5-0.5b` (v2, `8306321d…`) | `llmvm-qwen2.5-0.5b` | release-ready locally: clean-copy smoke 5/5 + example + battery 11/11 + deterministic rebuild PASS; GPU slow suite (battery + 88 sample) PASS | owner |
| `hf_release/c4-vm-minflop` (v1, the uploaded one) | `llmvm-fp64` | unchanged; tests pass; card has 2 stale claims (§3) | keep, or replace by v2 |
| `hf_release/c4-vm-minflop-v2` (SP/BP wrap) | `llmvm-fp64` (proposed swap) | release-ready locally; every published v1 result re-run on v2 passes except 3 still queued (depth-3 self-emu, own-forward `array`, `ADJ -1; JMP 0` long run) | owner (swap) |
| `hf_release/c4-vm-minflop-fp32` | `llmvm-fp32` | release-ready locally: memory wording re-vendored, clean-copy tests 5/5 PASS | owner |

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
* **Final tree against the tested tree.** `diff -rq` between each final package and its
  clean copy shows only documentation files: README, CHANGELOG, SHA256SUMS,
  UPLOAD_CHECKLIST, the v2 re-gate list, the 0.5B `test_slow.py` docstring, and the
  removed `push.sh`.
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

| queue job | what | result |
|---|---|---|
| `rp-05b-smoke-cpu` | `tests/test_smoke.py` + `example.py`, CPU | **PASS**: 5 passed (416 s); example exit 42, exact (241 s) |
| `rp-05b-build-determinism-r2` | `tools/build_weights.py` v2 and `--version 1` from a clean copy, compared with the manifests and the shipped `.npz` | sha256 `8306321d…` / `5bccf8bb…`, non-zeros, channels and **every sparse array equal**. The job printed REFUTED only because `build_manifest.v1.json` (written before versioning) has no `version` key; that field was compared and is absent, nothing else differs. Builds: 47 s / 44 s, RSS 3.96 GB |
| `rp-05b-battery-cpu` | `tests/test_slow.py -k battery`, CPU | **PASS**: 11/11 programs exact (2,137 s) |
| `rp-05b-slow-gpu` | `tests/test_slow.py` (battery + 88-program sample through the literal loop), GPU | **PASS**: 2 passed, 7,422 s. pytest's `-q` hid the corpus test's print, so the skip count was not captured; skipped programs would not fail the test. On 2026-11-24 the same code and weights reported 88 passed, 0 skipped |

The first `rp-05b-build-determinism` attempt failed because `tools/build_weights.py`
records `--out` relative to the package directory, so an `--out` outside the package
raises `ValueError`. This is a small package-tool limitation and was left unchanged, so
the tested code equals the shipped code. Write the export inside the package.

Hygiene: 32 uploaded files, 3.44 MB; largest `weights/llmvm_qwen05b.sparse.npz` 1,671,065 B and `weights/v1/…v1.sparse.npz` 1,516,235 B. Pattern hits: none; the only hit was the example namespace in the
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

**v1, unchanged.** Clean-copy tests: `rp-fp64v1-tests-r2` **PASS**: corpus sample 88/88 (26 s), `tests/test_selfemu.py` default stages, `example.py` (on-machine compile + run). The first attempt (`rp-fp64v1-tests`) failed on `example.py` because of a harness bug (a script's directory was not on `sys.path`); the harness was fixed and the job re-run. Hygiene: 35 files, 0.64 MB, no pattern hits. A `SHA256SUMS` was added to the directory; nothing else changed.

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

| v1 card result | v2 evidence | verdict |
|---|---|---|
| corpus sample 88/88 | `rp-fp64v2-tests` (clean copy) | **pass** |
| full corpus 1,096/1,096 exit + stdout | `fp64h-corpus-perstep-s0..s3` | **pass** (274 ×4) |
| per-step trace 84,908 steps | same jobs: 18,875 + 20,292 + 24,739 + 21,002 = 84,908 steps, every step raw-equal, memory cells equal | **pass** |
| on-machine compiler == host | `fp64h-selfhost-{oneliner,ifelse,loop}` | **pass** 3/3 |
| self-emulation depth 2 + 5 ALU programs (machine) | `fp64h-selfemu-d2`, `rp-fp64v2-tests` | **pass** (14,716 steps, identical to v1) |
| self-emulation depth 3 on the machine | `fp64h-selfemu-d3` | **queued** (other agent's job, timeout 21,600 s) |
| own-forward self-emulation: straightline, branch, cmpmix, callchain, divide | `rp-fp64v2-ownforward-*` | **pass** 5/5 |
| own-forward: array | `rp-fp64v2-ownforward-array` | **queued** (8,817 s on v1) |
| Doom to title + HALT | `fp64h-doom-boot-halt`: 97,552,051 steps all accepted, halt verified, title sha `2e883404…` | **pass** (stronger: one continuous verified run rather than 47 segments; driver-side shim as before) |
| Doom 1M plain `step()` | not re-run as a plain loop; those steps are checked in the run above | covered by verification, not by a plain loop |
| `example.py` (`chat()`, on-machine compile) | `rp-fp64v2-example` | **pass** |
| speed | FIX_FP64_HORIZON §2: fib(12) 238 vs 238 steps/s back to back | equal |
| step theorem | `fp64h-op-fp64-*` 36/36, `fp64h-units-fp64`, `fp64h-step-selftest` 7/7 mutants, `fp64h-compose-v2` | **PROVEN**, no step bound (fetch/CAM bounded-exhaustive) |
| (new) `ADJ -1; JMP 0` long run | `fp64h-x4-long-v2` | **queued** |

Hygiene: 37 uploaded files, 0.67 MB, no pattern hits. The `detail` text in `tests/v2_regate_2026_11_24.txt` had absolute paths stripped.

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

Tests from the clean copy: `rp-fp32-tests` **PASS** 5/5: corpus sample 88/88 (311 s), self-emulation A+C (18 s), self-host one-liner bytecode == host (1,217 s), `example.py`, `tools/census.py` (2,418 unrolled / 332 stored / 26 distinct; 39-op 2,498 / 412, matching the card). Hygiene: 37 uploaded files, 0.70 MB, no pattern hits.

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

## 6. What remains (and why)

* **Queued jobs not finished at hand-off.** `fp64h-selfemu-d3` and `fp64h-x4-long-v2`
  (fix branch) and `rp-fp64v2-ownforward-array`. The queue is shared and ran 14 long
  jobs at load ~100. The v2 card says "queued" for these three rows. When they land:
  1. update the rows;
  2. re-run `analysis/release_prep/make_v2_regate_list.py
     hf_release/c4-vm-minflop-v2/tests/v2_regate_2026_11_24.txt`;
  3. re-run `write_sha256sums.py` on the package.
* **0.5B speculation on v2** (the rowblock/S re-gate) and **0.5B literal-loop 1,096 on
  v2** were not run. The card labels both as v1-only.
* **HF repos.** According to `hf_release/README.md`, `llmvm-qwen2.5-0.5b` holds a
  placeholder. Its checklist lists the remote files and offers `--delete "*"` to mirror
  the directory exactly.
* **No LICENSE file is added.** Cards carry `license: mit` metadata and a License
  section. A LICENSE file would carry the owner's name as copyright holder, which is the
  owner's call.
* **Owner decisions.** All uploads, and the fp64 v1 → v2 swap.
