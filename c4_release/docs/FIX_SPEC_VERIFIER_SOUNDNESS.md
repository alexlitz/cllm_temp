# Fixing the speculation-verifier soundness holes

*[draft — AI-written, pending review]*

Branch `fix/spec-verifier-soundness` (worktree `.claude/worktrees/spec-verifier-fix`, off
`minflop-canonical` 91ba847c, merged with dcbfee5c for the web demo). Counterexamples: the
prove-everything agent, branch `proof/complete-all-verify`, queue jobs `ca-verify-*-cex`.
Queue records: `~/c4_runs/proof_queue/done/svfix-*.json`. TEST = a fixed test set (not a
proof); a row is PROVEN only where its queue verdict says so and its method is a proof.

## 1. The holes and the fixes

| # | counterexample (job) | what was wrong | fix | regression (queue job, verdict) |
|---|---|---|---|---|
| 1 | `ca-verify-pipe-label-cex` | `pipelined_tier2.Packer.pack` took the chunk index from the draft's label, so chunk 0 re-sent at position 1 with label 0 passed C0 (boot) instead of C0′. Serial and python modes accepted 1,035 steps of a 987-step program. | `Packer` counts chunks itself (`first_c`, `stride`; packer w of W sees w, w+W, …) and ignores the label (the proof agent's fix cd336041; it is also on minflop-canonical via the proof/complete-all merge 66b60be1, and this branch's patch was identical, so the merge has no duplicate code; only the regression test is new here). | `soundness_regress/label_replay.py`: replay rejected in all 3 modes (`C0_boot`, 48 accepted), honest 987/987 halted_verified in all 3 modes, pre-fix e825890a still accepts (control). `svfix-cex-pipe-label` PASS |
| 1b | `ca-verify-io-stdout-cex` (found by the proof agent while this ran) | `io_hybrid.run_io` returned the executor's whole stdout, including output of I/O steps that were never accepted. | return only the stdout of accepted I/O steps (proof agent's fix 4a2a752c; also on minflop-canonical via 66b60be1, identical; only the regression test is new here). | `soundness_regress/io_stdout.py`: tampered run returns `0\n1\n` (pre-fix: `0\n1\n3\n`). `svfix-cex-io-stdout` PASS |
| 2 | `ca-verify-e1m1-shortround-cex` | In `doom_verify.LaneVerifier.verify_round` every lane steps until t = lens[0]. In a round whose length is not a multiple of K, the last lane ran past its own segment end, and its stores went into `LayeredByteMem.own[i]`. C3 compared those stores with the draft delta D_i, so a draft that put them in D_i passed. The next round's base then held a store the serial machine had not made yet (LI read 7 where serial reads 0). | `LayeredByteMem.live[b] = t < lens[b]` is set before every lane step, and `write()` drops the store of a lane past its segment end. | `soundness_regress/short_round.py` (real classes, serial truth = `run_machine_bc.build` stepped): the attack is rejected in round 0 (`C3_seam_mem`); honest short rounds (n=11, then n=2) are accepted 13/13 and equal serial; with the mask disabled the attack is accepted and diverges at step 12 (control). `svfix-cex-shortround` PASS |
| 3 | `ca-verify-e1m1-fdext-cex` | The fd seam state was (fd, `basename(f.name)`, offset), and the next lane re-opened `WAD_DIR/basename`. A file opened as `sub/x` came back as `WAD_DIR/x`. | New `doom_verify.fd_path(f)`: the absolute path of the file the descriptor refers to (the `/proc/self/fd/N` link, else `realpath`). `fd_reopen` opens absolute names as they are and resolves bare names under WAD_DIR (older checkpoints). Used by `LaneVerifier`, `E1LaneVerifier`, `doom_draft.ext_state`, `e1m1_verify.draft_ext`; the checkpoint ext is `realpath(WAD_DIR/name)`. **Stated assumption:** opened files are not modified during a run. | `soundness_regress/fd_ext.py`: for `x`, `./x`, `sub/x`, `sub/../x`, `../y`, an absolute path and a symlink, in both verifiers, the next byte after the seam equals the serial file's, and the draft's ext equals the lane's; the pre-fix rule differs on `sub/x` (control). `svfix-cex-fdext` PASS |
| 4 | `ca-verify-e1m1-fromhex-cex` | `common.Host.after_output` decodes a frame-shaped line (≥100,000 bytes, 64-byte lowercase-hex prefix) with `bytes.fromhex(line.decode("ascii"))` and **raises** if the line is not valid hex, which aborts the serial run. `LiteHost` counted a frame and continued. | `LiteHost` keeps `hx`, the incremental fromhex state of the current line (`e1m1_verify.fromhex_step`: 0 = expecting the first digit of a pair, where ASCII whitespace 9–13 and 32 is allowed; 1 = expecting the second digit; 2 = invalid). `hx` is part of the seam state (8-tuple). `LiteHost` raises the same `ValueError` where Host does. `verify_round` turns any exception of a lane's I/O dispatch into `C4_io_abort` at that step, so that step and the rest of the lane are never accepted. A 7-tuple state is still accepted when the current line is entirely inside the prefix. | `soundness_regress/fromhex.py`: on 8 lines (the cex lines, whitespace-separated hex, uppercase, a non-ASCII byte, a space inside a pair, a short non-frame line), fed whole and across seams, LiteHost raises iff Host raises and otherwise counts the same frames. On fp64 lanes, a PUTCHAR `\n` completing an invalid frame line is rejected at that step (`C4_io_abort`, prefix 2); the valid line is accepted (frames 0 → 1). `svfix-cex-fromhex` PASS |
| 5 | `ca-verify-shim-resume-cex` | `bytecam.ByteCoherentCAM.bulk_load_pages` overlaid the checkpoint. `run_machine_bc --resume` (and `--seed-doom-step`) call it after `build()` has already stored the data image, so cells of data windows that are zero in the checkpoint kept stale values. | `bulk_load_pages` REPLACES the lane state: pages, cells and the key index are cleared in place first. The fp32 half-limb CAM also clears its pages. Done in both copies: `c4_min/doom_minparam/bytecam.py` and the vendored `analysis/speculation_all/doom/vendor/bytecam.py`. The serial continuous run (`run_machine_bc`, worktree doom-minparam) was **not touched**; its running process keeps its imported code. | `soundness_regress/shim_resume.py`, 4 CAM classes (fp64 + fp32 × both copies): the minimal cex now reads 0; 200 random dirty CAMs loaded == fresh loads (cells, keys, pages); real Doom data + the 41.5M checkpoint give 0 stale cells; the pre-fix overlay reads the stale 7 (control). `svfix-cex-shim-resume` PASS. **The proof agent measured 0 stale cells for that checkpoint with the pre-fix code too, so the recorded Doom runs did not hit this.** |

Also fixed: `analysis/speculation_all/doom/vendor/run_machine.py` had the package path
hard-coded to the removed worktree `speculation-all`, so `doom_verify.py --boot` could not
import the package from any other checkout. The path is now relative to the checkout.

## 2. The proof agent's soundness checks, re-run on the fixed code

| job | method | what | verdict |
|---|---|---|---|
| `svfix-shim-bulkload` | Z3 (AST-extracted from both fixed copies) | `bulk_load_pages` builds exactly cell == LE(bytes) for every window holding a nonzero byte, the key index is sorted, and dirty is False. The extractor now also accepts the reset head and records `resets_state=True` for both copies. The state after the reset is the fresh state, so for the fixed code the claim holds **from any prior CAM state** (it no longer needs a fresh CAM). `_compose == LE` by symbolic execution. | PROVEN |
| `svfix-pipe-exh` | EXH, 2^14 drafts | the proof agent's 14-lie draft family through the fixed Packer + Verifier + `verify_pack` on real fp64 lanes: every accepted row == serial, honest accepted in full | PROVEN (1,216 s) |
| `svfix-hostequiv-T{1P1,2P1,3P2,4P2}` | EXH | the proof agent's `host_equiv.py`, retargeted (`soundness_regress/host_equiv.py`). A1–A5 AST checks (A4 updated to the 8-tuple). **New F:** `fromhex_step` == `bytes.fromhex` on all 1,111,111 strings of length ≤ 6 over a 10-class alphabet, fed whole, bytewise, and split at every point. **E:** every event sequence of length ≤ 6 (17 events incl. SEAM) with the frame constants rewritten to (T, P): alpha(Host) == `LiteHost.state` (alpha now includes hx, computed with `bytes.fromhex` itself), READ results are equal, and LiteHost raises **exactly** where Host raises. The original excluded the raising sequences; this one has no exclusions. | PROVEN, all four configs (2,345–3,570 s each) |
| `svfix-hostequiv-neg` | TEST | the owed-dropping mutant is caught in every config | PASS |
| `svfix-pipe-adv-fp64` / `-fp32` | TEST | `adversarial_pipelined.py` (A0–A6, P7–P9 python + native, IO0–IO2) on the fixed code | PASS fp64 (353 s) and fp32 (1,022 s): every case cut at the recorded prefix/check |
| `ca-verify-pipe-lean`, `ca-verify-e1m1-lean-seam` | LEAN | abstract models (any F, G, draft); they do not depend on the code changed here, so they were not re-run | PROVEN (proof agent) |

## 3. Headline results, re-run with the fixed verifiers

The recorded runs used honest drafts. An honest draft never needs any of the holes, so
the expectation was that the same steps would be accepted. The queue re-runs below check that.

| result | recorded | re-run with the fixed verifier | job | stands? |
|---|---|---|---|---|
| fp64 Doom boot → HALT, one `doom_verify --boot` process | 97,552,051 steps, HALT verified, stdout sha `f2a03561…`, title line `2e883404…`, 129,457 lane I/O steps, 1,150 s (4 workers) | **97,552,051 steps, all accepted, HALT verified; stdout sha `f2a03561…` == reference; title line `2e883404…`; 129,457 lane I/O steps** (all == recorded); 1,885 s with 3 workers (51.7K acc steps/s, load ~100) | `svfix-rerun-doom-boot-halt` | **yes** |
| fp64 E1M1 12 frames from boot | 434,534,400 steps, 12/12 frames == committed c4vm32, 3,353 s (7 workers) | PENDING_E1M1 | `svfix-rerun-e1m1-12frames` | PENDING |
| Doom negative controls (honest + 4 compute + 3 I/O tampers + tampered checkpoint) | all as predicted | honest accepted in both windows; 7/7 wrong drafts rejected at the predicted step/check; tampered checkpoint refused | `svfix-rerun-doom-neg` | **yes** |
| E1M1 negative controls (honest, inbyte@3000, drain@4000, sdiv@0) | 1,000,000 / 600,000 C3_seam_io / 800,000 C3_seam_io / 82 C1 | identical: 1,000,000 / 600,000 C3_seam_io / 800,000 C3_seam_io / 82 C1_step_regs | `svfix-rerun-e1m1-neg` | **yes** |
| fp64 1,096 corpus, CPU B=512 K=64 | 1096/1096, 84,908/84,908 steps, 1096/1096 exits | same: 1096/1096, 84,908/84,908, 1096/1096 (3 workers, 48 s queue wall) | `svfix-rerun-corpus-fp64` | **yes** |
| fp32 1,096 corpus, same | same | same (140 s queue wall) | `svfix-rerun-corpus-fp32` | **yes** |
| fp64 / fp32 self-host (3 programs, fixed `io_hybrid`) | 3/3 bytecode == host, exits correct | both machines 3/3: 19,815 / 67,092 / 76,478 steps accepted (33 / 181 / 207 I/O), bytecode == host, exits correct | `svfix-rerun-selfhost-fp64` / `-fp32` | **yes** |
| fp64 / fp32 self-emulation (depth 2, depth 3, 5 ALU programs; native pipeline) | all exit_ok, depth 3 = 1,437,850 steps (CPU 290 s / 1,382 s) | fp32: all 7 exit_ok with the recorded step counts (depth 3: 1,437,850 steps, 2,315 s under load ~100). fp64: the first attempt timed out at 3,600 s (depth 2 alone took 214 s against 11.8 s recorded; load ~100) and was resubmitted as `-fp64-r2`: PENDING_SELFEMU64 | `svfix-rerun-selfemu-fp32` (PASS) / `-fp64-r2` | fp32 **yes**; fp64 PENDING |
| fp64 loop300k + mulmod, CPU, serial-chunks **and** python-pipelined modes (the two modes the label hole affected) | 2,044,000 accepted each, no stop | identical: 2,044,000 accepted in all four (program × mode), no stop | `svfix-rerun-long-fp64` | **yes** |

Scope: the corpus mode packs every program into one `SegmentPack` without the `Packer`, so
it was never exposed to hole 1. The self-emulation and GPU "C draft" headline rates used the
native mode, which already decided C0′ from its own counter. The GPU throughput rows of
SPECULATION_ALL_MODELS §3 (serial chunks 126K–386K, Python draft 168K–459K) came from honest
drafts. Packer counting gives the same chunk index as an honest label, so those numbers are
not affected. They were not re-run on GPU; the CPU serial/python re-run above checks the
same code path.

## 4. The web demo's JS verifier (`analysis/web_canonical/`, deployed `/doom/canonical/`)

The counterexamples were ported to node (`gates/soundness_node.mjs`; with `--web <dir>` it
runs against any copy of `web/`). The control is the pre-fix `web/` taken from dcbfee5c.

| port | pre-fix JS (dcbfee5c) | fixed JS |
|---|---|---|
| **A. Round-shape replay** (the JS form of the chunk-label hole). The draft supplies `segLen` and `n`. A round of two honest segments claims n = K. The verifier checked both segments (prefix 2K ≥ n, no failure). The orchestrator chains the next round from state n−1, but the memory is already the memory after 2K steps. An adversary drafts that round exactly as the lane computes it. | **accepted, non-serial.** 8,192 serial steps, then 283 replayed steps are counted as accepted; the first divergent accepted step is 8,192 | rejected, `C7_shape`, 0 accepted |
| **B. Unchecked delta bytes** (JS only). An entry appended to `dAddr`/`dVal` outside every segment's `dOff` range is not checked by C3. The orchestrator composes all of `dAddr` (`_dedup`) into the *other* verifier threads' memory. A later round verified by another thread is then drafted on that poisoned memory. | **accepted, non-serial.** Round 1 on the other thread accepted 8,192/8,192; the first divergent accepted step is 4,145 | rejected, `C7_shape` |
| **C. fromhex.** A PUTCHAR `\n` completes a frame-shaped non-hex line. | the step is accepted and the host counts a frame | rejected at that step (`C4_io_error`, prefix 2); the valid line is accepted |
| **D. Short segment.** Segments [K, 3]; the last delta also claims the lane's stores of the next 40 steps. | rejected (`C3_seam_mem`). The JS lanes run each segment for exactly `segLen[i]` steps, so this hole never existed there | rejected (`C3_seam_mem`) |
| **E. fd paths.** | — | Not a hole inside the JS model. The seam state is (name, offset) over an in-memory file map that holds only `doom1.wad`. OPEN strips `./`, and returns −1 for any name containing `/` or not in the map, so names are canonical. Agreement with the serial OPEN additionally needs the serial working directory to contain no other file the program opens. The proof agent's probe of E1M1's opens found only `./<name>.wad` forms, and all of them except `doom1.wad` were absent. This is an assumption, not checked here. |
| **F. Shim resume.** | n/a: no CAM and no resume | n/a |

**JS fixes** (`web/verifier.js`, `web/doom_io.js`, `web/pipeline.js`, `web/worker.js`):

- **C7 shape check**, before anything is accepted:
  - S ≥ 1 segments, every `segLen[i]` an integer in 1..K (K is the trusted config, now passed to `Verifier`);
  - n = Σ segLen;
  - `states` holds at least 4n values;
  - `outs` and `segExt` each have S entries;
  - `dOff` partitions the whole delta: dOff[0] = 0, nondecreasing, dOff[S] = `dAddr.length`, and `dVal` has the same length as `dAddr`.
- **Host fromhex state** `hx`:
  - same automaton as the Python `fromhex_step`;
  - part of the ext JSON;
  - `afterOutput` throws `HostAbort` exactly where the serial Host raises;
  - the existing catch in `verify` turns that into a failed check at that step.
- **Frame decoding** in `pipeline._frame` now uses `bytes.fromhex` semantics (uppercase digits allowed, whitespace between pairs). A line it rejects is reported with sha256 `null`; in title mode only, since in E1M1 mode the lane rejects such a line.
- **Interface:** the message formats are unchanged. The ext JSON gains `hx` in the host object. `Verifier` takes an optional `K`.

**Gates re-run on the fixed JS** (node 26, this workstation, contended):

| gate | result | file |
|---|---|---|
| ported counterexamples | PASS (A–D as above) | `results/soundness_node.json` |
| JS `fromhexStep` vs CPython `bytes.fromhex` | 111,111 strings (≤ 5 chars, 10 classes), 0 mismatches | `gates/soundness_fromhex_check.py` |
| title boot → HALT, 6 threads | **97,552,051 steps all accepted, HALT verified**, 129,457 I/O steps, stdout 135,377 B sha `f2a03561…` (== recorded); 11.4 s | `results/node_title_w6_fixedverif.json` |
| E1M1 12 frames, 6 threads | **12/12 frames == committed c4vm32**, 434,634,752 steps accepted, stdout sha `8186dc3c…`, 1,541,781 I/O steps (all == recorded); 40.7 s | `results/node_e1m1_12f_w6_fixedverif.json` |
| tamper controls (7) | 7/7 rejected by the predicted check | `results/tamper_node.json` |
| queue copies | `svfix-web-soundness`, `svfix-web-title` (3 threads), `svfix-web-e1m1` (3 threads) | all PASS: title 97,552,051 accepted, HALT, `f2a03561`, 39 s; E1M1 12/12 == committed, 434,634,752 accepted, 202 s |

**Redeployed (by the coordinator, 2026-11-25).** The coordinator merged this branch into
minflop-canonical (dcd7b49c), rebuilt `dist/` with `make_dist.py`, backed up the server
directory to `~/doom_backups/doom_20261125T051622Z`, and rsynced `dist/canonical/`. All 15
files match MANIFEST md5, and public requests still get 401.

**Deployed copy, checked from here.** The tunnel was an ssh `-L` to 172.18.0.22:443, i.e.
the allow-list path, with `--host-resolver-rules` mapping the real hostname. Over that path
the served `verifier.js` contains `C7_shape` and `doom_io.js` contains `fromhexStep`. Then
`gates/headless_gate.py --base-url https://alexlitzenberger.com/doom --only
e1m1,title,tamper,keys` (Chromium headless) gave **PASS**:
- E1M1: 12/12 frames == committed, 48.5 s.
- Keyboard mode: frame 0 `615cc11b`.
- Title: HALT, `f2a03561`, `2e883404`, 13.5 s.
- 6/6 tampers rejected by the predicted check, with the banner shown.

Result file: `results/headless_remote_deployed_fixedverif.json`. `--ignore-https-errors` was
set, as the tunnel connects to 127.0.0.1.

## 5. For the other agents using these verifiers

The interfaces are stable, except for two seam-state contents:

- **fd seam state.** The name field of each fd ext entry is now an **absolute path**
  (`doom_verify.fd_path`). Drafts must produce it with the same function: `doom_draft.ext_state`
  and `e1m1_verify.draft_ext` do. A draft that still emits basenames is rejected at the first
  seam after an OPEN (`C3_seam_io`). This is a false rejection, not unsound. Checkpoint fd
  names may stay relative; they are resolved under WAD_DIR.
- **E1M1 host seam state.** It is an **8-tuple** `(pending, owed, frames, reads, line_len,
  prefix, tail, hx)`. `LiteHost(st)` still accepts a 7-tuple when the current line lies
  entirely within its prefix.
- **Lane I/O exceptions.** A lane whose I/O dispatch raises now fails with `C4_io_abort` /
  `C4_io_error` at that step instead of crashing the verifier.
- **fp32 Doom agent** (`feat/fp32-doom-and-sgd`): if you subclass `LaneVerifier` or reuse
  `LayeredByteMem`, keep the `live` mask. A memory class of your own must drop stores of
  lanes at t ≥ lens[b] (hole 2). Take `bytecam.py` from this branch, which has the replacing
  `bulk_load_pages`.
- **Web demo agent** (`feat/web-canonical-demo`): see §4; the redeploy is needed.
- **New test suite:** `python -m pytest -q analysis/speculation_all/soundness_regress`
  runs every counterexample as a regression test, about 4 min on CPU.

## 6. Proposed text for the shared files (not edited here)

FEATURE_MATRIX, Doom row, replacing the ⚠ suspension sentence:

> PENDING_MATRIX

STATUS_MAP: add under the speculation verifiers:

> PENDING_STATUS

## 7. Commits

PENDING_COMMITS
