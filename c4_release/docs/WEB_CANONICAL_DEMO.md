# Web demo: Doom with every step verified by the llmvm-fp64 machine, in the browser

*[draft — AI-written, pending review]*

Branch `feat/web-canonical-demo` (worktree `/home/alexlitz/c4_runs/wt_web_canonical`, off
`minflop-canonical` `33b9847f`). Code: `c4_release/analysis/web_canonical/`. Results:
`c4_release/analysis/web_canonical/results/`. No stored weight of any package was changed.
`feat/minparam-35byte-frames` had no commits beyond `minflop-canonical` when this was built, so the page ports
the **package's** fp64 step (with the package's own exact integer shortcuts), not a 35-byte-frame cell version.

Every number below was measured on this workstation (64 logical CPUs, shared; load average 70–160
during every run, recorded in each result JSON) unless marked *derived*.

## What the page runs (the caption, in full)

The caption on `canonical.html` says exactly this:

* An **untrusted** plain JavaScript interpreter (the draft) runs the Doom program translated to the
  llmvm-fp64 instruction set.
* Verifier threads recompute **every** step with the **llmvm-fp64** step function
  (`hf_release/c4-vm-minflop`), ported line for line to JavaScript doubles: fetch, one-hot decode,
  the per-op cells (§653 log-sink DIV/MOD, §593 16-bit half-product MUL, bit-explosion OR/AND/XOR,
  place-value shifts, signed compare) and the one-hot commit, including the package's integer
  shortcuts inside those cells (`.round().to(int64)`, round-half-even).
* A step counts only if it passes the sound rule C0–C6 (below). A frame is drawn only after every
  step that produced it was accepted.
* **Not the model:** memory is byte-addressed driver-side memory with the semantics of the Python
  verifiers' byte-coherent shim, not the package's CAM cell. File reads of `doom1.wad`, printf,
  putchar and keyboard input are executed per segment by driver code ported from the Python
  verifier. The translation to the machine's 4-byte-slot ABI is driver-side. That includes the
  signed-divide helper routines (the machine's DIV/MOD are unsigned).
* By default only the op the one-hot selects is evaluated. That equals the package's all-candidate
  commit (argument and gate below). `?cells=all` evaluates every candidate.
* It is not a transformer forward pass and not llmvm-qwen2.5-0.5b.

## Design

| piece | file | trusted? | port of |
|---|---|---|---|
| fp64 step | `web/fp64_step.js` | yes | `vm_runtime.CleverVM.step` + `vm_fullisa.FullISACleverVM._step_candidates` + `fp64_whole.Fp64WholeFullISAVM` (divmod_logsink, mul_direct_halves, bitwise) |
| segment verifier, checks C0–C6 | `web/verifier.js` | yes | `analysis/speculation_all/doom/doom_verify.py` `LaneVerifier` / `LayeredByteMem` |
| I/O boundary + host input/frame rules | `web/doom_io.js` | yes (driver) | `vendor/run_machine.py` DoomIO + `_format`, `run_machine_bc.py` DoomIOBC, `doom_indefinite/common.py`, `e1m1_verify.py` LiteHost |
| ABI translation (+ signed divide bridge) | `web/program.js` | yes (driver) | `vendor/translate.py`, `doom_indefinite/translate_signed.py` |
| orchestration, input log, frame scan | `web/pipeline.js` | yes | `e1m1_verify.main` / `doom_verify.main` |
| draft | `web/draft.js` | **no** | plays the role of `bytecam.FlatM3` / `e1m1_verify.make_draft` |
| workers / page | `web/worker.js`, `web/canonical.html` | — | — |

**The rule** (per segment of K = 8,192 draft steps, rounds of 32 segments assigned round-robin to the
verifier threads; every thread applies every round's byte delta so its memory stays at the round
boundary):

* **C0.** Round 0 must start from the boot state the verifier builds itself from the image:
  registers (0, 0, stack_top, stack_top), data segment at `data_base`, and the boot seam state.
* **C1.** The lane's (PC, AX, SP, BP) equals the proposal after every step.
* **C2.** By construction. Segment i+1 is seeded with the proposal after segment i, which C1
  checks. Across rounds the orchestrator, not the draft, chains round r to round r−1's last proposal.
* **C3 memory.** The lane's end memory must equal base_i overwritten by the draft's byte delta D_i.
  This is checked on every byte in keys(lane stores) ∪ keys(D_i): exact full-memory seam equality.
* **C3 I/O.** The lane's printed bytes equal the proposal. Its external state (open files and
  offsets, next fd, pending input, owed input batches, frame count, current line length and prefix)
  equals the next segment's proposed seed.
* **C4.** The op at every pre-state PC is in range and is one the lane executes.
* **C5.** A halt must be the lane's own fetched HALT at the last step.
* **C6.** Registers are integral and in [0, 2³²), with SP and BP ≤ 2³²−8. Every address the selected
  op reads, and every address a store or the I/O boundary touches, lies in [0, 2³²−8].

Acceptance is the verified prefix. The first failed check stops everything, and nothing after it is
drawn. Keyboard batches are committed by the page (`pipeline.js`) and sent to both the draft and the
verifiers, so the draft cannot choose them.

**Representation difference from `LiteHost`.** The host's owed input is kept as frame indices
rather than bytes. The bytes come from the trusted input log at the next fd-0 read. The bytes
appended to `pending` are the same.

**Selected-op evaluation equals the package's commit.** The package computes all 40 candidates and
commits Σₖ onehot[k]·candₖ. The one-hot is exactly {0, 1}. Every candidate is a finite double: the
shift exponent is clamped to 32, and the log-sink reciprocal is finite for every 32-bit divisor
including 0. So 0·cand = 0, and the sum is the selected candidate. `stepAll` (literal) and `stepSel`
are gated bit-identical below.

**The one memoisation.** In the per-bit product, `silu(S·bit)` only takes bit ∈ {0, 1}. Both values
are evaluated once with the same expression. This is memoisation, not an approximation.

**DIV/MOD and `Math.exp/log`.** JavaScript's `exp`/`log` may differ from torch's in the last ulp of
the reciprocal. The relative error of the sink is ≲10⁻¹⁴, so a·recip is within 10⁻⁴ of a/b for
a < 2³². The rounded guess is therefore ⌊a/b⌋ or ⌊a/b⌋+1, and the package's single ±1 correction
(done in integers) makes it exact either way. So the cell's output is the exact quotient and
remainder in both. This is an argument, not a proof; it is backed by the 2.0M-case battery below.

## Gates (all PASS)

| gate | what | result | file |
|---|---|---|---|
| translation | JS translation == Python `translate_doom` / `translate_doom_signed` | title 863,695 and E1M1 894,559 translated instructions, sha256 equal | `results/gate_translation.json` |
| port battery | JS `stepAll` and `stepSel` vs the **package's** `CleverVM.step` on an `Fp64WholeFullISAVM`, 200,000 random single-step cases (all 40 ops, ~5,000 each, edge-heavy registers, imm and memory words) | **0 mismatches in either mode**: PC, AX, SP, BP, halt, write address / value / active / byte-width all `===` | `results/gate_port_battery.json` (`gates/port_battery.py` + `gate_port_battery.mjs`) |
| DIV/MOD cell | JS log-sink cell vs exact division: all 16×16 edge pairs, every divisor 1..4,096 at extreme dividends, all powers of two, 2M random | 2,016,640 cases, 0 mismatches | same |
| trajectory | JS draft vs the Python draft whose every step the Python package lanes accepted (title boot→HALT, E1M1 12 frames): sha256 of u32 (PC, AX, SP, BP) after every step, plus stdout | equal over the first 20,000,000 steps of both programs | `results/trace_{python,js}_draft_{title,e1m1}_20000000.json` |
| node, title | boot → HALT, 6 verifier threads | **97,552,051 steps all accepted, HALT verified**, 129,457 lane I/O steps, stdout 135,377 B sha256 `f2a03561…` == Python run, title line sha256 `2e883404…`; 10.0 s | `results/node_title_w6.json` |
| node, E1M1 | from boot, scripted input, 12 frames | **12/12 frames == committed c4vm32 hashes**, 434,634,752 steps accepted (the run stops after frame 11 is verified), 35.7 s | `results/node_e1m1_12f_w6.json` |
| node, literal cells | E1M1 first 30M steps with `stepAll` (every candidate + one-hot commit) | all accepted, 447K steps/s (6 threads) | `results/node_e1m1_cellsall_30M_w6.json` |
| node, negative controls | boot, reg, mem, memnew, out, inbyte (×2 programs) | 7/7 rejected by the predicted check at a serial prefix | `results/tamper_node.json` |
| Chromium (headless, 158), local | same page as deployed | E1M1 12/12 frames == committed; title PASS (HALT, `f2a03561`, `2e883404`); 6/6 tampers rejected in-browser with the banner shown; keyboard mode 3 frames, frame 0 `615cc11b` | `results/headless_local_final.json`, `headless_local_keys.json`, `headless_local_e1m1_12f.json` |
| Chromium (headless, 158), **deployed** `/doom/canonical/` over the nginx allow-list path | same | same set, all PASS | `results/headless_remote_deployed.json` |

Negative controls (in node and in the browser):

| tamper (draft lies) | rejected by | accepted prefix |
|---|---|---|
| boot state AX = 1 | C0_boot | 0 |
| AX ^ 0x100 at step 1,234,567 (title) / 3,000,000 (E1M1) | C1_step_regs | exactly the tampered step |
| a stored byte +1 | C3_seam_mem | end of the segment (its registers are honest) |
| a byte the program never stored (0x00FFFFF0) | C3_seam_mem | end of the segment |
| one extra printed byte | C3_seam_io | end of the segment |
| pending keyboard byte flipped in a seam state | C3_seam_io | the seam before it |

## Rates (measured, contended host; final code)

| run | threads | wall | accepted steps/s | verified frames/s | first E1M1 frame | file |
|---|---|---|---|---|---|---|
| node 26, title boot→HALT | 1 draft + 6 verifiers | 10.0 s | 10.6M | — | — | `results/node_title_w6.json` |
| node 26, E1M1 12 frames | 1 + 6 | 35.7 s | 12.5M | ≈0.75 (frames 1–11 every 1.2–1.9 s) | 18.9 s | `results/node_e1m1_12f_w6.json` |
| Chromium 158 headless, local, title | 1 + 3 / 6 / 12 | 11.3 / 12.8 / 13.7 s | 8.6M / 7.6M / 7.1M | — | — | `results/headless_local_title_w{3,6,12}.json` |
| Chromium 158 headless, local, E1M1 12 frames | 1 + 6 | 52.8 s | 8.2M | ≈0.45 (frames 1–11 every 1.9–2.5 s) | 29.4 s | `results/headless_local_e1m1_12f.json` |
| Chromium 158 headless, **deployed page** (allow-list path), E1M1 12 frames | 1 + 6 | 47.4 s | 9.2M | ≈0.5 (frames 1–11 every 1.7–2.5 s) | 25.6 s | `results/headless_remote_deployed.json` |
| same, title boot→HALT | 1 + 6 | 11.6 s | 8.4M | — | — | same |
| node, `cells=all` (literal all-candidate commit), E1M1 first 30M steps | 1 + 6 | 67.8 s | 0.45M | — | — | `results/node_e1m1_cellsall_30M_w6.json` |

Reference points: the Python sound verifier (CPU, 4 to 7 worker processes) took 1,150 s for the title
run and 3,353 s for the 12 E1M1 frames (SPECULATION_ALL_MODELS §4). The shipped `step()` runs at
about 340–575 steps/s.

Where the time goes:

* **The draft limits the page.** In Chromium the draft used 38 s of CPU in the 52.8 s E1M1 run.
  In node, which runs the draft faster, it used 23.6 s of 35.7 s.
* **More verifier threads do not help.** Going from 3 to 12 threads did not speed up the title run.
* **A verifier thread alone runs at 6.3–6.7M steps/s** (node, `gates/bench_draft.mjs`).
* **An earlier version scaled the wrong way.** It sent every round's raw byte deltas to every
  thread and was slower with more threads (title: 16 / 22 / 42 s at 3 / 6 / 12 threads).
* **The fix.** The orchestrator now composes each round's deltas once (last write per address,
  exactly sequential application). Only that composition goes to the threads that do not verify
  the round. The composition is computed by trusted code from the draft's claimed segment deltas,
  never supplied by the draft.
* **Next step (not built).** A WebAssembly draft is the obvious next speed-up.

A gameplay frame is about 19.1M machine steps; the first E1M1 frame comes after about 225M.

## Deployment (done 2026-11-25 UTC, after every gate above passed)

**Where.** Server `linode` (`alexlitz-linode-webserver`). The directory
`~/personal_server/src/website/doom/` is bind-mounted into `personal-server-nginx-1` as
`/var/www/html/doom/` and served at `/doom/` behind the existing rule (IP allow-list or
`auth_request /_doom_auth`).

**What was done.**

1. **Backup before the first copy:** `cp -a ~/personal_server/src/website/doom
   ~/doom_backups/doom_20261125T002355Z` (183 MB, `diff -r` identical, no `canonical/` inside).
   A second backup, `~/doom_backups/doom_20261125T003243Z`, was taken before the final copy and
   holds the first version of `canonical/`.
2. **The page went into a new subdirectory**, `doom/canonical/` (15 files, 0644; directory 0755):
   `rsync -a --delete --chmod=D755,F644 dist/canonical/ linode:personal_server/src/website/doom/canonical/`.
   `dist/` is built by `analysis/web_canonical/make_dist.py` and its md5s are in `dist/MANIFEST.json`.
   The page is self-contained: it carries its own copies of `doom1.wad`, the two images,
   `playpal.json` and the reference JSON.
3. **Nothing else changed.** No existing file under `doom/` was modified. There was no nginx
   config edit, no reload and no container restart. Auth is unchanged.

**Verification.**

* **On disk:** the md5 of all 15 server files equals `dist/MANIFEST.json`.
* **Through nginx on the allow-list path** (curl on the linode host to the nginx container
  172.18.0.22, source 172.18.0.1 ∈ 172.16.0.0/12, `--resolve alexlitzenberger.com`): all 15 files
  return 200 with md5s equal to the manifest. `.js` is served as `application/javascript`, which
  module workers need.
* **Auth is unchanged:** a public request to `/doom/canonical/canonical.html`, `/doom/` or
  `/doom/webgpu.html` gets **401**.
* **The existing pages still load:** `/doom/` and `/doom/webgpu.html` return 200 on the allow-list
  path. See `results/deploy_nginx_check.txt`.
* **Headless Chromium 158 on the same allow-list path** (ssh `-L` tunnel to 172.18.0.22:443,
  `--host-resolver-rules` so the real TLS hostname is used, no credentials), on
  `https://alexlitzenberger.com/doom/canonical/canonical.html`, all PASS
  (`results/headless_remote_deployed.json`):
  - E1M1, 12 frames, all equal to the committed c4vm32 hashes;
  - title boot → HALT, with HALT verified, stdout `f2a03561…` and title line `2e883404…`;
  - keyboard mode, 3 frames, frame 0 `615cc11b…`;
  - 6 tampered drafts each rejected in the browser by the predicted check, with the banner shown.

**Rollback** (no service action needed; static files under an `alias`):

```
ssh linode 'rm -rf ~/personal_server/src/website/doom/canonical'
# or restore the whole directory to its pre-deploy state:
ssh linode 'rsync -a --delete ~/doom_backups/doom_20261125T002355Z/ ~/personal_server/src/website/doom/'
```

## Optional: a 0.5B page — not built

Not built. Reasons:

* **The weights are small enough to ship.** The sparse export is 1.67 MB
  (`hf_release/llmvm-qwen2.5-0.5b/weights/llmvm_qwen05b.sparse.npz`).
* **Exactness is the problem.** `llmvm-qwen2.5-0.5b` is exact only at float32-ulp resolution, and
  its results depend on summation order (`A5_CANONICAL_05B_BASIN.md`).
* SPECULATION_ALL_MODELS §2.4 shows GEMM-shape-dependent DIV/MOD flips even between CUDA kernels.
* A JavaScript or WebGPU forward would have its own summation order. It would need its own
  token-for-token gate on the 1,096 corpus before any page could claim it runs the model.
* That work did not fit alongside the fp64 page and its gates. No tokens/s was measured.

## Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

**FEATURE_MATRIX, new row "Browser demo"**: llmvm-qwen2.5-0.5b `not built (fp32 summation-order
fragility; would need its own token-for-token gate)` · llmvm-fp64 `see below` · llmvm-fp32 `not built`.

The llmvm-fp64 cell:

> `/doom/canonical/` (behind the site's existing auth; deployed 2026-11-25). An untrusted
> JavaScript draft runs Doom translated to the machine ISA. Web Workers recompute every step with
> the package's fp64 step ported to JS doubles: fetch, one-hot decode, the per-op cells including
> their integer shortcuts, and the one-hot commit. By default only the selected op's cell is
> evaluated; `?cells=all` evaluates all 40. Steps are accepted under the sound C0–C6 rule with
> full-memory seams, and frames are drawn only after verification.
>
> Port gate: 200,000 random single-step cases, bit-identical to the package `CleverVM.step` in both
> evaluation modes; DIV/MOD cell 2,016,640 cases exact. JS and Python drafts are equal per step on
> the first 20M steps of both programs.
>
> Headless Chromium 158, deployed page: E1M1 12/12 frames == committed c4vm32 in 47.4 s (first
> frame 25.6 s, then ≈0.5 frames/s, 9.2M accepted steps/s, 6 verifier threads, contended host);
> title boot→HALT 97,552,051 steps in 11.6 s (HALT, stdout `f2a03561`, line `2e883404`).
> 6 tampered drafts are rejected in the browser.
>
> Driver-side, not the model: byte-addressed memory (shim semantics), the I/O boundary and
> keyboard feed, and the ABI and signed-divide translation. No transformer forward pass.
> `docs/WEB_CANONICAL_DEMO.md`.

**STATUS_MAP, new line**: *Browser: llmvm-fp64 verifies Doom in the page.* The deployed page at
`/doom/canonical/` gates 12/12 E1M1 frames and the title HALT in headless Chromium, with tamper
rejection. The draft limits throughput: ≈0.5 verified frames/s in Chromium and ≈0.75 in node, on a
contended 64-CPU host. The 0.5B page is not built.

## Files

* `analysis/web_canonical/web/`: the page and its modules (deployed as-is), plus `doom_title.c4img`
  (the title program exported from `_doom_bytecode.pkl` by `export_images.py`).
* `analysis/web_canonical/gates/`:
  - `gate_translation.mjs`, `port_battery.py` + `gate_port_battery.mjs`;
  - `trace_python_draft.py` + `trace_js_draft.mjs`;
  - `run_node.mjs`, `tamper_node.mjs`, `bench_draft.mjs`;
  - `headless_gate.py` (local, or `--base-url` for the deployed copy).
* `analysis/web_canonical/make_dist.py`: assembles `dist/canonical/` and `dist/MANIFEST.json`.

## Rerun

```
cd c4_release/analysis/web_canonical
python3 export_images.py && node gates/gate_translation.mjs
python3 gates/port_battery.py 200000 && node gates/gate_port_battery.mjs
python3 gates/trace_python_draft.py e1m1 20000000 && node gates/trace_js_draft.mjs e1m1 20000000
node gates/run_node.mjs --mode title --workers 6 --json results/node_title_w6.json
node gates/run_node.mjs --mode e1m1 --workers 6 --frames 12 --json results/node_e1m1_12f_w6.json
node gates/tamper_node.mjs
python3 make_dist.py && python3 gates/headless_gate.py --frames 12 --label local
```

## Not done / limits

* **Not the 35-byte-frame cells.** `feat/minparam-35byte-frames` had not landed. When it lands, its
  per-unit cells replace `fp64_step.js` and must be re-gated by the same battery against its own
  Python step.
* **Memory is not the package's CAM cell.** It is the byte-coherent shim's semantics, as in every
  Python Doom verifier. The I/O boundary is driver code in both.
* **No fp32 page.** The fp32 half-limb machine was not ported.
* **The draft limits speed.** A WebAssembly draft (Rust `no_std`; a toolchain with the wasm32 target
  is present) is the next step and was not built.
* **No public page.** `/doom/canonical/` sits behind the same auth as `/doom/`; nothing public links
  to it.
* **Keyboard mode is shown only to run.** It ran 3 frames without a rejection. No key effect on a
  frame was checked against a reference, because none exists for live input.
