# How close does sound speculation get Doom to realtime on llmvm-fp64?

*[draft — AI-written, pending review]*

Branch `perf/doom-realtime-canonical` (worktree `.claude/worktrees/doom-realtime-canonical`, off
`minflop-canonical` `1053c4ca`). Code: `c4_release/analysis/doom_realtime/`. Results:
`c4_release/analysis/doom_realtime/results/`. No stored weight of any package was changed. Nothing was
deployed.

**Conditions for every number.** One shared workstation: 64 logical CPUs, load average 75–110 during
every run (other agents' and the owner's jobs). Each result JSON records its load average. Rates for
the same configuration varied up to about 2× between runs, so the tables below give the median of 3
interleaved runs and the range. "fps" means **verified** gameplay frames per second: frames 1–11
of the E1M1 run divided by the wall time between frame 0 and frame 11. A frame counts only after
every step that produced it was accepted. Nothing below is projected. The one target-rate figure
is labelled *derived*.

## 1. Answer

**Not realtime.** Natively the sound pipeline verifies E1M1 gameplay at **6.0 verified fps** (median of 3; range 5.6–7.0; AOT draft, 16 verifier threads; first frame after 2.4 s).
In headless Chromium it runs at **1.72 verified fps**. Before this work the figures were ≈0.0067 fps
(Python, 7 workers) and ≈0.5 fps (Chromium, the deployed JS page). The 20–35 fps target needs
382–669M accepted steps/s (*derived*: 19.1M machine steps per frame × fps). The best measured
end-to-end rate on this host is 107M accepted steps/s, about 28% of the 20 fps requirement.

Two things limit the rate.
- **The draft.** It is sequential: one core has to run every step before the verifiers can check
  it. The fastest draft built here is ahead-of-time compiled C. Alone it runs at 270–300M
  steps/s. Inside the pipeline, with the verifier threads competing for the same cores and memory,
  it runs at 100–150M steps/s.
- **The verifier.** One thread running the fp64 step natively does 17–23M steps/s, so 20 fps
  would need ~17–22 uncontended threads. This host's other jobs leave fewer than that.

## 2. What was built

| piece | file | trusted? | what it is |
|---|---|---|---|
| fp64 step | `src/fp64.rs` | yes | line-for-line Rust port of `web_canonical/web/fp64_step.js` (itself a port of the package's `CleverVM.step` + `FullISACleverVM` + `Fp64WholeFullISAVM`). It has both evaluation orders: `step_all` (every candidate + one-hot commit) and `step_sel` (only the selected candidate). Every value is an f64, and every operation is in the package's order. Rust never fuses a·b+c into an FMA. |
| verifier, rule C0–C7 | `src/verifier.rs` | yes | port of `web/verifier.js` **as fixed on `fix/spec-verifier-soundness`**: the C7 round-shape check, lazy boot seam state, I/O exceptions → failed step, short-segment-safe C3, fromhex host state |
| I/O boundary + host | `src/io.rs` | yes (driver) | port of `web/doom_io.js` (DoomIO, LiteHost with `hx`, printf, batch_for_frame); the seam-state JSON is byte-identical to JS `extString` |
| translation | `src/program.rs` | yes (driver) | port of `web/program.js`; translation sha256 == the Python reference for both images |
| orchestration | `src/pipeline.rs`, `src/bin/doom_rt.rs` | yes | the trusted pieces of `web/pipeline.js`: C2 chaining across rounds, last-writer-wins composition of claimed deltas for the other threads, frame scan of **verified** stdout only, and the tampers |
| draft (interpreter) | `src/draft.rs` | **no** | port of `web/draft.js`. It uses flat memory and word-deduplicated store sets: 11.5M delta bytes instead of 623M for 12 E1M1 frames. |
| draft (AOT) | `aot/gen_aot.py` → C → `libaot_e1m1.so`, loaded by `src/aot.rs` | **no** | the translated E1M1 stream (894,559 instructions) compiled to C. Chunks of 500 instructions use computed gotos. It covers every step except I/O, HALT, ops ≥ 40 and memory outside the flat array; those return to the interpreter before any side effect. Build: `aot/build_aot.sh e1m1` (~1 CPU-hour of `gcc -O1`). |
| WebAssembly build | `src/wasm.rs` + `web/rt_wasm.js`, `web/verifier.js`, `web/draft_wasm.js` | as above | **the same Rust source** compiled to `wasm32-unknown-unknown` (`web/doom_rt.wasm`, 245 KB) behind the **unchanged JS interfaces** of `Verifier` / `Draft`. `pipeline.js` (trusted) is unchanged apart from buffer recycling. `worker.js` buffers early messages and selects the draft (`?draft=js` keeps the JS draft). |

The verifier is the JS verifier's rule, unchanged, with every step recomputed by the fp64 step:
- **C0** boot state built by this code;
- **C1** registers after every step;
- **C2** chaining;
- **C3** full-memory seam equality on keys(lane stores) ∪ keys(D_i), plus printed bytes and seam state;
- **C4** op set;
- **C5** halt;
- **C6** canonical registers and addresses;
- **C7** round shape.

No step is skipped, folded or trusted from the draft. The draft's store sets are now deduplicated
per word. That is only a different, equally valid claim D_i: an address the draft lists but did not
change carries its base value, and C3 checks it like any other.

**What is not the model** (as in every Doom verifier so far):
- memory is byte-addressed driver-side memory with the byte-coherent shim's semantics, not the
  package's CAM cell;
- the I/O boundary (doom1.wad reads, printf/putchar, keyboard feed) is driver code;
- the ABI translation and signed-divide bridge are driver code;
- `step_sel` evaluates only the candidate the one-hot selects. It is gated equal to `step_all`
  (below); `--cells all` runs `step_all`.

## 3. Gates (all PASS)

| gate | what | result | file |
|---|---|---|---|
| translation | Rust `translate` vs the Python reference | title 863,695 / E1M1 894,559 instructions, sha256 equal | `doom_rt --translation-only` |
| port battery, native x86-64 | `step_all` and `step_sel` vs the **package's** `CleverVM.step` on `Fp64WholeFullISAVM`, 200,000 random single-step cases (regenerated by `web_canonical/gates/port_battery.py`), all outputs `==` | **0 / 0 mismatches**; DIV/MOD cell vs exact division 2,016,640 cases, 0 mismatches | `results/gate_port_battery_native.json` |
| port battery, wasm32 | the same cases inside `doom_rt.wasm`. Its `exp`/`ln` come from Rust's libm port, not glibc, so it is gated separately. | **0 / 0 mismatches**; DIV/MOD 2,016,640, 0 | `results/gate_port_battery_wasm.json` |
| soundness counterexamples | `web_canonical/gates/soundness_node.mjs --web doom_realtime/web/`: the ported counterexamples A (round-shape replay), B (unchecked delta bytes), C (fromhex), D (short segment) and E (fd paths), run against the **wasm verifier** | **PASS**: A, B → `C7_shape`; C → `C4_io_error` at prefix 2, valid line accepted; D → `C3_seam_mem` | `results/soundness_node_wasm.json` |
| tamper, native | 7 tampered drafts (boot, reg, mem, memnew, out, inbyte, reg) + 2 honest 3M windows | 7/7 rejected by the predicted check at the predicted prefix; honest accepted in full | `results/tamper_native.json` |
| tamper, node (wasm) | same 7 | 7/7 | `results/tamper_node_wasm.json` |
| AOT draft == interpreter draft | sha256 of all 4×30M proposed register words, and stdout | equal (`ec3ee4cd…`); 12 frames equal committed | draft-only runs |
| title, native | boot → HALT | **97,552,051 steps all accepted, HALT verified**, 129,457 lane I/O steps, stdout 135,377 B sha256 `f2a03561…`, title line `2e883404…` | `results/series/native_title_w16_r*.json` |
| E1M1, native | from boot, scripted input | **12/12 frames == committed c4vm32**, 434,634,752 steps accepted, stdout `8186dc3c…` (== the JS and Python runs); 26-frame run (AOT, 24 threads): **26/26 frames == committed**, 704,118,784 steps accepted | `results/series/` |
| node (wasm) | title / E1M1 12 frames | title PASS (HALT, `f2a03561`, `2e883404`, 97,552,051); E1M1 12/12 | `results/series/node_wasm_*`, `results/node_title_w6_try1.json` |
| **Chromium 158 headless (wasm page, local)** | E1M1 12 frames; title; 6 tampers with the banner; keyboard mode | E1M1 **12/12 == committed**; title PASS; 6/6 tampers rejected with the banner shown; keys 3 frames, frame 0 `615cc11b` | `results/headless_local_wasm_w6_{e1m1,title,tamper,keys}.json` |
| queue copies | `rt-doom-gates-native`, `rt-doom-gates-wasm` (TEST) | `rt-doom-gates-native` **PASS** (83.8 s: translation, port battery, title, E1M1 12/12, tampers); `rt-doom-gates-wasm` REFUTED by a gate-script bug (the tamper step ran `gates/gates/tamper_node.mjs` → MODULE_NOT_FOUND, no tamper ran); fixed in `9966b919`, `rt-doom-gates-wasm-r2` **PASS** (67.9 s; 7/7 tampers listed per case) | `~/c4_runs/proof_queue/done/` |

The DIV/MOD argument of WEB_CANONICAL_DEMO.md carries over to native and wasm. The libm used for
the log-sink reciprocal may differ from torch's in the last ulp. The rounded quotient guess is then
⌊a/b⌋ or ⌊a/b⌋+1, and the package's integer ±1 correction makes it exact either way. **This is an
argument, not a proof.** The 2,016,640-case division battery passed on both targets.

## 4. Rates (measured; contended host)

### 4.1 E1M1 gameplay, 12 frames from boot, every frame hash checked

| configuration (`doom_rt` / node / Chromium) | verified fps after frame 0, median (range) | first frame | wall, 12 frames | accepted steps/s, median | draft busy | files |
|---|---|---|---|---|---|---|
| **native, AOT draft, 16 verifier threads** | **6.05 (5.64–7.05)** | 2.4 s | 4.13 s | 105M | 2.9–3.4 s | `results/series/native_aot_w16_r{1,2,3}.json` |
| native, AOT draft, 24 verifier threads | 5.60 (4.83–6.37) | 2.7 s | 4.91 s | 88M | 3.6–4.2 s | `native_aot_w24_r*` |
| native, Rust interpreter draft, 16 threads | 4.91 (4.41–4.95) | 3.0 s | 5.34 s | 81M | 4.4–4.6 s | `native_interp_w16_r*` |
| native, AOT, 24 threads, **26 frames** (26/26 == committed) | 5.84 | 3.9 s | 8.16 s (26 frames) | 86M | 6.3 s | `native_aot_w24_26frames.json` |
| node 26, wasm draft + wasm verifier, 8 workers | 2.12 (1.51–2.61) | 6.6 s | 11.8 s | 37M | 6.3–10.4 s CPU | `node_wasm_w8_r*` |
| node 26, **original JS page code** (baseline, same session), 6 workers | 0.92 (0.87–0.92) | 15.6 s | 27.9 s | 15.6M | 18.4–19.8 s CPU | `node_js_baseline_w6_r*` |
| **Chromium 158 headless, wasm page**, 6 workers | **1.72** (1 run) | 8.7 s | 13.8 s | 31.5M | 8.0 s CPU | `results/headless_local_wasm_w6_e1m1.json` |
| Chromium 158, the JS page as deployed (WEB_CANONICAL_DEMO.md, earlier day, not re-run) | ≈0.5 | 25.6 s | 47.4 s | 9.2M | — | `web_canonical/results/headless_remote_deployed.json` |
| Python sound verifier (SPECULATION_ALL_MODELS §4, earlier, 7 workers) | ≈0.0067 | 1,693 s | 3,353 s | 0.13M | — | — |

Every row checked 12/12 frames against the committed c4vm32 hashes (26/26 for the 26-frame row),
and every 12-frame run's verified stdout is `8186dc3c…`, the same as the JS and Python runs. None
was rejected.

### 4.2 Title, boot → HALT (97,552,051 steps)

| configuration | wall | accepted steps/s | result | files |
|---|---|---|---|---|
| native, interpreter draft, 16 threads | **1.73 s** (1.70–1.86, 3 runs) | 56.5M | 97,552,051 accepted, HALT verified, stdout `f2a03561…`, line `2e883404…` | `results/series/native_title_w16_r*.json` |
| native, 6 threads (first run) | 2.32 s | 42.0M | same | `results/native_title_w6_try1.json` |
| node, wasm, 6 workers | 5.39 s | 18.1M | same | `results/node_title_w6_try1.json` |
| Chromium 158, wasm page, 6 workers | **3.5 s** | 27.6M | same | `results/headless_local_wasm_w6_title.json` |
| previously: Chromium JS page / node JS / Python | 11.3 s / 10.0 s / 1,150 s | 8.6M / 10.6M / 84.8K | same | WEB_CANONICAL_DEMO.md, SPECULATION_ALL_MODELS.md |

### 4.3 Components alone (single thread)

| component | rate | how measured |
|---|---|---|
| draft, Rust interpreter | 120–150M steps/s | `doom_rt --draft-only`, E1M1 12 frames |
| draft, AOT C | **268–301M steps/s** | same, `--aot` (433.1M of 434.6M steps in C) |
| draft, wasm interpreter (node) | 36–43M steps/s | `gates/bench_wasm.mjs` (after the copy and page-fault fixes below) |
| draft, original JS (node) | 15M steps/s | same bench |
| verifier, native, 1 thread | 17–23M steps/s | `doom_rt --bench-verify --steps 60000000` |
| verifier, wasm, 1 thread (node) | 12M steps/s | `gates/bench_wasm.mjs` |

### 4.4 Where the time goes

- **Native.** The first frame comes after ~225M boot steps. With the AOT draft at 16–24 workers,
  the draft thread is busy for 75–85% of the wall time. Inside the pipeline it runs at roughly
  100–150M steps/s, against 270–300M alone. The likely cause is contention for cores and memory
  with the verifier threads on a host that is already oversubscribed. This was not isolated
  further; no core pinning was tried.
  - Adding verifier threads beyond ~16–24 gave no gain.
  - Composing the deltas on the orchestrator thread costs < 1 s per run (`orchBusyS`).
- **Browser.** Three fixes brought the wasm path from 1.2 to 1.9 verified fps in node:
  - no per-round fresh 4 MB `ArrayBuffer`s (each one page-faults: 3.4 ms vs 0.7 ms pooled), so
    the verifier now hands its `states` buffer back to the draft;
  - no `calloc`-memset of the 269 MB flat arrays (fresh `memory.grow` pages are used instead);
  - round data written straight into wasm memory, with a single copy out.
  - In Chromium the wasm draft still uses ~8 s of CPU in the 13.8 s E1M1 run.

## 5. What remains, and why

1. **Realtime (20–35 fps) is not reached on this host.** At the measured component rates it
   would need ~382M+ accepted steps/s (*derived*).
   - **Draft.** The AOT draft alone (≤ 300M/s) is already below that, so a faster draft is
     needed. Options not built: superinstructions in the AOT, -O2 builds, profile-guided
     ordering, or a draft that skips per-step recording, which would mean changing the rule's
     per-step C1. That is a rule change and was not made.
   - **Verifier.** ~20+ uncontended cores of the fp64 step.
2. **No GPU / CUDA verifier.** Both GPUs were at 100% utilisation by other jobs for the whole
   session (`nvidia-smi`: 22.2 / 16.7 GB used). No GPU port was built, and none is measured.
3. **No folds or megakernels.** Every accepted step is recomputed by the fp64 step; there are no
   draft-trusted shortcuts.
4. **The title AOT library was not built.** Title runs use the interpreter draft (title is
   2.3–3.6 s natively already).
5. **The AOT build is slow and host-specific.** About 1 CPU-hour of gcc, and the 152 MB `.so` is not
   committed. `aot/build_aot.sh` rebuilds it.
6. **Shared assumptions, as before.** Byte-coherent shim semantics. The opened files are not
   modified. The JS model's fd map holds only `doom1.wad`.
7. **Stricter than JS, never weaker.** The Rust seam-state parser rejects a non-integer or
   out-of-range number, which JS would carry along. A malformed proposed seam state is a failed
   step in Rust, where the JS worker throws. Both cases are rejections only.

## 6. Browser distribution (prepared, NOT deployed)

`python3 analysis/doom_realtime/make_dist.py` builds `analysis/doom_realtime/dist/canonical/`
(md5s in `dist/MANIFEST.json`). It is a drop-in replacement for `/doom/canonical/`: the same file
names plus `rt_wasm.js`, `draft_wasm.js`, `doom_rt.wasm`. The caption is updated to say WebAssembly
and C0–C7.
- **To deploy** (owner's decision; not done): back up `~/personal_server/src/website/doom/canonical`,
  then `rsync` as in WEB_CANONICAL_DEMO.md.
- **Check `.wasm` serving.** Confirm that nginx serves `.wasm` (any MIME type works: the page
  fetches bytes and calls `WebAssembly.compile`).
- **Then** re-run `gates/headless_gate.py --base-url …` against the deployed copy.
- **It also closes holes A–C.** The currently deployed page runs the pre-fix JS. This dist
  carries the fixed rule.

**Deployed (by the coordinator, 2026-11-25; backup `~/doom_backups/doom_20261125T072316Z`).**
Re-gated against the deployed copy without changing anything on the server. The path was an ssh
`-L` tunnel to the nginx container 172.18.0.22:443, with Chromium `--host-resolver-rules` mapping the
real TLS hostname (`https://alexlitzenberger.com:18443/doom/canonical/`), and no credentials.
- 17/17 files md5 == `dist/MANIFEST.json`. `doom_rt.wasm` is served as `application/wasm`.
- Public requests still get 401 (`results/deploy_check_remote.txt`).
- Headless Chromium 158 on the deployed page, 6 workers, host load ~100:
  - **E1M1 12/12 frames == committed**, 434,634,752 steps accepted in 12.8 s (33.8M steps/s), stdout
    `8186dc3c`, first frame 9.0 s, then **2.0 verified fps**;
  - **title boot→HALT**: 97,552,051 steps in 3.9 s, HALT verified, stdout `f2a03561`, line `2e883404`;
  - **6/6 tampers rejected by the predicted check, with the banner shown**.
- Results: `results/headless_remote_deployed_wasm_{e1m1,title,tamper}.json`.

## 7. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

**FEATURE_MATRIX, "Doom frame throughput", llmvm-fp64 cell:**

> **2026-11-25, sound speculation natively (`perf/doom-realtime-canonical`):** the C0–C7 rule
> verifier in Rust, every step recomputed by the fp64 step (port gated bit-identical to the package on
> 200,000 random single steps, x86-64 and wasm32). The draft is untrusted: the AOT-compiled translated
> program. **E1M1 gameplay from boot: 12/12 frames == committed c4vm32 in 4.1 s; 6.0 verified fps
> after the first frame (median of 3, range 5.6–7.0); 105M accepted steps/s; 16 verifier threads;
> contended 64-CPU host.** A 26-frame run gave 26/26 == committed. Title boot→HALT: 97,552,051 steps
> in 1.7 s. Not realtime: 20 fps needs ~382M accepted steps/s (*derived*). The draft thread
> (≤ 300M steps/s alone, 100–130M inside the pipeline) and the fp64 verifier (~20M steps/s per thread)
> are the bounds. Driver-side memory shim and I/O as before. `docs/DOOM_REALTIME_CANONICAL.md`.

**FEATURE_MATRIX, "Browser demo", llmvm-fp64 cell, append:**

> 2026-11-25 (`perf/doom-realtime-canonical`, not deployed): the same rule in WebAssembly (Rust
> port, gated bit-identical to the package on 200,000 cases in wasm32). Headless Chromium 158, local:
> E1M1 12/12 frames == committed in 13.8 s (first frame 8.7 s, then 1.72 verified fps, 31.5M accepted
> steps/s, 6 verifier threads); title boot→HALT in 3.5 s; 6/6 tampers rejected. Dist prepared in
> `analysis/doom_realtime/dist/`.

**STATUS_MAP, new line:** *Doom realtime on llmvm-fp64: not reached.* The same sound rule (C0–C7, every step recomputed by the fp64 step) runs natively at
6.0 verified fps for E1M1 (12/12 and 26/26 frames == committed) and at 1.72 verified fps in
headless Chromium (WebAssembly; dist prepared, not deployed). Bound by the sequential draft and
~20M steps/s per verifier thread. No GPU verifier: the GPUs were occupied.

## 8. Commits

On `perf/doom-realtime-canonical`: `b5941ee5` (Rust port + native driver), `da66f370` (wasm build,
node driver), `3d3eee8f` (port batteries, tamper/headless/queue gates, AOT generator), `2b02350a`
(AOT draft, buffer recycling), `27febefd`, `7ed7b896` (browser worker fix), `cd5749b0` (this doc +
results), and the commit that adds this list.

## 9. Rerun

```
cd c4_release/analysis/doom_realtime
./build_native.sh && ./build_wasm.sh
python3 ../web_canonical/gates/port_battery.py 200000      # (from web_canonical/)
/tmp/doom_rt_target/release/port_battery && node gates/port_battery_wasm.mjs
aot/build_aot.sh e1m1                                        # ~1 CPU-hour
/tmp/doom_rt_target/release/doom_rt --mode e1m1 --frames 12 --workers 16 --aot /tmp/aot_e1m1/libaot_e1m1.so --json r.json
/tmp/doom_rt_target/release/doom_rt --mode title --workers 16 --json t.json
python3 gates/tamper_native.py; (cd gates && node tamper_node.mjs)
(cd ../web_canonical && node gates/soundness_node.mjs --web ../doom_realtime/web/)
python3 make_dist.py && python3 gates/headless_gate.py --frames 12 --label local
gates/measure_series.sh                                      # the interleaved series of §4
```
