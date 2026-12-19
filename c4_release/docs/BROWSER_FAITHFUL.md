# Browser Doom on the faithful image, with the mirror fast pass (local only, not deployed)

*[draft — AI-written, pending review]*

Branch `wave8-browser-faithful-doom` (off `minflop-canonical` `6a2e1bed8`). Code:
`c4_release/analysis/doom_realtime/` (web page `web/`, Rust `src/`, generator `aot/gen_mirror.py`,
gates `gates/`). Results: `c4_release/analysis/doom_realtime/results/browser_faithful/`.
No package weight, verifier rule or reference was changed. Nothing was deployed or uploaded; the
running `deno … server.mjs` was not touched; every test served `dist/` on `127.0.0.1:8817`.

## 1. Answer

The browser page (`dist/canonical/canonical.html`, the candidate for `/doom/canonical/`) now runs:

- the **faithful image** `doom_fidelity.c4img` (sha256 `b0737433…`, DOOM_PORT_FIDELITY.md), instead of
  the old `doom_interactive_level32.c4img`, whose frame 0 differs from native Doom in 26,424 pixels;
- the **current realtime pipeline** in WebAssembly: an untrusted fast pass on the compiled mirror of
  the translated program, untrusted expanders, and verifier workers that run the ported llmvm-fp64
  step function on every step under rule **C0–C7** (C1′ is available only as `?rule=c1p`).

Headless Chromium 158 on this host (64 cores shared, load average 26–28 from other jobs during every
run):

| gate | result |
|---|---|
| scripted input, frames 0–25 | **26/26 == native linuxdoom-1.10** frame hashes, in every one of 11 page loads (incl. the final dist and C1′) |
| checked fps, frames 1–25 (6 verifiers + 3 expanders) | **5.67–6.24** (4 loads) |
| same, old sequential draft on the same page (`?draft=wasm`) | 4.51–4.75 (2 loads) |
| first frame (boot, 226M steps) | 3.6–4.2 s |
| keyboard round trip (real key events, 120 frames) | every pressed key's down and up events are in the committed input log; **120/120 frames == native linuxdoom** run on that log (two runs) |
| input-to-checked-frame latency (keys, free-running) | p50 **315 ms**, p95 394 ms, max 448 ms (42 key events) |
| same, `?lead=1` | p50 **284 ms**, p95 391 ms, max 399 ms (41 key events) |
| 5-minute soak | **2,709 frames, 9.11 checked fps**, no rejection; 2,709/2,709 == reference VM; vs native 2,694 equal + 15 UB-only, 0 other; memory flat (§4) |
| negative controls on the page | 8/8 rejected with the banner (4 E1M1 draft lies, 2 lying checkpoints, 2 title-image lies); an honest 4M-step run fully accepted |
| rule C1′ (opt-in, `?rule=c1p`) | 26/26 == native, 12.27 checked fps (one load) |
| page text | says "a ported step function re-checks every step", states the network's measured 0.0067–0.0125 fps next to the live number, never says "verified by the network" |

**What the speed numbers are.** Every fps number in this document is the rate of frames whose every
step was re-checked by a **ported step function** (the Rust port of the llmvm-fp64 step, compiled to
WebAssembly; selected-op evaluation, driver-side flat byte memory). It is equal to the package's step by a
sampled battery (200,000 random single steps + 2,016,640 DIV/MOD cases in the wasm build, 0 mismatches;
DOOM_MIRROR_DRAFT.md §18), not by proof, and it is **not the network**. The network (the frame network,
every token, on a GPU) runs this image at **0.0067 fps (fp64) / 0.0092 fps (fp32)**, and the lean faithful
image at 0.0125–0.0131 fps (FRAMES_DOOM_FAITHFUL.md). The page states this next to its live number.

## 2. What was built

**Browser fast pass.** The mirror (DOOM_MIRROR_DRAFT.md §1–2) is C that `aot/gen_mirror.py` writes
from the translated program, run natively through `dlopen`. WebAssembly has no indirect branch, so
`gen_mirror.py --wasm` replaces each chunk's computed-goto table with one `switch` (lowered to
`br_table`); the semantics and the ABI are unchanged. `build_wasm_mirror.sh`:

1. `gates/dump_prog_js.mjs` dumps the program **the page itself translates** (`web/program.js`,
   signed) — 903,230 instructions, sha256 `41eb24f2…` (the same count as the native build in
   DOOM_MIRROR_DRAFT.md §19);
2. `gen_mirror.py --wasm --chunk 2000` → 452 chunks; each compiled with
   `clang --target=wasm32-unknown-unknown -O2 -ffreestanding` (clang 23 from the Lean toolchain;
   there is no system clang), 2 jobs, ~4 minutes;
3. `wasm-ld -r` joins them; `cargo rustc --features mirror_linked` links them into the crate →
   `web/doom_fast.wasm`, 17.8 MB (2.9 MB gzip -9), sha256 `1c0eaab4…`. It is program-specific and
   reproducible, so it is git-ignored; `make_dist.py` refuses to build without it.

**Rust (`src/mirror.rs`, `src/wasm.rs`).** `FastPass`, `Expander` and `Checkpoint` now compile for
wasm32 (the threads, `dlopen` and affinity stay native-only; the clock is inert on wasm32). New
exports: `fast_new/run/add_input/steps` (in `doom_fast.wasm`), `exp_new/apply/expand/add_input/set_check`
and `ver_set_c1p` (in `doom_rt.wasm`, rebuilt, sha256 `d4847132…`). A checkpoint wire format is
documented in `src/wasm.rs`. The native build still compiles; no native behaviour changed.

**Page (`web/`).** `pipeline.js` gains `draft: "mirror"` (the page's default for E1M1): one fast-pass
worker, E expander workers and W verifier workers. The orchestrator routes each checkpoint to its
owner expander (r mod E) and its store set to the others, reorders the expanded rounds and hands them
to the verifiers exactly as before (C2 chaining, delta composition, in-order acceptance — unchanged).
Keyboard batches are still committed only by the page. The title image has no mirror and keeps the
sequential interpreter draft. `canonical.html` loads the faithful image and compares frames 0–25 with
`doom_fidelity_native_ref.json` (= `analysis/doom_fidelity/results/fidelity_script26_ref.json`,
re-checked here against a fresh native run: 26/26 equal).

`?lead=N` (keys mode): batch k is committed once frames 0..k−1−N are checked. The minimum is 1: the
round that ends at the READ of batch k carries batch k's owed slot in its seam state, so the verifier
needs the batch to check that round (lead 0 deadlocked; it is clamped to 1).

**Gates.** `gates/headless_faithful.py` (text, script, keys, tamper, soak), `gates/run_node.mjs`
(`--img/--ref/--draft/--expanders/--rule/--input/--lead`), `gates/bench_fast_expand.mjs`.

## 3. Measurements

### 3.1 Scripted frames 0–25 (headless Chromium 158; `results/browser_faithful/series_*`, `w6e3_script.json`)

| config | loads | frames == native | checked fps, frames 1–25 | first frame |
|---|---|---|---|---|
| mirror, 6 verifiers + 3 expanders | 4 | 26/26 each | 6.24, 5.67, 5.98, 5.86 (final dist) | 3.6–4.2 s |
| mirror, 8 + 4 | 2 | 26/26 each | 5.75, 5.56 | 4.1–4.2 s |
| mirror, 10 + 3 | 2 | 26/26 each | 5.53, 5.56 | 4.2–4.3 s |
| sequential wasm draft, 6 verifiers | 2 | 26/26 each | 4.75, 4.51 | 3.6 s |

Node (same modules, worker_threads) gave 5.1–7.7 fps for the mirror and 4.7 fps for the sequential draft.

**Where the bound is (measured, node).** Alone on one thread the wasm fast pass runs **340M steps/s**
(299.2M of 300M steps in the mirror), one expander 78.5M steps/s, the sequential draft 84.7M steps/s
(`gates/bench_fast_expand.mjs`). In the pipeline the fast pass is busy ~2 s of ~6 s and the orchestrator
1–2 s; the expanders slow from 78M to 20–45M steps/s each as verifier workers are added, and adding
workers beyond 6 lowers the rate. So the bound on this shared host is contention between the workers
(memory, not one serial stage); the page's default is therefore 6 verifiers + 3 expanders. The native
pipeline (AOT expanders, pinned threads, GPU verifiers) is in DOOM_MIRROR_DRAFT.md §19 and is not
comparable.

### 3.2 Keyboard round trip and latency (`w6e3_keys.json`, `w6e3_lead1_keys.json`)

Playwright presses a fixed sequence (up, left, fire, right, use, down…, 200–1,500 ms each) on the page
while it runs `input=keys` for 120 frames. Afterwards the page's committed input log is written as a
keys file (`*_keys_log.bin`) and native linuxdoom-1.10 runs on it.

| run | key events in log | every pressed key down+up in log | frames == native | checked fps | latency p50 / p95 / max |
|---|---|---|---|---|---|
| free-running | 43 | yes | **120/120** | 6.09 | 315 / 394 / 448 ms |
| `lead=1` | 41 | yes | **120/120** | 6.63 | 284 / 391 / 399 ms |

Latency = from the browser key event's timestamp to the moment the page draws the first checked frame
computed after the READ that delivered the key. It includes waiting for the next READ (up to one frame).

### 3.3 Negative controls in the browser (`w6e3_tamper.json`)

| control | rejected by |
|---|---|
| wrong AX at step 3,000,000 | C1_step_regs |
| wrong stored byte | C3_seam_mem |
| a store the program never made | C3_seam_mem |
| wrong pending keyboard input | C3_seam_io |
| lying checkpoint, start SP (round 5; expander self-check off) | C1_step_regs |
| lying checkpoint, store set as the other expanders apply it (round 3) | C1_step_regs |
| title: wrong boot state | C0_boot |
| title: wrong printed output | C3_seam_io |
| honest run, 4,000,000 steps | all accepted |

### 3.4 Rule C1′ (opt-in)

`?rule=c1p` sends the fast pass's one-segment rounds (S = 1, K = 262,144) straight to the verifiers
(registers checked at segment ends only; DOOM_MIRROR_DRAFT.md §11). Headless Chromium, 6 verifiers:
26/26 == native, **12.27 checked fps** (`final_c1p_script.json`); node: 26/26, 8.83 fps. Not the page
default; not run in the soak.

## 4. Five-minute soak

Headless Chromium 158, page defaults (mirror, 6 verifiers + 3 expanders, rule C0–C7), scripted input
looping every 26 frames, 300 s from page load (`w6e3_soak.json`):

| measure | result |
|---|---|
| frames checked | **2,709** in 302 s, no rejection, no error, no draft error |
| checked fps after the first frame | **9.11** overall; per minute 7.22 (includes boot), 9.50, 9.47, 9.63, 9.33 |
| frames vs the reference VM (refvm, same looping script) | **2,709/2,709 equal** (`soak_vs_refvm.json`) |
| frames vs native linuxdoom-1.10 (same script) | 2,694 equal + **15 UB-only**, **0 other** (`soak_classify_vs_native.json`, the fidelity agent's classifier: every differing pixel is a vanilla out-of-block texel read, DOOM_PORT_FIDELITY.md §5.2) |
| memory (all processes under the gate: Playwright driver + Chromium) | 2,166–2,425 MB over 300 s, no trend (2,757 MB at 15 s, during boot) |

The steady-state rate is higher than §3.1's because gameplay frames after the script's first pass
are cheaper than frames 1–25 (11–15M vs 15M steps per frame, DOOM_MIRROR_DRAFT.md §19.1).

## 5. Build and run locally

```
cd c4_release/analysis/doom_realtime
./build_wasm.sh                                   # web/doom_rt.wasm (verifiers, expanders, title draft)
CLANG=/path/to/clang-with-wasm32 ./build_wasm_mirror.sh ../doom_fidelity/doom_fidelity.c4img /tmp/doom_fast_build
                                                  # web/doom_fast.wasm (fast pass + mirror), ~4 min
python3 make_dist.py                              # dist/canonical/ + dist/MANIFEST.json
python3 -m http.server -d dist 8817 --bind 127.0.0.1
# open http://127.0.0.1:8817/canonical/canonical.html
#   ?input=keys  ?workers=6&expanders=3  ?draft=wasm (old sequential draft)  ?rule=c1p (opt-in)  ?lead=1
python3 gates/headless_faithful.py --port 8817 --workers 6 --expanders 3 --label NAME   # all gates
node gates/run_node.mjs --img ../doom_fidelity/doom_fidelity.c4img \
  --ref ../doom_fidelity/results/fidelity_script26_ref.json --draft mirror --frames 26   # node, from web/
```

The keys and soak gates run native linuxdoom (`/tmp/doom_fid_native/linuxdoom_native`, built by
`analysis/doom_fidelity/native/build_native.sh`; `DOOM_NATIVE=` to override).

## 6. What a deploy would require (owner decision; nothing was done)

1. Merge this branch; on the build machine run `build_wasm.sh`, `build_wasm_mirror.sh` on
   `doom_fidelity.c4img` and `make_dist.py`; check `dist/MANIFEST.json` (21 files, 32.7 MB;
   `doom_fast.wasm` sha256 `1c0eaab4…` if rebuilt from the same sources and toolchain).
2. Decide the image question first: the TODO's owner decision "make `doom_fidelity.c4img` the canonical
   E1M1 image". The page compares with native linuxdoom, not with the committed c4vm32 reference.
3. Back up the server directory (as in WEB_CANONICAL_DEMO.md, "Deployment"), then replace
   `doom/canonical/` with `dist/canonical/` (`rsync -a --delete --chmod=D755,F644 …`). The old E1M1
   image and its reference JSON are no longer in the dist; `doom1.wad`, the title image and
   `playpal.json` still are.
4. Check `.js` is served as `application/javascript` (module workers); `.wasm` MIME does not matter
   (the page compiles from bytes). `doom_fast.wasm` is 17.8 MB uncompressed: enable gzip/brotli for
   `.wasm` or accept the download; it is fetched by one worker only.
5. Keep or change the `/doom/` auth as intended (today 401 without credentials).
6. After copying: md5 of every server file == the manifest; run
   `gates/headless_faithful.py` against the deployed URL (it serves locally today; a `--base-url` option
   would have to be added) for text, script, keys and tamper.
7. Rollback: restore the backup.

## 7. What remains, and why

- **Not the network.** The page runs a ported step function; the network's rate on this image is the
  0.0067–0.0092 fps above. No browser build of the network exists.
- **Browser speed is bound by contention on this shared host** (§3.1), not by the fast pass. The
  native AOT expanders and GPU verifiers do not exist in the browser; a WebGPU verifier was not attempted.
- **Latency** is ~0.3 s at ~6 fps because a key is shown one frame after the READ that took it, and a
  frame is shown only after all its steps are checked.
- **C1′** was run for 26 frames only (opt-in by design).
- `doom_fast.wasm` must be rebuilt for any other program image; the page refuses a mismatched one.
- Measured on one shared host; other machines will differ.
