# Running Doom indefinitely on the canonical machines, and on the site (2026-11-23)

*[draft — AI-written, pending review]*

Branch `doom/indefinite-and-site` (off `minflop-canonical`). Code:
`c4_min/doom_indefinite/`, `analysis/doom_site_check/`, and three edited files in
`analysis/browser_doom/`. Result files: `c4_min/doom_indefinite/results/`,
`analysis/doom_site_check/results/`. No stored weight of any package was changed and
nothing was pushed, uploaded or deployed.

Every number below was measured in this session unless it is marked *derived* (arithmetic
on measured numbers) or *not run*.

## Short answers

| question | answer |
|---|---|
| Is there a Doom build that loops instead of halting after the title? | Yes: `analysis/browser_webgpu/web/doom_interactive_level32.c4img` (E1M1, input on fd 0, one frame per loop iteration). 26 scripted frames reproduce the committed `c4vm32` reference hashes on the reference used here. |
| Can the canonical fp64 / fp32 packages run it as shipped? | **No.** Two blockers, both measured: (1) their memory is one word per address, so byte→word loads fail (known; needs the driver-side shim or the byte-cell variant); (2) **their DIV and MOD are unsigned, Doom's are signed** — the looping image diverges at its 886th instruction (new finding). |
| With driver-side help, does the machine follow the looping program? | fp64 + shim + signed-divide bridge: yes over the measured window — 7 chained segments, 10,268,009 translated steps (7,000,000 doom instructions, doom 258,552,088 → 265,552,088) across frame 8's newline and the keyed input read, **0 divergences**, every memory/stdout/host check equal. fp32: yes over a shorter window — 98,304 translated steps (doom 260,512,088 → 260,578,827) across the same newline and input read, 0 divergences. Byte-cell variant: yes — 1,926,144 translated steps (doom 259,952,088 → 261,281,818), no shim, 0 divergences. |
| Did any machine render several frames? | **No.** At the measured ~337 verified steps/s (fp64, lockstep) one gameplay frame (about 19.1M machine steps) is about 16 CPU-hours (*derived*: 19.07M / 337) on fp64; fp32 ran at 17 steps/s (a frame ≈ 310 hours, *derived*). What ran is a window across one frame boundary. |
| Is machine state bounded over unbounded steps? | The machine's own state is: four registers, a halt flag, and one memory row per address ever written. The shipped runtimes already keep the collapsed log, and that collapse is gated equal to the full log here. But the **Doom program leaks**: its heap top rises about 2.1 KB per frame, so the memory table grows with it. |
| Is there a step-count limit N? | None found in the fp64/fp32 machines (no counter, no position term). Limits found elsewhere are listed in "Limits". |
| What does the site run? | `/doom/` exists but answers **401** to every request without credentials, and nothing public links to it. From the repo, it is the WebGPU page: a plain WASM VM drafts, fp32 ALU cells verify register transitions. It is **not** the canonical fp64/fp32 package forward pass, and not the retired d3200. The workstation backend it can stream from is not running. |
| Does the browser demo run indefinitely? | The plain page as committed did not: a hard 4,000,000,000-instruction cap froze it after 657 frames, and its render-fold path traps after 628 idle frames. Locally (not deployed) the cap is removed and the page defaults to the plain path, which ran 4,988 frames in node and 2,660 in headless Chromium without a fault and with flat memory; the fold-path trap is not fixed. |

## Part 1 — the machines

### 1.1 The looping build

`doom_interactive_level32.c4img` (sha256 `34e412e3…`, 574,721 instructions, 35,280 data
bytes) is the `interactive_full` port from the `c4_doom` repo built with
`C4_DOOM_BOOT=level` by `analysis/browser_doom/build_interactive_image.py`. Its main loop
does not exit: each iteration reads one input batch with `read(0, …)`, runs one game tic,
renders, and prints the 320×200 frame as 128,000 hex characters and a newline. The first
frame appears after 155,311,579 instructions; later frames are 13.05–13.31M instructions
apart (measured, frames 1–11).

Other pieces found: `prove_playable_aot.mjs` / `prove_playable_fold.mjs` (node proofs for
the browser engines), `doom_interactive_level32_ref.json` (26 frame hashes from the native
`c4vm32` reference under a scripted turn / forward / fire input). The `c4_doom` checkout
next to this repo is on branch `transpile-on-c4-smallprog-896`; `byod-build` is a worktree
at `c4_doom/.wt-byod`. Nothing in `c4_doom` was modified.

### 1.2 New blocker: DIV and MOD are unsigned on the shipped machines

Running the shipped fp64 machine (with the byte shim) on the translated looping image
from step 0, lockstep with the plain-bytes reference:

```
DIVERGENCE at translated step 1354 (doom instruction 886), op DIV
  machine   AX = 0x3fffc000
  reference AX = 0xffffc000
```

The package's own reference defines `DIV` as `v // ax` on masked values and `MOD` as
`v % ax`: unsigned. The Doom port's source VM (`c4vm32`) divides signed, truncating
toward zero. The title bytecode never divides a negative number (it passed 97.55M
translated steps), so the title runs did not show this. The fp32 package has the same
definition.

**Bridge built (driver-side, no weight change):** `translate_signed.py` extends the
existing ABI translation. `DIV` becomes `PSH ; JSR __sdiv ; ADJ +3` (and `MOD` likewise);
the two helper routines are appended to the instruction stream in the machine's own ISA.
They take magnitudes, call the machine's unsigned DIV / MOD once, and restore the sign
with SUB. Gate `gate_signed_div.py`, on the real machines:

| machine | operand pairs (with a negative operand) | bridged: results equal to C signed division | bare machine DIV/MOD (negative control) | steps per operation |
|---|---|---|---|---|
| shipped fp64 | 300 (237) | **600 / 600**, SP restored, machine == reference every step | 384 of 600 differ | 52.1 vs 6.0 |
| shipped fp32 | 60 (48) | **120 / 120**, same checks | 86 of 120 differ | 52.7 vs 6.0 |

The translated looping image is 894,559 instructions (source: 574,721).

A designed fix would be signed DIV/MOD cells in the packages. That changes stored weights
and was not attempted.

### 1.3 The reference chain for the looping image

The machine runs are compared with a plain-bytes reference executing the same translated
stream (unsigned DIV/MOD, like the machines). That reference is tied to the native Doom
semantics by frame hashes: `ref_frames.py` runs it alone and compares every frame with
the committed `c4vm32` json.

Result (`results/ref_frames_26.json`): **26 of 26 frames equal the committed `c4vm32`
hashes**, through 704,004,232 translated steps (485,860,468 doom instructions), with the
scripted turn / forward / fire input. The translated stream is 1.45× the source
instruction count on this image. Frame 0's newline is at doom instruction 155,311,579;
each later frame's input read comes 56 instructions after the previous frame's newline.
(Frame 0 was produced by a from-zero run; frames 1–25 by a continuation from that run's
frame-0 checkpoint after the input-rule correction described next.)

One correction made on the way. The first version of the input rule delivered the batch
for frame k at frame k−1's newline. Frames 0–7 (no key events) matched the committed
reference and frame 8 did not. In the builder, the Rust verifier and the browser page,
input is fed when the host *notices* a frame, up to one run slice after the newline; the
program's next `read` is 56 instructions after the newline, so it finds the stream empty
and the batch is consumed one tic later. The rule now reproduces that timing as a
function of the program's own reads, and frame 8 onward matches.

### 1.4 What the machines executed

Method, same as the title work: a process seeds the machine with the reference state at a
chosen instruction (a **checkpoint start** — the machine did not execute the prefix), then
machine and reference run in lockstep. Compared at every translated step: PC, AX, SP, BP,
halt. Every 100,000 steps (10,000 on fp32) and at the end: every memory byte, the stdout
buffer, and the host state (pending input, frame count, hash of drained output). fp64
segments are chained: the machine's end-state digest of one must equal the seed digest of
the next. One torch thread per process, CPU only, host load average 60–80 throughout.

The window is placed across the newline of **frame 8** (doom instruction 260,552,088)
because the next input read is the first one that carries a key event (RIGHT down).

All runs ended without divergence (`results/straddle_summary.json`; logs and per-run
json in `~/c4_runs/doom_indef/straddle/`):

| run | seed (doom instr.) | end (doom instr.) | translated steps verified | verified steps/s | full memory+stdout+host checks | frame-8 line hash | keyed input read (translated step 377,137,066) | stopped |
|---|---|---|---|---|---|---|---|---|
| fp64 + shim + bridge, 7 chained segments | 258,552,088 | 265,552,088 | **10,268,009** (7,000,000 doom) | 332.2–345.9 | 107 / 107 equal | machine == reference == committed `c4vm32` (`ea2797fa…`) | crossed | each segment at its doom-step boundary; every machine end-state digest equals the next segment's seed digest |
| fp32 + shim + bridge | 260,512,088 | 260,578,827 | **98,304** (66,739 doom) | 17.1 | 10 / 10 equal | same, equal | crossed | wall budget (5,751 s) |
| byte cell (fp64), bridge, no shim | 259,952,088 | 261,281,818 | **1,926,144** (1,329,730 doom) | 337.8 | 20 / 20 equal | same, equal | crossed | wall budget (5,701 s) |

The seven fp64 segments ran in parallel, each seeded from the reference state at its
start; the chain is "linked" because each machine's end state is byte-identical to the
next seed, so together they equal one continuous machine run over those 10.27M steps.
That is 53.8% of one frame period (frame 8 → 9 is 19,074,786 translated steps), run as
seven parallel processes of 68–74 minutes each.
Each seed checkpoint start took 282–301 s of reference prefix (not machine time).

What this shows and does not show:

- It shows the machine following the looping program through the end of one frame's
  output, the loop back-edge, a keyed input read and into the next tic and render,
  step for step.
- It does **not** show a frame produced by a machine from start to finish, several
  frames, or any frame rate. The frame-8 line the machine "printed" was mostly already in
  the seeded stdout buffer; the machine contributed its tail.
- Driver-side in these runs: the ABI translation including the signed-divide bridge; the
  byte-coherent memory shim (fp64, fp32) — the byte-cell run has no shim; the syscall
  services (file READ, LSEEK, FSTAT, PUTCHAR, PRTF, and now fd-0 input); checkpoint
  seeding; the stdout drain.

### 1.5 Is the state bounded? (measured)

**The machine.** One step maps (PC, AX, SP, BP, halt, memory) to the same tuple. There is
no step counter and no position input in `Fp64WholeFullISAVM.step` or
`Fp32LimbFullISAVM.step`.

**The memory log.** As designed, memory is an append-only log read by "latest matching
row wins, 0 if none". `vm_runtime.DirectCAMMemory` keeps that log literally — one entry
per step — and would grow without bound. The shipped runtimes do not use it:
`SortedWholeCAMMemory` (fp64) and `HalfLimbCAMMemory` (fp32) keep one row per address
ever written, i.e. the log already collapsed. So compaction exists and is the default.
`gate_compaction.py` checks that the collapse is state-preserving on the real machine,
at every memory read, on the first steps of the looping image (package memory, no shim):

| machine | steps | reads checked | full log vs runtime table vs periodically compacted log | rows: full log / runtime table / compacted log at the end |
|---|---|---|---|---|
| shipped fp64 | 60,000 | 360,000 | **0 mismatches** (29 compactions, 31,756 rows dropped) | 59,220 / 37,530 / 27,464 |
| shipped fp32 | 4,000 | 16,000 | **0 mismatches** (18 compactions, 11,335 rows dropped) | 36,790 / 35,391 / 25,455 |

The periodically compacted log also drops rows whose value is 0 (an absent address reads
0), which the runtime table does not; that is why it is smaller. The log starts with the
35,280 data-segment bytes.

**The byte shim** multiplies rows: each address written gets up to 7 composed cells
around it. **The byte cell** stores bytes, so its runtime table is the set of touched
64 KiB pages.

**Measured growth on the machines** (rows in the runtime memory table, and process RSS,
against step count; full curves in `results/straddle_summary.json`):

| run | runtime memory rows, start → end | RSS after seeding (steady) | peak RSS (checkpoint load) | stdout buffer max |
|---|---|---|---|---|
| fp64 segments (rows = shim cells, up to 7 per address written) | +0, +0, **+3,951** (the segment with the keyed input read), +500, +1,266, +632, +749 per 1M doom instructions; 2,619,451 → 2,623,402 at most | 245–320 MiB | 834–876 MiB | 128,298 B (one frame line, then drained) |
| fp32 | 2,619,451 → 2,620,543 (+1,092 in 98,304 steps) | 288–330 MiB | 1,068 MiB | 128,298 B |
| byte cell | 4,128,768 → 4,128,768 (63 touched 64 KiB pages × 65,536; constant) | 69–165 MiB | 682 MiB | 128,110 B |

So over this window the machine's memory table grows only with new addresses the program
writes (hundreds to a few thousand shim rows per million instructions), the byte cell's
table does not grow at all while the program stays inside its 64 pages, and RSS is flat.
All runs stayed under 1.1 GB RSS.

**The program leaks.** `program_growth.py` (reference alone, frames 3–11) shows the
highest nonzero heap address rising every frame: `0x1ae686e`, `0x1ae7366`, `0x1ae7bc6`,
`0x1ae8426`, `0x1ae8c86`, `0x1aea2e6`, `0x1aeac1e`, `0x1aeb47e`, `0x1aebcde` — 2,144
bytes on an idle frame, up to 5,728 on the first frame with a key. The port turns local
arrays and `alloca` into `malloc` calls on a bump allocator that never frees
(`doom_interactive.c`: `int alloca(int n) { return malloc(n); }`, and e.g.
`tmp = malloc((2) * sizeof(int))` inside functions). Bytes that became nonzero per frame:
297–358 idle, 5,945 on the keyed frame. Touched 64 KiB pages stayed at 64 for all 26
frames. So over a long run the machine's memory table grows linearly with frames because
the program's footprint does, not because of the log. A compaction that drops zero-valued
rows cannot reclaim leaked blocks that hold nonzero data.

**Driver-side buffers.** The stdout buffer grew 128,001 bytes per frame in the title
drivers. `common.Host` now hashes each frame and removes it from the buffer on both the
reference and the machine side; a chained hash keeps the whole stream comparable.

### 1.6 Limits (the N for each thing that has one)

| where | limit | status |
|---|---|---|
| fp64 / fp32 machine step function | none found: no counter, no position term; registers and addresses are 32-bit values held exactly (fp64 below 2^53; fp32 as 16-bit halves) | read from code; not a proof |
| census memory cell (`cells.MemoryCAMCell`) | "latest wins" is a hard select of the last matching row, with no numeric recency term, so nothing in the stored weights bounds the log length. A soft-attention realisation would need a recency term with finite precision; none is built for these machines | read from code |
| runtime memory table | one row per address ever written, at most 2^32; in practice host RAM (Python dict / lists) | measured growth above |
| the looping Doom program | heap top rises ≥ 2,144 B per frame toward the stack at `0x10000000`; about 240 MB of room at frame 11, so on the order of 10^5 frames before heap meets stack | *derived* from the measured rate; not run to exhaustion |
| unsigned DIV/MOD | first wrong result at the 886th instruction of the looping image without the bridge | measured |
| word-per-address memory | first wrong byte→word load without shim / byte cell: looping image doom instruction count 58,145,414 (translated step 83,957,939), an LI that should load `0x4f4f5254` ("TROO") and gets `0x54`; title image: 22,052,517 | looping image: measured on the pure-python value-per-slot model (`slot_hazard.py`), not on the machine; title: measured on the machine earlier |
| browser page, as committed | 4,000,000,000 VM instructions: frames stop after 657 | measured |
| browser render-fold path | traps "memory access out of bounds": frame 628 with idle input, frame 3,335 with a key pattern | measured, cause not diagnosed |
| browser hex-frame path, unmodified copy used by the WebGPU page | VM stdout buffer grows 128,335 B per frame (42.35 MB after 330 frames); wasm32 memory is capped at 4 GiB | growth measured; exhaustion not run |
| 0.5B model | 32,768 positions; see 1.7 | from docs |

### 1.7 The 0.5B model (Doom not run, by instruction)

From `docs/FEATURE_MATRIX.md` and `docs/AUTONOMOUS_VM_LONGRUN.md` (branch
`feat/vm-longrun`), what stands between `llmvm-qwen2.5-0.5b` and Doom:

1. **The program does not fit.** The program is held in the prompt at 8 tokens per
   instruction; the Doom image is 574,721 instructions against 32,768 positions. Fetch is
   verified for a few hundred instructions.
2. **No I/O opcodes** (READ, PRTF, OPEN, LSEEK, PUTCHAR are not in the build).
3. **Whole ISA is not complete** in the autonomous carrier (in-model DIV/MOD is a separate
   prototype; signed division would be needed as well).
4. **Live memory.** With the context-compaction protocol (host selects which of the
   model's own emitted frames stay in context; it never writes a token) the measured
   horizon is about 100–250 live words. Doom's live memory is about 2.1M nonzero bytes.
5. **Run length.** The longest compacted run measured is 2,859 steps (100,066 tokens,
   12 compactions, every token exact). Doom's first frame is 155M instructions.
6. **Rate.** 1.05 steps/s measured through the autoregressive loop.

END-anchored parking removed the 13,603-token park zero-crossing; it does not change any
of the six items.

## Part 2 — the site

### 2.1 What is published (fetched read-only, generic user agent, no credentials)

- `https://alexlitzenberger.com/` , `/blog/`, `/other/`, `/sitemap.xml`, `/robots.txt`:
  200. None of them links to a Doom or llmvm page; the sitemap has no such entry.
  `/llmvm/` is 404.
- `https://alexlitzenberger.com/doom/` and every path under it tried (`index.html`,
  `webgpu.html`, `fly.html`, `browser_doom.wasm`, `run/status`, `run/healthz`): **401**,
  with no `WWW-Authenticate` header. The page content could not be read, so what follows
  about it is from the repository, not from the live site.
- Repository evidence for what `/doom/` is: `analysis/browser_webgpu/web/draft.html` says
  its asset dir is "same-origin /doom/"; `webgpu.html` opens `/doom/run/stream`;
  `server.mjs` says "the linode nginx proxies /doom/run/" to `100.109.9.126:8790`; a user
  systemd unit `doom-run.service` runs `deno run --allow-all server.mjs` from the main
  checkout's `analysis/browser_webgpu` and is enabled.
- That backend is **not running now**: no process, nothing listening on
  `100.109.9.126:8790` (connection refused from this machine). The page's "workstation"
  mode therefore has nothing to stream from. The "your GPU" mode needs WebGPU in the
  visitor's browser.

### 2.2 What that demo executes

`webgpu.html`: the WASM VM (`browser_doom.wasm`, a plain Rust c4 interpreter) executes
every instruction and owns memory ("draft"). A WGSL kernel (`cellw.wgsl`) recomputes each
step's register transition with fp32 half-limb ALU cells (add/sub, bitwise by the §593
product, limb MUL, 32-iteration restoring DIV) and compares it with the draft. Memory
reads are taken from the draft. File-syscall steps adopt the draft's state unchecked.
The kernel's dialect is the WASM VM's (signed DIV/MOD, 8-byte slots, signed `LC`), not the
shipped package's. The page does not use the package fast path (`tier2_core.verify_pack`),
whose acceptance rule was shown to accept a wrong draft store across a segment seam
(`fastpath-adversarial`, REFUTED); but the page has the same class of gap by construction,
since no memory read or store is checked at all.

So, plainly: **the site does not run Doom on a canonical model.** It is not the forward
pass of `hf_release/c4-vm-minflop` or `c4-vm-minflop-fp32`, and it is not d3200. It is a
plain VM whose register arithmetic is re-checked by cells from the fp32 family.
`index.html` and `fly.html` in `analysis/browser_doom/web` have no transformer part at
all.

It is a gameplay loop (E1M1, keyboard), not a title screen.

### 2.3 Local verification

Headless Chromium 158 (Playwright), serving on `127.0.0.1` only
(`analysis/doom_site_check/headless_check.py`), and node for the same WASM + JS
(`node_soak.mjs`).

| check | result |
|---|---|
| WebGPU in headless Chromium | `navigator.gpu` exists, `requestAdapter()` returns null. **The WebGPU page could not be exercised in a browser.** |
| WebGPU page's cell arithmetic, node gate `browser_webgpu/doom_verify.mjs 200000000 --sha` | 200,000,000 steps, **0 mismatches**, 515,303 host-serviced steps adopted, first frame sha `615cc11b…`; 2.78M steps/s. This is the CPU mirror of the kernel, not the WGSL kernel itself |
| frame gate in the browser, committed build | plain path 26/26 frames equal the `c4vm32` reference; fold + present path 26/26 |
| frame gate in the browser, fixed build | plain path 26/26; fold + present path 26/26 |
| committed `index.html` (fold path, 4e9 cap), node | frames stop after **657** frames at instruction 4,000,000,000; no error, the page would just freeze |
| committed WASM, cap lifted, fold path, node | key pattern: trap at frame **3,335**; idle: trap at frame **628** (same on the rebuilt WASM, so not caused by the changes here) |
| fixed build, plain path, node, idle, 300 s | **1,986 frames**, no fault, wasm memory constant at 283.44 MiB, stdout buffer ≤ 344 B |
| fixed build, plain path, node, key pattern, 900 s | **4,988 frames**, 64,279,000,000 instructions, no fault, wasm memory constant at 283.44 MiB, stdout buffer ≤ 360 B |
| unmodified `browser_webgpu/web/c4vm.js` + WASM, hex-frame path, node, 60 s | 330 frames; stdout buffer 42,350,568 B and wasm memory 283 → 411 MiB (grows per frame) |
| browser soak, committed build | 401 frames at 31.5 s, then "Page crashed" |
| browser soak, fixed build, fold path | 1,316 frames at 102.7 s (past the old cap), then "Target crashed" |
| browser soak, fixed build, plain path (default) | 2,486 frames at 374.6 s, 4.5–8.1 fps; JS heap 1.3–26.2 MiB, browser RSS 852–892 MiB, no console errors; the driver process then ended without a traceback before its 420 s were up |
| browser soak, fixed build, plain path, with a control tab (a 100 ms timer page) | ran the full 420 s: **2,660 frames** (5.9–6.5 fps), no crash, no page error; JS heap 1.2–26.6 MiB, browser RSS 950–980 MiB; the control tab ticked throughout (`results/headless_soak_plain_control.json`) |

The three earlier browser sessions each ended abnormally and at different times; the
fourth (with the control tab) did not, on the same build and page. The cause of the
earlier exits was not determined; with the fourth run clean it looks like the loaded host
or the headless driver rather than the page, but that is not shown. No console error or page error was recorded in any of them, and browser
RSS and JS heap were flat. The same WASM and JS ran to completion in node.

### 2.4 What was built for the site (local only)

1. `analysis/browser_doom/web/c4vm.js`: the default instruction cap is removed (the VM's
   counter is a u64); a `drainConsumed()` step drops stdout bytes already scanned and
   stdin bytes already read.
2. `analysis/browser_doom/src/lib.rs` + rebuilt `web/browser_doom.wasm`
   (`./build_wasm.sh`): two exports, `bd_stdout_drain(n)` and `bd_stdin_compact()`. The VM
   never calls them; a host that does not call them sees the old behaviour.
3. `analysis/browser_doom/web/index.html`: defaults to the plain interpreter path;
   `?fold=1` selects the faster render-fold path; a VM trap is shown in the status line
   instead of freezing silently.

`analysis/browser_webgpu/web/` (the directory the site appears to serve) was **not**
changed: its page could not be verified here without a WebGPU adapter. Also unchanged:
`web/aot.js` (the AOT engine `fly.html` can select) still has the 4,000,000,000 default
cap, and `fly.html` still uses the fold path otherwise; neither was soaked.

**A replacement page that runs a canonical machine was not built.** At the measured
~337 verified steps/s (fp64 lockstep) a frame is about 16 hours on the fp64 package, so a page that honestly
runs the package step function would not show motion. What it would need: the package's
step function (fetch, decode, dispatch, ALU cells, memory read) ported to WASM or WGSL
and gated against `Fp64WholeFullISAVM.step` on real Doom states; byte-addressed memory
(the byte cell); signed DIV/MOD (the bridge or new cells); and then a measured rate.

### 2.5 Steps for the owner to publish

Nothing below was done. The static-file location on the web server is not recorded in
this repository or in shell history, so step 3 names what to look for.

1. Review and merge `doom/indefinite-and-site` (or cherry-pick the three
   `analysis/browser_doom` files).
2. Decide which page `/doom/` should be. For the plain page: the files are
   `analysis/browser_doom/web/{index.html,c4vm.js,browser_doom.wasm,playpal.json}` plus
   `doom_interactive_level32.c4img` and `doom1.wad` from `analysis/browser_webgpu/web/`
   (`serve.sh` expects them next to `index.html`; they are not in `browser_doom/web`).
3. On the web server (ssh host alias `linode` / `webserver`): find the nginx `location
   /doom/` block and its root or alias; copy the files there. Keep or remove the auth on
   `/doom/` as intended — today every request without credentials gets 401, so the public
   cannot see any demo.
4. If the WebGPU page stays: apply the same two changes to
   `analysis/browser_webgpu/web/c4vm.js` and its WASM copy (stdout drain; it has no
   render fold), then check the page in a WebGPU browser for at least several thousand
   frames, since that could not be done headless here.
5. For the page's "workstation" mode: `systemctl --user start doom-run.service` on the
   workstation (it is enabled but not running), confirm `curl
   http://100.109.9.126:8790/healthz`, and confirm nginx still proxies `/doom/run/`.
   Note it runs from the **main checkout**, so it serves whatever is checked out there.
6. Put the caption right: the page text says "Doom on the TRANSFORMER"; what runs is a
   WASM VM with fp32 ALU-cell verification of register transitions, memory taken from the
   draft.
7. Load the public URL in a browser with WebGPU and in one without, play for several
   minutes, and watch the frame counter pass 700 (the old cap) and 3,400.

What these steps publish is a page that runs indefinitely (tested to 4,988 frames in node
and 2,660 in headless Chromium) but **does not run a canonical model**. No step list can
publish "Doom on a canonical model, running indefinitely, in the browser" today: the only
canonical-machine Doom execution is the CPU lockstep in Part 1 at about 340 steps/s, and
the port listed just above (package step function in WASM/WGSL, byte memory, signed
DIV/MOD, gated on real Doom states) has not been built. Until it is, the honest caption
is the one in step 6.

## Part 3 — what happened to the realtime Doom work

Owner's question: "what happened to the doom stuff with all the optimizations to be able
to run realtime". A delegated audit read `docs/VARIANTS_INDEX.md`, the recovered docs and
the code on the variant refs, and reran two harnesses on CPU. Its findings, with labels:

**None of the realtime figures ran on the current canonical package machines, and none of
the transformer figures timed a transformer producing a Doom frame.** The code is on
variant / recovered refs, not merged.

| item | what actually ran | what the number is | on this branch? | Doom scope |
|---|---|---|---|---|
| Title 57.8 fps (`variants/minflop-doom-title-realtime`) | the nibble VM (`lib_neural.build_lib_model_streaming`, 264 blocks, d=1464) with a precomputed draft schedule | timed loop = the first 4,794 steps of Doom boot replayed from a draft schedule, plus a native `draw_patch` blit; the `2e883404` hash comes from a separate native run | no (`c4_min/doom_drawpatch.py`, `run_c4_min` missing; needs CUDA and `c4_doom`) | title only |
| Gameplay 6.3 / 12.7 fps (`variants/minflop-doom-gameplay-attnfused`) | `examples/clever_vm_runtime.CleverVM`, the base-ISA ancestor of the package class, not the package | per-step microbenchmark × 5.31M steps; lanes at PCs sampled from an opcode histogram, random memory; the timed O(1) CAM's `write()` is `pass` | harness no; its imports resolve | no frame executed |
| Spec-verify 53.8 / 67.6 fps (`c4_min/doom_gameplay_realtime.py`, only on `refs/recovered/all/5f41b8c3…`) | draft: a native C interpreter; verify: `CleverVM` op-gather / Triton megakernel | `1000 / max(draft_ms, steps × 0.00416 µs)` from constants; the verify bench never consumes the draft's steps; 2 GPUs modelled as verify ÷ 2; the doc's own sequential figure is 0.13 fps | no | one render span, draft only |
| d3200 36–42 / 67–77 fps | Qwen2 d3200 sparse VM | per-op timing × 3,668 residual emits after a 1,448× render fold; retired — 37/76 on real Doom operand states, 8-bit memory, host-driven | harness file present | no frame |
| Browser 23 fps | plain Rust / WASM interpreter with render folds, no transformer | real E1M1 frames, 26/26 identical to the reference | yes | looping gameplay |

All figures in the table are as stated in the cited docs, *not rerun*. Hardware, from
those docs: the title, gameplay-attnfused and spec-verify figures were timed on this
workstation's NVIDIA RTX A5000 (24 GB) GPUs ("2-GPU" = both of its A5000s, or one timing
halved); d3200 likewise on the same pair. The browser figure is node/V8 on CPU.

Per variant — which machine, does its harness still run on this checkout, what porting
to the canonical looping Doom needs:

| variant | machine it ran on | harness on this checkout | port to fp64 / fp32 looping Doom |
|---|---|---|---|
| `minflop-doom-title-realtime` 57.8 fps | nibble VM (264 blocks), 1 A5000 | **no**: `c4_min/doom_drawpatch.py` and `run_c4_min` absent; its per-step harness, extracted from the variant ref to `/tmp`, still runs on CPU (numbers below) | DRAWPATCH fold re-derived for the gameplay image (title fold does not cover DRAWCOL/DRAWSPAN); a schedule from a draft in package semantics; a batched kernel for the package step |
| `minflop-doom-gameplay-attnfused` 6.3 / 12.7 fps | `CleverVM` (base-ISA ancestor), A5000 | harness file not on this branch; extracted copy runs on CPU, its four L∞ = 0 gates pass (below); imports resolve | port the fused kernel to the full-ISA package datapath (wide MUL, DIV/MOD, syscalls, fp32 limbs) and gate against package `step()` on real Doom states |
| min-param spec-verify 53.8 / 67.6 fps | draft: native C; verify: `CleverVM` op-gather / Triton, A5000(s) | **no**: `c4_min/doom_gameplay_realtime.py` only on `refs/recovered/all/5f41b8c3…`; its snapshot directory is gone, not run | a draft emitting package-semantics per-step state (unsigned DIV + bridge, byte shim / byte cell), the verify consuming those steps, and a memory-read check — the shipped tier-2 `verify_pack` accepts a wrong draft store across a segment seam (`~/c4_runs/proof_queue/done/fastpath-adversarial.json`, REFUTED), so draft-trusted memory is a real hole, not a formality |
| browser WASM 23 fps | Rust/WASM interpreter, CPU, no transformer | **yes**: rerun here in node under load ~200 — fold path 3,335 frames in 211 s (≈15.8 fps) then traps; plain path 4,988 frames in 900 s (≈5.5 fps), no fault | not a transformer; nothing to port. It is the draft the WebGPU page verifies against |
| d3200 36–42 / 67–77 fps | Qwen2 d3200 sparse VM, 2 A5000 | harness file present; **retired** (37/76 on real operand states) — not run | none: retired from the canonical set |

What each optimization skips or trusts:

- **Render / DRAWPATCH fold:** replaces the pixel loops with a host-native
  superinstruction; the model does not execute those steps (title 6,627,391 → 4,796
  steps; gameplay only 1.68×).
- **Draft + verify:** a host interpreter runs first; memory reads are taken from the
  draft; only register transitions are recomputed.
- **WebGPU verify (the 18.02B-step run):** fp32 ALU cells only; file-syscall rows adopt
  the driver's state.
- **Megakernel / op-gather / attention fusion:** host-side re-dispatch of the same
  arithmetic, gated L∞ = 0 against `CleverVM.step` on synthetic lanes.
- **2 GPUs:** a halving assumption, or draft‖verify pipelining.

Rerun today by the audit (CPU; harness files extracted from the variant refs into `/tmp`,
nothing in the repo modified):

- title per-step harness, `--batches 1,4096,65536`: fp32 9,295 µs/step at B=1, 8.70
  µs/lane at B=4,096, 3.15 µs/lane at B=65,536; fp64 6,695 / 11.67 / 4.72. It still runs.
  The "fps" line it prints is its own per-lane × 4,796 arithmetic; no frame was run.
- gameplay per-step harness, B=4,096: all four L∞ = 0 gates pass; baseline 5.75, fused
  3.26, int-KV 3.10, fully fused 1.56 µs/step/lane.
- Not run: the title end-to-end pipeline (missing modules, needs a GPU) and the
  consolidated spec-verify module (its snapshot directory is gone).

What applying them to the canonical fp64 / fp32 machines on the looping image would need:

- **Step-fold:** DRAWCOL / DRAWSPANF / DRAWPATCH as macro opcodes, the matcher re-derived
  for this image and its ABI translation, writing through byte-addressed memory. The
  package then no longer executes those steps; the measured gameplay fold is 1.68–2.2×.
- **Speculative verify:** a draft that emits per-step PC/AX/SP/BP and the resolved reads
  in the package's semantics (word memory or byte cell, unsigned DIV plus the bridge).
  Memory is then draft-trusted unless the CAM read is verified too.
  `docs/FEATURE_MATRIX.md` already reports a sync-free verify tier for the shipped fp64
  machine on the 1,096 corpus; it has not been run on Doom.
- **Megakernel / batched kernel:** port the kernel to the full-ISA datapath (wide MUL,
  DIV/MOD, syscalls; fp32 limbs) and gate it against the package `step()` on real Doom
  states rather than sampled PCs.
- **Memory under any of these:** the driver shim `bytecam.ByteCells` is wrong for word
  stores at 2^32−4 … 2^32−1 (wraparound; `bytemem-shim-wrap`, `bytemem-z3-shim-wrap`
  REFUTED) — the looping image never stores there (stack top `0x10000000`) and the
  lockstep memory compares below would have caught it, but a fast path that trusts the
  shim must exclude or fix that range. The byte cell is proven for fp64 (Lean, any store
  sequence; built-cell exhaustive checks) and **refuted at float32** (`bytemem-fp32`:
  address `0x01000001` decomposes wrong), so an fp32 byte-cell variant needs a different
  address encoding first. The byte-cell runs here are fp64; the fp32 runs use the shim.

Measured today for comparison: the canonical fp64 package, one step per Python call,
about 337 (332–346 per segment) verified steps/s on this loaded host; one gameplay frame is about 19.1M
machine steps.

## Files

- `c4_min/doom_indefinite/common.py` — image loader, input rule, frame detection, stdout
  drain, reference class (unsigned DIV/MOD), machine builders (fp64, fp32, bytecell).
- `translate_signed.py`, `gate_signed_div.py` — the signed DIV/MOD bridge and its gate.
- `gate_compaction.py` — full log vs runtime table vs compacted log.
- `ref_frames.py` — reference alone, frame hashes against the committed json, checkpoints.
- `run_loop.py`, `launch_straddle.py`, `collect_straddle.py` — lockstep runs, the chain.
- `program_growth.py` — where the program's memory grows.
- `analysis/doom_site_check/headless_check.py`, `node_soak.mjs` — browser and node checks.
- Run directory (not committed): `~/c4_runs/doom_indef/`.

## Not done

- No machine produced a whole frame; no multi-frame machine run; no frame rate.
- The fp64 continuous title run (`~/c4_runs/doom_fp64_continuous/`) was left alone.
- No signed DIV/MOD cell, no byte cell in a package, no package change.
- The render-fold trap and the abnormal browser exits were not diagnosed.
- The WebGPU page was not exercised in a browser (no adapter headless).
- The live `/doom/` page was not seen (401).
- Nothing was deployed, pushed or uploaded.
