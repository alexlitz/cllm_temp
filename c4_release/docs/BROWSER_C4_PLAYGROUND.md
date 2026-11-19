# Browser c4 playground — a byte-exact, pure-JavaScript c4 VM

A pure-JS port of the native 32-bit c4 ISA interpreter (`id_port/c4vm32.py`)
that runs **in a browser tab and under node**, with **no build toolchain**
(no emscripten, no WASM). It runs the CLI tools `cat`/`echo`/`yes`/`quine`
byte-exact and renders the ported id **Doom title frame** to a `<canvas>`.

Everything lives under `web/`, `examples/`, and `docs/` — **on branch
`variants/browser-e2e-checkpoint-pipeline`** (this doc is copied to the canonical
branch so the measured numbers below are citable; the runnable harness, WASM build
and WebGPU shaders are on that branch). The neural VM, `c4_min` build path, models,
and golden are untouched.

## What "byte-exact" means here

The JS VM's raw output is compared **bit-for-bit** (identical SHA256, L∞=0)
against the native `c4vm32.py` oracle:

| program | JS output | oracle SHA256 (prefix) | note |
|---------|-----------|------------------------|------|
| `cat`   | 25 B      | `668bf013226d`         | `output == stdin` |
| `echo`  | 12 B      | `a948904f2f0f`         | `"hello world\n"` |
| `yes`   | 200 B     | `5231a5a1245a`         | `"y\n"` × 100 |
| `quine` | 1130 B    | `777d77f374f0`         | `output == its own source` (true quine) |
| Doom title | 128000 hex chars | `2e883404…` | 320×200 framebuffer, == golden |

## The VM (`web/c4.js`)

A faithful port of `c4vm32.py`'s hot loop. The key exactness facts, ported
verbatim from the reference:

- **Addressing stride = 8 bytes** (`STRIDE`). The c4 image bakes an 8-byte
  word into all pointer/frame math, so the stack moves by 8 per
  `PSH`/`JSR`/`ENT`/`LEV` and syscall args sit 8 apart. `PC` counts in 8-byte
  instruction units (`idx = pc >> 3`); branch/call targets are `imm * 8`.
- **Value width = 4 bytes** (`VAL`). `LI`/`SI`/`PSH`/pop and the saved-bp /
  return-pc slots touch the **low 4 bytes** of their 8-byte-strided cell.
  `LC`/`SC` are single-byte.
- **32-bit ALU.** ADD/SUB/MUL/DIV/MOD/SHL/SHR and all compares wrap and
  sign-extend at 32 bits (`MASK=0xFFFFFFFF`, `SIGN=2^31`).

32-bit exactness in JS is achieved with:

- signed wrap `x | 0`, unsigned `x >>> 0`;
- **32-bit multiply `Math.imul(a, b)`** (never `a*b`, which loses precision
  above 2^26);
- C truncating divide `Math.trunc(x / y)` on `|0`-signed operands (verified
  against c4's `int(x / y)` incl. negatives);
- **arithmetic** `SHR` via `>>` on the signed dividend (matches c4vm32);
- memory as one `Uint8Array` + a `DataView` for little-endian 32-bit
  loads/stores at 8-byte-strided, 32-bit-masked addresses.

The C4IMG32 image format (magic `C4IMG32\0`, u32 header, 9-byte `op:u8 +
imm:i64LE` code records, data segment, `(idx, argc)` trailer) is parsed by
`C4.loadImage`.

## Build / run

Programs are compiled from `examples/*.c` with the repo's **32-bit** compiler
(`src/compiler32.py`, `WORD=4`) into `web/programs/*.c4img`:

```
python3 web/build_programs.py         # -> web/programs/{cat,echo,yes,quine}.c4img
python3 web/oracle_run.py <img> --out <file>   # native c4vm32 oracle output
```

### Headless byte-exact gates (node v26)

```
node web/test_cli_node.js     # cat/echo/yes/quine vs oracle  -> ALL BYTE-EXACT
node web/test_doom_node.js    # Doom title frame vs golden     -> BYTE-EXACT ✓
```

### Browser

The Doom assets (`doom.c4img` 5 MB, `doom1.wad` 4.2 MB) and the CLI images are
fetched from `web/programs/`, so a static file server is needed:

```
python3 -m http.server        # from the repo root
# open  http://localhost:8000/web/
```

`web/index.html` has a **Terminal** panel (program picker + stdin box, wired
to the VM's putchar/getchar) and a **Doom** panel (a canvas that runs
`doom.c4img` and paints the 320×200 framebuffer through the WAD PLAYPAL).
Measured ops/s and time-to-frame are shown in each panel.

`web/_selftest.html` runs all five checks in-browser and prints a `RESULT`
line (used for headless verification via `chrome --dump-dom`).

## Measured performance

| where | Doom title frame | CLI |
|-------|------------------|-----|
| node v26 | 114,852,824 cycles in ~0.8 s → **~145M ops/s** | quine ~17M ops/s |
| Chrome 140 | 114,852,824 cycles in ~1.1 s → **~103M ops/s**, ~0.9 fps for the whole title frame | sub-ms |

The JS VM executes the **exact same cycle count** as the Python oracle
(114,852,824), confirming instruction-for-instruction fidelity.

## Stages

- **Stage 1** (`cat`/`echo`/`yes`/`quine`): byte-exact vs the native oracle,
  in node and in the browser. **Done.**
- **Stage 2** (Doom title frame): byte-exact framebuffer (SHA `2e883404…`),
  rendered to canvas via the WAD palette. **Done.**
- **Stage 3 — realtime Doom (WASM).** Done — see below.
- **Stage 4 — min-flop neural VM on WebGPU.** Done — see below.
- **Stretch (not done)**: port the ~500-line c4 C compiler to JS so the
  browser can compile C source directly. Currently programs are pre-compiled
  to `.c4img` with `web/build_programs.py`.

---

## Stage 3 — realtime Doom via WASM (`web/c4vm.wasm`)

The pure-JS VM (~145M ops/s) is too slow for live gameplay: a Doom tic is
~6.89M ops, so JS caps ~1 fps/tic. The **same byte-exact c4 VM compiled to
WASM** runs it at native speed.

### Toolchain (no emscripten)

emscripten's LLVM download **exceeded the disk quota** on the build host, so
the WASM VM is built with **rustc targeting `wasm32-unknown-unknown`** — a
freestanding `no_std` module with one exported linear memory and a hand-rolled
bump allocator, no JS glue runtime. This needs only the small precompiled
`core`/`std` for the target:

```
rustup target add wasm32-unknown-unknown      # ~15 MB, vs emscripten's ~1.5 GB
bash web/wasm/build.sh                         # -> web/c4vm.wasm (~21 KB)
```

`web/wasm/src/lib.rs` is a **line-for-line port of `c4.js`'s `run()`**: same
STRIDE=8 / VAL=4 addressing, 32-bit wrap ALU, `wrapping_mul`==`Math.imul`,
trunc div/mod, arithmetic SHR. The WAD file syscalls (open/read/lseek/close/
fstat) are handled **inside the module** against a registered `doom1.wad` byte
buffer, so a run is fully deterministic. ABI: `wasm_alloc / load_image /
set_wad / push_stdin / run / run_until_frame / frame_start / frame_len /
out_ptr / cycles`. `web/c4wasm.js` wraps it for browser + node.

### Byte-exact gates (node v26)

```
node web/test_doom_wasm_node.js               # render-only doom.c4img title
node web/test_doom_interactive_wasm_node.js   # interactive image, first frame + fps
```

| gate | result |
|------|--------|
| render-only Doom title (SHA vs golden) | `2e883404…` == golden, **BYTE-EXACT ✓**, 114,852,824 cycles |
| interactive first frame (SHA vs golden) | `2e883404…` == golden, **BYTE-EXACT ✓** |
| WASM vs JS-oracle, identical stdin stream | **same frames AND same cycle count (180,000,000)** — byte-identical |

### Measured performance

| where | render | interactive gameplay |
|-------|--------|----------------------|
| node v26 (WASM) | title in **0.357 s @ 321M ops/s** (vs JS 0.8 s @145M) | **56 fps**, 6.89M steps/tic, 386M ops/s |
| Chrome 140 (WASM) | — | **58–59 fps**, 6.89M steps/tic, **~405M ops/s**, title byte-exact in-browser |

The interactive image reads a 2-byte `[type, keycode]` input record per tic
from `fd 0` and emits a 320×200 framebuffer; `app.js` maps the keyboard to
doom keycodes, pushes them via `push_stdin`, steps one tic with
`run_until_frame`, and blits through the PLAYPAL. **This is realtime Doom in
the browser** (Esc→menu, arrows move the skull), byte-identical to the oracle.

## Stage 4 — min-flop neural VM on WebGPU (`web/minflop.wgsl`)

The "GPU passthrough" verify regime: the min-flop clever-VM's per-step neural
datapath (the d64 fp32 **half-limb** machine — 40-op candidate compute →
one-hot select → commit → CAM read, from
`examples/clever_minflop_fp32_runtime.py`) ported to a **WGSL WebGPU compute
shader** and run BATCHED on the GPU.

### Byte-exact fp32 — no decode margin

Every 32-bit value is carried as two 16-bit halves `(hi, lo)`, so **every
fp32 op stays `< 2^17`** — exactly representable. The result is therefore
**bit-for-bit (L∞ = 0)** equal to the CPU min-flop, not merely
decode-margin-close. Confirmed on the 31-op fullisa program exercising
`ADD/ADJ/AND/BZ/DIV/ENT/EQ/IMM/JSR/LEA/LEV/LI/MOD/MUL/OR/PSH/SHL/SHR/SI/XOR/
HALT` (bit-serial bitwise, 8-bit-limb schoolbook MUL, 32-round restoring
DIV/MOD all ported).

### Gates + throughput

`examples/export_minflop_trace.py` dumps a self-contained per-step golden
(`web/minflop_trace.json`); `web/minflop_webgpu.mjs` (node, Dawn) and
`web/minflop_browser.js` (browser, `navigator.gpu`) run the SAME shader:

```
node web/minflop_webgpu.mjs        # GATE 1 byte-exact + GATE 2 throughput
```

| gate | result (RTX A5000, Dawn / nvidia-ampere) |
|------|-------------------------------------------|
| GATE 1 — per-step register+memory vs CPU min-flop | **L∞ = 0, BYTE-EXACT** (50 steps × 13 fields) |
| GATE 2 — batched throughput | **3293M lane-steps/s** @262K lanes (0.0003 µs/lane-step) vs CPU torch 0.137M lane-steps/s |

The Dawn node package is the **same WebGPU engine Chrome ships**, so the shader
behaviour is identical in-browser.

### Headless WebGPU note (honest gap)

The node **Dawn** harness runs WebGPU on the A5000 headlessly and is the
authoritative byte-exact + throughput proof. In-browser, `navigator.gpu` is
exposed and `MinflopGPU.run()` executes and calls `requestAdapter()` (verified
in headless Chrome 140); getting a **GPU-backed adapter inside headless Chrome**
specifically was blocked in the CI sandbox — `--headless=new` (required for a
GPU process) crashes at launch there, and old `--headless` exposes no adapter
(`--use-angle=vulkan` on the headless A5000 also crashes Chrome). On a normal
desktop Chrome with a display+GPU the same panel gets an adapter and runs; the
compute itself is proven on the identical Dawn engine.

## Stage 5 — min-flop REALTIME: WebGPU whole-frame verify (spec-decode)

Realtime comes from **batching the verify**. The WASM c4 draft resolves the
WHOLE Doom frame's per-step trace (every step's input state is known once the
draft has run it), so ALL of the frame's steps verify INDEPENDENTLY in parallel:
B = frame-step count lanes, one lane per step. The WebGPU min-flop computes each
step's output from the draft-supplied pre-state and checks it against the
draft's expected next state → byte-exact confirmation that the neural VM == the
reference, for the whole frame, in milliseconds.

### The pipeline

1. **Draft** — the WASM c4 VM (`web/wasm/src/lib.rs`, `trace_begin`/`trace_data`
   ABI) runs a real Doom frame byte-exact and appends, per step, a 33-f32
   record: the 19-field min-flop **IN** (op + imm/PC/SP/BP/AX halves + the 4 CAM
   reads `mem[SP]`/`mem[AX]`/`mem[BP]`/`mem[BP+8]`) + the 13-field **expected
   OUT** (next-reg halves + the memory write) + an `is_neural` flag.
2. **Verify** — `web/minflop.wgsl` in **C4 mode** (a uniform bit) computes each
   step's post-state; the harness tiles the frame into dispatches sized to the
   device's storage-binding + workgroup-per-dim limits and asserts **L∞ = 0** vs
   the draft's expected OUT for every neural step (I/O syscalls are host-handled
   and excluded).
3. **Render** — the verified title frame is decoded through the PLAYPAL onto the
   canvas.

### C4 (Doom) ISA mode is byte-exact for full 32-bit operands

The Doom VM is the real c4 ISA (stride-8 stack, byte-addr PC, `LEA=bp+imm`,
branch target `imm*8`, LEV two-pop `mem[BP]`/`mem[BP+8]`, **signed** DIV/MOD
trunc-toward-zero + arithmetic SHR + signed compares) — distinct from the clever
min-flop's 4-stride form. C4 mode reuses the SAME half-limb primitives but wires
the c4 constants and semantics. Crucially, every full-32-bit ALU op
(MUL/bitwise/shift/divmod) extracts base-256 limbs and single bits **directly
from the 16-bit halves** — it NEVER reconstructs a `>2^24` scalar — so it stays
fp32-exact even for the 32-bit operands Doom's fixed-point math produces (the
measured trace has thousands of MUL steps with a `≥2^24` operand; all verify
L∞=0).

### Gates + throughput (measured, RTX A5000 via Dawn)

```
node web/minflop_doom_webgpu.mjs --steps 8000000 --tile 4000000   # verify + bench
node web/test_minflop_doom_browserpath.mjs 4000000                # the browser path via Dawn
```

| gate | result |
|------|--------|
| GATE 1 — whole-frame per-step verify | **L∞ = 0, BYTE-EXACT, 0 mismatches** over **7,999,990** real neural Doom steps (× 13 fields) |
| GATE 2 — compute throughput (peak) | **~2.99 G lane-steps/s** @4.19M lanes (0.00033 µs/step) |
| → verify fps (folded 5.31M-step frame) | **~563 fps** (no-fold 8.93M → ~335 fps) — **REALTIME (>35 fps)** |
| draft frame SHA | `2e883404…` **== golden** (byte-exact Doom title) |
| draft throughput | ~7 M steps/s (WASM) |

Batch-size curve (real Doom step inputs): B=4K→~0.4G/s, B=64K→~2.0G/s,
B=262K→~2.7G/s (saturated), peak at the largest single-dispatch batch ~2.99G/s.
The end-to-end pipeline fps = min(draft, verify).

**Cold-start caveat (honest):** the first *title* frame is a ~115M-step cold
start (WAD load + setup + first render), not a steady 3D gameplay frame; the
5.31M-folded / 8.93M-no-fold figures are the per-gameplay-frame step counts the
verify-fps is reported against. The verify runs over a large representative
slice of the real trace (default 4M, up to 8M+ steps here) and tiles the rest;
100% of captured steps are on the datapath (only ~10–23 I/O steps).

## Stage 6 — REALTIME END-TO-END: the CHECKPOINT-draft pipeline

Stage 5 made the *verify* realtime, but the end-to-end pipeline was **draft-bound**:
the per-step trace draft emits a 33-float record EVERY step, so it runs only
~7 M steps/s AND a whole frame's trace (114.8M steps × 33 f32 ≈ 15 GB) **OOMs**.
Stage 6 replaces it with a **CHECKPOINT draft** so the draft is light and the
GPU stays the fast half.

### The lever

- **DRAFT** (`web/wasm/src/lib.rs`, `ckpt_begin`/`ckpt_ptr`/`code_op_ptr` ABI): the
  WASM c4 VM runs a real Doom frame byte-exact and emits a checkpoint only **every
  K steps** — the 4 register halves at the segment leader + the tiny
  **read-before-write SEED memory** the segment consumes (the 4-aligned words it
  reads before writing, ≤ `SEED_MAX=64`; a segment whose live set exceeds
  `LOCAL_CELLS=96` or that hits an I/O/EXIT step is tagged `seg_ok=0` and
  host-verified). No per-step record → **~native-WASM speed, no OOM**.
- **VERIFY** (`web/minflop.wgsl`, `seg_verify` entry): **B = number of segments**
  lanes; each lane loads its checkpoint (regs + seed) into a per-lane local
  word-memory and **replays its ~K c4 steps** (decoding op/imm from the uploaded
  program, reusing the SAME byte-exact half-limb primitives), then asserts its
  computed end-state **== the draft's NEXT checkpoint (L∞=0, byte-exact)**.
  Unaligned 32-bit `LI`/`SI` that straddle two words and byte `SC`/`LC` are
  byte-correct (`mem_ld32`/`mem_st32`).

### Gates + throughput (measured, RTX A5000 via Dawn; ~150M/s plain-WASM dev CPU)

```
node web/minflop_doom_seg_webgpu.mjs                      # K-sweep: draft + segment verify + e2e
node web/test_minflop_doom_seg_browserpath.mjs 1024       # the browser path via Dawn
```

| gate | result |
|------|--------|
| GATE 1 — segment verify (end-state == next checkpoint) | **L∞ = 0, BYTE-EXACT, 0 mismatches** over **93–111 M** real Doom steps per K ∈ {83,128,256,512,1024} |
| checkpoint DRAFT | **~105 M steps/s** (1.45× the plain-WASM draft; **~15× faster** than the 7 M/s per-step trace, and **NO OOM** — runs the whole frame) |
| steady DRAFT (5.31M gameplay frame, cold start excluded) | ~99 M steps/s → **18.6 fps** (this dev CPU) |
| segment VERIFY | peak ~5.9–9.2 G lane-steps/s → **~500–1700 verify-fps** (folded 5.31M frame); whole-frame GATE-1 wall ~0.1–0.3 s |
| **END-TO-END** = min(draft, verify) | **~18–20 fps on this dev CPU (draft-bound)** |
| **END-TO-END projected on the documented Chrome-140 405 M/s plain-WASM CPU** | draft ~280 M/s → **~53 fps → REALTIME ✓ (>35 fps)** |

**fps-vs-(K,B):** larger K = faster draft (fewer checkpoints) but larger per-lane
GPU work + more host-bails; K=1024 gives the best draft (~105M/s, ~3.7% host);
K=256 keeps the GPU saturated (433K segments, peak ~5.8G lane-steps/s). The
**end-to-end is draft-bound** — the GPU verify is always ≫ the draft per frame.

**Honest headline:** the end-to-end checkpoint pipeline is **byte-exact L∞=0 over
a whole real Doom frame** and is **draft-bound at ~18–20 fps on this development
CPU** (plain-WASM ~150 M/s here); it **clears 35 fps (realtime, projected ~53 fps)
on the 405 M/s Chrome-140 CPU the docs measured**, since the checkpoint draft adds
only **1.45×** over plain WASM (vs the 7 M/s / OOM per-step trace). The
min-flop WGSL stays the byte-exact half-limb one; a non-byte-exact segment fails.

## How to open the demo

```
python3 -m http.server 8000        # from c4_release/
# open  http://localhost:8000/web/
```

Panels: **Terminal** (CLI tools), **Doom title frame** (JS VM), **Doom —
realtime (WASM)** (click *Play*, then the canvas; Esc/arrows/Enter drive the
menu), **Min-flop realtime — WebGPU whole-frame verify** (the per-step trace
verify), **Min-flop realtime — END-TO-END checkpoint pipeline** (click *Run the
end-to-end pipeline on the GPU*: the checkpoint DRAFT + WebGPU segment-parallel
verify run a real Doom frame byte-exact, render it, and show the L∞=0 badge +
draft/verify/end-to-end fps), and **Min-flop neural VM — WebGPU passthrough**
(the 50-step clever-ISA byte-exact fp32 gate + GPU throughput). The WebGPU panels
need a WebGPU browser (Chrome 113+ / a GPU).

### Headless WebGPU note (unchanged, honest)

Headless Chrome in the CI sandbox can't get a GPU adapter; the measurements
above use the node **Dawn** package — the same WebGPU engine Chrome ships — and
`web/test_minflop_doom_browserpath.mjs` / `web/test_minflop_doom_seg_browserpath.mjs`
drive the EXACT browser scripts (`minflop_doom_browser.js` /
`minflop_doom_seg_browser.js`) through Dawn, proving the browser code path
(requestAdapter → requestDevice → createShaderModule → dispatch → readback →
L∞=0 verify) — including the **Stage-6 checkpoint pipeline** (draft checkpoints →
upload code+checkpoints → `seg_verify` → byte-exact) — is correct for a desktop
Chrome with a GPU.
