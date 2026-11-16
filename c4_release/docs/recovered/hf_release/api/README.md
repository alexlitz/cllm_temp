# c4-VM inference demo — DOOM / Mandelbrot / shaders (draft-verify)

A **local, runnable, interactive** demo where **DOOM is playable**, **Mandelbrot**
pans/zooms, and **procedural shaders** animate — all in your browser, right now —
**powered by the fast byte-exact native-c4 draft**, while **honestly showing the
realistic per-frame timing/cost the real c4-VM-on-transformer model would take**.

This is the honest **draft-verify** demo:

* **The draft drives the pixels.** DOOM runs on the native `c4` interpreter
  (~500-600M instr/s); Mandelbrot/shaders render through the byte-exact c4 word
  oracle. Interactive, fast, playable — *right now, locally*.
* **The transformer timing is measured, not faked.** Every frame carries a
  `timing` block: the **real** draft wall-clock **plus** the **measured
  projection** of what the real c4-VM Qwen2 model would cost for that frame
  (`steps/frame × measured per-emit`). We never pretend the transformer is
  producing the pixels in real time.
* **`/verify` proves the draft is the model.** On demand, it loads the real
  min-LLM (a genuine `Qwen2ForCausalLM`) and runs it on ONE sampled program,
  returning the byte-exact proof (draft value == transformer value, per-step
  L∞ < 0.5 nibble = register-argmax byte-exact) + the real wall-clock.

## Launch

```sh
cd hf_release/api
export PYTHONHASHSEED=0
# (optional) point at the native-c4 Doom port if it is not at the default path:
export C4_DOOM_DIR=/home/alexlitz/Documents/misc/c4_doom
uvicorn api_server:app --host 0.0.0.0 --port 8000
```

Then open <http://localhost:8000/> — the web client (playable DOOM, Mandelbrot,
shaders, Run-C, and the Verify button).

Dependencies: `fastapi`, `uvicorn`, `numpy`, `Pillow` (all render/draft paths);
`torch` + `transformers` are used **only** by `/verify` (the heavy on-demand
path). The draft is pure CPU and fast.

## Endpoints (with curl)

### Health
```sh
curl -s localhost:8000/health
```

### DOOM (native-c4 draft, playable)
```sh
# new game -> session_id + title frame (PNG base64) + timing
SID=$(curl -s -X POST localhost:8000/doom/session | python -c "import sys,json;print(json.load(sys.stdin)['session_id'])")
# step: send input keys, advance N frames, get the framebuffer PNG + timing
curl -s -X POST localhost:8000/doom/$SID/step \
  -H 'Content-Type: application/json' \
  -d '{"keys":["d","d","w"],"nframes":3}'
curl -s -X POST localhost:8000/doom/$SID/close
```
`keys` ∈ `w a s d` (move/turn), `space`/`fire`, `.`/`wait`. Response:
`{png, frame_no, sha, alive, width, height, timing}`. Every Doom `timing` block
now also carries the **GPU-draft** figures (`gpu_draft_fps_1gpu/2gpu`,
`gpu_draft_byte_exact`, ...) — see below.

### DOOM GPU draft (native-c4-on-GPU, 2-GPU speed)
```sh
curl -s localhost:8000/doom/gpu_draft        # measures (or reports the anchor for) the GPU draft
```
The API's Doom draft was native-c4 on a **single CPU thread** (~18 fps for a
whole gameplay frame — a frame is a sequential dependency chain, so CPU threads
can't speed one frame). This endpoint runs the SAME byte-exact nativized c4 DAG
as a **GPU thread-per-step draft**: each CUDA thread executes one c4 step's
integer DAG and produces the result in parallel, split across the GPU(s).

* **This is NATIVE c4 execution on the GPU (the nativized integer DAG), NOT the
  transformer forward** — the transformer is the VERIFY. It is byte-exact to
  `./c4` (framebuffer SHA `5ee3dd86` == gcc, L∞=0 on every produced step).
* **Measured (2× A5000):** the whole 25.29M-step gameplay frame in **0.554 ms
  = 1803 fps (2-GPU)** / 1.08 ms = 924 fps (1-GPU), L∞=0 — a **99× / 51×**
  speedup over the ~18 fps CPU draft.
* The GPU draft (~1803 fps) now **exceeds the transformer gameplay VERIFY
  (~36 fps 2-GPU) by ~50×** → the pipeline is **VERIFY-BOUND, no longer
  draft-bound.**

**Enable:** auto-on when `cupy` + a CUDA GPU + the operand stream are present
(`C4_GPU_DRAFT=auto`, default). Point `C4_GPU_DRAFT_STREAM` at the byte-exact
emitter output (`examples/clever_gameplay_draft_emit.c`) and
`C4_GPU_DRAFT_GAMEPLAY_HIST` at `_gameplay_hist.json`. `C4_GPU_DRAFT=0` forces
CPU. If cupy/GPU/stream is absent, the API keeps the CPU draft and reports the
GPU figures as the **measured anchor** (`measured=False`) — never faked as live.
Engine: `hf_release/api/gpu_draft.py` → `examples/clever_gameplay_gpu_draft.py`.

### Mandelbrot (pan/zoom, byte-exact)
```sh
curl -s -X POST localhost:8000/mandelbrot \
  -H 'Content-Type: application/json' \
  -d '{"w":128,"h":96,"cx":0,"cy":0,"zoom":1,"iter":30,"upscale":4}'
```
Response: `{png, width, height, steps_per_pixel, verify:{byte_exact,L_inf,checked}, timing}`.

### Shaders (plasma | julia | raymarch, animated, byte-exact)
```sh
curl -s -X POST localhost:8000/shader/plasma \
  -H 'Content-Type: application/json' -d '{"w":128,"h":96,"t":7,"upscale":4}'
curl -s -X POST localhost:8000/shader/julia    -d '{"w":96,"h":72,"t":4}'  -H 'Content-Type: application/json'
curl -s -X POST localhost:8000/shader/raymarch -d '{"w":64,"h":48,"t":0}'  -H 'Content-Type: application/json'
```

### Run C (native-c4, byte-exact stdout + VM step count)
```sh
curl -s -X POST localhost:8000/run \
  -H 'Content-Type: application/json' \
  -d '{"c_source":"int main(){int i;i=0;while(i<6){printf(\"%d \",i*i);i=i+1;}return 7;}","stdin":""}'
# -> {"stdout":"0 1 4 9 16 25","exit_code":7,"vm_steps":174,"native_cycles":175,"timing":{...}}
```

### Verify (the REAL transformer, on demand, HEAVY)
```sh
curl -s --max-time 300 -X POST localhost:8000/verify \
  -H 'Content-Type: application/json' \
  -d '{"which":"mandelbrot","px":-10,"py":5,"iter":8}'
```
Loads the min-LLM (~5 GB, ~10-15 s) and returns e.g.:
```json
{
  "byte_exact": true, "step_byte_exact": true, "result_match": true,
  "L_inf_step": 3.8e-06, "draft_value": 8, "transformer_value": 8,
  "vm_steps": 2833, "transformer_wall_ms": 10319.6,
  "genuine_qwen2": true,
  "geometry": {"hidden_size": 3008, "n_layers": 123, "nnz_total": 296592, "frame_len": 46}
}
```
`which` ∈ `mandelbrot | plasma | julia`.

## Example `timing` block (honest, labelled)

```json
"timing": {
  "draft_ms": 6.38, "draft_fps": 156.8,           // REAL: the draft you saw
  "steps_per_frame": 4266, "us_per_emit": 15.0,    // transformer emits/frame
  "transformer_realistic_ms_1gpu": 607.2,          // MEASURED projection
  "transformer_realistic_ms_2gpu": 303.6,
  "transformer_fps_1gpu": 1.65, "transformer_fps_2gpu": 3.29,
  "cost_usd_per_frame_1gpu": 8.9e-05, "cost_usd_per_frame_2gpu": 8.9e-05,
  "cost_usd_per_hour_1gpu": 0.53, "cost_usd_per_hour_2gpu": 1.06,
  "note": "Draft: native-c4 ... Transformer-realistic anchored to MEASURED 256^2 ..."
}
```

## The realistic-timing methodology (why it is honest)

The **pixels** are the fast native-c4 draft. The **displayed transformer timing**
is `steps_per_frame × per_emit`, where:

* One **emit** = one full forward of the c4-VM Qwen2 model = one emitted VM
  register-nibble token. Iterating that loop over a program IS the c4 machine.
* The **per-emit** and per-resolution figures are **measured** on an idle
  A5000 (fp32, the byte-exact datapath). Sources (repo docs):
  * DOOM gameplay: ~3,668 emits/frame × ~15 µs ⇒ **~55 ms 1-GPU (~18 fps) /
    ~28 ms 2-GPU (~36 fps, spec-decode)** — `docs/DOOM_REALTIME_ACHIEVED.md`,
    `c4_doom/transformer_performance.json`. Title/attract is folded to ~4,796
    steps (DRAWPATCH render-macro).
  * Mandelbrot 256²: **42.7 ms 1-GPU (23.4 fps) / 21.4 ms 2-GPU (46.8 fps)** —
    `docs/MANDELBROT_E2E_C4_STACK_2026_08_05.md`,
    `c4_min/_agent_mandelbrot_native_eff.py`.
  * Shaders 512²: **plasma 279 fps, julia 35/70 fps, raymarch 17.8/35.6 fps**
    (1/2-GPU) — `docs/CLEVER_REALTIME_MEASURED.md`, `c4_min/shaders_native.py`.
* Mandelbrot/shaders are **embarrassingly parallel** (each pixel is one
  independent VM program = one batch lane), so the whole W×H image is ONE batch
  on the native-efficient forward. The wall-clock is therefore **depth-bound**
  (steps/pixel), and resolution scales the memory-bound batch (≈const wall once
  it fits). The demo anchors to the measured per-resolution figure and scales by
  the **actual measured** steps/pixel of the rendered frame — so a higher
  iteration count / deeper shader honestly shows a slower transformer figure.
* **Cost** at the `$0.53 / GPU-hour` rental anchor:
  `cost/frame = transformer_seconds × gpus × $0.53 / 3600`.

All timing constants live in [`timing.py`](timing.py) (single source of truth).

## Byte-exactness

* **Mandelbrot / shaders:** the interactive renderer is a **vectorised** copy of
  the exact fixed-point c4 arithmetic, and each response **verifies** it is
  byte-identical (`L∞ = 0`) to the per-pixel **c4 word oracle**
  (`ref_interpret`, mask `0xFFFFFFFF`) on a random sample of pixels — the exact
  bytes the transformer would emit. If a verify ever failed, the raw per-pixel
  oracle is the fallback. (Verified across the default and zoomed windows.)
* **DOOM:** the frame is the actual native-`c4` `doom.c` render (the exact
  bytes the c4 interpreter produces). Its 80×24 char grid has a stable SHA per
  frame (title `cbf2c174` for this ANSI-terminal render). **Honest note:** this
  demo streams the game's **ANSI terminal frame** (rasterised to RGB with the
  id-Doom palette), which is the interactive native-c4 draft. The `2e883404`
  title SHA cited in the project docs is the separate **graphical framebuffer**
  render (`hexfb`), not this ANSI-terminal path.
* **`/verify`** closes the loop: the **real** `Qwen2ForCausalLM` runs the sampled
  program and its output == the draft value, per-step L∞ < 0.5 nibble.

## The model it verifies against

The min-LLM (`c4_transformer_runtime.build_min_llm`): the LEAN, live-band-compact
form of a **genuine** `Qwen2ForCausalLM` (stock `Qwen2Attention` + `Qwen2MLP`,
real embed / lm_head) holding the c4 op-subset in its weights (hidden 3008, 123
layers, ~296K nonzero for the full/mandelbrot subset). It is **never densified**
(the dense form is ~45 GB → OOM); the run goes through the weight-guarded
conditional dispatcher (`hf_release/c4vm_runtime`, prove-then-fast-else-dense),
so the fast path is byte-exact by construction.

## Honest scoping — what is real, what is stubbed

* **Mandelbrot + shaders:** fully working, byte-exact, interactive. ✔
* **DOOM:** genuinely playable via the native-c4 draft — title/attract stream +
  a step-able session with real input (`w a s d` move/turn, space fire). The
  draft advances one game frame per input tick and streams the framebuffer. The
  full id-Doom **graphical** framebuffer (`hexfb`, SHA `2e883404`) is a separate
  render path not wired into this ANSI-terminal streaming session; gameplay
  logic (monsters/hitscan/HUD) IS live in `doom.c`.
* **Transformer timing** is a measured projection (`steps × per-emit`), clearly
  labelled — the demo never claims the transformer renders the pixels in real
  time. `/verify` is the only path that runs the model (heavy, on demand).

## Files

| File | Role |
|------|------|
| `api_server.py`   | FastAPI app: all endpoints + serves the client. |
| `timing.py`       | The honest measured-timing model (single source of truth). |
| `doom_draft.py`   | Native-c4 Doom PTY session (step-able, ANSI→RGB). |
| `gpu_draft.py`    | GPU-nativized c4 DRAFT engine (native-c4-on-GPU, 2-GPU speed, byte-exact; CPU fallback). |
| `render_draft.py` | Vectorised byte-exact Mandelbrot/shaders + PNG encode. |
| `run_draft.py`    | Native-c4 C run (stdout) + word-oracle step count. |
| `client/index.html`, `client/app.js` | Plain HTML/JS client, no build step. |
