---
title: c4-VM live demo
emoji: 🕹️
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
tags:
- neural-vm
- transformer
- qwen2
- c4
- doom
- byte-exact
---

# c4-VM — a byte-exact C virtual machine in a transformer's weights (live demo)

A live demo of the c4 neural-VM: a real C virtual machine whose datapath (opcode
decode → dispatch → ALU → branch → register emit) is the transformer's **weights**, not
a Python interpreter. Five HF model repos share the same VM; this Space runs the
**light** ones byte-exact and references the heavy ones' **measured** fps.

## Tabs

1. **Run C (byte-exact).** Compile a tiny C program and run it on the light VMs —
   `c4-vm-minimal` (a hand-built **pure-forward transformer**: one VM step = one
   `model.forward`) or `c4-vm-minparam-runtime` (a **d64 tensor-VM interpreter**). The
   output shows the **VM result == the clean-room `./c4` golden** (byte-exact). The tiny
   frontend supports a bare literal or one binary op between two integer literals; the
   full self-compiler-in-one-forward is the `c4-vm-qwen2.5-0.5b` repo.
2. **Mandelbrot (c4-VM fixed-point).** Render a small escape-time Mandelbrot using the
   c4-VM's **own byte-exact fixed-point semantics** (`SCALE=16` `FixedMul` escape loop,
   byte-identical to the VM). Honestly a bounded slice, not a float textbook set.
3. **Doom / game-logic fps** — panel disabled until the fps is measured end to end on real frames. Was: the byte-exact fps of the two
   heavy d3200 builds — `c4-vm-doom-realtime` (full-render gameplay, **36–42 fps 2-GPU**,
   gated render superinstructions) and `c4-vm-gamelogic-realtime` (game-logic
   conditional-only, **66.74 fps 2-GPU**). These are **referenced**: the ~45 GB dense
   build is *not* loaded in the Space (it ships as a ~3.6 MB sparse COO on its own repo).

## The five model repos (this Space's siblings)

| repo | substrate | one line |
|---|---|---|
| `c4-vm-qwen2.5-0.5b` | stock Qwen2.5-0.5B (d896/24L) | base ISA; runs C, compile-and-run in one forward |
| `c4-vm-doom-realtime` | d3200/131L full-ISA vanilla Qwen | Doom **gameplay** realtime, weight-guarded render fold (36–42 fps 2-GPU) |
| `c4-vm-gamelogic-realtime` | d3200/136L native-efficient Qwen | Doom **game-logic** realtime, **conditional-only** weight-agnostic (66.74 fps 2-GPU) |
| `c4-vm-minimal` | hidden-256 hand-built | pedagogical pure-forward VM (~800 nonzero weights) |
| `c4-vm-minparam-runtime` | d64 tensor-VM | min-param CleverVM **interpreter** (not a transformers model) |

## Honest caveats

- **fps is 2-GPU spec-decode / whole-frame-batch throughput**, not single-step latency.
- **d3200 ≠ 0.5B.** The full Doom ISA needs the d3200/131–136L geometry (bigger than a
  literal 0.5B); the whole ISA also runs at the 0.5B's hidden size/depth with a 3.6x wider FFN (unpackaged monolith) but runs Doom at ~0.014 fps. Do **not** read "Doom realtime on
  Qwen-0.5B".
- **Never dense.** The heavy builds ship **sparse COO** (~3.6–3.8 MB); the dense
  d3200 build is the ~45 GB OOM strawman, not the model.
- **doom-realtime is a MODEL CHANGE** (gated render superinstructions + re-baked
  fp32-exact emit), framed as weight-guarded self-validating paths;
  **gamelogic-realtime is conditional-only weight-agnostic** (levers degenerate to the
  correct dense forward on any weights, random-weight L∞ = 0).
- **min-param is a tensor-VM interpreter, not a `Qwen2ForCausalLM`.**
- **Pins.** Verified byte-exact on `transformers==4.57.6` / `torch==2.10.0` /
  `safetensors==0.8.0` / Python 3.12, `PYTHONHASHSEED=0`.

## Running / building

The Space is a Docker SDK Space. `push_space.sh` vendors the shared `c4vm_runtime`, the
two light model repos (`space/models/`), and the clean-room `c4_min` package next to
`app.py`, then uploads. Locally:

```bash
pip install -r requirements.txt
# make the c4 package importable (byte-exact demos need `import c4_min`):
pip install -e /path/to/c4_release      # or PYTHONPATH=/path/to/c4_release
python app.py                            # http://localhost:7860
```

## License

MIT. Cite the c4 neural-VM blog draft.
