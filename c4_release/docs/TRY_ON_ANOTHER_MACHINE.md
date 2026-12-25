# Trying the network Doom speed measurement on another machine

*[draft — AI-written, pending review]* 2026-12-24. Written as a brief for an agent (or a person) who has a
checkout of this repository on a machine other than the one the published numbers come from. Everything it
needs is in the repository; nothing is downloaded.

For single-GPU ROCm runs from boot see [Causal verification on AMD](AMD_FRAME_VERIFICATION.md).
The NVIDIA prerequisites and checkpoint commands below cover the original replay protocol.

## 1. What is being reproduced

The float32 frame network (fingerprint `8b5d4fe1`, built in memory from this repository's code) checks every
token of Doom's frames. A native C drafter supplies the token stream; the network's own prediction is
compared with each token; one contradicted token fails the run. The runs replay the `walk_7` key trace on
two fewer-steps Doom images and start from reference checkpoints (the game is not booted from scratch).

Published on the recording machine (2 × RTX A5000, Threadripper PRO 5975WX, 62 GB RAM;
`FRAMES_DOOM_FAITHFUL.md` §3.26–§3.32):

| run | `e8d9b910` | `ff751b71` |
|---|---|---|
| one GPU, frames 1–110 | 21.46 fps | 23.75 fps |
| two GPUs, persistent pair, frames 1–110, by decode span | 36.47–39.67 | 38.98–43.52 |
| the same, start-up counted | 34.19–37.08 | 35.85–40.48 |
| two GPUs, frames 1–1099, start-up counted | 52.06 | 58.15 |

These hold for a pair started on a quiet machine whose memory is mostly free. Workers started with 16 GB
more memory resident lost 6–7 fps; the mechanism is not known. A different machine is a new measurement,
not a check of these figures: report what you get with its conditions.

Two things are checked, and they are separate:

- **Correctness** (must reproduce anywhere): every frame equals the reference, and the verified token stream
  has the recorded hash. `try_report.py` prints both.
- **Speed** (depends on the machine): fps by decode span and with start-up.

## 2. What you need

- Linux, x86-64, `/dev/shm` with about 5 GB free, 16 GB of RAM available (the recording box has 62 GB).
- One or two NVIDIA GPUs. About 2 GB of GPU memory is used per worker. Only compute capability 8.6
  (RTX A5000) has been run.
- Python with `torch` (CUDA build) and `numpy`. Recorded: Python 3.12.6, torch 2.10.0+cu128, numpy 2.2.6.
- A CUDA toolkit with `nvcc` (recorded: 13.2), a host C++ compiler that `nvcc` accepts (recorded: g++-15;
  gcc 16 headers are rejected by nvcc 13.2), `ninja`, and `gcc` for the native drafter and reference.
- The published layout pins 64 logical CPUs. Smaller machines run with another layout (below); that is
  unmeasured.

Environment overrides for the build, all optional on a machine like the recording one:
`CUDA_HOME` (default `/opt/cuda`), `TORCH_CUDA_ARCH_LIST` (default `8.6` — set it to your GPU's compute
capability), `RV_HOSTCXX` / `RV_HOSTCC` (default `g++-15` / `gcc-15`), `RV_EXT_DIR` (extension cache,
default `~/.cache/torch_extensions/rv_ca`), `PY` (the Python to use).

## 3. Steps

From the `c4_release/` directory of the checkout (branch `minflop-canonical`):

```bash
T=analysis/doom_netspeed/r14tw/tools
$T/try_here.sh check          # prerequisites; prints what to export if something does not fit
$T/try_here.sh setup          # reference checkpoints, CPU only, about 30 s
FR=20 $T/try_here.sh one smoke   # correctness smoke: 20 frames per image on one GPU
$T/try_here.sh one a          # one GPU, frames 1-110, both images
$T/try_here.sh pair b         # two GPUs: per image start the pair, three runs of frames 1-110, stop
$T/try_here.sh long c         # as pair, plus frames 1-1099 per image
$T/try_here.sh report         # the table again (also written by each command)
```

Work files go to `~/llmvm_netspeed` (`HOME_NS`), scratch to `/dev/shm/llmvm_netspeed` (`S`). On a machine
that has never built the CUDA kernels, the first run compiles them (a cold build has not been timed; the recording box's cache
is 3.4 GB, built up over many rounds); only later runs are measurements. One GPU only: `DEVS="cuda:0"` and use `one`.

Core layout: worker *w* runs on CPUs `WC+STEP·w … +STEP−1` and their SMT siblings at `+SIB`; the hash
threads on `HC+STEP·(w mod 2)…`; the drafter on `DC+STEP·(w mod 2)…`. Defaults `WC=0 HC=16 DC=48 STEP=8
SIB=32` are the measured layout. `HC=` or `DC=` leaves that part unpinned and `SIB=` pins no siblings;
`check` proposes values when the default does not fit.

For speed numbers that mean something: nothing else on the GPUs, the machine idle for a few minutes, memory
mostly free, then start the pair first (`pair` does this). A pair's first run is its slowest. Always stop the
pair (`$T/try_here.sh stop`); `ls /dev/shm/psm_*` must be empty afterwards.

## 4. What to report

- `check`'s output (versions, GPUs, CPU, memory, layout, other GPU tenants, load).
- The report table: frames equal to the reference, stream equal to the recorded one, fps.
- Any run that was refused: the `first_bad` field and the last lines of `~/llmvm_netspeed/work/*.out`.
- Whether the machine was quiet and how much memory was available when the pair started.

A run with `stream == recorded: NO` on frames that equal the reference would be a real finding (the drafter
or the token codec behaving differently on that machine): keep its files.

## 5. What is in the repository for this

- Images: `analysis/doom_steps_opt/images/r2_e_o2.c4img` (`e8d9b910…`), `r3_o3.c4img` (`ff751b71…`),
  `lean_hot2_o2.c4img` (`dd7124e4…`), with the build inputs and gate logs of the fewer-steps work that
  lived outside git until 2026-12-24. How they were made: `docs/DOOM_STEPS_OPT.md`.
- WAD: `analysis/browser_webgpu/web/doom1.wad` (shareware). Reference frames:
  `analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json`.
- Recorded results: `analysis/doom_netspeed/results15/` (the two-worker investigation and the persistent
  pair: 595 result files, `runs.log` with the machine state per run, the probe logs and series scripts),
  `results13/` (one GPU, fp64, mixed).
- Scripts: `r14tw/tools/try_here.sh` (portable front end), `try_report.py`, `run.sh`, `r14tw/runs14.sh`,
  `runs15.sh`, `r13/setup13.sh`. Their defaults remain the recording box's paths; `try_here.sh` overrides
  all of them.

## 6. Checked so far

On the recording machine, through `try_here.sh` with a fresh work folder and fresh scratch (2026-12-24,
loaded machine, so speed is not quoted): `check` ready; `setup` 111/111 reference frames on both images;
`FR=20 one`: 20/20 frames equal on both images, every token checked, fingerprint `8b5d4fe1`. (The first such
check, at 21:03, was not on fresh scratch: `run.sh` then set its scratch folder itself and ignored the one
`try_here.sh` gave it, which would have failed on a machine without the recording box's folder. Fixed, and
the check repeated at 23:30 with the scratch folder in use.) The `pair` and
`long` commands call the same runner (`runs15.sh`) as the published runs, with the paths replaced; they have
not been run through `try_here.sh`, and nothing here has been run on a second machine.
