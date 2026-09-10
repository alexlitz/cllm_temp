# 10 coreutils on the CANONICAL self-emulation runtime (generic-runtime-v2) — byte-exact vs gcc

This documents running the same 10 c4-subset-C90 coreutils on the **canonical
optimized self-emulation c4 runtime** — the `draft_pf_program` + `verify_blocks`
(`fast=True`) path that Doom and the quine run on. This is NOT the per-op
`Qwen2ForCausalLM` forward of `coreutil_driver.py` (see
`COREUTILS_ON_GENUINE_TRANSFORMER.md`), NOT the fast c4-executor draft, and NOT a
bespoke tensor VM. It is the SAME genuine-transformer-math block verifier: for every
VM step the model does a genuine per-block **argmax softmax1** forward and its
decoded register state (PC/AX/SP/BP) is confirmed equal to the logical-VM draft at
every step-query row (`all_matched`).

## The runtime (identical to Doom / quine)

- **Model / ISA**: the `PureForwardCompleteLayout` SPARSE c4-VM-on-Qwen built by
  `lib_neural.build_lib_model_streaming(recurrent_divmod=True, addr32=True,
  compute_mode="dense_kernel")` — the FULL C4 ISA (LEA/IMM/JMP/JSR/BZ/BNZ/ENT/ADJ/
  LEV/LI/LC/SI/SC/PSH/OR/XOR/AND/EQ/NE/LT/GT/LE/GE/SHL/SHR/ADD/SUB/MUL/DIV/MOD/EXIT)
  as hand-authored weights, run sparse-resident (NEVER dense-materialised). Wide
  32-bit config (`C4_CMP32/SHIFT32/PC_WIDE/CODE_ADDR_BITS=20/MEM_ADDR_BITS=18`,
  `C4_IMM_NIBS=8` for the full 32-bit `-1` EOF literal).
- **Draft** (`draft_pf_program`): the free CPU logical-VM draft-ahead (§Speculation)
  — the deterministic reference the transformer must match at every step.
- **Verify** (`verify_blocks(..., fast=True)`): the genuine per-block argmax
  softmax1 transformer forward, K VM-steps per batched forward, `oom_backoff` finds
  the largest span that fits.
- **Bounded-KV** (`install_local_attention(window=96, drop_local_kv=True,
  content_bound_global=True)`): the standard-technique KV lever that closed the
  quine OOM (24.1 GB → 0.33 GB byte-exact). `content_bound_global=True`.
- **Throughput lever** (`C4_FUSED_MEGABLOCK=1` + `C4_DEAD_BLOCK_FUSION=1`): the
  DIV-free dead-FFN chain runs as one on-chip fused megakernel; composes byte-exact
  into `verify_blocks`.

### VANILLA / honesty

`fast=True` is the genuine softmax1 per-block argmax forward (the same path the
30K/30K capstone proof used). `C4_PRECOMPUTED_SCHEDULE` is OFF and NO direct-CAM
(`C4_SELFEMU_DIRECT_CAM` / `C4_DIRECT_CAM_BATCHED`) is enabled — the standing
NO-DIRECT-CAM rule. Bounded-KV (`drop_local_kv` + `content_bound_global`) is the
allowed standard-technique KV lever. The byte-exact gate is BOTH
`vr.all_matched == True` (the model's argmax register state == the draft at EVERY
step) AND decoded stdout == `gcc -m32 -std=c90`.

## The utils are UNCHANGED; only the OS boundary grows by two syscalls

The 10 `.c` sources (`examples/coreutils/*.c`) and the gcc oracle are the SAME as
`COREUTILS_ON_GENUINE_TRANSFORMER.md` — not re-authored. They are compiled by the
same `src/compiler32.py`.

Doom's C uses `printf` (PRTF, opcode 33), which the model ISA services out of the
box via the §Tool-Use TOOL_CALL boundary. The coreutils instead use
`putchar`/`getchar`, which `compiler32` emits as the direct syscall opcodes 65 / 64
— OUTSIDE the model's opcode band, so `draft_pf_program` raises `NotImplementedError`
on them. `c4_min/coreutil_selfemu_abi.py` GROWS the driver's OS-boundary syscall set
by these two, servicing them through the SAME `fio.runner` stdout / neural-input-KV
channel PRTF/READ already use (added to `FILE_OPCODES`; a `PUTCHAR`/`GETCHAR` row is
marked `is_file` so `verify_blocks` does not check the driver-overridden registers,
exactly like PRTF/READ). The genuine transformer still computes EVERY
ALU/cmp/branch/PSH/LI/LC/SI op byte-exact — that is what `all_matched` proves; the
driver only moves the already-computed output byte across the outside-world boundary.

`argv` is seeded exactly as a C runtime would: an `IMM argc; PSH; IMM argv_ptr; PSH`
startup prologue is prepended (absolute branch/call targets relocated) and the argv
strings + word-cell pointer array are laid into the read-only data segment (the
self-emu memory is word-cell addressed, so each string byte is a 1-byte cell read by
LC and each pointer is one word cell read by LI). `main(argc, argv)` reads them at
`bp+12` / `bp+8`, byte-identical to gcc.

Harness: `c4_min/run_coreutil_selfemu.py`
(`python -m c4_min.run_coreutil_selfemu --device cuda:0 --K 400`).

## The one missing wire (dead-block-fusion ⊗ content_bound bounded-KV)

`content_bound_global=True` makes the bounded-KV cache hand back a `_SplitPastKV`
(global heads' full history + local heads' window-trimmed history on different
position axes). `install_dead_block_fusion`'s `live_head_forward` (the live-block
attention) assumed a plain 3-tuple past-KV and could not unpack it — the same class
of "one missing wire" the quine bounded-KV hit. `live_head_attention.py` now carries
a group-aware split-KV branch (mirrors `local_attention.windowed_forward`): each live
head reads its OWN group cache, global full-causal / local windowed. Byte-identical
on the non-split path (guarded by `isinstance(past_kv, _SplitPastKV)`); the golden
model hash `1c04c3fd` is unchanged (it is a runtime attention forward, no weights).
This is what lets dead-block-fusion + fused_megablock + content_bound bounded-KV
compose byte-exact.

## Results — 10/10 byte-exact (1× RTX A5000, K=400, oom_backoff)

`all_matched == True` (genuine transformer argmax == draft at every step-query row)
AND `exact_vs_gcc == True` (decoded stdout == `gcc -m32 -std=c90`) for ALL 10:

| util   | c4-ops | steps | DIV/MOD | vb forwards | eff K | steps/sec | verify wall | peak VRAM | peak RSS | all_matched | exact_vs_gcc |
|--------|-------:|------:|--------:|------------:|------:|----------:|------------:|----------:|---------:|:-----------:|:------------:|
| rev    |   340  |  550  |    0    |     3       | 200   |  151.5    |   3.63 s    | 12.5 GB   |  2.1 GB  |   **True**  |   **True**   |
| head   |   234  |  384  |    0    |     2       | 192   |  147.1    |   2.61 s    | 23.1 GB   |  3.0 GB  |   **True**  |   **True**   |
| tail   |   586  | 1204  |    0    |     7       | 200   |  204.8    |   5.88 s    | 13.4 GB   |  3.4 GB  |   **True**  |   **True**   |
| tr     |   302  | 1096  |    0    |     6       | 200   |  212.2    |   5.17 s    | 12.7 GB   |  4.0 GB  |   **True**  |   **True**   |
| cut    |   592  |  921  |    0    |     5       | 200   |  191.0    |   4.82 s    | 13.8 GB   |  4.7 GB  |   **True**  |   **True**   |
| seq    |   340  |  529  |    5    |     3       | 200   |  160.3    |   3.30 s    | 12.6 GB   |  5.3 GB  |   **True**  |   **True**   |
| tee    |    29  |   97  |    0    |     1       | 400   |  226.5    |   0.43 s    |  2.3 GB   |  6.0 GB  |   **True**  |   **True**   |
| od     |   111  |  201  |    0    |     1       | 400   |  246.9    |   0.81 s    |  9.2 GB   |  6.6 GB  |   **True**  |   **True**   |
| base64 |   346  |  338  |    0    |     2       | 169   |  127.4    |   2.65 s    | 18.0 GB   |  6.6 GB  |   **True**  |   **True**   |
| sort   |   543  | 1771  |    0    |     9       | 200   |  229.1    |   7.73 s    | 12.9 GB   |  6.6 GB  |   **True**  |   **True**   |

- **c4-ops** = static instruction count; **steps** = drafted VM steps executed &
  verified (loops unrolled). **vb forwards** = genuine batched transformer forwards
  (`verify_blocks` collapsed the N one-step forwards to a handful of K-step blocks).
- `seq` genuinely exercises the recurrent-divmod span (5 DIV/MOD steps for `/10`
  digit extraction), byte-exact — no per-op fallback needed for a program this size.
- `eff K` 400→192-200 on several utils = `oom_backoff` HALVED the block when K=400's
  attention score matrix hit the ~23 GB ceiling on a single 24 GB A5000; the verifier
  found the fitting span automatically. Peak RSS stays ≤ 6.6 GB (sparse-resident
  load, well under the 20 GB cap; the model is NEVER dense-materialised).
- All measured on the wall clock. steps/sec is the whole verify (genuine forward +
  decode + eviction), not a FLOP floor.

### vs the per-op `Qwen2ForCausalLM` baseline

The prior per-op genuine-Qwen path (`coreutil_driver.py`, one seeded forward per
computational op, batched) measured ~24–125 ms/op ≈ 8–42 ops/s with 4–22 s walls.
The self-emulation `verify_blocks` runtime here runs the WHOLE program (all steps,
loops unrolled) in a handful of batched block forwards at **127–247 steps/sec** with
sub-8-s walls — the speculative collapse (N one-step forwards → a few K-step batched
forwards) plus the bounded-KV + fused-megablock levers. Note these are different
units (steps/sec here vs ops/sec there) and a different, larger substrate — the
headline is that the whole program runs byte-exact on the genuine block verifier in
one pass.

### 2-GPU

The 10 utils are fully independent programs; each runs on either A5000
(`CUDA_VISIBLE_DEVICES=1` confirmed byte-exact on base64: matched=True,
exact_vs_gcc=True). Splitting the suite 5+5 across the two GPUs is embarrassingly
parallel (one model-loading process per GPU, within the ≤2-proc memory cap) and
~halves the total suite wall.

## Reproduce

```
PYTHONHASHSEED=0 HF_HOME=/media/data/hf_cache C4_VM_CACHE_DIR=/media/data/c4_selfemu_cache \
  CUDA_VISIBLE_DEVICES=0 python -m c4_min.run_coreutil_selfemu --device cuda:0 --K 400
```

Golden hashes `174ece66` / `e50521f3` / `1c04c3fd` unchanged (only new files
`c4_min/coreutil_selfemu_abi.py` + `c4_min/run_coreutil_selfemu.py` and the
guarded runtime `live_head_attention.py` split-KV branch — no golden build path).
