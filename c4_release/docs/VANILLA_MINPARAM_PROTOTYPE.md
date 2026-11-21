# Reduced-vocabulary Qwen2 carrier prototype

*[draft — AI-written, pending review; 2026-11-20]*

This document preserves the historical `0ba60101` checkpoint and its two
source-hashed artifacts. For the current control-flow and full-word address
repair, see [VANILLA_MINPARAM_QWEN2.md](VANILLA_MINPARAM_QWEN2.md). The counts
and low-byte limitations below describe that earlier source.

`c4_min/vanilla_minparam.py` preserves and resumes the interrupted agent's
reduced-vocabulary copy of the stage-1 autonomous Qwen2 VM. It is a working
carrier scaffold for selected instructions, **not a weight translation of the
canonical fp64 or fp32 minimal cells**. The canonical vanilla implementations
remain incomplete. The name of this development branch does not establish
equivalence to either minimal machine.

## Actual architecture

| Property | Value |
|---|---|
| Decoder | Unmodified `transformers` `Qwen2ForCausalLM` forward |
| Configuration | Novel; hidden 896, 24 layers, 14 query / 2 KV heads, head width 64 |
| FFN / vocabulary | 3,392 / 2,048 |
| Embeddings | Tied to output projection |
| RoPE / RMS epsilon | 1,000,000 / 0.000001 |
| Parameter count | 264,771,456 dense; 116,492 nonzero |
| Used residual dimensions / maximum FFN units | 885 / 3,364 |
| Build precision options | float32 or float64 parameters |
| Input/output | Token IDs; 35-token byte frame per instruction, then emitted halt |

The smaller vocabulary and FFN reduce the dense footprint relative to the real
Qwen2.5-0.5B geometry. This is still a large sparse carrier, not the census of
217 stored fp64 or 332 stored fp32 weights. The 182,784 / 956,992 dense vanilla
estimates in the canonical matrix are not measurements of this model.

The installed `transformers` 4.57.6 implementation computes Qwen2 RMSNorm in
float32, even when parameters and surrounding activations are float64. The
float64 run therefore means **stock Qwen2 with float64 parameters**, not an
all-float64 realization of the canonical scalar arithmetic cells. No module
replacement is used to change that behavior.

## Verification contract

The new validator executes the model before computing the expected trace. It
compares every emitted token against reference frames: all four bytes of PC,
AX, SP, BP, STK, memory address and memory value, every marker, zero-filled
non-store fields, and the final halt token. It also checks independent expected
final AX values, so a broken fixture cannot silently validate itself.

A temporary forward guard observes the original stock decoder. It requires
`input_ids`, the KV cache, and `use_cache` as the only forward arguments. The
initial call consumes the entire prompt; every later call consumes one token.
The count must equal the number of emitted tokens. The driver uses greedy
argmax, never teacher forcing or host-state injection. Reference traces are
used for verification only.

Reproduce from the repository root, using CPU and one Torch thread:

```sh
PYTHONHASHSEED=0 python -u c4_release/c4_min/validate_vanilla_minparam.py --dtype float32 --include-boundary --output c4_release/analysis/vanilla_minparam/fp32.json
PYTHONHASHSEED=0 python -u c4_release/c4_min/validate_vanilla_minparam.py --dtype float64 --include-boundary --output c4_release/analysis/vanilla_minparam/fp64.json
```

The JSON artifacts record configuration, model-source SHA256, dense/nonzero
counts, per-program wall time, exactness, first differences, forward counts,
and process peak RSS. Timings include full autoregressive execution and were
collected alongside other workstation tasks; they are not dedicated throughput
benchmarks.

## Measured supported subset

Both parameter dtypes passed **8/8 programs, 43 complete frames, 1,513 emitted
tokens and 1,513 forwards**. Each program halted via the emitted stop token.
These are subset conformance gates, not full-machine equivalence results.

| Program | Frames | Final AX | float32 | float64 parameters |
|---|---:|---:|---|---|
| Immediate edge values | 4 | `0x12345678` | Exact | Exact |
| Sum 1 through 5 | 14 | 15 | Exact | Exact |
| `0x7fffffff + 1` | 5 | `0x80000000` | Exact | Exact |
| `0xffffffff + 1` | 5 | 0 | Exact | Exact |
| `3 - 10` | 5 | `0xfffffff9` | Exact | Exact |
| JMP | 3 | 1 | Exact | Exact |
| BZ taken | 3 | 0 | Exact | Exact |
| BZ not taken | 4 | 6 | Exact | Exact |

The sum fixture pushes 1 through 4, leaves 5 in AX, then adds four times. It
uses 14 instructions and 491 forwards including halt. Pushing all five values
and immediately adding four times instead computes 19, because AX still holds
5; that is not the fixture measured here.

Raw results: [float32](../analysis/vanilla_minparam/fp32.json),
[float64 parameters](../analysis/vanilla_minparam/fp64.json).

Peak process RSS was **1,912 MiB** for float32 and **2,944 MiB** for float64
parameters. The eight supported executions took 136.77 and 226.86 seconds
respectively, excluding builds and the separate address-boundary diagnostic.

The boundary diagnostic failed in **both** runs at zero-based instruction 9,
frame token offset 6 (AX byte 0): after storing 17 at `4` and 93 at `0x10004`,
loading `4` returned **93**, where the address-distinct reference returns **17**.
Both diagnostic runs emitted all 11 frames and halted; this is a functional
address collision, not a timeout or incomplete trace.

## Remaining contract gaps

- Instruction-fetch and memory CAM addresses match only their low eight bits.
  The explicit `4` versus `0x10004` store/load probe is a boundary diagnostic,
  recorded separately from the supported-program gates. A failed boundary probe
  does not count as a pass or demonstrate 32-bit addressing.
  No long-context or memory-age stress test has been measured on this branch.
- The inherited reference implements LI/SI as byte operations, including when
  its register mask is `0xffffffff`. Those cases cannot establish full-width
  memory semantics. Full32 memory needs a corrected contract and independent
  fixtures before it can be claimed.
- The tested subset does not establish comparison, bitwise, call/return,
  character-load/store, multiply, divide, modulo, the full ISA, the 88-program
  corpus, self-hosting, or self-emulation. Several of these are absent entirely.
- The canonical fp64 path uses whole scalar cells and the canonical fp32 path
  uses half limbs. This scaffold currently uses the autonomous byte/bit-band
  construction for both parameter dtypes. Porting the canonical cells into a
  stock causal decoder and measuring equivalent traces is still required.

Full-width CAM and divide work proceeds on the autonomous VM branch. Their
changes should be brought into this scaffold only after their independent
gates pass; this branch does not duplicate those evolving implementations.
