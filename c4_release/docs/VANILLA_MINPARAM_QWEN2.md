# Reduced-vocabulary carrier: control flow and full-word addresses

*[draft — AI-written, pending review; 2026-11-20]*

This is the reduced-vocabulary Qwen2 carrier prototype. Its stock decoder
forward and token-only state protocol are measured here. The 217-weight fp64
and 332-weight fp32 minimal-cell implementations remain separate work; this
carrier does not fill their vanilla-equivalence matrix cells. It also uses a
novel configuration, separate from the exact Qwen2.5-0.5B carrier.

## Current-source audit

The repair starts from committed `b017192e`, in an isolated worktree. The
original `vanilla-minparam` worktree had uncommitted changes removing ENT's
duplicate BP route and moving its address-byte reads one layer later; those
files were left untouched. The committed source SHA-256 was
`5ec4ea178ed437518f8da6220cd0d00095cecb186bcca9608b02cd4249cda122`.

The older `fp32.json` and `fp64.json` artifacts hash a different source
(`1440fee0…`), with 885 residual dimensions. Building `b017192e` actually used
853 dimensions and a maximum of 3,363 FFN units. Its prior document's
"11/11 lockstep" and minimal-machine equivalence claims are not evidence for
this committed source. The repaired gate compares complete frames and the
stop token, rather than only selected registers.

CPU first-divergence evidence is preserved in
[`controlflow_baseline_b017.json`](../analysis/vanilla_minparam/controlflow_baseline_b017.json):

| Fixture | First wrong token | Actual | Expected |
|---|---|---:|---:|
| `func` | step 1, offset 18: BP byte 2 | 1 | 0 |
| historical `loop` | step 9, offset 21: STK byte 0 | 6 | 0 |

The function's ENT frame had BP `131064` instead of `65528`, MADDR
`0xf8f8f8f8` instead of `0x0000fff8`, and STK `1` instead of saved BP `65536`.
The historical fixture named `loop` has no backedge: it stores 6 at address 0
and finally reads stack top at `0x10000`. Its failure exposed the old
low-byte CAM alias. A separate countdown fixture now exercises a real loop.

## Repairs and fixed geometry

- ENT assigns BP once. BP is emitted SP plus the local-allocation offset,
  recovering `old_SP - 4`; it is not added to the previous BP.
- ENT's high memory-address bytes read `SPPB2` at L5, after the copy exists.
- ENT with no locals copies the saved previous BP directly to STK. Its own
  memory-store row appears later in the same frame and cannot supply that read.
- Memory keys and queries encode all eight address nibbles as phase pairs.
  The full-address construction comes from the bounded `370a0c5e` checkpoint.
  LEV queries saved BP and return PC with full-width address carry.
- JSR's stored low return-PC byte is computed on MADDR row29, before the
  MVAL role begins. A nested call first exposed byte 1 instead of expected 6
  at step 2/offset 30; the old route emitted only the +1 constant.
- LI and SI transfer all four word bytes. High address bits no longer leak
  into LI's result. The independent word reference matches that contract.
- The seed ends with the existing SEED token and emits PC directly, avoiding
  an attempted prior-frame instruction fetch before any frame exists.

The construction was capacity-checked before token execution. Geometry remains
fixed: vocabulary 2,048; hidden 896; 24 layers; 14 query/2 KV heads of width 64;
FFN 3,392; tied embeddings; RoPE theta 1,000,000.

| Resource | Repaired carrier |
|---|---:|
| Dense parameters | 264,771,456 |
| Nonzero parameters | 122,435 |
| Residual dimensions | 866 / 896 |
| Maximum FFN units | 3,331 / 3,392 |

## Verification

The repaired CPU smoke passed the original two failures: 14 frames and 492
forward calls. The strict regression driver retains the eight original
fixed-answer cases and adds call/return, nested calls, ENT allocation edges,
the original alias fixture, a real countdown, a wide-word load/store,
zero-fill near misses, and four address pairs differing in higher bytes.
The original `4` versus `0x10004` boundary probe is retained separately.

Both final dtype runs passed all 24 required cases and the retained boundary.
Each contains 25/25 programs, 170 frames and 5,975 emitted tokens/physical
forward calls. Every stream has batch size one; the complete emitted-token
hashes also match across dtypes. The largest prompt plus emitted trace is
640 tokens, the measured history regime for this checkpoint.

| Parameters | Complete-token cases | Peak CPU RSS (MiB) | Peak GPU allocated / reserved (MiB) |
|---|---:|---:|---:|
| float32 | 25/25 | 2,027.8 | 1,062.1 / 1,144.0 |
| float64 | 25/25 | 3,076.2 | 2,130.9 / 2,192.0 |

The serial GPU1 runs are recorded in
[`controlflow_word_fp32.json`](../analysis/vanilla_minparam/controlflow_word_fp32.json)
and [`controlflow_word_fp64.json`](../analysis/vanilla_minparam/controlflow_word_fp64.json).
Both artifacts hash the final model source as
`47dc249cc84509b807fd6a12f11cbe8fc0503fb21dc9ea574aa4ff2cf0142a26`
and the validator as
`adea96d51dfdefee1715c0eb1051409e9c71b2c7b3c6a54f7feeeffe72ed776e`.

Every model forward accepts only input IDs, the normal KV cache and
`use_cache=True`; prefill consumes the prompt and decoding consumes one token.
The reference runs after generation. The gate checks every register byte,
store address/value, zero non-store field, marker and final HALT. Independent
final AX constants guard against a self-consistent bad fixture. The validator
hashes both model source and itself and records each complete program.

```sh
python -u c4_release/c4_min/validate_vanilla_minparam.py \
  --dtype float32 --device cuda:1 --include-boundary \
  --output c4_release/analysis/vanilla_minparam/controlflow_word_fp32.json

python -u c4_release/c4_min/validate_vanilla_minparam.py \
  --dtype float64 --device cuda:1 --include-boundary \
  --output c4_release/analysis/vanilla_minparam/controlflow_word_fp64.json
```

Float64 here means float64 parameters and the stock Qwen2 forward. The
installed Transformers 4.57.6 `Qwen2RMSNorm.forward` casts activations to
float32 for normalization before casting back. This is not an all-fp64
realization of the scalar minimal cells.

## Remaining limits

The full-word address tests do not establish byte-coherent LC/SC behavior.
Instruction fetch still matches eight bits. The BOS zero sink and positional
selectors have finite history margins; only the recorded short traces are
certified. The canonical carrier's newer byte-memory and long-history fixes
were not imported. Comparisons and bitwise remain uncertified under the
complete-frame contract, and MUL/DIV/MOD are absent here. Full ISA, the
88-program corpus, self-hosting, self-emulation and minimal-cell weight
translation remain open for this prototype.
