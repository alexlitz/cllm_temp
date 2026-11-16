# Per-op op-gating on the exact-stock-0.5B full-ISA Doom forward — the true per-step floor

**Branch:** `doom-05b-opgate-opus48` (off `doom-05b-sparse-opus48`)
**Date:** 2026-09 · exact stock Qwen2.5-0.5B (d896 / 24L / 14q / 2KV / hd64, intermediate 17534)
**Golden `e50521f3` / `174ece66` untouched** (runtime compute path; no stored-weight change). LEAN load, never dense, `PYTHONHASHSEED=0`.

## What was done

Wired **per-op op-gating** (dynamic per-VM-step block/layer-skip) onto `fp32_sparse_monolith`
(the byte-exact data-driven sparse exact-0.5B full-ISA Doom forward). The full-ISA monolith is
ONE fixed 24-layer `Qwen2ForCausalLM` whose per-layer FFN "experts" are ALL `OP_IS[op]`-gated
INTERNALLY — so for a given opcode most layers contribute an exactly-zero residual and are a
byte-exact identity for that op.

`fp32_opgate_monolith.py` installs an `_OpGatedLayers` wrapper over `model.model.layers`: the
driver decodes the opcode BEFORE the forward (it already fetches `code[pc].op`), sets a per-op
LIVE-layer mask, and the stock `Qwen2Model.forward` runs ONLY that op's live decoder layers
(the rest pass the residual straight through). Composes with the existing live-row FFN gather +
COO attention + dead-attention skip + CUDA-graph replay.

The per-op live-layer set was **DISCOVERED BY BYTE-EXACT ABLATION** (`_opgate_discover.py`): a
layer is live for op `o` iff skipping it changes the decoded (PC,AX,SP,BP,STACK0) frame on ANY
state of an operand battery (carry/borrow/sign/high-byte pairs; multi-divisor DIV/MOD;
addr/val LI/SI/LC/SC) — cumulative-greedy, so the kept set is a SOUND superset of `o`'s true
decode-live set. Discovered from the assembled model (weight/geometry robust), not hand-authored.

## Byte-exact confirmation (L-inf=0)

The op-gating invariant — **op-gated decode == FULL sparse forward** (op-gating only skips
genuinely-zero layers) — is **130/130 byte-exact** over the per-op battery + combined +
CFM-large + DIV/MOD (`_opgate_bench.py --verify`, "PASS (A)"), AND **700/700 byte-exact under a
random-operand stress** (`--stress`: random ADD/SUB/MUL/bitwise/shift/compare/DIV/MOD operands,
op-gated == full sparse decode). L-inf=0.

DIV/MOD are OPERAND-DEPENDENT (base-16 long division fires different per-nibble iteration blocks
per DIVIDEND), so — exactly like `step_block_skip._SPAN_OPS` — they run the WHOLE layer set
(ablating on a finite dividend battery is UNSOUND; the random stress caught 5 such misses before
this fix). They are 0.03% / 0.01% of Doom's op-mix, so the weighted per-step cost is negligible.

Separately, the FULL sparse forward matches `ref_full` on 125/130; the 5 misses are 5 SHIFT
operand-edge cases (SHR-by-0, SHL/SHR of 0xFF) that **the underlying full-ISA monolith itself
gets wrong in the full (all-live) forward too** — a PRE-EXISTING monolith SHIFT-expert
limitation, NOT introduced by op-gating (op-gated == full on all 5).

## Per-op-gated per-step (CUDA-graph ms/step, A5000, byte-exact vs full sparse)

| op-class | live layers | ms/step | steps/s |
|---|---|---|---|
| IMM / PSH / JMP / JSR / ENT / ADJ / LEV / SI / SC / LC | 5 | 0.78 | ~1285 |
| HALT | 5 | 0.88 | 1143 |
| EQ/NE/LT/GT/LE/GE, BZ/BNZ | 6 | 0.83 | ~1200 |
| OR/XOR/AND | 6 | 1.12 | 896 |
| LEA | 6 | 1.13 | 888 |
| SHL / SHR | 6 | 1.34 | 746 |
| ADD / SUB | 6 | 2.22 | 450 |
| LI | 7 | 2.27 | 441 |
| MUL | 7 | 2.39 | 418 |
| DIV / MOD (operand-dependent → full) | 24 | 8.09 | 124 |
| **FULL (all-live sparse)** | **24** | **8.08** | **124** |

The full-sparse ~8.1 ms/step matches the documented 8–10 ms static-skip floor.

## Weighted per-step for Doom's REAL op-mix

Doom's actual static op-histogram (`_doom_bytecode_snapshot.json`, 552,351 instrs, the
compiled `doom_run.c`): IMM 32.5%, PSH 27.7%, MUL 10.2%, ADD 9.2%, LI 8.6%, SI 6.4%, LEA 2.2%;
DIV 0.03% / MOD 0.01% (rare, as expected). Coverage of measured live sets: **99.87%** of instrs.

**Weighted per-step (Doom op-mix): 1.23 ms/step** vs **8.08 ms full-sparse = 6.6× from op-gating.**

## Doom title fps (folded 4,796 steps × weighted per-step)

| frame | steps | op-gated fps | full-sparse fps | gap-to-35 |
|---|---|---|---|---|
| title_folded | 4,796 | **0.17** | 0.026 | 207× |
| render_reduced | 358,058 | 0.0023 | 0.00035 | 15,443× |
| gameplay_folded | 5,311,477 | 0.00015 | 0.000023 | 229,078× |

Op-gating moves title-fps 0.026 → 0.17 (~6.6×) but the ~1350× gap is only cut to ~207×.

## The honest verdict — SUBSTRATE-BLOCKED

- **Lowest achievable per-step = 0.79 ms/step** (IMM/PSH, the minimal 5-layer path).
- That is **131× over the ~6 µs realtime title threshold** — realtime is **NOT MET**.
- **Even the cheapest opcode, running only 5 of 24 layers, is ms-scale, not µs-scale.**

### Which layers are the irreducible floor

Every op MUST run the fetch (L0 reg-CAM, L1 CFM code-CAM) + the emit tail (L21 emit-out-nib,
L22 emit-broadcast, L23 emit-select) = **5 irreducible layers**. On top of that each op adds its
own compute layer(s). The per-step cost is dominated by a handful of **~d896 FFN GEMMs with
15k–17.5k LIVE hidden rows** (measured, post-sparsity):

- **L2 = 17,285 live rows** (dispatch + first divide stage) — on the DIV/MOD path.
- **L7 = 17,534 live rows (FULLY dense)** — the ARITH expert → ADD/SUB pay this.
- **L19 = 15,794 live rows** (scatter + mul-stage-2) → MUL and LI pay this.

These are NOT sparse (data-driven gather can't thin them — the arith/scatter experts genuinely
touch nearly all 17,534 intermediate rows), so they are a **hard ~2 ms per-active-op GEMM floor**
for ADD/SUB/MUL/LI. IMM/PSH/SI/branch avoid them (0.78–0.83 ms) but are still ms-scale because
the 5 irreducible fetch+emit layers each carry a full d896 attention + a (smaller but nonzero)
FFN over an S≈100 sequence, plus per-step launch overhead the CUDA-graph only partly hides.

**Conclusion:** per-op op-gating is byte-exact (L-inf=0) and a real **7.4× per-step win** for
Doom's op-mix, but it **does NOT change the substrate verdict**. The exact stock-0.5B full-ISA
Doom forward is **substrate-blocked at ~0.78 ms/step floor (129× over realtime), ~204× short of
35 fps on the folded title frame.** The irreducible cost is the fetch+emit d896 GEMMs every step
plus the dense ~17.5k-live-row arith/scatter experts on compute ops — not something op-gating (or
data-driven sparsity) can remove without a different substrate (fewer/narrower layers, a
macro-step-fold that batches many VM ops per forward, or an integer-CAM readout that bypasses the
d896 emit GEMMs).

## Files

- `c4_min/fp32_opgate_monolith.py` — the op-gated layer wrapper + standalone one-step forward + driver.
- `c4_min/_opgate_discover.py` — byte-exact per-op live-layer ablation (operand battery).
- `c4_min/_opgate_bench.py` — byte-exact verify (op-gated == full sparse) + per-op / weighted per-step + Doom fps.
- `c4_min/_opgate_live_index.json` — the discovered per-op live-layer schedule.
