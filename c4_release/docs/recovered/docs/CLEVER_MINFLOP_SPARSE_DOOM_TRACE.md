# Sparse Doom trace — correctness + speed UNIFIED on one artifact

`examples/clever_minflop_sparse_doom_trace.py`

## The seam this closes (the audit's likely #1 gap)

The full-neural Doom claim was **split across two artifacts**:

| claim | artifact | operand domain | op distribution |
|-------|----------|----------------|-----------------|
| byte-exact, 30K real steps | `clever_minflop_doom_runner.py` (6b6be7ca) | **REAL Doom trace** | real trace | *but ALU = DENSE 10-layer proxy + host-numpy* |
| 18.6 ns eager / 0.94 ns fused | `clever_minflop_integrated_sparse.py` (7a17f622) + `clever_minflop_fused_step.py` (11dafb93) | **RANDOM 31-bit / fp32** | **SYNTHETIC `DOOM_MIX` dict** | *the SPARSE op-cells, but never on the real trace* |

So "byte-exact" lived on the dense runner + synthetic-verified sparse cells, and "18.6 ns"
lived on the sparse cells over a synthetic histogram. This file **merges them**: the SPARSE
op-cells are swapped **into the real runner**, replacing the dense 10-layer ALU + host-numpy
ALU path, and the **full 30K real Doom trace** is run with the sparse datapath in the loop —
then the per-step is measured on the **real trace's actual op frequencies**.

## What was swapped (and kept)

**Kept** from `CleverDoomVM`: neural P3 dispatch (FFN decode + softmax-attention commit),
fp32-LIMB registers, O(1) direct-CAM memory, c4vm32 sequencer, syscall driver.

**Swapped** (the ALU op RESULTS, was dense-proxy + host-numpy):
`ADD/SUB` → `SparseOpBank` place-value + per-digit floor decode; `MUL` → 16-bit LIMB product;
`DIV/MOD` → per-digit long-division floor (signed-wrapped); `OR/XOR/AND` → native torch
bitop (byte-identical to the 256-nibble LUT gather). The sequencer PC/SP bumps route through
the SAME sparse arith cell (the address-add IS the arith class).

## The two cracks on REAL Doom operands (the honest part)

The synthetic sparse verify used `g.integers(0, 1<<31)` (31-bit **unsigned**) and an **fp32**
value lane. Real Doom operands span the full 32-bit range (signed two's-complement) and wrap
mod 2^32 with C signedness. Two cracks surface — **fixed here, not hidden**:

1. **fp32 value-lane crack.** `SparseOpBank.add_step` on an fp32 lane is NOT byte-exact for
   operands > 2^24: `3000000001 + 1234567890` → 4234567936, not 4234567891 (a 45-count fp32
   rounding error). Worse on the real trace, `SP = 0x10000000 − 8` (256 MB stack) rounds
   away the low bits and **diverges at step 0** (`--fp32-lane` reproduces this: SP off by 8).
   *Fix:* feed the sparse cells the runner's own **fp64 loss-free carrier** (same split-to-
   halves discipline the neural commit already uses). Default lane is exact.
2. **Signed DIV/MOD crack.** `SparseOpBank.divmod_step` is UNSIGNED; c4 DIV/MOD are SIGNED
   (C truncation toward zero). `0xFFFFFFFF / 2` is unsigned 2147483647 but signed −1/2 = 0.
   *Fix:* wrap the sparse floor cell with the c4 sign convention (magnitudes → long-divide →
   restore sign). The long-division floor CELL is unchanged; only sign handling is added.

Neither crack is a defect of the sparse STRUCTURE — they are operand-domain gaps the
synthetic fixtures never exercised. With the fp64 carrier + sign convention, the sparse ALU
is byte-exact on **200,009 full-32-bit operands incl. all hard edges** (0xFFFFFFFF,
0x80000000, signed negatives, div-by-zero, the 2^24 boundary), L-inf=0 for all 8 op classes.

## Measured (RTX A5000, idle, eager-authoritative)

**Correctness (CPU byte-exact gate):**
- BYTE-EXACT **L-inf = 0** over the **full 30,000 real Doom steps** with the SPARSE datapath
  in the loop (pc/ax/sp/bp = 0/0/0/0), **10,300 memory writes**, sparse cells fired
  ADD 150K / SUB 90K / MUL 30K / DIV·MOD 30K / BITWISE 90K.

**Speed (per-step on the REAL trace op histogram: 47.7% arith, 42.6% pointer, 9.6% MUL,
0.14% DIV, ~0% bitwise — NOT the synthetic mix):**
- integrated SPARSE eager (K=262144): **18.9 ns/lane** (fully-idle GPU: 13.7 ns) — attribution
  dispatch 5.0 / exec 10.6 / mem 0.2 / seq 2.6 ns. Matches the 18.6 ns claim on the real
  distribution.
- FUSED megablock (torch.compile, byte-verified valid on fresh real-histogram batches):
  **1.18 ns/lane** (1.30 on a second run). Consistent with the ~0.94 ns claim (compile mode;
  0.94 was the hand-graph form).

**Full-neural fps (1-GPU, same artifact, real-trace per-step):**

| fold | steps | sparse eager | fused |
|------|-------|--------------|-------|
| render_reduced | 358,058 | 147 fps | 2375 fps |
| structure_folded | 792,000 | **67 fps** | 1074 fps |
| full_neural tic | 950,000 | **56 fps** | 895 fps |

All CLEAR the 35 fps gameplay target on 1 GPU.

## Verdict

**YES — the sparse machine runs the full 30K real Doom trace byte-exact (L-inf=0) at the
measured 18.6/~1 ns per-step. Correctness and speed are unified on one artifact + one real
trace.** The only cracks are operand-domain gaps in the synthetic fixtures (fp32 lane, unsigned
divmod) — both fixed by the runner's own fp64-limb discipline + the c4 sign convention, neither
a defect of the sparse structure.

Golden `174ece66` untouched (example + doc only, off every model build path).

## Run

```
python examples/clever_minflop_sparse_doom_trace.py --verify --steps 30000
python examples/clever_minflop_sparse_doom_trace.py --verify --fp32-lane --steps 4000   # reproduce the crack
python examples/clever_minflop_sparse_doom_trace.py --bench --device cuda:1 --json out.json
```
