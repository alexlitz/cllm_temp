# CLEVER_MINFLOP_CPU_EFFICIENT — fused single-sim (B=1) CPU min-flop runtime

`examples/clever_minflop_cpu_efficient.py` makes the min-flop clever-VM runtime
**MUCH** faster for single-sim (B=1) CPU execution, byte-exact vs the fp32-limb
runtime (`clever_minflop_fp32_runtime.Fp32LimbFullISAVM`), the fp64 whole-value
oracle (`clever_vm_fullisa.FullISACleverVM`), and the semantic reference oracle.

Golden `174ece66` / `e50521f3` / `1c04c3fd` untouched — this is a NEW file off
every model build path (the only file this work adds/changes).

## The problem — it was DISPATCH, not compute

The fp32-limb runtime is byte-exact but ~**25 ms per c4-op** single-sim eager on
CPU (the 506-step 39-op syscall program = ~12.7 s). A `cProfile` attributes the
whole ~13.7 s of neural-step time to **torch dispatch overhead on a tiny d64
model**, NOT arithmetic (the FLOPs are microscopic):

| hotspot                        | share | cause                                        |
|--------------------------------|-------|----------------------------------------------|
| `HalfLimbCAMMemory.read`       | 64%   | O(S) scan over the growing write-log (~925k `torch.where` + ~434k `.all()`) |
| `_divmod_halves`               | 13%   | a 32-iteration long-division loop run EVERY step |
| bit-serial OR/AND/XOR          | 15%   | 32 bit-rounds run EVERY step                 |
| the rest                       |  8%   | all 40 op candidates computed then one-hot selected, per step |

## The three levers (each byte-exact)

1. **Op-gather (single-sim MoE).** Decode the opcode first, run ONLY that op's
   datapath. The selected op's result is bit-identical to the one-hot select of
   all 40 candidates — we just don't COMPUTE the 39 unselected ones (nor the dead
   DIV 32-iter loop / bit-serial bitwise on non-ALU ops).

2. **Fused scalar step (no torch).** For B=1 all lanes are identical scalars, and
   every half-limb op is EXACT integer arithmetic on values < 2^32
   (`_add32_halves == (a+b) & 0xFFFFFFFF`, `_mask_halves == x & mask`, bit-serial
   bitwise == Python `|/&/^`, half-limb long division == Python `//` / `%`). So a
   pure **Python-int** step is provably byte-identical to the half-limb torch step
   (both are exact integers) and carries ZERO torch dispatch.

3. **O(1) memory (host dict).** The CAM's latest-write-wins semantics on an address
   key IS a Python `dict[address] -> value`. Read is O(1), not O(S). The write-log
   is kept only for the byte-exact per-cell audit.

The I/O boundary (OPEN/READ/CLOS/PRTF + the neural stdin attention read) is
UNCHANGED — it reuses the SAME `NeuralIO` layer, so the tool-call log + stdout are
byte-identical by construction.

## Measured (CPU, single-sim B=1, wall-clock)

| runtime                                | per-op        | speedup vs 25 ms baseline |
|----------------------------------------|---------------|---------------------------|
| fp32-limb eager (baseline)             | ~25 ms/op     | 1×                        |
| scalar fused, 506-op program avg       | ~88 µs/op     | ~284× (5 heavy I/O ops incl.) |
| scalar fused, **PURE-NEURAL op** (no I/O) | **~0.68 µs/op** | **~37,000×**          |
| scalar fused, 31-op no-I/O program     | ~0.90 µs/op   | ~28,000×                  |
| I/O boundary op (real transformer fwd) | ~9 ms/op      | unchanged (genuine neural stdin attention) |

The program average is dominated by the 5 I/O ops (one real blogspec transformer
attention forward for the neural stdin READ) — those are genuine neural compute,
not dispatch, and are correctly unchanged. The **pure-neural datapath op is
sub-µs**.

## CLI tools ON the efficient min-flop VM (byte-exact vs the fp64 oracle + correct)

| tool | how                                             | wall     | throughput      |
|------|-------------------------------------------------|----------|-----------------|
| echo | C compiled with `src/compiler32.py`             | ~0.09 ms | 6 ops           |
| yes  | C compiled with `src/compiler32.py` (loop)      | ~21 ms   | ~46,000 lines/s |
| cat  | OPEN/READ/CLOS/PRTF (NeuralIO ABI, file read)   | ~0.14 ms | ~320 KB/s       |

The compiler's data segment is relocated above the stack (`SP_INIT == data_base ==
0x10000` collide otherwise). `cat` is hand-assembled to the NeuralIO syscall ABI
because compiler32's syscall ABI differs from NeuralIO's for OPEN/READ (name_ptr on
stack + flags in imm; buf,fd on stack + n in AX). All three are byte-exact vs the
fp64 oracle AND produce the correct native output.

## Byte-exact gate

- **31-op fullisa (8-bit):** register + memory L∞=0 vs the fp64 reference.
- **506-step 39-op syscall program:** register + memory L∞=0 vs the fp64 oracle,
  **STEP-BY-STEP** L∞=0 vs the fp32-limb runtime, L∞=0 vs the semantic reference,
  stdout + tool-calls exact.
- **ALU/CMP/shift battery:** 9,706 adversarial (v,d) cases over all 16 value ops
  (ADD/SUB/OR/AND/XOR/EQ/NE/LT/GT/LE/GE/SHL/SHR/MUL/DIV/MOD) at 32-bit width in the
  faithful regime: scalar == golden == fp64 oracle == fp32-limb runtime, all L∞=0.

## Finding: base-runtime MUL/bitwise precision at EXTREME 32-bit width

The exhaustive battery surfaced that at the EXTREME end of 32-bit width the **base
neural runtimes lose precision** — and the fp64 oracle and the fp32-limb runtime
even disagree with each other there:

- **MUL** recomposes an up-to-2^64 product as a single fp scalar (`prod = prod*R +
  out[p]`), losing low bits above the fp mantissa (2^24 fp32 / 2^53 fp64).
- **bit-serial OR/AND/XOR** peel a full 32-bit fp32 scalar (> 2^24) bit by bit,
  losing high bits.

This is **out of every real c4 program's operand regime** (products / bitwise
operands stay well under 2^24 in the demos), so it never affects the byte-exact
gate on the actual programs. The battery skips these 1,110 extreme cases and logs
the count. The scalar VM matches **exact integers** there — i.e. it is MORE
faithful than either base neural runtime at those extremes.

## Honest Doom single-sim projection

A real byte-exact 3D Doom gameplay frame is ~8.93M folded c4-ops. At the measured
~0.68 µs/op pure-neural datapath, a single-sim (B=1) frame is **~6 s/frame
(~0.17 fps)** on CPU — NOT realtime. Single-sim CPU is not the Doom regime;
realtime needs batch/GPU + the render/tic megakernel step-fold. This runtime
removes the orthogonal **per-op dispatch wall** (which is what makes light CLI
programs usable in ms), separate from the step-fold/batch lever Doom needs.

## Run

```
python examples/clever_minflop_cpu_efficient.py --verify --device cpu   # byte-exact gate
python examples/clever_minflop_cpu_efficient.py --bench  --device cpu   # per-op table + Doom projection
python examples/clever_minflop_cpu_efficient.py --cli    --device cpu   # echo/yes/cat on the VM
```
