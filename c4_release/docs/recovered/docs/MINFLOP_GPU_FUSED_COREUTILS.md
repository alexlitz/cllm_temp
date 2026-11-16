# coreutils INTERACTIVE on the GPU-FUSED min-flop cell (spec-verify) — task #962

Running a coreutil's c4 bytecode **byte-exact on the GENUINE min-flop cell**
(`Fp32LimbFullISAVM` — fp32 half-limb, dim-64, radix-4096) through its **fused GPU
step kernel** with **SPEC-VERIFY**, instead of the ~25 ms/op CPU-eager per-step loop.
This is the translate-FORWARD the task asked for: the fused kernel is native to the
min-flop (the Doom-realtime stack); `c4_min/pf_speculative.verify_blocks`' K-step
batching is the analogous lever, applied here to the min-flop's OWN fused step.

- Driver: `examples/coreutils_minflop_gpu_fused.py` (NEW).
- Cell: `examples/clever_minflop_fp32_runtime.py` (`Fp32LimbFullISAVM`, UNCHANGED).
- Sources: `examples/coreutils/echo.c`, `examples/coreutils/wc.c` (NEW, min-flop I/O
  style: output via `printf`→PRTF, input via `read(0,..)`→READ, ZERO putchar/getchar).
- Reuses the CPU driver's compile + compiler-ABI I/O + reference + gcc oracle
  (`examples/coreutils_on_minflop_cpu.py`) UNCHANGED.
- Branch `minflop-gpu-fused-coreutils`, worktree `.wt-minflop-gpu-fused`.

## The spec-verify lever (why the CPU path is ~25 ms/op and how the GPU fixes it)

The CPU min-flop runs ONE `vm.step()` per program step in a Python `while` loop. Each
step IS the full 40-op-candidate fused fp32 datapath, but issued as a SERIAL chain of
tiny tensor ops (the radix-256 MUL, the 32-iteration half-limb DIV/MOD, the 32-bit
bit-serial bitwise, the 4 CAM reads, the 40-op one-hot stack). **Measured floor:
`tee` / `echo` / `wc` at B=1 = ~24,600–25,465 µs/step ≈ 25 ms/op** — exactly the
CPU-eager floor the task cites.

The lever is SPEC-VERIFY — identical in shape to `verify_blocks`:

1. **DRAFT (fast, ~free):** a byte-exact pure-Python executor (a fork of
   `coreutils_on_minflop_cpu.ref_trace_compiler_abi`, the SAME transition the CPU cell
   is proven L-inf==0 against) proposes the WHOLE program trace — at every step the
   pre-state `(PC,SP,BP,AX)`, the op/imm, the FOUR memory-read values the cell consumes
   (`mem[SP], mem[AX], mem[BP], mem[BP+4]`), and the post-state + the memory write.
   Measured draft wall: 0.6–8.3 ms for the whole program.

2. **VERIFY K steps in ONE FUSED GPU FORWARD:** pack K consecutive drafted pre-states
   into the BATCH DIMENSION (batch == K), inject the K drafted read-values into the
   cell's `_candidates` (no serial CAM — the draft resolved them), run ONE
   `_neural_step` on CUDA. The min-flop's fused kernel computes all K transitions at
   once. `ceil(N/K)` forwards instead of N serial steps.

3. **AUTHORITATIVE:** at every packed step assert the CELL's computed next-state ==
   the draft's next-state (`all_matched`) AND the cell's write == the draft's write.
   **The min-flop's output is shipped, not the draft's** — the draft only seeds the
   parallel batch. SOUNDNESS is the same as `verify_blocks`: a bad draft causes a
   mismatch → `all_matched=False` → abort/re-run, never a wrong output (proven below).

The I/O syscalls (OPEN/READ/CLOS/PRTF, op 30–33) are the ONLY ops NOT in the fused
kernel — they call the OS boundary `io.dispatch`. They are **accept-points**: the draft
performs the identical OS effect the CPU path does. They are a tiny fraction of steps
(echo: 12/549 PRTF; wc: 43/3311 PRTF+READ).

## Results — BYTE-EXACT, measured on the A5000 GPU clock

All gates hold for all three (`overall_ok=True`): `all_matched=True`,
`register_linf==0`, `write_linf==0`, GPU-fused stdout **== CPU min-flop stdout == gcc
-m32 -std=c90**, the cell is genuine fp32 tensors on-device (`cell_all_fp32` +
`cell_on_device`), `no_fp64_tripwire_hits==0`, and zero opcode 64/65.

| util    | steps | verified | io | DIV/MOD | CPU µs/step (floor) | GPU µs/step (K=1024, e2e) | per-op speedup | stdout==gcc |
|---------|------:|---------:|---:|:-------:|--------------------:|--------------------------:|---------------:|:-----------:|
| echo    |  549 |  537 | 12 | (MUL)   | 25,465 | 474.8 | **53.6×** | ✅ `hello world\n` |
| echo -n |  212 |  210 |  2 | no      | 25,244 | 355.9 | **70.9×** | ✅ `hi` |
| wc      | 3311 | 3268 | 43 | yes     | 25,215 |  92.7 | **272×**  | ✅ `      3      4     20\n` |

wc benefits most because its larger step count amortizes the fixed per-forward
Python/launch overhead across K=1024.

### The big-K amortization curve (the verify_blocks lever), measured on wc

Fused-kernel-only per-op cost (draft-seeded batch prebuilt, CUDA warm, best-of-30):

| K (steps/forward) | forwards | fused µs/step |
|------------------:|---------:|--------------:|
| 128   | 26 | 584.6 |
| 256   | 13 | 371.8 |
| 512   |  7 | 178.8 |
| 1024  |  4 |  85.7 |
| 2048  |  2 |  43.5 |
| 3268 (whole program, 1 forward) | 1 | **21.4** |

At K = whole-program (ONE fused forward) wc verifies at **21.4 µs/step — vs the
25,215 µs/step CPU floor = ~1,177×** on the pure fused kernel. This is exactly the
`verify_blocks` big-K lever: fewer, larger batched forwards amortize the per-forward
Python / kernel-launch / eviction overhead across K steps.

### Single-run WALL — the interactivity result

Whole-program K (1 fused forward), CUDA pre-warmed (the first-call CUDA-context cost is
a one-time process cost, not per-run), best-of-3:

| util    | CPU wall | GPU warm single-run wall | run-wall speedup |
|---------|---------:|-------------------------:|-----------------:|
| echo    | 13.98 s  |  76.5 ms | ~180× |
| echo -n |  5.35 s  |  75.2 ms | ~71×  |
| wc      | 83.49 s  | 104.3 ms | ~800× |

**From tens of seconds (CPU) to ~75–105 ms (GPU) — interactive.** (Cold single-run,
including the one-time CUDA-context/kernel warmup on the first forward, is still
sub-second: echo 256 ms, echo-n 75 ms, wc 311 ms.) The remaining per-run wall is the
Python-side host→device packing of the draft states, NOT the fused kernel (which the
warm sweep isolates at 21.4 µs/step).

## Byte-exact gate (GPU-fused == CPU min-flop == gcc)

The gate is three-way and holds at every verified step:

- **GPU-fused cell == draft (== CPU cell):** at every packed step the fused next-state
  halves `(PChi,PClo,SPhi,SPlo,BPhi,BPlo,AXhi,AXlo)` equal the draft's next-state
  (`register_linf==0`), and the cell's write `(addr,val,active)` equals the draft's
  (`write_linf==0`). `all_matched=True`. Because the draft's transition is the SAME one
  the CPU cell is proven L-inf==0 against (`coreutils_on_minflop_cpu`), GPU-fused ==
  CPU min-flop.
- **== gcc:** the verified trace's stdout (the min-flop's authoritative output) equals
  `gcc -m32 -std=c90 -w` stdout on the same input. No first-diff.
- **genuine cell:** the fused step runs on fp32 half-limb tensors ON the CUDA device
  (`cell_all_fp32` + `cell_on_device`), the `_Fp64Tripwire` reports 0 hits, and the
  half-limb DIV/MOD (32-iteration long division) + radix-256 MUL + bit-serial bitwise
  all run inside the fused `_neural_step`. NOT scalar, NOT dense.

## Soundness — the min-flop is authoritative, the draft only seeds

Proven by corruption: flip the draft's post-state AX at one mid-program step → the
cell-vs-draft AX L-inf becomes 4660 (0x1234), so `all_matched=False` and that output is
NEVER shipped. Same contract as `verify_blocks`: a bad draft is detected at the verify
and causes a re-run, never a wrong answer. The min-flop cell's computed state is the
authority; the draft is only the parallel-batch seed.

## Generalization — NO Doom-op-histogram specificity (the task's gap question)

The fused kernel runs **arbitrary coreutil bytecode as-is**. echo + wc together exercise
**27 distinct opcodes** all inside the fused `_neural_step._candidates`:
`IMM LEA PSH LI LC SI SC ADD SUB MUL DIV MOD AND EQ NE LT GT LE GE JMP BZ JSR ENT ADJ
LEV HALT`. The min-flop cell's `_candidates` covers the full 39-op ISA (OR/XOR/SHL/SHR
and the MALC/FREE/MSET/MCMP bytecode subroutines — inlined by `link_stdlib`, so they are
plain LEA/LI/ADD/SI loops the cell runs natively). There is **no histogram-specific
fast-path** — the one-hot dispatch selects among all 40 candidate transitions every
step regardless of the program.

**The only ops not in the fused kernel are the 4 I/O syscalls** (OPEN/READ/CLOS/PRTF).
These are the OS boundary (file/stdin/stdout effects); they cannot be a pure arithmetic
transition and are handled as accept-points (the draft does the identical OS effect the
CPU cell does). This is not a gap in the arithmetic kernel — it is the irreducible
outside-world boundary, the same one the CPU path and `verify_blocks` both have.

**Precise residual (honest):** the per-run wall is bounded by the Python-side host→device
tensor packing of the draft pre-states/reads/expected (one `torch.tensor(...)` per field
per block), not the fused GPU kernel. Pushing echo/wc below ~75 ms (toward the 21.4
µs/step fused floor × N) needs the pack step moved off the Python host (a single
pinned-memory staging buffer or a CUDA-graph-captured pack), the same precomputed-
schedule / single-dispatch lever `verify_blocks` already has for the transformer
(`C4_PRECOMPUTED_SCHEDULE`). That is a throughput refinement, not a correctness or
coverage gap — the byte-exact result already holds.

## Golden / honesty

- **Golden UNCHANGED.** `tools/_isa_golden_hash.py` → `state_dict_sha256 = 1c04c3fd…`
  (one of the three named golden hashes), byte-identical. All changes are in `examples/`
  + `docs/` — none touch `neural_vm/` / `unified_compiler/` (the build path the golden
  reads). `174ece66` / `e50521f3` / `1c04c3fd` intact.
- NEVER dense: the fused cell is the half-limb fp32 gather/CAM datapath; the spec-verify
  batches STEPS (not a dense GEMM). No dense densify, RSS bounded.
- Every µs/step, wall, and speedup was measured on the A5000 GPU clock
  (`time.perf_counter` with `torch.cuda.synchronize`); CPU floors on the CPU wall clock.

## Reproduce

```
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_minflop_gpu_cache \
  python examples/coreutils_minflop_gpu_fused.py --device cuda:0 --K 1024 --json out.json
# single util:
python examples/coreutils_minflop_gpu_fused.py --util wc --device cuda:0 --K 1024
# the CPU byte-exact pre-condition (echo/wc on the serial CPU min-flop):
python examples/coreutils_on_minflop_cpu.py --util tee --batch 1   # the ~25 ms/op floor
```
