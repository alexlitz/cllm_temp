# 10 coreutils on the MIN-FLOP model's genuine math — ENTIRELY on CPU, batched, byte-exact vs gcc, ZERO putchar/getchar

This runs the 10 c4-subset-C90 coreutils on the **genuine minimal-FLOP clever c4-VM
cell** — `Fp32LimbFullISAVM` (fp32 half-limb, dim-64, radix-4096, weight-tied
~42-param cell applied MSB-serial per digit) + its CAM memory — **entirely on CPU**,
**batched** (B lanes, vLLM-style throughput), **byte-exact vs `gcc -m32 -std=c90`**,
with **ZERO `putchar`/`getchar` anywhere** (no opcode 64/65 in any program).

- Model / driver: `examples/clever_minflop_fp32_runtime.py` (`Fp32LimbFullISAVM`),
  `examples/coreutils_on_minflop_cpu.py`.
- Sources (I/O rewritten, logic unchanged): `examples/coreutils/{rev,head,tail,tr,cut,seq,tee,od,base64,sort}.c`.
- Branch `coreutils-minflop-cpu`, worktree `.wt-coreutils-minflop`.

## Results (measured on the CPU wall clock, B=64)

| util | steps | DIV/MOD | B | CPU wall(s) | µs/lane-step | steps/s | register_linf | memory_linf | stdout==gcc | putchar/getchar in .c | op64/65 in program |
|------|------:|:-------:|--:|------------:|-------------:|--------:|:-------------:|:-----------:|:-----------:|:---------------------:|:------------------:|
| rev    |  853 | yes | 64 |  33.72 |  617.6 | 1619 | 0 | 0 | ✅ True | 0 | 0/0 |
| head   |  618 | no  | 64 |  20.92 |  528.9 | 1891 | 0 | 0 | ✅ True | 0 | 0/0 |
| tail   | 1581 | yes | 64 |  94.29 |  931.9 | 1073 | 0 | 0 | ✅ True | 0 | 0/0 |
| tr     | 1259 | no  | 64 |  66.47 |  825.0 | 1212 | 0 | 0 | ✅ True | 0 | 0/0 |
| cut    | 1110 | yes | 64 |  53.76 |  756.7 | 1322 | 0 | 0 | ✅ True | 0 | 0/0 |
| seq    |  639 | yes | 64 |  20.89 |  510.7 | 1958 | 0 | 0 | ✅ True | 0 | 0/0 |
| tee    |  260 | no  | 64 |   6.44 |  387.1 | 2583 | 0 | 0 | ✅ True | 0 | 0/0 |
| od     |  349 | yes | 64 |   9.34 |  418.1 | 2392 | 0 | 0 | ✅ True | 0 | 0/0 |
| base64 |  488 | yes | 64 |  15.76 |  504.7 | 1981 | 0 | 0 | ✅ True | 0 | 0/0 |
| sort   | 2284 | yes | 64 | 177.04 | 1211.2 |  826 | 0 | 0 | ✅ True | 0 | 0/0 |

**10/10 PASS.**  Every util: register_linf==0 AND memory_linf==0 vs the pure-Python
reference (gate i), stdout == `gcc -m32 -std=c90` (gate ii), all_lanes_identical over
the B=64 batch, all registers fp32, zero fp64-tripwire hits, and zero opcode 64/65.

(`steps` is the DYNAMIC step count run on the min-flop cell — the limb VM matched the
reference exactly, so these are the true counts, e.g. tail 1581, sort 2284.)

## The two byte-exact gates (both hold, per util)

**(i) The transformer's math is exact.**  The min-flop LIMB runtime's `register_linf`
and `memory_linf` are **0** vs a pure-Python reference trace (`ref_trace_compiler_abi`
in the driver — a compiler-ABI fork of `clever_vm_fullisa.ref_state_trace_syscalls`,
NO neural forward, NO tensors).  This is the "genuine min-flop cell math is exact"
proof.  Confirmed the cell actually runs: for `od` at B=8, `BitSerialBitwise.forward`
(the per-step bit-serial AND/OR/XOR cell) is called 2034 times on **fp32 tensors of
shape (8,)** (batched lanes, NOT scalars); PC/SP/AX are fp32 half-limb tensors; the VM
is `Fp32LimbFullISAVM`.  The MUL/DIV/MOD run the radix-256 limb schoolbook / half-limb
long division, and the CAM memory read is the address-keyed recency gather — none of it
a scalar/dense shortcut.

**(ii) stdout == gcc.**  `bytes(vm.io.stdout)` equals `gcc -m32 -std=c90 -w` stdout on
the same input, for all 10.  No first-diff — all exact.

The `all_lanes_identical` (B=64) + `register/memory L-inf==0` is the exactness proof;
`no_fp64_tripwire_hits==0` proves the min-flop cell never leaves fp32.

## HARD RULE #1 — NO putchar / NO getchar ANYWHERE (verified)

`grep -c -E 'putchar|getchar'` == **0** for all 10 `.c` sources, AND every compiled
program contains **ZERO opcode 64 (GETCHAR)** and **ZERO opcode 65 (PUTCHAR)** (grepped
the emitted `isa.Instr` ops — total op64=0, op65=0 across all 10).  The utils' I/O was
**rewritten** (logic unchanged) to use the ISA syscalls the min-flop VM genuinely
processes:

- **Output** via `printf("%c", c)` → the **PRTF** syscall (op 33), one byte exact per
  call (`%c` writes `arg & 0xFF`, byte-exact for every value incl. `\n`, `\0`, 0xFF).
- **Input** via `read(0, &b, 1)` → the **READ** syscall (op 31), reading stdin fd 0
  (returns bytes-read; 0 == EOF → `rdc()` returns -1).

Each source defines its own tiny `rdc()` (read char) / `wrc(c)` (write char) helper over
`read`/`printf` — these are NOT `putchar`/`getchar` and are NOT shims of them; the
compiler's built-in `getchar`/`putchar` `Sys` symbols are never referenced, so opcodes
64/65 are never emitted.  There is no `write` syscall in the min-flop ISA
(MALC/MSET/MCMP/PRTF/OPEN/READ/CLOS/EXIT) — output is PRTF, per the spec.

The VM **fetches + decodes + dispatches** PRTF/READ through its one-hot step; the driver
performs ONLY the OS effect (append bytes to `vm.io.stdout` / consume `stdin_bytes`).
The compiler-ABI arg marshalling (`CompilerABINeuralIO`) is the one guarded I/O-boundary
helper (the classic-c4 PSH-args-then-ADJ convention differs from the hand-authored
tool-call ABI); it touches only the outside-world boundary, never the neural datapath.

## HARD RULE #2 — min-flop model, ENTIRELY on CPU (verified)

`device="cpu"` everywhere, no CUDA.  Model = `Fp32LimbFullISAVM` (the genuine fp32
half-limb full-ISA cell: registers PC/SP/BP/AX are 16-bit half-pairs, memory is the
half-keyed direct-CAM, the one-hot dispatch + ALU families + 8 syscalls all run on
halves, no fp64 tensor ever created — asserted by the `_Fp64Tripwire`, 0 hits).

## The LEAN gate (avoids the prior double-VM slowness)

We run ONLY the min-flop LIMB runtime + the pure-Python reference trace.  We do **NOT**
run the fp64 whole-value `FullISACleverVM` per util (that was the prior bottleneck — an
fp32-vs-fp64 equivalence check, not the min-flop-math gate).  A one-off fp64 equivalence
spot-check (`--fp64-spotcheck`) on the smallest util (tee) confirms
`reg_linf_vs_fp64==0`, `mem_linf_vs_fp64==0`, `stdout_limb_eq_fp64==True`,
`byte_exact_vs_fp64==True` — the fp32-limb datapath loses nothing vs fp64.

## CPU batched throughput (the vLLM lever), measured

The per-STEP wall is dominated by the FIXED genuine-cell cost (~11 ms/step: the
always-computed radix-256 MUL, the 32-iteration half-limb divmod, the 32-bit bit-serial
bitwise — the "compute all candidates" megakernel style) plus the O(steps) CAM read
growth.  B-lane batching is the throughput lever — it amortizes that fixed per-step
Python/cell overhead across B lanes (each lane runs the same program; assert all lanes
identical).  Measured on `tee` (CPU wall):

| B | ms/step | µs/lane-step | lane-steps/s |
|--:|--------:|-------------:|-------------:|
|    1 | 10.66 | 10656.1 |    94 |
|   16 | 10.77 |   672.9 |  1486 |
|  256 | 11.15 |    43.6 | 22950 |
| 1024 | 13.03 |    12.7 | 78568 |

i.e. B=1 → B=1024 drops per-lane-step ~840× (10656 → 12.7 µs), the fixed per-step cost
divided across lanes.  This is the CPU analogue of the earlier min-flop figures (~325 µs
single-sim / ~0.5 µs batched B=4096 / ~0.11 µs saturating) — the same amortization curve;
the absolute µs floor here is higher because this is the full 40-op-candidate CPU cell in
eager PyTorch (thousands of tiny tensor ops/step), not a fused kernel.  The B=64 run-to-
completion table above uses a modest batch (387–1211 µs/lane-step, growing with the CAM);
larger B pushes toward the ~12.7 µs/lane-step saturating floor.

## ISA-op adequacy (per util)

Every util fits the 39-op min-flop ISA (no util needs an op it lacks).  The utils use
IMM/LEA/PSH/LI/LC/SI/SC + ADD/SUB/MUL/DIV/AND + EQ/NE/LT/GT/LE/GE + JMP/BZ/BNZ/JSR/ENT/
ADJ/LEV + PRTF/READ.  None use SHL/SHR/OR/XOR/MOD/OPEN/CLOS/MSET/MCMP.  (DIV/MOD column:
`seq` genuinely exercises DIV for `/10` digit extraction; `base64`/`od`/`rev`/`tail`/
`cut`/`sort` use DIV for `/16`,`/4`,`/64` etc.)

## Fixes made to the min-flop runtime (off the model build path)

Two genuine bugs in `Fp32LimbFullISAVM` were exposed by the 32-bit-range coreutil math
(the prior syscall-only verify used small non-negative operands and never hit them):

1. **ALU 32-bit precision (the load-bearing fix).**  MUL/DIV/MOD/bitwise/shift
   reconstructed a `vstk_lo + _H*vstk_hi` scalar up to 2^32 — which EXCEEDS fp32's 2^24
   exact-integer ceiling, silently corrupting any op on a high 32-bit operand
   (`0xFFFFFFFF * 1` gave 0, breaking the `-1` EOF literal comparison).  Now every ALU
   cell ingests its operands limb-by-limb from the 16-bit HALVES (each < 2^16, fp32-
   EXACT): MUL via base-256 limbs extracted from the halves; DIV/MOD reads each MSB-first
   dividend bit from the halves; bitwise runs the bit-serial cell per-half.  Verified
   byte-exact across the full 0..2^32 range (MUL/DIV/MOD/AND/OR/XOR) + the existing
   31-op (8-bit) and 39-op (32-bit) verify still pass L-inf=0, zero fp64.

2. **Signed CMP.**  The genuine c4 `int` comparison is SIGNED (two's-complement) — this
   is what gcc does and what these utils rely on (`i >= 0` with i=-1, `found < 0`,
   `scmp(...) < 0`).  The `nibble_cmp` "unsigned" note is a demo simplification for the
   non-negative syscall program.  Both the limb VM (`_ge_s32_halves`) and the reference
   now do signed 32-bit order; the 8-bit demo width stays unsigned (unchanged).  The
   31/39-op verify stays byte-exact.

3. **LEV.**  Restored `SP = BP + 8` on LEV (matches `CleverVM.nSP[isa.LEV] = BP + 8` and
   the reference `sp = bp; ...; sp += 8`) — the prior `SP + 8` only coincided when
   SP==BP at LEV.

All three changes are in `examples/clever_minflop_fp32_runtime.py`, which is off every
model build path.

## Golden / honesty

- **Golden UNCHANGED.**  `tools/_isa_golden_hash.py` reports the model
  `state_dict_sha256 = 1c04c3fd…` (one of the three golden hashes named in the task),
  byte-identical.  All changes are confined to `examples/` (coreutil sources + the
  min-flop runtime + the driver) — none touch `neural_vm/unified_compiler/` (the build
  path the golden reads).  `174ece66` / `e50521f3` / `1c04c3fd` intact.
- It IS the genuine min-flop CELL forward (fp32-limb tensor datapath per digit + CAM
  memory read), NOT scalar, NOT dense — confirmed by the `BitSerialBitwise.forward`
  tensor-shape/dtype spy, the `Fp32LimbFullISAVM` class, and the fp32 half-limb
  registers.  `all_lanes_identical` + `register/memory L-inf==0` is the exactness proof.
- All µs/step and steps/s figures were measured on the CPU wall clock (`time.perf_counter`).

## Reproduce

```
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_minflop_cpu_cache \
  python examples/coreutils_on_minflop_cpu.py --batch 64 --json out.json
# one-off fp64 equivalence spot-check on the smallest util:
python examples/coreutils_on_minflop_cpu.py --util tee --fp64-spotcheck
# the underlying limb runtime byte-exact verify (31-op 8-bit + 39-op 32-bit):
python examples/clever_minflop_fp32_runtime.py --verify --device cpu
```

---

# MEASURED single-run latency + ops/byte scaling on reasonably-sized inputs (2026-09-09)

The B=64 table above uses the SAME 10 tiny fixtures the suite ships with (8–15 B).
This section **replaces the earlier extrapolation with directly-measured numbers** on
**reasonably-sized ASCII inputs** for the 3 representative utils `rev`, `tr`, `sort`,
at **B=1** (the single-run latency that matters), plus one batched throughput point.
All wall/per-op figures below were **measured on the CPU wall clock**
(`time.perf_counter`), timing **only the step loop** (the VM `__init__` build is
≈0.001 s — negligible — and is excluded). Harness:
`examples/measure_minflop_scaling.py` (a measurement-only fork of the driver; off every
model build path). Model = the genuine `Fp32LimbFullISAVM` min-flop cell, `device="cpu"`,
NOT the draft, NOT dense.

## The headline: c4-OPS are LINEAR in input, but single-run WALL is ~QUADRATIC

The **c4-op count IS linear** (rev ≈ 96 ops/byte; tr ≈ 1383 ops/byte; sort is
superlinear because its algorithm is O(n²) in line count). But the **B=1 wall-clock is
super-linear (≈ quadratic in steps)** because the min-flop VM's memory is an
**append-only recency-CAM** whose `read` scans the write-log — so the *per-op* cost
GROWS O(steps) over a run. Measured directly on the clean `rev` pair:

| util | input bytes | c4-ops | ops/byte | B=1 wall (s) | avg per-op (ms) | reg L∞ | mem L∞ | =gcc |
|------|------------:|-------:|---------:|-------------:|----------------:|:------:|:------:|:----:|
| rev  |  32 |  3199 |   99.97 |  283.31 |  88.56 | 0 | 0 | ✅ |
| rev  |  64 |  6255 |   97.73 |  977.57 | 156.29 | 0 | 0 | ✅ |
| tr   |   4 |  4890 | 1222.50 |  793.68 | 162.31 | 0 | 0 | ✅ |
| sort |  24 |  3777 |  157.38 |  415.80 | 110.09 | 0 | 0 | ✅ |
| sort |  32 |  5161 |  161.28 |  743.70 | 144.10 | 0 | 0 | ✅ |

**All 5 measured runs PASS both byte-exact gates** — `register_linf==0` **AND**
`memory_linf==0` vs the pure-Python reference trace, `stdout == gcc -m32 -std=c90` on
the SAME input (no first-diff), all lanes identical, all registers fp32, **zero
fp64-tripwire hits**, zero op64/op65. The bigger inputs did **not** break byte-exactness.
(`tr` really does the `a-z`→`A-Z` translate: `abcdefgh` → `ABCDEFGH`, `out==in.upper()`,
byte-identical to gcc. `rev`, `sort` inputs are distinct newline-terminated ASCII lines.)

Notes: rev/tr/sort/24 rows were measured **solo** (uncontended CPU). The `sort 32 B`
row was measured under 3-way CPU concurrency, so its per-op is modestly **inflated** vs
solo — it is kept as a supplementary point and flagged; the **clean sort per-op anchor
is the 24 B solo row (110.09 ms)**. Per-op is also **workload-dependent** (sort/tr touch
more memory per step than rev → higher floor), not just run-length-dependent.

## The measured per-op-growth law (why the wall is quadratic)

Fitting `per_op(k) ≈ c0 + c1·k` to the **clean** `rev` pair (32 B → avg 88.56 ms over
3199 steps; 64 B → avg 156.29 ms over 6255 steps) gives, EXACTLY reproducing both
measured walls:

```
rev:  per_op(k) ≈ 17.7 ms + 0.0443 ms·k        (k = step index, 0..N)
      avg per-op(N) ≈ 17.7 + 0.0443·N/2
      single-run wall(N) ≈ N·17.7 ms + 0.0443·N²/2 ms     ← quadratic in N
      c4-ops N(bytes) ≈ 95.5·bytes + 143       (linear; ops/byte → ~95.9)
```

So the **derived single-run latency formula** is
`wall ≈ (ops/byte · bytes) · c0 + ½·c1·(ops/byte · bytes)²` — the **linear** term is
`ops/byte × bytes × per-op-floor`; the **quadratic** term is the O(steps) recency-CAM
read growth. (A bounded-KV / fused-CAM kernel would flatten `c1→0` and make the wall
linear — but that is NOT what this eager-PyTorch min-flop cell runs, so we do not claim
it here.)

## Projections — clearly labeled MEASURED vs PROJECTED-from-measured

Only the rows above are **measured**. Everything below is
**projected-from-measured** (linear ops/byte + the measured quadratic-in-steps wall
law); we CAP the measured runs at the sizes that finish in ~≤15 min and project the rest
— we do **not** claim any wall we didn't put on the clock.

**rev** (measured: 32 B, 64 B):

| input | c4-ops | source | B=1 wall |
|-------|-------:|--------|---------:|
|   32 B |   3199 | **MEASURED** | **283.3 s** |
|   64 B |   6255 | **MEASURED** | **977.6 s** |
|  256 B |  24591 | projected | ~3.84 h |
| 1024 B |  97935 | projected | ~59.5 h |
|  10 KB | 978063 | projected | ~5894 h (~245 d) |

**sort** (measured: 24 B solo, 32 B contended; c4-ops are **superlinear** — O(n²) lines):

| input | c4-ops | source | B=1 wall |
|-------|-------:|--------|---------:|
|   24 B |    3777 | **MEASURED (solo)** | **415.8 s** |
|   32 B |    5161 | **MEASURED (contended)** | **743.7 s** |
|   64 B |   13166 | projected | ~1.25 h |
|  128 B |   35932 | projected | ~9.0 h |
|  256 B |  112013 | projected | ~86 h |
| 1024 B | 1466148 | projected | ~14681 h (double-superlinear: O(n²) ops × quadratic wall) |

**tr** (measured: 4 B solo; c4-ops ≈ 1383/byte — the 26-char literal-set scan per byte
is the most op-heavy; only ONE clean per-op point, so the wall `c1` reuses the rev CAM
proxy → the projected walls are ESTIMATES, labeled as such):

| input | c4-ops | source | B=1 wall |
|-------|-------:|--------|---------:|
|    4 B |   4890 | **MEASURED** | **793.7 s** |
|    8 B |  10040 | projected* | ~0.77 h |
|   16 B |  20502 | projected* | ~2.89 h |
|   64 B |  89673 | projected* | ~50.9 h |
|  256 B | 358095 | projected* | ~795 h |
| 1024 B |1416636 | projected* | ~12375 h |

`*` tr walls reuse rev's CAM-growth `c1` (same recency-CAM mechanism) since tr has only
one clean per-op point — treat as order-of-magnitude estimates, not measured.

## The batched-throughput point (throughput vs latency distinction) — MEASURED

Batching does **NOT** shorten a single stream's wall (the step count is fixed, so B=256
runs the same 3199 steps in ~the same ~300 s wall); it **amortizes the fixed per-step
cost across B lanes**, so per-op-**lane** throughput rises. Measured on `rev` 32 B
(same 3199 steps, all 256 lanes byte-identical, PASS all gates):

| B | wall (s) | µs/op-lane | op-lanes/s |
|--:|---------:|-----------:|-----------:|
|   1 | 283.31 | 88560.8 |   11.3 |
| 256 | 309.46 |   377.9 | 2646.4 |

i.e. B=1 → B=256 drops per-op-**lane** ~**234×** (88 561 → 377.9 µs) and lifts op-lane
throughput ~**234×** (11.3 → 2646 op-lanes/s), while the **single-run latency is
unchanged** (~290–310 s for 3199 ops either way). That is the throughput-vs-latency
distinction: batch B for *aggregate* op-lane throughput; it does nothing for the
*single-run* wall, which is set by the (quadratic-in-steps) per-stream cost above.

## Honesty / golden

- All wall + per-op figures were put on the CPU `perf_counter` clock; nothing here is a
  claimed wall we did not measure. The projected rows are explicitly labeled and derived
  from the measured linear-ops-per-byte + measured quadratic-in-steps wall law.
- Golden **`1c04c3fd`** (`tools/_isa_golden_hash.py`) UNCHANGED after this work;
  `174ece66` / `e50521f3` / `1c04c3fd` intact. The only new file is
  `examples/measure_minflop_scaling.py` (a measurement harness off every model build
  path) + this docs section. NEVER dense — every run is the genuine gather/CAM min-flop
  cell (`register/memory L∞==0`, all lanes identical, zero fp64-tripwire hits).

## Reproduce (scaling measurement)

```
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_minflop_cpu_cache \
  python examples/measure_minflop_scaling.py --util rev  --bytes 32  --batch 1
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_minflop_cpu_cache \
  python examples/measure_minflop_scaling.py --util sort --bytes 24  --batch 1
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_minflop_cpu_cache \
  python examples/measure_minflop_scaling.py --util tr   --bytes 4   --batch 1
# batched throughput point (per-op-lane / op-lanes/s):
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_minflop_cpu_cache \
  python examples/measure_minflop_scaling.py --util rev  --bytes 32  --batch 256
```
