# SELFSIM_L5B — the frame network evaluating its own stored weights, bit for bit

*[draft — AI-written, pending review]*

Branch `feat/selfsim-l5b` (worktree `~/c4_wt/selfsim-l5b`, off `minflop-canonical` 35d78334).
This is level L5b of `SELFHOST_LEVELS.md` §1. The machine runs a C program that evaluates the
network's actual stored weights with the network's float operations. Every intermediate value
is bit-equal to a **named reference forward**. The simulated network runs a target program, and
its token stream is checked against the real network's.

Code: `c4_min/selfsim_l5b/`. No stored weight and no package file was changed.

"The network" means the 35-byte-token frame networks of `c4_min/minparam_frames`:
* **fp64**: the base build, fingerprint `67c15c67…`.
* **fp32u**: the fp32 *unbounded* build (`R.get_net("fp32", unbounded=True)`, fingerprint
  `514959f5…`, `pos_mod` 2^22, memory heads capped at 2^24). The fp32 run on itself needs this
  build: the outer run passes 2^24 positions, which is the limit of the bounded fp32 build.
* **fp32**: the bounded fp32 build (`6844352e…`), which is gated natively as well.

In every self-run the inner (simulated) network and the outer machine are the same build.

## 0. Status

| stage | fp64 on fp64 | fp32u on fp32u | mixpu on mixpu (llmvm-mixed, dtype plan, §6) |
|---|---|---|---|
| S1 soft float, native gates | **PASS** (§1.2) | **PASS** (§1.2) | **PASS** (§1.2; no new op needed) |
| S0 named forward (hardware floats) == shipped evaluator, tokens, full corpus | **PASS** 1096/1096, 2,819,436 tokens | **PASS** 1096/1096 (fp32u and fp32 base) | **PASS** 1096/1096, 2,819,436 tokens |
| S2 forward in c4 C, soft == named, every sublayer residual of every row, full corpus | **PASS** 1096/1096 (the exact S4 program, e48331ea9) | **PASS** 1096/1096 (the exact S4 program, v3 3959916f1); fp32 base v2 also 1096/1096 | **PASS** 1096/1096 |
| S3 c4 program on the reference VM, emulated stream == real stream | **PASS** imm2, pshli, addsi, cnt5 | **PASS** imm2, pshli, addsi, cnt5 | **PASS** imm2, addsi, cnt5 |
| S4 the network on itself (GPU, every outer token checked) | **PASS imm2** (3.16G outer tokens, inner 71/71) and **addsi** (8.89G, inner 246/246); **cnt5 PASS on the fp64 unbounded build** (22,642,301,046 outer tokens == reference, inner 771/771, 5,950 s; `results/s4_fp64u_cnt5.json`, recorded by the coordinator 2026-12-18); cnt5 on the bounded build REFUTED at the 2^34 memory-age horizon (§5.2) | **PASS imm2** on the fp32 unbounded build (3,626,336,771 outer tokens == reference, inner 71/71 == the real network's stream, 2,208 s; `results/s4_fp32u_imm2.json`, recorded by the coordinator 2026-12-17 from the detached run) and **addsi** (10,764,047,946 outer tokens == reference, inner 246/246, 4,042 s; `results/s4_fp32u_addsi.json`) and **cnt5** (27,718,828,061 outer tokens == reference, inner 771/771, 6,527 s; `results/s4_fp32u_cnt5.json`, recorded by the coordinator 2026-12-18), §5 | **PASS imm2** (3,755,528,456 outer tokens, inner 71/71), **addsi** (10,269,813,156, 246/246), **cnt5** (25,648,587,336, 771/771) on the unbounded build `13c24264` (§6.3) |

## 1. Soft-float library (shared; also used by the C4-C ONNX runtime work)

### 1.1 API

Files:
* `c4_min/selfsim_l5b/softfloat.c`: the library, in the c4 C subset.
* `exp64.c`: the named exp, written over the library.
* `softfloat.h`: prototypes, for native gcc users only.

The source uses only 32-bit `int` (two's complement, wrapping), pointers, `while` and `if`. It
has no globals, no `char`, and no `/` or `%`, because the frame ABI's DIV is unsigned. `>>` is
arithmetic. Masks are written as `(int)0x…` hex literals, which compile to one `IMM` (a negative
decimal literal compiles to `IMM −1; PSH; IMM x; MUL`).

c4 / `compiler32` has no prototypes and ignores `#` lines. A c4 program therefore
**concatenates** `softfloat.c` (then `exp64.c`) in front of its own source; every function is
defined before it is used. Natively, `#include "softfloat.c"` and compile with `-fwrapv`.

Values:
* binary64 = `int[2]` = {low word, high word}, the little-endian layout of a `double`.
* binary32 = one `int` holding the bit pattern.

Rounding is round-to-nearest-even only. Subnormals, signed zeros and infinities are exact
IEEE-754. Every NaN result is the default quiet NaN (`0x7FF80000:00000000`, `0x7FC00000`);
payloads are not propagated.

| function | meaning |
|---|---|
| `f64_add(r,a,b)`, `f64_sub(r,a,b)`, `f64_mul(r,a,b)`, `f64_div(r,a,b)` | `*r = a op b` (binary64); `r` may alias `a` or `b` |
| `f64_lt(a,b)`, `f64_eq(a,b)` | IEEE `<` and `==` (false on NaN; `-0 == +0`) |
| `f64_iszero(a)`, `f64_isnan(a)` | predicates |
| `f64_from_int(r,i)` | exact `(double) i` |
| `f64_to_int(a)` | `(int) a`, truncation; defined for \|a\| < 2^31 |
| `f64_to_f32(a)` → int | binary64 → binary32, RNE (including subnormal and overflow) |
| `f32_to_f64(r,a)` | exact |
| `f32_add/sub/mul/div(a,b)` → int | binary32 |
| `f32_lt(a,b)`, `f32_eq(a,b)`, `f32_isnan(a)` | |
| `f32_from_int(i)` → int | `(float) i`, RNE |
| `exp64(r,x,T)` | the named exp: fdlibm 5.3 `e_exp.c` (= Java `StrictMath.exp`). Each float op of the fdlibm source is one library call, in source order. `T` = 24 words of scratch; `r` must not alias `x` |
| `exp32(x,T)` → int | `(float) exp64((double) x)`; `T` = 20 words of scratch |
| `lsr`, `ult`, `clz32` | helpers: logical shift right, unsigned `<`, count leading zeros |

Algorithms:
* Berkeley SoftFloat 3 structure: `roundPackToF64/F32`, `normRoundPack…`, `addMags`, `subMags`.
* Multiplication by 14-bit limbs (binary64, 16 `MUL`s) and 12-bit limbs (binary32).
* Division by restoring long division: 54 / 25 quotient bits plus a sticky bit.

Fast paths (each produces the IEEE result; all are covered by the gates below):
* an operand of `add` / `sub` is ±0;
* an operand of `mul` is ±0 and the other is finite;
* a normal power-of-two factor in `mul`, or a power-of-two divisor in `div`, when the result
  exponent stays normal;
* `exp32` for x ≤ −104 (result +0) and x ≥ 89 (result +inf).

### 1.2 Native gates

Setup: gcc, with the x86-64 SSE2 hardware as the oracle, built `-O2 -fwrapv -ffp-contract=off`.
The gate is `sf_gate.c`; results are in `results/sf_gate_*.txt`. NaN results compare as "both
NaN". The table is for the first library version; after each fast-path change, `random` was
re-run with 2–4M pairs and 0 failures.

| gate | operands | failures |
|---|---|---|
| `random` binary64: add, sub, mul, div, lt, eq, f64→f32, to_int | 20,001,352 operand pairs in 9 operand classes: any pattern, specials, subnormals, close exponents, cancellation, sparse mantissas, near overflow, near underflow | **0** |
| `random` binary32: add, sub, mul, div, lt, eq | 20,000,000 pairs, both orders | **0** |
| `random` int → binary64 / binary32 | 10,000,000 | **0** |
| `f32unary` (exhaustive): f32→f64, int32→f32 | all 2^32 bit patterns | **0** |
| `f32grid` (exhaustive on a grid): binary32 add, sub, mul, div, lt, eq | all 4,294,967,296 ordered pairs of a 65,536-value grid (both signs × 256 exponents × 128 mantissa patterns) | **0** |

Mutation check: the gate discriminates. Removing any one of these gives 70 – 36,615 failures on
100,000 pairs:
* the ties-to-even step (binary64 or binary32);
* the multiply sticky bit;
* the division sticky bit.

**Named exp** (`exp_gate.c` + `ExpRef.java`). Against Java 17 `StrictMath.exp`, bit for bit,
with both the soft ops and the hardware ops:
* exp64: 0 differences on **10,000,000** arguments (mixed ranges, random patterns, near
  multiples of ln2/2; `results/exp64_random1e7.txt`).
* exp32: 0 differences on **all 2^32 binary32 inputs** (exhaustive, `results/exp32_exhaustive.txt`).
  On the same inputs, glibc `expf` differs from the named exp32 on 170,648.

Against glibc `exp`, the named exp differs on 645,987 of the 10^7 arguments (6.5%) (all at most 1 ulp). numpy's
float64 exp equals glibc's (`l5b_exp_check`), so the named exp is **not** numpy's exp
(§2.3).

## 2. S0 — the named reference forward

### 2.1 Definition

The named forward evaluates the network's **compiled arrays** (`core.Compiled`: the dense
matrices the shipped evaluator multiplies; only their non-zero entries are read) one row
(token) at a time. Its schedule is that of the shipped fast evaluator `core.Runner(mode="fast",
step_lane="ROLE_END_0")` without eviction. Every float operation is one IEEE operation of the
network's dtype, round-to-nearest-even, with no FMA:

* **Dot product** (`W·x + b`). Take the row's non-zero weights in increasing lane order:
  `acc = w_1·x_1`, then `acc = acc + w_i·x_i` (one multiply, then one add). Add `+ b` when b ≠ 0.
  An empty row gives +0, then + b. A product with x = ±0 is the IEEE signed zero (computed
  inline).
* **Embedding**: `x = E[tok]`, then `x[P] = x[P] + (dtype)(r mod pos_mod)`.
* **Attention sublayer**, per head in table order:
  * `k = Kx + kb` and `v = Vx` for every head. If `k[flag] ≠ 0`, the row is appended to the head's
    entry list.
  * If the head is step-scoped and the row is not a step row (`x[ROLE_END_0] = 0` at the
    sublayer input), the head is skipped. Otherwise `q = Qx + qb`.
  * Support: a flag head takes all its entries; a content (cam) head takes the entries whose
    key dims equal `q[cam_q] · qscale` (float `==`).
  * Window: when ρ > 0 and there is more than one entry, keep entries at positions
    ≥ latest − ⌊800/ρ⌋ − 1. When the head has a cap and `r − latest > dcap − ⌊800/ρ⌋ − 1`, keep
    all entries.
  * `ℓ_i = (k_i·q, sequential over all dims) − ρ·(dtype) min(r − r_i, dcap)`.
  * `m = ℓ_max` if `ℓ_max > 0`, else +0.
  * `e_i = exp(ℓ_i − m)`; `den = exp(−m) + (e_1 + e_2 + …)`; `w_i = e_i / den`;
    `out_j = Σ_i w_i v_ij` (sequential); `c_l = Σ_j O_lj out_j`.
  * The `c_l` of all heads are added to x after the last head (`x_l = x_l + c_l`). The heads of one
    layer write disjoint lanes; the generator asserts this.
* **FFN sublayer**: the units of the row's pack ("all" on step rows, "non-step" otherwise), each
  reading the sublayer input:
  * relu `max(pre, 0)`;
  * lin `pre`;
  * round `(pre + C) − C`;
  * swiglu `(g / (1 + exp(−g))) · pre`;
  * sink `exp(−m) / (exp(−m) + Σ_j exp(lg_j − m))`.

  Then `x_l = x_l + Σ_i Wout_li h_i`, over the pack's units in unit order.
* **Unembedding**: `logit_j = U_j·x + ub_j`. The emitted token is the first maximum.
* **exp**: the named exp of §1.1. For binary32 it is `(float) exp64((double) x)`.

The only values the named forward does not compute are those the shipped evaluator computes and
never reads:
* the queries of step-scoped heads on non-step rows (part of a concatenated numpy matvec);
* `pre` of the sink unit, which is overwritten.

### 2.2 Same tokens as the shipped evaluator (full corpus)

`native_gate.py` runs the named forward natively with hardware floats (`hwfloat.c`; the same
generated source as the c4 program, built with the hardware backend). Every emitted token is
compared with the reference stream (0.5B reference VM + frame codec). That stream is the one
the shipped evaluator is gated against: `mpframes-*-c1096` 1096/1096.

| build | programs | tokens | result |
|---|---|---|---|
| fp64 (program v1 = the S4 program) | 1096 / 1096 | 2,819,436 | **all equal** (`results/native_gate_fp64_1096_e48331ea9.json`) |
| fp32 (bounded, program v2) | 1096 / 1096 | 2,819,436 | **all equal** (`results/native_gate_fp32_1096.json`) |
| fp32u (program v3 = the S4 program) | 1096 / 1096 | 2,819,436 | **all equal** (`results/native_gate_fp32u_1096_3959916f1.json`) |

### 2.3 Where the values differ from numpy's, and why

`s0_residuals.py` compares the final residual of every row, named forward against
`core.Runner` (record=True), on 8 corpus88 programs (fp64).

Result: 4,078 rows, of which **3,980 are bit-identical in all 480 lanes**. On the other 98 rows
(the step rows), the only lanes that differ are:
* `LOGK_0..7`, `RECIP`, `QY`: the log-sink reciprocal of the DIV cell, which is evaluated on
  every step row. They differ in the last bits (relative difference ≤ 7.8·10⁻¹⁴).
* On 8 rows where a/b is an integer, `Q0`, `C1`, `C1P`, `Q1`, `UNDER` differ by the ±1 that
  the designed corrector removes. Example: QY = 1 − ε in one order, ≥ 1 in the other; floor
  gives Q0 = 0 / 1, then UNDER = 1 / 0 corrects it. The final quotient lanes and every other
  lane are equal.

Why: this cell takes exp of non-integer arguments (named fdlibm vs numpy = glibc) and sums
inexact products (sequential vs BLAS). Its correctness does not depend on either. The proof
`mpframes-fp64-recip-bound` (any summation order, any exp within its stated error) gives
`|a·RECIP − a/b| ≤ 0.055 < ½`, and the ±1 corrector does the rest. `DOOM_REAL_VERIFY.md`
§3.1 reports the same lanes differing between the GPU and CPU evaluators.

Every other cell is dyadic-exact, with proven bounds (`mpframes-*-stepcore-z3`, check_alu: every
partial sum below 2^53 / 2^24 times its granularity), so it is order-free.

### 2.4 fp32u values

`s0_residuals.py --kind fp32u` (8 corpus88 programs): 4,062 of 4,078 rows bit-identical in all
979 lanes. On 16 prompt rows (2 per program) the lanes `I0` / `IOP_38` differ by 1 ulp in a
residue of ~10⁻²⁸. The program-entry gather head (ρ = 32) gives a second entry the weight
exp(−64) ≈ 1.6·10⁻²⁸ (it does not underflow in binary32), and that weight's last bit is the
exp's (named vs numpy float32 exp). All other lanes and every token are equal.

**exp32 exhaustively**: `exp_gate f32all` checks all 2^32 binary32 inputs (soft and hardware ops
against `(float) StrictMath.exp((double) x)`); `results/exp32_exhaustive.txt`.

## 3. S2 — the forward in c4 C

### 3.1 The program

`gen.py` writes one C source per (build, target) in the c4 C subset:
1. `softfloat.c` + `exp64.c`.
2. Value glue: for binary64, the `f64_*` functions directly; for binary32, pointer wrappers
   around `f32_*`.
3. The interpreter `forward_template.c`: `dot`, `head`, `unit`, `forward`.
4. `net_init()`: the weight tables written by `w16(…)` calls (16 table words per call). These
   are the network's stored values as bit patterns, plus the layout words.
5. `main()`: stores the target's prompt tokens, feeds them through `forward`, decodes greedily
   until HALT, and stores every emitted token id at `OUT + 4·i` (exit code = count).

Memory map (byte addresses): scratch 0x20000; cells 0x21000; temporaries 0x22000–0x2E000;
residual 0x30000; unit outputs 0x38000; tables + weight pool 0x100000; per-head KV entries
0x1000000; prompt 0xE00000; OUT 0xF00000.

Table layout: a dot record is `[n, (pool byte offset << 14 | lane byte offset)·n, bias + 1]`. Head
and unit records carry their own lengths; FFN sublayers keep separate unit lists and output
lists for the two packs.

| | fp64 | fp32u |
|---|---|---|
| table words (layout + pool) | 10,767 (v1) | 21,227 (v3) |
| distinct weight values (pool) | 802 | 706 |
| program instructions (imm2) | 40,891 (v1) | 61,666 (v3; the fetch limit is 65,536) |
| outer prompt tokens | 327,165 | 493,353 |

Program versions (each S4 run names the commit its program comes from):
* **v1** = e48331ea9.
* **v2** = 170e24df3: byte-offset tables, per-pack lists, binary32 fast paths, exp32 range
  shortcuts.
* **v3** = 3959916f1: one-word unit lists and `w16`, so that fp32u fits under the 16-bit fetch.

### 3.2 Native gate: soft == named, every value

The same generated text is compiled twice with gcc: with the soft library (the c4 program's
arithmetic) and with the hardware backend (the named forward of §2). The harness hashes the full
residual (all D lanes, all words) after **every sublayer of every row** (fnv64). It compares
the hashes and the emitted tokens.

| build / program | programs | result |
|---|---|---|
| fp64 v1 (the S4 program) | 1096 / 1096 | **every sublayer residual hash equal, every token equal** |
| fp32 v2 | 1096 / 1096 | **equal** |
| fp32u v3 (the S4 program) | 1096 / 1096 | **equal** |


## 4. S3 — the c4 program on the reference VM

Compiled with the project compiler (`compiler32`, frame ABI via `selfemu.compile_frame_abi`).
Run on `refvm.c`, a streaming C port of `validate_autonomous_corpus88.reference` +
`frame_tokens`. Its token stream equals the Python reference's on the first 300,000 steps of
each program (hash compare, in every result file).

The emulated network's emitted tokens are read from the VM's memory at OUT and compared with
the real network's stream for the target (= the reference VM's stream for the target).

| build | target | target steps | inner forwards | outer steps | outer steps per inner token | emulated == real |
|---|---|---|---|---|---|---|
| fp64 v1 | imm2 (`IMM 7; HALT`) | 2 | 123 | 90,377,497 | 734,776 | **yes** |
| fp64 v1 | pshli | 5 | 252 | 190,927,101 | 757,647 | **yes** |
| fp64 v1 | addsi | 7 | 338 | 253,997,065 | 751,471 | **yes** |
| fp64 v1 | cnt5 | 22 | 855 | 649,133,124 | 759,220 | **yes** |
| fp32u v3 | imm2 | 2 | 123 | 103,609,622 | 842,355 | **yes** |
| fp32u v3 | pshli | 5 | 252 | 235,411,920 | 934,174 | **yes** |
| fp32u v3 | addsi | 7 | 338 | 307,544,227 | 909,894 | **yes** |
| fp32u v3 | cnt5 | 22 | 855 | 791,966,516 | 926,276 | **yes** |

The targets are the L5a targets of SELFHOST_05B_LEVELS (`run_ownstep.TARGETS`) plus `imm2`.
"Inner forwards" = inner prompt tokens + emitted tokens − 1.

Where the outer steps go (fp64 v1, imm2; `refvm prof`):
* the interpreter (`dot`, `forward`, `head`, `unit`): 56%;
* soft multiply: 10%;
* soft add / sub: 15%;
* the rest is compares, divide and exp.

About 360 multiplies, 735 additions and 264 argmax compares per inner token remain after the
inline zero products. The fp32 program before the v2 changes needed 1.63M steps per inner token.

## 5. S4 — the network on itself

`s4_gpu.py`: the OUTER machine is the frame network itself, evaluated by
`gpu_frames2.GpuFrameRunner2` on cuda:1 in teacher-forced causal chunks of 1,050,000 rows.
* The draft is `refvm` (tokens mode, piped).
* Every outer row's argmax must equal the next draft token, and the token after each chunk is
  the network's own.
* Cache policy:
  * bounded fp64: the window prune of `frames_selfhost_gpu.py` (feat/frames-selfhost-gpu),
    copied, not imported;
  * fp32u: (D)+(Z) eviction and the capped-head rule, as that driver does.
* The emulated network's tokens are read from the **outer network's own verified MST frames**
  at OUT and compared with the real network's stream.
* Checkpoint/resume every 30 min (caches + position; refvm restarts at the step).

### 5.1 Results

| run | program | outer tokens (all == reference) | outer steps | inner tokens == real stream | wall | outer tok/s | outer tokens / inner token | s / inner token |
|---|---|---|---|---|---|---|---|---|
| fp64 on fp64, imm2 | v1 e48331ea9 | 3,163,212,396 | 90,377,497 | **71 / 71** | 2,120 s | 1.49M | 25.7M | 17.2 |
| fp64 on fp64, addsi | v1 e48331ea9 | 8,889,897,276 | 253,997,065 | **246 / 246** | 4,216 s | 2.11M | 26.3M | 12.5 |
| fp32u on fp32u, imm2 | v3 3959916f1 | 3,626,336,771 | 103,609,622 | **71 / 71** | 2,208 s | 1.64M | 29.5M | 18.0 |
| fp32u on fp32u, addsi | v3 3959916f1 | 10,764,047,946 | 307,544,227 | **246 / 246** | 4,042 s | 2.66M | 31.8M | 12.0 |
| fp64 on fp64 (**bounded** build), cnt5 | v1 e48331ea9 | **REFUTED**: 17,180,474,436 equal, then token 17,180,474,436 (step 490,870,698, offset 6) got 0, expected 104 | — | 562 / 771 before the stop | 4,481 s | 3.83M | — | — |
| fp64u on fp64u (unbounded build `a0edd29c`), cnt5 | 0b22cf01f | 22,642,301,046 | 646,922,887 | **771 / 771** | 5,950 s | 3.81M | 26.5M | 6.96 |
| fp32u on fp32u, cnt5 | v3 3959916f1 | 27,718,828,061 | 791,966,516 | **771 / 771** | 6,527 s | 4.25M | 32.4M | 7.63 |

`results/s4_*.json`; stream sha256 chain in each file. The two cnt5 rows were filled on 2026-12-18 from
`results/s4_fp64u_cnt5.json` and `results/s4_fp32u_cnt5.json` (`pass: true`, `halted: true`, `first_bad: null`;
peak GPU memory 5.56 / 5.92 GiB, live cache 57,730 / 85,283 rows). GPU: one RTX A5000 (cuda:1), shared with
another process during the runs. Peak GPU memory 5.6 GiB; ~56K live cache rows after the window
prune.


### 5.2 The fp64 cnt5 failure: the bounded fp64 build's memory-read horizon (2^34 rows)

*[draft — AI-written, pending review]* The REFUTED record is kept: `results/s4_fp64_cnt5.json`,
log `~/c4_runs/l5b/s4_fp64_cnt5.log`.

**What failed.** The failing outer step 490,870,698 is an `LI` of address 0x21000. That is the
program's cell `G[0]` (the step-lane index), written **once**, at outer step 26 in `net_init`, and
then only read. This was found with the reference VM, `refvm` with a last-write probe.
* The previous read of that word was at step 490,472,216. That is 17,166,526,650 rows after the
  write, which is below 2^34, and it was exact.
* The failing read is 35 × (490,870,698 − 26) = 17,180,473,520 rows after the write. That is
  2^34 + 604,336, the first read of that word past 2^34.

The network returned 0 for the word, giving AX byte 1 = 0 instead of 104.

**Mechanism (the network, not the evaluator).**
* A memory head's hit logit is T/2 − ρ·d, with T = 2^40 and ρ = 32. The miss is the softmax1
  sink, logit 0.
* The hit is exact (weight exactly 1) while T/2 − ρd ≥ U = 747.7, i.e.
  **d ≤ 2^34 − 24 = 17,179,869,160 rows**. This is the "memory latest-wins horizon" that
  `check_heads.py` (`mpframes-fp64-heads`) states, and MINPARAM_35BYTE_FRAMES §1's
  "1.7·10^10 rows".
* At d = 2^34 the hit weight is ½. Beyond 2^34 + 23 the read is exactly 0 (a miss).
* So a word that is not rewritten for more than 2^34 − 24 rows is lost. The L5b program keeps
  its weight tables and cells as such words.

**CPU reproduction** (`horizon_check.py`, `results/horizon_fp64_bounded.json`). This uses the
shipped CPU evaluator, `core.Runner` fast. On the addsi target, the stored word's cache row was
aged by D after the SI frame; the LI then reads at distance D + 35.
* D + 35 ≤ 2^34 − 25: exact.
* D + 35 = 2^34: **got 21 = 42/2**. This is exactly the predicted weight ½.
* D + 35 ≥ 2^34 + 35: got 0. This is the same signature as the GPU run: offset 6, got 0.

So the GPU evaluator's index arithmetic is not the cause. Distances are exact int64 before the
float64 conversion, and the CPU evaluator fails at the same distance.

On the fp64 **unbounded** build (memory heads capped at d ≤ 2^33, so ρ·dcap = 2^38 < T/2), the
same check is exact at every age up to 2^35 (`results/horizon_fp64_unbounded.json`).

**Consequence.** On the bounded fp64 frame build, any program that reads a word last written
more than 17,179,869,160 rows earlier gets a wrong value. For this program that is any run past
~1.7·10^10 outer tokens, which includes cnt5 (22.7G tokens). imm2 (3.2G) and addsi (8.9G) are
inside the horizon, so their PASS stands.

The cnt5 rerun uses the fp64 unbounded build (fingerprint `a0edd29c`). Its program,
0b22cf01f, is the v3 interpreter; the memory caps of 2^33 cannot bind inside the program's int
arithmetic and are stored as "no cap". Its S3 passes: imm2 and cnt5 on the reference VM, emulated
stream == real, 733,066 / 756,636 outer steps per inner token. Native S0/S2 gate: **1096/1096** tokens and every sublayer residual hash equal (`results/native_gate_fp64u_1096_0b22cf01f.json`).

## 6. llmvm-mixed on itself, under its dtype plan (kind `mixpu`, 2026-12-18)

*[draft — AI-written, pending review]* Branch `wave8/mixed-frames-closeout`.

**The build.** llmvm-mixed's unbounded frame build is `13c24264`: D = 840 lanes, 946 FFN cells, of which
636 are fp32-designated and 310 fp64. It is compiled under the dtype plan,
`mixed.compile_plan` = `core.Compiled(plan=cell_plan)` (`LLMVM_MIXED.md` §5.5). The inner (emulated) network
and the outer machine are both this build under this plan. `gen.get_net("mixpu")` provides it, and
`s4_gpu.py --kind mixpu` uses it for the outer runner.

**Soft-float coverage.** Nothing was missing. The plan needs these operations, and the library of §1 already had
them, gated:
* binary64 → binary32 RNE (`f64_to_f32`), for the fp32 pack's input cast;
* binary32 → binary64 (`f32_to_f64`), for adding d32 to the residual;
* binary32 add / mul / div / lt / eq;
* the named `exp32`, for the fp32 swiglu gates.

The fp32 pack holds no sink cell; the generator asserts this.

### 6.1 Named forward under the plan (definition)

Each FFN sublayer is split into an fp64 pack and an fp32 pack, as in `core.Runner`. On a row, using the
row's pack (all / non-step):
1. **Cast.** X32[l] = (float) X[l] for every input lane of the fp32 pack's units (Win and gate rows).
2. **fp64 units.** They read X, in binary64.
3. **fp32 units.** They read X32. Every dot product, relu, lin, round with C = 1.5·2^23, and swiglu with
   `exp32` runs in binary32, with weights stored as binary32 (the compiled `p32` arrays).
4. **Add d64.** x_l = x_l + Σ Wout64·h (binary64) on every out64 lane.
5. **Add d32.** x_l = x_l + (double)(Σ Wout32·h summed in binary32) on every out32 lane.

The order of steps 4 and 5 is `core.Runner`'s: x ← (x + d64) + d32. Attention, embedding and unembedding are
as in §2.1, in binary64.

**Generated program.** `gen.py` adds three things:
* a `[3, …]` FFN record with separate unit and output lists per pack, plus the cast list;
* a binary32 pool;
* `dot32` / `unit32` (the template's `dot` / `unit` instantiated at one word per value over X32 and the binary32
  pool) and `ffnmix`.

For every other kind the generated source is byte-identical to before (checked: fp32u and fp64u imm2 source
sha256 == the recorded S3 programs').

| | mixpu |
|---|---|
| table words (layout + both pools) | 20,427 (721 binary64 + 55 binary32 pool values) |
| program instructions | imm2 62,822 / addsi 63,262 / cnt5 63,174 (fetch limit 65,536) |
| outer prompt tokens | 502,613 (imm2) |

### 6.2 Gates

| stage | result |
|---|---|
| S0 named forward (hw floats) == reference tokens, corpus 1,096 | **PASS 1096/1096**, 2,819,436 tokens (`results/native_gate_mixpu_1096.json`) |
| S2 soft == named, every sublayer residual hash of every row + every token, corpus 1,096 | **PASS 1096/1096** (same file, 345 s) |
| named forward vs the shipped plan evaluator (`core.Runner` under the plan), 8 corpus88 programs, final residual of every row | 3,980 / 4,078 rows bit-identical in all 840 lanes. The other 98 (step rows) differ only in the fp64 log-sink reciprocal lanes `LOGK_*`, `RECIP`, `QY` (relative ≤ 9.2·10⁻¹⁴), and on 8 rows in Q0/C1/C1P/Q1/UNDER by the ±1 the corrector absorbs. These are the same lanes as fp64 (§2.3). **No fp32-cell lane differs.** Tokens equal (`results/s0_residuals_mixpu.json`) |
| the binary32 path is real: plan mutant (`mixed_mutant_check.py`, the MUL wrap cells `wrap32_id/_q` moved into the fp32 pack, weights unchanged) | correct plan 8/8 MUL/SHL wide-operand programs == reference; **mutant 4/8: every MUL program emits a wrong token (first at token 111)**; SHL is unaffected (it does not route through the wrap cells) (`results/mixed_mutant_check.json`) |
| S3 the c4 program on the reference VM, emulated stream == real stream | **PASS imm2** (107,300,813 outer steps, 872,364 per inner token), **addsi** (293,423,233), **cnt5** (732,816,781; 857,096 per inner token); refvm == Python reference on the first 300,000 steps of each (`results/s3_mixpu_{imm2,addsi,cnt5}.json`) |

### 6.3 S4: the mixed network on itself (GPU, every outer token checked)

`s4_gpu.py --kind mixpu`, cuda:1. The outer machine is `13c24264` under the plan, evaluated by `GpuFrameRunner2`
with the fp32 cells in float32 and (D)+(Z) eviction plus the capped-head rule, as for fp32u. (The result
files' `evaluator` string says "+ window prune"; that is a static label, and `pruned` = 0.) The draft is
`refvm`. Every outer row's argmax was checked. The emulated network's tokens were read from the outer
network's own verified MST frames.

| run | program (source sha256) | outer tokens (all == reference) | outer steps | inner tokens == real stream | wall | outer tok/s | outer tokens / inner token | s / inner token |
|---|---|---|---|---|---|---|---|---|
| mixpu on mixpu, imm2 | `be37b324…` | 3,755,528,456 | 107,300,813 | **71 / 71** | 796 s | 4.72M | 30.5M | 6.47 |
| mixpu on mixpu, addsi | `5267e3b8…` | 10,269,813,156 | 293,423,233 | **246 / 246** | 2,160 s | 4.75M | 30.4M | 6.39 |
| mixpu on mixpu, cnt5 | `bed2cbb0…` | 25,648,587,336 | 732,816,781 | **771 / 771** | 5,291 s | 4.85M | 30.0M | 6.19 |

All three are PROVEN (`pass: true`, `halted: true`, `first_bad: null`). Results:
`results/s4_mixpu_{imm2,addsi,cnt5}.json`. Peak GPU memory was 8.4 GiB, and the live cache held ≤ 85,364 rows.
cuda:0 was busy with another job; cuda:1 was this agent's only GPU process.

Per inner token the mixed program takes ~15% more outer steps than fp64u (857K–872K vs 733K–757K). The
extra steps come from the binary32 cast of the fp32 pack's input lanes and from the second set of unit and
output lists. The wall per inner token is the lowest of the three builds (6.2–6.5 s against 7.0–18 s). That
reflects a less contended GPU during these runs, not the build.

## 7. L5b with a runtime package as the outer machine (wave 8, 2026-12-18)

*[draft — AI-written, pending review]* Branch `wave8-runtime-mixed-selfhost-l5b-doom`, driver
`analysis/runtime_w8/l5b_runtime.py`, results `analysis/runtime_w8/results/l5b_*.json`. No weight, program or
package file was changed.

**What runs.** The outer machine is a runtime package: llmvm-fp64 (`hf_release/c4-vm-minflop`) or llmvm-fp32
(`hf_release/c4-vm-minflop-fp32`). Both are state-vector `step()` machines. The program is the S3/S4 c4 program
of this document, unchanged: same generator, same compile (compiler32 + `tag_syscalls`, no data segment,
start at PC 0). The instruction counts and source sha256 equal the S3/S4 records: imm2 42,766 instructions,
source `03efb900…` (fp64u); cnt5 43,118, `8458933f…`; fp32u imm2 61,666, `063e6c23…`. The inner network is the
**same model's frame form**:
* fp64 R runs the soft-binary64 forward over llmvm-fp64's frame weights (unbounded build `a0edd29c`);
* fp32 R runs the soft-binary32 forward over llmvm-fp32's frame weights (`514959f5`).

So this is the model evaluating its own stored weights. But the outer form (R, state vector) is not the
inner form (F, frames). **A literal forward of the R form's own step is not built.** The R step is designed
cells with arithmetic shortcuts, not a weight table.

**Verification.** Every outer step, from the boot state, is checked by the package's own sound
speculate-and-verify lanes: `doom_verify.LaneVerifier` / `LaneVerifierFp32`, the verifier of the package Doom
runs. The lanes call the package's step code. The checks are C0–C6, with full-memory seams. The draft is
the plain-bytes reference `bytecam.FlatM3`; it is untrusted. At the verified HALT, the emulated network's
tokens are read from the **verified** memory at OUT. Verified memory is the boot memory (+) every accepted
segment delta, and C3 checks each delta against the lane's own stores. These tokens are compared with the
real network's stream.

| outer | inner | target | outer steps (all accepted, HALT verified) | inner tokens == real stream | wall | accepted steps/s | queue |
|---|---|---|---|---|---|---|---|
| fp64 R | fp64u | imm2 | 90,167,075 (== S3 refvm count) | **71/71** | 453 s | 199,059 | `w8rt-l5b-fp64R-imm2` PASS |
| fp64 R | fp64u | addsi | 253,230,602 | **246/246** | 1,286 s | 196,990 | `w8rt-l5b-fp64R-addsi` PASS |
| fp64 R | fp64u | cnt5 | 646,922,887 (== S4 count) | **771/771** | 3,204 s | 201,934 | `w8rt-l5b-fp64R-cnt5` PASS |
| fp32 R | fp32u | imm2 | 103,609,622 (== S3 count) | **71/71** | 4,053 s | 25,562 | `w8rt-l5b-fp32R-imm2` PASS |
| fp32 R | fp32u | addsi | 307,544,227 (== S3 count) | **246/246** | 11,761 s | 26,150 | `w8rt-l5b-fp32R-addsi` PASS |
| mixed R | mixpu (§6: llmvm-mixed's frame weights under its dtype plan) | imm2 | 107,300,813 (== S3 count) | **71/71** | 2,499 s | 42,942 | `w8rt-l5b-mixedR-imm2` PASS |
| mixed R | mixpu | addsi | 293,423,233 (== S3 count) | **246/246** | 6,618 s | 44,335 | `w8rt-l5b-mixedR-addsi` PASS |
| mixed R | mixpu | cnt5 | 732,816,781 (== S3 count) | **771/771** | 16,637 s | 44,047 | `w8rt-l5b-mixedR-cnt5` PASS |
| fp32 R | fp32u | cnt5 | 791,966,516 (== S3 count) | **771/771** | 31,447 s | 25,184 | `w8rt-l5b-fp32R-cnt5` PASS (wave 8b, 2026-12-19/20, resumable run, no resume needed) |

Wave 8b added opt-in checkpoint/resume (`analysis/runtime_w8/ckpt.py`). A checkpoint is written only at a
quiescent point, when every drafted round has been verified and accepted. It holds the verified registers, seam
state, memory pages and stdout; the draft state is kept too, but it stays untrusted. On resume the lanes start
from that state, as they do from boot, and the checkpoint's sha256 is re-checked at load. Resume gate: fp64 R
imm2 was killed at 19,200,000 verified steps and resumed from its checkpoint to a verified HALT, 90,167,075
steps, inner 71/71 (`results/l5b_fp64_fp64u_imm2_resume_test.json`).

3 verifier workers + the draft process, CPU, shared box. Peak RSS ≈ 0.6 GB per worker. mixed R runs the §6 program
(kind `mixpu`), so it too evaluates its own model's frame-form weights.
