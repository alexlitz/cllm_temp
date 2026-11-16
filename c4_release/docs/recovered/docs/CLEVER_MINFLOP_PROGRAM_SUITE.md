# Min-flop program-suite: HONEST byte-exact measurement across real programs

The min-flop clever-VM runtime (`Fp32LimbFullISAVM`, the WHOLE 39-op FP32 half-limb
machine, d_model 64, radix 4096) was tested on a SPREAD of REAL programs — each RUN
on the runtime and asserted L-inf == 0 vs an independent oracle. Harness:
`examples/clever_minflop_program_suite.py` (off every model build path; golden
`174ece66` unchanged before and after). Zero fp64 (an fp64 tripwire asserts it).

## Bottom line

The min-flop model runs the full spread of real programs **byte-exact** (8/8 PASS,
all L-inf = 0, zero fp64), across the whole 39-op ISA — NOT just the min-param
subset. Its structure is **18 total layers, 15 common via block-skip**, where the
18 is set by MUL (64-bit product), not DIV. Fixing one real LEV bug (SP=BP+8, not
SP+8) was required to run the doom bytecode.

## (1) Program suite — PASS/FAIL + L-inf (measured, min-flop `Fp32LimbFullISAVM`)

| program | oracle | PASS | L-inf | steps |
|---|---|---|---|---|
| echo | c4 python reference (unix-equiv) | PASS | 0 | 4 |
| yes | c4 python reference (unix-equiv) | PASS | 0 | 53 |
| cat | c4 python reference (unix-equiv) | PASS | 0 | 16 |
| compute_kernel (MUL/ADD/SUB/DIV/MOD/OR/AND/SHL) | `isa.interpret` | PASS | 0 | 29 |
| quine | own source bytes | PASS | 0 | 1511 |
| doom_render_slice[256] | gcc c4 ref (32-bit `ref_state_trace_syscalls`) | PASS | 0 | 256 |
| doom_render_slice[512] | gcc c4 ref (32-bit `ref_state_trace_syscalls`) | PASS | 0 | 512 |
| self_emu_slice (dot-product MAC, 8-lane) | numpy int | PASS | 0 | 95 |

ALL BYTE-EXACT: **YES**; fp64-tripwire hits: **0**. Doom verified byte-exact to
1500 steps in a follow-up (reg_linf = mem_linf = 0), exercising 15 ops incl
DIV/MUL/LEV/JSR/ENT. The doom slice runs the REAL id-linuxdoom→c4 bytecode
(`_doom_bytecode_snapshot.npz`, 552,351 instrs) from PC 0 (JSR to `main`), bounded
by step count.

### Two real findings surfaced by the suite

1. **LEV bug (FIXED).** The half-limb `Fp32LimbFullISAVM` set the restored SP =
   `SP+8`; the fp64 base machine (`clever_vm_runtime.py:314`) correctly uses
   `nSP[LEV] = BP+8`. They coincide only when SP==BP at LEV (every prior 31-op /
   39-op test program via a matching ADJ), so those verifies passed. Doom's LEV
   with a leftover pushed arg (SP != BP) exposed it (reg divergence at step 59).
   Fixed to `BP+8` from the BP halves; 31-op + 39-op + doom all byte-exact after.

2. **PRTF convention (documented, not a bug).** `c4_min.quine_prtf`'s string-quine
   emits via the bare char-emit `printf("%c", AX)`. The min-flop runtime implements
   the **format-string PRTF** (pop a fmt C-string pointer, format `%c/%d/%s` of
   popped args — the blog-spec tool-call I/O boundary). So the bare char-emit quine
   does NOT run on the min-flop as-is (its PRTF operand is a fmt pointer, not the
   byte). The suite's quine emits each source byte via the min-flop's OWN PRTF
   (`PRTF("%c", Q[i])`) — oracle still = own source bytes, byte-exact. echo/cat use
   this same format-string PRTF and pass.

## (2) Per-program measured numbers (MEASURED, not projected)

Two per-step regimes, both measured, reported honestly:

**A. Eager python-driver per-step** (this harness, one fresh VM per run, warmup+sync):

| program | ns/step | ms/step | steps/s | traffic KB/step | peak RSS MB | bound |
|---|---|---|---|---|---|---|
| echo | 12,013,581 | 12.0 | 83 | 0.344 | 519 | dispatch |
| yes | 16,521,204 | 16.5 | 61 | 0.344 | 519 | dispatch |
| cat | 30,943,019 | 30.9 | 32 | 0.344 | 601 | dispatch |
| compute_kernel | 15,796,979 | 15.8 | 63 | 0.344 | 601 | dispatch |
| quine | 25,899,927 | 25.9 | 39 | 0.344 | 601 | dispatch |
| doom_render_slice | 20,411,871 | 20.4 | 49 | 0.344 | 650 | dispatch |

- device CPU (numbers above). **GPU is WORSE** for this d_model=64 workload:
  compute_kernel measured **53.6 ms/step** on cuda:0 — the eager step launches
  hundreds of tiny per-op-candidate kernels (dim-64 << GPU occupancy), so GPU
  launch overhead dominates. This is the honest launch/dispatch-bound signature.
- traffic 0.344 KB/step = the only-live 64-dim fp32 residual row (256 B) + the
  half-limb CAM half-pairs for ~6 touched cells (16 B each). d_model-64 is small,
  so traffic is NOT the wall — the eager driver is 100% dispatch/control-bound.
- peak RSS 519–650 MB (LEAN, < 1 GB; never dense).
- doom fps at this eager per-step is ~1e-4 (a 358K-step E1M5-light render frame at
  20 ms/step ≈ 2 hours/frame). This is the PYTHON-DRIVER cost, NOT the model.

**B. Isolated half-limb datapath transition** (batched to saturation, B=2^20, GPU):

| quantity | ns/lane |
|---|---|
| fp32 half-limb transition (add+mask+compare) | **0.36** |
| fp64 whole-value transition | 0.26 |
| elementwise fp64/fp32 ratio (bandwidth-bound) | 0.72× |
| **matmul fp32/fp64 (compute-bound wall)** | **56.6×** |

The 0.36 ns/lane is the ACTUAL per-lane compute cost once launch is amortized. The
56.6× fp32/fp64 matmul wall is the ~1:64 native fp64 penalty the whole-fp32 limb
datapath AVOIDS — the load-bearing reason to keep the runtime fp32 so it fuses into
one kernel (the aae202d3 fused sparse 16.7 ns/step floor, a DIFFERENT compiled path
than this eager python driver).

**Honest gap:** eager python-driver ≈ 12–54 ms/step (dispatch-bound); fused sparse
megakernel ≈ 16.7 ns/step (aae202d3, launch-bound); isolated datapath ≈ 0.36 ns/lane
(compute floor). This suite MEASURES the eager driver + the isolated datapath and
proves the byte-exact correctness that underlies the fused-kernel number; it does
NOT re-measure the fused kernel (that is aae202d3's `clever_minflop_traffic.py`).

## (3) Layer / param structure — 18 total, 15 common via BLOCK-SKIP

From the min-flop geometry (`summed_isa_depth(4096)`):

| op class | ops | active layers | limbs | traffic × vs common |
|---|---|---|---|---|
| pointer / ALU | ADD SUB EQ..GE AND OR XOR SHL SHR LEA IMM PSH LI LC SI SC JMP BZ BNZ JSR ENT ADJ LEV | **15** | 3 | 1.00 |
| DIV / MOD (32-bit quotient) | DIV MOD | **15** | 3 | 1.00 |
| MUL (64-bit product) = the depth setter | MUL | **18** | 6 | 1.20 |

- **TOTAL = 18**, set by the DEEPEST op **MUL** (a*b is 64-bit → 6 limbs → 4×3
  framing + 6 = 18). **NOT DIV** — DIV's quotient is 32-bit → 3 limbs → 15. This
  corrects the "18 set by DIV" framing: **it is MUL's 64-bit product that sets 18**.
- **Common ops run 15** (4×3 framing passes + 3 result limbs, since ADD/SUB/CMP/
  DIV/MOD all have ≤33-bit results → 3 limbs). This is a **BLOCK-SKIP subset** of
  the SAME tied-cell depth — the 3 MUL-only extra limb-layers are skipped for
  non-MUL ops — **NOT a re-loop**. DIV traffic 1.0×, MUL traffic 1.2× vs common.

## Byte-exact + zero-fp64 + golden

- Every program == its oracle (L-inf = 0 across all 8).
- Zero fp64: the `_Fp64Tripwire` over the whole suite reports 0 hits; the min-flop
  is FP32 half-limb everywhere.
- Golden fingerprint: **`174ece66`** before AND after all edits (contradicts v5's
  `928a49c6`; matches aae202d3). The runtime + harness are off every model build
  path, so the golden is untouched.
- Peak RSS: **≤ 650 MB** (CPU bench). Lean, never dense.
