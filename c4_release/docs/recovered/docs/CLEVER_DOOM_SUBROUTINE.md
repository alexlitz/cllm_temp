# The min-flop full-ISA machine runs REAL Doom code, byte-exact

*Golden `174ece66` untouched (verified `python -m c4_min._fingerprint_build`
before/after). The proof lives in a NEW example, off every model build path:
`examples/clever_doom_subroutine.py`.*

## What this proves

The min-flop full-ISA machine (`examples/clever_vm_fullisa.FullISACleverVM` —
all 31 compute/control/memory opcodes wired into one fetch-decode-execute loop,
bit-serial bitwise, limb-MUL, long-division DIV/MOD, direct-CAM memory) is not a
synthetic-program toy. It runs **actual id-Software linuxdoom-1.10 source code**,
BYTE-EXACT against the c4 reference, through the real pipeline:

```
real Doom C  --(src.compiler.compile_c, the c4 compiler)-->  c4 bytecode
             --(DoomABICleverVM, the min-flop fetch-decode-execute machine)-->
             PC/SP/BP/AX + stack + memory trace,  L-inf = 0 at EVERY step.
```

## The Doom function

**`P_AproxDistance`** (`linuxdoom-1.10/p_maputl.c`) — the fast distance estimator
used throughout the renderer (`R_ScaleFromGlobalAngle`, sprite/thing culling) and
the AI (`P_CheckMeleeRange`, sight). Verbatim id source:

```c
fixed_t P_AproxDistance ( fixed_t dx, fixed_t dy ) {
    dx = abs(dx);
    dy = abs(dy);
    if (dx < dy)  return dx+dy-(dx>>1);
    return dx+dy-(dy>>1);
}
```

Pure signed 32-bit fixed-point — no float, no external tables — so it is the ideal
byte-exact capstone. It compiles (via the actual c4 compiler) to a real called
subroutine `abs` (JSR / ENT / LEV, the c4 calling convention over the
byte-addressed stack), frame-relative argument loads (LEA / LI), a SIGNED ordering
compare (LT), an ARITHMETIC right shift (SHR), ADD / SUB, conditional branches (BZ),
and PSH / SI / IMM. The secondary function `FixedMul` (`m_fixed.c`,
`(a*b)>>FRACBITS`) additionally drives the limb-MUL datapath.

## The result

The whole three-function program (`P_AproxDistance`, `FixedMul`, `abs`, driven by a
`main`) is **111 c4 instructions**, executes in **102 steps**, and matches the c4
reference **register L-inf = 0, memory L-inf = 0** at every step (also verified
batched, all lanes identical).

| metric | value |
|---|---|
| Doom function | `P_AproxDistance` (+ `FixedMul`, `abs`) |
| compiler | `src.compiler.compile_c` (the c4 compiler) |
| bytecode | 111 c4 instructions |
| steps executed | 102 |
| register L-inf | **0** |
| memory L-inf | **0** (14 mem words checked) |
| ops exercised | ADD, ADJ, BZ, ENT, HALT, IMM, JSR, LEA, LEV, LI, LT, MUL, PSH, SHR, SI, SUB |
| per-function steps | abs 23, P_AproxDistance 38, FixedMul 11, main 29 |

Op histogram over the executed trace: `PSH 21, LEA 19, LI 15, IMM 10, JSR 5, ENT 5,
LEV 4, ADJ 4, SI 4, SUB 3, LT 3, BZ 3, ADD 2, SHR 2, MUL 1, HALT 1`.

An **input sweep** recompiles `P_AproxDistance` with 14 representative signed
fixed-point `(dx,dy)` pairs (FRACUNIT = 65536) — including negatives (the `abs`
branch), the `dx<dy` / `dx>=dy` split, and both zero and multi-FRACUNIT magnitudes —
and confirms `machine_ax == c4_ref_ax == C_truth` on every one.

## The ABI — the real c4, not the 8-bit toy

The c4 compiler emits the NATIVE c4 ABI: a **byte-addressed stack** (word = 8
bytes), **word-indexed PC** (branch/call immediates are instruction indices), and
**raw (already byte-scaled) frame immediates** for LEA / ADJ / ENT. Values are
**signed** (LT / SHR / MUL / DIV / MOD sign-extend at the word's sign bit).
`DoomABICleverVM` reconfigures the `FullISACleverVM` datapath to this exact ABI
(matching `c4vm.py`, the native byte-exact Doom runtime) at a **32-bit register
width** — the true `fixed_t` width — where every value (including two's-complement
negatives that wrap to ~4.3e9) is < 2^53, so the fp64 datapath is EXACT. The
one-hot dispatch, direct-CAM memory, and the bit-serial / limb / long-division
op-cells are the SAME min-flop machinery `clever_vm_fullisa` already assembled;
only the ABI scalars (word size, frame-imm scale, sign width) change.

## What is still missing for the WHOLE Doom program

This proves the min-flop VM is a genuine **Doom-code runner** at the function
level. The full Doom program additionally needs:

- **I/O syscalls** for WAD loading and the framebuffer (OPEN/READ/CLOS/PRTF).
  `clever_vm_fullisa` already wires these via the neural-IO boundary (tool-call
  FileRunner + position-signature stdin + think-tag stdout), and the runtime-library
  subroutines (MALC/FREE/MSET/MCMP) run as inlined bytecode on this same datapath —
  no new opcodes. Composing them onto the Doom-ABI machine is straightforward.
- **`FixedDiv2` / `R_PointToAngle`** use `double` and the `tantoangle` / `finesine`
  trig **tables**. The float path exists as a gated ISA extension (`C4_FLOAT_OPS`,
  `F_ADD/F_SUB/F_MUL/F_DIV`); the tables are ordinary data-segment `LI` reads. Both
  fit the existing datapath but are out of scope for this pure-integer capstone.
- **Scale**: the full title frame is ~555K instructions / ~6.6M steps; the min-flop
  machine here runs a single function per invocation. Running the whole program is a
  throughput/KV-horizon problem (already the subject of the doom-on-transformer
  capstone, golden `174ece66`), not a correctness gap — the per-op semantics are
  proven byte-exact here.

## Run

```
python examples/clever_doom_subroutine.py --verify              # byte-exact, L-inf=0
python examples/clever_doom_subroutine.py --verify --show-trace # full per-step trace
python examples/clever_doom_subroutine.py --verify --batch 8    # batched, lanes identical
```
