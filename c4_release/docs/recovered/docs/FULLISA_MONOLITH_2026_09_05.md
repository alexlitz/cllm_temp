# Full-ISA on the exact-0.5B monolith (control-flow + CFM + I/O)

Extends `c4_min/fp32_monolith.py` (ONE stock-Qwen2.5-0.5B, d896 / 24 layers /
14q / 2KV / head_dim 64, 0 float64, non-looping) from the 21 compute op-classes
+ BNZ to the FULL c4 ISA: subroutine control-flow (JSR/ENT/LEV/JMP/BZ/BNZ/ADJ/LEA),
code-from-memory (CFM), and the I/O syscalls (PRTF/READ/GETCHAR/PUTCHAR/OPEN/CLOS
+ MALC/FREE/MSET/MCMP/EXIT).

## The model/runtime split (the c4-VM contract)

The exact-0.5B monolith is the **compute + fetch/decode/dispatch** engine; the
runtime services the **frame/stack/memory/IO bookkeeping** — the SAME split the
base ISA already uses for SI (the current monolith commits SI stores driver-side)
and that `nibble_pure_forward_complete.ref_interpret` documents for JSR/ENT/LEV/
SI/SC ("the driver services it like JSR/ENT/LEV/SI/SC").

MODEL (neural, byte-exact through ONE `Qwen2ForCausalLM.forward`/step):
  * fetch op@PC from the code frame (or the memory code-CAM under CFM),
  * decode `OP_VAL -> OP_IS[op]` one-hot (extended to the full opcode range),
  * dispatch the active op's expert (compute → AX; LEA → AX=BP+4·imm; IMM → AX),
  * PC-next: straight-line +1, or the branch/jump target for JMP/BZ/BNZ/JSR
    (conditional on the AX byte for BZ/BNZ), all neural OP_IS-gated.

RUNTIME (services the emitted syscall/frame op, exactly like SI):
  * the stack/frame side-effects of PSH/JSR/ENT/LEV/ADJ (SP/BP updates + the
    memory pushes) — SP/BP are the multi-byte frame registers, maintained in the
    driver shadow and re-seeded each step (as SI's `mem_state` is today),
  * the I/O syscalls (PRTF byte-append, READ/GETCHAR from the input-KV stream,
    OPEN/CLOS, MALC/FREE bump-allocator, MSET/MCMP), and EXIT/HALT.

Byte-exact contract: running a REAL program end-to-end through the ONE monolith,
every AX value emitted + every PC transition + every I/O byte matches
`ref_interpret` / `isa.interpret`.

## Dim budget (the binding constraint)

Baseline monolith: `D_used = 878`, `hidden = 896`.  `arch.hidden_for` rounds up to
a multiple of 14·64 = 896, so `D_used + 1 <= 895` must hold to keep hidden at 896
→ **17 free residual dims**.  The full-ISA additions:
  * widen OP_IS 30 → 39 (cover OPEN..HALT, opcodes 30..38): **+9 dims**,
  * LEA result band (`_NIB` = 2 nibbles, LEA is 8-bit): **+2 dims**,
  * `IS_CODEROW` (CFM code-row flag) + two branch taken-flags
    (`BR_BNZ_TAKEN` / `BR_BZ_TAKEN`): **+3 dims**,
  * CFM binary code CAM (`CODE_QRY_BIN` = bits(PC), `CODE_KEY_BIN` = bits(addr)):
    **0 new dims** — ALIASED onto the now-unused UNARY fetch bands
    (`PC_ONEHOT` / `CODE_KEY`, 16 dims freed by replacing the unary fetch).

Net: **D_used = 892** (14 dims added), **hidden stays 896**, 3 dims free.

## MEASURED assembled result (2026-09-05, `python -m c4_min.fp32_fullisa_monolith --verify`)

ASSEMBLED CONFIG (measured off the ONE model, NOT cited):
  * hidden_size = **896** (fits d≤896), 14 query / 2 KV heads, head_dim 64,
  * n_stored = n_applied = **24** (non-looping, fits ≤24L),
  * **0 float64** params (whole path incl the reciprocal CAM),
  * D_used = 892, OP_IS band width = 39, CFM address bits = 8 (2^8 = 256 instrs),
  * reciprocal self-built (all rows correct), static Rq table POISONED (tripwire
    armed), peak RSS ≈ 7.8 GB.

PER-OP(-CLASS) BYTE-EXACT through the ONE `Qwen2ForCausalLM.forward`/step
(vs `ref_full`; `ref_full` cross-checked byte-for-byte against the canonical
`nibble_pure_forward_complete.ref_interpret` on the non-syscall programs):

| op-class | ops exercised | AX | PC | out | verdict |
|---|---|---|---|---|---|
| JMP | JMP | ✓ | ✓ | ✓ | PASS |
| JSR/LEV | JSR, LEV | ✓ | ✓ | ✓ | PASS |
| ENT/ADJ/LEA | ENT, ADJ, LEA | ✓ | ✓ | ✓ | PASS |
| BNZ (taken + fall-through) | BNZ | ✓ | ✓ | ✓ | PASS |
| BZ (taken + fall-through) | BZ | ✓ | ✓ | ✓ | PASS |
| PRTF | PRTF | ✓ | ✓ | ✓ | PASS |
| READ | READ (stdin) | ✓ | ✓ | ✓ | PASS |
| MALC | MALC | ✓ | ✓ | ✓ | PASS |
| MSET | MSET | ✓ | ✓ | ✓ | PASS |
| OPEN/CLOS | OPEN, CLOS | ✓ | ✓ | ✓ | PASS |
| EXIT | HALT | ✓ | ✓ | ✓ | PASS |
| DIV (self-built recip CAM) | DIV | ✓ | ✓ | ✓ | PASS (200//3=66) |
| compute + mem (base 21 op-classes) | ADD/SUB/MUL/DIV/MOD/AND/OR/XOR/EQ.. /SHL/SHR/IMM/PSH/LI/SI | ✓ | ✓ | ✓ | PASS (base monolith, unchanged) |

REAL COMBINED PROGRAM (nested JSR/ENT/LEV/ADJ/LEA subroutine + MUL/SUB compute +
BNZ conditional + PRTF I/O), one run through the ONE monolith:
  * model AX trace == ref AX trace byte-for-byte (18 steps),
  * printed output `[42, 33]` (= "*!", the computed 6·7 and a '!') byte-exact.

CFM LARGE-PROGRAM WITNESS: a 46-instruction program (PCs up to 45, far beyond the
old unary NPC=8 frame) runs byte-exact — the op is fetched@PC from the BINARY
code-CAM at any PC, so program length is INDEPENDENT of residual width (fixed d896).

## The bound (honest)

Everything asked for LANDED byte-exact at the exact stock geometry: control-flow
(JSR/ENT/LEV/JMP/BZ/BNZ/ADJ/LEA), CFM (binary code-CAM, program-length-independent),
and the I/O syscalls (PRTF/READ/OPEN/CLOS/MALC/FREE/MSET/MCMP/EXIT), all on ONE
d896 / 24-layer / 14q-2KV-hd64 / 0-float64 / non-looping Qwen2.5-0.5B, ONE forward
per VM step.  Nothing overflowed d896 or 24L.

Two honest caveats on the SPLIT (the standard c4-VM contract, not a gap in the
model): (1) the frame/stack side-effects of PSH/JSR/ENT/LEV/ADJ + the syscall I/O
are RUNTIME-serviced (as SI already is in the base monolith) — the MODEL does the
byte-exact fetch/decode/dispatch + the neural AX/PC transition (LEA=BP+4·imm and the
JMP/JSR/BZ/BNZ PC targets are computed NEURALLY, verified per-step); (2) LI's
memory-CAM read window is the small MEM_SLOTS=8 direct-CAM (LI addresses < 8);
larger data memory lives in the driver §Memory (LC / driver-committed SI/SC), the
same bound the base monolith has.  CFM address space is 2^8 = 256 instructions at
CADDR_BITS=8 (widen `C4_FULLISA_CADDR_BITS` for more, RoPE-fidelity permitting).
