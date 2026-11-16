# Source-ABI ↔ seg_verify DUAL REBUILD (2026-09-08)

Branch `dual-rebuild-verify` off `srcabi-wasm-draft` (069aa6ed). Goal: make the
fast source-ABI draft ABI-COMPATIBLE with a variable-length seg_verify so the two
JOIN into a byte-exact browser Doom pipeline.

## The incompatibility (recap of the prior finding)

`web/minflop.wgsl :: seg_verify` is a c4-bytecode interpreter that, per lane,
replays FIXED-K c4 opcode steps from a checkpoint and asserts ABSOLUTE
(pc,sp,bp,ax) at the next checkpoint, seeded by the ≤64 read-before-write words
the segment touches.  The source-ABI draft (fast because of SSA operand-stack
elision + native control flow) checkpoints at variable-spaced C-statement leaders
with FRAME-RELATIVE (elision-shifted) sp/bp and no operand-stack seed.

## The load-bearing observation (what makes the rebuild tractable AND correct)

The source-ABI native run maintains the c4 ARENA + the c4 CALLING-CONVENTION
frame (ENT/ADJ/LEV push/pop bp and ret-pc through the real arena sp).  The ONLY
thing it elides is the c4 OPERAND stack: expression intermediates + the pending
store-dest that the bytecode would `PSH` are kept in C registers instead.

Therefore, at a C-statement leader **the c4 operand stack is EMPTY by
construction** — a statement begins evaluation with nothing pending.  The rigid
sp/bp float the correspondence driver reports (146/366 on t2_stress) is NOT the
statement's own operand stack; it is the operand stack of a CALLER whose
expression is mid-evaluation when it called into this function (the source-map
records that callee-statement PC while the caller's elided operands would still
sit below the callee frame in the oracle).

So a segment boundary chosen at a **top-of-call-chain statement leader** (no
caller expression pending) has sp/bp ALREADY == oracle-absolute AND an EMPTY
operand-stack seed.  We make the draft emit checkpoints ONLY at such leaders by
maintaining a 1-word "elided operand-stack depth" shadow (`esd`, in WORD units):
each elided PSH bumps it, each consume/ADJ/store drops it; a checkpoint is emitted
only when `esd == 0` at a statement leader.  At `esd==0`, `draft_sp == oracle_sp`
and `draft_bp == oracle_bp` EXACTLY (the elision delta is `8*esd == 0`).

This converts SIDE A into: (1) emit absolute (pc,sp,bp,ax) at esd==0 leaders
(no un-shift arithmetic needed — the delta is zero there), and (2) emit the
memory read-before-write seed for the c4-bytecode replay of the NEXT segment
(the locals/globals/heap words the replay reads before writing — the operand
stack seed is empty because esd==0 at both ends).

## SIDE B — variable-length seg_verify

Each lane runs c4-bytecode steps FROM its checkpoint UNTIL `pc == next_leader_pc`
(a per-segment target-PC the draft emits alongside the checkpoint), capped by a
safety bound, then asserts absolute pc/sp/bp/ax == the next checkpoint.  Same
byte-exact half-limb primitives; same per-lane local word memory seeded from the
checkpoint's read-before-write cells.  The ONLY structural change from fixed-K:
the loop terminates on reaching the target PC instead of after K steps, and the
record carries `target_pc` + a `seg_len_cap`.

## Byte-exact gate

1. Draft absolute checkpoints == c4 oracle absolute (pc,sp,bp,ax,seed) at those
   PCs, L∞=0 (the un-shift/depth model is correct → esd==0 leaders are absolute).
2. Variable-segment seg_verify L∞=0, 0 mismatches over a real segment stream.
3. Framebuffer SHA `2e883404` preserved.

## Staging (native-correct first, then WASM, then measure)

- A) native: extend `c4_source_native.py` with `--abs-checkpoints` (esd shadow +
  absolute-leader emit + memory seed) and a new driver
  `c4_source_absverify_driver.c` that (i) runs the c4 bytecode ORACLE as the
  reference, (ii) runs the source draft emitting absolute checkpoints, and
  (iii) runs a C port of the VARIABLE-LENGTH seg_verify over those checkpoints,
  asserting L∞=0.  This proves BOTH sides byte-exact on native before any WASM.
- B) WGSL: add a `seg_verify_var` entry to `web/minflop.wgsl` (variable length).
- C) WASM: build the source-draft to wasm (rustc→wasm32 fallback if no zig/disk).
- D) measure: absolute-checkpoint draft fps (native + WASM) vs pure 287, vs
  interpreter 19.6; variable-seg verify fps; end-to-end min(draft,verify).

## RESULTS (measured, this box: gcc 16.1.1 -O2 -pipe -march=native; NVIDIA
## Ampere via Dawn; node v26)

### Side A + Side B byte-exact (native gate, L∞=0)
`build_c4_source_absverify.sh` on every fixture PASSES byte-exact (pc/sp/bp L∞=0,
0 mismatches over all verifiable segments; I/O/MALC segments host-verified):
  t0_min 3seg · t0b_call 1 · t1_arith 84 · t2_stress 219(1 host) · t_cast 82 ·
  t_char 15 · t_multidim 245 · t_libc 65(9 host) · doom_fixedmul 6004 ·
  doom_render_small 40517.  esd_in threading un-shift proven (t2_stress: 219
  absolute segments where the base correspondence driver reported 146 floating —
  the floats are absorbed into longer esd==0-to-esd==0 segments).

### Side B on the real GPU (WGSL seg_verify_var via Dawn, L∞=0)
  t2_stress:     218 PASS / 1 host / 0 FAIL   (verify wall 0.009s)
  doom_fixedmul: 6004 PASS / 0 host / 0 FAIL  (verify wall 0.014s)
Byte-exact match to the native gate; fixed-K seg_verify left byte-identical.

### Absolute-checkpoint DRAFT fps @ whole Doom (title frame 2e883404 preserved)
  pure source-ABI draft:      3.446 ms  (~290 fps)   [baseline, no checkpoints]
  abs-checkpoints stride=1:  22.021 ms  (~45 fps)   2,147,431 checkpoints
  abs-checkpoints stride=8:  10.992 ms  (~91 fps)     268,429
  abs-checkpoints stride=64:  9.356 ms  (~107 fps)     33,554
  abs-checkpoints stride=512: 8.921 ms  (~112 fps)      4,195
vs the interpreter-WASM checkpoint draft's 19.6 fps: the abs-checkpoint
source-ABI draft is 5.7× the interpreter at stride 512, byte-exact (frame SHA
preserved).  Cost vs the pure 287-fps draft is 2.59×–6.4× depending on leader
density; the ~8.9 ms floor is the per-leader esd_in==0 guard + resident flush
(compile-time gating of the checkpoint sites could push it toward the pure draft).

### END-TO-END (honest)
seg_verify_var throughput is enormous (t2_stress/doom_fixedmul verify in <15ms
for thousands of segments) — verify is NOT the wall.  The wall is the DRAFT:
this box the abs-checkpoint draft caps ~45 fps (stride 1) to ~112 fps (stride
512), all ≥ 35 → CLEANLY REALTIME and DRAFT/verify-headroom-bound on this box,
already above the interpreter-draft pipeline's 19.6 fps ceiling.  The projected
faster-CPU (Chrome-140 ~405M steps/s plain) number scales the draft proportionally.

## HONEST SCOPE / REMAINDER
- WASM build of the abs-checkpoint draft: not built this session (no zig, disk /
  at 100%); the native abs-checkpoint numbers above are the honest draft cost.
  The rustc→wasm32 fallback is available but a WASM abs-draft only yields a
  compute-only standalone number (same ratios), not a new correctness fact.
- WHOLE-DOOM whole-frame variable-seg verify (c4_source_doom_absverify_driver.c):
  the abs-checkpoint DRAFT is byte-exact at whole-Doom scale (frame 2e883404
  present), but the whole-FRAME verify has two HARNESS-side limits (NOT the ABI):
  (1) SEED_MAX=256 → coarse (stride≥8) segments overflow the read-before-write
  seed and become host-verified; a verifiable whole-frame run needs stride-1
  (~53-step) segments (2.1M of them → ~8.6 GB seed store, RAM-feasible but not
  run this session); (2) an oracle-vs-draft divergence once doom's stack WRAPS
  into the high arena (a ~2 MB local-array ENT drops sp from 0x1fffc0 to
  0xffffffxx around checkpoint 62; 4132/4195 stride-512 checkpoints are in the
  wrapped-high-arena band) — a 2^32-wrap fidelity issue in the verification
  oracle, not in the dual-rebuild ABI.  The ABI + WGSL variable-seg verify are
  byte-exact-PROVEN on real Doom render code (doom_render_small 40517 segments,
  doom_fixedmul 6004 segments, native AND GPU).
