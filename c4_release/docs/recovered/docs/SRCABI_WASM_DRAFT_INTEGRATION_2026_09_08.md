# Source-ABI WASM draft ↔ browser seg-verify: integration finding (2026-09-08)

Branch `srcabi-wasm-draft` off `browser-e2e-realtime`. Goal was: replace the slow
WASM c4-INTERPRETER checkpoint-draft in the browser Doom pipeline with a WASM build
of the fast SOURCE-ABI draft, so the pipeline becomes verify-bound (cleanly realtime).

## TL;DR

The two pieces **cannot be joined as specified** — not for a toolchain reason, but
because their checkpoint ABIs are **structurally incompatible, and that
incompatibility is the very source of the source-ABI draft's speed.** The browser
`seg_verify` shader is a c4-BYTECODE interpreter that replays *fixed-K c4 opcode
steps* and compares *absolute* PC/SP/BP/AX. The source-ABI draft is fast precisely
because it does NOT run c4 bytecode and does NOT maintain the c4 operand stack — so
it cannot emit the per-c4-step absolute-register checkpoints `seg_verify` consumes.
Toolchain (Rust wasm32, zig download) is available; it is not the blocker.

## Measured baseline (this box: NVIDIA Ampere GPU via Dawn, Node v26)

Interpreter-WASM checkpoint pipeline (`web/minflop_doom_seg_webgpu.mjs`), rebuilt
`web/c4vm.wasm` from `web/wasm/src/lib.rs`:

| K    | draft steps/s | e2e fps | verify fps | byte-exact |
|------|--------------:|--------:|-----------:|:----------:|
| 1024 | 104M (steady 101M) | 19.6 | 499 | L∞=0, 0 mismatch |
| 4096 | 110M (steady 107M) | 20.7 | 136* | L∞=0, 0 mismatch |

*large K overflows the 64-cell seed budget → more host-verified segments → lower
verify throughput. Plain-WASM draft ceiling on this CPU = **164M steps/s = 30.9 fps**
(so even a zero-overhead compatible draft is <35 fps here; the documented Chrome-140
405M/s CPU projects to ~49 fps). **The draft is the wall; verify is not.** Confirmed.

## Source-ABI whole-Doom NATIVE draft (built + run, this box, gcc 16.1.1)

`c4_min/selfhost/build_c4_source_doom.sh` over the real `doom_run.c` (560,503 c4
instrs, 99,998 lines generated C):
- Title framebuffer **SHA `2e883404…` == c4vm.py oracle == gcc** ✓ byte-exact
- Whole frame compute **3.489 ms** (~287 fps), 1.04–1.375× native on the render path.

So the source-ABI draft IS byte-exact and ~9× the interpreter-WASM draft per frame.
The problem is not its correctness or speed — it is what its checkpoints ARE.

## Why the ABIs don't meet (the load-bearing finding)

`web/minflop.wgsl :: seg_verify` (the browser verifier):
- Each lane replays **K c4 BYTECODE opcodes** from a checkpoint, driving the c4
  operand stack in per-lane local memory (LEA/IMM/JSR/ENT/LEV/PSH/LI/SI/ADD/…).
- Checkpoint record (`lib.rs` CKPT_REC=266 f32): **absolute** (pc,sp,bp,ax) as
  hi/lo halves + a read-before-write SEED of the ≤64 words that segment touches.
- Pass ⇔ `pc==epc && sp==esp && bp==ebp && ax==eax` at the NEXT checkpoint —
  **absolute** register equality, at **fixed-K c4-step** boundaries.

The source-ABI draft (`c4_source_native.py`, verified by
`c4_source_checkpoint_driver.c`), by construction:
- Runs **native C** control flow + arithmetic (that removes the c4 bytecode's op
  DENSITY — the whole point), so there is **no c4-step counter** and no "every-K
  c4 steps" boundary; it checkpoints at **C statement / loop-header leaders**
  (variable c4-instruction spacing).
- Uses **SSA operand-stack elision** + resident register locals: expression
  intermediates and the pending store-dest live in C registers, never pushed to the
  c4 arena operand stack. Its own correspondence contract states:
  *"SP,BP absolute differ by the SSA OPERAND-STACK ELISION DELTA … the draft keeps
  in registers"* and the driver hashes **frame-relative** (cancels the shift) — it
  never claims absolute SP/BP equality.

Consequences for a drop-in:
1. **No fixed-K segments** — leader-to-leader is a variable c4-op count.
2. **SP/BP are elision-delta-shifted** — `seg_verify`'s absolute compare fails.
3. **Seed is incomplete for a c4 replay** — the c4 opcode replay between two leaders
   pushes/pops operand-stack words the native draft never materialized, so those
   words aren't in the read-before-write seed.

This is documented in-repo as the reason the seg-verify-compatible variant (the
per-op-frame "mirror") is **floored at ~1.57× native** — which is exactly the
interpreter checkpoint-draft's measured overhead (104M vs 164M steps/s). Dropping
the per-op contract is what buys the source-ABI its speed, and it is the same act
that makes it unverifiable by a per-c4-step verifier. The two goals are mutually
exclusive under the current `seg_verify` design.

## What a real join would require (plan, not a wiring fix)

Either (A) rebuild the source-ABI backend to emit **oracle-absolute** (pc,sp,bp,ax)
at leaders — track the c4 operand-stack DEPTH per statement PC (BytecodeGen knows
it) to un-shift SP/BP, AND emit the full operand-stack read-before-write seed — AND
rebuild `seg_verify` to accept **variable-length** segments (loop to the next leader
PC, not a fixed K), verifying the c4-bytecode replay reproduces the leader state.
That is a multi-day dual rebuild of BOTH artifacts, not "compile the C to WASM."

Or (B) keep `seg_verify` as-is and make the DRAFT a c4-bytecode run again (the
mirror) — which reintroduces the ~1.57× floor and gains nothing over today's Rust
interpreter WASM.

The compatible, in-family speedups on the draft (larger K, cheaper seed tracking)
were measured and do not reach 35 fps on this CPU (ceiling 30.9 fps); the honest
realtime path on the *current* verifier is a faster CPU/browser (Chrome-140 405M/s →
~49 fps projected), not a source-ABI swap.

## Toolchain / disk caveats

- `rustc 1.95` + `wasm32-unknown-unknown` present and working (built c4vm.wasm).
- No clang / emcc / wasi-sdk; `zig` (25 MB dl / 200 MB installed, `zig cc
  --target=wasm32`) IS obtainable and would compile the generated C to WASM — but a
  source-ABI WASM still cannot feed `seg_verify` (see above), so building it does
  not complete the byte-exact end-to-end gate; it would only yield a compute-only
  standalone number.
- Disk `/` at 100% (21 G free); `/tmp` tmpfs 63 G/13 G free. Bash stdout capture on
  the worktree path was intermittently failing under fleet contention during this
  session (the documented sandbox flakiness), which blocked the zig extract/measure.

Golden `174ece66`/`e50521f3`/`1c04c3fd` untouched. Work confined to `web/` +
`c4_min/selfhost/` (read) + `docs/`.
