# WebGPU speculative drafting — byte-exact E1M1 on the transformer cells

Branch `task-webgpu` (worktree `.wt-webgpu`). 2026-09-12.

## What this is

The min-flop fp32 transformer VM step (the same cells as
`examples/clever_minflop_fp32_runtime.py`) ported to **WebGPU compute**, wired
into the speculative loop against the **genuine doom wasm draft** — **byte-exact,
with NO folding and NO op skipping**: every single executed c4 op is verified
through the transformer cells.

## Architecture

```
DRAFT   browser_doom.wasm `bd_draft_span(n)` (NEW export, src/vm.rs run_draft):
        an op-for-op copy of run() that additionally records, per step, a
        9xu32 verify record: [stkV, liV, levBpV, levPcV, postPc, postAx,
        postSp, postBp, flags]. The four reads are DIRECT-GATHERED at the
        step's own pre-state (native parity: pf_speculative
        C4_DIRECT_CAM_BATCHED); flags bit0 = HOST-serviced op.
VERIFY  cellw.wgsl `verifyStep`: ONE GPU THREAD PER DRAFTED STEP. Each thread
        re-derives step s's register transition through the genuine cells
        (half-limb f32 add/sub, §593 SwiGLU bit/byte products, radix-256 limb
        MUL, 32-iteration MSB-first restoring DIV/MOD, SHR sign-fill) starting
        from the DRAFT's pre-state (= the previous step's VERIFIED post-state;
        step 0 from params) and compares its own post-state against the
        draft's. W32 dialect of the wasm: stride-8 slots, byte-PC=idx*8,
        signed-trunc DIV/MOD, SHR &63, LC i8, LEA bp+imm.
LOOP    draft span -> writeBuffer -> one compute dispatch -> ok scan; first
        divergence aborts the span and is reported (draft truth adopted).
```

**Soundness** is the same induction as `pf_speculative.verify_blocks`: if every
step s verifies, then cell-post(s-1) == draft-post(s-1) == draft-pre(s), so
step s ran on the cell's own committed registers against reads resolved at
that same state. Full per-step independence (draft pre-state per thread) is
what makes the verifier massively parallel instead of a serial walk.

### The mul593 exact-integer identity

The CPU cell computes `(silu(4096a)+silu(-4096a))·b/4096`. On this datapath `a`
is always a non-negative integer < 2^12 (a peeled bit or a byte limb), so
`e^{±4096}` saturates exactly in f32 and the expression equals `a·b`
**bit-for-bit**. `cellw.wgsl` spells it as `a*b` (the §593 form is kept in
`cell.wgsl`/`mirror.mjs`); the identity is provable and gated by the
byte-exactness runs below. (Measured: no throughput difference on Dawn —
`exp` was not the wall.)

## Byte-exactness gates (all PASS)

| Gate | Result |
|---|---|
| `node doom_verify.mjs 2000000 --sha` (JS cells, per-step wasm draft) | 0 mismatches, frame0 SHA `615cc11bdc18194c...` |
| `deno wgsl_doom.mjs 2000000 --k 65536 --sha` (WGSL verify) | 0 mismatches, SHA `615cc11b...` |
| wasm recorder vs JS per-step draft cross-check (200k steps) | records byte-identical |
| `deno wgsl_seq.mjs` — FULL E1M1 gate: all 26 ref frames of `doom_interactive_level32_ref.json` (boot + turn/forward/fire input sequence == c4vm32.py) | **26/26 frame SHAs PASS, 485,883,904 ops verified, 0 mismatches** |
| Browser page (headless Chrome, 60 s) | live 3D E1M1, fly-paint + compass, **1,430.7M steps verified, 0 mismatch** |

Reference-interpretation note: **node has no `navigator.gpu`** (v26.1.0).
Verification ran under **Deno 2.6** (native WebGPU/Dawn, NVIDIA RTX A5000) and
**headless Chrome** (`--enable-unsafe-webgpu --use-angle=swiftshader`).

## Measured throughput (RTX A5000 host)

| Path | steps/s |
|---|---|
| WGSL verify, GPU-only, pipelined (wg 256, 100 dispatches in flight) | **549M** |
| WGSL verify, synced per K=64k span (loop-inclusive) | 5.1M |
| Native wasm draft (`bd_draft_span`) | 79M |
| Native wasm interpreter (`bd_step`, no recording) | 102M |
| JS per-step draft (the predecessors' loop) | 6.9M |

Frames: boot+frame0 = 153M ops; title-screen frame = 13.3M ops; gameplay
frame ≈ 9-14M ops (no folding). Measured in-browser (headless swiftshader):
**1.9 vm-fps**; on a real GPU the loop is draft-bound at ≈ 79M/13.3M ≈
**5-6 vm-fps**.

## Honest bottom line on the 35 fps target

**Not reached, and not reachable single-threaded without folding.** 35 fps x
~9-13M ops/frame = 315-465M verified steps/s; the transformer VERIFY side has
that headroom (549M/s), but the DRAFT (the authoritative wasm interpreter
stepping every op + recording its reads) is a serial single thread at 79M/s —
the speculative structure cannot help because every op must still be drafted.
Identified next levers (not done here): W32-specialized unchecked interpreter
loop in `run_draft` (the `run_fold` trick, est. ~2x), and multi-span
pipelining of draft/dispatch/readback (~1.3x). The byte-exact render fold
(commit 2c791e92) is intentionally NOT used anywhere in this pipeline.

## Files

- `analysis/browser_webgpu/cellw.wgsl` — the W32 min-flop verify kernel (1 thread/step)
- `analysis/browser_webgpu/cell.wgsl` — serial-span journal-dialect kernel (kept)
- `analysis/browser_webgpu/mirror.mjs` — byte-for-byte JS mirror of the cells (node gate)
- `analysis/browser_webgpu/spec.mjs` — the loop contract (draft/verify/rollback) + JS draft
- `analysis/browser_webgpu/doom_verify.mjs` — node gate: JS cells vs wasm per-step
- `analysis/browser_webgpu/wgsl_doom.mjs` — Deno WebGPU gate (2M steps + SHA)
- `analysis/browser_webgpu/wgsl_seq.mjs` — full 26-frame E1M1 gate
- `analysis/browser_webgpu/web/webgpu.html` — the live browser page (fly + compass + keyboard)
- `analysis/browser_webgpu/serve.sh` — `./serve.sh` -> http://127.0.0.1:8931/webgpu.html
- `analysis/browser_doom/src/vm.rs` `run_draft` + `src/lib.rs` `bd_draft_span` — the draft recorder

## Predecessors' trail (what was already there)

Commits `f07eb92a` (STEP 0 extraction) + `63674172` (loop PASSES on a python
journal). Their stuck point (dv1m/dv3 logs): `doom_verify.mjs` diverged at step
195380 (op LC reading address 88072) — a vestigial `derefCache` stub in the LC
arm that was never filled and always returned 0; LI's pre-resolved `liV` is
the same read. One-line fix; the trail also showed an out-of-bounds
`bd_deref_word` panic on speculative probe addresses (guarded in the harness).
