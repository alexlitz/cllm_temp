# AOT DRAFT ENGINE — c4 → native WASM (browser speculative drafting)

Branch `task-aot` (worktree `.wt-aot/c4_release`), `analysis/browser_doom/`.
The AOT compiles the E1M1 c4 image (574,721 instructions, C4IMG32) to a native
WebAssembly module: every c4 op becomes fixed WASM instructions, c4 memory is
the wasm linear memory, and the CFG is baked into native control flow
(computed entries via a BLOCKMAP table). **Plain per-op semantics — NO
render folding.** It is the draft engine for browser speculative drafting: a
WebGPU transformer verifier will re-verify the draft trail; the interpreter
(~164M steps/s) stays the reference engine.

## 1. What the two dead agents left + what the debug trail showed

Partial state: `aot_compile.py` (the compiler), `web/aot.js` (host glue),
`measure_aot.mjs`, and six `aot_dbg*.mjs` scripts. The dbg trail was chasing a
stubborn divergence: the AOT booted, ran, and matched the c4vm32.py reference
for the 8 idle boot frames (first frame SHA `615cc11b`), then diverged exactly
at frame 8 — the FIRST scripted input — while state dumps (pc/sp/bp/ax at
1000-cycle slices) looked sane.

**Resolution (this is the load-bearing finding): the divergence was NOT in the
codegen.** Doom polls stdin via `GETCHAR`, which returns −1 when the buffer is
empty. Therefore *when stdin bytes land relative to the VM's pause points is
semantically visible*. The Python reference (`run_reference` in
`build_interactive_image.py`) pauses the VM at exact 5,000,000-cycle
boundaries and appends the next tic's input right after the frame is detected.
The old AOT checked its cycle budget only at chunk boundaries — it overshot
by up to a whole basic block — so input bytes landed at a different program
point and the input-driven frames diverged. Proof chain:

* `compare_aot_interp.mjs` — AOT vs the (byte-exact proven) interpreter WASM:
  step-exact on registers + stdout at every slice, including input frames.
* `aligned_interp.mjs` — the interpreter alone, 5M-ALIGNED slices:
  reproduces `doom_interactive_level32_ref.json` exactly (`ea2797fa…` at
  frame 8).
* `rerun_ref32.py` — c4vm32.py rerun from the shipped image: reproduces the
  ref.json cycles (5M-quantized) and SHAs exactly.

So both wasm engines were "wrong" only because the harness fed input at
unpaused program points.

## 2. Byte-exact AOT (the gate)

To pause at EXACT cycle counts like c4vm32.py the compiler gained:

1. **Per-op budget check** emitted before increment+body (an op executes iff
   its pre-cycle < max — checking after the increment would count-but-skip
   the boundary op; both bugs were real and fixed the hard way).
2. **G_RESUME + skip-ladder**: a budget stop can land mid-block; re-entry must
   resume at the exact op, not re-run the block start. The exit records the
   resume byte-pc in a global; each block emits a br_if ladder over its ops
   (normal entry has resume = −1 → falls through to op 0).
3. **Trampoline resume resolution** via the BLOCKMAP (same lookup LEV uses).
4. **Size-aware chunking**: chunks cut by cumulative ops (CHUNK_OPS=90k) +
   giant-block subdivision (BLOCK_CUT=20k — E1M1 has 124K-op straight-line
   blocks), because V8 caps a wasm function at ~7.6 MB of code and a
   per-op-check build crossed it; also ~575k far-`br_if`s into one label
   overflow V8's merge-node input limit (fixed by exiting via local
   `if`+`return`).

**GATE (measure_aot.mjs, 5M-aligned slices, input fed after frame detect):**
26/26 frames MATCH `doom_interactive_level32_ref.json` — first frame
`615cc11bdc18194c`, the full turn-right / forward / turn-left / fire sequence
(`ea2797fa`, `fbade662`, … `a36e9ad0`), 18 input-driven distinct frames.
Byte-exact to c4vm32.py. A fast non-exact build would have been a FAIL; the
exact-stop + ladder machinery above is what exactness costs.

## 3. Measured performance (honest)

Steady frame cost: ~13.4M c4 steps/frame (E1M1 3D, no folding).

| engine | steps/s | E1M1 fps |
|---|---|---|
| interpreter WASM (no fold, ref) | ~164M | ~12 |
| **AOT, cold (Liftoff)** | ~43–94M | ~3–7 |
| **AOT, tiered (TurboFan)** | **~160–221M** | **~12–16** |

(V8 tiers the 17 chunk functions up after ~50–100M cycles; numbers from
node/V8 on this machine, 6×100M-cycle rounds: 94 → 221 → 161–184M.)
So the exact-stop AOT lands at interpreter-ish throughput — the per-op budget
check + resume ladder + block-entry ladder overhead eats the AOT advantage
that the non-exact build demonstrated (382M steps/s before exactness). The
draft-engine speed lever (drop to coarser checkpoints, or two-build scheme:
fast non-exact drafting + exact-stop only at verifier boundaries) is future
work — the byte-exact contract is non-negotiable and in place.

## 4. Draft API (JS contract — `web/aot.js`, class `C4DoomAOT`)

```js
const vm = await C4DoomAOT.load(wasmBytes, metaJson, wadBytes);
vm.runSteps(n)      // execute EXACTLY n c4 ops (exact-cycle stop)
const cp = vm.checkpoint();
// cp = { cycle, ax, sp, bp, blk, nextPc, halt, exit,
//        journal: { addr, val, n, baddr, bval, bn } }
```

* `nextPc` — byte-pc of the next op to execute (mid-block resume pc).
* `journal` — EVERY memory write since the previous checkpoint, from the
  `AOT_JOURNAL=1` build (`browser_doom_aot_jrnl.wasm`), as ONE combined
  stream in TRUE PROGRAM ORDER: `addr/val/kind/n` with `kind[k]==0` a 4-byte
  little-endian store `mem[addr..addr+3] = val` and `kind[k]==1` a 1-byte
  store `mem[addr] = val & 0xff` (a `kind` array — not a sign flag — because
  word values with bit 31 set are common);
  * host-syscall writes (READ/FSTAT into memory) are journaled by the JS host
    too — the journal is a COMPLETE record of memory writes per checkpoint;
  * the fast build never calls the journal imports → empty arrays.
* **Re-verify recipe** (WebGPU transformer verifier): memory+registers from
  checkpoint k−1, replay journal k−1→k in order → must equal checkpoint k.
  `prove_draft_api.mjs` proves this end-to-end: K=5M batches over
  input-driven frames, registers exact 34/34, and a FULL 270 MB shadow-replay
  compare against real execution — **0 diff bytes**.

## 5. Playable (fly.html)

`web/fly.html` has an **engine selector**: `interpreter (fold)` ↔
`AOT (draft engine)`. The AOT path uses `runToNextFrameAligned()` — 5M-aligned
exact slices, keyboard records fed once per frame through the same
`KEYMAP`/`feedRecord` path. Switching engines reboots the VM with the other
module.

Headless proof (`prove_playable_aot.mjs`, same code path as the page):
first frame byte-exact `615cc11b…`, **18/18 input-driven frames distinct from
idle**, turn-right frame ≠ turn-left frame → live keys drive the view.

## 6. Files

* `analysis/browser_doom/aot_compile.py` — the compiler (exact-stop, resume
  ladder, size-aware chunking, optional `AOT_JOURNAL=1` build, `AOT_DEBUG_PC=1`
  trace build).
* `web/browser_doom_aot.wasm` + `.meta.json` — fast exact build (41.5 MB).
* `web/browser_doom_aot_jrnl.wasm` + `.meta.json` — journaling build (43.8 MB).
* `web/aot.js` — host glue + draft API.
* `measure_aot.mjs` — the byte-exact gate + fps.
* `compare_aot_interp.mjs`, `aligned_interp.mjs`, `rerun_ref32.py` — the
  divergence forensics.
* `prove_draft_api.mjs`, `prove_playable_aot.mjs` — deliverable proofs.
