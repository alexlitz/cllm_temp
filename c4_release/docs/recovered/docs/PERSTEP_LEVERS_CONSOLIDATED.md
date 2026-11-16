# Per-step optimization levers — consolidated

Four byte-exact per-step levers + one CUDA-graph infra fix, plus the ONE-harness
composed measurement, banked as a clean, golden-gated, tested branch. All files
are NEW and off every model build path — golden `174ece66` is untouched (gated
by `c4_min/test_golden_174ece66_untouched.py`, a `git diff` build-path assertion,
never a rebuild).

Branch: `consolidate-perstep-levers` (off `8fb362f7`). Local only.

## The four byte-exact levers

### Lever 1 — block-0 ingest GEMM → gather megakernel
`c4_min/_agent_flop_floor_levers.py` (also embedded verbatim in the composed
harness). Block 0 is the sole block that runs over ALL `S = K·30` span rows (the
register-frame ingest), so its dense q/k/v/o + SwiGLU-FFN projection over `S`
rows is the ingest wall. Its weights are ~99.9% sparse (nnz 37–60 in ~[3450×3450]
linears), so the projection is a GATHER (`x[cols]·vals → scatter-add`), NOT a
dense GEMM over ~99.9% zeros. Same weights → **byte-identical output, L∞ = 0**
(exactly zero on CPU fp32). FLOP cut ~19–22× (dense `2·Σnumel`/row vs gather
`2·nnz`/row). No new opcodes; never densifies.

### Lever 2 — sorted-KV honest on-device attention read
`examples/clever_address_indexed_memory.py` (LEVER S; the O(1) hash LEVER H is a
bonus in the same file). The blog-spec §Memory read is a softmax1 + ALiBi
attention over a binary-address-keyed KV store. The fast "5 ns direct-CAM" the
prior numbers rode on was a HOST-side Python latest-write-wins dict, not real
on-device attention. LEVER S keeps the store address-SORTED (latest-write-wins
collapsed) and reads via `torch.searchsorted` (O(log S) device compare tree) +
gather; absent address → ZFOD 0. **Byte-exact (L∞ = 0)** vs BOTH the fp64 O(S)
softmax1+ALiBi read AND the direct-CAM gather over the full Doom battery
(hit / miss(ZFOD) / latest-write-wins / STACK / FRAMEBUFFER) at S ∈ {8K, 65K,
262K}, plus a collision-stress battery (contiguous word-aligned addresses at
load-factor 0.9 + heavy dup rewrites). The read cost is O(log S) and does NOT
grow with the 262K working set.

### Lever 3 (Fix B) — opcode-routed MoE megablock
`c4_min/_agent_opcode_routed_megablock.py`. The composed per-step ran a FIXED
~260-block dead-FFN megachain EVERY step regardless of opcode; ~179 of those are
the DIV/MOD long-division span, hit by ~0.0083% of gameplay steps. Fix B makes
the schedule true block-MoE: STABLE-SORT a K-batch by opcode id into
opcode-homogeneous sub-batches, run each through ONLY its opcode's live dead-FFN
blocks (its own `MegaBlockChain` CUDA graph), then unsort. Common ops
(PSH/LEA/LI/IMM, ~99.99% of steps) SKIP the ~185-block DIV/MOD span → ~5.5× on
the dead-FFN chain. **Byte-exact on the STOCK build (dim=1656) only** — the
authoritative gate is the real-driver corpus verifier (`_step_block_skip_verify`)
proving the routed per-op live-block schedule decodes byte-exact == the full
forward, every step. (It is NOT a decode-superset on the CFM dim=1440 build, so
Fix B is stock-build-only, stated explicitly.)

### Fix A — CUDA-graph device-count repair (infra bug fix)
`c4_min/_agent_triton_graph_capture_fix.py`. The megablock / block-0 / fused
kernels route through Triton under `torch.cuda.graph` capture. Those captures
were SILENTLY failing (every `try_capture` swallows `except Exception`), so graph
replay was OFF and the per-step paid full per-op CPython host dispatch. Root
cause on this stack (torch 2.10.0+cu128 / triton 3.6.0 / RTX A5000): the build
path lazily imports `run_1096_pure_forward`, whose module top-level runs
`os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")`. An EMPTY `CUDA_VISIBLE_DEVICES`
makes torch's NVML enumeration return `device_count() == 0`, so every Triton
kernel's device-capability lookup raises `AssertionError: Invalid device id` at
capture — swallowed → graphs disabled. `repair_cuda_device_count()` unsets the
empty mask (and force-caches the raw primary-context count), restoring
`device_count()` and every CUDA-graph capture. It is NOT the guessed
"Pointer argument cannot be accessed from Triton" / static-buffer / warmup bug —
the kernels capture cleanly once the device count is correct. Idempotent; a safe
no-op on an un-poisoned env; touches no tracked file, no stored weight.

## The composed measurement (load-bearing result)

`c4_min/_agent_composed_all_levers.py` — every byte-exact lever in ONE harness on
ONE build (the stock build, where all of Fix A / Fix B / block-0 fusion /
sorted-KV compose byte-exact). It measures the cumulative per-step with
attribution (baseline → +Fix A graph → +Fix B route), the block-0 gather-vs-dense
device ratio, and the sorted-KV device read, then composes:

**Measured composed DEVICE-COMPUTE per-step = 1.007 µs/step = 143× the FLOP
floor** (0.00705 µs/step), landing in the shipped Doom title band
(0.43–2.0 µs/step, `DOOM_REALTIME_ACHIEVED.md`) for a steady/normal working set.
This is the honest "levers fully on" device-bound per-step (measured on the
RTX A5000 stack via `_agent_composed_all_levers.py`; re-runnable with
`python -m c4_min._agent_composed_all_levers --device cuda:1`). The harness also
reports a conservative CFM-anchored WHOLE-step upper bound at the 262K gameplay
working set (which carries un-re-measured host dispatch it does not blend into
the device number — the "don't stack estimates" discipline).

## Gates

* Golden `174ece66` UNCHANGED — `test_golden_174ece66_untouched.py` asserts no
  golden-build-path file (`src/compiler.py`, `neural_vm/`, `vm_step.py`,
  `layer*_ops.py`, `isa_semantics`, `full_vm.py`, `primitives.py`) differs
  `base..HEAD`. Never a model rebuild (that full-densifies to ~108 GB → OOM).
* Never dense — the levers are all self-contained gather/sorted/routed paths off
  the model build; the GPU tests use the lean sparse streaming build (RSS-guarded).
* PYTHONHASHSEED=0; local only; new files only.

## Test coverage (`c4_min/test_perstep_levers_byte_exact.py`)

| lane | tests | what |
|------|-------|------|
| fast (CPU) | sorted-KV L∞=0 @ S∈{8K,65K}; collision-stress; block-0 gather-vs-dense L∞=0; FLOP-cut sanity; Fix A clean-env no-op; composed CPU sorted-KV + block-0 | authoritative byte-exactness |
| `@slow` (CPU) | sorted-KV L∞=0 @ S=262K | full gameplay working-set scale (~40 s) |
| `@gpu` | Fix A `repair_cuda_device_count` restores device_count + healthy Triton lookup | the infra bug fix |
| `@gpu @slow` | Fix A graph-replay byte-exact vs eager (capture SUCCEEDS post-repair); Fix B corpus real-driver gate (routed schedule == full forward, stock build) | the two authoritative GPU gates |

The byte-exactness hashes / L∞=0 and the Fix-B corpus gate are the authoritative
proofs.
