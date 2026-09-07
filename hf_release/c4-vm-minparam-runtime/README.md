---
language: en
license: mit
tags:
- neural-vm
- tensor-vm
- c4
- interpreter
- byte-exact
- reference-runtime
- min-param
# NOTE: intentionally NO `library_name: transformers` and NO `pipeline_tag`.
# This is a reference RUNTIME (a tensor-VM interpreter), not a transformers model.
---

# c4-vm-minparam-runtime — the min-param CleverVM (d64 tensor-VM interpreter)

> **This is NOT a `transformers` model.** There is no `Qwen2ForCausalLM`, no
> `d_model`/24-layers/QKV/SwiGLU/embed/lm_head, no `AutoModel`, and **no learned
> weights** to load. It is a **reference RUNTIME**: a tensor-VM *interpreter* that
> runs the c4 instruction set byte-exact, with the architectural registers held
> as `(B,)` fp32 tensors. Do not call `AutoModel.from_pretrained` on this repo —
> `import clever_vm_runtime` and run it. The sibling repos
> (`c4-vm-qwen2.5-0.5b`, `c4-vm-minimal`) are the actual transformer artifacts.

## What it is

A **min-param CleverVM**: a real `fetch → decode → dispatch → execute → update`
machine whose entire state is a handful of **fp32 tensors** (d64-scale — no big
hidden dimension). Each VM step is a batched tensor computation:

| stage | mechanism |
|---|---|
| **FETCH** | direct-CAM read on the CODE segment at `PC` (an O(1) content-addressed gather; the code analog of the direct-CAM memory read). |
| **DECODE** | opcode **one-hot** `onehot[op]` — an fp32 exact-integer equality indicator (the neural opcode-select one-hot). |
| **DISPATCH** | `next_R = Σ_k onehot[k] · candidate_k` for `R ∈ {PC,SP,BP,AX}` — a one-hot mul-add reduction (a neural one-hot gather; exactly-one-hot, collision-free). |
| **EXECUTE** | fp32 op-cells: ADD = CAM-read at `SP` + fp32 add + floor-mask; `LI` = CAM-read at `AX`; `PSH/SI/JSR/ENT/LEV` = CAM writes/reads on the write-log; branches = a gated `PC` mux. |
| **UPDATE** | commit the muxed `(PC,SP,BP,AX)`; append any memory write to the per-lane write-log (**latest-write-wins** = the direct-CAM recency). |

**Memory** is one per-lane address-keyed **softmax1-CAM write-log** (stack + heap
unified): a write appends `(addr, val)`; a read resolves the query address to the
LATEST matching write (`0`/ZFOD if unwritten) — the byte-exact host collapse of
the `softmax1 + ALiBi` latest-write-wins CAM (`DirectCAMReadHead.gather_value`).
The CODE segment is a separate unique-key address table.

**Substrate:** `B` lanes, each an independent VM in lock-step; every register is a
scalar `(B,)` fp32 tensor. `NUM_OPS = 40` opcode slots. Values are 8-bit (exact in
fp32); the sibling `Fp32LimbFullISAVM` (source repo, `491e268b`) carries full
32-bit values as fp32 8-bit limbs when needed (signed-LC / two's-complement).

Why "min-param": there is **no `d_model` and no learned tensor** — the c4
semantics are hand-written elementwise opcode logic. It "fits inside 0.5B" only in
the trivial param-count sense. It is a *distinct artifact* from the transformer.

## Byte-exact provenance

Verified byte-exact **before** any card claim, on `torch==2.10.0+cu128`,
`numpy==2.2.6`, Python 3.12, `PYTHONHASHSEED=0`, device `cuda:0`:

- **Registers + stack + memory `L-inf = 0` at EVERY step** vs the c4 reference
  oracle (`clever_vm_runtime.ref_state_trace` — a clean-room copy of the
  SP-addressed c4 VM `c4_min.nibble_pure_forward_complete.ref_interpret`, the
  `./c4`-equivalent value oracle). Three real demo programs, all PASS:

  ```
  straightline : 14 steps, 2 mem cells | reg L-inf=0  mem L-inf=0   (compute->store->load->compute)
  branch       : 10 steps, 1 mem cell  | reg L-inf=0  mem L-inf=0   (CMP + conditional branch)
  call         : 15 steps, 4 mem cells | reg L-inf=0  mem L-inf=0   (full JSR/ENT/ADJ/LEV call+return)
  ```

- **Op-gather fast path `L-inf = 0` vs the dense interpreter** (whole-run
  lockstep on the 3 programs, AND a randomized `B=4096`-lane, 300-step,
  23-opcode stress: register **and** memory `L-inf = 0`). So the fast path is
  byte-identical to the dense step, which is byte-identical to `./c4`:
  **op-gather == dense == `./c4`**.

Reproduce (both paths, all byte-exact):

```bash
PYTHONHASHSEED=0 PYTHONPATH=/path/to/c4_release/c4_release \
    python example.py
```

> **Pin:** `torch==2.10.0`, `numpy>=1.24`, Python 3.12, `PYTHONHASHSEED=0`. No
> `transformers`/`safetensors` needed (no weights). The `c4_release` repo must be
> importable so `import c4_min` resolves the reference oracle. Golden state-dicts
> (`174ece66` etc.) are untouched — this runtime is off every model build path.

## How to run

```python
import clever_vm_runtime as CVR       # the d64 tensor-VM interpreter
import c4vm_opgather as OG            # the op-gather fast path

# a real c4 program (assemble c4 opcodes); the 3 built-in demos are in CVR.PROGRAMS
_, code = CVR.PROGRAMS["call"]()      # main computes, JSR into a function, ENT/ADJ/LEV return

# DENSE path — byte-exact vs the ./c4 oracle:
res = CVR.verify_program("call", code, B=1, device="cuda:0", max_steps=512, show_trace=False)
assert res["register_linf"] == 0 and res["memory_linf"] == 0    # byte-exact

# OP-GATHER fast path — batched, weight-agnostic, byte-exact vs the dense step:
vm = CVR.CleverVM(code, B=4096, device="cuda:0")
OG.attach_opgather(vm)                # vm.step now dispatches via op-gather
while not bool(vm.halted.all()):
    vm.step()                         # byte-identical trace to the dense step
print(OG.verify_opgather_vs_dense(device="cuda:0"))   # {'byte_exact': True, ...}
```

Or the whole battery: `python example.py`.

## Performance (honest)

The min-param CleverVM is the substrate behind the **byte-exact Doom *gameplay*
realtime** headline, but state the operating point precisely:

- **The fps is a spec-decode / whole-frame-batch VERIFY throughput number, not a
  single-step latency.** The realtime pipeline is *draft → verify*: a native-c4
  interpreter (CPU, single core, ~48–67 fps, framebuffer SHA == gcc) produces the
  full per-tic instruction trace as the **draft**; the min-param CleverVM
  **VERIFIES** that whole trace as one big batch (a per-tic frame is millions of
  independent steps → `B ≈ 1M` fills the batch) via the **op-gather** fast path at
  **~0.00416 µs/step/lane**, byte-exact `L-inf = 0`.

  | config (per-tic gameplay trace) | verify wall | 1-GPU | 2-GPU |
  |---|---|---:|---:|
  | no-fold (8.93M steps) | 37.17 ms | 26.9 fps | **53.8 fps** |
  | render-folded (5.31M steps) | 22.10 ms | **45.3 fps** | 90.5 fps |

  **2-GPU clears 35 fps in every config (53.8 no-fold / 90.5 folded).** 1-GPU
  clears it only *folded* (45.3 fps, verify-bound); no-fold 1-GPU is 26.9 fps
  (short). These are measured `us/step × step-count`, not extrapolated.

- **Weight-agnostic.** The op-gather (and the optional fused Triton megakernel,
  source branch `doom-minflop-megakernel`) is a **runtime dispatch** — a
  stable-sort-by-opcode → homogeneous sub-batches → block-skip-absent-ops
  scatter/gather. It changes **nothing** about the semantics; it is byte-exact to
  the dense step. It is not a weight change and not a precision change.

- **Batch property, not a single-frame latency.** At `B=1` (one sequential frame)
  the step is hundreds of µs (device-dispatch floor); the fast number is a
  *launch-amortized batched rate*. The realtime claim depends on the whole per-tic
  frame being a large independent batch that the draft supplies — the spec-decode
  structure. This is why it is realtime for *verifying a frame*, not for stepping
  one instruction at a time.

## Limits / caveats

- **NOT a Qwen forward, and it cannot run Qwen-0.5B weights.** The real stock
  `Qwen2-0.5B` forward is **~440,000× short of 35 fps** for Doom gameplay (the
  d896 FFN width × ~136 tokens/step is ~98% of the roofline — a per-step FLOP cost
  no batch/sparsity/fusion removes). This min-param runtime achieves realtime by
  being a *different, tiny tensor interpreter*, not by making the transformer
  fast. Do not conflate the two: **"byte-exact Doom gameplay realtime via a
  spec-decode draft→verify pipeline on a min-param tensor-VM"**, distinct from the
  transformer.
- **Never dense (semantics are a gather).** Memory is a direct-CAM
  latest-write-wins gather; the op-gather step routes present opcodes only
  (block-skip). No dense op-materialization on the fast path.
- **fp32 byte-exactness.** 8-bit values are exact in fp32; full 32-bit values use
  the 8-bit-limb representation (`Fp32LimbFullISAVM`, source `491e268b`) so the
  whole datapath stays fp32 and byte-exact (no fp64 tensors) — the signed-LC /
  two's-complement negatives that exceed `2^24` are carried as `(hi,lo)` halves.
- **Phase-1 opcode slice in this repo's demos.** The bundled `clever_vm_runtime`
  dispatches the minimal-but-real slice `IMM/LEA/LI/LC/SI/SC/PSH/ADD/SUB/EQ/NE/
  LT/GT/LE/GE/JMP/BZ/BNZ/JSR/ENT/ADJ/LEV/NOP/HALT` — enough for straightline
  compute, comparisons+branches, and a full calling convention. The full 39-op
  syscall ISA (MALC/MSET/MCMP/PRTF/OPEN/READ/CLOS/FREE …) is the source-repo
  `Fp32LimbFullISAVM`; extending the dispatch is adding each op's candidate.
- **Reference oracle dependency.** `clever_vm_runtime` imports `c4_min` (the
  clean-room minimal-VM package) for its `./c4`-equivalent value oracle. Install
  the `c4_release` repo (`pip install -e /path/to/c4_release/c4_release` or
  PYTHONPATH) to run the verify.
- **transformers/AutoModel pin.** Deliberately none. If your tooling insists on a
  `pipeline_tag`, this repo is the wrong shape — it is a runtime, not a model.

## What's in this repo

| file | role |
|---|---|
| `clever_vm_runtime.py` | the core **CleverVM** — dense fetch/decode/dispatch/execute/update, the DirectCAM memory, the CodeCAM, the c4 reference oracle (`ref_state_trace`), the 3 demo programs, and the `--verify` CLI. |
| `c4vm_opgather.py` | the **op-gather fast path** (opcode-MoE runtime dispatch), self-contained (no Doom fixture); `attach_opgather(vm)` + `verify_opgather_vs_dense()` (byte-exact self-check). |
| `example.py` | load + run the 3 c4 programs byte-exact (dense == op-gather == `./c4`) + the batched `B=4096` self-check. |
| `requirements.txt` / `push.sh` / `.gitattributes` / `.gitignore` | pins; staged push (pick `model`/`dataset`); LFS/ignore parity. |

## License / citation

MIT. Cite the c4 neural-VM blog draft.

```bibtex
@software{c4_vm_minparam_runtime,
  title  = {c4-vm-minparam-runtime: a min-param tensor-VM interpreter for c4},
  year   = {2026},
  note   = {d64 fp32 fetch-decode-execute machine; byte-exact vs ./c4;
            spec-decode draft->verify realtime; NOT a transformers model.}
}
```
