# reference_interpreter/ — the CleverVM, a REFERENCE ORACLE (NOT the min-flop model)

> **This directory is NOT the shipped model.** The min-flop model is the **genuine
> vanilla transformer** in the PARENT directory (`../model_coo.safetensors` +
> `../modeling_c4vm.py` — a real `Qwen2ForCausalLM`, `isinstance == True`). The files
> here are a **reference oracle / interpreter**, kept only as a `./c4`-equivalent value
> checker used to *prove* the transformer byte-exact.

## What this is

`clever_vm_runtime.py` + `c4vm_opgather.py` are the **CleverVM**: a hand-written
**tensor-VM interpreter** (the "min-param" runtime) whose entire state is a handful of
`(B,)` fp32 register tensors (`PC`/`SP`/`BP`/`AX`) with a one-hot decode/dispatch/commit
and a direct-CAM memory. It runs the c4 instruction set byte-exact.

**It is NOT a transformer.** There is no `Qwen2ForCausalLM`, no `d_model`/layers/QKV/
SwiGLU/`embed`/`lm_head`, no `AutoModel`, and no learned weights. Do **not** call
`AutoModel.from_pretrained` on this subdir — `import clever_vm_runtime` and run it.

## Why it is demoted (the correction)

The min-flop was previously *shipped* as this CleverVM interpreter
(`c4-vm-minparam-runtime`). That was a bespoke tensor-VM, not a vanilla transformer.
The min-flop is now correctly the **genuine vanilla transformer** (parent dir); the
CleverVM is retained here only as:

- a **reference value oracle** — `clever_vm_runtime.ref_state_trace` is a clean-room
  copy of the SP-addressed c4 VM (`c4_min.nibble_pure_forward_complete.ref_interpret`,
  the `./c4`-equivalent), against which the transformer's byte-exactness is checked; and
- a **fast batched interpreter reference** — `c4vm_opgather.attach_opgather` gives the
  op-gather dispatch used to cross-check semantics (byte-exact `L-inf = 0` vs the dense
  step).

## Provenance of these files

Copied verbatim from the former `hf_release/c4-vm-minparam-runtime/` (the CleverVM
repo). Byte-exact vs `./c4` (`register_linf == 0 && memory_linf == 0` at every step on
the bundled demo programs). See the parent `../README.md` §"Reference oracle" and the
former minparam README for the full CleverVM provenance.

## Run (oracle self-check, needs `import c4_min`)

```python
import clever_vm_runtime as CVR       # the d64 tensor-VM INTERPRETER (reference oracle)
_, code = CVR.PROGRAMS["call"]()
res = CVR.verify_program("call", code, B=1, device="cuda:0", max_steps=512)
assert res["register_linf"] == 0 and res["memory_linf"] == 0    # byte-exact vs ./c4
```
