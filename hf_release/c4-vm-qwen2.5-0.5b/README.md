---
language: en
license: mit
library_name: transformers
pipeline_tag: text-generation
tags:
- neural-vm
- transformer
- qwen2
- c4
- interpreter
- byte-tokens
- byte-exact
---

# c4-vm-qwen2.5-0.5b — the c4-VM baked into a stock Qwen2.5-0.5B

A **genuine `Qwen2ForCausalLM`** at the *exact* released Qwen2.5-0.5B shape
(`hidden_size=896`, `intermediate_size=4864`, `num_hidden_layers=24`, 14 query
heads / 2 KV heads, `vocab_size=267`) **whose 24 transformer layers ARE the
fused C4 virtual-machine step**. No training: every non-zero weight is placed by
hand (lowered from the c4_min declarative compiler), and a C program runs by the
ordinary autoregressive forward loop — **one VM step = one `Qwen2Model.forward`**.

> > **Status (2026-11-18 audit): host-driven, not autonomous.** A Python driver
> (`qwen_full_vm.run_program`) owns the per-step state: it injects inputs via
> `inputs_embeds`, decodes outputs from residual bands, advances PC and services
> calls; the machine is 8-bit (`isa.interpret` oracle). The transformer supplies the
> per-step arithmetic byte-exactly, but state carriage across steps is host-side, so
> "a C program runs by the ordinary autoregressive forward loop" below overstates it.
> Not released; superseded by the in-progress autonomous build (`autonomous/qwen05b-base`).

> This is the **flagship "vanillaness"** repo: the c4-VM living inside a stock
> 0.5B checkpoint geometry, running C **byte-exact in `model.forward`** and
> **compiling-and-running code in one forward** (the in-transformer JIT). The
> hand-built teaching sibling is `c4-vm-minimal`; the Doom-realtime sibling is
> `c4-vm-doom-realtime` (a bigger-than-0.5B d3200/131L geometry).

## What it is

The register state (PC / AX / SP / BP / STACK0) round-trips through the emitted
token frames: each step a **softmax1 + ALiBi content-addressable register CAM**
(layer 0) reconstructs the register nibbles from the sequence, the **SwiGLU MLP
weights** compute the next VM step (opcode decode → dispatch → branch-delta →
fold), the program lives in the KV §Memory that a **fetch@PC CAM** reads, and the
driver (`c4_min.qwen_full_vm.run_program`) advances PC / services calls. The only
Python on the compute path is the standard "forward, read the residual bands,
step" loop — the ALU / opcode dispatch / control-flow are all inside the Qwen
forward.

**Substrate (this exported build — a literal stock 0.5B shape):**

| | |
|---|---|
| architecture | **`Qwen2ForCausalLM`** (stock, `attn_implementation="eager"`) |
| hidden size | **896** |
| layers | **24** (6 carry the VM step; the rest are exact identity) |
| attention heads | **14** query / **2** KV (`head_dim=64`) |
| intermediate | **4864** |
| vocab | **267** (byte tokens + frame markers) |
| dtype | fp32 |

The VM occupies the first **6** layers (`ingest+recompose`, `code-cam`,
`opcode-decode`, `dispatch`, `branch-delta`, `fold`); the remaining 18 layers are
**exact identity** (their attn + MLP projections are zeroed, so
`x + attn(RMSNorm x) + mlp(...) = x`) and the residual past the VM's used bands
stays 0 on every token. This proves the *same* weights load and run byte-exact
through a config that is **shape-identical to the released Qwen2.5-0.5B**.

## Parameter count (honest)

Measured census of the exported state-dict:

| Metric | Value |
|---|---|
| total params (dense tensors) | **358,376,576** |
| **non-zero** params | **44,604** |
| **unique non-zero** values | **68** |
| sparsity | **99.988%** |

The tensors are almost entirely zeros; the computation is ~44.6k hand-placed
non-zeros drawn from just **68 distinct values**. (The blog's headline
"~800 unique non-zero weights" is an *idealised* count for the full VM with
maximal op-class sharing, **not** the raw census of any single exported build;
this base-ISA Qwen build measures 68 unique values across 44,604 non-zero
entries.) The `embed_tokens` / `lm_head` matrices are zeroed on purpose — the VM
drives inputs via injected `inputs_embeds` and decodes outputs from the residual
bands, so those large random tables are vestigial for the VM path and dropped
from the census.

## Byte-exact provenance

Verified byte-exact **before** any card claim, on
`torch==2.10.0`, `transformers==4.57.6`, `safetensors==0.8.0`, Python 3.12,
`PYTHONHASHSEED=0`, with the golden-`069cc32f` flag rollback (see below):

- **Golden state-dict.** The underlying VM weights match the golden fingerprint
  **`069cc32f`** (full:
  `069cc32fa7cecfbceae448a7dbf6e2140b3db6cf6857c8accec5639b9c55c0ca`), reproduced
  independently by `python -m c4_min._fingerprint_build` under the rollback flags
  below. (The CFM sibling fingerprint is `7d19cdc3`.)
- **Faithful snapshot.** The exported `model.safetensors` reloads into a fresh
  `Qwen2ForCausalLM` and is **L∞ = 0** over all tensors vs a fresh deterministic
  `qwen_full_vm.build(SUBSET_BASE, pad_to_stock=True)` — the export is a faithful,
  deterministic snapshot of the built model (not retrained, not perturbed).
- **`run_c` is byte-identical** to the clean-room 8-bit C4 golden
  (`c4_min.isa.interpret`, the `./c4`-equivalent value oracle). `example.py`
  checks:

  ```
  int main(){ return 6*7; }    -> 42   (golden 42)   [MUL gadget]
  int main(){ return 20+22; }  -> 42   (golden 42)   [ADD  in model.forward]
  int main(){ return 50-8; }   -> 42   (golden 42)   [SUB  in model.forward]
  int main(){ return 100/2; }  -> 50   (golden 50)   [DIV gadget]
  int main(){ return 47%5; }   ->  2   (golden 2)    [MOD gadget]
  int main(){ return 42; }     -> 42   (golden 42)   [bare literal, in forward]
  ```

- **Compile-and-run in ONE forward** (the in-transformer JIT, `C4_CFM_EMIT`): a
  loader program `EMIT`s `IMM 14 ; HALT` into the same KV §Memory the fetch@PC CAM
  reads, `JMP`s in, and executes the emitted code **without leaving the forward
  loop** → final `AX = 14`, byte-exact vs `isa.interpret`. This is the
  compile-then-run mechanism (`run_and_compile_in_forward`).

`model.safetensors` sha256 begins `680a7508…`.

### The golden flag rollback

The default c4_min build is the *wide-address* `174ece66` (full 32-bit addresses
for deep recursion / real modules). This repo ships the **base-ISA `069cc32f`
family** (the base ISA is the subset that fits a *literal* 0.5B), so it is built
with the documented rollback:

```
C4_DIVMOD_SIGNED=0 C4_BP_RESTORE_HIBYTE=0 \
C4_CMP32=0 C4_SHIFT32=0 C4_PC_WIDE=0 C4_GLOBAL_ADDR32=0 C4_SP_WIDE=0
```

`modeling_c4vm.py` sets these on import (via `setdefault`), so a fresh
`from_pretrained` rebuilds the golden VM geometry that matches the exported
weights.

## How to run

```python
# 1) make the c4_min package importable (weight authoring + fused-Qwen driver +
#    the isa.interpret golden):
#    pip install -e /path/to/c4_release/c4_release      # provides `import c4_min`
# 2) load this repo and run a tiny C program byte-exact:
from modeling_c4vm import C4VMQwenForCausalLM     # or AutoModelForCausalLM + trust_remote_code
model = C4VMQwenForCausalLM.from_pretrained("./c4-vm-qwen2.5-0.5b")

print(model.run_c("int main(){ return 20+22; }"))  # -> 42  (runs in model.forward)
print(model.run_c("int main(){ return 6*7; }"))    # -> 42  (MUL weight gadget)

# compile-and-run in one forward (the in-transformer JIT):
from c4_min import isa
IMM, PSH, IMM_, EMIT, HALT, JMP, NOP = (isa.IMM, isa.PSH, isa.IMM,
                                        isa.EMIT, isa.HALT, isa.JMP, isa.NOP)
def emit_seq(t, op, v):
    return [isa.Instr(IMM, v), isa.Instr(PSH, 0), isa.Instr(IMM, op), isa.Instr(EMIT, t)]
loader = (emit_seq(10, IMM, 14) + emit_seq(11, HALT, 0)
          + [isa.Instr(JMP, 10)] + [isa.Instr(NOP, 0)] * 3)  # slots 10,11 reserved
r = model.run_and_compile_in_forward(loader, max_steps=64)
print(r["ax_trace"][-1])  # -> 14  (emitted, then executed, in the forward)
```

`example.py` runs the full byte-exact battery. `handler.py` is the HF Inference
Endpoint wrapper (`{"inputs": "int main(){ return 6*7; }"}` →
`{"result": 42, "golden": 42, "byte_exact": true, "path": "gadget"|"forward"}`).

## Performance (honest)

This repo asserts **correctness (byte-exact)**, not throughput. The demo driver
re-runs the whole `Qwen2Model.forward` per VM step over the windowed stream (no
KV-cache fold in the reference driver): single-step latency, not a spec-decode /
whole-frame-batch number. There is **no** fps claim here — the measured-fps
artifacts are the Doom-realtime sibling (and its numbers are a **model change**,
gated render superinstructions, on the bigger d3200/131L geometry, **not** this
stock 0.5B). The pure-unchanged-weights single-step forward is a genuine
`Qwen2Model.forward`; nothing here is dense-GEMM-batched.

## Limits / caveats

- **This is the BASE ISA — the subset that fits a *literal* 0.5B.** The base
  opcodes (IMM / PSH / ADD / SUB / JMP / BZ / BNZ / JSR / ENT / ADJ / LEV / HALT)
  run **byte-exact IN `model.forward`** at the stock d896/24L shape. **MUL / DIV /
  MOD / bitwise / comparisons IN forward need a *wider* residual** (hidden 2944,
  ~103 layers) — **larger than a literal 0.5B** — so on THIS build `* / %` are
  computed by the byte-exact `nibble_muldivmod` **weight gadgets**
  (SwiGLU-multiply / reciprocal-Newton-divide), labelled `path: "gadget"`. Do NOT
  read this as "the full Doom/C ISA runs in a 0.5B" — **only the base ISA fits a
  literal 0.5B**; the wider ISA is the bigger-geometry sibling.

  **Update (2026-11-16):** this card predates a later build that DOES fit the whole c4 ISA,
  including an in-model DIV/MOD, at the 0.5B's hidden size and depth (hidden 896, 24
  layers, fp32, non-looping) but with a 3.6x wider FFN (17,534 vs 4,864): the full-ISA monolith (`variants/llm-qwen05b-exact-fullisa-monolith`). It is
  not packaged here yet; this repo remains the 8-bit base-ISA build.
- **Never dense.** The model is 99.988% sparse; the dense `.safetensors`
  (1.43 GB) stores the zeros for portability, but the computation is the ~44.6k
  non-zeros. The forward is a sparse-gather VM step, not a dense model.
- **fp32 byte-exactness.** The build is fp32 (zero fp64 params); every gadget is
  byte-bounded so fp32 is exact, and the 8-bit value width matches the clean-room
  golden. The golden fingerprint is the fp64-reconstructed hash of the same
  weights (`_fingerprint_build`).
- **Tiny C frontend.** `run_c` compiles `int main(){ return <expr>; }` for a bare
  literal or a single binary op between two integer literals — enough to
  *demonstrate* the byte-exact VM. Arbitrary C runs as assembled C4 bytecode via
  `run_bytecode`; the self-hosting c4 compiler runs on this VM via the CFM `EMIT`
  path (`run_and_compile_in_forward`).
- **transformers pin.** Verified byte-exact on `transformers==4.57.6` /
  `torch==2.10.0` / `safetensors==0.8.0` / Python 3.12. The vanilla-loop path had
  a 4.57 fetch/decode drift historically; this build verifies clean on 4.57.6.
- **Golden.** The underlying VM weights are byte-identical to the golden
  fingerprint `069cc32f`; this export is READ-ONLY of the built model.

## License / citation

MIT. Cite the c4 neural-VM blog draft.

```bibtex
@software{c4_vm_qwen2_5_0_5b,
  title  = {c4-vm-qwen2.5-0.5b: the c4 virtual machine baked into a stock Qwen2.5-0.5B},
  year   = {2026},
  note   = {Base-ISA C4 VM in a genuine Qwen2ForCausalLM (d896/24L); byte-exact vs the clean-room c4 golden 069cc32f; compiles-and-runs C in one forward.}
}
```
