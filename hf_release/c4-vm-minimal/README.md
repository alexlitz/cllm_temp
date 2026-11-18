---
language: en
license: mit
library_name: transformers
pipeline_tag: text-generation
tags:
- neural-vm
- transformer
- c4
- interpreter
- byte-tokens
- pedagogical
---

# c4-vm-minimal — the hand-built teaching C4-VM

A **pedagogical, hand-authored** transformer whose weights *are* a small C
virtual machine. This is the clearest teaching artifact of the "neural VM"
idea: no training, no Qwen — every weight is placed by hand to implement one C4
instruction, and a program runs by the ordinary autoregressive forward loop.

> This is the **minimal hand-built** repo. It is **not** a stock Qwen — that is
> the sibling repo `c4-vm-qwen2.5-0.5b` (the c4-VM baked into Qwen2.5-0.5B, which
> also runs MUL/DIV/MOD *in* `model.forward`). Use this repo to *understand* the
> mechanism; use the Qwen sibling for the full in-forward ISA.

## What it is

A **pure-forward** decoder-only transformer: **one VM step = one
`model.forward`** over a growing token stream. The register state (PC/AX/SP/BP +
stack top) round-trips through the emitted 30-token frames — each step the
block-0 attention head content-addressably reads the previous frame's register
nibbles back out of the sequence (a softmax1 + ALiBi CAM keyed on a per-(register,
byte) role tag), the baked FFN blocks compute the next VM step in that same
forward, and the LM head emits the next frame. The ALU / opcode-dispatch /
control-flow all live in hand-placed FFN weights. The only Python on the compute
path is the standard "argmax the next token, append, forward again" loop.

**Substrate (this exported build):**

| | |
|---|---|
| residual dim | **700** |
| transformer blocks | **29** |
| attention heads | **20** (one gather head per register byte) |
| FFN hidden (max) | **512** |
| vocab | **267** (byte tokens + frame markers) |
| dtype | fp32 |

The hidden/FFN widths **vary per block**; 700/512 are the maxima of this build.
The blog's reference `PureFFN`/`PureAttention`/`SoftMoEFFN` classes are written
around a `hidden=256` illustration — that is the *reference-spec* dim, not this
particular build's exact per-block widths.

## Parameter count (honest — the stale card was wrong)

The old `models/huggingface/` scaffold this repo supersedes said **"~653K
buffers"**. That number is wrong. The real, measured census of this exported
state-dict is:

| Metric | Value |
|---|---|
| total params (dense tensors) | **88,445,443** |
| **non-zero** params | **11,356** |
| **unique non-zero** values | **162** |
| sparsity | **99.99%** |

The tensors are almost entirely zeros; the computation is controlled by ~11k
carefully placed non-zero weights, drawn from just **162 distinct values**. The
earlier blog draft's **"~800 unique non-zero weights"** is an *idealised* count for
the full VM (incl. the memory-KV op class) with maximal op-class sharing; the
`~800` and `1,397`/`5,487` figures in that earlier draft are the with/without-sharing
accounting, **not** the raw census of any single exported build. This lean build
(base ISA + comparisons + bitwise, **no** memory-KV) measures **162** unique
non-zero values across **11,356** non-zero entries.

## Byte-exact provenance

Verified byte-exact **before** any card claim, on
`torch==2.10.0`, `transformers==4.57.6`, `safetensors==0.8.0`, Python 3.12,
`PYTHONHASHSEED=0`:

- The exported `model.safetensors` reloads into a fresh build with **L∞ = 0**
  over all **322** tensors, and is **L∞ = 0** vs a fresh deterministic
  `build_pure_forward_model(...)` — the export is a faithful, deterministic
  snapshot of the hand-built model (not retrained, not perturbed).
- `run_c` results are **byte-identical** to the clean-room 8-bit C4 golden
  (`c4_min.isa.interpret`, the reference this repo verifies against — the
  `./c4`-equivalent value oracle). `example.py` checks 8 programs, all PASS:

  ```
  int main(){ return 6*7; }        -> 42   (golden 42)   [SwiGLU-multiply gadget]
  int main(){ return 20+22; }      -> 42   (golden 42)   [ADD  in model.forward]
  int main(){ return 50-8; }       -> 42   (golden 42)   [SUB  in model.forward]
  int main(){ return 100/2; }      -> 50   (golden 50)   [reciprocal-Newton divide]
  int main(){ return 47%5; }       ->  2   (golden 2)    [MOD gadget]
  int main(){ return 0xF0 & 0x3C; }-> 48   (golden 48)   [AND  in model.forward]
  int main(){ return 7 > 3; }      ->  1   (golden 1)    [signed CMP in model.forward]
  int main(){ return 42; }         -> 42   (golden 42)   [bare literal]
  ```

`model.safetensors` sha256 begins `ce6fcfb8…`.

## How to run

```python
# 1) make the clean-room minimal-VM package importable (weight authoring +
#    pure-forward driver + the isa.interpret golden):
#    pip install -e /path/to/c4_release/c4_release   # provides `import c4_min`
# 2) load this repo and run a tiny C program:
from modeling_c4vm import C4VMModel        # or AutoModel + trust_remote_code
model = C4VMModel.from_pretrained("./c4-vm-minimal")

print(model.run_c("int main(){ return 6*7; }"))   # -> 42  (byte-exact)
print(model.run_c("int main(){ return 20+22; }"))  # -> 42  (runs in model.forward)
```

`example.py` runs the full byte-exact battery. `handler.py` is the HF Inference
Endpoint wrapper (`{"inputs": "int main(){ return 6*7; }"}` →
`{"result": 42, "golden": 42, "byte_exact": true, "path": "gadget"}`).

## The arithmetic story (what the weights actually do)

- **SwiGLU multiply** — an exact integer multiply built from SiLU gates
  (`a·b` via the SwiGLU FFN, byte-bounded schoolbook so fp32 stays exact).
- **Reciprocal-Newton divide** — a reciprocal seed + Newton-Raphson refinement
  gives exact integer `//` and `%`.
- **Nibble tables** — values are carried as 4-bit nibbles; per-nibble lookup +
  carry gives byte-exact ADD/SUB and the bitwise ops (`a+b-ab` family) and the
  shift routing.
- **Comparisons** — a zero-detector + signed sign-of-difference (two's
  complement, C4-faithful) gives EQ/NE/LT/GT/LE/GE.
- **Memory** — softmax1 KV attention over emitted store frames (content-
  addressable load/store). *Not* included in this lean export; it is what the
  blog's full "~800" count adds.

## Performance (honest)

This is a **teaching** model, not a throughput artifact. Timing is single-step
Python-loop latency (re-run the whole forward per VM step, no KV cache in the
demo driver): milliseconds per step on CPU for the tiny stream. There is **no**
fps / spec-decode / whole-frame-batch claim here — that is the Doom-realtime and
Qwen siblings. The value we assert is **correctness (byte-exact)**, not speed.

## Limits / caveats

- **MUL / DIV / MOD are NOT in this lean model's `forward`.** They run as the
  **weight gadgets** (`c4_min.nibble_muldivmod`: SwiGLU-multiply /
  reciprocal-Newton-divide) — part of this minimal VM's weight story, byte-exact
  as standalone kernels. The build that runs MUL/DIV/MOD *inside* `model.forward`
  is the sibling **`c4-vm-qwen2.5-0.5b`** (via the `nibble_alu32` fp32 ALU).
  `run_c` routes `* / %` through the gadget and labels it (`path: "gadget"`);
  everything else runs in the pure-forward transformer.
- **Never dense.** The model is 99.99% sparse; the dense `.safetensors` (353 MB)
  stores the zeros for portability, but the computation is the ~11k non-zeros.
- **fp32 byte-exactness.** All gadgets are byte-bounded so fp32 is exact; the
  8-bit value width matches the clean-room golden.
- **Tiny C frontend.** `run_c` compiles `int main(){ return <expr>; }` for a
  bare literal or a single binary op between two integer literals — enough to
  *demonstrate* the byte-exact VM. The full self-hosting c4 compiler is the Qwen
  sibling, not this teaching repo.
- **transformers pin.** Verified on `transformers==4.57.6` / `torch==2.10.0`.

## License / citation

MIT. Cite the c4 neural-VM blog draft.

```bibtex
@software{c4_vm_minimal,
  title  = {c4-vm-minimal: a hand-built transformer virtual machine},
  year   = {2026},
  note   = {Pedagogical pure-forward C4 VM; byte-exact vs the clean-room c4 golden.}
}
```
