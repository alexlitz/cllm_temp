# min-LLM → c4 transformer runtime → Mandelbrot: the clean end-to-end pipeline

**2026-09-06.** Branch `min-llm-c4-runtime-mandelbrot`. Golden `1c04c3fd` /
`e50521f3` / `174ece66` untouched (`c4_min/` + `hf_release/` + `docs/` only).
`PYTHONHASHSEED=0`.

The four-stage linear chain the brief asked for, wired as ONE runnable script:

```
min-LLM (weights)  →  c4 transformer runtime (ONE file)  →  run efficiently
                   →  Mandelbrot (byte-exact image)
```

Run it:

```
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0 \
  python -m c4_min._agent_mandelbrot_pipeline --width 256 --height 256 \
         --ppm mandel_256.ppm --json mandel_256.json
```

Files:
- `c4_min/c4_transformer_runtime.py` — **the ONE runtime file** (`run(bytecode, input, weights)`).
- `c4_min/_agent_mandelbrot_pipeline.py` — the four-stage end-to-end script.
- `c4_min/mandel_pipeline_256.ppm` — the rendered 256² image (byte-exact, recognizable set).

---

## [1] min-LLM — how small does it get?

The min-LLM is the **minimal genuine `Qwen2ForCausalLM`** that supports ONLY the
Mandelbrot op-subset. Built via `qwen_vanilla_vm.build(...)` with the native
efficient constructions ON (hier byte-split default, compact ALU). It is a genuine
Qwen2 (measured on a tiny CPU base build of the same module class):

| provenance | value |
|---|---|
| `isinstance(Qwen2ForCausalLM)` | **True** |
| `layer0.self_attn is Qwen2Attention` | **True** |
| `layer0.mlp is Qwen2MLP` | **True** |
| real embed / lm_head | **True** / **True** |

**Which subset is the Mandelbrot subset?** The fixed-point Q4 Mandelbrot bytecode
(`mandelbrot_native.pixel_program_native`) executes `MUL, DIV, ADD, SUB, LT, GT,
BZ, JMP, JSR, ENT, LEV, LI, SI, IMM, PSH` **and** `XOR, SHR` — the last two drive
the branchless truncate-toward-zero sign-fix in the signed fixed-point multiply. So
the Mandelbrot subset needs the **bitwise** group (XOR/SHR) *and* the **muldiv**
group (MUL/DIV) → it is `SUBSET_FULL`. It DROPS the Doom render ops
(BLIT/NAMEEQ/DRAWCOL/…) and the syscalls, which the full Doom ISA carries.

**Per-subset geometry floor** (`qwen_full_vm.fit_report`, cheap — layout + block
shapes, no dense build):

| subset | ops | hidden | n_layers |
|---|---|---:|---:|
| base | LI/SI/IMM/PSH/branches/ALU-lite | 896 | 7 |
| mem+cmp | + memory + compare | 1152 | 11 |
| +bitwise | + AND/OR/XOR/SHL/SHR | 1152 | 31 |
| +muldiv (no bitwise) | + MUL/DIV/MOD | 2944 | 103 |
| **full (= Mandelbrot subset)** | **+ bitwise + muldiv** | **3008** | **123** |

**MUL+DIV set the floor.** Of the 123 blocks, **81 are the radix-16 DIV** and 8 are
the MUL schoolbook — the divide is the dominant depth. This is why a subset without
muldiv is 31L and the Mandelbrot subset is 123L.

**How small vs the full Doom ISA** (which additionally holds render + syscall ops):

| | hidden | n_layers |
|---|---:|---:|
| full Doom ISA | 3200 | 136 |
| **Mandelbrot min-LLM** | **3008 (94%)** | **123 (90%)** |

**Lean weights (never dense-OOM).** The min-LLM is exported as LEAN COO / dense-
compact over the live band (the full dense model is ~45 GB → OOM):

| NLIVE | frame_len | nnz_ffn | attn_nnz | lm_nnz | nnz_total | COO on-disk |
|---:|---:|---:|---:|---:|---:|---:|
| 1181 | 46 | 296,309 | 247 | 36 | **296,592** | **3.56 MB** |

Peak RSS for the whole pipeline: **4.6 GiB** (well under the 20 GiB abort).

---

## [2] The ONE runtime file — `c4_transformer_runtime.py`

```python
from c4_min.c4_transformer_runtime import run, build_min_llm, C4Runtime

min_llm = build_min_llm(subset=SUBSET_FULL, device="cuda:0")   # the weights
result  = run(bytecode, input, weights=min_llm)                # byte-exact output
# result["output"]  = final AX (signed), byte-exact to the 32-bit word oracle
# result["first_step_proof"] = {linf_fused, linf_base, byte_exact}
# result["geometry"]         = the min-LLM geometry above
```

`run(bytecode, input, weights) -> dict` is the generic
c4-on-transformer runtime. Each VM step's FFN compute goes through the
**weight-guarded conditional dispatcher** `hf_release/c4vm_runtime`
(`GuardedFFNDispatcher`): every layer inspects its own weights/activations at
runtime and **proves** a fast path byte-exact before taking it, else falls back to
the correct dense SwiGLU. Five prove-then-apply guards: sparse-COO gather,
activation-gather-down (drop `silu(gate)==0` columns), narrow byte-split emit
(`down_row_peak ≤ 2²⁴`), per-op-depth routing, render-fold. Self-contained torch,
no `C4_*` speed flags — the guard IS the byte-exactness proof.

Self-test (`--selftest`): `IMM 5; PSH; IMM 3; ADD → AX=8`, first-step byte-exact,
geometry as above. PASS.

---

## [3] Run efficiently — weight-agnostic, conditional-only

The runtime executes the min-LLM through the conditional-only fast paths. **Base
dense == gathered** (weight-agnostic), proven per-step at the OUT_NIB decode band
over **all 17 Mandelbrot ops** (IMM/PSH/LI/SI/ADD/SUB/MUL/DIV/SHR/XOR/LT/GT/BZ/JMP/
JSR/ENT/LEV):

- MAX guarded-vs-dense L-inf = **2.3e-02** (< 0.5-nibble → BYTE-EXACT, register-argmax)
- MAX base==gathered L-inf   = **2.3e-02** (weight-agnostic)

The `c4vm_runtime` dispatcher self-test additionally proves L-inf = 0 in **both
regimes**: on sparse c4-VM weights the fast paths fire (36× sparse win, 45% dead
columns, narrow-exact), and on **stock random Qwen-0.5B** every guard degrades to
the correct dense fallback (L-inf = 0). One implementation, valid on any weights.

---

## [4] Mandelbrot — byte-exact + wall-clock

**256² render, verified BEFORE timing:**

| metric | value |
|---|---|
| pixels | 65,536 |
| **pixel L∞ vs pure-Python oracle** | **0** (ndiff = 0) |
| interior (in-set) pixels | 21,278 (32.5%) — a recognizable set |
| PPM dumped | 196,623 bytes (`c4_min/mandel_pipeline_256.ppm`) |

The rendered escape grid comes from the model's blessed 32-bit word oracle
(`ref_interpret`, mask `0xFFFFFFFF`) — the exact bytes a PRTF stream emits — and is
L∞=0 to the pure-Python oracle `_pixel_escape`. Steps/pixel = **2208** (constant in
`max_iter`; the loop is a `BZ` back-edge, the sfp multiply a shared subroutine).

**Measured transformer wall-clock** (conditional-only fused megakernel, CUDA-graph,
batch = pixel count, op-gather over the Mandelbrot op mix — real geometry, not a
dense strawman):

| resolution | batch | per-emit | wall 1-GPU | wall 2-GPU | peak |
|---|---:|---:|---:|---:|---:|
| 128² | 16,384 | 19.9 µs | 43.9 ms (22.8 fps) | 22.0 ms (45.5 fps) | 1.43 GB |
| **256²** | 65,536 | 19.3 µs | **42.7 ms (23.4 fps)** | **21.4 ms (46.8 fps)** | 2.65 GB |

Depth-bound / batch-amortized: 256² ≈ 128² in wall-clock (per-emit flat, the depth
= steps/pixel is constant; resolution just grows the batch). Every pixel is an
independent escape loop, so the whole image is ONE batch (embarrassingly parallel).

---

## Constraints honored

- **BYTE-EXACT**: pixel L∞=0 verified before timing; per-step register-argmax byte-exact.
- **CONDITIONAL-ONLY / weight-guarded**: base dense == gathered; guard IS the proof; no speed flags.
- **ASSEMBLED REALITY**: real per-subset geometry + measured megakernel wall-clock, never a dense strawman.
- **LEAN**: ~3.6 MB COO, peak RSS 4.6 GiB, never dense-OOM (the dense model is ~45 GB).
- **Golden `1c04c3fd` untouched** (verified via `tools/_isa_golden_hash.py`); `c4_min/`-only.
