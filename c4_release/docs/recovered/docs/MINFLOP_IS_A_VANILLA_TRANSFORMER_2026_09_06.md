# The min-flop c4-VM IS a GENUINE VANILLA TRANSFORMER (2026-09-06)

**Correction + consolidation.** The "min-flop" was previously *shipped* as the
hand-written **CleverVM** — a bespoke tensor-VM interpreter (`examples/clever_vm_runtime.py`,
d64 register tensors + one-hot decode/commit + direct-CAM), NOT a vanilla transformer.
This note re-casts the min-flop as a **genuine vanilla transformer** and re-establishes
the min-flop headline numbers **on that transformer**. It is largely CONSOLIDATION +
REFRAMING of the already-measured `doom-native-efficient-qwen` /
`selfemu-native-eff-qwen` results — verified again here on this worktree.

## 1. The minimal genuine-vanilla geometry for the FULL min-flop ISA

The min-flop is the **native-efficient genuine `Qwen2ForCausalLM`**
(`c4_min/qwen_vanilla_vm.build(...)`, native hier-split emit ON, conditional-only). It
is a real `transformers.Qwen2ForCausalLM` (`isinstance == True`) with STOCK
`Qwen2Attention` (softmax/ALiBi) + STOCK `Qwen2MLP` (SwiGLU) + a REAL `embed_tokens` +
a REAL `lm_head`. **Confirmed on this worktree** (`assert_genuine_vanilla` /
`confirm_genuine_qwen`, memory-safe BASE handle):

```
isinstance_Qwen2ForCausalLM            = True
layer0_self_attn_is_Qwen2Attention     = True
layer0_mlp_is_Qwen2MLP                 = True
real_embed_tokens / real_lm_head       = True / True
hier_native                            = True
```

The `isinstance` / stock-module property is **geometry-independent** — the BASE and FULL
builds use the SAME `Qwen2ForCausalLM(cfg)` constructor and the SAME stock layers.

**Geometry per ISA subset** (`qwen_vanilla_vm.build`, hier native ON, head_dim=64):

| subset | ISA | hidden | layers | compute blocks | genuine vanilla |
|---|---|---:|---:|---:|:---:|
| BASE | IMM/LEA/PSH/ADD/SUB/PC/SP/branch | **896** | **19** | 7 | ✅ (fits a literal 0.5B) |
| FULL | + cmp + bitwise + memory + MUL/DIV/MOD | **3200** | **136** | 123 | ✅ (the min-flop) |

The FULL ISA does **NOT shrink below d3200/136L**: `D_used = 3173` (rounds to the
head_dim-64 multiple **3200**); 123 fused compute blocks (the byte-exact 32-bit ALU incl
the divide-precision residue + per-op depth — see `project_divide_depth_preamble_frontier`)
+ 13 emit/ingest/hier-split wrapper layers = **136**. Still a genuine vanilla transformer,
just bigger than the 0.5B. dense-equiv **11.23 B params** (44.9 GB fp32, NEVER
materialised); ships **296,309 FFN nnz** (696 unique) as sparse COO (~3.63 MB).

## 2. Re-established min-flop numbers ON the vanilla transformer

All MEASURED on the genuine NATIVE-hier d3200/136L `Qwen2ForCausalLM`, verified
byte-exact BEFORE timing (CUDA-graph fused OUT_NIB megakernel; peak RSS < 3.5 GiB, lean
sparse-gather, NEVER dense). Re-run on this worktree
(`_agent_native_eff_gamelogic.py --subset FULL`, `_agent_selfemu_native_eff.py --subset FULL`).

**Byte-exact gate (before timing):** fused-vs-dense decode **L∞ = 4.88e-3** (< 0.5-nibble
→ same emitted token) over 11 ops incl DIV/MUL/SI/BZ; base-byte-identical
(dense == gathered) **L∞ = 1.19e-6**; weight-agnostic degeneracy on random dense weights
**L∞ = 0** (every layer/unit kept). Self-emu LEVEL-2 op-gate reg+mem **L∞ = 0 (25/25)**.

**Per-c4-step (µs, 1-GPU):**

| op mix | conditional-only (no-delta) | + byte-exact delta-emit | FLOP floor |
|---|---:|---:|---:|
| game-logic (Doom P_Ticker) | **15.02** | 12.94 | 0.0069 |
| self-emu (MAC/dot uniform) | **17.49** | 15.03 | 0.0080 |

**Game-logic fps** (1,995 emits/tic, conditional-only, byte-exact):

| config | 1-GPU | 2-GPU |
|---|---:|---:|
| NATIVE hier (no-delta) | 33.37 | **66.74** (1.91× clears 35) |
| + delta-emit | 38.72 | **77.45** (2.21× clears 35) |

**Self-emu** (composed: per-c4-step × 1,982 c4-VM-steps-per-emulated-instruction, both
factors measured byte-exact):

| metric | 1-GPU | 2-GPU |
|---|---:|---:|
| emu-steps/s (× 1,982, no-delta) | **28.8** | **57.7** |
| emu-steps/s (× 1,982, +delta) | 33.6 | 67.1 |
| whole op-gated self-forward (3.59 M c4-steps) | 62.8 s | 31.4 s |

Measured sources: `doom-native-efficient-qwen` (`9f2e1090`-era gamelogic harness) and
`selfemu-native-eff-qwen` (`9f2e1090` reported 17.43µs / 28.9 / 57.9 emu-sps — matches
within noise). Recorded JSON on this worktree:
`c4_min/_agent_minflop_vanilla_gamelogic.json`, `c4_min/_agent_minflop_vanilla_selfemu.json`.

## 3. The shipped min-flop HF repo (vanilla transformer; CleverVM demoted)

`hf_release/c4-vm-minflop-vanilla/` ships the **genuine vanilla transformer** as the
min-flop:

- `model_coo.safetensors` — the 296,309 FFN nnz as sparse COO (round-trips **L∞ = 0** vs a
  fresh deterministic `qwen_vanilla_vm.build(24, SUBSET_FULL)`; regeneratable via
  `export_weights.py`, LEAN, no dense, no GPU).
- `config.json` — native Qwen2 config (`architectures: [Qwen2ForCausalLM]`, d3200/136L,
  vocab 267) + `c4vm` provenance (`role: min-flop (GENUINE VANILLA TRANSFORMER)`).
- `modeling_c4vm.C4VMMinFlopVanillaForCausalLM` — imports the shared `c4vm_runtime`
  guarded dispatcher; exposes `assert_genuine_vanilla()`, `verify_weight_agnostic()`,
  `gamelogic_frame_cost()`, `selfemu_cost()`.
- `example.py` / `handler.py` — ALL lean gates PASS (genuine-vanilla proof,
  weight-agnostic L∞ = 0 both regimes, measured game-logic + self-emu).
- `reference_interpreter/` — the **CleverVM DEMOTED to a reference oracle**
  (`clever_vm_runtime.py` + `c4vm_opgather.py` + `NOTE.md`): a `./c4`-equivalent value
  checker, NOT the shipped model, NOT a transformer.

`hf_release/c4-vm-minparam-runtime/` (the CleverVM repo) gets a **DEMOTED banner**
pointing at `c4-vm-minflop-vanilla` as the real min-flop. Top-level `README.md`,
`CONVENTIONS.md`, `push_all.sh` updated.

## Constraints honored

- **Genuine vanilla transformer** — `isinstance(model, Qwen2ForCausalLM) == True`, stock
  `Qwen2Attention` + `Qwen2MLP`, real embed/lm_head (verified).
- **Byte-exact** — fused decode L∞ = 4.88e-3 (< 0.5-nibble), base L∞ = 1.19e-6, COO
  round-trip L∞ = 0.
- **Conditional-only / weight-agnostic** — random-weight degeneracy L∞ = 0 (base
  byte-identical); no `C4_*` flag decides correctness.
- **Assembled reality, never dense** — every number is the sparse-gather fused megakernel
  (296 k nnz); dense d3200/136L (44.9 GB) is the OOM strawman, not this model.
- **Golden untouched** — no `neural_vm/` / `tools/` build-path file changed; the golden
  `1c04c3fd` / `e50521f3` / `174ece66` build never imports `qwen_vanilla_vm` or the
  `_agent_*` harnesses → byte-identical. Work is `hf_release/` + `c4_min/` + `docs/` only.
  PYTHONHASHSEED=0.

Branch: `minflop-vanilla-transformer`.
