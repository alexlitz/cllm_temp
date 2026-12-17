# Variants index — every model, where it lives, what it does (2026-11-16)

Many Aug–Sep 2026 results lived only on agent worktree branches that were later deleted.
They were recovered from unreachable git objects on 2026-11-16:
* every lost branch tip is pinned under `refs/recovered/all/<sha>` (1,429 tips), so `git gc`
  can't drop them;
* the variant heads are named branches under `variants/*` (below);
* their 181 docs are restored under `docs/recovered/` (see `docs/recovered/MANIFEST.md`).

Code for a recovered variant runs on its branch (`git worktree add ../wt variants/<name>`);
it was not merged into `minflop-canonical`, because it was written against the tree of its time.

## Numbers to quote: measured end to end only

| claim | measured | how |
|---|---|---|
| byte-exact Doom title screen on a transformer VM | **57.8 fps**, 1 GPU | nibble VM, 20 consecutive real frames timed on the clock (`recovered/docs/DOOM_MINFLOP_TITLE_REALTIME_2026_09_06.md`) |
| byte-exact E1M1 gameplay in the browser (plain VM, no transformer) | **23 fps** | WebAssembly, node/V8 (`REALTIME_BROWSER_DOOM_REPORT.md`) |
| the compiler compiles itself on the transformer | **2.92 s** for 20.93M verified steps | GPU-fused min-flop, warm wall time (`TRANSPILER_M5_REPORT.md`) |
| longest browser verify run | **18.02B steps, 0 mismatches**, 1h49m | WebGPU (`REALTIME_BROWSER_DOOM_REPORT.md`) |
| whole c4 ISA in a Qwen2 with the 0.5B's hidden size/depth (FFN 17,534 vs 4,864; 1.18B dense, 457,520 nonzero) | byte-exact | `variants/llm-qwen05b-exact-fullisa-monolith` |

**Not quotable yet (projections, 2026-11-17 policy: measure, don't project):** the Qwen2
d3200 gameplay (36–42 fps) and game-logic (67–77 fps) figures, and ~0.014 fps for the exact
0.5B shape. Each was per-step microbenchmark × steps per frame (2-GPU = halved), never a
real frame on the clock. A shared-GPU per-op re-measure (2026-11-16, `eb4f0bb9` on the
variant branch) passed the byte-exact gate but is contention-limited and not a frame timing.

## Variant map

### Genuine LLM: Qwen2ForCausalLM, hidden 3,200 (the fast Doom substrate)
| branch | what | key doc |
|---|---|---|
| `variants/llm-qwen2-d3200-doom-gameplay-realtime` | render fold × fp32-exact hier byte-split; 36.3 / 42.1 fps 2-GPU gameplay | `recovered/docs/SPARSEVM_DOOM_REALTIME_CLOSE_2026_09_06.md` |
| `variants/llm-qwen2-d3200-gamelogic-native-eff` | native-efficient bake, conditional-only levers; game logic 66.7 / 77.5 fps 2-GPU, no fold | `recovered/docs/NATIVE_EFFICIENT_QWEN_GAMELOGIC_CONDITIONAL_2026_09_06.md` |
| `variants/llm-qwen2-d3200-selfemu` | the c4 VM emulating itself on that Qwen: 17.4 µs per c4 step (1 GPU) | `recovered/docs/SELFEMU_NATIVE_EFF_QWEN_2026_09_06.md` |
| `variants/llm-qwen2-d3200-render-4k-mandelbrot` | byte-exact Mandelbrot / shaders / 4K tiled MP4 on that Qwen | `recovered/docs/MANDELBROT_NATIVE_EFF_QWEN_CONDITIONAL_2026_09_06.md`, `DYNAMIC_HIRES_REALTIME_SHADERS_2026_09_06.md` |

Supporting arc docs (same substrate): `SPARSEVM_QWEN05B_FPS`, `SPARSEVM_SEMANTIC_ACTIVATION_DEPTH`,
`SPARSEVM_EMIT_FUSED_DELTA`, `SPARSEVM_MEGAFOLD_GAMEPLAY_FPS`, `SPARSEVM_HIERSPLIT` (all `_2026_09_06`).

### Genuine LLM: Qwen2 at the 0.5B hidden size and depth (896, 24 layers; FFN 17,534, 3.6x the stock 0.5B)
| branch | what | key doc |
|---|---|---|
| `variants/llm-qwen05b-exact-fullisa-monolith` | ONE model, whole c4 ISA byte-exact, 0 float64, non-looping; DIV/MOD = 18-layer self-built reciprocal CAM (static table poisoned) | `recovered/docs/FULLISA_MONOLITH_2026_09_05.md`, `FULL_ISA_ON_QWEN_0P5B_FINAL_2026_09.md`, `UNIFIED_24L_GENUINE_DIVIDE_2026_09.md` |
| `variants/llm-qwen05b-exact-doom-measured` | Doom on that exact shape: title ~0.014 fps | `recovered/docs/DOOM_ON_EXACT_05B_MEASURED_2026_09_05.md` |
| `variants/llm-qwen05b-exact-doom-impossibility` | why realtime is impossible at d896 (4 independent measurements) | `recovered/docs/DOOM_STOCK05B_QKV_HIERSCREEN_2026_09_06.md`, `DOOM_05B_*` |

Also on the main line (not lost): the c4_min nibble VM baked into stock Qwen2.5-0.5B
(golden `069cc32f`, real Doom bytecode byte-exact to step 67,497) and the fits-0.5B #923
token pipeline (`FITS05B_LEAN_DIVIDE_REPORT.md`; log-sink divide, reciprocal host-supplied).

### Min-flop (canonical hand-built transformer; not an off-the-shelf LLM class)
| branch | what | key doc |
|---|---|---|
| `feat/llmvm-mixed` (2026-12-18, **llmvm-mixed**, local variant, not uploaded) | the llmvm-fp32 half-limb machine with fp64 only in MUL/SHL, SHR, DIV/MOD (the fp64 package's own cells, copied verbatim); package `hf_release/c4-vm-minflop-mixed`; step PROVEN (`rt2-mixed-units`, `rt2-mixed-step-z3-s{0..3}of4`); a distinct machine from llmvm-fp64 *[draft — AI-written, pending review]* | `LLMVM_MIXED.md` |
| `variants/minflop-doom-title-realtime` | byte-exact Doom title 57.8 fps serial / 81.5 fps pipelined (1 GPU) | `recovered/docs/DOOM_MINFLOP_TITLE_REALTIME_2026_09_06.md` |
| `variants/minflop-doom-gameplay-attnfused` | gameplay 6.3 / 12.7 fps (no render fold) | `recovered/docs/DOOM_MINFLOP_GAMEPLAY_ATTNFUSED_2026_09_06.md` |
| `variants/minflop-covers-1096` | min-flop fp64-whole covers the 1096 corpus byte-exact | `recovered/docs/MINFLOP_COVERS_1096.md` |
| `variants/minflop-transpiler-m4` | C → c4 compiler running byte-exact on the min-flop transformer | — |
| `variants/minflop-gpu-fused-cudagraph` | CUDA-graph fused verify 4.3–5.6× | `recovered/docs/MINFLOP_GPU_FUSED_CUDAGRAPH.md` |

Min-param spec-verify gameplay (consolidated): 53.8 fps no-fold / 67.6 fps folded (2 GPUs),
same draft→verify caveat — `recovered/docs/DOOM_GAMEPLAY_REALTIME_CONSOLIDATED.md`.

### Browser / runtime / misc
| branch | what |
|---|---|
| `variants/browser-doom-aot-wasm-webgpu` | playable byte-exact Doom in the browser (wasm VM) with WebGPU transformer verify |
| `variants/browser-webgpu-speculative` | WebGPU draft + verify + rollback loop |
| `variants/doom-draftverify-consolidated` | one map of the whole draft→verify Doom thread |
| `variants/doom-source-abi-native-title` | whole title frame via source-ABI native path |
| `variants/generic-runtime-v5` | generic c4 transformer runtime v2–v5 |
| `variants/h264-on-c4` | H.264 decode on c4 |
| `variants/hf-release-doom-realtime-card` | HF release card for the Doom-realtime model |

### The 1096 golden (compiler-DSL VM)
Deleted from `minflop-canonical`; source on `hf-release-consolidated@dc59f9d6`
(state_dict `1c04c3fd`). Rebake patches for its six defects: `analysis/interp_vm1096/rebake/`.

## Other model variants (main line, docs on this branch)
| variant | what | doc |
|---|---|---|
| fp64-whole min-flop | 567 nonzero weights, each value one float64; fits Pythia-14M | `FP64_VS_FP32_AND_PYTHIA_FIT.md`, `CLEVER_FP64_BLOGSPEC_ALU.md` |
| fp32-limb min-flop | 4,719 weights, pure float32 datapath | `MINPARAM_FP32_LIMB_AUDIT.md`, `CLEVER_MINFLOP_FP32_RUNTIME.md` |
| fits-0.5B token pipeline (#923) | whole ISA, nibble tokens, ≤24 L/token; log-sink divide with host-supplied reciprocal | `FITS05B_*_REPORT.md`, `INTERP_FITS05B.md` |
| self-hosting (M5) | compiler compiles itself on the transformer, 20.93M steps | `TRANSPILER_M5_REPORT.md`, `SELFHOST_*.md` |
| fly connectome | VM controller embedded in FlyWire; fly plays Doom | `CONNECTOME_*_REPORT.md`, `FLY_*_REPORT.md`, `BROWSER_FLY_REPORT.md` |
| browser / WebGPU | wasm VM + WebGPU verify | `BROWSER_DOOM_REPORT.md`, `PLAYABLE_BROWSER_DOOM_REPORT.md`, `REALTIME_BROWSER_DOOM_REPORT.md`, `WEBGPU_*.md` |
| RL graft | RL on the grafted VM: protects but cannot repair | `GRAFT_RL_UPDATED_REPORT.md` |

## The Doom port (separate repo `c4_doom`, ~130 branches, no remote)
| lineage | branch | state |
|---|---|---|
| **build-your-own (canonical title build)** | `byod-build` | one command from official id source; title == gcc `2e883404` |
| transpiler C90 conformance | `fix-transpiler-d1-d2-d3`, `ctorture-to-100`, `task-c90-*`, `task-ct-*` | feeds byod-build |
| E1M5 DEMO1 gameplay byte-exact | `task-e1m5-extend-2366` (whole DEMO1, tics 1–5,027 modulo 5 UB pixels), `task-doom-gameplay-master`, `task-gameplay-frames` (150 frames) | NOT merged into byod-build |
| E1M1 playable / interactive | `task-playdoom-e1m1`, `task840-*`, `task896-*` | not merged |
| render folding / superinstructions | `render-setup-fold-2026-08-25`, `gameplay-render-super`, `task-render-*`, `task-fixedpoint-fold` | not merged |
| fps measurements | `sustained-gameplay-fps-2026-08-09`, `fps-neurality-curve-*`, `worst-case-tic-fps-*` | measurement records |

## Hugging Face release (`hf_release/`, staged, NOT pushed)
| HF repo | variant | gap |
|---|---|---|
| `c4-vm-minimal` | hand-built hidden-256 VM | — |
| `c4-vm-minparam-runtime` | d64 tensor-VM (not a transformers model) | — |
| `c4-vm-qwen2.5-0.5b` | stock 0.5B shape, base ISA, 8-bit; MUL/DIV/MOD via outside gadget | stale: the full-ISA exact-0.5B monolith (in-model DIV) is not released |
| `c4-vm-doom-realtime` | d3200 gameplay | card quotes 36.28 fps as measured: it is a projection; imports `c4_min._agent_sparsevm_qwen05b_fps`, missing on this branch |
| `c4-vm-gamelogic-realtime` | d3200 game logic | same import gap |
| not released | min-flop canonical, fp64-whole / fp32-limb, exact-0.5B monolith, fits-0.5B pipeline, 1096 golden | — |

All HF repos call `model.run_c(src)`, which compiles on the host and feeds bytecode; none ships a tokenizer, chat template or system-prompt format, and all import the full research tree (`c4_min/`, ~157K LOC) rather than being self-contained.
