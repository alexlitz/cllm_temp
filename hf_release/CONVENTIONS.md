# HF release — conventions (all four version repos MUST follow this)

Goal: prepare each important model version as a self-contained HuggingFace **model repo directory** under
`hf_release/<slug>/`, plus a shared **Space** and shared **runtime package**, plus **staged push scripts**
(commands generated, NOT executed). Everything local; nothing is pushed by the agents.

## The four version slugs (build entry points)
1. `c4-vm-qwen2.5-0.5b`   — the c4-VM baked into stock **Qwen2.5-0.5B** (BASE ISA, d896/24L). Flagship "vanillaness":
   runs C, compile-and-run-in-one-forward. Golden state-dict `069cc32f` (CFM sibling `7d19cdc3`).
   Build: `c4_min.qwen_vanilla_vm.build(code_size, subset=SUBSET_BASE)` (genuine `Qwen2ForCausalLM`) — OR the
   `neural_vm`/`blogspec_model` golden builder if that is the authoritative 0.5B. VERIFY which produces `069cc32f`.
2. `c4-vm-doom-realtime`   — the **d3200/131L full-ISA vanilla Qwen** with gated render superinstructions +
   fp32-exact hier-split emit (byte-exact Doom **gameplay realtime**, 36–42fps 2-GPU). Weights are the vanilla
   full-ISA build; the fold ops (`C4_DOOM_RENDERFOLD`, opcodes 50-54) + `C4_HIER_BYTESPLIT` live in the modeling code.
   Build: `c4_min.qwen_vanilla_vm.build(code_size, subset=<FULL ISA>)` (see branch `doom-sparsevm-close`).
3. `c4-vm-minimal`         — the pedagogical hand-built VM (PureFFN/PureAttention/SoftMoEFFN, hidden 256, ~800
   nonzero weights). Updates the STALE `models/huggingface/` scaffold. Build: `c4_min.nibble_pure_forward` / blogspec minimal.
4. `c4-vm-minparam-runtime` — the **min-param CleverVM** (`examples/clever_vm_runtime.py`, d64). This is NOT a Qwen
   forward → ship as a **reference runtime repo** (`repo_type=model` is fine, but the card must say it's a tensor-VM
   interpreter, not a transformers model; no `AutoModel` claim). Include the runtime + a couple of programs.

## Per-repo directory layout (`hf_release/<slug>/`)
```
config.json              # native Qwen2 config (save_pretrained) OR custom config for minimal/CleverVM
configuration_c4vm.py    # ONLY if a custom config class is needed (minimal / CleverVM)
model.safetensors        # exported weights (fp32). Use safetensors, NOT .bin. Shard if >5GB.
modeling_c4vm.py         # trust_remote_code: the VM driver (system-prompt=bytecode -> autoregressive emit ->
                         #   register decode) + the SPARSE/performant forward. Must expose from_pretrained/generate-style API.
handler.py               # HF Inference Endpoint custom handler (EndpointHandler(__init__, __call__))
example.py               # minimal runnable: load repo, run a tiny C program (or Doom step) -> byte-exact output
requirements.txt         # pinned deps (torch, transformers==<the version that verifies byte-exact>, triton if used, safetensors)
README.md                # the model card (sections below) — YAML front-matter with tags/license/pipeline_tag
push.sh                  # staged commands (see below), NOT executed
.gitattributes           # safetensors as LFS
```

## Shared (once, at `hf_release/`)
- `c4vm_runtime/`  — the importable performant runtime (sparse gather / op-gather / megakernels / KV-cache) that the
  four `modeling_c4vm.py` files import. Single source of truth; no per-repo copies of the kernels.
- `space/`         — HF **Space** (Docker or Gradio, GPU). A live demo: pick a version, run C / step Doom, show byte-exact
  output + measured fps. `app.py` + `Dockerfile`/`requirements.txt` + `README.md` (Space card).
- `README.md`      — top-level index of the four repos + the Space, with the honest-caveats block.
- `push_all.sh`    — master staged push script calling each repo's `push.sh` + the Space.

## push.sh format (STAGED — generated, never run by agents)
```bash
#!/usr/bin/env bash
# Review, set HF_NAMESPACE, then run. Requires: pip install -U huggingface_hub; hf auth login
set -euo pipefail
: "${HF_NAMESPACE:?set to your HF user/org, e.g. export HF_NAMESPACE=youruser}"
REPO="${HF_NAMESPACE}/<slug>"
hf repo create "$REPO" --repo-type model -y || true
hf upload "$REPO" . --repo-type model --exclude "push.sh" ".git*"
```
(Use the current `hf` CLI; if only `huggingface-cli` is available, provide that form too, commented.)

## Model-card sections (REQUIRED — every README.md). Keep it honest; do not overclaim.
1. **What it is** — one paragraph. The exact substrate (stock Qwen2.5-0.5B / d3200-131L vanilla Qwen / hidden-256 minimal / d64 tensor-VM).
2. **Byte-exact provenance** — the golden hash it matches, the verification (L∞=0 vs `./c4`), and against WHICH reference.
3. **How to run** — copy-paste: load + run a C program (byte-exact output), and for Doom the frame/fps demo.
4. **Performance (honest)** — the measured numbers WITH their operating-point caveats:
   - state per-step + fps, and whether fps is a **spec-decode / whole-frame-batch throughput** number (not single-step latency).
   - for Doom-realtime: say plainly it is **2-GPU, measured-per-step × measured-emit-count**, and that it is a
     **MODEL CHANGE (gated render superinstructions + re-baked fp32-exact emit)**, i.e. NOT a runtime optimization of the
     unchanged stock weights; the pure-unchanged-weights ceiling is ~0.0136fps.
   - do NOT write "Doom runs realtime on Qwen-0.5B" unqualified. The full Doom ISA needs the d3200/131L geometry (bigger than 0.5B);
     only the base ISA fits a literal 0.5B.
5. **Limits / caveats** — never-dense (sparse gather), fp32 byte-exactness, the transformers version pin, min-param is not a Qwen forward.
6. **License / citation** — mit; cite the blog draft.

## Hard constraints for every agent
- BYTE-EXACT: verify the exported weights reproduce the golden hash / L∞=0 decode BEFORE writing the card's claims.
- Golden `e50521f3`/`174ece66`/`069cc32f` MUST stay byte-identical — export is READ-ONLY of the built model; do NOT modify build-path files.
- Work only under `hf_release/` (+ read the build code). COMMIT to git early/often (rate-limits truncate). No push.
- Pin `transformers` to the version that verifies byte-exact (the vanilla-loop path had a 4.57 fetch/decode drift — state the working pin).
- PYTHONHASHSEED=0. Lean sparse-resident load (dense d3200/131L = 10.8B = OOM). ≤2 model-loading agents concurrent.
