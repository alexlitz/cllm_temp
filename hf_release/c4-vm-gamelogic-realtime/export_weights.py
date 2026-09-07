#!/usr/bin/env python3
"""Export the d3200/136L FULL-ISA **NATIVE-efficient** vanilla c4-VM as a SPARSE-COO
safetensors -- the genuine narrow ``Qwen2ForCausalLM`` that reaches Doom **game-logic**
realtime with CONDITIONAL-ONLY (weight-agnostic) optimizations.

READ-ONLY of the built model.  Same LEAN COO strategy as the ``c4-vm-doom-realtime``
sibling: the full-Doom-ISA vanilla ``Qwen2ForCausalLM`` is ~10.8 B dense-equiv params
(~40 GB fp32) -- densifying it OOMs the box and stores ~99.997 % zeros -- so this
export NEVER materialises the dense model.  It reconstructs the per-layer FFN specs
LEAN (via ``_lean_ffn_specs`` -- the SAME ``ffn_blocks`` assembly ``qwen_vanilla_vm.build``
performs, without allocating a single dense ``[inter, hidden]`` tensor) and serialises
only the FFN non-zeros as COO (indices + values), plus the config geometry.

  dense   : ~10.8 B params  -> ~40 GB fp32          (impractical / OOM)
  COO     : ~296 k FFN nnz  -> ~3.6 MB              (this artifact)

DIFFERENCE FROM ``c4-vm-doom-realtime``
--------------------------------------
The doom-realtime sibling reaches gameplay realtime with TWO GATED model-extensions
(render superinstruction fold opcodes 50-54 + a flag-gated ``C4_HIER_BYTESPLIT`` re-baked
emit).  THIS build instead makes the fp32-EXACT **hierarchical byte-split emit the NATIVE
default** (``hier_bytesplit_enabled() == True`` with NO flag), so the model IS efficient
with no flags -- and then reaches game-logic realtime using ONLY conditional /
weight-agnostic optimizations (op-gather / per-op-depth, activation-sparsity one-hot-down,
sparse COO input-column gather -- NO render fold, NO gated emit flag).  Every one of those
levers degenerates to the correct dense forward on ANY weights (proven L-inf=0 on random
weights), so the exported weights are the plain vanilla NATIVE-hier full-ISA build.

Because ``hier_bytesplit_enabled()`` is native ON, the emit adds 5 carry lanes -> the
geometry is **d3200 / 136 layers** (vs the doom-realtime sibling's 131L).

Run (LEAN, no dense model, no GPU needed) against the native-efficient build code
(branch ``doom-native-efficient-qwen``):

    PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
      PYTHONPATH=/path/to/doom-native-efficient-qwen/checkout/c4_release \
      python hf_release/c4-vm-gamelogic-realtime/export_weights.py

``modeling_c4vm.py`` rebuilds the deterministic vanilla Qwen geometry from ``config.json``
and scatters these COO non-zeros back into the (lean) FFN projections -- byte-identical
to a fresh NATIVE-hier ``qwen_vanilla_vm.build(code_size=24, subset=SUBSET_FULL)``.  The
attention CAMs + embed/lm_head tables are *structural* (deterministic in the config
knobs) and rebuilt by ``qwen_vanilla_vm.build`` at load; their tiny fixed non-zero census
is recorded in ``config.json`` (informational).  Golden ``e50521f3`` / ``174ece66``
flag-OFF byte-identical (the native-hier emit is an emit-construction choice, not a
correctness flag).
"""
from __future__ import annotations

import json
import os
import sys

import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))

CODE_SIZE = 24            # FULL-ISA game-logic build -> hidden 3200 / 136 layers (hier native)
SUBSET_NAME = "full"


def _lean_specs():
    """Reconstruct the NATIVE-hier vanilla VM's per-layer FFN specs + geometry WITHOUT
    ever building the dense (~10.8 B) Qwen2ForCausalLM.  Uses the harness'
    ``_lean_ffn_specs`` (the authoritative LEAN reconstruction) if importable, else
    re-derives the same ``ffn_blocks`` assembly inline.  Requires
    ``hier_bytesplit_enabled() == True`` (the NATIVE default of the
    ``doom-native-efficient-qwen`` build)."""
    import c4_min.qwen_vanilla_vm as VV
    if not VV.hier_bytesplit_enabled():
        raise RuntimeError(
            "hier_bytesplit_enabled() is False -- this repo is the NATIVE-hier build. "
            "Export against the doom-native-efficient-qwen checkout (where hier is the "
            "default) and do NOT set C4_HIER_BYTESPLIT=0.")
    try:
        from c4_min._agent_sparsevm_qwen05b_fps import _lean_ffn_specs
        ffn_blocks, hidden, inter, dim, L = _lean_ffn_specs(VV.SUBSET_FULL, CODE_SIZE)
        return VV, ffn_blocks, hidden, inter, dim, L
    except Exception:
        # inline fallback mirroring build()'s ffn_blocks assembly (native hier)
        VL = VV.VanillaLayout(CODE_SIZE, VV.SUBSET_FULL)
        L = VL.L
        dim = VL.D_used + 1
        compute_specs = VV._block_specs(L, CODE_SIZE, VV.SUBSET_FULL,
                                        efficient_alu=VV.SUBSET_FULL.muldiv)
        from c4_min.nibble_vm import _empty_spec
        read_ffn = [("ingest-slotdecode", VV.compile_ingest_slotdecode(VL, dim)),
                    ("reg-of-nib", VV.compile_reg_of_nib(VL, dim))]
        # NATIVE hierarchical byte-split emit (default ON on this build)
        out_split = [("hier-byte-split", VV.compile_byte_split(VL, dim)),
                     ("hier-nibble-split", VV.compile_nibble_split(VL, dim))]
        if VV.SUBSET_FULL.muldiv:
            out_split.append(("ax-muldiv-override", VV.compile_ax_muldiv_override(VL, dim)))
        emit_ffn = [("slot-onehot", VV.compile_slot_onehot(VL, dim)),
                    ("emit-select", VV.compile_emit_select(VL, dim))]
        ffn_blocks = list(read_ffn)
        ffn_blocks.append(("read-cam-passthrough", _empty_spec(dim, 1)))
        ffn_blocks += compute_specs + out_split + emit_ffn
        arch = VV.QWEN2_5_ARCH
        inter = max(int(s["W_up"].shape[0]) for _, s in ffn_blocks)
        inter = max(inter, arch.num_attention_heads * arch.head_dim, 8)
        hidden = arch.hidden_for(VL.D_used + 1)
        return VV, ffn_blocks, hidden, inter, dim, L


def _coo_ffn(ffn_blocks, hidden, inter, L):
    """Per-layer COO of gate<-W_up, up<-W_gate, down<-W_down (+ folded biases on the
    ONE lane), the SAME mapping ``qwen_mlp_ops._bake_ffn`` uses.  Returns a flat dict
    of safetensors-serialisable tensors + the census."""
    tensors = {}
    nnz = 0
    uniq = set()

    def coo(W, bias, name):
        nonlocal nnz
        nz = W.nonzero(as_tuple=False)
        rows = nz[:, 0].tolist()
        cols = nz[:, 1].tolist()
        vals = W[nz[:, 0], nz[:, 1]].tolist()
        if bias is not None:
            for r in bias.nonzero(as_tuple=False).flatten().tolist():
                rows.append(int(r)); cols.append(int(L.ONE)); vals.append(float(bias[r]))
        idx = torch.tensor([rows, cols], dtype=torch.int32) if rows else torch.zeros(2, 0, dtype=torch.int32)
        v = torch.tensor(vals, dtype=torch.float32) if rows else torch.zeros(0, dtype=torch.float32)
        tensors[f"{name}.idx"] = idx
        tensors[f"{name}.val"] = v
        nnz += v.numel()
        uniq.update(round(float(x), 9) for x in vals)

    for i, (_, spec) in enumerate(ffn_blocks):
        coo(spec["W_up"], spec.get("b_up"), f"layers.{i}.gate_proj")    # gate<-W_up
        coo(spec["W_gate"], spec.get("b_gate"), f"layers.{i}.up_proj")  # up<-W_gate
        coo(spec["W_down"], None, f"layers.{i}.down_proj")              # down [hidden, inter]
    return tensors, nnz, len(uniq)


def main():
    torch.manual_seed(0)
    VV, ffn_blocks, hidden, inter, dim, L = _lean_specs()
    n_layers = len(ffn_blocks)

    tensors, nnz, uniq = _coo_ffn(ffn_blocks, hidden, inter, L)

    meta = {
        "format": "c4vm-coo-ffn-v1",
        "hidden_size": str(hidden),
        "intermediate_size": str(inter),
        "num_hidden_layers": str(n_layers),
        "one_lane": str(int(L.ONE)),
        "ffn_nnz": str(nnz),
        "hier_native": "1",
    }
    out = os.path.join(HERE, "model_coo.safetensors")
    save_file(tensors, out, metadata=meta)

    # dense-equivalent census (informational; NEVER materialised)
    head_dim = VV.QWEN2_5_ARCH.head_dim
    nh = VV.QWEN2_5_ARCH.num_attention_heads
    nkv = VV.QWEN2_5_ARCH.num_key_value_heads
    V = 267
    per_layer = (hidden * nh * head_dim + 2 * hidden * nkv * head_dim + nh * head_dim * hidden
                 + 3 * hidden * inter + 2 * hidden)
    dense_total = per_layer * n_layers + 2 * V * hidden + hidden

    cfg = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 32768,
        "vocab_size": V,
        "tie_word_embeddings": False,
        "use_cache": False,
        "dtype": "float32",
        "transformers_version": "4.57.6",
        "auto_map": {"AutoModelForCausalLM": "modeling_c4vm.C4VMGameLogicForCausalLM"},
        "c4vm": {
            "subset": SUBSET_NAME,
            "code_size": CODE_SIZE,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": n_layers,
            "hier_native": True,
            "weight_format": "sparse-coo-ffn (model_coo.safetensors)",
            "dense_equiv_params": int(dense_total),
            "dense_equiv_fp32_gb": round(dense_total * 4 / 1e9, 2),
            "ffn_nonzero_params": int(nnz),
            "ffn_unique_nonzero_values": int(uniq),
            "golden_state_dict_fingerprint_flagoff": "e50521f3 / 174ece66",
            "conditional_only_levers": ["op-gather / per-op-depth",
                                        "activation-sparsity one-hot-down",
                                        "sparse COO input-column gather"],
            "weight_agnostic": True,
            "note": ("weights are the plain vanilla NATIVE-hier full-ISA build; the "
                     "game-logic realtime uses ONLY conditional / weight-agnostic "
                     "optimizations (proven L-inf=0 degeneracy on random weights) -- "
                     "NO render fold, NO gated emit flag.  Render is OFFLOADED to the "
                     "native-macro title path (this repo is GAME-LOGIC realtime)."),
        },
    }
    with open(os.path.join(HERE, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    sz = os.path.getsize(out)
    print(f"exported model_coo.safetensors  ({sz/1e6:.2f} MB, {len(tensors)} tensors)")
    print(f"geometry: hidden={hidden} intermediate={inter} layers={n_layers} vocab={V}  (hier native)")
    print(f"dense-equiv: {dense_total:,} params (~{dense_total/1e9:.2f}B) = "
          f"{dense_total*4/1e9:.1f} GB fp32  [NEVER materialised]")
    print(f"FFN COO census: nnz={nnz:,}  unique_nonzero={uniq}")
    print("wrote config.json (+ c4vm provenance)")


if __name__ == "__main__":
    main()
