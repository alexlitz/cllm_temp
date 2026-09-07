#!/usr/bin/env python3
"""Export the hand-built minimal C4-VM (pure-forward) to safetensors + config.

READ-ONLY of the built model: this script only *reads* the state_dict produced
by ``c4_min.nibble_pure_forward.build_pure_forward_model`` and serialises it. It
does NOT touch any build-path file. Run from the repo root with the c4_release
package importable:

    PYTHONHASHSEED=0 PYTHONPATH=/path/to/c4_release/c4_release \
        python hf_release/c4-vm-minimal/export_weights.py

The exported artifact is loaded back (into a fresh build of the SAME geometry)
and verified byte-exact vs ``c4_min.isa.interpret`` before the card claims
anything (see ``example.py``).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))

# The exported minimal-VM configuration. These four knobs FULLY determine the
# layout (PureForwardLayout is deterministic in them), so the repo config only
# needs to carry them + the derived geometry for the card.
CONFIG = dict(
    code_size=16,
    include_memory=False,
    include_cmp=True,
    include_bitwise=True,
)


def build():
    from c4_min.nibble_pure_forward import build_pure_forward_model
    model, L = build_pure_forward_model(
        code_size=CONFIG["code_size"],
        include_memory=CONFIG["include_memory"],
        include_cmp=CONFIG["include_cmp"],
        include_bitwise=CONFIG["include_bitwise"],
    )
    return model, L


def weight_stats(sd):
    tot = nz = 0
    uniq = set()
    for v in sd.values():
        a = v.detach().cpu().numpy().ravel()
        tot += a.size
        msk = a != 0.0
        nz += int(msk.sum())
        uniq.update(np.round(a[msk].astype(np.float64), 9).tolist())
    return tot, nz, len(uniq)


def main():
    torch.manual_seed(0)
    model, L = build()
    sd = model.state_dict()
    # contiguous fp32 tensors for safetensors
    out = {k: v.detach().cpu().to(torch.float32).contiguous() for k, v in sd.items()}
    st_path = os.path.join(HERE, "model.safetensors")
    save_file(out, st_path, metadata={"format": "pt"})

    tot, nz, uniq = weight_stats(sd)
    hidden = max(b.ffn.W_up.shape[0] for b in model.blocks)
    cfg = {
        "model_type": "c4vm",
        "architectures": ["C4VMModel"],
        "auto_map": {
            "AutoConfig": "configuration_c4vm.C4VMConfig",
            "AutoModel": "modeling_c4vm.C4VMModel",
        },
        # geometry (derived, for the card + rebuild sanity)
        "dim": int(L.D),
        "n_blocks": int(len(model.blocks)),
        "n_heads": int(model.blocks[0].attn.n_heads),
        "hidden": int(hidden),
        "vocab_size": int(model.vocab),
        "max_seq_len": int(model.max_seq_len),
        # the build knobs that fully determine the layout
        "code_size": CONFIG["code_size"],
        "include_memory": CONFIG["include_memory"],
        "include_cmp": CONFIG["include_cmp"],
        "include_bitwise": CONFIG["include_bitwise"],
        # measured weight census (NOT the idealised blog ~800)
        "total_params": int(tot),
        "nonzero_params": int(nz),
        "unique_nonzero_values": int(uniq),
        "torch_dtype": "float32",
    }
    with open(os.path.join(HERE, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    size = os.path.getsize(st_path)
    print(f"exported model.safetensors  ({size/1e6:.2f} MB, {size} bytes)")
    print(f"geometry: dim={L.D} n_blocks={len(model.blocks)} "
          f"n_heads={cfg['n_heads']} hidden={hidden} vocab={model.vocab}")
    print(f"census:   total={tot}  nonzero={nz}  unique_nonzero={uniq}")
    print("wrote config.json")


if __name__ == "__main__":
    main()
