#!/usr/bin/env python3
"""Export the c4-VM baked into a STOCK Qwen2.5-0.5B (BASE ISA, d896/24L).

READ-ONLY of the built model: this script only *reads* the ``Qwen2ForCausalLM``
produced by ``c4_min.qwen_full_vm.build(SUBSET_BASE, pad_to_stock=True)`` and
serialises it with the native ``save_pretrained`` (config.json +
model.safetensors, fp32).  It does NOT touch any build-path file.

The build MUST run under the golden ``069cc32f`` flag rollback so the underlying
VM weights match the golden state-dict fingerprint:

    PYTHONHASHSEED=0 OMP_NUM_THREADS=4 \
      C4_DIVMOD_SIGNED=0 C4_BP_RESTORE_HIBYTE=0 \
      C4_CMP32=0 C4_SHIFT32=0 C4_PC_WIDE=0 C4_GLOBAL_ADDR32=0 C4_SP_WIDE=0 \
      PYTHONPATH=/path/to/c4_release/c4_release \
      python hf_release/c4-vm-qwen2.5-0.5b/export_weights.py

The exported artifact is loaded back into a fresh ``Qwen2ForCausalLM`` and
verified byte-exact vs ``c4_min.isa.interpret`` before the card claims anything
(see ``example.py``).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))

# The four build knobs of the flagship: BASE ISA, stock 0.5B shape.
CODE_SIZE = 32          # the golden-fingerprint code_size (matches 069cc32f build)
SUBSET_NAME = "base"    # SUBSET_BASE — the base ISA that fits a literal 0.5B


def _wrap_causal_lm(vm):
    """Wrap the built ``Qwen2Model`` VM in a genuine ``Qwen2ForCausalLM`` whose
    ``lm_head`` is the VM's byte/nibble emission head (``vm.embed`` transposed is
    NOT the head — the VM drives outputs via the driver overlay, so the LM head is
    the identity-into-vocab emission table the driver reads).  We build a stock
    ``Qwen2ForCausalLM`` at the SAME config and copy the VM model + a zeroed
    lm_head; the driver (run_program) feeds ``inputs_embeds`` and reads the
    residual bands, so the lm_head is vestigial for the VM path but present so the
    repo is a genuine ``Qwen2ForCausalLM`` that ``save_pretrained`` round-trips."""
    from transformers.models.qwen2 import Qwen2ForCausalLM
    cfg = vm.qmodel.config
    lm = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
    with torch.no_grad():
        lm.model.load_state_dict(vm.qmodel.state_dict(), strict=True)
        # lm_head is vestigial for the driver path (outputs are decoded from the
        # residual bands by run_program).  Zero it so the state_dict reflects the
        # actual sparse working model.
        lm.lm_head.weight.zero_()
    return lm


def build_vm():
    import c4_min.qwen_full_vm as Q
    vm = Q.build(code_size=CODE_SIZE, subset=Q.SUBSET_BASE, pad_to_stock=True)
    return Q, vm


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
    Q, vm = build_vm()
    lm = _wrap_causal_lm(vm)

    # native save_pretrained -> config.json + model.safetensors (fp32, sharded if >5GB)
    lm.save_pretrained(HERE, safe_serialization=True, max_shard_size="5GB")

    sd = lm.state_dict()
    tot, nz, uniq = weight_stats(sd)

    # augment the native config.json with the VM provenance knobs (informational)
    cfg_path = os.path.join(HERE, "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    cfg["auto_map"] = {
        "AutoModelForCausalLM": "modeling_c4vm.C4VMQwenForCausalLM",
    }
    cfg["c4vm"] = {
        "subset": SUBSET_NAME,
        "code_size": CODE_SIZE,
        "hidden_size": int(vm.hidden_size),
        "num_hidden_layers": int(vm.n_layers),
        "vm_stored_blocks": int(len(vm.block_names)),
        "golden_state_dict_fingerprint": "069cc32f",
        "total_params": int(tot),
        "nonzero_params": int(nz),
        "unique_nonzero_values": int(uniq),
        "flags_rollback": [
            "C4_DIVMOD_SIGNED=0", "C4_BP_RESTORE_HIBYTE=0",
            "C4_CMP32=0", "C4_SHIFT32=0", "C4_PC_WIDE=0",
            "C4_GLOBAL_ADDR32=0", "C4_SP_WIDE=0",
        ],
    }
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    files = sorted(fn for fn in os.listdir(HERE) if fn.endswith(".safetensors"))
    total_size = sum(os.path.getsize(os.path.join(HERE, fn)) for fn in files)
    print(f"exported {files}  ({total_size/1e6:.2f} MB total)")
    print(f"geometry: hidden={vm.hidden_size} layers={vm.n_layers} "
          f"vm_blocks={len(vm.block_names)} vocab={vm.qmodel.config.vocab_size}")
    print(f"census:   total={tot}  nonzero={nz}  unique_nonzero={uniq}")
    print("wrote config.json (+ c4vm provenance)")


if __name__ == "__main__":
    main()
