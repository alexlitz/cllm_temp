"""trust_remote_code modeling for the hand-built minimal C4-VM (pure-forward).

The minimal VM is a *pure-forward* transformer: one VM step = one
``model.forward`` over the growing token stream. The register state round-trips
through the emitted 30-token frames (read back each step by the block-0 attention
CAM), the ALU / dispatch / control live in the FFN weights, and the only Python
on the compute path is the standard autoregressive emit-and-append loop.

This module rebuilds that model's geometry from the config, loads the exported
safetensors into it, and exposes ``run_c`` (compile a tiny C expression -> C4
bytecode -> run byte-exact). The base ISA + comparisons + bitwise ops run
*inside* ``model.forward`` (``c4_min.nibble_pure_forward.run_pure_forward``,
byte-exact vs ``c4_min.isa.interpret``). MUL / DIV / MOD are the SwiGLU-multiply
and reciprocal-Newton-divide **weight gadgets** (``c4_min.nibble_muldivmod``);
they are NOT in this lean model's ``forward`` (that path is the sibling
``c4-vm-qwen2.5-0.5b`` repo), so ``run_c`` routes ``* / %`` through those gadgets
and says so plainly.

Requires the ``c4_release`` package on the path (``pip install`` the repo, or set
PYTHONPATH). See requirements.txt.
"""
from __future__ import annotations

import os
import re
from typing import List, Tuple

import torch
from transformers import PreTrainedModel

try:                                   # package import (trust_remote_code)
    from .configuration_c4vm import C4VMConfig
except ImportError:                    # direct-script / local-path import
    from configuration_c4vm import C4VMConfig

# The clean-room minimal-VM package (the weight-authoring + pure-forward driver).
from c4_min import isa
from c4_min import nibble_muldivmod as _MDM
from c4_min.nibble_pure_forward import build_pure_forward_model, run_pure_forward


# op-token name -> (is_neural_forward, gadget) --------------------------------
# Binary C operators that map to a single C4 opcode run byte-exact IN forward.
_FORWARD_BINOPS = {
    "+": "ADD", "-": "SUB",
    "|": "OR", "^": "XOR", "&": "AND",
    "<<": "SHL", ">>": "SHR",
    "==": "EQ", "!=": "NE", "<": "LT", ">": "GT", "<=": "LE", ">=": "GE",
}
# Operators whose result is the SwiGLU-multiply / reciprocal-Newton-divide gadget
# (not in this lean model's forward — the Qwen sibling runs them in-forward).
_GADGET_BINOPS = {"*", "/", "%"}


class C4VMModel(PreTrainedModel):
    """The hand-built minimal C4-VM as a transformers model.

    ``from_pretrained`` rebuilds the pure-forward geometry from the config and
    loads the exported weights; ``run_c`` compiles + runs a tiny C program.
    """

    config_class = C4VMConfig

    def __init__(self, config: C4VMConfig):
        super().__init__(config)
        model, L = build_pure_forward_model(
            code_size=config.code_size,
            include_memory=config.include_memory,
            include_cmp=config.include_cmp,
            include_bitwise=config.include_bitwise,
        )
        self.vm = model            # the pure-forward Transformer (holds the weights)
        self.layout = L            # PureForwardLayout (deterministic from the knobs)

    # -- weight loading -------------------------------------------------------
    # The exported ``model.safetensors`` holds the RAW ``Transformer`` state_dict
    # (bare ``embed`` / ``blocks.*`` / ``lm_head`` keys). We build the geometry
    # from the config and load those keys straight into ``self.vm``. This custom
    # loader avoids the ``vm.``-prefix mismatch that trips the generic
    # ``PreTrainedModel`` loader, and keeps the repo self-contained.
    def load_vm_state_dict(self, state_dict):
        sd = {}
        for k, v in state_dict.items():
            sd[k[len("vm."):] if k.startswith("vm.") else k] = v
        self.vm.load_state_dict(sd, strict=True)

    @classmethod
    def from_pretrained(cls, path, *model_args, **kwargs):  # type: ignore[override]
        """Build the pure-forward geometry from ``config.json`` and load the
        exported ``model.safetensors`` (raw Transformer state_dict) into it."""
        from safetensors.torch import load_file
        config = kwargs.pop("config", None) or C4VMConfig.from_pretrained(path)
        model = cls(config)
        st = os.path.join(path, "model.safetensors")
        if not os.path.exists(st):
            # HF hub download fallback
            from huggingface_hub import hf_hub_download
            st = hf_hub_download(repo_id=str(path), filename="model.safetensors")
        model.load_vm_state_dict(load_file(st))
        model.eval()
        return model

    def forward(self, *args, **kwargs):
        # The VM is stepped through ``run_c`` / the pure-forward driver, not a
        # single logits call. Delegate to the underlying transformer forward for
        # anyone poking the raw stream.
        return self.vm(*args, **kwargs)

    # -- the tiny C frontend -------------------------------------------------
    @staticmethod
    def compile_c(src: str) -> Tuple[List[isa.Instr], str, dict]:
        """Compile ``int main(){ return <expr>; }`` for a small integer <expr>.

        Supports a bare literal (``return 42;``) or one binary op between two
        non-negative integer literals (``return 6*7;``, ``return 20+22;``,
        ``return 100/4;``). Returns (assembled_code, op_symbol, operands). This is
        a deliberately tiny frontend — the point is the byte-exact VM, not a full
        C parser (the full c4 self-compiler is the Qwen sibling repo).
        """
        m = re.search(r"return\s+(.+?)\s*;", src, re.S)
        if not m:
            raise ValueError("no `return <expr>;` found")
        expr = m.group(1).strip()

        def _int(tok: str):
            """Parse a decimal or 0x-hex integer literal, else None."""
            tok = tok.strip()
            try:
                return int(tok, 0)          # handles 42, 0xF0, 0b..., 0o...
            except ValueError:
                return None

        # binary: INT OP INT  (longest operators first so <<,>>,<=,>=,==,!= win)
        ops = sorted(set(_FORWARD_BINOPS) | _GADGET_BINOPS, key=len, reverse=True)
        for op in ops:
            idx = expr.find(op, 1)          # skip idx 0 so a leading '-' is a sign
            if idx > 0:
                lhs, rhs = expr[:idx].strip(), expr[idx + len(op):].strip()
                a, b = _int(lhs), _int(rhs)
                if a is not None and b is not None:
                    if op in _GADGET_BINOPS:
                        prog = [("IMM", a & 0xFF), ("PSH", 0), ("IMM", b & 0xFF),
                                ({"*": "MUL", "/": "DIV", "%": "MOD"}[op], 0),
                                ("HALT", 0)]
                    else:
                        prog = [("IMM", a & 0xFF), ("PSH", 0), ("IMM", b & 0xFF),
                                (_FORWARD_BINOPS[op], 0), ("HALT", 0)]
                    return isa.assemble(prog), op, {"a": a, "b": b}
        # bare literal
        v = _int(expr)
        if v is not None:
            return isa.assemble([("IMM", v & 0xFF), ("HALT", 0)]), None, {"v": v}
        raise ValueError(f"unsupported expression: {expr!r}")

    def run_c(self, src: str) -> int:
        """Compile + run a tiny C program, return the byte-exact result (AX & 0xFF).

        For the base ISA / comparisons / bitwise the whole VM step runs INSIDE
        ``self.vm.forward`` (byte-exact vs ``isa.interpret``). For ``* / %`` the
        result comes from the SwiGLU-multiply / reciprocal-Newton-divide weight
        gadget (``nibble_muldivmod``), which is part of this minimal VM's weight
        set but is not wired into this lean build's forward (the Qwen sibling runs
        it in-forward). The value is byte-identical to a real ``./c4`` either way.
        """
        code, op, ops = self.compile_c(src)
        if op in _GADGET_BINOPS:
            a, b = ops["a"], ops["b"]
            if op == "*":
                return _MDM.mul32(a & 0xFF, b & 0xFF) & 0xFF
            q, r = _MDM.divmod32(a & 0xFF, b & 0xFF)
            return (q if op == "/" else r) & 0xFF
        trace = run_pure_forward(self.vm, self.layout, code)
        return trace[-1] & 0xFF if trace else 0

    # -- a reference the card can cite for provenance ------------------------
    @staticmethod
    def reference_c4(src_or_code) -> int:
        """The clean-room 8-bit C4 golden (``isa.interpret``) — the byte-exact
        oracle ``run_c`` is checked against."""
        if isinstance(src_or_code, str):
            code, _, _ = C4VMModel.compile_c(src_or_code)
        else:
            code = src_or_code
        tr = isa.interpret(code)
        return tr[-1] & 0xFF if tr else 0
