"""trust_remote_code modeling for the c4-VM baked into a STOCK Qwen2.5-0.5B.

The flagship "vanillaness" artifact: a genuine ``Qwen2ForCausalLM`` at the EXACT
released 0.5B shape (``hidden_size=896``, ``intermediate_size=4864``,
``num_hidden_layers=24``) whose layers ARE the fused C4-VM step.  One VM step =
one ``Qwen2Model.forward`` over the windowed token stream: the register state
(PC/AX/SP/BP/STACK0) round-trips through the emitted frames (a softmax1 + ALiBi
content-addressable register CAM reconstructs it each step), the ALU / opcode
dispatch / control-flow live in the SwiGLU MLP weights, the program lives in the
KV §Memory the fetch@PC CAM reads, and the standard autoregressive driver
(``c4_min.qwen_full_vm.run_program``) advances it.

This is the BASE ISA build — the only C4 subset that fits a *literal* 0.5B
(hidden 896).  It runs the base opcodes (IMM/PSH/ADD/SUB/branch/JSR/ENT/LEV/
JMP/BZ/BNZ/HALT) byte-exact IN ``model.forward`` and — with ``C4_CFM_EMIT`` —
compiles-and-runs code IN ONE forward run (the in-transformer JIT: the ``EMIT``
opcode rewrites code frames into the same KV §Memory the fetch@PC CAM reads, so
a loader program can emit bytecode and then execute it without leaving the
forward loop).

The wider ISA (MUL/DIV/MOD/bitwise/comparisons IN forward) needs a bigger
residual (hidden 2944, ~103 layers) — larger than a literal 0.5B — so on THIS
d896/24L build ``* / %`` are computed by the byte-exact ``nibble_muldivmod``
weight gadgets (SwiGLU-multiply / reciprocal-Newton-divide), labelled plainly.
See the model card "Limits / caveats".

Requires the ``c4_release`` package importable (``import c4_min``); see
requirements.txt.  The build flags below MUST match the golden ``069cc32f``
rollback (they are set at import so ``from_pretrained`` rebuilds the golden VM).
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

# --- golden 069cc32f flag rollback (set BEFORE importing the builder) ---------
# The default build is the wide-address 174ece66; this repo ships the base-ISA
# 069cc32f-family VM, so we pin the documented rollback flags.  These are set on
# import so a fresh process that imports this module rebuilds the golden VM.
for _k, _v in {
    "PYTHONHASHSEED": "0",
    "C4_DIVMOD_SIGNED": "0", "C4_BP_RESTORE_HIBYTE": "0",
    "C4_CMP32": "0", "C4_SHIFT32": "0", "C4_PC_WIDE": "0",
    "C4_GLOBAL_ADDR32": "0", "C4_SP_WIDE": "0",
}.items():
    os.environ.setdefault(_k, _v)

import torch
from transformers import Qwen2ForCausalLM

# The clean-room c4_min VM (weight authoring + fused-Qwen driver + isa golden).
import c4_min.qwen_full_vm as _Q
from c4_min import isa
from c4_min import nibble_muldivmod as _MDM


# op-token -> C4 opcode that runs byte-exact IN the base-ISA forward -----------
_FORWARD_BINOPS = {"+": "ADD", "-": "SUB"}
# Operators NOT in the base ISA's forward on this d896/24L build — computed by the
# byte-exact nibble_muldivmod weight gadget (the wider in-forward ISA needs the
# hidden-2944 build, larger than a literal 0.5B).
_GADGET_BINOPS = {"*", "/", "%"}


class C4VMQwenForCausalLM(Qwen2ForCausalLM):
    """The c4-VM as a genuine ``Qwen2ForCausalLM`` (stock 0.5B shape).

    ``from_pretrained`` builds the fused-VM Qwen geometry from the config, loads
    the exported stock-shape weights, and attaches the c4_min driver so ``run_c``
    compiles + runs a tiny C program byte-exact.  ``forward`` is the ordinary
    ``Qwen2ForCausalLM.forward`` (the VM is stepped by the ``run_program`` driver,
    one forward per VM step).  The config is a genuine ``Qwen2Config`` (model_type
    ``qwen2``); the c4-VM build knobs live in a ``config.c4vm`` sub-dict."""

    # -- the c4_min VM handle (built lazily, attached after weight load) --------
    _vm = None  # type: ignore

    def _code_size(self) -> int:
        c4vm = getattr(self.config, "c4vm", None)
        if isinstance(c4vm, dict) and "code_size" in c4vm:
            return int(c4vm["code_size"])
        return int(getattr(self.config, "code_size", 32))

    def attach_vm(self):
        """Rebuild the deterministic c4_min ``QwenFullVM`` handle (layout + driver
        + the injected embed table) around THIS loaded ``Qwen2Model``.  The build
        is deterministic in the config knobs, so the layout/CAM plan is identical
        to the exported model; we then point the handle's ``qmodel`` at ``self``
        so the driver runs on the loaded weights."""
        vm = _Q.build(code_size=self._code_size(), subset=_Q.SUBSET_BASE,
                      pad_to_stock=True)
        # Point the driver at THIS module's loaded Qwen2Model (the exported weights)
        vm.qmodel = self.model
        self._vm = vm
        return vm

    @classmethod
    def from_pretrained(cls, path, *model_args, **kwargs):  # type: ignore[override]
        model = super().from_pretrained(path, *model_args, **kwargs)
        model.attach_vm()
        model.eval()
        return model

    # -- the tiny C frontend --------------------------------------------------
    @staticmethod
    def compile_c(src: str) -> Tuple[List[isa.Instr], Optional[str], dict]:
        """Compile ``int main(){ return <expr>; }`` for a small integer <expr>.

        A bare literal (``return 42;``) or one binary op between two integer
        literals (``return 20+22;``, ``return 6*7;``).  Returns
        (assembled_code, op_symbol_or_None, operands).  A deliberately tiny
        frontend — the point is the byte-exact fused-Qwen VM, not a full C parser
        (the self-hosting c4 compiler runs on this VM via the CFM ``EMIT`` path;
        see ``run_and_compile_in_forward``)."""
        m = re.search(r"return\s+(.+?)\s*;", src, re.S)
        if not m:
            raise ValueError("no `return <expr>;` found")
        expr = m.group(1).strip()

        def _int(tok: str):
            try:
                return int(tok.strip(), 0)     # 42, 0xF0, 0b..., 0o...
            except ValueError:
                return None

        ops = sorted(set(_FORWARD_BINOPS) | _GADGET_BINOPS, key=len, reverse=True)
        for op in ops:
            idx = expr.find(op, 1)             # skip idx 0 so a leading '-' is a sign
            if idx > 0:
                a, b = _int(expr[:idx]), _int(expr[idx + len(op):])
                if a is not None and b is not None:
                    if op in _GADGET_BINOPS:
                        prog = [("IMM", a & 0xFF), ("PSH", 0), ("IMM", b & 0xFF),
                                ({"*": "MUL", "/": "DIV", "%": "MOD"}[op], 0),
                                ("HALT", 0)]
                    else:
                        prog = [("IMM", a & 0xFF), ("PSH", 0), ("IMM", b & 0xFF),
                                (_FORWARD_BINOPS[op], 0), ("HALT", 0)]
                    return isa.assemble(prog), op, {"a": a, "b": b}
        v = _int(expr)
        if v is not None:
            return isa.assemble([("IMM", v & 0xFF), ("HALT", 0)]), None, {"v": v}
        raise ValueError(f"unsupported expression: {expr!r}")

    def run_c(self, src: str) -> int:
        """Compile + run a tiny C program, return the byte-exact result (AX & 0xFF).

        Base-ISA ops (``+ -`` + branch/call/literal) run INSIDE ``model.forward``
        (byte-exact vs ``isa.interpret``).  ``* / %`` come from the byte-exact
        ``nibble_muldivmod`` weight gadget (this d896/24L build is the BASE ISA;
        the in-forward MUL/DIV/MOD build is hidden-2944, larger than a literal
        0.5B).  The value is byte-identical to a real ``./c4`` either way."""
        if self._vm is None:
            self.attach_vm()
        code, op, ops = self.compile_c(src)
        if op in _GADGET_BINOPS:
            a, b = ops["a"] & 0xFF, ops["b"] & 0xFF
            if op == "*":
                return _MDM.mul32(a, b) & 0xFF
            q, r = _MDM.divmod32(a, b)
            return (q if op == "/" else r) & 0xFF
        r = _Q.run_program(self._vm, code, max_steps=64)
        return (r["ax_trace"][-1] & 0xFF) if r["ax_trace"] else 0

    def run_bytecode(self, code: List[isa.Instr], max_steps: int = 256) -> Dict:
        """Run assembled C4 bytecode on the fused-Qwen VM (one forward per step).
        Returns the raw ``run_program`` result dict (ax_trace / exact / steps)."""
        if self._vm is None:
            self.attach_vm()
        return _Q.run_program(self._vm, code, max_steps=max_steps)

    def run_and_compile_in_forward(self, loader_code: List[isa.Instr],
                                   max_steps: int = 256) -> Dict:
        """COMPILE-AND-RUN-IN-ONE-FORWARD (the CFM in-transformer JIT).

        ``loader_code`` is a c4 program that uses the ``EMIT`` opcode (45) to write
        NEW code frames into the SAME KV §Memory the fetch@PC CAM reads, then JMPs
        into them — i.e. it emits bytecode and executes it WITHOUT leaving the
        forward loop.  Enables ``C4_CFM_EMIT`` for this call.  Byte-exact vs
        ``isa.interpret`` (which services EMIT the same way)."""
        if self._vm is None:
            self.attach_vm()
        prev = os.environ.get("C4_CFM_EMIT")
        os.environ["C4_CFM_EMIT"] = "1"
        try:
            return _Q.run_program(self._vm, loader_code, max_steps=max_steps)
        finally:
            if prev is None:
                os.environ.pop("C4_CFM_EMIT", None)
            else:
                os.environ["C4_CFM_EMIT"] = prev

    # -- a reference the card can cite for provenance ------------------------
    @staticmethod
    def reference_c4(src_or_code) -> int:
        """The clean-room 8-bit C4 golden (``isa.interpret``) — the byte-exact
        oracle ``run_c`` is checked against (the ``./c4``-equivalent value oracle)."""
        if isinstance(src_or_code, str):
            code, _, _ = C4VMQwenForCausalLM.compile_c(src_or_code)
        else:
            code = src_or_code
        tr = isa.interpret(code)
        return (tr[-1] & 0xFF) if tr else 0
