"""HF Inference Endpoint custom handler for the stock-0.5B c4-VM.

Request body:
    {"inputs": "int main(){ return 6*7; }"}
    {"inputs": {"c": "int main(){ return 6*7; }"}}

Response:
    {"result": 42, "golden": 42, "byte_exact": true, "path": "gadget"|"forward"}

``path`` reports whether the result came from ``model.forward`` (base ISA:
``+ -`` + branch / call / literal) or the ``nibble_muldivmod`` weight gadget
(``* / %`` — not in this d896/24L base build's forward).  ``byte_exact`` is the
result matching the clean-room 8-bit C4 golden (``c4_min.isa.interpret``).
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from modeling_c4vm import C4VMQwenForCausalLM, _GADGET_BINOPS  # noqa: E402


class EndpointHandler:
    def __init__(self, path: str = ""):
        self.model = C4VMQwenForCausalLM.from_pretrained(path or HERE)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        inp = data.get("inputs", data)
        src = inp["c"] if isinstance(inp, dict) else str(inp)
        _, op, _ = self.model.compile_c(src)
        result = self.model.run_c(src)
        golden = self.model.reference_c4(src)
        return {
            "result": int(result),
            "golden": int(golden),
            "byte_exact": bool(result == golden),
            "path": "gadget" if op in _GADGET_BINOPS else "forward",
        }
