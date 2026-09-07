"""HF Inference Endpoint custom handler for the d3200/136L NATIVE-efficient
game-logic-realtime c4-VM (loaded LEAN from the COO export).

Request body (any of):
    {"inputs": "weightagnostic"}  -> the conditional-only weight-agnostic proof
                                     (BOTH c4-VM + random-weight regimes, L-inf=0)
    {"inputs": "fps"}             -> the MEASURED conditional-only game-logic per-emit / fps
    {"inputs": "all"} (default)   -> both of the above + an overall byte_exact flag

Response: a dict with the guard/lever decisions + measured cost and ``byte_exact``.

The handler never densifies the ~40 GB model -- it runs the self-contained lean
conditional-only gates (valid on any weights, fast on these).
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from modeling_c4vm import C4VMGameLogicForCausalLM  # noqa: E402


class EndpointHandler:
    def __init__(self, path: str = ""):
        self.model = C4VMGameLogicForCausalLM.from_pretrained(path or HERE)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        inp = data.get("inputs", data)
        cmd = (inp.get("cmd") if isinstance(inp, dict) else str(inp)).strip().lower()
        m = self.model
        if cmd == "weightagnostic":
            r = m.verify_weight_agnostic()
            return {"weight_agnostic": r, "byte_exact": bool(r.get("ok"))}
        if cmd == "fps":
            return {"gamelogic": m.gamelogic_frame_cost()}
        # default: all
        wa = m.verify_weight_agnostic()
        return {
            "weight_agnostic": wa,
            "gamelogic": m.gamelogic_frame_cost(),
            "byte_exact": bool(wa.get("ok")),
        }
