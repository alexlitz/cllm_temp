"""HF Inference Endpoint custom handler for the d3200/131L FULL-ISA Doom-realtime
c4-VM (loaded LEAN from the COO export).

Request body (any of):
    {"inputs": "renderfold"}     -> probe the render-fold macro-op guards (byte-exact)
    {"inputs": "hiersplit"}      -> the fp32-exact narrow-emit guard (L-inf=0)
    {"inputs": "dispatch"}       -> the weight-guarded dispatcher, BOTH regimes L-inf=0
    {"inputs": "fps"}            -> the MEASURED gameplay per-step / fps
    {"inputs": "all"} (default)  -> all of the above + an overall byte_exact flag

Response: a dict with the guard decisions / measured cost and ``byte_exact``.

The handler never densifies the 43 GB model -- it runs the self-contained lean
weight-guarded gates (valid on any weights, fast on these).
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from modeling_c4vm import C4VMDoomForCausalLM  # noqa: E402


class EndpointHandler:
    def __init__(self, path: str = ""):
        self.model = C4VMDoomForCausalLM.from_pretrained(path or HERE)

    def _dispatch_both(self) -> Dict[str, Any]:
        from c4vm_runtime import GuardedFFNDispatcher, dense_swiglu
        from c4vm_runtime.weights_fixtures import c4_emit_block_hier, normal_qwen_block
        disp = GuardedFFNDispatcher()
        out = {}
        for label, fx in (("c4vm", c4_emit_block_hier), ("normal_qwen", normal_qwen_block)):
            x, G, U, D = fx()
            y, _ = disp.run(x, G, U, D, verify=True)
            out[label] = float((y - dense_swiglu(x, G, U, D)).abs().max())
        return out

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        inp = data.get("inputs", data)
        cmd = (inp.get("cmd") if isinstance(inp, dict) else str(inp)).strip().lower()
        m = self.model
        if cmd == "renderfold":
            r = m.verify_renderfold()
            return {"renderfold": r, "byte_exact": bool(r.get("ok"))}
        if cmd == "hiersplit":
            r = m.verify_hiersplit()
            return {"hiersplit": r, "byte_exact": bool(r.get("verified_linf") == 0.0)}
        if cmd == "dispatch":
            d = self._dispatch_both()
            return {"dispatch_linf": d, "byte_exact": all(v == 0.0 for v in d.values())}
        if cmd == "fps":
            return {"gameplay": m.gameplay_frame_cost()}
        # default: all
        rf = m.verify_renderfold(); hs = m.verify_hiersplit(); d = self._dispatch_both()
        be = (hs.get("verified_linf") == 0.0) and all(v == 0.0 for v in d.values())
        return {
            "renderfold": rf,
            "hiersplit": hs,
            "dispatch_linf": d,
            "gameplay": m.gameplay_frame_cost(),
            "byte_exact": bool(be),
        }
