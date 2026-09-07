#!/usr/bin/env python3
"""integration_example.py -- the copy-paste interface a ``modeling_c4vm.py`` uses to
get the guarded fast paths from ``c4vm_runtime``.

The four HF release repos each ship a ``modeling_c4vm.py`` (trust_remote_code) whose
forward is a stack of SwiGLU FFN blocks (the c4-VM baked into a Qwen2 MLP:
``gate_proj <- W_up`` the silu guard, ``up_proj <- W_gate`` the linear write,
``down_proj <- W_down``).  To accelerate that forward WITHOUT any model-specific
flag, the modeling file wraps each MLP block's forward with the guarded dispatcher:
the guard proves byte-exactness at runtime and takes the fast path only if it holds,
else the correct dense forward runs.  This is byte-exact on the c4-VM weights AND
valid (correct) on stock Qwen-0.5B weights.

This file is a RUNNABLE demonstration of that wiring on a tiny nn.Module that mimics
the Qwen2 MLP interface, so a modeling author can copy the pattern.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONHASHSEED", "0")

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_HF = os.path.dirname(_HERE)
_REPO = os.path.dirname(_HF)
for _p in (_HF, _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from c4vm_runtime import GuardedFFNDispatcher, dense_swiglu


# ---- the pattern a modeling_c4vm.py adds ----------------------------------------
_DISPATCH = GuardedFFNDispatcher()      # one shared dispatcher for the whole model


def guarded_qwen_mlp_forward(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Drop-in replacement for a Qwen2 MLP block's forward:

        out = x + down_proj( silu(gate_proj(x)) * up_proj(x) )

    computed through the weight-guarded dispatcher.  ``mlp`` exposes the standard
    Qwen2MLP submodules (``gate_proj``, ``up_proj``, ``down_proj``, all bias-free
    nn.Linear).  Byte-exact to the un-guarded forward on ANY weights; fast on the
    sparse c4-VM weights.

    A modeling file wires it in by monkey-patching or subclassing::

        from c4vm_runtime.integration_example import guarded_qwen_mlp_forward
        for layer in model.model.layers:
            layer.mlp.forward = types.MethodType(
                lambda self, x: guarded_qwen_mlp_forward(self, x), layer.mlp)

    (or by calling ``guarded_qwen_mlp_forward`` directly inside a custom decoder
    layer forward).  ``verify=False`` in production; ``verify=True`` in tests.
    """
    # nn.Linear stores weight as [out,in]; the dispatcher wants G:[nH,H] (gate/silu),
    # U:[nH,H] (up/linear), D:[H,nH] (down).  Qwen2MLP: gate_proj/up_proj: [inter,H];
    # down_proj: [H,inter].  So G=gate_proj.weight, U=up_proj.weight, D=down_proj.weight.
    G = mlp.gate_proj.weight
    U = mlp.up_proj.weight
    D = mlp.down_proj.weight
    # x may be [.., H]; flatten leading dims for the dispatcher, restore after.
    shape = x.shape
    xf = x.reshape(-1, shape[-1])
    out, _log = _DISPATCH.run(xf, G, U, D, verify=False)
    return out.reshape(shape)


# ---- a tiny stand-in for the Qwen2 MLP so this file is runnable -----------------
class _TinyQwenMLP(nn.Module):
    def __init__(self, H, inter):
        super().__init__()
        self.gate_proj = nn.Linear(H, inter, bias=False)
        self.up_proj = nn.Linear(H, inter, bias=False)
        self.down_proj = nn.Linear(inter, H, bias=False)

    def bake_c4_sparse(self):
        """Bake sparse one-hot c4-VM-style weights (guards + bounded down)."""
        H = self.gate_proj.in_features
        inter = self.gate_proj.out_features
        with torch.no_grad():
            self.gate_proj.weight.zero_()
            self.up_proj.weight.zero_()
            self.down_proj.weight.zero_()
            for j in range(inter):
                self.gate_proj.weight[j, j % H] = 60.0        # sharp silu guard
                self.up_proj.weight[j, (j * 3) % H] = 1.0     # linear
                self.down_proj.weight[(j * 5) % H, j] = 1.0   # bounded down
        return self

    def eager_forward(self, x):
        """The un-guarded reference (what stock transformers computes)."""
        G = self.gate_proj.weight
        U = self.up_proj.weight
        D = self.down_proj.weight
        return dense_swiglu(x.reshape(-1, x.shape[-1]), G, U, D).reshape(x.shape)


@torch.no_grad()
def _demo():
    torch.manual_seed(0)
    H, inter, B = 32, 64, 4

    # --- c4-VM sparse weights: guarded == eager, byte-exact, guards fire ---
    mlp = _TinyQwenMLP(H, inter).bake_c4_sparse()
    x = torch.zeros(B, H); x[:, 0] = 1.0; x[:, 1] = 5.0
    g = guarded_qwen_mlp_forward(mlp, x)
    e = mlp.eager_forward(x)
    print("c4-VM sparse : guarded vs eager L-inf =", float((g - e).abs().max()))

    # --- normal random weights: guarded falls back, still byte-exact ---
    mlp2 = _TinyQwenMLP(H, inter)
    x2 = torch.randn(B, H)
    g2 = guarded_qwen_mlp_forward(mlp2, x2)
    e2 = mlp2.eager_forward(x2)
    print("normal random: guarded vs eager L-inf =", float((g2 - e2).abs().max()))
    print("=> ONE forward, byte-exact on both; the guard is the validity proof.")


if __name__ == "__main__":
    _demo()
