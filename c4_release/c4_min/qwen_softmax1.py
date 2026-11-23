"""The ``C4_SOFTMAX1`` flag: run the vanilla Qwen2 VM under EITHER standard softmax
(with an explicit zero-logit attention SINK) or the blog-spec's native **softmax1**
(the ``+1`` in the denominator), toggled by an env flag and **byte-identical** between
the two.

The equivalence (why the flag is byte-exact)
============================================
    softmax1(z)_i  =  exp(z_i) / (1 + Σ_j exp(z_j))
                   =  softmax(z ∪ {0})_i      restricted to the real keys,

i.e. softmax1 is EXACTLY plain softmax after appending ONE extra key whose logit is
0 and whose value vector is 0 (the StreamingLLM / attention-sink construction).  The
extra ``exp(0) = 1`` in the denominator IS softmax1's ``+1``; its zero value adds
nothing to the output.  So:

  * ``C4_SOFTMAX1=1`` (native)   — patch the Qwen2 attention math to add ``exp(-m)``
    to the softmax denominator (the shifted ``+1`` sink), i.e. genuine softmax1.
  * ``C4_SOFTMAX1=0`` (default, standard + sink) — leave stock ``eager`` softmax and
    rely on the **BOS token** which every VM CAM is baked to score at logit 0 with a
    zero value (see ``qwen_full_vm._bake_memory_cam`` / ``qwen_vanilla_vm._bake_read_cam``
    — "the BOS sink is a REAL token at logit 0 -> ZFOD").  That BOS row is precisely
    the appended ``{logit 0, value 0}`` key, so plain softmax over the real keys ∪ BOS
    reproduces softmax1 EXACTLY.

Because the VM's CAMs were designed sink-clean (every non-match scores ≤ 0, the sink
sits at 0, matches score > 0), the two paths compute the identical attention weights
on the real keys and therefore the identical residual — L∞ = 0.  The ``+1`` is never
"load-bearing" in a way the sink cannot reproduce: the sink IS the zero-match handler.

Usage
=====
``build`` (qwen_vanilla_vm) calls :func:`softmax1_attn_implementation` to pick the
config's ``_attn_implementation`` and, in native mode, ensures the ``softmax1`` kernel
is registered.  Nothing else in the model changes — same weights (state_dict L∞=0
between the two builds), same layers, same loop; only the attention denominator's sink
term moves from a real BOS row (standard) to an analytic ``+1`` (native).

Byte-identity scope (honest note)
=================================
The two modes are byte-identical at the DECODE OUTPUT (the emitted token stream / the
decoded register+memory trace) for the whole 39-op ISA — verified per-op, L∞=0 in both
modes (``_agent_softmax_perop_table``), which is the gate that matters (the VM's answer
is the emitted tokens).  They are NOT bit-identical at every INTERMEDIATE residual: the
register-read / emit-broadcast CAMs (``qwen_vanilla_vm._bake_read_cam`` /
``_bake_emit_broadcast``) scale their value copy by ``W`` (the register width) assuming a
NO-sink ``1/W`` softmax weight, so on the load-bearing STEP_END compute row — where the
per-nibble match logit is ~18 and the weight saturates to ``1/W`` under BOTH normalisers
(the ``+1`` sink absorbs ~3e-9) — the two agree to fp32.  On NON-decode rows (markers,
where the CAM's query does not strongly match) the ``+1`` sink and the BOS sink differ
and the ``×W`` amplifies it to an O(1) residual gap — but those rows never feed an
emitted token, so the OUTPUT is unchanged.  No op has a ``+1`` that is load-bearing in a
way the BOS sink cannot reproduce: the sink IS the zero-match handler, and every CAM
was baked sink-clean (non-match ≤ 0, sink at 0, match > 0).
"""
from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# The flag.  DEFAULT 0 == standard softmax + explicit BOS zero-logit sink (the
# current, stock-``eager`` behaviour).  1 == native softmax1 (+1 denominator).
# ---------------------------------------------------------------------------
def c4_softmax1_enabled() -> bool:
    """True iff the NATIVE softmax1 (+1 in the denominator) attention is requested
    (``C4_SOFTMAX1=1``).  Default False -> standard softmax with the BOS zero-sink,
    which is byte-identical (softmax1 ≡ softmax over the real keys ∪ {logit 0, val 0})."""
    return os.environ.get("C4_SOFTMAX1", "0") == "1"


_SOFTMAX1_KEY = "softmax1"
_REGISTERED = False


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA key/value expansion (copied from the stock Qwen2 helper so we depend on no
    private symbol)."""
    b, num_kv, slen, hd = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(b, num_kv, n_rep, slen, hd)
    return hidden_states.reshape(b, num_kv * n_rep, slen, hd)


def softmax1_attention_forward(module: nn.Module, query: torch.Tensor,
                               key: torch.Tensor, value: torch.Tensor,
                               attention_mask: Optional[torch.Tensor],
                               scaling: float, dropout: float = 0.0, **kwargs):
    """The NATIVE softmax1 attention kernel (a drop-in for ``eager_attention_forward``).

    Identical to stock eager attention EXCEPT the softmax normaliser carries the ``+1``
    sink analytically:  ``a_i = exp(z_i - m) / (exp(-m) + Σ_j exp(z_j - m))`` with the
    numerically-stable ``m = clamp(max_j z_j, min=0)`` (so the appended zero logit is
    inside the max, exactly as ``nibble_pure_forward_gpu._attn_batched`` does).  When no
    real key scores above 0 the ``exp(-m)`` sink dominates and the head output -> 0
    (ZFOD), reproducing the BOS-sink behaviour of the standard path with no BOS row."""
    key_states = _repeat_kv(key, module.num_key_value_groups)
    value_states = _repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    # softmax1: append a virtual key with logit 0 / value 0.  Stable form with the
    # zero logit folded into the running max (m = clamp(max, 0)); exp(-m) is the
    # appended key's exp(0 - m) = the "+1" sink term.
    z = attn_weights.to(torch.float32)
    m = z.max(dim=-1, keepdim=True).values
    m = torch.clamp(m, min=0.0)
    exp_z = torch.exp(z - m)
    denom = torch.exp(-m) + exp_z.sum(dim=-1, keepdim=True)
    attn_weights = (exp_z / denom).to(query.dtype)

    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def _register_softmax1():
    """Register the ``softmax1`` kernel into the transformers attention registry (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    from transformers.models.qwen2.modeling_qwen2 import ALL_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS[_SOFTMAX1_KEY] = softmax1_attention_forward
    _REGISTERED = True


def softmax1_attn_implementation(force: Optional[bool] = None) -> str:
    """Return the ``config._attn_implementation`` string for the current softmax mode.

    ``force`` overrides the env flag (None -> read ``C4_SOFTMAX1``).  Native mode
    ('softmax1') also registers the kernel; standard mode returns 'eager' (stock
    softmax + the baked BOS zero-sink)."""
    native = c4_softmax1_enabled() if force is None else bool(force)
    if native:
        _register_softmax1()
        return _SOFTMAX1_KEY
    return "eager"


def softmax_mode_name(force: Optional[bool] = None) -> str:
    native = c4_softmax1_enabled() if force is None else bool(force)
    return "softmax1(native +1)" if native else "standard softmax + BOS sink"
