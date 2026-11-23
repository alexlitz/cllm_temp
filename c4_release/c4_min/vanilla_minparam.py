"""vanilla_minparam — the min-param c4 machine as a STOCK Qwen2ForCausalLM.

v3 (2026-11-23): a thin entry point over the vendored parent engine
(autonomous/qwen05b-base-wip @ b9cea02b: full ISA incl. MUL/DIV/MOD, bytecopy
park x10, positional phase compensation), retargeted to a SMALL VOCAB.  See
``_vendor_vanilla_carrier.py`` for the exact two-line retarget; the vendored
``vmp_*.py`` files are otherwise byte-identical to the parent.

Config = the real Qwen2.5-0.5B config with vocab_size 2,048 (hidden 896,
24 layers, 14q/2kv, head 64, intermediate 4864, rope_theta 1e6, tied
embeddings).  Hidden 896 and intermediate 4864 are REQUIRED by the engine
(RMSNorm anchor 896 = 24^2+16^2+8^2; phase-compensation assert), so vocab is
the only free dimension.

Execution contract (gated in gate_vanilla_minparam.py): input token ids only,
default causal mask, greedy KV-cache AR loop, 35-token step frames, program as
prompt tokens, 32-bit semantics.
"""
from __future__ import annotations

from . import vmp_full as _FULL


def __getattr__(name):
    return getattr(_FULL, name)


def build(device=None, verbose=False):
    return _FULL.build(device=device, verbose=verbose)
