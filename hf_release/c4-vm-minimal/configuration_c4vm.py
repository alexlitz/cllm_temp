"""Custom HuggingFace config for the hand-built minimal C4-VM.

This is NOT a Qwen / Llama config — the minimal VM is a hand-authored
pure-forward transformer whose weights *are* the C4 instruction set. The four
build knobs (``code_size`` + the ``include_*`` op-family flags) FULLY determine
the layout (``c4_min.nibble_pure_forward.PureForwardLayout`` is deterministic in
them), so this config carries them plus the derived geometry.
"""
from __future__ import annotations

from transformers import PretrainedConfig


class C4VMConfig(PretrainedConfig):
    model_type = "c4vm"

    def __init__(
        self,
        # build knobs (determine the layout + weights geometry)
        code_size: int = 16,
        include_memory: bool = False,
        include_cmp: bool = True,
        include_bitwise: bool = True,
        # derived geometry (informational; rebuilt from the knobs above)
        dim: int = 700,
        n_blocks: int = 29,
        n_heads: int = 20,
        hidden: int = 512,
        vocab_size: int = 267,
        max_seq_len: int = 8192,
        # measured weight census (NOT the idealised blog ~800)
        total_params: int = 88445443,
        nonzero_params: int = 11356,
        unique_nonzero_values: int = 162,
        **kwargs,
    ):
        self.code_size = code_size
        self.include_memory = include_memory
        self.include_cmp = include_cmp
        self.include_bitwise = include_bitwise
        self.dim = dim
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.hidden = hidden
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.total_params = total_params
        self.nonzero_params = nonzero_params
        self.unique_nonzero_values = unique_nonzero_values
        super().__init__(**kwargs)
