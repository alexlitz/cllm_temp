"""llmvm-qwen2.5-0.5b: a C virtual machine in the weights of a stock-config Qwen2.5-0.5B."""
from .api import (build, load_sparse, compile_c, assemble, run, check, forward_guard,  # noqa: F401
                  FRAME, RunResult)
