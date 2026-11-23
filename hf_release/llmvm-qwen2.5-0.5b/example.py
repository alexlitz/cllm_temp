#!/usr/bin/env python3
"""Run a tiny C program on the model with the plain greedy loop (CPU is fine).

    PYTHONHASHSEED=0 python example.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llmvm_qwen05b import api  # noqa: E402

SRC = "int main() { return 6 * 7; }"
HERE = os.path.dirname(os.path.abspath(__file__))
SPARSE = os.path.join(HERE, "weights", "llmvm_qwen05b.sparse.npz")

t0 = time.time()
model = api.load_sparse(SPARSE) if os.path.exists(SPARSE) else api.build().model
print(f"model ready in {time.time() - t0:.1f}s "
      f"(stock Qwen2ForCausalLM, {sum(p.numel() for p in model.parameters()):,} parameters)")

code = api.compile_c(SRC)
print(f"{SRC!r} -> {len(code)} instructions: {code}")

t0 = time.time()
with api.forward_guard() as calls:
    result = api.check(model, code, max_steps=32)
dt = time.time() - t0
print(f"forwards: {calls['n']} (input_ids only, no custom mask)")
print(f"steps: {result['steps']}  frames emitted: {result['frames']}  halted: {result['halted']}")
print(f"exit code: {result['exit_code']}  every frame equal to the reference: {result['exact']}")
print(f"{result['frames'] / dt:.2f} steps/s on this device")
assert result["exact"] and result["exit_code"] == 42
