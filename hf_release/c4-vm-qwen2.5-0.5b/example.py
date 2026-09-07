#!/usr/bin/env python3
"""Load the exported stock-0.5B c4-VM and run tiny C programs byte-exact.

    PYTHONHASHSEED=0 PYTHONPATH=/path/to/c4_release/c4_release \
        python hf_release/c4-vm-qwen2.5-0.5b/example.py

Byte-exact means: the VM's result == the clean-room 8-bit C4 golden
(``c4_min.isa.interpret``, the ``./c4``-equivalent value oracle).  The base-ISA
ops (``+ -`` + branch / call / literal) run INSIDE ``model.forward`` (one
``Qwen2Model.forward`` per VM step, stock 0.5B shape).  ``* / %`` use the
byte-exact ``nibble_muldivmod`` weight gadget (see the model card — this
d896/24L build is the BASE ISA; the in-forward MUL/DIV/MOD build is hidden-2944,
larger than a literal 0.5B).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # so `modeling_c4vm` imports locally

# the golden 069cc32f flag rollback is set on import of modeling_c4vm
from modeling_c4vm import C4VMQwenForCausalLM  # noqa: E402


def main():
    model = C4VMQwenForCausalLM.from_pretrained(HERE)

    programs = [
        "int main(){ return 6*7; }",     # 42  (MUL gadget)
        "int main(){ return 20+22; }",   # 42  (ADD, in model.forward)
        "int main(){ return 50-8; }",    # 42  (SUB, in model.forward)
        "int main(){ return 100/2; }",   # 50  (DIV gadget)
        "int main(){ return 47%5; }",    # 2   (MOD gadget)
        "int main(){ return 42; }",      # 42  (bare literal, in model.forward)
    ]

    all_ok = True
    for src in programs:
        got = model.run_c(src)
        ref = C4VMQwenForCausalLM.reference_c4(src)   # ./c4-equivalent golden
        _, op, _ = model.compile_c(src)
        path = "gadget" if op in ("*", "/", "%") else "forward"
        ok = (got == ref)
        all_ok &= ok
        print(f"{'OK ' if ok else 'FAIL'}  {src:34s} -> {got:3d}   (golden {ref})  [{path}]")

    print()
    print("byte-exact vs clean-room C4 golden:", "ALL PASS" if all_ok else "MISMATCH")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
