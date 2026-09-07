#!/usr/bin/env python3
"""Load the exported minimal C4-VM and run tiny C programs byte-exact.

    PYTHONHASHSEED=0 PYTHONPATH=/path/to/c4_release/c4_release \
        python hf_release/c4-vm-minimal/example.py

Byte-exact means: the VM's result == the clean-room 8-bit C4 golden
(``c4_min.isa.interpret``, the reference this repo verifies against). The base
ISA / comparisons / bitwise ops run INSIDE ``model.forward`` (the pure-forward
step); ``* / %`` use the SwiGLU-multiply / reciprocal-Newton-divide weight
gadget (see the model card).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # so `modeling_c4vm` / `configuration_c4vm` import locally

from modeling_c4vm import C4VMModel  # noqa: E402


def main():
    model = C4VMModel.from_pretrained(HERE)

    programs = [
        "int main(){ return 6*7; }",     # 42  (SwiGLU multiply gadget)
        "int main(){ return 20+22; }",   # 42  (ADD, in model.forward)
        "int main(){ return 50-8; }",    # 42  (SUB, in model.forward)
        "int main(){ return 100/2; }",   # 50  (reciprocal-Newton divide gadget)
        "int main(){ return 47%5; }",    # 2   (MOD gadget)
        "int main(){ return 0xF0 & 0x3C; }",  # 48 (AND, in model.forward)
        "int main(){ return 7 > 3; }",   # 1   (signed compare, in model.forward)
        "int main(){ return 42; }",      # 42  (bare literal)
    ]

    all_ok = True
    for src in programs:
        got = model.run_c(src)
        ref = C4VMModel.reference_c4(src)         # ./c4-equivalent golden
        ok = (got == ref)
        all_ok &= ok
        print(f"{'OK ' if ok else 'FAIL'}  {src:34s} -> {got:3d}   (golden {ref})")

    print()
    print("byte-exact vs clean-room C4 golden:", "ALL PASS" if all_ok else "MISMATCH")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
