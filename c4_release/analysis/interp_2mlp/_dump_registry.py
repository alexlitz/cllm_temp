# _dump_registry.py — print the cross-layer registry as markdown tables for
# docs/INTERP_2MLP.md (and the validate battery line).
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_2mlp.machine2 import TwoMLPMachine, build_specs  # noqa: E402

MACH = {"AM": "ADD→MUL", "SA": "SUB→ADD", "XA": "XOR→AND", "SS": "SUB→SHL"}
for key in build_specs():
    M = TwoMLPMachine(key)
    reg = M.registry
    print(f"### {key} — {MACH[key]}  ({reg['style']}; "
          f"{reg['op1']} then {reg['op2']}; "
          f"d_model={reg['d_model']}, H1={reg['H1']}, H2={reg['H2']})")
    print()
    print("| unit | § | role (short) | reads | writes |")
    print("|---|---|---|---|---|")
    for u in reg["units"]:
        role = u["role"].split(";")[0]
        print(f"| {u['name']} | {u['sec']} | {role} | "
              f"{','.join(u['reads'])} | "
              f"{','.join(f'{n}*{w:g}' for n, w in u['writes'])} |")
    print()
    print("cross-layer edges (L1 unit → dim → L2 unit):")
    for e in reg["cross_edges"]:
        print(f"- {e[0]} → **{e[1]}** → {e[2]}")
    print()
    print("readout:", reg["readout"], " c domain:", reg["c_domain"])
    print()
