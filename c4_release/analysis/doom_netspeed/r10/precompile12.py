"""(round 10) build every generated module the v12 gate (netspeed_gate12) and its negative controls load (record builds
with one cell / head removed, the weight flip; the production build), so queue jobs only load cached extensions.
*[draft -- AI-written, pending review]*"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tests"))

from c4_min.minparam_frames.batch_u_check import get  # noqa: E402
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.gpu_frames12 import V12Runner  # noqa: E402
from c4_min.minparam_frames.htstore import ext12  # noqa: E402
from c4_min.minparam_frames.proofs import check_roles as CR  # noqa: E402

ext12()
spec, net = get("fp32", "doom")
G = V12Runner(net, dev=os.environ.get("DEV", "cuda:0"), evict=True, check=False)
P = G._p11
G._mod12(True)
G._mod12(False)
print("built record / production", flush=True)
cells = {x.name: x for L in spec.sub for x in L if not isinstance(x, Head)}
imm = next(m for m in P.classes10 if m["name"] == "IMM")
imm_cell = next(n for n in sorted(P.MT_step[imm["id"]]["incM"]) if n in cells and "AXN_lo" in CR.writes(cells[n])
                and "OPC_1" in CR.reads(cells[n]))
li = next(m for m in P.classes10 if m["name"] == "LI")
mem_head = next(n for n in sorted(P.MT_step[li["id"]]["incM"]) if n.startswith("memory"))
sel = next(n for n in sorted(P.M_rows[6]["inc"]) if n.startswith("emit_select"))
front = next(n for n in sorted(P.P_rows[31]["inc"]) if n in cells and not n.startswith(("role#", "distdet")))
for ctl in (dict(dropcell=("M:6", sel)), dict(dropcell=("P:31", front)), dict(dropcell=("step:IMM", imm_cell)),
            dict(drophead=("M:LI", 0, mem_head))):
    G.ctl11 = ctl
    G._mod12(True)
    print("built", ctl, flush=True)
G.ctl11 = None
hd = P.heads[P.emis][1]
saved = hd["V4"].w.clone()
hd["V4"].w.view(-1)[0] = hd["V4"].w.view(-1)[0] * 3.0
G._mods12 = {}
G._mod12(True)
hd["V4"].w.copy_(saved)
print("built weight flip", flush=True)
