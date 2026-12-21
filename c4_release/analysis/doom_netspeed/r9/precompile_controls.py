"""(round 9) build every generated module the v11 gate's negative controls load (record builds with one cell / head
removed, the weight flip), so the queue jobs only load cached extensions (an in-job nvcc exceeds the job memory limit).
*[draft -- AI-written, pending review]*"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tests"))

from c4_min.minparam_frames.batch_u_check import get  # noqa: E402
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.gpu_frames11 import V11Runner  # noqa: E402
from c4_min.minparam_frames.proofs import check_roles as CR  # noqa: E402

spec, net = get("fp32", "doom")
G = V11Runner(net, dev=os.environ.get("DEV", "cuda:1"), evict=True, check=False)
P = G._p11
cells = {x.name: x for L in spec.sub for x in L if not isinstance(x, Head)}
imm = next(m for m in P.classes10 if m["name"] == "IMM")
imm_cell = next(n for n in sorted(P.MT_step[imm["id"]]["incM"]) if n in cells and "AXN_lo" in CR.writes(cells[n])
                and "OPC_1" in CR.reads(cells[n]))
li = next(m for m in P.classes10 if m["name"] == "LI")
mem_head = next(n for n in sorted(P.MT_step[li["id"]]["incM"]) if n.startswith("memory"))
sel = next(n for n in sorted(P.M_rows[6]["inc"]) if n.startswith("emit_select"))   # (AX marker row: AX byte 0 varies; PC byte 1 is 0 in every gate program)
front = next(n for n in sorted(P.P_rows[31]["inc"]) if n in cells and not n.startswith(("role#", "distdet")))
for ctl in (dict(dropcell=("M:6", sel)), dict(dropcell=("P:31", front)), dict(dropcell=("step:IMM", imm_cell)),
            dict(drophead=("M:LI", 0, mem_head))):
    G.ctl11 = ctl
    G._mod11(True)
    print("built", ctl, flush=True)
G.ctl11 = None
hd = P.heads[P.emis][1]
saved = hd["V4"].w.clone()
hd["V4"].w.view(-1)[0] = hd["V4"].w.view(-1)[0] * 3.0
G._mods11 = {}
G._mod11(True)
hd["V4"].w.copy_(saved)
print("built weight flip", flush=True)
G._mods11 = {}
G._mod11(True)
G._mod11(False)
print("built record / production", flush=True)
