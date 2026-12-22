"""(round 12) build every generated module the v14 gates load (netspeed_gate12 --ev v14 and its negative controls, the
records-mode comparison's control, the input-row kernel and its controls), so queue jobs only load cached extensions.
*[draft -- AI-written, pending review]*
    precompile14.py [i/n]      # the i-th of n slices of the build list (several processes in parallel)"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tests"))

from c4_min.minparam_frames.batch_u_check import get  # noqa: E402
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.gpu_frames14 import V14Runner  # noqa: E402
from c4_min.minparam_frames.htstore import ext12  # noqa: E402
from c4_min.minparam_frames.proofs import check_roles as CR  # noqa: E402

sl = sys.argv[1] if len(sys.argv) > 1 else "0/1"
si, sn = (int(x) for x in sl.split("/"))
os.environ["NS12_PRELOAD"] = "0"
ext12()
spec, net = get("fp32", "doom")
G = V14Runner(net, dev=os.environ.get("DEV", "cuda:0"), evict=True, check=False)
P = G._p11
cells = {x.name: x for L in spec.sub for x in L if not isinstance(x, Head)}
imm = next(m for m in P.classes10 if m["name"] == "IMM")
imm_cell = next(n for n in sorted(P.MT_step[imm["id"]]["incM"]) if n in cells and "AXN_lo" in CR.writes(cells[n])
                and "OPC_1" in CR.reads(cells[n]))
li = next(m for m in P.classes10 if m["name"] == "LI")
mem_head = next(n for n in sorted(P.MT_step[li["id"]]["incM"]) if n.startswith("memory"))
sel = next(n for n in sorted(P.M_rows[6]["inc"]) if n.startswith("emit_select"))
front = next(n for n in sorted(P.P_rows[31]["inc"]) if n in cells and not n.startswith(("role#", "distdet")))
jobs = [("record", None, True, False), ("production", None, False, False),
        ("ctl M:6", dict(dropcell=("M:6", sel)), True, False), ("ctl P:31", dict(dropcell=("P:31", front)), True, False),
        ("ctl IMM", dict(dropcell=("step:IMM", imm_cell)), True, False),
        ("ctl LI head", dict(drophead=("M:LI", 0, mem_head)), True, False),
        ("weight flip", None, True, True), ("ctl fc_bad", dict(fc_bad=1), True, False),
        ("ctl tok_bad (records mode)", dict(tok_bad=2), False, False), ("ctl fc_imm", dict(fc_imm=1), True, False)]
for j, (name, ctl, record, flip) in enumerate(jobs):
    if j % sn != si:
        continue
    G.ctl11 = ctl
    saved = None
    if flip:
        hd = P.heads[P.emis][1]
        saved = hd["V4"].w.clone()
        hd["V4"].w.view(-1)[0] = hd["V4"].w.view(-1)[0] * 3.0
        G._mods12 = {}
    G._mod12(record)
    if saved is not None:
        hd["V4"].w.copy_(saved)
        G._mods12 = {}
    print("built", name, flush=True)
G.ctl11 = None
if si == 0:
    for c14 in (None, dict(in_w="instart#158"), dict(in_drophead="instart#158"), dict(dropcell=("IN", "in_addr#161")),
                dict(dropcell=("IN", "square#188"))):
        G.ctl14 = c14
        for rec in (False, True):
            G._mod14(rec)
        print("built input kernel", c14, flush=True)
print("done", sl, flush=True)
