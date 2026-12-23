"""(round 13) build every generated module the v14 gates of a build load (netspeed_gate12 --ev v14 --kind K and its
negative controls -- the list is netspeed_gate12.control_list itself -- the records-mode comparison's control, the
input-row kernel and its controls), so queue jobs only load cached extensions.  *[draft -- AI-written, pending review]*
    [DEV=cuda:0] precompile13.py KIND [i/n]      # the i-th of n slices of the build list"""
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tests"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from c4_min.minparam_frames import netspeed_gate12 as G12  # noqa: E402
from c4_min.minparam_frames.batch_u_check import get  # noqa: E402
from c4_min.minparam_frames.gpu_frames14 import V14Runner  # noqa: E402
from c4_min.minparam_frames.htstore import ext12  # noqa: E402
from names13 import in_names  # noqa: E402

kind = sys.argv[1]
sl = sys.argv[2] if len(sys.argv) > 2 else "0/1"
si, sn = (int(x) for x in sl.split("/"))
os.environ["NS12_PRELOAD"] = "0"
ext12()
spec, net = get(kind, "doom")
G = V14Runner(net, dev=os.environ.get("DEV", "cuda:0"), evict=True, check=False)
P = G._p11
jobs = [("record", None, True, False), ("production", None, False, False)]
for tag, how in G12.control_list(G, spec, net):
    if "ctl" in how:
        jobs.append(("ctl " + tag, how["ctl"], True, False))
    elif how.get("flip"):
        jobs.append(("weight flip", None, True, True))
jobs.append(("ctl tok_bad (records mode)", dict(tok_bad=2), False, False))
jobs.append(("production, v12's kernels (v13; NS14_KOPT empty)", "v12", False, False))
only = os.environ.get("PRE13_ONLY")
for j, (name, ctl, record, flip) in enumerate(jobs):
    if j % sn != si or (only and only not in name):
        continue
    if ctl == "v12":
        from c4_min.minparam_frames import gen12
        gen12.build(P, record=False, ctl=None, msplit=G.msplit)
        print("built", name, flush=True)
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
if si == 0 and not only:
    NM = in_names(kind)
    for c14 in (None, dict(in_w=NM["instart"]), dict(in_drophead=NM["instart"]), dict(dropcell=("IN", NM["in_addr"])),
                dict(dropcell=("IN", NM["square"]))):
        G.ctl14 = c14
        for rec in (False, True):
            G._mod14(rec)
        print("built input kernel", c14, flush=True)
print("done", kind, sl, flush=True)
