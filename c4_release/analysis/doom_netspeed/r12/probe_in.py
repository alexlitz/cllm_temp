"""(round 12, diagnostics) the network on an input row: non-step heads, their caches, the backward closure of the memory
entry's K / V lanes over non-step cells.  *[draft -- AI-written, pending review]*"""
import os
import pickle
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())
from c4_min.minparam_frames.doom_gpu import load_caches, make_runner  # noqa: E402
from c4_min.minparam_frames.doom_run import build_net  # noqa: E402

seed = Path(sys.argv[1])
st = pickle.load(open(seed / "ckpt.pkl", "rb"))
spec, net = build_net("fp32")
G = make_runner(net, "cuda:1", ev="v13")
load_caches(G, st["caches"])
P = G._p11
print("nsub", P.nsub, "step_ready", P.step_ready, "F", P.F, "Bm", P.Bm, "Be", P.Be, "memown", P.memown, "marker", P.marker)
print("next_pos", st["next_pos"], "keys", [k for k in st.keys()])
for n, (li, hd) in sorted(P.heads.items(), key=lambda kv: kv[1][0]):
    h = hd["h"]
    c = hd["cache"]
    try:
        npos = int(c.pos.shape[0])
        p0 = int(c.pos[0]) if npos else None
        p1 = int(c.pos[-1]) if npos else None
    except Exception as e:  # noqa: BLE001
        npos, p0, p1 = repr(e)[:30], None, None
    print(f"{li:4d} {n:28s} role={h.role:12s} step={h.step!s:5s} support={h.support} own={hd['own']} "
          f"qconst={'odesc5' in hd} cache={type(c).__name__} n={npos} pos=[{p0},{p1}] dk={int(hd['K4'].out)} "
          f"dv={int(hd['V4'].out)} rho={hd['rho']} dcap={c.dcap} in_sheads={n in P.hslot} keys={sorted(hd.keys())}")
sinks = P.kv_reads(P.memown, "K4") | P.kv_reads(P.memown, "V4")
print("memown K reads", sorted(P.kv_reads(P.memown, "K4")), "V", sorted(P.kv_reads(P.memown, "V4")))
need = set(sinks) | set(P.role_lanes)
inc = []
for li in range(P.heads[P.memown][0] - 1, -1, -1):
    for cell in P.cells[li]:
        if cell["step"]:
            continue
        if cell["writes"] & need:
            inc.append((li, cell["name"], cell["head"]))
            need |= set(cell["reads"])
print("closure cells", len(inc))
for x in sorted(inc):
    print("  ", x)
print("need lanes", sorted(need))
