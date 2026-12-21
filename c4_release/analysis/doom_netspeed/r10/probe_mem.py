"""(round 10) facts about the memory cache at the frame-0 seed: eviction parameters, entries per key.
*[draft -- AI-written, pending review]*"""
import os
import pickle
import sys

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())
import torch  # noqa: E402

from c4_min.minparam_frames.doom_gpu import load_caches, make_runner  # noqa: E402
from c4_min.minparam_frames.doom_run import build_net  # noqa: E402

st = pickle.load(open(sys.argv[1] + "/ckpt.pkl", "rb"))
spec, net = build_net("fp32")
G = make_runner(net, "cuda:1", ev="v11")
load_caches(G, st["caches"])
P = G._p11
for nm, c in (("mem", P.memcache), ("fetch", P.heads[P.fetch][1]["cache"])):
    pos, K, V, hk = c.pos, c.K, c.V, c.hk
    print(nm, dict(n=c.n, g=c.g, rho=c.rho, dcap=c.dcap, zero=c.zero, window=c.window, cam_dims=c.cam_dims,
                   dk=K.shape[1], dv=V.shape[1]))
    camK = K[:, c.cam_dims]
    u, inv, cnt = torch.unique(camK, dim=0, return_inverse=True, return_counts=True)
    print("  unique cam keys", u.shape[0], "max entries/key", int(cnt.max()), "keys with >1:", int((cnt > 1).sum()))
    uf, cf = torch.unique(K, dim=0, return_counts=True)
    print("  unique full keys", uf.shape[0])
    print("  hash groups", torch.unique(hk).shape[0], "pos range", int(pos.min()), int(pos.max()))
    print("  K sample", K[0].tolist())
    print("  V sample", V[:3].tolist())
    if nm == "mem":
        nz = (K != 0).any(0).nonzero().squeeze(1).tolist()
        print("  nonzero K dims", nz)
        for d in nz:
            print("   dim", d, "distinct", torch.unique(K[:, d]).shape[0], torch.unique(K[:, d])[:8].tolist())
print("memheads", P.memheads, "mem_dk", P.mem_dk, "mem_dv", P.mem_dv)
