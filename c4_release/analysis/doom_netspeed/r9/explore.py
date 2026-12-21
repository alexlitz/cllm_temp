"""(round 9 exploration) the fp32 Doom build's heads and v8 role classes.  *[draft -- AI-written, pending review]*"""
import os
import pickle
import sys
import time

sys.path.insert(0, os.getcwd())
t = time.time()
from c4_min.minparam_frames.doom_run import build_net  # noqa: E402

spec, net = build_net("fp32")
print("build", round(time.time() - t, 1), spec.fingerprint()[:8])
t = time.time()
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.doom_gpu import make_runner  # noqa: E402

G = make_runner(net, os.environ.get("DEV", "cuda:1"), ev="v10")
print("runner", round(time.time() - t, 1), G.stats)
for li, L in enumerate(spec.sub):
    for c in L:
        if isinstance(c, Head):
            print(li, c.name, c.role, "step" if c.step else "", c.support, "rho", c.rho, "q", len(c.q), "k", len(c.k),
                  "v", len(c.v), "flag", c.flag_dim, "dcap", c.dcap)
print("nsub", len(spec.sub), "lanes", len(spec.lanes))
for c in G._v8cls:
    print(c["role_lane"], len(c["tokens"]), "needed", len(c["needed"]), "live", len(c["live"]), "zero",
          len(c["zero_lanes"]), "support", c["support"], "unemb", len(c["unembed_candidates"]), sorted(c.keys()))
print("U", G.Udev if hasattr(G, "Udev") else None, "F", G._opc[3], "step_ready", G._step_ready)
for c in G._cls10:
    print("cls10", c["id"], c["name"], len(c["computed"]), len(c["live"]))
out = os.environ.get("OUT", "/dev/shm/w9ns11/cls.pkl")
pickle.dump(dict(cls=G._v8cls, cls10=G._cls10, checks=G._v8checks), open(out, "wb"))
