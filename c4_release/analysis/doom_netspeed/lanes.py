"""lane census of a Doom frame build: which lanes any non-step-row computation reads or writes.
usage: lanes.py KIND"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.doom_run import build_net  # noqa: E402

kind = sys.argv[1]
spec, net = build_net(kind)
D = len(spec.lanes)
emb = set(l for t, lin in spec.embed.items() for l, _ in lin)
ns_r, ns_w, kv_r = set(), set(), set()
for s, L in enumerate(spec.sub):
    for c in L:
        if isinstance(c, Head):
            for lin, _ in c.k:
                kv_r.update(l for l, _ in lin)
            for lin in c.v:
                kv_r.update(l for l, _ in lin)
            if not c.step:
                for lin, _ in c.q:
                    ns_r.update(l for l, _ in lin)
                for od in c.o:
                    ns_w.update(l for l, _ in od)
        elif not c.step:
            ns_r.update(l for l, _ in c.w)
            ns_r.update(l for l, _ in c.gw)
            for kw, _ in c.keys:
                ns_r.update(l for l, _ in kw)
            ns_w.update(l for l, _ in c.out)
unemb = set(l for t, (lin, b) in spec.unembed.items() for l, _ in lin)
print("D", D, "embed-written", len(emb), "ns-read", len(ns_r), "ns-written", len(ns_w),
      "kv-read (any head)", len(kv_r), "unembed-read", len(unemb))
allns = emb | ns_r | ns_w | kv_r | unemb | ({spec.pos_lane} if spec.pos_lane else set())
print("union lanes needed on non-step rows (upper bound)", len(allns))
print("step lane", spec.step_lane, "ready after sublayer", spec.ready.get("ROLE_END_0"))
