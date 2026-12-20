"""print the layer / head-class structure of a Doom frame build.  usage: heads.py KIND"""
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c4_min.minparam_frames.doom_run import build_net  # noqa: E402

kind = sys.argv[1]
spec, net = build_net(kind)
print("layers", len(net.layers), "D", net.D)
for li, (k, layer) in enumerate(net.layers):
    if k == "attn":
        hs = layer["heads"]
        print(li, "attn", len(hs), dict(collections.Counter(
            (hd["h"].role, hd["h"].support, "step" if hd["h"].step else "all", round(hd["h"].rho, 4)) for hd in hs)))
    else:
        parts = layer.get("p64", layer)
        print(li, "ffn", {w: (None if parts[w] is None else parts[w]["H"]) for w in ("all", "ns")})
