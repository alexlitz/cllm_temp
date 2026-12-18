import sys, json, time
sys.path.insert(0, sys.argv[1])
from c4_min.minparam_frames import fp64, fp32, mixed
out = {}
for kn, M in (("fp64", fp64), ("fp32", fp32), ("mixed", mixed)):
    cfgs = []
    for io in (None, "neural", "tool"):
        for ub in (False, True):
            cfgs.append(dict(io=io, unbounded=ub))
            if io:
                cfgs.append(dict(io=io, unbounded=ub, signed_divmod=True))
    cfgs += [dict(io="tool", signed_divmod=True, unbounded=ub, fetch24=True, ext_io=True) for ub in (False, True)]
    if len(sys.argv) > 3:
        cfgs += [dict(io=io, unbounded=True, in_wrap=True) for io in ("neural", "tool")]
        cfgs += [dict(io=io, unbounded=True, in_wrap=True, signed_divmod=True) for io in ("neural", "tool")]
    for kw in cfgs:
        t = time.time()
        k = f"{kn} {json.dumps(kw, sort_keys=True)}"
        out[k] = M.build(**kw).fingerprint()
        print(k, out[k][:8], round(time.time() - t, 1), flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
