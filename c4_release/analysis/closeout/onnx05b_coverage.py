"""Union check for the ONNX 0.5B corpus-1096 shards (closeout §5).  *[draft — AI-written, pending review]*"""
import glob, json
O = "/home/alexlitz/c4_runs/closeout/onnx05b"
ids, tok, bad, sha = {}, 0, [], set()
for f in sorted(glob.glob(f"{O}/v5c_c1096_*.json")):
    d = json.load(open(f)); sha.add(d["weights_sha256"][:8])
    for r in d["rows"]:
        k = int(r["spec"].split(":")[1])
        if k in ids: bad.append(("dup", k))
        ids[k] = r
        if not (r["exact"] and r["status"] == "halted"): bad.append(("fail", k))
        tok += r["emitted"]
missing = sorted(set(range(1096)) - set(ids))
print(f"weights {sha}; programs {len(ids)}/1096 exact {sum(r['exact'] for r in ids.values())}; tokens {tok}; missing {missing}; problems {bad}")
