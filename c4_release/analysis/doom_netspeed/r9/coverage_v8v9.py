"""Round 9 audit of the round-6 (v8) and round-7 (v9) gates: how many rows / steps of each role class and opcode family
ran through the SPECIALISED path (not the safe retry) in the gates' own configuration.  *[draft -- AI-written, pending
review]*

The same programs (netspeed_gate.cases(what, shard, n_battery=2)), the same chunking (gate8: 2240-row chunks from row 0;
gate9: 280-row chunks from row 0, i.e. prompt rows share chunks with stream rows as in those gates), evaluated by the
same runner class; per chunk the runner's own class output (last_cls: v8's row class, 255 = dense; last_dense_opc: v9's
opcode family of each dense step row) is counted only when the chunk was NOT re-run in safe mode (stats safe_retries
unchanged).  No comparison with v2 (the gates did that); this only measures what those gates exercised.

    python analysis/doom_netspeed/r9/coverage_v8v9.py --ev v9 --kind fp32 --dev cuda:0 --out x.json
"""
import argparse
import json
import os
import sys
import time

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tests"))
import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev", choices=["v8", "v9"], required=True)
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--shards", default="0,1,2,3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as RR
    from c4_min.minparam_frames.batch_u_check import get
    from c4_min.minparam_frames.netspeed_gate import cases
    spec, net = get(a.kind, "doom")
    if a.ev == "v8":
        from c4_min.minparam_frames.gpu_frames8 import V8Runner as R_
        chunk = 2240
    else:
        from c4_min.minparam_frames.gpu_frames9 import V9Runner as R_
        chunk = 280
    G = R_(net, dev=a.dev, evict=True, check=False)
    names8 = {c["id"]: c["role_lane"] for c in G._P8.classes}
    fam = {}
    if a.ev == "v9":
        fam = {m["id"]: m["name"] for m in G._opc[2]}
    rep = dict(ev=a.ev, kind=a.kind, chunk=chunk, fingerprint=spec.fingerprint()[:16], shards={})
    t0 = time.time()
    for sh in a.shards.split(","):
        role = {}
        opc = {}
        rows = dense = chunks = safe = 0
        steps_dense = 0
        for name, code in cases("both", f"{sh}/4", 2):
            ref, want = RR.reference_tokens(code)
            if ref["status"] != "halted":
                continue
            want = [t - C.VBASE for t in want]
            prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
            seq = prompt + want[:-1]
            G.reset()
            for i in range(0, len(seq), chunk):
                G.last_cls = None
                G.last_dense_opc = None
                r0 = G.stats.get("safe_retries", 0)
                G.feed_chunk(seq[i:i + chunk], record=True)
                chunks += 1
                if G.stats.get("safe_retries", 0) != r0:
                    safe += 1
                    continue
                c = G.last_cls.cpu().numpy() if G.last_cls is not None else None
                if c is None:
                    continue
                rows += len(c)
                for k, n in zip(*np.unique(c, return_counts=True)):
                    nm = names8.get(int(k), "dense")
                    role[nm] = role.get(nm, 0) + int(n)
                if a.ev == "v9" and G.last_dense_opc is not None:
                    do = G.last_dense_opc.cpu().numpy()
                    steps_dense += len(do)
                    for k, n in zip(*np.unique(do, return_counts=True)):
                        nm = fam.get(int(k), "unclassed(all cells)")
                        opc[nm] = opc.get(nm, 0) + int(n)
        rep["shards"][sh] = dict(chunks=chunks, safe_retry_chunks=safe, rows_specialised_path=rows, role_classes=role,
                                 opcode_families=opc, dense_rows=dense, dense_rows_v9=steps_dense)
        print(sh, json.dumps(rep["shards"][sh]), flush=True)
    rep["seconds"] = round(time.time() - t0, 1)
    allr = {}
    allo = {}
    for s in rep["shards"].values():
        for k, v in s["role_classes"].items():
            allr[k] = allr.get(k, 0) + v
        for k, v in s["opcode_families"].items():
            allo[k] = allo.get(k, 0) + v
    rep["total_role_classes"] = allr
    rep["total_opcode_families"] = allo
    rep["role_classes_with_zero_rows"] = sorted(set(names8.values()) - set(allr))
    rep["opcode_families_with_zero_rows"] = sorted(set(fam.values()) - set(allo)) if fam else []
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("total_role_classes", "total_opcode_families", "role_classes_with_zero_rows",
                                           "opcode_families_with_zero_rows", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
