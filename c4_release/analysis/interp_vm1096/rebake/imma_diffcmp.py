"""Compare a validate.py result JSON against the golden baseline, per
program: mismatch-set deltas (diff suites) and verdict deltas (prod).

python imma_diffcmp.py results/baseline_golden.json results/imma_on.json OUT.json
"""

import json
import sys


def mm_set(res):
    return {(c["step"], c["off"], c["real"], c["oracle"])
            for c in res.get("classified", [])}


def main():
    base, new, outp = sys.argv[1:4]
    B = json.load(open(base))
    N = json.load(open(new))
    out = {"base_hash": B["build"]["state_dict_sha256"],
           "new_hash": N["build"]["state_dict_sha256"],
           "flags": N.get("flags"), "diff": {}, "prod": {}}
    for s, d in N["diff"].items():
        if s not in B["diff"]:
            out["diff"][s] = "no-baseline"
            continue
        bmap = {r["name"]: r for r in B["diff"][s]["results"]}
        changed = []
        n_same = 0
        for r in d["results"]:
            b = bmap.get(r["name"])
            if b is None:
                continue
            bs, ns = mm_set(b), mm_set(r)
            if bs == ns:
                n_same += 1
                continue
            changed.append({"name": r["name"],
                            "base_n": b["n_arbitrated_mismatches"],
                            "new_n": r["n_arbitrated_mismatches"],
                            "removed": sorted(bs - ns), "added": sorted(ns - bs)})
        out["diff"][s] = {"n_programs": len(d["results"]), "n_identical": n_same,
                          "changed": changed}
    for s, d in N["prod"].items():
        if s not in B["prod"]:
            out["prod"][s] = "no-baseline"
            continue
        bmap = {r["name"]: r for r in B["prod"][s]["rows"]}
        flips = []
        for r in d["rows"]:
            b = bmap.get(r["name"])
            if b and (b["status"], b["divergence_step"]) != (r["status"], r["divergence_step"]):
                flips.append({"name": r["name"],
                              "base": [b["status"], b["divergence_step"]],
                              "new": [r["status"], r["divergence_step"]]})
        out["prod"][s] = {"n": len(d["rows"]),
                          "n_pass_base": sum(bmap[r["name"]]["status"] == "pass"
                                             for r in d["rows"] if r["name"] in bmap),
                          "n_pass_new": sum(r["status"] == "pass" for r in d["rows"]),
                          "flips": flips}
    json.dump(out, open(outp, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
