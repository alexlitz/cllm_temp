"""Coverage of the wave-14 ONNX gates from the result files and queue records.
*[draft — AI-written, pending review]*

For each (kind, single|moe): union of the per-program rows of the 4 shard files, compared with the
runnable corpus ids of an existing whole-corpus record set; prints programs, tokens, failures,
graph size / sha / op types, and the queue verdicts.

    python3 analysis/w14_onnx/coverage.py [--suffix-map id=suffix ...]
"""
import glob
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DONE = os.path.expanduser("~/c4_runs/proof_queue/done")


def main():
    out = {}
    for tag in ("single", "moe"):
        for kind in ("fp64", "fp32", "mixedplan"):
            rows, files, graphs, verdicts = {}, [], set(), {}
            for i in range(4):
                cands = sorted(glob.glob(str(HERE / "gates" / f"w14-onnx-{tag}-{kind}-c1096-{i}of4*.json")))
                cands = [c for c in cands if not c.endswith(".partial.json")]
                if not cands:
                    continue
                f = cands[-1]                      # latest re-run suffix wins
                r = json.load(open(f))
                files.append(os.path.basename(f))
                e = r["export"]
                graphs.add((e["sha256"][:16], e["bytes"], e["nodes"], e["initializers"], e["opset"],
                            e["moe_layers_in_graph"], e["kv_heads"], ",".join(e["op_types"]), r["fingerprint"][:8]))
                assert r["stream"] and r["min_tokens"] == 0 and r["skipped_long"] == 0 and r["every"] == 1, f
                for pid, v in r["rows"].items():
                    assert pid not in rows, pid
                    rows[pid] = v
                jid = os.path.basename(f)[:-5]
                q = os.path.join(DONE, jid + ".json")
                if os.path.exists(q):
                    qq = json.load(open(q))
                    verdicts[jid] = (qq["verdict"], qq["wall_s"])
            n_pass = sum(v["verdict"] == "pass" for v in rows.values())
            out[f"{tag}-{kind}"] = dict(
                shard_files=files, programs=len(rows), passed=n_pass,
                failed=[p for p, v in rows.items() if v["verdict"] != "pass"],
                tokens=sum(v["tokens"] for v in rows.values()),
                longest=max((v["tokens"] for v in rows.values()), default=0),
                peak_cache_rows=max((v.get("peak_cache_rows", 0) for v in rows.values()), default=0),
                graphs=sorted(graphs), queue=verdicts, ids=sorted(rows))
    ids = [set(v.pop("ids")) for v in out.values()]
    full = set().union(*ids)
    for (k, v), s in zip(out.items(), ids):
        v["missing_vs_union"] = sorted(full - s)
    out["union_programs"] = len(full)
    (HERE / "coverage.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, v["passed"], "/", v["programs"], "tokens", v["tokens"], "longest", v["longest"],
                  "peak rows", v["peak_cache_rows"], "missing", len(v["missing_vs_union"]),
                  "graphs", [(g[0], g[1], g[5]) for g in v["graphs"]], v["queue"])
    print("union", out["union_programs"])


if __name__ == "__main__":
    sys.exit(main())
