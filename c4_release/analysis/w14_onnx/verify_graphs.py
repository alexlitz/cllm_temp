"""Check the wave-14 ONNX gate files against the graph files the jobs wrote, and the graphs themselves.
*[draft — AI-written, pending review]*

For every gate file analysis/w14_onnx/gates/w14-onnx-*.json whose model file <models>/q_<id>.onnx (the controls:
<models-ctl>/q_<id>.onnx) is still on disk: the file's sha256 and size must equal the ones the gate file
records, and the graph read with onnx must have the recorded node / initializer counts, opset 17, IR version 8,
every node in the default ONNX domain with a schema at opset 17 (standard operators only), and as many router
ArgMax nodes as the file says the build has MoE layers.  Prints one line per graph and
VERIFY_RESULT: OK | MISMATCH | NO_FILES.  The export is deterministic, so a deleted file can be remade with
onnx_export's --model and must hash the same.

    ~/.pyenv/versions/3.12.6/bin/python3 analysis/w14_onnx/verify_graphs.py [--models /dev/shm/w14onnx]
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="/dev/shm/w14onnx")
    ap.add_argument("--models-ctl", default="/dev/shm/w14onnx_ctl")
    a = ap.parse_args()
    import onnx
    from onnx import defs
    per_gate, n_ok, n_bad, n_missing, bad = collections.defaultdict(set), 0, 0, 0, []
    for f in sorted(glob.glob(str(HERE / "gates" / "w14-onnx-*.json"))):
        jid = os.path.basename(f)[:-5]
        if jid.endswith(".partial"):
            continue
        r = json.load(open(f))
        e = r["export"]
        d = a.models_ctl if "-ctl-" in jid else a.models
        p = os.path.join(d, f"q_{jid}.onnx")
        gate = jid.split("-c1096")[0]
        per_gate[gate].add(e["sha256"])
        if not os.path.exists(p):
            n_missing += 1
            continue
        errs = []
        if sha256(p) != e["sha256"] or os.path.getsize(p) != e["bytes"]:
            errs.append("sha256/size differ from the gate file")
        m = onnx.load(p)
        g = m.graph
        if [(o.domain, o.version) for o in m.opset_import] != [("", 17)] or m.ir_version != 8:
            errs.append("not opset 17 / IR 8")
        if len(g.node) != e["nodes"] or len(g.initializer) != e["initializers"]:
            errs.append("node or initializer count differs from the gate file")
        try:
            for n in g.node:
                if n.domain not in ("", "ai.onnx") or defs.get_schema(n.op_type, 17, n.domain) is None:
                    errs.append(f"non-standard node {n.op_type!r}")
                    break
        except Exception:
            errs.append("a node type has no schema at opset 17")
            break
        n_route = sum(n.op_type == "ArgMax" and n.output[0].startswith("route") for n in g.node)
        if n_route != e["moe_layers_in_graph"]:
            errs.append(f"{n_route} router ArgMax nodes, gate file says {e['moe_layers_in_graph']} MoE layers")
        ops = sorted({n.op_type for n in g.node})
        if ("Equal" in ops) != (e["moe_layers_in_graph"] > 0):
            errs.append("Equal present iff MoE routing, expected")
        if errs:
            n_bad += 1
            bad.append((jid, errs))
        else:
            n_ok += 1
        print(f"{jid}: {'OK' if not errs else 'MISMATCH ' + '; '.join(errs)} | {len(ops)} op types, "
              f"{n_route} router ArgMax, sha256 {e['sha256'][:16]}")
    for gate, hs in sorted(per_gate.items()):
        if len(hs) != 1:
            bad.append((gate, [f"{len(hs)} distinct graph hashes across the shards"]))
    print(f"graphs on disk and matching: {n_ok} | mismatching: {n_bad} | model files no longer on disk: {n_missing}")
    print(f"distinct graph hashes per gate (expect 1): { {g: len(h) for g, h in sorted(per_gate.items())} }")
    if bad:
        for jid, errs in bad:
            print("BAD", jid, errs)
        print("VERIFY_RESULT: MISMATCH")
        return 1
    print("VERIFY_RESULT: " + ("OK" if n_ok else "NO_FILES"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
