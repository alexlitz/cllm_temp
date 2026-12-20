"""submit the CUDA-graph gate extension (v3 graph path on a non-current device) to the proof queue.
usage: submit_graph_gates.py FROZEN_C4_RELEASE_DIR COMMIT   *[draft -- AI-written, pending review]*"""
import json
import os
import sys

root, commit = sys.argv[1], sys.argv[2]
q = os.path.expanduser("~/c4_runs/proof_queue/pending")
for kind in ("fp32", "fp64", "mixed-plan"):
    jid = f"w8ns-gate-graph-cuda1-{kind}"
    job = dict(
        id=jid, target=f"v3 CUDA-graph path (NS_GRAPH=1) on a non-current device, commit {commit}, {kind}",
        claim=("TEST: corpus88 + operand battery (1 random pair per op) through v3 with the CUDA-graph replay of the "
               "step-only FFN run, on cuda:1 (not the process's current device), 280-row chunks, internal checks off: "
               "every prediction == reference and every residual lane of every row bit-identical to GpuFrameRunner2. "
               "Gate extension: the old graph code fails this (gate_graph_cuda1_olddevicebug.json)."),
        method="TEST", domain="sampled: corpus88 + battery", cwd=root,
        cmd=("env NS_GRAPH=1 NS_GRAPH_TRIES=1000000 /home/alexlitz/.pyenv/versions/3.12.6/bin/python3 -m "
             f"c4_min.minparam_frames.netspeed_gate --kind {kind} --ev v3 --nocheck --no-core --chunk 280 --what both "
             f"--n-battery 1 --dev cuda:1 --out analysis/doom_netspeed/results2/gate_graph_cuda1_{kind}.json"),
        threads=2, timeout_s=5400, mem_gb=4, gpu=True, author="wave8-doom-netspeed agent")
    tmp = os.path.join(q, "." + jid + ".tmp")
    open(tmp, "w").write(json.dumps(job, indent=1))
    os.replace(tmp, os.path.join(q, jid + ".json"))
    print(jid)
