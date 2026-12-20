"""submit the v3 evaluator gate (netspeed_gate) to the proof queue, 4 shards per build.
usage: submit_gates.py FROZEN_C4_RELEASE_DIR COMMIT   *[draft -- AI-written, pending review]*"""
import json
import os
import sys
from pathlib import Path

root, commit = sys.argv[1], sys.argv[2]
ev = sys.argv[3] if len(sys.argv) > 3 else "v3"
tag = sys.argv[4] if len(sys.argv) > 4 else ""
q = Path.home() / "c4_runs/proof_queue/pending"
(Path(root) / "analysis/doom_netspeed/results").mkdir(parents=True, exist_ok=True)
for kind in ("fp32", "fp64", "mixed-plan"):
    for i in range(4):
        ctl = " --controls" if i == 0 else ""
        jid = f"w8ns{ev}{tag}-gate-{kind}-s{i}of4"
        job = dict(
            id=jid, target=f"frames GPU evaluator {ev} (commit {commit}) on the Doom {kind} frame build",
            claim=(f"TEST (shard {i}/4 of corpus88 + operand battery, 2 random pairs per op, + micro programs): every {ev} "
                   "teacher-forced prediction == the reference token; every residual lane of every row bit-identical to "
                   "GpuFrameRunner2, and equal to core.Runner(fast, evict) except on the lanes where GpuFrameRunner2 itself "
                   "differs from core.Runner"
                   + ("; negative controls (flipped FFN input/output weight, flipped attention value weight, wrong draft "
                      "token) caught" if ctl else "")),
            method="TEST", domain=f"sampled: corpus88 programs (no adapter/io reasons) and the operand battery, shard {i}/4",
            cwd=root,
            cmd=(f"/home/alexlitz/.pyenv/versions/3.12.6/bin/python3 -m c4_min.minparam_frames.netspeed_gate --kind {kind} --ev {ev} "
                 f"--what both --n-battery 2 --shard {i}/4 --dev cuda:1{ctl} "
                 f"--out analysis/doom_netspeed/results/gate_{ev}{tag}_{kind}_s{i}of4.json"),
            threads=2, timeout_s=5400, mem_gb=4, gpu=True, author="wave8-doom-netspeed agent")
        tmp = q / f".{jid}.tmp"
        tmp.write_text(json.dumps(job, indent=1))
        os.replace(tmp, q / f"{jid}.json")
        print(jid)
