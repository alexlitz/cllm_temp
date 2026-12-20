"""round 3: submit the v5 evaluator gate (netspeed_gate) to the proof queue -- 4 shards per build, on
cuda:0 AND cuda:1, plus the forced safe-retry mode (NS5_FORCE_RETRY=1) on one device.
usage: submit_gates3.py FROZEN_C4_RELEASE_DIR COMMIT [TAG]   *[draft -- AI-written, pending review]*
Each job holds ~/c4_runs/gpu_bench.lock (no overlap with timing runs)."""
import json
import os
import sys
from pathlib import Path

root, commit = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
ev = "v5"
q = Path.home() / "c4_runs/proof_queue/pending"
(Path(root) / "analysis/doom_netspeed/results3").mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
jobs = []
for dev in ("cuda:1", "cuda:0"):
    for kind in ("fp32", "fp64", "mixed-plan"):
        for i in range(4):
            jobs.append((dev, kind, i, ""))
for kind in ("fp32", "fp64", "mixed-plan"):
    for i in range(4):
        jobs.append(("cuda:1", kind, i, "retry"))
for dev, kind, i, mode in jobs:
    ctl = " --controls" if (i == 0 and not mode) else ""
    d = dev.replace(":", "")
    jid = f"w8ns3{tag}-gate-{kind}-{d}{'-' + mode if mode else ''}-s{i}of4"
    env = "NS5_FORCE_RETRY=1 " if mode == "retry" else ""
    out = f"analysis/doom_netspeed/results3/gate_{ev}{tag}_{kind}_{d}{'_' + mode if mode else ''}_s{i}of4.json"
    job = dict(
        id=jid, target=f"frames GPU evaluator {ev} (commit {commit}) on the Doom {kind} frame build, {dev}"
                       + (" (every chunk re-evaluated in safe mode)" if mode else ""),
        claim=(f"TEST (shard {i}/4 of corpus88 + operand battery, 2 random pairs per op, + micro programs, on {dev}): every "
               f"{ev} teacher-forced prediction == the reference token; every residual lane of every row bit-identical to "
               "GpuFrameRunner2 on the same device, and equal to core.Runner(fast, evict) except on the lanes where "
               "GpuFrameRunner2 itself differs from core.Runner"
               + ("; negative controls (flipped FFN input/output weight with the generated kernels rebuilt, flipped "
                  "attention value weight, wrong draft token) caught" if ctl else "")
               + ("; mode: every chunk evaluated fast, discarded, and evaluated again in safe mode" if mode else "")),
        method="TEST", domain=f"sampled: corpus88 programs (no adapter/io reasons) and the operand battery, shard {i}/4",
        cwd=root,
        cmd=(f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate --kind {kind} --ev {ev} "
             f"--what both --n-battery 2 --shard {i}/4 --dev {dev}{ctl} --out {out}"),
        threads=2, timeout_s=7200, mem_gb=5, gpu=True, author="wave8-doom-netspeed3 agent")
    tmp = q / f".{jid}.tmp"
    tmp.write_text(json.dumps(job, indent=1))
    os.replace(tmp, q / f"{jid}.json")
    print(jid)
