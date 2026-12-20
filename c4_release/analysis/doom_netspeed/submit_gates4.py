"""round 4: submit the v6 evaluator gates to the proof queue.  *[draft -- AI-written, pending review]*
  * netspeed_gate --ev v6: 4 shards per build (fp32, fp64, mixed-plan), on cuda:0 AND cuda:1, plus every chunk
    forced through the safe retry on cuda:1 (36 jobs; negative controls on shard 0 of each build and device);
  * merge_gate per build: input rows at the head of the next chunk (6 requests), merged ACROSS the request (6
    requests), and the two controls (one input byte changed; boundary moved past the rows that read the answer);
  * host_u16_check (CPU) and hash_check.
usage: submit_gates4.py FROZEN_ROOT COMMIT [TAG]      (FROZEN_ROOT holds c4_release/ and hf_release/)
Each GPU job holds ~/c4_runs/gpu_bench.lock (no overlap with timing runs)."""
import json
import os
import sys
from pathlib import Path

root, commit = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results4/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
S = "/dev/shm/w8ns4"
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
jobs = []


def add(jid, target, claim, cmd, gpu=True, timeout=7200, domain="sampled", method="TEST"):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=6, gpu=gpu, author="wave8-doom-netspeed4 agent"))


for dev in ("cuda:1", "cuda:0"):
    for kind in ("fp32", "fp64", "mixed-plan"):
        for i in range(4):
            for mode in ([""] + (["retry"] if dev == "cuda:1" else [])):
                ctl = " --controls" if (i == 0 and not mode) else ""
                d = dev.replace(":", "")
                env = "NS5_FORCE_RETRY=1 " if mode == "retry" else ""
                out = f"{out_dir}/gate_v6{tag}_{kind}_{d}{'_' + mode if mode else ''}_s{i}of4.json"
                add(f"w8ns4{tag}-gate-{kind}-{d}{'-' + mode if mode else ''}-s{i}of4",
                    f"frames GPU evaluator v6 (commit {commit}) on the Doom {kind} frame build, {dev}"
                    + (" (every chunk re-evaluated in safe mode)" if mode else ""),
                    f"TEST (shard {i}/4 of corpus88 + operand battery, 2 random pairs per op, + micro programs, on {dev}): every "
                    "v6 teacher-forced prediction == the reference token; every residual lane of every row bit-identical to "
                    "GpuFrameRunner2 on the same device, and equal to core.Runner(fast, evict) except on the lanes where "
                    "GpuFrameRunner2 itself differs from core.Runner"
                    + ("; negative controls (flipped FFN input/output weight with the generated kernels rebuilt, flipped "
                       "attention value weight, wrong draft token) caught" if ctl else "")
                    + ("; mode: every chunk evaluated fast, discarded, and evaluated again in safe mode" if mode else ""),
                    f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate --kind {kind} --ev v6 "
                    f"--what both --n-battery 2 --shard {i}/4 --dev {dev}{ctl} --out {out}")
for kind in ("fp32", "fp64", "mixed-plan"):
    base = (f"flock {LOCK} {PY} -m c4_min.minparam_frames.merge_gate --kind {kind} --seed {S}/seed_e_{kind} --img {IMG} "
            f"--compact --wordhex --k 70000 --dev cuda:1")
    add(f"w8ns4{tag}-merge-head-{kind}", f"v6 merged input rows (head of the next chunk), {kind}, Doom e8d9b910",
        "TEST (6 tool requests of the Doom stream from the frame-0 seed): one chunk = a request's input rows + the next "
        "stream rows == the serial feeds (input chunk, then stream chunk) on every residual lane of every row, every "
        "prediction, the caches and next_pos", f"{base} --requests 6 --out {out_dir}/merge_head_{kind}.json")
    add(f"w8ns4{tag}-merge-cross-{kind}", f"v6 merged chunk ACROSS a request, {kind}, Doom e8d9b910",
        "TEST (6 tool requests): one chunk = the input rows + 70,000 (fp64 / mixed: 30,000) stream rows before the request + the rows after it "
        "(the request's boundary declared, device visibility check) == the serial feeds on every residual lane and "
        "prediction, next_pos, and one further chunk equal on both runners",
        f"{base} --cross --requests 6 --out {out_dir}/merge_cross_{kind}.json"
        + ("" if kind == "fp32" else " --k 30000 --pre 30000"))        # (float64 residual records: host memory)
    add(f"w8ns4{tag}-merge-ctl-byte-{kind}", f"control: one input byte changed in a merged chunk, {kind}",
        "TEST (negative control): a merged chunk with one input byte changed differs from the serial feeds (caught)",
        f"{base} --requests 1 --tamper --out {out_dir}/merge_ctl_byte_{kind}.json")
    add(f"w8ns4{tag}-merge-ctl-boundary-{kind}", f"control: request boundary moved past the rows that read the answer, {kind}",
        "TEST (negative control): with the boundary declared at the chunk end, the rows after the request that read "
        "its answer make the device visibility check raise MergeViolation",
        f"{base} --cross --tamper-boundary --requests 1 --out {out_dir}/merge_ctl_boundary_{kind}.json")
add(f"w8ns4{tag}-host-u16", "loop v3 host decoding (uint16) == fast_verify.host_frames_fast",
    "TEST (400M Doom tokens in random pieces, incl. request frames): memory, stdout, prev_pc, partial frame and "
    "requests equal after every piece", f"{PY} analysis/doom_netspeed/host_u16_check.py --seed {S}/seed_e_fp32 "
    f"--img {IMG} --tokens 400000000", gpu=False, timeout=3600)
add(f"w8ns4{tag}-hash", "ns6 hash_cols == gpu_frames._hash_cols",
    "TEST (30M rows, float32/float64, k = 1..12, random bit patterns incl. +-0/inf/NaN/denormals, integer keys): equal",
    f"flock {LOCK} {PY} analysis/doom_netspeed/hash_check.py --dev cuda:1 --n 1000000", timeout=3600)
only = sys.argv[4] if len(sys.argv) > 4 else None          # resubmit only the jobs whose id contains this
for job in jobs:
    if only and only not in job["id"]:
        continue
    tmp = q / f".{job['id']}.tmp"
    tmp.write_text(json.dumps(job, indent=1))
    os.replace(tmp, q / f"{job['id']}.json")
    print(job["id"])
