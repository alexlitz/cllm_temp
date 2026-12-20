"""round 5: submit the v7 evaluator gates to the proof queue.  *[draft -- AI-written, pending review]*
  * netspeed_gate --ev v7 (NS7_POISON=1: the kept residual storage is filled with NaN before every chunk, so a lane
    the chunk does not write shows up): 4 shards per build (fp32, fp64, mixed-plan), on cuda:0 AND cuda:1, plus every
    chunk forced through the safe retry on cuda:1 (36 jobs; negative controls on shard 0 of each build and device,
    with the generated kernels -- gen5, gen6, gen7 -- rebuilt after every weight flip);
  * store-first negative control per build: one lane that needs the zero fill is not filled (NS7_CTL_DROPZERO=5,
    runner without internal checks) -> the gate must fail;
  * merge_gate --ev v7 per build: head, cross, and the two controls;
  * unembed_check per build (generated unembedding with the quadratic fast path == k_unembed_argmax).
usage: submit_gates5.py FROZEN_ROOT COMMIT [TAG] [ONLY]
Each GPU job holds ~/c4_runs/gpu_bench.lock (no overlap with timing runs)."""
import json
import os
import sys
from pathlib import Path

root, commit = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results5/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
S = "/dev/shm/w8ns5"
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
jobs = []


def add(jid, target, claim, cmd, gpu=True, timeout=7200, domain="sampled", method="TEST"):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=6, gpu=gpu, author="wave8-doom-netspeed5 agent"))


for dev in ("cuda:1", "cuda:0"):
    for kind in ("fp32", "fp64", "mixed-plan"):
        for i in range(4):
            for mode in ([""] + (["retry"] if dev == "cuda:1" else [])):
                ctl = " --controls" if (i == 0 and not mode) else ""
                d = dev.replace(":", "")
                env = "NS7_POISON=1 " + ("NS5_FORCE_RETRY=1 " if mode == "retry" else "")
                out = f"{out_dir}/gate_v7{tag}_{kind}_{d}{'_' + mode if mode else ''}_s{i}of4.json"
                add(f"w8ns5{tag}-gate-{kind}-{d}{'-' + mode if mode else ''}-s{i}of4",
                    f"frames GPU evaluator v7 (commit {commit}) on the Doom {kind} frame build, {dev}"
                    + (" (every chunk re-evaluated in safe mode)" if mode else ""),
                    f"TEST (shard {i}/4 of corpus88 + operand battery, 2 random pairs per op, + micro programs, on {dev}; "
                    "residual storage NaN-filled before every chunk): every v7 teacher-forced prediction == the reference "
                    "token; every residual lane of every row bit-identical to GpuFrameRunner2 on the same device, and equal "
                    "to core.Runner(fast, evict) except on the lanes where GpuFrameRunner2 itself differs from core.Runner"
                    + ("; negative controls (flipped FFN input/output weight with the generated kernels rebuilt, flipped "
                       "attention value weight, wrong draft token) caught" if ctl else "")
                    + ("; mode: every chunk evaluated fast, discarded, and evaluated again in safe mode" if mode else ""),
                    f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate --kind {kind} --ev v7 "
                    f"--what both --n-battery 2 --shard {i}/4 --dev {dev}{ctl} --out {out}")
for kind in ("fp32", "fp64", "mixed-plan"):
    add(f"w8ns5{tag}-ctl-storefirst-{kind}", f"control: v7 with one zero-filled lane left unfilled, {kind}",
        "TEST (negative control): with the 6th lane of the fill list not filled (NaN-poisoned storage, runner without "
        "internal checks) the netspeed gate fails (shard 0/16)",
        f"{PY} analysis/doom_netspeed/ctl_expect_fail.py -- env NS7_CTL_DROPZERO=5 NS7_POISON=1 flock {LOCK} {PY} -m "
        f"c4_min.minparam_frames.netspeed_gate --kind {kind} --ev v7 --nocheck --what both --n-battery 2 --shard 0/16 "
        f"--dev cuda:1 --out {out_dir}/ctl_storefirst_{kind}.json")
    add(f"w8ns5{tag}-unembed-{kind}", f"gen7 unembedding == k_unembed_argmax, {kind}",
        "TEST (32M adversarial residual rows: integers inside/outside the fast-path bound, half-integers, one-ulp-off "
        "integers, +-0, +-inf, NaN, denormals, random floats): every prediction equal",
        f"flock {LOCK} {PY} analysis/doom_netspeed/unembed_check.py --kind {kind} --rows 4000000 --reps 8 --dev cuda:1",
        timeout=3600)
    base = (f"NS7_POISON=1 flock {LOCK} {PY} -m c4_min.minparam_frames.merge_gate --kind {kind} --seed {S}/seed_e_{kind} "
            f"--img {IMG} --compact --wordhex --k 70000 --dev cuda:1 --ev v7")
    add(f"w8ns5{tag}-merge-head-{kind}", f"v7 merged input rows (head of the next chunk), {kind}, Doom e8d9b910",
        "TEST (6 tool requests of the Doom stream from the frame-0 seed): one chunk = a request's input rows + the next "
        "stream rows == the serial feeds on every residual lane of every row, every prediction, the caches and next_pos",
        f"{base} --requests 6 --out {out_dir}/merge_head_{kind}.json")
    add(f"w8ns5{tag}-merge-cross-{kind}", f"v7 merged chunk ACROSS a request, {kind}, Doom e8d9b910",
        "TEST (6 tool requests): one chunk = the input rows + the stream rows before the request + the rows after it "
        "== the serial feeds on every residual lane and prediction, next_pos, and one further chunk equal",
        f"{base} --cross --requests 6 --out {out_dir}/merge_cross_{kind}.json"
        + ("" if kind == "fp32" else " --k 30000 --pre 30000"))
    add(f"w8ns5{tag}-merge-ctl-byte-{kind}", f"control: one input byte changed in a merged chunk, {kind}",
        "TEST (negative control): a merged chunk with one input byte changed differs from the serial feeds (caught)",
        f"{base} --requests 1 --tamper --out {out_dir}/merge_ctl_byte_{kind}.json")
    add(f"w8ns5{tag}-merge-ctl-boundary-{kind}", f"control: request boundary moved past the rows that read the answer, {kind}",
        "TEST (negative control): with the boundary declared at the chunk end, the device visibility check raises "
        "MergeViolation", f"{base} --cross --tamper-boundary --requests 1 --out {out_dir}/merge_ctl_boundary_{kind}.json")
only = sys.argv[4] if len(sys.argv) > 4 else None
for job in jobs:
    if only and only not in job["id"]:
        continue
    tmp = q / f".{job['id']}.tmp"
    tmp.write_text(json.dumps(job, indent=1))
    os.replace(tmp, q / f"{job['id']}.json")
    print(job["id"])
