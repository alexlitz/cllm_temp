"""round 6: submit the static proofs and the v8 evaluator gates to the proof queue.  *[draft -- AI-written, pending review]*
  * check_roles per build (fp32, fp64, mixed-plan): the per-class cells / lanes / readers / unembedding candidates,
    the mask verifier, negative controls (a needed lane / a needed cell removed from a class mask -> refuted);  CPU
  * check_f32lanes (fp64, mixed-plan): float32-representable lanes and float32-exact cells; negative controls;  CPU
  * netspeed_gate8 (NS7_POISON=1): corpus88 + battery, 4 shards per build, on cuda:0 AND cuda:1, plus every chunk forced
    through the safe retry (v7) on cuda:1; controls on shard 0 of each build and device (weight flips with every
    generated kernel rebuilt, wrong draft token, a class mask with one needed lane removed);
  * the v7 gate set it relies on for the dense rows is round 5's (w8ns5-*), unchanged code.
usage: submit_gates6.py FROZEN_ROOT COMMIT [TAG] [ONLY]"""
import json
import os
import sys
from pathlib import Path

root, commit = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results6/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
jobs = []


def add(jid, target, claim, cmd, gpu=True, timeout=7200, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave8-doom-netspeed6 agent"))


for kind in ("fp32", "fp64", "mixed-plan"):
    add(f"w8ns6{tag}-roles-{kind}", f"role-class masks of the Doom {kind} frame build (commit {commit})",
        "STATIC (abstract interpretation on the real built weights, check_moe.check_finite intervals + integrality): for "
        "each of the 35 frame row classes (role one-hot exactly + token set, runtime-checked), the cells that are not "
        "evaluated or provably exactly +-0, the lanes provably 0, the lanes a reader needs (backward closure from the "
        "class's restricted unembedding, the K/V/flag reads of every head the class can be a support row of, and the "
        "role lanes), and the unembedding candidates (every dropped token's logit upper bound < the largest lower "
        "bound); the mask verifier accepts the mask; negative controls (a needed lane / a needed cell removed) refuted. "
        "Premises: head one-hot (check_heads), the emission head's entry values (bytes in [0,255], flags in {0,1}) "
        "runtime-checked",
        f"{PY} c4_min/minparam_frames/proofs/check_roles.py --kind {kind} --negative --out {out_dir}/roles_{kind}.json",
        gpu=False, timeout=1800, domain="every row of the 35 frame classes", method="other", mem=4)
    add(f"w8ns6{tag}-unembed-restrict-{kind}", f"restricted unembedding per role class, {kind} (commit {commit})",
        "TEST (sampled battery on top of the static argument): 20000 residual rows per class inside the class's proven "
        "final intervals (end points, integers, random values): the full argmax is one of the class's candidates and "
        "equals the restricted scan's",
        f"{PY} c4_min/minparam_frames/proofs/check_roles.py --kind {kind} --adversarial 20000 --out {out_dir}/roles_adv_{kind}.json",
        gpu=False, timeout=1800, domain="sampled", method="TEST", mem=4)
for kind in ("fp64", "mixed-plan"):
    add(f"w8ns6{tag}-f32lanes-{kind}", f"float32-exact lanes and cells of the Doom {kind} frame build (commit {commit})",
        "STATIC (intervals from check_moe.check_finite, skip/plan-aware, + a dyadic-grid pass on the real weights): the "
        "listed lanes hold a value m*2^-g with |m| < 2^24 at every point on every row; the listed cells evaluate "
        "identically in float32 (float32 weights, exact products / partial sums on the grid below 2^24, relu / lin / "
        "round below 2^22); negative controls (a weight / 3, a bound pushed to 2^24) lose their claim",
        f"{PY} c4_min/minparam_frames/proofs/check_f32lanes.py --kind {kind} --negative --out {out_dir}/f32lanes_{kind}.json",
        gpu=False, timeout=1800, domain="every row", method="other", mem=4)
for dev in ("cuda:1", "cuda:0"):
    for kind in ("fp32", "fp64", "mixed-plan"):
        for i in range(4):
            for mode in ([""] + (["retry"] if dev == "cuda:1" else [])):
                ctl = " --controls" if (i == 0 and not mode) else ""
                d = dev.replace(":", "")
                env = "NS7_POISON=1 " + ("NS5_FORCE_RETRY=1 " if mode == "retry" else "")
                out = f"{out_dir}/gate_v8{tag}_{kind}_{d}{'_' + mode if mode else ''}_s{i}of4.json"
                add(f"w8ns6{tag}-gate-{kind}-{d}{'-' + mode if mode else ''}-s{i}of4",
                    f"frames GPU evaluator v8 (role-specialised rows; commit {commit}) on the Doom {kind} frame build, {dev}"
                    + (" (every chunk re-evaluated in safe mode)" if mode else ""),
                    f"TEST (shard {i}/4 of corpus88 + operand battery, 2 random pairs per op, + micro programs, on {dev}; "
                    "kept storage NaN-filled before every chunk): every v8 prediction == the reference token == v2's; "
                    "dense rows: every residual lane bit-identical to GpuFrameRunner2; role-specialised rows: every lane "
                    "the class needs bit-identical to GpuFrameRunner2 and every lane proven zero exactly +0 in it"
                    + ("; negative controls (flipped front FFN input weight / select output weight with every generated "
                       "kernel rebuilt, flipped attention value weight, wrong draft token, a class mask with one needed "
                       "lane removed) caught" if ctl else "")
                    + ("; mode: every chunk evaluated fast, discarded, and evaluated again in safe mode (v7)" if mode else ""),
                    f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate8 --kind {kind} "
                    f"--what both --n-battery 2 --shard {i}/4 --dev {dev}{ctl} --out {out}")
S = "/dev/shm/w8ns6"
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
for kind in ("fp32", "fp64", "mixed-plan"):
    base = (f"NS7_POISON=1 flock {LOCK} {PY} -m c4_min.minparam_frames.merge_gate --kind {kind} --seed {S}/seed_e_{kind} "
            f"--img {IMG} --compact --wordhex --k 70000 --dev cuda:1 --ev v8")
    add(f"w8ns6{tag}-merge-head-{kind}", f"v8 merged input rows (head of the next chunk), {kind}, Doom e8d9b910",
        "TEST (6 tool requests of the Doom stream from the frame-0 seed): one chunk = a request's input rows + the next "
        "stream rows == the serial feeds on every recorded residual lane of every row (dense rows: every lane; "
        "role-specialised rows: the lanes their class needs), every prediction, the caches and next_pos",
        f"{base} --requests 6 --out {out_dir}/merge_head_{kind}.json")
    add(f"w8ns6{tag}-merge-cross-{kind}", f"v8 merged chunk ACROSS a request, {kind}, Doom e8d9b910",
        "TEST (6 tool requests): one chunk = the input rows + the stream rows before the request + the rows after it "
        "== the serial feeds on every recorded residual lane and prediction, next_pos, and one further chunk equal",
        f"{base} --cross --requests 6 --out {out_dir}/merge_cross_{kind}.json"
        + ("" if kind == "fp32" else " --k 30000 --pre 30000"))
    add(f"w8ns6{tag}-merge-ctl-byte-{kind}", f"control: one input byte changed in a merged chunk, {kind}",
        "TEST (negative control): a merged chunk with one input byte changed differs from the serial feeds (caught)",
        f"{base} --requests 1 --tamper --out {out_dir}/merge_ctl_byte_{kind}.json")
    add(f"w8ns6{tag}-merge-ctl-boundary-{kind}", f"control: request boundary moved past the rows that read the answer, {kind}",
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
