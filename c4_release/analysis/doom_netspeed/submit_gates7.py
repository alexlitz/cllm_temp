"""round 7: submit the static proofs and the v9 evaluator gates to the proof queue.  *[draft -- AI-written, pending review]*
  * check_steps per build (fp32, fp64, mixed-plan): per opcode the step cells provably exactly +-0 under the
    runtime-checked OPC one-hot premise, the per-family class masks (computed cells, live lanes), the mask verifier,
    negative controls (a non-zero cell claimed zero; the OPC premise removed; a computed cell / a live lane removed
    from a class mask -> refuted);  CPU
  * netspeed_gate9 (NS7_POISON=1, chunks of 280 rows so that the memory cache's kernel commit runs): corpus88 +
    battery, 4 shards per build, on cuda:0 AND cuda:1, plus every chunk forced through the safe retry on cuda:1;
    controls on shard 0 of each build and device; shard 1 on cuda:1 additionally with NS9_COMMIT_CHECK=1 (the kernel
    commit and the generic commit from the same state, compared field by field after every commit);
  * merge_gate with --ev v9 (merged request chunks, controls), as round 6.
  The role-class records (check_roles, w8ns6-roles-*) are unchanged code and stand.
usage: submit_gates7.py FROZEN_ROOT COMMIT [TAG] [ONLY]"""
import json
import os
import sys
from pathlib import Path

root, commit = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results7/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
jobs = []


def add(jid, target, claim, cmd, gpu=True, timeout=7200, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave8-doom-netspeed7 agent"))


for kind in ("fp32", "fp64", "mixed-plan"):
    add(f"w8ns7{tag}-steps-{kind}", f"opcode-class step-row masks of the Doom {kind} frame build (commit {commit})",
        "STATIC (abstract interpretation on the real built weights, check_moe.check_finite intervals + integrality): for "
        "every opcode o of the build, on step rows (role one-hot ROLE_END_0 exactly + token set) whose OPC lanes are "
        "exactly the one-hot e_o after the fetch sublayer (runtime-checked; else the row is evaluated with every cell), "
        "the step cells provably exactly +-0; for each opcode family class C (moe.FAMILIES + CTRL) the computed step "
        "cells after the fetch (forced sublayers, non-step cells, and every cell not provably 0 for all opcodes of C that "
        "writes a live lane) and the live lanes (sinks: every head's q / flag reads, the k / v reads of heads the row can "
        "be a support row of, every non-step cell's reads, every unembedding read, OPC and role lanes; closure); the mask "
        "verifier accepts every class; negative controls refuted",
        f"{PY} c4_min/minparam_frames/proofs/check_steps.py --kind {kind} --negative --out {out_dir}/steps_{kind}.json",
        gpu=False, timeout=3600, domain="every step row of every opcode class", method="other", mem=4)
for dev in ("cuda:1", "cuda:0"):
    for kind in ("fp32", "fp64", "mixed-plan"):
        for i in range(4):
            for mode in ([""] + (["retry"] if dev == "cuda:1" else [])):
                ctl = " --controls" if (i == 0 and not mode) else ""
                d = dev.replace(":", "")
                chk = (i == 1 and dev == "cuda:1" and not mode)
                env = "NS7_POISON=1 " + ("NS5_FORCE_RETRY=1 " if mode == "retry" else "") + ("NS9_COMMIT_CHECK=1 " if chk else "")
                out = f"{out_dir}/gate_v9{tag}_{kind}_{d}{'_' + mode if mode else ''}_s{i}of4.json"
                add(f"w8ns7{tag}-gate-{kind}-{d}{'-' + mode if mode else ''}-s{i}of4",
                    f"frames GPU evaluator v9 (v8 + opcode-class step rows + kernel commit; commit {commit}) on the Doom "
                    f"{kind} frame build, {dev}" + (" (every chunk re-evaluated in safe mode)" if mode else ""),
                    f"TEST (shard {i}/4 of corpus88 + operand battery, 2 random pairs per op, + micro programs, on {dev}; "
                    "chunks of 280 rows; kept storage NaN-filled before every chunk): every v9 prediction == the "
                    "reference token == v2's; role-specialised rows: every lane the class needs bit-identical to v2 and "
                    "every lane proven zero exactly +0 in v2; opcode-class step rows: every lane live on the class "
                    "bit-identical to v2; every other row bit-identical on every lane; the caches' canonical entries "
                    "(positions, keys, values) == v2's after every chunk"
                    + ("; the kernel commit == the generic commit field by field after every commit" if chk else "")
                    + ("; negative controls (gate8's weight flips with every generated kernel rebuilt, wrong draft token, "
                       "role mask lane removed; one computed CTRL step cell removed from the kernels; one computed cell "
                       "removed from a class mask -> verifier) caught" if ctl else "")
                    + ("; mode: every chunk evaluated fast, discarded, and evaluated again in safe mode" if mode else ""),
                    f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate9 --kind {kind} "
                    f"--what both --n-battery 2 --shard {i}/4 --chunk 280 --dev {dev}{ctl} --out {out}")
S = "/dev/shm/w8ns7"
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
for kind in ("fp32", "fp64", "mixed-plan"):
    base = (f"NS7_POISON=1 flock {LOCK} {PY} -m c4_min.minparam_frames.merge_gate --kind {kind} --seed {S}/seed_e_{kind} "
            f"--img {IMG} --compact --wordhex --k 70000 --dev cuda:1 --ev v9")
    add(f"w8ns7{tag}-merge-head-{kind}", f"v9 merged input rows (head of the next chunk), {kind}, Doom e8d9b910",
        "TEST (6 tool requests of the Doom stream from the frame-0 seed): one chunk = a request's input rows + the next "
        "stream rows == the serial feeds on every recorded residual lane of every row, every prediction, the caches "
        "and next_pos", f"{base} --requests 6 --out {out_dir}/merge_head_{kind}.json")
    add(f"w8ns7{tag}-merge-cross-{kind}", f"v9 merged chunk ACROSS a request, {kind}, Doom e8d9b910",
        "TEST (6 tool requests): one chunk = the input rows + the stream rows before the request + the rows after it "
        "== the serial feeds on every recorded residual lane and prediction, next_pos, and one further chunk equal",
        f"{base} --cross --requests 6 --out {out_dir}/merge_cross_{kind}.json"
        + ("" if kind == "fp32" else " --k 30000 --pre 30000"))
    add(f"w8ns7{tag}-merge-ctl-byte-{kind}", f"control: one input byte changed in a merged chunk, {kind}",
        "TEST (negative control): a merged chunk with one input byte changed differs from the serial feeds (caught)",
        f"{base} --requests 1 --tamper --out {out_dir}/merge_ctl_byte_{kind}.json")
    add(f"w8ns7{tag}-merge-ctl-boundary-{kind}", f"control: request boundary moved past the rows that read the answer, {kind}",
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
