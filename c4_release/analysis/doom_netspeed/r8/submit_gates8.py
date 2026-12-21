"""round 8: submit the static proof and the v10 evaluator gates to the proof queue.  *[draft -- AI-written, pending review]*
  * check_v10 (fp32): the v10 step-row masks (END role class x v10's opcode classes), reads / writers verifier,
    negative controls (a cell removed, a needed head pruned, a held lane dropped -> refuted); CPU.  (fp64 / mixed:
    v10's generator does not cover them -- a sink cell / a two-part plan -- and the v10 runner runs v9's path.)
  * netspeed_gate10 (NS7_POISON=1, chunks of 280 rows): corpus88 + battery, 4 shards per build, on cuda:0 AND cuda:1,
    plus every chunk forced through the safe retry on cuda:1; controls on shard 0 of each build and device (gate9's
    plus v10's: a computed LI-class cell removed from the generated kernels, a needed memory head pruned on LI);
  * merge_gate --ev v10 (fp32): merged request chunks (v10 routes them to v9's path), controls.
usage: submit_gates8.py FROZEN_ROOT COMMIT [TAG] [ONLY]"""
import json
import os
import sys
from pathlib import Path

root, commit = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results8/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
jobs = []


def add(jid, target, claim, cmd, gpu=True, timeout=7200, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave8-doom-netspeed8 agent"))


add(f"w8ns8{tag}-v10mask-fp32", f"v10 step-row masks of the Doom fp32 frame build (commit {commit})",
    "STATIC (on the real built weights; check_roles' (END, 0) role class and check_steps' per-opcode analyses, "
    "intervals + integrality): for each of v10's 13 opcode classes and the generic class, with E_C = END-needed cells "
    "(minus step cells after the fetch that C does not compute; every front cell), H_C = END-needed heads with a held "
    "output lane, held lanes = END-live (and C-live after the fetch) + OPC lanes: every lane read with a non-zero weight "
    "by E_C, by the q of H_C, by the END unembedding candidates, by the K/V/flag maps of the END class's support heads, "
    "or by the role / opcode checks is held, and every writer of such a lane is evaluated or provably exactly +-0 on the "
    "row; negative controls (a cell removed, a needed memory head pruned, a held lane dropped) refuted",
    f"{PY} c4_min/minparam_frames/proofs/check_v10.py --kind fp32 --negative --out {out_dir}/v10mask_fp32.json",
    gpu=False, timeout=3600, domain="every step row of every v10 opcode class", method="other", mem=4)
for dev in ("cuda:1", "cuda:0"):
    for kind in ("fp32", "fp64", "mixed-plan"):
        for i in range(4):
            for mode in ([""] + (["retry"] if dev == "cuda:1" else [])):
                ctl = " --controls" if (i == 0 and not mode) else ""
                d = dev.replace(":", "")
                env = "NS7_POISON=1 " + ("NS5_FORCE_RETRY=1 " if mode == "retry" else "")
                out = f"{out_dir}/gate_v10{tag}_{kind}_{d}{'_' + mode if mode else ''}_s{i}of4.json"
                add(f"w8ns8{tag}-gate-{kind}-{d}{'-' + mode if mode else ''}-s{i}of4",
                    f"frames GPU evaluator v10 (v9 + gen10 step-row kernels; commit {commit}) on the Doom {kind} frame "
                    f"build, {dev}" + (" (every chunk re-evaluated in safe mode)" if mode else "")
                    + ("" if kind == "fp32" else " -- v10's step kernels do not cover this build: v9's path"),
                    f"TEST (shard {i}/4 of corpus88 + operand battery, 2 random pairs per op, + micro programs, on {dev}; "
                    "chunks of 280 rows; kept storage and v10's carry buffers NaN-filled before every chunk): every "
                    "prediction == the reference token == v2's; role-specialised rows: every lane the class needs "
                    "bit-identical to v2, every lane proven zero exactly +0 in v2; v10 step rows: every lane v10 holds on "
                    "the row's class bit-identical to v2; every other row bit-identical on every lane; the caches' "
                    "canonical entries == v2's after every chunk"
                    + ("; negative controls (gate9's: weight flips with every generated kernel rebuilt, wrong draft "
                       "token, role mask lane removed, v9 class cell removed; v10's: an IMM-class cell removed from the "
                       "step kernels, a needed memory head pruned on LI) caught" if ctl else "")
                    + ("; mode: every chunk evaluated fast, discarded, and evaluated again in safe mode" if mode else ""),
                    f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate10 --kind {kind} "
                    f"--what both --n-battery 2 --shard {i}/4 --chunk 280 --split-prompt --dev {dev}{ctl} --out {out}")
S = "/dev/shm/w8ns8"
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
kind = "fp32"
base = (f"NS7_POISON=1 MERGE_V10_LANES=1 flock {LOCK} {PY} -m c4_min.minparam_frames.merge_gate --kind {kind} --seed {S}/seed_e_{kind} "
        f"--img {IMG} --compact --wordhex --k 70000 --dev cuda:1 --ev v10")
add(f"w8ns8{tag}-merge-head-{kind}", f"v10 merged input rows (head of the next chunk), {kind}, Doom e8d9b910",
    "TEST (6 tool requests of the Doom stream from the frame-0 seed): one chunk = a request's input rows + the next "
    "stream rows == the serial feeds on every recorded residual lane of every row, every prediction, the caches and next_pos",
    f"{base} --requests 6 --out {out_dir}/merge_head_{kind}.json")
add(f"w8ns8{tag}-merge-cross-{kind}", f"v10 merged chunk ACROSS a request, {kind}, Doom e8d9b910",
    "TEST (6 tool requests): one chunk = the input rows + the stream rows before the request + the rows after it == "
    "the serial feeds on every recorded residual lane and prediction, next_pos, and one further chunk equal",
    f"{base} --cross --requests 6 --out {out_dir}/merge_cross_{kind}.json")
add(f"w8ns8{tag}-merge-ctl-byte-{kind}", f"control: one input byte changed in a merged chunk, {kind}",
    "TEST (negative control): a merged chunk with one input byte changed differs from the serial feeds (caught)",
    f"{base} --requests 1 --tamper --out {out_dir}/merge_ctl_byte_{kind}.json")
add(f"w8ns8{tag}-merge-ctl-boundary-{kind}", f"control: request boundary moved past the rows that read the answer, {kind}",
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
