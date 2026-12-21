"""round 9: submit v11's static proofs and gates to the proof queue.  *[draft -- AI-written, pending review]*
  * check_v11 (fp32, CPU): S1 support flags, S2 winners, S3 single surviving commit entry, S4 token recomputation, S5
    reads / writers / captures of every v11 kernel, row type and class; negative controls refuted;
  * check_front11 (fp32, CPU): the reduced role check implies the class premise (every summation order); controls;
  * netspeed_gate11 (NS7_POISON=1, the prompt its own chunk, then 280-row chunks): corpus88 + battery + micro, 4 shards,
    cuda:0 and cuda:1, plus every chunk forced through the safe retry on cuda:1; per-class coverage required; v11's
    controls on shard 0 of each device (each over the shard's programs until caught);
  * merge_gate --ev v11 (fp32; v11 routes merged chunks to v10's path), with its controls.
usage: submit9.py FROZEN_ROOT COMMIT [TAG] [ONLY]"""
import json
import os
import sys
from pathlib import Path

root, commit = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results9/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
jobs = []


def add(jid, target, claim, cmd, gpu=True, timeout=7200, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave9-doom-netspeed11 agent"))


add(f"w9ns11{tag}-v11static-fp32", f"evaluator v11's static claims on the Doom fp32 frame build (commit {commit})",
    "STATIC (the real built weights; check_roles' role classes, check_steps' / v10's opcode classes): S1 every structural "
    "(constant-query flag) head's support flag is provably exactly 1 on its support classes and exactly 0 on every other "
    "frame-layout class; S2 the plan's latest / second-latest support rows equal a brute-force scan of the 35-periodic "
    "layout; S3 every structural head keeps exactly its last support row after v2's eviction (D); S4 every V v11 "
    "recomputes from a token reads only embedding / position lanes with no needed writer before the head; S5 for every "
    "kernel (P, M, T), row type and class: every lane read with a non-zero weight is held (or a literal justified by the "
    "run-time role check), every writer is evaluated, provably +-0, or (T) evaluated in M and carried, and no K / V is "
    "captured after an evaluated writer; negative controls refuted",
    f"{PY} c4_min/minparam_frames/proofs/check_v11.py --kind fp32 --negative --out {out_dir}/v11static_fp32.json",
    gpu=False, timeout=3600, domain="every row type, class and structural head of the frame layout", method="other", mem=4)
add(f"w9ns11{tag}-front11-fp32", f"v11's reduced role check on the Doom fp32 frame build (commit {commit})",
    "STATIC (the real built weights, every summation order): if the marker head's weight is exactly 1, the marker row "
    "is a marker token of type t and P - PM is d or d - POS_MOD, then every role lane is exactly the one-hot of (t, d) "
    "(F1 the role / dist-detector / marker writers, F2 every detector at both deltas for every d, F3 the and-cells on "
    "{0,1}^2, F4 the marker values); negative controls refuted",
    f"{PY} c4_min/minparam_frames/proofs/check_front11.py --kind fp32 --negative --out {out_dir}/front11_fp32.json",
    gpu=False, timeout=1800, domain="every layout class, both distance wraps", method="EXH", mem=4)
for dev in ("cuda:1", "cuda:0"):
    for i in range(4):
        for mode in ([""] + (["retry"] if dev == "cuda:1" else [])):
            ctl = " --controls" if (i == 0 and not mode) else ""
            d = dev.replace(":", "")
            env = "NS7_POISON=1 " + ("NS5_FORCE_RETRY=1 " if mode == "retry" else "")
            out = f"{out_dir}/gate_v11{tag}_fp32_{d}{'_' + mode if mode else ''}_s{i}of4.json"
            add(f"w9ns11{tag}-gate-fp32-{d}{'-' + mode if mode else ''}-s{i}of4",
                f"frames GPU evaluator v11 (gen11 P / M / T kernels, commit {commit}) on the Doom fp32 frame build, {dev}"
                + (" (every chunk re-evaluated in safe mode)" if mode else ""),
                f"TEST (shard {i}/4 of corpus88 + operand battery (2 random pairs per op) + micro programs, on {dev}; the "
                "prompt its own chunk, then 280-row chunks; v11's buffers NaN-filled before every chunk): every prediction "
                "== the reference token == v2's; on v11 rows every lane the instrumented kernels record bit-identical to "
                "v2's final residual, every proven-zero lane exactly +0 in v2, v2's role lanes the class one-hot; every "
                "other row bit-identical on every lane; the caches' canonical entries == v2's after every chunk; every "
                "layout class and every v11 opcode class covered by v11's kernels in the shard"
                + ("; negative controls (a byte-row cell removed, a memory-key cell removed from P, an IMM-class cell "
                   "removed, a memory head pruned on LI, an overlay entry dropped, a stale committed-cache descriptor, a "
                   "wrong draft token, a weight flip) caught" if ctl else "")
                + ("; mode: every chunk evaluated fast, discarded, and evaluated again in safe mode" if mode else ""),
                f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate11 --what both --n-battery 2 "
                f"--shard {i}/4 --chunk 280 --dev {dev}{ctl} --out {out}", timeout=10800)
S = "/dev/shm/w9ns11"
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
base = (f"NS7_POISON=1 MERGE_V10_LANES=1 flock {LOCK} {PY} -m c4_min.minparam_frames.merge_gate --kind fp32 "
        f"--seed {S}/seed_e_fp32 --img {IMG} --compact --wordhex --k 70000 --dev cuda:1 --ev v11")
add(f"w9ns11{tag}-merge-head-fp32", "v11 merged input rows (head of the next chunk), fp32, Doom e8d9b910",
    "TEST (6 tool requests of the Doom stream from the frame-0 seed): one chunk = a request's input rows + the next "
    "stream rows == the serial feeds (whose plain chunks run v11) on every lane both record, every prediction, the caches "
    "and next_pos", f"{base} --requests 6 --out {out_dir}/merge_head_fp32.json")
add(f"w9ns11{tag}-merge-cross-fp32", "v11 merged chunk ACROSS a request, fp32, Doom e8d9b910",
    "TEST (6 tool requests): one chunk = the input rows + the stream rows before the request + the rows after it == the "
    "serial feeds on every lane both record and every prediction, next_pos, and one further chunk equal",
    f"{base} --cross --requests 6 --out {out_dir}/merge_cross_fp32.json")
add(f"w9ns11{tag}-merge-ctl-byte-fp32", "control: one input byte changed in a merged chunk, fp32",
    "TEST (negative control): a merged chunk with one input byte changed differs from the serial feeds (caught)",
    f"{base} --requests 1 --tamper --out {out_dir}/merge_ctl_byte_fp32.json")
add(f"w9ns11{tag}-merge-ctl-boundary-fp32", "control: request boundary moved past the rows that read the answer, fp32",
    "TEST (negative control): with the boundary declared at the chunk end, the device visibility check raises "
    "MergeViolation", f"{base} --cross --tamper-boundary --requests 1 --out {out_dir}/merge_ctl_boundary_fp32.json")
only = sys.argv[4] if len(sys.argv) > 4 else None
for job in jobs:
    if only and only not in job["id"]:
        continue
    tmp = q / f".{job['id']}.tmp"
    tmp.write_text(json.dumps(job, indent=1))
    os.replace(tmp, q / f"{job['id']}.json")
    print(job["id"])
