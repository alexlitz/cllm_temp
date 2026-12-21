"""round 10: submit v12's gates and proofs to the proof queue.  *[draft -- AI-written, pending review]*
  * check_store12 (CPU, 8 shards): the store's commit / lookup algorithm == v2's Cache.evict_merge (real code, real memory
    head parameters) and lsm10's selection on a bounded exhaustive domain; negative controls refuted (shard 0);
  * check_v11 / check_front11 (CPU): v11's static claims on the frozen commit (v12 runs v11's kernels; only the memory
    heads' source changed);
  * netspeed_gate12 (NS7_POISON=1, prompt its own chunk, then 280-row chunks): corpus88 + battery + micro, 4 shards on
    cuda:1 and cuda:0, every chunk forced through the safe retry on cuda:1; per-class coverage required; the caches after
    every chunk == v2's with the store's table mapped to v2's cache state; v12's controls (stale slot, wrong step tag,
    dropped overlay entry + the round-9 set) on each device;
  * merge_gate --ev v12: merged chunks (head, across a request) == serial, controls (input byte, boundary -> visibility).
usage: submit10.py FROZEN_ROOT COMMIT [TAG] [ONLY]"""
import json
import os
import sys
from pathlib import Path

root, commit = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results10/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
jobs = []


def add(jid, target, claim, cmd, gpu=True, timeout=7200, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave10-doom-netspeed12 agent"))


for i in range(8):
    neg = " --negative" if i == 0 else ""
    add(f"w10ns12{tag}-store12-s{i}of8", f"evaluator v12's memory store algorithm vs v2's cache rules (commit {commit})",
        "EXHAUSTIVE on the bounded domain of the shard (one hash group; two chunks of 30 positions, 0..3 entries each at "
        "offsets {0,7,14,15,29}, keys A / B (same cam dims, different full key), values zero / non-zero; every query "
        f"row), shard {i}/8 of the first chunk's choices: C1 after every accepted chunk the store's canonical state == "
        "v2's Cache.evict_merge (the REAL code on CPU, the REAL memory head's g and (Z)) bit for bit; C2 a refused chunk "
        "writes nothing; C3 every lookup's selection (entry, second-latest position, mixed flag) == lsm10's (on lsm.Part, "
        "real code).  The store side is a line-by-line model of ht12.cu / gen12.ht12 (the CUDA itself: the GPU gate)"
        + ("; negative controls (no (Z), g+1, second entry dropped, mixed flag ignored, key check skipped) refuted" if neg
           else ""),
        f"PYTHONHASHSEED=0 LLMVM_SIGNED_DIVMOD=1 {PY} c4_min/minparam_frames/proofs/check_store12.py --shard {i}/8{neg} "
        f"--out {out_dir}/store12_s{i}of8.json", gpu=False, timeout=5400, method="EXH",
        domain=f"shard {i}/8 of the bounded store domain", mem=4)
add(f"w10ns12{tag}-v11static-fp32", f"v11's static claims (S1-S5) on the frozen v12 commit {commit}",
    "STATIC (real built weights): check_v11's S1-S5 for the P / M / T kernels v12 runs (v12 changes only the memory "
    "heads' source, not the cells, rows, classes or structural heads); negative controls refuted",
    f"{PY} c4_min/minparam_frames/proofs/check_v11.py --kind fp32 --negative --out {out_dir}/v11static_fp32.json",
    gpu=False, timeout=3600, domain="every row type, class and structural head of the frame layout", method="other", mem=4)
add(f"w10ns12{tag}-front11-fp32", f"v11's reduced role check on the frozen v12 commit {commit}",
    "STATIC (real built weights, every summation order): the reduced role check implies the class premise; controls",
    f"{PY} c4_min/minparam_frames/proofs/check_front11.py --kind fp32 --negative --out {out_dir}/front11_fp32.json",
    gpu=False, timeout=1800, domain="every layout class, both distance wraps", method="EXH", mem=4)
CLAIM = ("TEST (shard {i}/4 of corpus88 + operand battery (2 random pairs per op) + micro programs incl. byte ops, on {dev};"
         " the prompt its own chunk, then 280-row chunks; buffers NaN-filled before every chunk): every prediction == the "
         "reference token == v2's; on v12 rows every lane the instrumented kernels record bit-identical to v2's final "
         "residual, every proven-zero lane exactly +0 in v2; every other row bit-identical on every lane; the caches' "
         "canonical entries == v2's after every chunk (the memory store's table mapped to v2's cache state); every layout "
         "class and every opcode class covered by v12's kernels in the shard")
for dev in ("cuda:1", "cuda:0"):
    d = dev.replace(":", "")
    for i in range(4):
        for mode in ([""] + (["retry"] if dev == "cuda:1" else [])):
            env = "NS7_POISON=1 " + ("NS5_FORCE_RETRY=1 " if mode == "retry" else "")
            out = f"{out_dir}/gate_v12{tag}_fp32_{d}{'_' + mode if mode else ''}_s{i}of4.json"
            add(f"w10ns12{tag}-gate-fp32-{d}{'-' + mode if mode else ''}-s{i}of4",
                f"frames GPU evaluator v12 (v11 kernels + device memory store, commit {commit}) on the Doom fp32 build, {dev}"
                + (" (every chunk re-evaluated in safe mode)" if mode else ""),
                CLAIM.format(i=i, dev=dev) + ("; mode: every chunk evaluated fast, discarded, evaluated again in safe mode"
                                              if mode else ""),
                f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --what both --n-battery 2 "
                f"--shard {i}/4 --chunk 280 --dev {dev} --out {out}", timeout=10800)
    add(f"w10ns12{tag}-controls-fp32-{d}", f"v12's negative controls on {dev} (commit {commit})",
        "TEST (negative controls, each run over shard 0's programs until caught by the gate comparison or a run-time "
        "premise): a stale store slot (one group's commit dropped), a wrong step tag (one store entry's position a step "
        "later), an overlay entry dropped, a byte-row cell removed (AX marker row), a memory-key cell removed from P, an "
        "IMM-class cell removed, a memory head pruned on LI, a stale committed-cache descriptor, a wrong draft token, a "
        "weight flip -- every one caught",
        f"NS7_POISON=1 flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --what both --n-battery 2 --shard 0/4 "
        f"--chunk 280 --dev {dev} --controls --controls-only --out {out_dir}/controls_v12{tag}_fp32_{d}.json",
        timeout=10800)
S = "/dev/shm/w10"
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
base = (f"NS7_POISON=1 MERGE_V10_LANES=1 flock {LOCK} {PY} -m c4_min.minparam_frames.merge_gate --kind fp32 "
        f"--seed {S}/seed_e_fp32 --img {IMG} --compact --wordhex --k 70000 --dev cuda:1 --ev v12")
add(f"w10ns12{tag}-merge-head-fp32", "v12 merged input rows (head of the next chunk), fp32, Doom e8d9b910",
    "TEST (6 tool requests of the Doom stream from the frame-0 seed): one chunk = a request's input rows + the next stream "
    "rows == the serial feeds on every lane both record, every prediction, the caches and next_pos",
    f"{base} --requests 6 --out {out_dir}/merge_head_fp32.json")
add(f"w10ns12{tag}-merge-cross-fp32", "v12 merged chunk ACROSS a request (one store chunk with the input overlay), fp32",
    "TEST (6 tool requests): one chunk = the input rows + the stream rows before the request + the rows after it == the "
    "serial feeds on every lane both record and every prediction, next_pos, and one further chunk equal",
    f"{base} --cross --requests 6 --out {out_dir}/merge_cross_fp32.json")
add(f"w10ns12{tag}-merge-ctl-byte-fp32", "control: one input byte changed in a merged chunk, fp32",
    "TEST (negative control): a merged chunk with one input byte changed differs from the serial feeds (caught)",
    f"{base} --requests 1 --tamper --out {out_dir}/merge_ctl_byte_fp32.json")
add(f"w10ns12{tag}-merge-ctl-boundary-fp32", "control: a chunk spanning a request with a visibility violation, fp32",
    "TEST (negative control): with the request's boundary declared at the chunk end (every stream row before it, some "
    "reading the answer), v12's in-kernel visibility check (ht12) raises MergeViolation",
    f"{base} --cross --tamper-boundary --requests 1 --out {out_dir}/merge_ctl_boundary_fp32.json")
only = sys.argv[4] if len(sys.argv) > 4 else None
for job in jobs:
    if only and only not in job["id"]:
        continue
    tmp = q / f".{job['id']}.tmp"
    tmp.write_text(json.dumps(job, indent=1))
    os.replace(tmp, q / f"{job['id']}.json")
    print(job["id"])
