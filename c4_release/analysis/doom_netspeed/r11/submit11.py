"""round 11: submit v13's gates and proofs to the proof queue.  *[draft -- AI-written, pending review]*
  * check_lazy13 (CPU): the store-write guard of lazy acceptance (G1-G4 on the real sources), negative controls;
  * check_v11 / check_front11 (CPU): v11's static claims on the frozen commit (v13 runs v12's = v11's kernels);
  * netspeed_gate12 --ev v13 (NS7_POISON=1, prompt its own chunk, then 280-row chunks): 4 shards on cuda:1 and cuda:0,
    every chunk forced through the safe retry on cuda:1; per-class coverage; v12's controls on each device;
  * merge_gate --ev v13: merged chunks (head, across a request) == serial; controls (input byte, boundary);
  * guard13_test (GPU): lazy acceptance on the real store (aborted commit writes nothing, rollback restores the host
    state, redo == eager, lazy == eager; control: guard removed -> caught);
  * loop_controls13 (GPU): v13 == v12 stream hash; injected premise failure -> rollback, exact; redo through the piecewise
    safe retry, exact; controls: a piece's commit dropped, a bit of the uploaded records flipped, a wrong draft READ answer.
usage: submit11.py FROZEN_ROOT COMMIT [TAG] [ONLY]"""
import json
import os
import sys
from pathlib import Path

root, commit = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results11/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
S = "/dev/shm/w11"
jobs = []


def add(jid, target, claim, cmd, gpu=True, timeout=7200, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave11-doom-netspeed13 agent"))


add(f"w11ns13{tag}-lazy13-static", f"v13's store-write guard (commit {commit})",
    "STATIC (the real sources ht12.cu, gpu_frames12.py, gpu_frames13.py): G1 k_commit writes nothing before `if (s > "
    "cmask) return;` with s = sk[j]; G2 cmask = cc - 1 < INT32_MAX (asserted at run time) for the chunk index capacity cc; "
    "G3 v13's masked fill covers exactly the commit's sk[0:NE]; G4 the fill is issued before the write, on the same "
    "stream -> a chunk whose sticky abort flag is set writes nothing to the store.  Negative controls (a write before the "
    "test, the fill after the write, the fill over another tensor) refuted",
    f"{PY} c4_min/minparam_frames/proofs/check_lazy13.py --negative --out {out_dir}/lazy13_static.json",
    gpu=False, timeout=600, domain="the guard's code path (every chunk)", method="other", mem=2)
add(f"w11ns13{tag}-v11static-fp32", f"v11's static claims (S1-S5) on the frozen v13 commit {commit}",
    "STATIC (real built weights): check_v11's S1-S5 for the P / M / T kernels v13 runs (v13 = v12's kernels; only the "
    "scheduling around them changed); negative controls refuted",
    f"{PY} c4_min/minparam_frames/proofs/check_v11.py --kind fp32 --negative --out {out_dir}/v11static_fp32.json",
    gpu=False, timeout=3600, domain="every row type, class and structural head of the frame layout", method="other", mem=4)
add(f"w11ns13{tag}-front11-fp32", f"v11's reduced role check on the frozen v13 commit {commit}",
    "STATIC (real built weights, every summation order): the reduced role check implies the class premise; controls",
    f"{PY} c4_min/minparam_frames/proofs/check_front11.py --kind fp32 --negative --out {out_dir}/front11_fp32.json",
    gpu=False, timeout=1800, domain="every layout class, both distance wraps", method="EXH", mem=4)
CLAIM = ("TEST (shard {i}/4 of corpus88 + operand battery (2 random pairs per op) + micro programs incl. byte ops, on {dev};"
         " the prompt its own chunk, then 280-row chunks; buffers NaN-filled before every chunk; evaluator v13): every "
         "prediction == the reference token == v2's; on v12-kernel rows every lane the instrumented kernels record "
         "bit-identical to v2's final residual, every proven-zero lane exactly +0 in v2; every other row bit-identical on "
         "every lane; the caches' canonical entries == v2's after every chunk; every layout class and every opcode class "
         "covered in the shard")
for dev in ("cuda:1", "cuda:0"):
    d = dev.replace(":", "")
    for i in range(4):
        for mode in ([""] + (["retry"] if dev == "cuda:1" else [])):
            env = "NS7_POISON=1 " + ("NS5_FORCE_RETRY=1 " if mode == "retry" else "")
            out = f"{out_dir}/gate_v13{tag}_fp32_{d}{'_' + mode if mode else ''}_s{i}of4.json"
            add(f"w11ns13{tag}-gate-fp32-{d}{'-' + mode if mode else ''}-s{i}of4",
                f"frames GPU evaluator v13 (commit {commit}) on the Doom fp32 build, {dev}"
                + (" (every chunk re-evaluated in safe mode)" if mode else ""),
                CLAIM.format(i=i, dev=dev) + ("; mode: every chunk evaluated fast, discarded, evaluated again in safe mode"
                                              if mode else ""),
                f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v13 --what both --n-battery 2 "
                f"--shard {i}/4 --chunk 280 --dev {dev} --out {out}", timeout=10800)
    add(f"w11ns13{tag}-controls-fp32-{d}", f"v12's negative controls through v13 on {dev} (commit {commit})",
        "TEST (negative controls, each run over shard 0's programs until caught): a stale store slot, a wrong step tag, an "
        "overlay entry dropped, a byte-row cell removed, a memory-key cell removed from P, an IMM-class cell removed, a "
        "memory head pruned on LI, a stale committed-cache descriptor, a wrong draft token, a weight flip -- every one caught",
        f"NS7_POISON=1 flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v13 --what both --n-battery 2 "
        f"--shard 0/4 --chunk 280 --dev {dev} --controls --controls-only --out {out_dir}/controls_v13{tag}_fp32_{d}.json",
        timeout=10800)
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
base = (f"NS7_POISON=1 MERGE_V10_LANES=1 flock {LOCK} {PY} -m c4_min.minparam_frames.merge_gate --kind fp32 "
        f"--seed {S}/seed_e_fp32 --img {IMG} --compact --wordhex --k 70000 --dev cuda:1 --ev v13")
add(f"w11ns13{tag}-merge-head-fp32", "v13 merged input rows (head of the next chunk), fp32, Doom e8d9b910",
    "TEST (6 tool requests from the frame-0 seed): one chunk = a request's input rows + the next stream rows == the serial "
    "feeds on every lane both record, every prediction, the caches and next_pos",
    f"{base} --requests 6 --out {out_dir}/merge_head_fp32.json")
add(f"w11ns13{tag}-merge-cross-fp32", "v13 merged chunk ACROSS a request, fp32",
    "TEST (6 tool requests): one chunk = the input rows + the stream rows before the request + the rows after it == the "
    "serial feeds on every lane both record and every prediction, next_pos, and one further chunk equal",
    f"{base} --cross --requests 6 --out {out_dir}/merge_cross_fp32.json")
add(f"w11ns13{tag}-merge-ctl-byte-fp32", "control: one input byte changed in a merged chunk, fp32",
    "TEST (negative control): a merged chunk with one input byte changed differs from the serial feeds (caught)",
    f"{base} --requests 1 --tamper --out {out_dir}/merge_ctl_byte_fp32.json")
add(f"w11ns13{tag}-merge-ctl-boundary-fp32", "control: a chunk spanning a request with a visibility violation, fp32",
    "TEST (negative control): the request's boundary declared at the chunk end -> v13's in-kernel visibility check raises",
    f"{base} --cross --tamper-boundary --requests 1 --out {out_dir}/merge_ctl_boundary_fp32.json")
add(f"w11ns13{tag}-guard13-fp32", f"v13 lazy acceptance on the real store (commit {commit})",
    "TEST (4 x 2.1M-row chunks of the Doom stream from the frame-0 seed, cuda:1): a lazy chunk whose premise flag is set "
    "writes nothing to the store (canonical state == after the previous chunk); the rollback restores next_pos, n and "
    "every structural cache; the redo (eager) == the all-eager reference on predictions, store and caches; a lazy chunk "
    "with the premise clear == eager; control: the guard removed -> the store differs (caught)",
    f"flock {LOCK} {PY} analysis/doom_netspeed/r11/guard13_test.py --seed {S}/seed_e_fp32 --dev cuda:1 "
    f"--out {out_dir}/guard13.json", timeout=3600)
add(f"w11ns13{tag}-loopctl13-fp32", f"v13 loop mechanisms on Doom frames 1-3 (commit {commit})",
    "TEST (Doom e8d9b910 scripted frames 1-3 from the frame-0 reference checkpoint, cuda:1): v13 (lazy acceptance, copy "
    "stream, every small request deferred and crossed) == v12 stream hash and frames; an injected premise failure -> "
    "rollback, exact, same hash; the redo forced through the piecewise safe retry -> exact, same hash; controls caught: "
    "a retry piece's commit dropped, one bit of the uploaded records flipped, the drafter's first READ answer wrong",
    f"flock {LOCK} {PY} analysis/doom_netspeed/r11/loop_controls13.py --dev cuda:1 --out {out_dir}/loop_controls13.json",
    timeout=3600)
only = sys.argv[4] if len(sys.argv) > 4 else None
for job in jobs:
    if only and only not in job["id"]:
        continue
    tmp = q / f".{job['id']}.tmp"
    tmp.write_text(json.dumps(job, indent=1))
    os.replace(tmp, q / f"{job['id']}.json")
    print(job["id"])
