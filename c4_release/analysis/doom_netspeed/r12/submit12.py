"""round 12: submit v14's gates and proofs to the proof queue.  *[draft -- AI-written, pending review]*
  * check_in14 (CPU): the input-row kernel's closure / no-other-entry / head / step-lane / -0 claims and the kernel
    options' claims (static record fields, position wrap, fetch table, fetch carry), negative controls;
  * check_lazy13, check_v11, check_front11 (CPU) on the frozen commit: v14 keeps v13's guard and v11's P / M / T rows;
  * netspeed_gate12 --ev v14 (NS7_POISON=1, the prompt its own chunk, then 280-row chunks): 4 shards on cuda:1 and
    cuda:0, every chunk forced through the safe retry on cuda:1; per-class coverage; v12's controls + the fetch-carry
    control on each device;
  * merge_gate --ev v14 (MERGE_V14_IN=1: the input rows through k14_in): merged chunks (head, across a request) ==
    serial; controls: input byte, boundary, and the input-row kernel's own (a weight halved, a head dropped, a cell
    removed);
  * cmp14 (GPU): the record-mode paths (static record fields, lazy records chunks with and without the prediction
    array, merged request chunks as lazy records chunks) == v13's token-mode serial feeds on the Doom stream; controls;
  * guard13_test (GPU) through V14Runner; loop_controls14 (GPU): the loop's mechanisms and controls on Doom frames 1-3.
usage: submit12.py FROZEN_ROOT COMMIT [TAG] [ONLY]"""
import json
import os
import sys
from pathlib import Path

root, commit = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results12/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
S = "/dev/shm/w14"
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
jobs = []
T = f"w13ns14{tag}"


def add(jid, target, claim, cmd, gpu=True, timeout=7200, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave13-doom-netspeed14 agent"))


add(f"{T}-in14-static", f"v14's static claims (commit {commit})",
    "STATIC (real built weights, fp32 8b5d4fe1): I1 the input-row kernel evaluates every non-step cell that writes a lane "
    "its memory entry's K / V maps, its role check or an evaluated cell reads (own traversal of the spec, no zero claims); "
    "I2 with every role lane exactly 0 the support flag of every head but the memory heads is exactly 0 on an input row; "
    "I3 the heads inside the closure are non-step constant-query flag heads; I4 no step-scoped cell writes a role lane, "
    "role lanes final before the kernel's check, step cells after the step lane is final; I5 no -0.0 embedding entry on "
    "input tokens, Uflow(float32) > 103.9; T1 static record fields == tokv11's arithmetic; T2 position wrap; T3 fetch "
    "table == binary search; F1 the fetch head evaluated with its query held by P's step row and every M step class.  "
    "Negative controls N1-N10 refuted",
    f"{PY} c4_min/minparam_frames/proofs/check_in14.py --kind fp32 --negative --out {out_dir}/in14_static.json",
    gpu=False, timeout=900, domain="the input-row class (256 tokens), every head, the bounded index domains named in the "
    "script (T1: off in [-140, 140], k < 64; T2: three periods; T3: subsets of <= 4 of 14 hashes)", method="EXH", mem=4)
add(f"{T}-lazy13-static", f"v13's store-write guard on the frozen v14 commit {commit}",
    "STATIC (the real sources ht12.cu, gpu_frames12.py, gpu_frames13.py): G1-G4 -- a chunk whose sticky abort flag is set "
    "writes nothing to the store (v14's lazy chunks, merged ones included, commit through the same guarded path); "
    "negative controls refuted",
    f"{PY} c4_min/minparam_frames/proofs/check_lazy13.py --negative --out {out_dir}/lazy13_static.json",
    gpu=False, timeout=600, domain="the guard's code path (every chunk)", method="other", mem=2)
add(f"{T}-v11static-fp32", f"v11's static claims (S1-S5) on the frozen v14 commit {commit}",
    "STATIC (real built weights): check_v11's S1-S5 for the P / M / T rows v14 evaluates (the same evaluated cell sets; "
    "the kernel options change how a token, the fetch result are obtained, not which cells run); negative controls refuted",
    f"{PY} c4_min/minparam_frames/proofs/check_v11.py --kind fp32 --negative --out {out_dir}/v11static_fp32.json",
    gpu=False, timeout=3600, domain="every row type, class and structural head of the frame layout", method="other", mem=4)
add(f"{T}-front11-fp32", f"v11's reduced role check on the frozen v14 commit {commit}",
    "STATIC (real built weights, every summation order): the reduced role check implies the class premise; controls",
    f"{PY} c4_min/minparam_frames/proofs/check_front11.py --kind fp32 --negative --out {out_dir}/front11_fp32.json",
    gpu=False, timeout=1800, domain="every layout class, both distance wraps", method="EXH", mem=4)
CLAIM = ("TEST (shard {i}/4 of corpus88 + operand battery (2 random pairs per op) + micro programs incl. byte ops, on {dev};"
         " the prompt its own chunk, then 280-row chunks; buffers NaN-filled before every chunk; evaluator v14, kernel "
         "options tok + fcarry): every prediction == the reference token == v2's; on kernel rows every lane the "
         "instrumented kernels record bit-identical to v2's final residual, every proven-zero lane exactly +0 in v2; every "
         "other row bit-identical on every lane; the caches' canonical entries == v2's after every chunk; every layout "
         "class and every opcode class covered in the shard")
for dev in ("cuda:1", "cuda:0"):
    d = dev.replace(":", "")
    for i in range(4):
        for mode in ([""] + (["retry"] if dev == "cuda:1" else [])):
            env = "NS7_POISON=1 " + ("NS5_FORCE_RETRY=1 " if mode == "retry" else "")
            out = f"{out_dir}/gate_v14{tag}_fp32_{d}{'_' + mode if mode else ''}_s{i}of4.json"
            add(f"{T}-gate-fp32-{d}{'-' + mode if mode else ''}-s{i}of4",
                f"frames GPU evaluator v14 (commit {commit}) on the Doom fp32 build, {dev}"
                + (" (every chunk re-evaluated in safe mode)" if mode else ""),
                CLAIM.format(i=i, dev=dev) + ("; mode: every chunk evaluated fast, discarded, evaluated again in safe mode"
                                              if mode else ""),
                f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v14 --what both --n-battery 2 "
                f"--shard {i}/4 --chunk 280 --dev {dev} --out {out}", timeout=10800)
    add(f"{T}-controls-fp32-{d}", f"negative controls through v14's kernels on {dev} (commit {commit})",
        "TEST (negative controls, each run over shard 0's programs until caught): a stale store slot, a wrong step tag, an "
        "overlay entry dropped, a byte-row cell removed, a memory-key cell removed from P, an IMM-class cell removed, a "
        "memory head pruned on LI, a stale committed-cache descriptor, a wrong draft token, a weight flip, the carried "
        "fetch weight halved (absorbed by M's run-time premises: recorded as such), the carried fetch immediate + 1 "
        "(premises hold: caught by the comparison) -- every one caught",
        f"NS7_POISON=1 flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v14 --what both --n-battery 2 "
        f"--shard 0/4 --chunk 280 --dev {dev} --controls --controls-only --out {out_dir}/controls_v14{tag}_fp32_{d}.json",
        timeout=10800)
base = (f"NS7_POISON=1 MERGE_V10_LANES=1 MERGE_V14_IN=1 flock {LOCK} {PY} -m c4_min.minparam_frames.merge_gate --kind fp32 "
        f"--seed {S}/seed_e_fp32 --img {IMG} --compact --wordhex --k 70000 --dev cuda:1 --ev v14")
add(f"{T}-merge-head-fp32", "v14 merged input rows (head of the next chunk; the input rows through k14_in), fp32, Doom e8d9b910",
    "TEST (6 tool requests from the frame-0 seed): one chunk = a request's input rows + the next stream rows == the serial "
    "feeds: on the input rows every lane the input-row kernel records bit-identical to the dense path's residual (and it "
    "records at least the memory entry's lanes); on the stream rows every lane both record, every prediction; the caches "
    "and next_pos",
    f"{base} --requests 6 --out {out_dir}/merge_head_fp32.json")
add(f"{T}-merge-cross-fp32", "v14 merged chunk ACROSS a request, fp32",
    "TEST (6 tool requests): one chunk = the input rows (k14_in) + the stream rows before the request + the rows after it "
    "== the serial feeds on every recorded lane and every stream prediction, next_pos, and one further chunk equal",
    f"{base} --cross --requests 6 --out {out_dir}/merge_cross_fp32.json")
add(f"{T}-merge-ctl-byte-fp32", "control: one input byte changed in a merged chunk, fp32",
    "TEST (negative control): a merged chunk with one input byte changed differs from the serial feeds (caught)",
    f"{base} --requests 1 --tamper --out {out_dir}/merge_ctl_byte_fp32.json")
add(f"{T}-merge-ctl-boundary-fp32", "control: a chunk spanning a request with a visibility violation, fp32",
    "TEST (negative control): the request's boundary declared at the chunk end -> the in-kernel visibility check raises",
    f"{base} --cross --tamper-boundary --requests 1 --out {out_dir}/merge_ctl_boundary_fp32.json")
for nm, ctl in (("inw", "in_w=instart#158"), ("indrop", "in_drophead=instart#158"), ("incell", "dropcell=IN:square#188")):
    add(f"{T}-merge-ctl-{nm}-fp32", f"control: the input-row kernel with {ctl}, fp32",
        f"TEST (negative control {ctl}): the merged chunk (input rows through the altered k14_in) differs from the serial "
        "feeds (caught by the recorded lanes / the caches)",
        f"NS14_IN_CTL='{ctl}' {base} --requests 1 --expect-fail --out {out_dir}/merge_ctl_{nm}_fp32.json")
c14 = (f"flock {LOCK} {PY} analysis/doom_netspeed/r12/cmp14.py --seed {S}/seed_e_fp32 --img {IMG} --dev cuda:1")
add(f"{T}-cmp14-fp32", f"v14 record-mode paths == v13 token-mode serial feeds (commit {commit})",
    "TEST (the Doom stream from the frame-0 seed through 6 tool requests, 2.1M-row chunks, cuda:1): every plain chunk as a "
    "lazy records chunk (static record fields, fetch carried, no prediction array), every request as a merged lazy records "
    "chunk (alternately across the request / its answer as ready rows): premise flags clear, no mismatch against the "
    "reference tokens, every cache byte-identical to v13's (eager token chunks, input rows fed serially through the "
    "dense path) after every commit, next_pos equal",
    f"{c14} --requests 6 --out {out_dir}/cmp14.json", timeout=3600)
add(f"{T}-cmp14-preds-fp32", f"the same with the prediction array kept (commit {commit})",
    "TEST (as cmp14, 4 requests, NS14_NOPRED=0): additionally every stream prediction of v14's record-mode kernels == v13's",
    f"{c14} --requests 4 --preds --out {out_dir}/cmp14_preds.json", timeout=3600)
for ctl in ("tok_bad", "byte", "boundary", "in_w", "in_drop"):
    add(f"{T}-cmp14-ctl-{ctl}-fp32", f"control {ctl} of the record-mode comparison",
        f"TEST (negative control {ctl}): caught (a mismatch, a failed premise or differing caches)",
        f"{c14} --requests 2 --ctl {ctl} --out {out_dir}/cmp14_ctl_{ctl}.json", timeout=3600)
add(f"{T}-guard13-fp32", f"lazy acceptance on the real store through V14Runner (commit {commit})",
    "TEST (4 x 2.1M-row chunks of the Doom stream from the frame-0 seed, cuda:1, v14's kernels): a lazy chunk whose "
    "premise flag is set writes nothing to the store; the rollback restores next_pos, n and every structural cache; the "
    "redo == the all-eager reference; a lazy chunk with the premise clear == eager; control: the guard removed -> caught",
    f"GUARD_EV=v14 flock {LOCK} {PY} analysis/doom_netspeed/r11/guard13_test.py --seed {S}/seed_e_fp32 --dev cuda:1 "
    f"--out {out_dir}/guard13.json", timeout=3600)
add(f"{T}-loopctl14-fp32", f"v14 loop mechanisms on Doom frames 1-3 (commit {commit})",
    "TEST (Doom e8d9b910 scripted frames 1-3 from the frame-0 reference checkpoint, cuda:1, production settings): v14 == "
    "v13 stream hash and frames; the same hash with v12's kernels (no option) and with the synchronous stream hash; an "
    "injected premise failure in a records chunk and in a MERGED lazy chunk -> rollback, exact, same hash; the input-row "
    "kernel's premise forced to fail on every feed -> the dense fallback, exact, same hash; the redo through the "
    "piecewise safe retry -> exact; controls caught: the input-row kernel with a weight halved / a head dropped, "
    "a shifted static record field, a retry piece's commit dropped, one bit of the uploaded records flipped, "
    "the drafter's first READ answer wrong; two alterations of the input-row kernel the token stream cannot show, "
    "recorded as such: its index cell removed (the store's commit check refuses the duplicate keys, every merged chunk "
    "falls back, exact) and a squared-key cell removed (no lookup of the run changes: exact, no fallback -- caught by "
    "merge_gate's lane comparison, not here)",
    f"flock {LOCK} {PY} analysis/doom_netspeed/r12/loop_controls14.py --dev cuda:1 --out {out_dir}/loop_controls14.json",
    timeout=5400)
only = sys.argv[4] if len(sys.argv) > 4 else None
for job in jobs:
    if only and only not in job["id"]:
        continue
    tmp = q / f".{job['id']}.tmp"
    tmp.write_text(json.dumps(job, indent=1))
    os.replace(tmp, q / f"{job['id']}.json")
    print(job["id"])
