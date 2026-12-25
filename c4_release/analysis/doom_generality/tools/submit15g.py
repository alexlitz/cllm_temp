"""wave 15 (generality): the gates for a commit that changes (1) fast_segments.py's verdict (a duplicate frame report of the
last segment counts once) and (2) gpu_frames13.py's safe retry of a TOKEN chunk (piecewise, as records chunks since v13).
As r14tw/submit14tw.py for fp32 8b5d4fe1, evaluator v14: the netspeed gate (4 shards per GPU, every chunk also re-run in
safe mode on cuda:1) and its negative controls on both GPUs, the generated fp32 kernel source unchanged (src_identity),
loop_controls14 -- and the job that exercises the new path: analysis/doom_generality/tools/gate_tok_piece.sh (mzoom at the
default chunk exact, brick with every chunk forced to safe mode exact, the piece_nocommit_tok control caught).
*[draft -- AI-written, pending review]*
usage: submit15g.py FROZEN_ROOT COMMIT TAG      (freeze15g.sh COMMIT makes FROZEN_ROOT)"""
import json
import os
import sys
from pathlib import Path

root, commit, tag = sys.argv[1], sys.argv[2], sys.argv[3]
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_generality/results/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
jobs = []
T = f"w15g{tag}"
AUTHOR = "wave15-generality agent"


def add(jid, target, claim, cmd, gpu=True, timeout=1150, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author=AUTHOR))


GCLAIM = ("TEST (shard {i}/4 of corpus88 + operand battery (2 random pairs per op) + micro programs incl. byte ops, on {dev};"
          " the prompt its own chunk, then 280-row chunks; buffers NaN-filled before every chunk; evaluator v14, kernel "
          "options tok + fcarry; build fp32 8b5d4fe1): every prediction == the reference token == v2's; on kernel rows every "
          "lane the instrumented kernels record bit-identical to v2's final residual, every proven-zero lane exactly +0 in v2; "
          "every other row bit-identical on every lane; the caches' canonical entries == v2's after every chunk; every layout "
          "class and every opcode class covered in the shard")
for dev in ("cuda:0", "cuda:1"):
    d = dev.replace(":", "")
    for i in range(4):
        for mode in ([""] + (["retry"] if dev == "cuda:1" else [])):
            env = "NS7_POISON=1 " + ("NS5_FORCE_RETRY=1 " if mode == "retry" else "")
            out = f"{out_dir}/gate_v14_fp32_{d}{'_' + mode if mode else ''}_s{i}of4.json"
            add(f"{T}-gate-fp32-{d}{'-' + mode if mode else ''}-s{i}of4",
                f"frames GPU evaluator v14 (commit {commit}) on the Doom fp32 build, {dev}"
                + (" (every chunk re-evaluated in safe mode)" if mode else ""),
                GCLAIM.format(i=i, dev=dev) + ("; mode: every chunk evaluated fast, discarded, evaluated again in safe mode" if mode else ""),
                f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v14 --kind fp32 --what both "
                f"--n-battery 2 --shard {i}/4 --chunk 280 --dev {dev} --out {out}")
for dev in ("cuda:0", "cuda:1"):
    d = dev.replace(":", "")
    add(f"{T}-controls-fp32-{d}", f"negative controls through v14's kernels on {dev}, fp32 (commit {commit})",
        "TEST (negative controls, each run over shard 0's programs until caught; the list is netspeed_gate12.control_list "
        "for the build): stale store slot, wrong step tag, overlay entry dropped, byte-row cell removed, memory-key cell "
        "removed from P, IMM-class cell removed, memory head pruned on LI, stale cache descriptor, wrong draft token, weight "
        "flip, carried fetch weight halved, carried fetch immediate + 1 -- every one caught",
        f"NS7_POISON=1 flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v14 --kind fp32 --what both "
        f"--n-battery 2 --shard 0/4 --chunk 280 --dev {dev} --controls --controls-only --out {out_dir}/controls_v14_fp32_{d}.json",
        timeout=1800)
add(f"{T}-srcid-fp32", f"fp32 generated kernel source unchanged (commit {commit})",
    "STATIC: the generated source of every fp32 module (v11 / v12 / v14 P-M-T with and without the record build, the "
    "input-row kernel, one control build) is byte-identical between this commit's gen11.py and the base commit's "
    "(f4be85375) on the same runner",
    f"{PY} analysis/doom_netspeed/r13/src_identity.py --base f4be85375 --base-file {root}/gen11_base_f4be85375c.py --dev cuda:0 "
    f"--out {out_dir}/src_identity_fp32.json", timeout=900, domain="9 generated modules", method="other")
add(f"{T}-loopctl14-fp32", f"v14 loop mechanisms on Doom frames 1-3, fp32 (commit {commit})",
    "TEST (Doom e8d9b910 scripted frames 1-3 from the frame-0 reference checkpoint, cuda:1, production settings): v14 == v13 "
    "stream hash and frames; the same hash with v12's kernels and with the synchronous stream hash; an injected premise failure "
    "in a records chunk and in a MERGED lazy chunk -> rollback, exact, same hash; the input-row kernel's premise forced to fail on "
    "every feed -> the dense fallback, exact, same hash; the piecewise safe retry -> exact; controls caught: the input-row kernel "
    "with a weight halved / a head dropped, a shifted static record field, a retry piece's commit dropped, a flipped record bit, "
    "a wrong READ answer; two alterations the token stream cannot show recorded as such",
    f"NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_netspeed/r12/loop_controls14.py --kind fp32 --dev cuda:1 "
    f"--out {out_dir}/loop_controls14_fp32.json", timeout=5400)
add(f"{T}-tokpiece-fp32", f"the token-chunk piecewise safe retry on non-Doom programs (commit {commit})",
    "TEST (fp32 8b5d4fe1, v14, cuda:1, the default 16.8M-row chunk): mzoom frames 1-16 -- the run that ran out of GPU memory "
    "before the change -- exact, every frame == the frame reference, stream hash == the 8.4M-row-chunk run's (f867fdff...), the "
    "token-chunk piecewise path used at least once; brick frames 1-10 with every chunk forced to safe mode (NS5_FORCE_RETRY=1): "
    "exact, frames == the reference, the same stream hash as the unforced run, >= 1 token piece and >= 2 safe retries; control "
    "NS13_CTL=piece_nocommit_tok=1 (the commit between the token pieces dropped): caught (the run is not exact or fails); "
    "without the change (NS13_SAFE_PIECE_TOK=0) the mzoom run fails (no exact result)",
    f"DEV=cuda:1 bash analysis/doom_generality/tools/gate_tok_piece.sh {out_dir}/gate_tok_piece_fp32.json",
    timeout=2400)
add(f"{T}-segments-accept", f"fast_segments' verdict on light-frame programs (commit {commit})",
    "TEST (CPU): collect_frames counts a frame reported twice with one hash once and accepts; a wrong hash, two hashes for one "
    "index or a missing index fail; the rule it replaced rejects the duplicate report (tests/test_fast_segments_collect.py)",
    f"{PY} tests/test_fast_segments_collect.py", gpu=False, timeout=120, domain="6 cases", method="other")

# ONLY=id1,id2 (job ids without the tag prefix) resubmits a subset -- e.g. jobs that timed out waiting for the bench lock on
# a busy machine -- and WAIT_S adds lock-wait allowance to every timeout
only = [x for x in os.environ.get("ONLY", "").split(",") if x]
if only:
    jobs = [j for j in jobs if j["id"][len(T) + 1:] in only]
for j in jobs:
    j["timeout_s"] += int(os.environ.get("WAIT_S", "0"))
n0 = len(list(q.glob("*.json"))) if q.exists() else 0
for j in jobs:
    tmp = q / f".{j['id']}.tmp"
    tmp.write_text(json.dumps(j))
    os.replace(tmp, q / f"{j['id']}.json")
print(f"submitted {len(jobs)} jobs ({n0} pending before):")
for j in jobs:
    print(" ", j["id"], "gpu" if j["gpu"] else "cpu", j["timeout_s"])
