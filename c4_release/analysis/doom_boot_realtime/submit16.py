"""(wave 16) the gates for a commit that changes the DRIVER only (e1m1_faithful.gpu: the unseeded boot through the prefix cache
and the served workers; fast_segments: a leading boot segment).  *[draft -- AI-written, pending review]*

The change touches no evaluator, kernel-generator, verify-loop or drafter file.  So:
  * `evalid`     STATIC (CPU): every file under c4_min/ except the two driver files is byte-identical to the base commit
                 (3821c7064), whose netspeed gate (r14tw/submit14tw.py: 12 shards + controls on both GPUs, src_identity) is
                 PROVEN -- those jobs import neither changed file, so they are not re-run;
  * the jobs that DO run the changed files on the seeded path, unchanged in what they claim: `loopctl14` (e1m1_faithful.gpu,
    seeded, v14 mechanisms and controls) and the persistent-drafter gate `live` on both GPUs with its control
    (fast_segments --serve);
  * the new path: `boot` on both GPUs (boot_gate.py) and `boot-controls` (a corrupted boot token, a corrupted WAD byte and a
    wrong frame-0 seed must each be refused).
usage: submit16.py FROZEN_ROOT COMMIT TAG [REC8]      (REC8: the recorded boot-segment stream hash, first 8 hex digits)"""
import json
import os
import sys
from pathlib import Path

root, commit, tag = sys.argv[1], sys.argv[2], sys.argv[3]
rec = sys.argv[4] if len(sys.argv) > 4 else ""
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_boot_realtime/results/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
S = os.environ.get("S", "/dev/shm/w16boot")
BASE = "3821c7064"
T = f"w16boot{tag}"
jobs = []


def add(jid, target, claim, cmd, gpu=True, timeout=1500, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave16-boot-realtime agent"))


add(f"{T}-evalid", f"evaluator, kernel generators, verify loop and drafter unchanged by the boot change (commit {commit})",
    f"STATIC: every file under c4_release/c4_min/ of the frozen commit {commit} except minparam_frames/e1m1_faithful.py and "
    f"minparam_frames/fast_segments.py has the git blob id recorded from the base commit {BASE} (list written at freeze time by "
    "git ls-tree; checked against the frozen files' own bytes)",
    f"{PY} analysis/doom_boot_realtime/evalid.py --list {root}/base_{BASE}_c4min.lstree --out {out_dir}/evalid.json",
    gpu=False, timeout=300, domain="every file under c4_min/", method="other", mem=2)
add(f"{T}-loopctl14-fp32", f"v14 loop mechanisms on Doom frames 1-3 through the changed driver, seeded path, fp32 (commit {commit})",
    "TEST (Doom e8d9b910 scripted frames 1-3 from the frame-0 reference checkpoint, cuda:1, production settings): v14 == v13 "
    "stream hash and frames; the same hash with v12's kernels and with the synchronous stream hash; injected premise failures "
    "-> rollback, exact, same hash; the input-row kernel's dense fallback; the piecewise safe retry; controls caught: the "
    "input-row kernel with a weight halved / a head dropped, a shifted static record field, a retry piece's commit dropped, a "
    "flipped record bit, a wrong READ answer; two alterations the token stream cannot show recorded as such",
    f"NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_netspeed/r12/loop_controls14.py --kind fp32 --dev cuda:1 "
    f"--work {S}/lc14 --out {out_dir}/loop_controls14_fp32.json", timeout=5400)
for dev in ("cuda:0", "cuda:1"):
    d = dev.replace(":", "")
    add(f"{T}-live-{d}", f"persistent drafter through the changed fast_segments, seeded: two jobs of two segments, {dev} (commit {commit})",
        "TEST (fp32 8b5d4fe1, e8d9b910, NS15_LIVE_DRAFT=1, one served worker): every job accepted: 110/110 frames == refvm, the "
        "seam at 55 equal, segment stream hashes == the recorded ones (21c76e45 / a9101f3f); the drafter process the same across "
        "the four segments; no psm_* block outlives the worker",
        f"S={S} NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_netspeed/r14tw/live_gate.py --dev {dev} --out {out_dir}/live_gate_{d}.jsonl")
    add(f"{T}-boot-{d}", f"unseeded boot through v14 and a served worker, {dev} (commit {commit})",
        "TEST (fp32 8b5d4fe1, e8d9b910, walk_7 keys, one served worker with the kept drafter, two jobs of bounds boot,0,2, NS16_MAX_MERGE=65536): each "
        "boot segment starts at step 0 of the image with no seed (0 memory frames, 0 seed tokens; the program prefix from the "
        "prefix cache, the prompt's 36 fixed seed tokens), every one of its 3,865,055,950 tokens compared by the network, frame 0 "
        "== the reference; the seam at step 110,430,170 equal (network-derived memory words, tool state, input rows, last frame "
        "== the state the frame-0 segment is seeded with); frames 1-2 == the reference; the two jobs' boot stream hashes equal"
        + (f" and == the recorded {rec}" if rec else "") + "; no psm_* block outlives the worker",
        f"S={S} NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_boot_realtime/boot_gate.py --dev {dev} "
        + (f"--rec {rec} " if rec else "") + f"--out {out_dir}/boot_gate_{d}.jsonl")
add(f"{T}-boot-controls-cuda1", f"negative controls of the unseeded boot (commit {commit})",
    "TEST (negative controls, each must be refused): one bit of one drafted boot token flipped at step 1,000,000 and at step "
    "S0 - 5,000 -> the run fails at exactly that token; the drafter's 200th READ answer (a WAD byte of the level load) wrong, and its "
    "first READ answer of 16,385 bytes or more wrong (inside a chunk under NS16_MAX_MERGE=65536) -> the run fails each time; the frame-0 segment seeded with one wrong memory word -> the seam after the boot unequal, not accepted",
    f"S={S} NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_boot_realtime/boot_gate.py --dev cuda:1 --controls "
    f"--out {out_dir}/boot_controls.jsonl", timeout=3000)

n0 = len(list(q.glob("*.json"))) if q.exists() else 0
for j in jobs:
    tmp = q / f".{j['id']}.tmp"
    tmp.write_text(json.dumps(j))
    os.replace(tmp, q / f"{j['id']}.json")
print(f"submitted {len(jobs)} jobs ({n0} pending before):")
for j in jobs:
    print(" ", j["id"], "gpu" if j["gpu"] else "cpu", j["timeout_s"])
