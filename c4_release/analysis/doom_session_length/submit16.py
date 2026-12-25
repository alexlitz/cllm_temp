"""wave 16 (session length): the queue jobs for the session-length images sl2 / sl3 (NOTES.md).  The images are new
programs; the evaluator, the kernels, the drafter and the loop are the gated ones of wave 15 (no change), so the jobs
are the IMAGE's: its frame gates on the reference VM, one machine life of 6,000 frames through the fp32 network past
the old images' end (frame 2,491), and the live-keys gate and its negative control on the new image.
*[draft -- AI-written, pending review]*
usage: submit16.py FROZEN_ROOT COMMIT TAG [ONLY,...]   (the mirror libraries, prefix caches and frame-0 checkpoints of both images
must exist: net.sh ref / mirror)"""
import json
import os
import sys
from pathlib import Path

root, commit, tag = sys.argv[1], sys.argv[2], sys.argv[3]
cr = f"{root}/c4_release"
SL = "analysis/doom_session_length"
q = Path.home() / "c4_runs/proof_queue/pending"
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
MY = str(Path.home() / "c4_runs/wave16_session_length")
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
LOCK1 = "/home/alexlitz/c4_runs/gpu1_long.lock"
SHA = {n: json.loads((Path(cr) / SL / "images" / f"{n}.c4img.json").read_text())["sha256"] for n in ("sl2", "sl3")}
T = f"w16sl{tag}"
jobs = []


def add(jid, target, claim, cmd, gpu=True, timeout=1800, mem=6, threads=2):
    jobs.append(dict(id=jid, target=target, claim=claim, method="TEST", domain="sampled", cwd=cr, cmd=cmd, threads=threads,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave16-session-length agent"))


for n in ("sl2", "sl3"):
    img, s8 = f"{SL}/images/{n}.c4img", SHA[n][:8]
    add(f"{T}-framegates-{n}", f"session-length image {n} ({s8}): frame gates on the reference VM (commit {commit})",
        f"TEST (frame reference frref, image {SHA[n]}): scripted frames 0-25 == native in the compact and the full translation "
        "(26/26 each); walk_7 and combat_7 frames 0-1099 == the faithful image's frames (1,100/1,100 each)",
        f"{PY} {SL}/gates_job.py {img} {n} {s8}", gpu=False, timeout=2400, mem=4, threads=4)
    dev = "cuda:0" if n == "sl2" else "cuda:1"
    pre = "" if dev == "cuda:0" else f"flock {LOCK1} "
    add(f"{T}-net-{n}-mix6000", f"session-length image {n} ({s8}): ONE machine life of 6,000 frames through the fp32 network on {dev} (commit {commit})",
        f"TEST (fp32 8b5d4fe1, evaluator v14, native drafter, one worker on {dev}, seeded once at the image's frame-0 reference "
        f"checkpoint; key log keys_mix7_70000.bin = walk_7 / combat_7 batches cyclically): frames 1-6000 in ONE life (the old images' "
        "input region is full at frame 2,491-2,730): the network accepted every token (exact), every frame's sha256 == "
        "e8d9b910's frame on the frame reference for the same key log",
        f"KEYS={cr}/{SL}/keys_mix7_70000.bin WANT={cr}/{SL}/results/want_mix7_e8d9b910_6001.json CKDIR={MY}/refck_{n}_mix7 "
        f"PREFIX={MY}/prefix_{n}_fp32.pkl {pre}{PY} {SL}/net_gate.py "
        f"{img} {n}q 6000 --sha {s8} --dev {dev}", timeout=3000)
ENV = (f"LLMVM_IMG={cr}/{SL}/images/sl2.c4img LLMVM_PREFIX={MY}/prefix_sl2_fp32.pkl LLMVM_CKPT={MY}/refck_sl2_idle/frame00_read.pkl "
       "LLMVM_INPUT_MARGIN=131072 ")
KCLAIM = (f"TEST (fp32 8b5d4fe1, image sl2 {SHA['sl2'][:8]}, one live session of 20 s from the frame-0 seed, the ported random peer at "
          "250 ms, lead 1): the session accepted with key events committed; its committed key log replayed on the reference VM gives "
          "the hash of every verified frame; the log through the NON-live pipeline: accepted, every frame equal")
add(f"{T}-keys-cuda0-sl2", f"live keys on the session-length image sl2, one GPU cuda:0 (commit {commit})", KCLAIM,
    f"{ENV}flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:0 --seconds 20 --out {SL}/results/live_keys_sl2_cuda0_q.json",
    timeout=1500)
add(f"{T}-keys-ctl-sl2", f"control of the live-keys path on sl2: the drafter's copy of one committed batch altered (commit {commit})",
    "TEST (negative control NS15_LIVE_CTL_BATCH=60 on image sl2): caught = the run refused, or the draft repaired with the rejection on "
    "record and every verified frame equal to the reference replay of the committed log",
    f"{ENV}flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:0 --seconds 20 --control --out {SL}/results/live_keys_sl2_ctl_q.json",
    timeout=1500)
only = sys.argv[4].split(",") if len(sys.argv) > 4 else None     # optional: only the jobs whose id contains one of these
for j in jobs:
    if only and not any(o in j["id"] for o in only):
        continue
    tmp = q / f".{j['id']}.tmp"
    tmp.write_text(json.dumps(j, indent=1))
    os.replace(tmp, q / f"{j['id']}.json")
    print(j["id"], j["timeout_s"])
print(len(jobs), "jobs")
