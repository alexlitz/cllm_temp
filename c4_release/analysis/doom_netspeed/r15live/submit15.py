"""wave 15 (live keys): the gates for a commit that changes the loop's HOST side for live sessions (fastdraft.c fd_req_flush,
fastdraft.py: a chunk ends before a READ whose batch is not committed and the child waits outside the fast pass; doom_e1m1.py
BatchPending; fast_verify4.py: the run's deadline; e1m1_faithful.py: the orchestrator's hooks).  The jobs of r14tw/submit14tw.py
(netspeed gate 4 shards per GPU + the safe-mode retries, its negative controls on both GPUs, src_identity, loop_controls14,
the persistent drafter's gates incl. the sustained ones and their control) -- the NON-live path must be what it was -- plus
the live-keys gates (r15live/live_keys_gate.py): a live session on each GPU and on two GPUs (leader / follower), each checked
against the reference VM's replay of its committed log and against the non-live pipeline's replay, and the negative control
(the drafter's copy of one batch altered).  *[draft -- AI-written, pending review]*
usage: submit15.py FROZEN_ROOT COMMIT TAG"""
import json
import os
import sys
from pathlib import Path

root, commit, tag = sys.argv[1], sys.argv[2], sys.argv[3]
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results15/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
jobs = []
T = f"w15live{tag}"
ENVP = "PYTHONHASHSEED=0 LLMVM_SIGNED_DIVMOD=1 "
KNOBS = "NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker "


def add(jid, target, claim, cmd, gpu=True, timeout=1150, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave15-live-input agent"))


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
add(f"{T}-srcid-fp32", f"fp32 generated kernel source unchanged by the host-side change (commit {commit})",
    "STATIC: the generated source of every fp32 module (v11 / v12 / v14 P-M-T with and without the record build, the "
    "input-row kernel, one control build) is byte-identical between this commit's gen11.py and the base commit's "
    "(ce8a9c65c) on the same runner",
    f"{PY} analysis/doom_netspeed/r13/src_identity.py --base ce8a9c65c --base-file {root}/gen11_base_ce8a9c65c.py --dev cuda:0 "
    f"--out {out_dir}/src_identity_fp32.json", timeout=900, domain="9 generated modules", method="other")
add(f"{T}-loopctl14-fp32", f"v14 loop mechanisms on Doom frames 1-3 with the round-14 host-side knobs ON, fp32 (commit {commit})",
    "TEST (Doom e8d9b910 scripted frames 1-3 from the frame-0 reference checkpoint, cuda:1, production settings, "
    "NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker): v14 == v13 stream hash and frames; the same "
    "hash with v12's kernels and with the synchronous stream hash; an injected premise failure in a records chunk and in a "
    "MERGED lazy chunk -> rollback, exact, same hash; the input-row kernel's premise forced to fail on every feed -> the "
    "dense fallback, exact, same hash; the piecewise safe retry -> exact; controls caught: the input-row kernel with a weight "
    "halved / a head dropped, a shifted static record field, a retry piece's commit dropped, a flipped record bit, a wrong "
    "READ answer; two alterations the token stream cannot show recorded as such",
    f"NS_NO_FINAL_CKPT=1 {KNOBS}flock {LOCK} {PY} analysis/doom_netspeed/r12/loop_controls14.py --kind fp32 --dev cuda:1 "
    f"--out {out_dir}/loop_controls14_fp32.json", timeout=5400)

# (round 15) the persistent drafter: two jobs of two segments through one worker (the kept drafter reset in place), both GPUs,
# and its negative control (stale pages not zeroed -> the next segment's draft must be refused)
if True:
    for dev in ("cuda:0", "cuda:1"):
        add(f"{T}-live-{dev.replace(':', '')}", f"persistent drafter: two jobs of two segments through one served worker, {dev} (commit {commit})",
            "TEST (fp32 8b5d4fe1, e8d9b910, NS15_LIVE_DRAFT=1, one served worker): segments 2-4 start by resetting the kept drafter process in place "
            "(fd_reset); every job accepted: 110/110 frames == refvm, the seam at 55 equal, segment stream hashes == the recorded ones; the drafter "
            "process the same across the four segments; no psm_* block outlives the worker",
            f"NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_netspeed/r14tw/live_gate.py --dev {dev} --out {out_dir}/live_gate_{dev.replace(':', '')}.jsonl",
            timeout=1500, mem=6)
    if True:
        for dev in ("cuda:0", "cuda:1"):
            add(f"{T}-live-long-{dev.replace(':', '')}", f"persistent drafter, sustained: two 1,099-frame jobs back to back through one worker, {dev} (commit {commit})",
                "TEST (fp32 8b5d4fe1, e8d9b910, NS15_LIVE_DRAFT=1, one served worker, two jobs of frames 1-1099 = 550 / 549 back to back): the second "
                "job's first segment resets the kept drafter after a long run (more rounds than the ring holds -- the former hang); every job "
                "accepted: 1099/1099 frames == refvm, the seam at 550 equal; per-quarter rates reported; no psm_* block outlives the worker",
                f"NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_netspeed/r14tw/live_gate.py --dev {dev} --long --out {out_dir}/live_long_{dev.replace(':', '')}.jsonl",
                timeout=2400, mem=6)
    add(f"{T}-live-ctl-cuda1", f"control of the persistent drafter's reset: stale pages not zeroed (commit {commit})",
        "TEST (negative control NS15_LIVE_CTL=1): fd_reset leaves the previous segment's pages in the drafter's copies; the next segment's draft is "
        "then wrong and the network's comparison must FAIL a job (caught)",
        f"NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_netspeed/r14tw/live_gate.py --dev cuda:1 --control --out {out_dir}/live_gate_ctl.jsonl",
        timeout=1500, mem=6)

# (wave 15) the live-keys path
LOCK1 = "/home/alexlitz/c4_runs/gpu1_long.lock"
KCLAIM = ("TEST (fp32 8b5d4fe1, e8d9b910, fresh worker process(es), from the frame-0 seed, the ported random peer at 250 ms, lead 1, 20 s): the live "
          "session is accepted by the network (no contradicted token in the accepted stream), key events committed, at least 20 frames; its committed key "
          "log replayed on the reference VM gives the hash of every frame the session verified; the same log through the NON-live pipeline "
          "(--keys FILE) is accepted with every frame equal to the reference's and to the live session's")
for dev in ("cuda:0", "cuda:1"):
    d = dev.replace(":", "")
    add(f"{T}-keys-{d}", f"live keys, one GPU ({dev}) (commit {commit})", KCLAIM,
        f"flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev {dev} --seconds 20 --out {out_dir}/live_keys_{d}.json", timeout=1200)
add(f"{T}-keys-two", f"live keys, two GPUs: leader cuda:1, follower cuda:0 (commit {commit})",
    KCLAIM + "; two GPUs: the leader commits by the lead rule, the follower (the displayed session) waits for the commits at every READ; both "
    "accepted, every common frame identical on the two GPUs, the leader at most 4 frames ahead of the follower at the end",
    f"flock {LOCK1} flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:1 --dev2 cuda:0 --two --seconds 20 "
    f"--out {out_dir}/live_keys_two.json", timeout=1500)
add(f"{T}-keys-ctl", f"control of the live-keys path: the drafter's copy of one committed batch altered (commit {commit})",
    "TEST (negative control NS15_LIVE_CTL_BATCH=60): the drafter's copy of batch 60 carries one key event the orchestrator never committed; "
    "the session must not be accepted with frames that differ from the reference replay of the committed log: caught = the run refused, "
    "or the draft repaired with the rejection on record and every verified frame equal to the reference",
    f"flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:0 --seconds 20 --control --out {out_dir}/live_keys_ctl.json", timeout=1200)

SCLAIM = ("TEST (fp32 8b5d4fe1, e8d9b910, PERSISTENT worker(s) started for the job, two live sessions of 20 s back to back through them, each from the "
          "frame-0 seed, the ported random peer at 250 ms, lead 1): every session accepted in its configured role with key events committed; each "
          "session's committed key log replayed on the reference VM gives the hash of every frame the session verified")
add(f"{T}-keys-served-cuda0", f"live keys through a persistent worker, one GPU (cuda:0) (commit {commit})", SCLAIM,
    f"flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:0 --served --seconds 20 --out {out_dir}/live_keys_served_cuda0.json", timeout=1500)
add(f"{T}-keys-served-two", f"live keys through a persistent worker pair, two GPUs (commit {commit})",
    SCLAIM + "; two GPUs (leader cuda:1, follower cuda:0): every common frame identical on the two GPUs, the leader at most 4 frames ahead",
    f"flock {LOCK1} flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:0 --two --served --seconds 20 "
    f"--out {out_dir}/live_keys_served_two.json", timeout=1800)

add(f"{T}-keys-unit", f"the live key orchestrator alone (commit {commit})",
    "TEST (CPU, no network): the three spellings of the file key source (+ an absolute file) read a real keys.json; an unknown key name is logged and "
    "ignored with the source's thread alive; a batch is (type, code) pairs + ff 00 with nothing in front; key_commit carries the held set; latency "
    "is counted to the verification of frame k + 1; summary.json has measured.sustained; info.json has first_frame",
    f"{PY} analysis/doom_netspeed/r15live/test_live_play.py", gpu=False, timeout=300, mem=2)

if os.environ.get("ONLY"):                       # ONLY=keys: the live-keys jobs alone (a commit that changes live_play.py only)
    jobs = [j for j in jobs if f"-{os.environ['ONLY']}-" in j["id"]]
n0 = len(list(q.glob("*.json"))) if q.exists() else 0
for j in jobs:
    tmp = q / f".{j['id']}.tmp"
    tmp.write_text(json.dumps(j))
    os.replace(tmp, q / f"{j['id']}.json")
print(f"submitted {len(jobs)} jobs ({n0} pending before):")
for j in jobs:
    print(" ", j["id"], "gpu" if j["gpu"] else "cpu", j["timeout_s"])
