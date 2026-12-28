"""(wave 16 integration) the queue jobs for the COMBINED tree (minflop-canonical + wave15-generality + wave16-session-length
(with wave15-live-input) + wave15-live-front + wave16-boot-realtime + experiment/rocm-frame-verification).  The union of the
merged branches' submit scripts, each job once:
  r14tw/submit14tw.py / r15live/submit15.py   netspeed gate 4 shards per GPU (+ safe-mode retries on cuda:1), negative controls
                                              on both GPUs, src_identity, loop_controls14, the persistent drafter's gates
                                              (two jobs, the sustained ones, the reset control), the live-keys gates (one
                                              GPU each, two GPUs, served, served two GPUs, the batch control, the unit test)
  doom_generality/tools/submit15g.py          the token-chunk piecewise gate, collect_frames
  doom_boot_realtime/submit16.py              the boot gate on both GPUs and its controls (NOT its `evalid`: that job's
                                              premise -- only two driver files differ from 3821c7064 -- is false for the
                                              combined tree, which is why the whole netspeed gate set runs here)
  doom_session_length/submit16.py             frame gates of sl2 / sl3, one 6,000-frame life each, live keys + control on sl2
  new here                                    `extkey` (the extension loader names every module as canonical's does: the
                                              ROCm branch changed gpu_frames2.load_ext), `rocm-host-unit` (its CPU tests)
Every GPU job's timeout carries WAIT_S (default 3600) of lock-wait allowance: the machine is shared.  The control of the
live-keys path uses batch 12 (wave 16: under load a 20 s session does not reach batch 60, and the control never fires).
(2026-12-25) Not enough: `w16intb-keys-ctl` verified ONE frame in its 20 s (a cold worker's first frame took 24 s under load),
never reached batch 12 and was reported REFUTED.  The live-keys gates now run every session until it has verified a stated
number of frames (live_play --min-frames: 30, the tampered batch + 8 for the control, 20 per served session; `--seconds 20`
is the least length, the cap 900 s), a control that did not reach its batch -- or ended without a result, or was refused
somewhere else -- is INCONCLUSIVE, and a positive gate that is clean but short is INCONCLUSIVE (live_keys_gate.py).
*[draft -- AI-written, pending review]*
usage: submit16i.py FROZEN_ROOT COMMIT TAG [ONLY,...]     env: S (scratch with prefix_e_fp32.pkl and refck_e_walk7/, default
/dev/shm/w16int), RUNS (logs of the session-length jobs, default ~/c4_runs/wave16_integration_runs), DRY=1 (print only)"""
import json
import os
import sys
from pathlib import Path

root, commit, tag = sys.argv[1], sys.argv[2], sys.argv[3]
only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_integration16/results/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
LOCK1 = "/home/alexlitz/c4_runs/gpu1_long.lock"
S = os.environ.get("S", "/dev/shm/w16int")
RUNS = os.environ.get("RUNS", str(Path.home() / "c4_runs/wave16_integration_runs"))
SLMY = str(Path.home() / "c4_runs/wave16_session_length")      # (read only: the images' prefix caches and frame-0 checkpoints)
WAIT = int(os.environ.get("WAIT_S", "3600"))
T = f"w16int{tag}"
AUTHOR = "wave16-integration agent"
KNOBS = "NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker "
IMG_E = f"{cr}/analysis/doom_steps_opt/images/r2_e_o2.c4img"
jobs = []


def add(jid, target, claim, cmd, gpu=True, timeout=1150, domain="sampled", method="TEST", mem=6, threads=2):
    jobs.append(dict(id=f"{T}-{jid}", target=f"{target} (combined tree, commit {commit})", claim=claim, method=method, domain=domain,
                     cwd=cr, cmd=cmd, threads=threads, timeout_s=timeout + (WAIT if gpu else 0), mem_gb=mem, gpu=gpu, author=AUTHOR))


# ---- 1. the netspeed gate set (r14tw/submit14tw.py)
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
            add(f"gate-fp32-{d}{'-' + mode if mode else ''}-s{i}of4",
                f"frames GPU evaluator v14 on the Doom fp32 build, {dev}" + (" (every chunk re-evaluated in safe mode)" if mode else ""),
                GCLAIM.format(i=i, dev=dev) + ("; mode: every chunk evaluated fast, discarded, evaluated again in safe mode" if mode else ""),
                f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v14 --kind fp32 --what both "
                f"--n-battery 2 --shard {i}/4 --chunk 280 --dev {dev} "
                f"--out {out_dir}/gate_v14_fp32_{d}{'_' + mode if mode else ''}_s{i}of4.json")
    add(f"controls-fp32-{d}", f"negative controls through v14's kernels on {dev}, fp32",
        "TEST (negative controls, each run over shard 0's programs until caught; the list is netspeed_gate12.control_list "
        "for the build): stale store slot, wrong step tag, overlay entry dropped, byte-row cell removed, memory-key cell "
        "removed from P, IMM-class cell removed, memory head pruned on LI, stale cache descriptor, wrong draft token, weight "
        "flip, carried fetch weight halved, carried fetch immediate + 1 -- every one caught",
        f"NS7_POISON=1 flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v14 --kind fp32 --what both "
        f"--n-battery 2 --shard 0/4 --chunk 280 --dev {dev} --controls --controls-only --out {out_dir}/controls_v14_fp32_{d}.json",
        timeout=1800)
add("srcid-fp32", "fp32 generated kernel source unchanged by the merges",
    "STATIC: the generated source of every fp32 module (v11 / v12 / v14 P-M-T with and without the record build, the "
    "input-row kernel, one control build) is byte-identical between this commit's gen11.py and the base commit's "
    "(ce8a9c65c) on the same runner",
    f"{PY} analysis/doom_netspeed/r13/src_identity.py --base ce8a9c65c --base-file {root}/gen11_base_ce8a9c65c.py --dev cuda:0 "
    f"--out {out_dir}/src_identity_fp32.json", timeout=900, domain="9 generated modules", method="other")
add("extkey", "the extension loader names and builds every kernel module as canonical 00e91b029's does (CUDA build of torch)",
    "STATIC: gpu_frames2.load_ext of this commit and of 00e91b029 give the same module name (cache tag over source text, flags "
    "and versions) and the same compiler flags for a probe source containing every construct the HIP path rewrites, for the tree's "
    "static kernel sources and for 40 generated sources in the extension cache; nothing is compiled",
    f"{PY} analysis/doom_integration16/extkey_identity.py --base-file {root}/gpu_frames2_base_00e91b029.py --cache 40 --out {out_dir}/extkey.json",
    gpu=False, timeout=3600, domain="1 probe + the static kernel sources + 40 cached generated sources", method="other", mem=4)
add("loopctl14-fp32", "v14 loop mechanisms on Doom frames 1-3 with the round-14 host-side knobs ON, fp32",
    "TEST (Doom e8d9b910 scripted frames 1-3 from the frame-0 reference checkpoint, cuda:1, production settings, "
    "NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker): v14 == v13 stream hash and frames; the same "
    "hash with v12's kernels and with the synchronous stream hash; an injected premise failure in a records chunk and in a "
    "MERGED lazy chunk -> rollback, exact, same hash; the input-row kernel's premise forced to fail on every feed -> the "
    "dense fallback, exact, same hash; the piecewise safe retry -> exact; controls caught: the input-row kernel with a weight "
    "halved / a head dropped, a shifted static record field, a retry piece's commit dropped, a flipped record bit, a wrong "
    "READ answer; two alterations the token stream cannot show recorded as such",
    f"NS_NO_FINAL_CKPT=1 {KNOBS}flock {LOCK} {PY} analysis/doom_netspeed/r12/loop_controls14.py --kind fp32 --dev cuda:1 "
    f"--work {S}/lc14 --out {out_dir}/loop_controls14_fp32.json", timeout=5400)

# ---- 2. the persistent drafter (round 15)
for dev in ("cuda:0", "cuda:1"):
    d = dev.replace(":", "")
    add(f"live-{d}", f"persistent drafter: two jobs of two segments through one served worker, {dev}",
        "TEST (fp32 8b5d4fe1, e8d9b910, NS15_LIVE_DRAFT=1, one served worker): segments 2-4 start by resetting the kept drafter process in place "
        "(fd_reset); every job accepted: 110/110 frames == refvm, the seam at 55 equal, segment stream hashes == the recorded ones (21c76e45 / "
        "a9101f3f); the drafter process the same across the four segments; no psm_* block of the gate's own processes outlives the worker",
        f"S={S} NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_netspeed/r14tw/live_gate.py --dev {dev} --job-timeout 1500 "
        f"--out {out_dir}/live_gate_{d}.jsonl", timeout=3600)
    add(f"live-long-{d}", f"persistent drafter, sustained: two 1,099-frame jobs back to back through one worker, {dev}",
        "TEST (fp32 8b5d4fe1, e8d9b910, NS15_LIVE_DRAFT=1, one served worker, two jobs of frames 1-1099 = 550 / 549 back to back): the second "
        "job's first segment resets the kept drafter after a long run (more rounds than the ring holds -- the former hang); every job "
        "accepted: 1099/1099 frames == refvm, the seam at 550 equal; no psm_* block of the gate's own processes outlives the worker",
        f"S={S} NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_netspeed/r14tw/live_gate.py --dev {dev} --long --job-timeout 2400 "
        f"--out {out_dir}/live_long_{d}.jsonl", timeout=5400)
add("live-ctl-cuda1", "control of the persistent drafter's reset: stale pages not zeroed",
    "TEST (negative control NS15_LIVE_CTL=1): fd_reset leaves the previous segment's pages in the drafter's copies; the next segment's draft is "
    "then wrong and the network's comparison must FAIL a job (caught)",
    f"S={S} NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_netspeed/r14tw/live_gate.py --dev cuda:1 --control --job-timeout 1500 "
    f"--out {out_dir}/live_gate_ctl.jsonl", timeout=3600)

# ---- 3. live keys (wave 15)
# LLMVM_GATE_KEEP: a run that is not PROVEN leaves its logs and session records there (r15live/live_keys_gate.py keep_evidence)
KENV = (f"LLMVM_GATE_KEEP={RUNS}/keys_evidence LLMVM_IMG={IMG_E} LLMVM_PREFIX={S}/prefix_e_fp32.pkl "
        f"LLMVM_CKPT={S}/refck_e_walk7/frame00_read.pkl ")
KCLAIM = ("TEST (fp32 8b5d4fe1, e8d9b910, fresh worker process(es), from the frame-0 seed, the ported random peer at 250 ms, lead 1, at least 20 s "
          "and until 30 frames are verified, cap 900 s): the live "
          "session is accepted by the network (no contradicted token in the accepted stream), key events committed, at least 20 frames; its committed key "
          "log replayed on the reference VM gives the hash of every frame the session verified; the same log through the NON-live pipeline "
          "(--keys FILE) is accepted with every frame equal to the reference's and to the live session's")
for dev in ("cuda:0", "cuda:1"):
    d = dev.replace(":", "")
    add(f"keys-{d}", f"live keys, one GPU ({dev})", KCLAIM,
        f"{KENV}flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev {dev} --seconds 20 --out {out_dir}/live_keys_{d}.json", timeout=3000)
add("keys-two", "live keys, two GPUs: leader cuda:1, follower cuda:0",
    KCLAIM + "; two GPUs: the leader commits by the lead rule, the follower (the displayed session) waits for the commits at every READ; both "
    "accepted, every common frame identical on the two GPUs, the leader at most 4 frames ahead of the follower at the end",
    f"{KENV}flock {LOCK1} flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:1 --dev2 cuda:0 --two --seconds 20 "
    f"--out {out_dir}/live_keys_two.json", timeout=3600)
add("keys-ctl", "control of the live-keys path: the drafter's copy of one committed batch altered",
    "TEST (negative control NS15_LIVE_CTL_BATCH=12): the drafter's copy of batch 12 carries one key event the orchestrator never committed; "
    "the session (at least 20 s and until 20 frames are verified, cap 900 s) must not be accepted past that batch: caught = the run refused AT the "
    "tampered batch (first_bad a tool result, the last verified frame 11 or 12), or the draft repaired with the rejection on record, the session past "
    "the batch and every verified frame equal to the reference replay of the committed log; a session that did not reach the batch is INCONCLUSIVE",
    f"{KENV}flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:0 --seconds 20 --control --ctl-batch 12 "
    f"--out {out_dir}/live_keys_ctl.json", timeout=3000)
SCLAIM = ("TEST (fp32 8b5d4fe1, e8d9b910, PERSISTENT worker(s) started for the job, at least two live sessions back to back through them (each at "
          "least 20 s and until 20 frames are verified, cap 900 s), each from the "
          "frame-0 seed, the ported random peer at 250 ms, lead 1): every session accepted in its configured role with key events committed, at least 10 frames; each "
          "session's committed key log replayed on the reference VM gives the hash of every frame the session verified")
add("keys-served-cuda0", "live keys through a persistent worker, one GPU (cuda:0)", SCLAIM,
    f"{KENV}flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:0 --served --seconds 20 --out {out_dir}/live_keys_served_cuda0.json",
    timeout=4200)
add("keys-served-two", "live keys through a persistent worker pair, two GPUs",
    SCLAIM + "; two GPUs (leader cuda:1, follower cuda:0): every common frame identical on the two GPUs, the leader at most 4 frames ahead",
    f"{KENV}flock {LOCK1} flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:0 --two --served --seconds 20 "
    f"--out {out_dir}/live_keys_served_two.json", timeout=4800)
add("keys-unit", "the live key orchestrator alone",
    "TEST (CPU, no network): the three spellings of the file key source (+ an absolute file) read a real keys.json; an unknown key name is logged and "
    "ignored with the source's thread alive; a batch is (type, code) pairs + ff 00 with nothing in front; key_commit carries the held set; latency "
    "is counted to the verification of frame k + 1; summary.json has measured.sustained; info.json has first_frame",
    f"{PY} analysis/doom_netspeed/r15live/test_live_play.py", gpu=False, timeout=600, mem=2)
add("keys-clock-unit", "the live session's clock: a two-GPU follower with a slow first frame; the frame-count rule",
    "TEST (CPU, no network; the run simulated with gpu()'s set-up lines and fast_verify4's loop condition, a frame = a sleep, a READ = a "
    "LiveBatches call): with the rule before the fix (an own deadline, the leader read only in the frame callback) a follower whose first "
    "frame takes longer than the session ends with ONE frame; as the code is, it has no deadline before the leader's clock starts, takes the "
    "leader's, and verifies frames all session with the leader never timing out on it -- also when the leader's first frame is slow; "
    "min_frames outlasts seconds on a pair and solo, ends at max_seconds when not reachable, 0 leaves first_deadline = t_run + seconds; a "
    "follower with no leader ends",
    f"{PY} analysis/doom_netspeed/r15live/test_live_clock.py", gpu=False, timeout=600, domain="6 cases", method="other", mem=2)
add("psm-own-unit", "the gates' leak check counts only their own drafter blocks",
    "TEST (CPU): psm_own.OwnBlocks (live_gate.py, boot_gate.py, chain.py): a block made by a child of the gate is seen, reported as left "
    "after its maker is killed, and removed; a block made meanwhile by a process outside the gate's tree is neither counted nor removed",
    f"{PY} analysis/doom_netspeed/r14tw/test_psm_own.py", gpu=False, timeout=300, domain="2 blocks", method="other", mem=2)

# ---- 4. generality (wave 15)
add("tokpiece-fp32", "the token-chunk piecewise safe retry on non-Doom programs",
    "TEST (fp32 8b5d4fe1, v14, cuda:1, the default 16.8M-row chunk): mzoom frames 1-16 exact, every frame == the frame reference, stream hash == "
    "the 8.4M-row-chunk run's (f867fdff...), the token-chunk piecewise path used at least once; brick frames 1-10 with every chunk forced to safe "
    "mode (NS5_FORCE_RETRY=1): exact, frames == the reference, the same stream hash as the unforced run, >= 1 token piece and >= 2 safe retries; "
    "control NS13_CTL=piece_nocommit_tok=1 (the commit between the token pieces dropped): caught; without the change (NS13_SAFE_PIECE_TOK=0) the "
    "mzoom run fails (no exact result)",
    f"DEV=cuda:1 bash analysis/doom_generality/tools/gate_tok_piece.sh {out_dir}/gate_tok_piece_fp32.json", timeout=3600)
add("segments-accept", "fast_segments' verdict (frames collected by index; a boot segment wants frames from 0)",
    "TEST (CPU): collect_frames counts a frame reported twice with one hash once and accepts; a wrong hash, two hashes for one "
    "index or a missing index fail; the rule it replaced rejects the duplicate report; with a boot segment the wanted frames are [0, b_n] "
    "(tests/test_fast_segments_collect.py)",
    f"{PY} tests/test_fast_segments_collect.py", gpu=False, timeout=120, domain="7 cases", method="other", mem=2)

# ---- 5. boot (wave 16)
for dev in ("cuda:0", "cuda:1"):
    d = dev.replace(":", "")
    add(f"boot-{d}", f"unseeded boot through v14 and a served worker, {dev}",
        "TEST (fp32 8b5d4fe1, e8d9b910, walk_7 keys, one served worker with the kept drafter, two jobs of bounds boot,0,2, NS16_MAX_MERGE=65536): each "
        "boot segment starts at step 0 of the image with no seed (0 memory frames, 0 seed tokens; the program prefix from the "
        "prefix cache, the prompt's 36 fixed seed tokens), every one of its 3,865,055,950 tokens compared by the network, frame 0 "
        "== the reference; the seam at step 110,430,170 equal (network-derived memory words, tool state, input rows, last frame "
        "== the state the frame-0 segment is seeded with); frames 0-2 each once and == the reference (the verdict through "
        "collect_frames); the two jobs' boot stream hashes equal and == the recorded ed18d2c8; no psm_* block of the gate's own processes outlives the worker",
        f"S={S} NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_boot_realtime/boot_gate.py --dev {dev} --rec ed18d2c8 --job-timeout 1800 "
        f"--out {out_dir}/boot_gate_{d}.jsonl", timeout=4200)
add("boot-controls-cuda1", "negative controls of the unseeded boot",
    "TEST (negative controls, each must be refused): one bit of one drafted boot token flipped at step 1,000,000 and at step "
    "S0 - 5,000 -> the run fails at exactly that token; the drafter's 200th READ answer (a WAD byte of the level load) wrong, and its "
    "first READ answer of 16,385 bytes or more wrong (inside a chunk under NS16_MAX_MERGE=65536) -> the run fails each time; the frame-0 "
    "segment seeded with one wrong memory word -> the seam after the boot unequal, not accepted",
    f"S={S} NS_NO_FINAL_CKPT=1 flock {LOCK} {PY} analysis/doom_boot_realtime/boot_gate.py --dev cuda:1 --controls --job-timeout 1800 "
    f"--out {out_dir}/boot_controls.jsonl", timeout=5400)

# ---- 6. session length (wave 16)
SL = "analysis/doom_session_length"
SHA = {n: json.loads((Path(cr) / SL / "images" / f"{n}.c4img.json").read_text())["sha256"] for n in ("sl2", "sl3")}
for n in ("sl2", "sl3"):
    img, s8 = f"{SL}/images/{n}.c4img", SHA[n][:8]
    add(f"framegates-{n}", f"session-length image {n} ({s8}): frame gates on the reference VM",
        f"TEST (frame reference frref, image {SHA[n]}): scripted frames 0-25 == native in the compact and the full translation "
        "(26/26 each); walk_7 and combat_7 frames 0-1099 == the faithful image's frames (1,100/1,100 each)",
        f"{PY} {SL}/gates_job.py {img} {n} {s8}", gpu=False, timeout=3600, mem=4, threads=4)
    dev = "cuda:0" if n == "sl2" else "cuda:1"
    pre = "" if dev == "cuda:0" else f"flock {LOCK1} "
    add(f"net-{n}-mix6000", f"session-length image {n} ({s8}): ONE machine life of 6,000 frames through the fp32 network on {dev}",
        f"TEST (fp32 8b5d4fe1, evaluator v14, native drafter, one worker on {dev}, seeded once at the image's frame-0 reference "
        "checkpoint; key log keys_mix7_70000.bin = walk_7 / combat_7 batches cyclically): frames 1-6000 in ONE life (the old images' "
        "input region is full at frame 2,491-2,730): the network accepted every token (exact), every frame's sha256 == "
        "e8d9b910's frame on the frame reference for the same key log",
        f"MY={RUNS}/sl S={S}/sl KEYS={cr}/{SL}/keys_mix7_70000.bin WANT={cr}/{SL}/results/want_mix7_e8d9b910_6001.json "
        f"CKDIR={SLMY}/refck_{n}_mix7 PREFIX={SLMY}/prefix_{n}_fp32.pkl {pre}{PY} {SL}/net_gate.py "
        f"{img} {n}i 6000 --sha {s8} --dev {dev}", timeout=5400)      # (a name with no committed result file: net_gate reads results/net_<name>_6000.json)
ENV = (f"LLMVM_GATE_KEEP={RUNS}/keys_evidence LLMVM_IMG={cr}/{SL}/images/sl2.c4img LLMVM_PREFIX={SLMY}/prefix_sl2_fp32.pkl LLMVM_CKPT={SLMY}/refck_sl2_idle/frame00_read.pkl "
       "LLMVM_INPUT_MARGIN=131072 ")
KCLAIM2 = (f"TEST (fp32 8b5d4fe1, image sl2 {SHA['sl2'][:8]}, one live session from the frame-0 seed (at least 20 s and until 30 frames are "
           "verified, cap 900 s), the ported random peer at "
           "250 ms, lead 1): the session accepted with key events committed, at least 20 frames; its committed key log replayed on the reference VM gives "
           "the hash of every verified frame; the log through the NON-live pipeline: accepted, every frame equal")
add("keys-cuda0-sl2", "live keys on the session-length image sl2, one GPU cuda:0", KCLAIM2,
    f"{ENV}flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:0 --seconds 20 --out {out_dir}/live_keys_sl2_cuda0.json",
    timeout=3000)
add("keys-ctl-sl2", "control of the live-keys path on sl2: the drafter's copy of one committed batch altered",
    "TEST (negative control NS15_LIVE_CTL_BATCH=12 on image sl2; the session at least 20 s and until 20 frames are verified, cap 900 s): caught = "
    "the run refused AT the tampered batch, or the draft repaired with the rejection on record, the session past the batch and every verified "
    "frame equal to the reference replay of the committed log; a session that did not reach the batch is INCONCLUSIVE",
    f"{ENV}flock {LOCK} {PY} analysis/doom_netspeed/r15live/live_keys_gate.py --dev cuda:0 --seconds 20 --control --ctl-batch 12 "
    f"--out {out_dir}/live_keys_sl2_ctl.json", timeout=3000)

# ---- 7. the ROCm branch's host-only tests (on this CUDA machine they test the host side and the source rewrite's text)
add("rocm-host-unit", "the ROCm branch's host-only tests (frame gate, verify_one accounting, long report, the HIP source rewrite's text)",
    "TEST (CPU, no GPU, no weights): analysis.doom_netspeed.test_verify_one (11 cases) and test_long_report (2 cases) pass",
    f"{PY} -m unittest analysis.doom_netspeed.test_verify_one analysis.doom_netspeed.test_long_report "
    "&& echo 'PROOF_RESULT: PROVEN 13 host-only cases pass' || { echo 'PROOF_RESULT: REFUTED a host-only case fails'; exit 1; }",
    gpu=False, timeout=600, domain="13 cases", method="other", mem=2)

if only:
    jobs = [j for j in jobs if any(o in j["id"] for o in only)]
n0 = len(list(q.glob("*.json"))) if q.exists() else 0
for j in jobs:
    if os.environ.get("DRY") == "1":
        continue
    tmp = q / f".{j['id']}.tmp"
    tmp.write_text(json.dumps(j))
    os.replace(tmp, q / f"{j['id']}.json")
print(f"{'DRY: ' if os.environ.get('DRY') == '1' else 'submitted '}{len(jobs)} jobs ({n0} pending before):")
for j in jobs:
    print(" ", j["id"], "gpu" if j["gpu"] else "cpu", j["timeout_s"])
